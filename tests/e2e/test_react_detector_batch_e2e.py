"""Run and retain a batch of detector attribution through the visible React panel."""

import re
from pathlib import Path

import pytest

from fp_case_store import FalsePositiveCaseStore
from react_web_shell import create_app

from .test_react_web_shell_e2e import _start_api


pytestmark = [pytest.mark.e2e, pytest.mark.react_default_locale]
ROOT = Path(__file__).resolve().parents[2]


def test_real_pinned_detector_batch_review_results_and_case_evidence(tmp_path, monkeypatch):
    if not (ROOT / "web/dist/index.html").is_file():
        pytest.skip("build React before running the browser test")
    from playwright.sync_api import expect, sync_playwright
    from test_react_detector_attribution import make_yolov8_checkpoint, png_bytes

    checkpoint = make_yolov8_checkpoint(tmp_path)
    monkeypatch.setenv("LV_CASES_DIR", str(tmp_path / "cases"))
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("LV_OUTPUT_DIR", str(tmp_path / "output"))
    store = FalsePositiveCaseStore()
    source = store.ingest(png_bytes(), "批次樣本.png", "original")
    initial = store.create(source, "批次歸因案例")
    case_path = f"/api/v1/fp-cases/{initial['id']}"

    def checked(response):
        assert response.ok, response.text()
        return response.json()

    server, thread, url = _start_api(create_app(model_catalog=lambda: []))
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 1050})
            uploaded = checked(page.request.post(f"{url}/api/v1/external-model-assets?filename=trusted-fixture.pt",
                                                data=checkpoint.read_bytes(), headers={"content-type": "application/octet-stream"}))
            sha = uploaded["sha256"]
            inspection = checked(page.request.post(f"{url}/api/v1/external-model-assets/{sha}/inspect", data={
                "runtime_id": "legacy-8.3.203", "trusted": True, "head_path": "one_to_many",
            }, timeout=65_000))["inspection"]
            profile = checked(page.request.post(f"{url}/api/v1/external-model-profiles", data={
                "name": "固定批次 YOLOv8", "asset_sha256": sha,
                "config": {**inspection["default_config"], "input_size": [64, 64], "threshold": 0.0, "max_detections": 10},
            }))
            inferred = checked(page.request.post(f"{url}{case_path}/external-runs", data={
                "expected_revision": initial["revision"], "source_id": source["id"], "profile_id": profile["id"],
                "profile_revision": profile["revision"],
            }, timeout=65_000))
            run = inferred["run"]
            target = run["prediction"]["detections"][0]
            selected = checked(page.request.post(f"{url}{case_path}/external-runs/{run['id']}/target", data={
                "expected_revision": inferred["case"]["revision"], "output_index": target["output_index"], "class_name": target["class"],
            }))
            item = selected["item_id"]
            checked(page.request.patch(f"{url}{case_path}/regions/{item}/review", data={
                "expected_revision": selected["case"]["revision"], "verdict": "normal",
                "reviewer": "QA operator", "reason": "Reviewed the fixture region against the station rules",
            }))

            page.goto(f"{url}/?inv_case={initial['id']}")
            panel = page.get_by_test_id("detector-attribution-batch")
            page.get_by_text("批次檢查已選模型框", exact=True).click()
            expect(panel).to_be_visible()
            target_box = panel.get_by_role("group", name="批次分析目標").get_by_role("checkbox")
            target_box.check()

            panel.get_by_text("核對批次群組與樣本角色", exact=True).click()
            panel.get_by_label("獨立批次／群組").fill("production-group-a")
            panel.get_by_label("已核對樣本角色").select_option("false_positive")
            panel.get_by_label("批次資料覆核者").fill("QA operator")
            panel.get_by_label("角色與群組依據").fill("Station receipt linked to the saved normal review")
            panel.get_by_label(re.compile("我已依保存的人工區域覆核")).check()
            panel.get_by_role("button", name="保存批次核對資料").click()
            expect(panel.get_by_text("已保存人工批次核對資料。")).to_be_visible()

            panel.get_by_label("批次遮擋比例").select_option("small")
            with page.expect_response(lambda response: response.url.endswith("/batches") and response.request.method == "POST") as started:
                panel.get_by_role("button", name=re.compile("執行批次熱圖與遮擋驗證")).click()
            job = checked(started.value)
            assert job["settings"]["fractions"] == [.02, .05, .1]
            assert job["settings"]["method"] == "positive" and job["settings"]["controls"] == 3
            state = panel.get_by_test_id("detector-batch-status")
            expect(state).to_contain_text("完成 1／1 個目標", timeout=150_000)
            expect(panel.get_by_test_id("detector-batch-correspondence")).to_contain_text("涵蓋 1 張不同影像")
            assert not any(row["role"] == "cohort_summary" for row in store.load(initial["id"])["evidence"])

            panel.get_by_role("button", name="將完成的目標逐筆加入案件").click()
            expect(panel.get_by_text("已將 1 個目標加入案件證據。", exact=True)).to_be_visible()
            panel.get_by_role("button", name="保存跨批次核對摘要").click()
            expect(panel.get_by_text("已保存跨批次核對摘要", exact=True)).to_be_visible()
            evidence = store.load(initial["id"])["evidence"]
            assert len([row for row in evidence if row["role"] == "model_attribution"]) == 1
            assert len([row for row in evidence if row["role"] == "cohort_summary"]) == 1

            page.reload()
            page.get_by_text("批次檢查已選模型框", exact=True).click()
            expect(panel.get_by_text("已保存跨批次核對摘要", exact=True)).to_be_visible()
            expect(panel.get_by_test_id("detector-batch-item")).to_contain_text("已保存為案件證據")
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
