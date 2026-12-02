"""Human review and evidence summary of real controlled YOLO perturbations."""

import hashlib
import json
import re
from pathlib import Path
from urllib.parse import urlencode

import pytest

from fp_case_store import FalsePositiveCaseStore
from react_web_shell import create_app
from test_react_detector_attribution import make_yolov8_checkpoint, png_bytes

from .test_react_web_shell_e2e import _start_api

pytestmark = [pytest.mark.e2e, pytest.mark.react_default_locale]
ROOT = Path(__file__).resolve().parents[2]


def checked(response, status=200):
    assert response.status == status, response.text()
    return response.json()


def test_real_yolo_modified_images_require_human_verification_and_reopen(tmp_path, monkeypatch):
    if not (ROOT / "web" / "dist" / "index.html").is_file():
        pytest.skip("build React before running the browser test")
    from playwright.sync_api import expect, sync_playwright

    checkpoint = make_yolov8_checkpoint(tmp_path / "fixture", seed=17)
    monkeypatch.setenv("LV_CASES_DIR", str(tmp_path / "cases"))
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("LV_OUTPUT_DIR", str(tmp_path / "output"))
    store = FalsePositiveCaseStore()
    source = store.ingest(png_bytes(), "照明工站.png", "original")
    case = store.create(source, "修改圖人工覆核")
    application = create_app(model_catalog=lambda: [])
    server, thread, url = _start_api(application)
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 1000})
            page.set_default_timeout(15000)
            case_url = f"{url}/api/v1/fp-cases/{case['id']}"
            sha = checked(page.request.post(f"{url}/api/v1/external-model-assets?filename=seed-17.pt",
                data=checkpoint.read_bytes(), headers={"content-type": "application/octet-stream"}), 201)["sha256"]
            inspection = checked(page.request.post(f"{url}/api/v1/external-model-assets/{sha}/inspect",
                data={"runtime_id": "legacy-8.3.203", "trusted": True}))["inspection"]
            profile = checked(page.request.post(f"{url}/api/v1/external-model-profiles", data={
                "name": "固定 YOLOv8", "asset_sha256": sha,
                "config": {**inspection["default_config"], "input_size": [64, 64], "threshold": 0, "max_detections": 8},
            }), 201)
            inference = checked(page.request.post(case_url + "/external-runs", data={
                "expected_revision": case["revision"], "source_id": source["id"],
                "profile_id": profile["id"], "profile_revision": profile["revision"],
            }), 201)
            detection = inference["run"]["prediction"]["detections"][0]
            binding = checked(page.request.post(case_url + f"/external-runs/{inference['run']['id']}/target", data={
                "expected_revision": inference["case"]["revision"], "output_index": detection["output_index"],
                "class_name": detection["class"],
            }))
            region = binding["item_id"]
            reviewed = checked(page.request.patch(case_url + f"/regions/{region}/review", data={
                "expected_revision": binding["case"]["revision"], "verdict": "normal", "reviewer": "工站檢核",
                "reason": "比對原圖的工件外觀",
            }))
            assert reviewed["items"][0]["review"]["verdict"] == "normal"
            page.goto(f"{url}/?{urlencode({'diagnostic_case':case['id'], 'diagnostic_item':region})}")
            workspace = page.get_by_test_id("detector-attribution-workspace")
            workspace.get_by_text("定位真值與進階檢查", exact=True).click()
            workspace.get_by_role("combobox", name="遮擋比例").select_option("small")
            with page.expect_response(re.compile(r"/detector-attribution/jobs$")) as queued:
                workspace.get_by_role("button", name="分析所選框").click()
            job_id = checked(queued.value, 202)["id"]
            job_url = case_url + f"/regions/{region}/detector-attribution/jobs/{job_id}"
            expect(workspace.get_by_test_id("detector-attribution-job-state")).to_have_text("已完成", timeout=90000)
            expect(workspace.get_by_label("檢查實際遮擋圖片")).to_be_visible()
            assessment = workspace.get_by_test_id("detector-attribution-assessment")
            expect(assessment).to_contain_text("先保存為案件證據")
            request = {"expected_revision": reviewed["revision"], "verdict": "preserved", "reviewer": "林覆核",
                       "reason": "逐張檢查後仍保留原目標", "checked": True}
            review_url = job_url + "/assessment/preservation"
            assert page.request.post(review_url, data=request).status == 422

            assessment.get_by_text("調查問題與說明範圍", exact=True).click()
            assessment.get_by_label("本次調查問題").select_option("machine_alarm")
            with page.expect_response(re.compile(r"/assessment/question$")) as question:
                assessment.get_by_role("button", name="保存說明題型").click()
            assert checked(question.value)["question"] == "machine_alarm"
            with page.expect_response(re.compile(r"/jobs/[^/]+/evidence$")) as published:
                workspace.get_by_role("button", name=re.compile(r"^保存(歷史分析)?為案件證據$")).click()
            case_after = checked(published.value)["case"]
            expect(assessment.get_by_test_id("detector-controlled-summary")).to_contain_text("現場機台報警")
            authoritative = checked(page.request.get(job_url + "/assessment"))
            expected_hashes = authoritative["variant_sha256"]
            assert len(expected_hashes) > 1 and len(authoritative["observations"]) >= len(expected_hashes)
            assert page.request.post(review_url, data={**request, "expected_revision": case_after["revision"], "checked": False}).status == 422

            assessment.get_by_text("人工確認修改圖是否保留目標外觀", exact=True).click()
            assessment.get_by_label("修改圖判讀").select_option("preserved")
            assessment.get_by_label("修改圖覆核者").fill(request["reviewer"])
            assessment.get_by_label("目標保留判讀依據").fill(request["reason"])
            save = assessment.get_by_role("button", name="保存修改圖人工確認")
            expect(save).to_be_disabled()
            assessment.get_by_role("checkbox", name=f"我已核對本次全部 {len(expected_hashes)} 張不同修改圖").check()
            with page.expect_response(re.compile(r"/assessment/preservation$")) as saving:
                save.click()
            saved = checked(saving.value, 201)
            expect(assessment.get_by_test_id("detector-preservation-saved")).to_contain_text("仍保留目標外觀 · 林覆核")
            assert saved["status"] == "inconclusive", "CAM must not certify a production alarm"
            stored = store.load(case["id"])
            evidence = next(row for row in stored["evidence"] if row["id"] == saved["review"]["evidence_id"])
            assert evidence["details"]["variant_sha256"] == expected_hashes
            assert evidence["details"]["target_identity"] == stored["attributions"][0]["target_identity"]
            assert evidence["details"]["reason"] == request["reason"]
            assert hashlib.sha256(store.image_path(source).read_bytes()).hexdigest() == source["sha256"]

            page.reload()
            expect(assessment.get_by_test_id("detector-controlled-summary")).to_contain_text("現場機台報警")
            assessment.get_by_text("人工確認修改圖是否保留目標外觀", exact=True).click()
            expect(assessment.get_by_test_id("detector-preservation-saved")).to_contain_text(saved["review"]["evidence_id"])
            review = {**request, "expected_revision": saved["case_revision"]}
            assert page.request.post(review_url, data={**review, "expected_revision": saved["case_revision"] - 1}).status == 409
            samples = store.root / "investigation_jobs" / job_id / "artifacts"
            modified = next(samples.glob("cam_*/perturbations/variant_*.png"))
            original = modified.read_bytes()
            try:
                modified.write_bytes(png_bytes((29, 29)))
                assert page.request.post(review_url, data=review).status == 409
                assert store.load(case["id"])["revision"] == saved["case_revision"]
            finally:
                modified.write_bytes(original)
            assert str(tmp_path) not in json.dumps(checked(page.request.get(job_url + "/assessment")))
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        if manager := getattr(application.state, "detector_job_manager", None):
            manager.close()
