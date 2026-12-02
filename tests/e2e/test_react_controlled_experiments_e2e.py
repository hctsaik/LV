"""Real ONNX inference, reversible jobs, and explicit controlled evidence publication."""
from __future__ import annotations

import hashlib
import json
import threading
from io import BytesIO
from urllib.parse import urlencode

import pytest
from PIL import Image

from fp_case_store import FalsePositiveCaseStore
from fp_onnx_demo import make_demo_model
from investigation_jobs import JobManager
from react_web_shell import create_app
from .test_react_web_shell_e2e import ROOT, _start_api

pytestmark = [pytest.mark.e2e, pytest.mark.react_default_locale]


def image_bytes(level):
    output = BytesIO()
    Image.new("RGB", (32, 32), (level,) * 3).save(output, format="PNG")
    return output.getvalue()


def test_controlled_experiment_real_brightness_occlusion_and_explicit_publication(tmp_path, monkeypatch):
    if not (ROOT / "web" / "dist" / "index.html").is_file():
        pytest.skip("build React before running the browser test")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from playwright.sync_api import expect, sync_playwright

    monkeypatch.setenv("LV_CASES_DIR", str(tmp_path / "cases"))
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    store = FalsePositiveCaseStore()
    a = store.ingest(image_bytes(220), "亮度原圖.png", "original")
    b = store.ingest(image_bytes(210), "遮擋原圖.png", "original")
    case = store.create(a, "固定同一支模型做對照")
    case["sources"].append(b)
    item = store.add_region(case, a["id"], [0, 0, 1, 1], "刮痕")
    case = store.save(case)
    other = store.create(a, "另一個案件")
    source_digests = {str(store.image_path(source)): source["sha256"] for source in (a, b)}

    # Keep the job in its real queued state until cancellation and retry have
    # been observed. Release the normal worker loop for both model experiments.
    release = threading.Event()
    real_run = JobManager._run

    def gated_worker(manager):
        if manager.store.workspace_root == store.root:
            release.wait(30)
        real_run(manager)

    monkeypatch.setattr(JobManager, "_run", gated_worker)
    classifier = make_demo_model(tmp_path / "brightness.onnx")
    detector = make_demo_model(tmp_path / "occlusion.onnx", detection=True)
    server, thread, url = _start_api(create_app(model_catalog=lambda: []))
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1430, "height": 1020}, accept_downloads=True)
            case_path = f"{url}/api/v1/fp-cases/{case['id']}"
            experiments = case_path + "/experiments"
            jobs = case_path + "/experiment-jobs"

            def run_baseline(model_path, source, class_names, output_format, threshold):
                asset = page.request.post(f"{url}/api/v1/external-model-assets?filename={model_path.name}",
                                          data=model_path.read_bytes(), headers={"Content-Type": "application/octet-stream"})
                assert asset.status == 201, asset.text()
                profile = page.request.post(f"{url}/api/v1/external-model-profiles", data={
                    "name": model_path.stem, "asset_sha256": asset.json()["sha256"],
                    "config": {"output_format": output_format, "class_names": class_names,
                               "normal_classes": ["正常"] if output_format == "classification" else [],
                               "model_version": model_path.stem, "input_size": [32, 32],
                               "resize": "stretch", "threshold": threshold},
                })
                assert profile.status == 201, profile.text()
                run = page.request.post(case_path + "/external-runs", data={
                    "expected_revision": store.load(case["id"])["revision"], "source_id": source["id"],
                    "profile_id": profile.json()["id"], "profile_revision": 1,
                })
                assert run.status == 201, run.text()
                return run.json()["run"]

            brightness = run_baseline(classifier, a, ["正常", "刮痕"], "classification", .5)
            occlusion = run_baseline(detector, b, ["刮痕"], "xyxy", .8)
            page.goto(f"{url}/?{urlencode({'inv_case': case['id']})}")
            panel = page.get_by_test_id("fp-controlled-experiments")
            baseline = panel.get_by_test_id("fp-experiment-baseline")
            expect(baseline).to_have_value(occlusion["id"])
            expect(panel.get_by_test_id("fp-experiment-region")).to_have_count(0)
            baseline.select_option(brightness["id"])
            expect(panel.get_by_test_id("fp-experiment-region")).to_have_value(item["id"])
            panel.get_by_label("亮度倍數").fill("0.5")
            panel.get_by_label("此修改範圍與方式保留了待判斷目標的有效外觀", exact=False).check()
            with page.expect_response(lambda response: response.url == experiments and response.request.method == "POST") as queued:
                panel.get_by_test_id("fp-run-experiment").click()
            first = queued.value
            assert first.status == 202, first.text()
            initial_job = first.json()["job"]
            assert initial_job["state"] == "queued"
            assert first.request.post_data_json["target_item_id"] == item["id"]
            first_job_path = f"{jobs}/{initial_job['id']}"
            with page.expect_response(first_job_path + "/cancel") as cancelled:
                panel.get_by_role("button", name="取消分析工作").click()
            assert cancelled.value.json()["state"] == "cancelled"
            with page.expect_response(first_job_path + "/retry") as retried:
                panel.get_by_role("button", name="重試分析工作").click()
            assert retried.value.status == 202, retried.value.text()
            completed_job = retried.value.json()["id"]
            assert completed_job != initial_job["id"]
            release.set()

            working = panel.get_by_test_id("fp-experiment-job")
            publish = working.get_by_test_id("fp-publish-experiment")
            expect(publish).to_be_visible(timeout=90_000)
            assert store.load(case["id"])["experiments"] == []
            processed = working.get_by_role("img", name="修改後真正送入模型的圖片", exact=True)
            processed.scroll_into_view_if_needed()
            expect(processed).to_have_js_property("naturalWidth", 32)
            assert processed.get_attribute("src").endswith("/selected-model-input.png")
            preview_response = page.request.get(f"{jobs}/{completed_job}/artifacts/selected-model-input.png")
            assert preview_response.ok
            assert Image.open(BytesIO(preview_response.body())).getpixel((0, 0)) == (110, 110, 110)
            control = working.get_by_text("原亮度對照", exact=True)
            control.click()
            expect(working.get_by_text("分數未變", exact=True)).to_be_visible()
            expect(working).to_contain_text("分數下降")
            assert page.request.get(f"{url}/api/v1/fp-cases/{other['id']}/experiment-jobs/{completed_job}").status == 404

            # Reload the current case before publishing. An unpublished result
            # must be recovered from its job and must stay out of case evidence.
            page.reload()
            expect(publish).to_be_visible(timeout=30_000)
            assert store.load(case["id"])["experiments"] == []
            with page.expect_response(f"{jobs}/{completed_job}/publish") as publication:
                publish.click()
            assert publication.value.ok, publication.value.text()
            report = publication.value.json()["experiment"]
            assert report["target_preserved_declared"] is True
            assert report["variants"][0]["score_drop"] > .4
            assert report["variants"][1]["score_drop"] == pytest.approx(0)
            persisted = store.load(case["id"])
            assert persisted["cause_status"] == "unknown"
            assert persisted["experiments"][0]["id"] == report["id"]
            assert any(evidence["id"] == report["evidence_id"] for evidence in persisted["evidence"])
            history = panel.get_by_test_id("fp-experiment-history")
            expect(history).to_contain_text("分數下降")
            with page.expect_download() as exported:
                history.get_by_role("button", name="下載對照實驗 JSON").click()
            data = exported.value.path().read_text(encoding="utf-8")
            assert json.loads(data)["id"] == report["id"]
            assert str(tmp_path) not in data
            page.reload()
            expect(history.get_by_label("對照實驗紀錄")).to_have_value(report["id"])
            assert history.get_by_role("img", name="修改後真正送入模型的圖片").get_attribute("src").endswith(
                f"/experiments/{report['id']}/artifacts/selected-model-input.png"
            )

            baseline.select_option(occlusion["id"])
            expect(panel.get_by_test_id("fp-experiment-region")).to_have_count(0)
            with page.expect_response(f"{case_path}/external-runs/{occlusion['id']}/target") as bound:
                panel.get_by_role("button", name="使用此框作為實驗目標").click()
            assert bound.value.ok, bound.value.text()
            detector_region = bound.value.json()["item_id"]
            query = urlencode({"diagnostic_case": case["id"], "diagnostic_item": detector_region})
            page.goto(f"{url}/?{query}")
            page.get_by_role("button", name="以此偵測框執行對照實驗").click()
            expect(baseline).to_have_value(occlusion["id"])
            expect(panel.get_by_test_id("fp-experiment-region")).to_have_value(detector_region)
            expect(panel.get_by_label("固定觀察的模型類別")).to_be_disabled()
            panel.get_by_label("亮度倍數").fill("0")
            panel.get_by_label("實驗方法").select_option("occlusion")
            panel.get_by_label("遮擋灰階填充值").fill("0")
            panel.get_by_label("遮擋位置對照數").fill("3")
            panel.get_by_label("此修改範圍與方式保留了待判斷目標的有效外觀", exact=False).check()
            with page.expect_response(lambda response: response.url == experiments and response.request.method == "POST") as masked:
                panel.get_by_test_id("fp-run-experiment").click()
            assert masked.value.status == 202, masked.value.text()
            masked_job = masked.value.json()["job"]["id"]
            expect(publish).to_be_visible(timeout=90_000)
            expect(working).to_contain_text("最終輸出沒有匹配目標")
            expect(working).to_contain_text("分數變化：不可判讀")
            expect(working.get_by_text("等面積位置對照 3", exact=True)).to_be_visible()
            outcome = page.request.get(f"{jobs}/{masked_job}/result").json()["experiment"]
            assert outcome["item_id"] == detector_region
            assert outcome["source_id"] == b["id"]
            areas = [variant["intervention_roi"] for variant in outcome["variants"]]
            assert len({tuple(area) for area in areas}) == 4
            assert {(round((x1 - x0) * 32), round((y1 - y0) * 32)) for x0, y0, x1, y1 in areas} == {(24, 24)}
            assert outcome["variants"][0]["target"]["score"] is None and outcome["variants"][0]["score_drop"] is None
            assert len(store.load(case["id"])["experiments"]) == 1
            browser.close()
    finally:
        release.set()
        server.should_exit = True
        thread.join(timeout=10)
    for path, expected in source_digests.items():
        with open(path, "rb") as original:
            assert hashlib.sha256(original.read()).hexdigest() == expected
