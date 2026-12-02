"""Drive the saved-report target, real YOLO job, and case evidence from Chrome."""

import hashlib
import json
import re
import zipfile
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pytest

from fp_case_store import FalsePositiveCaseStore
from react_web_shell import create_app

from .test_react_web_shell_e2e import _start_api


pytestmark = [pytest.mark.e2e, pytest.mark.react_default_locale]
ROOT = Path(__file__).resolve().parents[2]


def test_real_external_detector_attribution_selects_target_and_saves_evidence(tmp_path, monkeypatch):
    if not (ROOT / "web" / "dist" / "index.html").is_file():
        pytest.skip("build React before running the browser test")
    from playwright.sync_api import expect, sync_playwright
    from test_react_detector_attribution import make_yolov8_checkpoint, png_bytes

    checkpoint = make_yolov8_checkpoint(tmp_path)
    monkeypatch.setenv("LV_CASES_DIR", str(tmp_path / "cases"))
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("LV_OUTPUT_DIR", str(tmp_path / "output"))
    source_bytes = png_bytes()
    mask_bytes = png_bytes(mask=True)
    source_sha = hashlib.sha256(source_bytes).hexdigest()
    mask_sha = hashlib.sha256(mask_bytes).hexdigest()
    store = FalsePositiveCaseStore()
    source = store.ingest(source_bytes, "工站原圖.png", "original")
    case = store.create(source, "外部偵測框歸因")
    references = tmp_path / "normal-references"
    references.mkdir()
    (references / "reference.png").write_bytes(png_bytes(size=(72, 48)))

    def embed(image):
        return np.asarray(image.convert("RGB"), dtype=np.float32).mean(axis=(0, 1))

    server, thread, url = _start_api(create_app(
        model_catalog=lambda: [], case_search_model_provider=lambda: (
            {"model": "fixture-appearance", "checkpoint_sha256": "1" * 64}, embed,
        ),
    ))
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 1050}, accept_downloads=True)
            page.set_default_timeout(10_000)
            upload = page.request.post(f"{url}/api/v1/external-model-assets?filename=trusted-fixture.pt",
                                       data=checkpoint.read_bytes(), headers={"content-type": "application/octet-stream"})
            assert upload.ok, upload.text()
            sha = upload.json()["sha256"]
            inspect = page.request.post(f"{url}/api/v1/external-model-assets/{sha}/inspect", data={
                "runtime_id": "legacy-8.3.203", "trusted": True, "head_path": "one_to_many",
            }, timeout=65_000)
            assert inspect.ok, inspect.text()
            config = {**inspect.json()["inspection"]["default_config"], "input_size": [64, 64], "threshold": 0.0, "max_detections": 10}
            profile = page.request.post(f"{url}/api/v1/external-model-profiles", data={
                "name": "固定 YOLOv8 工站", "asset_sha256": sha, "config": config,
            })
            assert profile.ok, profile.text()

            page.goto(f"{url}/?inv_case={case['id']}")
            expect(page.get_by_test_id("fp-case-title-readback")).to_have_text("外部偵測框歸因")
            run_action = page.get_by_test_id("fp-run-external-model")
            expect(run_action).to_be_enabled()
            with page.expect_response(re.compile(r"/external-runs$"), timeout=65_000) as running:
                run_action.click()
            assert running.value.ok, running.value.text()
            run = running.value.json()["run"]
            target = run["prediction"]["detections"][0]
            post_jobs = []
            page.on("request", lambda request: post_jobs.append(request)
                    if request.method == "POST" and request.url.endswith("/detector-attribution/jobs") else None)
            with page.expect_response(re.compile(r"/external-runs/.+/target$")) as binding:
                page.get_by_test_id("fp-analyze-detection-0").click()
            assert binding.value.ok, binding.value.text()
            link = binding.value.json()
            diagnostics = page.get_by_test_id("detector-attribution-workspace")
            expect(diagnostics.get_by_test_id("detector-attribution-target")).to_contain_text("固定 YOLOv8 工站 · v1")
            expect(diagnostics.get_by_test_id("detector-attribution-target")).to_contain_text(f"{target['class']} · #{target['output_index']}")
            expect(diagnostics.get_by_role("img", name="工站原圖.png")).to_be_visible()
            expect(diagnostics.get_by_role("checkbox", name="同時執行多比例遮擋與隨機對照")).to_be_checked()
            assert post_jobs == []
            assert parse_qs(urlparse(page.url).query)["diagnostic_item"] == [link["item_id"]]

            method = diagnostics.get_by_role("combobox", name="熱圖方式")
            method.select_option("signed")
            diagnostics.get_by_text("定位真值與進階檢查", exact=True).click()
            diagnostics.get_by_role("combobox", name="遮擋比例").select_option("small")
            diagnostics.get_by_role("spinbutton", name="隨機對照數").fill("1")
            diagnostics.get_by_label("對齊原圖的瑕疵遮罩（選填）").set_input_files({
                "name": "mask.png", "mimeType": "image/png", "buffer": mask_bytes,
            })
            analyze = diagnostics.get_by_role("button", name="分析所選框")
            expect(analyze).to_be_enabled()
            with page.expect_response(re.compile(r"/detector-attribution/jobs$")) as starting:
                analyze.click()
            assert starting.value.ok, starting.value.text()
            request = starting.value.request.post_data_json
            assert request["method"] == "signed" and request["fractions"] == [0.02, 0.05, 0.1]
            assert request["controls"] == 1 and request["scalar"] == "confidence" and not request["randomization"]
            expect(diagnostics.get_by_test_id("detector-attribution-job-state")).to_contain_text("已完成", timeout=150_000)
            expect(diagnostics.get_by_role("img", name="實際模型輸入")).to_be_visible()
            expect(diagnostics.get_by_role("img", name="指定框分數的模型歸因")).to_be_visible()
            expect(diagnostics.get_by_test_id("detector-attribution-recipe")).to_contain_text(mask_sha)
            expect(diagnostics.get_by_test_id("detector-attribution-localization")).to_contain_text("定位真值對照")

            opacity = diagnostics.get_by_role("slider", name="熱圖透明度", exact=False)
            opacity.fill("0.65")
            expect(diagnostics.get_by_role("img", name="指定框分數的模型歸因")).to_have_attribute("src", re.compile(r"overlay\.png\?opacity=0\.65$"))
            method.select_option("positive")
            expect(diagnostics.get_by_test_id("detector-attribution-stale")).to_be_visible()
            with page.expect_download() as archive_download:
                diagnostics.get_by_role("link", name="下載完整熱圖證據包").click()
            with zipfile.ZipFile(archive_download.value.path()) as archive:
                expected_assets = {"source.png", "model_input.png", "overlay.png", "maps.npz", "attribution.json", "localization_mask.png"}
                assert expected_assets.issubset(archive.namelist())
                report = json.loads(archive.read("attribution.json"))
                assert report["source_sha256"] == source_sha and report["run_id"] == run["id"]
                assert report["target"]["output_index"] == target["output_index"]
                assert report["deployment_detection"]["class"] == target["class"]
                assert report["localization_mask"]["source_sha256"] == mask_sha
                if report["localization"]["status"] == "measured":
                    expect(diagnostics.get_by_test_id("detector-attribution-localization")).to_contain_text("命中定位")
                else:
                    assert report["localization"]["reason"] == "mask 無前景或沒有正向 attribution"
                    expect(diagnostics.get_by_test_id("detector-attribution-localization")).to_contain_text("此次熱圖沒有正向歸因")

            assert not any(row.get("role") == "model_attribution" for row in store.load(case["id"])["evidence"])
            with page.expect_response(re.compile(r"/detector-attribution/jobs/.+/evidence$")) as publishing:
                diagnostics.get_by_role("button", name="保存歷史分析為案件證據").click()
            assert publishing.value.ok, publishing.value.text()
            evidence_id = publishing.value.json()["evidence_id"]
            expect(diagnostics.get_by_text("已保存為案件證據", exact=False)).to_contain_text(evidence_id)
            assert any(row["id"] == evidence_id for row in store.load(case["id"])["evidence"])
            page.reload()
            expect(diagnostics.get_by_text("已保存為案件證據", exact=False)).to_contain_text(evidence_id)
            diagnostics_url = page.url
            diagnostics.get_by_role("button", name="LV 輔助對照").click()
            diagnostics.get_by_role("button", name="以此區域找對照").click()
            expect(page.get_by_role("heading", name="找對照", exact=True)).to_be_visible()
            expect(page.get_by_test_id(f"fp-region-tab-{link['item_id']}")).to_have_attribute("aria-current", "step")

            page.goto(diagnostics_url)
            heatmap = diagnostics.get_by_test_id("detector-heatmap-comparison")
            heatmap.get_by_text("圈選熱圖中的可疑區域找對照", exact=True).click()
            stage = heatmap.get_by_test_id("detector-heatmap-roi-stage")
            stage.scroll_into_view_if_needed()
            expect(heatmap.get_by_role("spinbutton", name="ROI x1")).to_be_enabled()
            bounds = stage.bounding_box()
            assert bounds and bounds["width"] / bounds["height"] == pytest.approx(2.0, abs=0.02)
            coordinates = [0.19, 0.23, 0.44, 0.64]
            page.mouse.move(bounds["x"] + coordinates[0] * bounds["width"], bounds["y"] + coordinates[1] * bounds["height"])
            page.mouse.down()
            page.mouse.move(bounds["x"] + coordinates[2] * bounds["width"], bounds["y"] + coordinates[3] * bounds["height"], steps=8)
            page.mouse.up()
            expect(heatmap.get_by_test_id("detector-heatmap-roi-outline")).to_be_visible()
            drawn = [float(heatmap.get_by_role("spinbutton", name=f"ROI {axis}").input_value())
                     for axis in ("x1", "y1", "x2", "y2")]
            assert drawn == pytest.approx(coordinates, abs=0.004)
            assert len(store.load(case["id"])["items"]) == 1
            with page.expect_response(re.compile(r"/detector-attribution/jobs/.+/comparison-region$")) as preparing:
                heatmap.get_by_role("button", name="從此區域找同類案例").click()
            assert preparing.value.ok, preparing.value.text()
            prepared = preparing.value.json()
            assert prepared["item_id"] != link["item_id"] and prepared["attribution_evidence_id"] == evidence_id
            expect(page.get_by_role("combobox", name="搜尋起點區域")).to_have_value(prepared["item_id"])
            expect(page.get_by_test_id("fp-search-heatmap-context")).to_contain_text(evidence_id)
            opened_case = store.load(case["id"])
            assert opened_case["searches"] == []
            assert opened_case["items"][0]["roi"] == target["box"]
            assert opened_case["items"][1]["roi"] == drawn and opened_case["items"][1]["origin"] == "cam_region"
            page.get_by_role("textbox", name="正常對照資料夾（可留空）").fill(str(references))
            with page.expect_response(re.compile(r"/fp-cases/[^/]+/searches$")) as searching:
                page.get_by_role("button", name="找對照案例").click()
            assert searching.value.ok, searching.value.text()
            finished = store.load(case["id"])
            search = next(row for row in finished["searches"] if row["id"] == searching.value.json()["search_id"])
            assert search["query_item_id"] == prepared["item_id"] and search["query_roi"] == drawn
            assert search["query_sha256"] == source_sha and search["attribution_evidence_id"] == evidence_id
            assert search["region_evidence_id"] == prepared["region_evidence_id"]
            candidates = [row for row in finished["evidence"] if row.get("search_id") == search["id"]]
            assert candidates and all(row["attribution_evidence_id"] == evidence_id for row in candidates)
            page.reload()
            expect(page.get_by_role("combobox", name="搜尋起點區域")).to_have_value(prepared["item_id"])
            expect(page.get_by_test_id("fp-search-saved-heatmap-context")).to_contain_text(evidence_id)
            assert len(post_jobs) == 1
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
