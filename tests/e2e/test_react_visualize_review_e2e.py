"""Visible review tools use the current detector run and real review engines."""

import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pytest

from react_web_shell import create_app
from sample_data import ensure_detection_sample

from .test_react_web_shell_e2e import _start_api, _worker_fixture_model

pytestmark = [pytest.mark.e2e, pytest.mark.react_default_locale]
ROOT = Path(__file__).resolve().parents[2]


def test_object_prediction_queue_curates_the_original_separately_from_an_object(tmp_path, monkeypatch):
    if not (ROOT / "web" / "dist" / "index.html").is_file():
        pytest.skip("build React before the browser test")
    from playwright.sync_api import expect, sync_playwright

    train = ensure_detection_sample(tmp_path / "train", n=4)
    original = train / "images" / "img_00.png"
    label_path = train / "labels" / "img_00.txt"
    first_box = label_path.read_text().strip()
    label_path.write_text(f"{first_box}\n1 0.85 0.85 0.10 0.10\n", encoding="utf-8")
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    (predictions / "img_00.txt").write_text(f"{first_box} 0.30\n", encoding="utf-8")
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("LV_OUTPUT_DIR", str(tmp_path / "output"))
    monkeypatch.setenv("CIM_LOG_DIR", str(tmp_path / "labeling"))

    def object_loader(_model, **_options):
        def embed(crop):
            return np.asarray(crop.convert("RGB"), dtype=np.float32).mean(axis=(0, 1)) / 255.0
        return embed

    app = create_app(model_catalog=lambda: ["fixture-model"], model_loader=_worker_fixture_model,
                     object_model_loader=object_loader)
    server, thread, url = _start_api(app)
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 1000})
            page.goto(url, wait_until="networkidle")
            page.get_by_test_id("analysis-mode").select_option("detector")
            page.get_by_test_id("detector-unit").select_option("object")
            page.locator("#folder-path").fill(str(train))
            page.get_by_role("button", name="加入資料夾", exact=True).click()
            page.get_by_test_id("projection-pca").check()
            page.get_by_test_id("projection-sumap").uncheck()
            page.get_by_label("模型預測資料夾（選填）").fill(str(predictions))
            page.get_by_role("button", name="開始分析", exact=True).click()
            expect(page.get_by_test_id("job-status")).to_contain_text("已完成", timeout=20_000)
            points = page.get_by_test_id("embedding-point")
            expect(points).to_have_count(5)
            page.get_by_role("button", name="預測挖錯").click()
            with page.expect_response(re.compile(r"/prediction-mining$")) as mining:
                page.get_by_role("button", name="比對標註與預測").click()
            hit, = (row for row in mining.value.json()["rows"] if row["low_conf"] > 0)

            points.nth(hit["index"]).press("Enter")
            page.get_by_role("button", name="將選取項目加入策展").click()
            expect(page.get_by_text("已加入策展清單 1 筆，略過 0 筆重複項目。", exact=True)).to_be_visible()
            page.get_by_role("button", name="低信心（1）").click()
            add_queue = page.get_by_role("button", name="將此佇列加入匯出清單")
            curation_route = re.compile(r"/runs/[^/]+/curation/items$")
            with page.expect_response(curation_route) as added_queue:
                add_queue.click()
            cart = added_queue.value.json()
            assert cart["added"] == 1 and cart["total"] == 2
            manual, queued = cart["items"]
            assert manual["source"] == "manual" and manual["level"] == "object"
            assert queued["source"] == "pred_diff_low_conf" and queued["level"] == "image"
            assert queued["filename"] == original.name and queued["sha256"] == manual["sha256"]
            assert queued["id"] != manual["id"] and "bbox" not in queued
            assert queued["score"] == hit["score"]
            with page.expect_response(curation_route) as repeated:
                add_queue.click()
            assert repeated.value.json()["skipped"] == 1 and repeated.value.json()["total"] == 2

            page.get_by_test_id("open-curation").click()
            page.get_by_label("依來源篩選策展清單").select_option("pred_diff_low_conf")
            expect(page.get_by_test_id("curation-item")).to_have_count(1)
            with page.expect_download() as export:
                page.get_by_role("button", name="匯出 ZIP").click()
            with zipfile.ZipFile(io.BytesIO(export.value.path().read_bytes())) as archive:
                assert [name for name in archive.namelist() if name.startswith("images/")] == ["images/train/img_00.png"]
                assert archive.read("images/train/img_00.png") == original.read_bytes()
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=5)


def test_visualize_detector_review_and_mode_undo(tmp_path, monkeypatch):
    if not (ROOT / "web" / "dist" / "index.html").is_file():
        pytest.skip("build React before the browser test")
    from playwright.sync_api import expect, sync_playwright

    train = ensure_detection_sample(tmp_path / "train", n=12)
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    label = (train / "labels" / "img_00.txt").read_text().strip()
    (predictions / "img_00.txt").write_text(f"{label} 0.30\n", encoding="utf-8")
    (train / "scores.csv").write_text("filename,score,threshold\nimg_00.png,0.72,0.8\n", encoding="utf-8")
    calibration = tmp_path / "signal.json"
    calibration.write_text(json.dumps({
        "snr_none": 0.5, "snr_obvious": 3.0, "type_from": "label", "calibrated": True,
        "per_type": {"明點": {"snr_none": 0.65, "snr_obvious": 2.5, "n": 7}},
    }), encoding="utf-8")
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("LV_SIGNAL_GATE_CONFIG", str(calibration))
    monkeypatch.setenv("LV_OUTPUT_DIR", str(tmp_path / "output"))
    monkeypatch.setenv("CIM_LOG_DIR", str(tmp_path / "labeling"))
    app = create_app(model_catalog=lambda: ["fixture-model"], model_loader=_worker_fixture_model)
    server, thread, url = _start_api(app)
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 1000}, accept_downloads=True)
            page.set_default_timeout(10_000)
            page.goto(url, wait_until="networkidle")
            page.get_by_test_id("analysis-mode").select_option("detector")
            page.get_by_test_id("detector-unit").select_option("object")
            crop_settings = page.get_by_test_id("visualize-object-policy")
            class_source = page.get_by_test_id("visualize-class-source")
            classes_file = page.locator("#detector-classes-file")
            expect(crop_settings).to_have_count(0)
            expect(class_source.locator("summary")).to_be_visible()
            expect(classes_file).to_be_hidden()
            page.locator("#folder-path").fill(str(train))
            page.locator(".folder-input-row .add-folder").first.click()
            crop_summary = crop_settings.locator("summary")
            crop_padding = page.get_by_label("物件裁切留白")
            expect(crop_summary).to_be_visible()
            expect(crop_padding).to_be_hidden()
            crop_summary.click()
            expect(crop_padding).to_be_visible()
            crop_padding.fill("0.18")
            crop_summary.click()
            expect(crop_padding).to_be_hidden()
            crop_summary.click()
            expect(crop_padding).to_have_value("0.18")

            page.get_by_test_id("detector-unit").select_option("image")
            expect(crop_settings).to_have_count(0)
            page.get_by_label("模型預測資料夾（選填）").fill(str(predictions))
            class_source.locator("summary").click()
            expect(classes_file).to_be_visible()
            classes_file.set_input_files({
                "name": "review-classes.txt", "mimeType": "text/plain",
                "buffer": "明點\n刮痕\n".encode(),
            })
            expect(page.get_by_role("button", name="清除 review-classes.txt")).to_be_visible()
            expect(page.get_by_test_id("projection-sumap")).to_be_checked()
            page.get_by_test_id("projection-pca").check()
            expect(page.get_by_test_id("projection-sumap")).to_be_checked()
            expect(page.get_by_test_id("projection-pca")).to_be_checked()
            page.get_by_test_id("projection-sumap").uncheck()
            page.get_by_role("button", name="開始分析", exact=True).click()
            expect(page.get_by_test_id("job-status")).to_contain_text("已完成", timeout=20_000)
            expect(page.locator("#visualize-setup")).to_be_hidden()
            points = page.get_by_test_id("embedding-point")
            expect(points).to_have_count(12)
            expect(points.first).to_have_attribute("aria-label", re.compile("明點"))
            points.first.press("Enter")
            expect(page.get_by_label("下一張選取影像")).to_be_disabled()
            page.get_by_role("button", name="將選取項目加入策展").click()
            expect(page.get_by_text("已加入策展清單 1 筆，略過 0 筆重複項目。", exact=True)).to_be_visible()
            selected = page.get_by_test_id("visualize-labeling-selection")
            selected.locator("summary").click()
            selected.get_by_label("標註任務").select_option("fresh")
            selected.get_by_role("button", name="送標", exact=True).click()
            expect(selected.get_by_role("status")).to_have_text(re.compile("已送出 1 筆樣本"))
            viewer = page.get_by_test_id("visualize-labeling-viewer")
            viewer.locator("summary").click()
            viewer.get_by_label("包含已送標或已標的樣本").check()
            viewer.get_by_role("button", name="送標", exact=True).click()
            expect(viewer.get_by_role("status")).to_have_text(re.compile("已送出 1 筆樣本"))

            health_requests = []
            health_api = re.compile(r"/health-card/\d+\?")
            page.on("request", lambda request: health_requests.append(request.url) if health_api.search(request.url) else None)
            health_panel = page.get_by_role("region", name="體檢卡", exact=True)
            card = health_panel.locator(".visualize-health-summary")
            consistency = health_panel.get_by_role("spinbutton", name="人類一致性（%）")
            with page.expect_response(re.compile(r"/health-card/0\?.*&consistency=0\.9$")):
                page.get_by_role("button", name="體檢卡", exact=True).click()
            expect(card.get_by_text("90%", exact=True)).to_be_visible()
            with page.expect_response(re.compile(r"/health-card/0\?.*&consistency=0\.5$")):
                consistency.fill("50")
            expect(card.get_by_text("50%", exact=True)).to_be_visible()
            expect(page.get_by_role("heading", name="H2", exact=False)).to_be_visible()
            expect(page.get_by_text("模型分數 0.720 · 閾值 0.800", exact=True)).to_be_visible()
            expect(page.get_by_text("已校準（此類型「明點」） · 確無 0.65 · 明顯 2.5 · 校準樣本 7 筆", exact=False)).to_be_visible()
            expect(page.get_by_text("0.90 · 模型分數與閾值的距離", exact=True)).to_be_visible()
            with page.expect_download() as health:
                page.get_by_role("button", name="下載體檢卡 HTML").click()
            assert health.value.suggested_filename == "healthcard.html"
            report = Path(health.value.path()).read_text(encoding="utf-8")
            assert "模型分數 0.720 · 閾值 0.800" in report
            assert "0.900 · 模型分數與閾值的距離" in report
            assert "已校準（此類型「明點」，來源 config:type，確無 0.65，明顯 2.5，校準樣本 7 筆）" in report
            assert str(train) not in report and str(calibration) not in report
            assert len(health_requests) == 2

            delayed = []
            retry_requests = []

            def delay_or_fail_health(route):
                if "/health-card/0?" in route.request.url and route.request.url.endswith("consistency=0.51"):
                    retry_requests.append(route.request.url)
                    if len(retry_requests) == 1:
                        route.fulfill(status=503, json={"detail": "體檢卡暫時無法計算"})
                        return
                if "/health-card/0?" in route.request.url and route.request.url.endswith("consistency=0.52"):
                    delayed.append(route)
                    return
                route.continue_()

            page.route(health_api, delay_or_fail_health)
            consistency.fill("51")
            expect(health_panel.get_by_role("alert")).to_have_text("體檢卡暫時無法計算")
            health_panel.get_by_role("button", name="重試計算體檢卡").click()
            expect(card.get_by_text("51%", exact=True)).to_be_visible()
            assert len(retry_requests) == 2
            consistency.fill("")
            expect(health_panel.get_by_text("請輸入 0 到 100 的整數百分比。", exact=True)).to_be_visible()
            expect(card).to_have_count(0)
            assert len(health_requests) == 4

            with page.expect_request(re.compile(r"/health-card/0\?.*&consistency=0\.52$")):
                consistency.fill("52")
            with page.expect_response(re.compile(r"/health-card/1\?.*&consistency=0\.52$")):
                points.nth(1).press("Enter")
            expect(health_panel.get_by_role("heading", name="img_01.png", exact=True)).to_be_visible()
            expect(card.get_by_text("52%", exact=True)).to_be_visible()
            with page.expect_response(re.compile(r"/health-card/0\?.*&consistency=0\.52$")):
                delayed.pop().continue_()
            expect(card.get_by_text("52%", exact=True)).to_be_visible()
            expect(card.get_by_text("模型分數 0.720", exact=False)).to_have_count(0)
            page.unroute(health_api, delay_or_fail_health)

            page.get_by_role("button", name="多樣性選樣").click()
            page.get_by_label("策略", exact=True).select_option("hybrid")
            page.get_by_role("spinbutton", name="樣本數").fill("4")
            page.get_by_label("不確定訊號").select_option("low_conf")
            page.get_by_label("保留弱類名額").check()
            page.get_by_role("button", name="挑選樣本").click()
            expect(page.get_by_text("選出 4 筆", exact=False)).to_be_visible()
            with page.expect_download() as sample:
                page.get_by_role("button", name="下載選樣 CSV").click()
            assert sample.value.suggested_filename == "active_learning_picks.csv"

            page.get_by_role("button", name="桶① 物理可偵測性").click()
            page.get_by_role("button", name="以目前資料校準門檻").click()
            expect(page.get_by_text("已使用本機校準")).to_be_visible()
            expect(page.locator("#visualize-review-panel table tbody tr")).to_have_count(2)

            page.get_by_role("button", name="預測挖錯").click()
            page.get_by_role("button", name="比對標註與預測").click()
            page.get_by_role("button", name="低信心（1）").click()
            page.locator("#visualize-review-panel").get_by_role("button", name="img_00.png", exact=False).click()
            expect(page.get_by_role("img", name="原圖與標註、預測框")).to_be_visible()
            page.get_by_test_id("similar-start").click()
            expect(page.get_by_test_id("similar-result").first).to_be_visible()
            page.get_by_label("查重方式").select_option("embedding")
            page.get_by_role("button", name=re.compile("Scan candidates|掃描候選")).click()
            expect(page.get_by_test_id("duplicate-status")).to_contain_text("embedding")
            with page.expect_download() as plot:
                page.get_by_role("button", name="下載所有視圖 HTML").click()
            assert "Plotly.newPlot" in plot.value.path().read_text()

            page.get_by_role("button", name="展開分析設定", exact=True).click()
            page.get_by_test_id("analysis-mode").select_option("classifier")
            expect(points).to_have_count(0)
            page.get_by_role("button", name="復原上個模式與結果").click()
            expect(points).to_have_count(12)
            expect(page.get_by_test_id("analysis-mode")).to_have_value("detector")
            expect(page.get_by_label("模型預測資料夾（選填）")).to_have_value(str(predictions))
            page.reload(wait_until="networkidle")
            expect(page.get_by_test_id("analysis-mode")).to_have_value("detector")
            expect(page.get_by_label("模型預測資料夾（選填）")).to_have_value(str(predictions))
            expect(page.get_by_test_id("projection-pca")).to_be_checked()
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=5)
