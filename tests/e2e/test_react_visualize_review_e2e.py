"""Visible review tools use the current detector run and real review engines."""

import re
from pathlib import Path

import pytest

from react_web_shell import create_app
from sample_data import ensure_detection_sample

from .test_react_web_shell_e2e import _start_api, _worker_fixture_model

pytestmark = [pytest.mark.e2e, pytest.mark.react_default_locale]
ROOT = Path(__file__).resolve().parents[2]


def test_visualize_detector_review_and_mode_undo(tmp_path, monkeypatch):
    if not (ROOT / "web" / "dist" / "index.html").is_file():
        pytest.skip("build React before the browser test")
    from playwright.sync_api import expect, sync_playwright

    train = ensure_detection_sample(tmp_path / "train", n=12)
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    label = (train / "labels" / "img_00.txt").read_text().strip()
    (predictions / "img_00.txt").write_text(f"{label} 0.30\n", encoding="utf-8")
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("LV_SIGNAL_GATE_CONFIG", str(tmp_path / "signal.json"))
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

            page.get_by_role("button", name="體檢卡", exact=True).click()
            page.get_by_role("spinbutton", name="人類一致性（%）").fill("50")
            page.get_by_role("button", name="計算體檢卡").click()
            expect(page.get_by_role("heading", name="H2", exact=False)).to_be_visible()
            with page.expect_download() as health:
                page.get_by_role("button", name="下載體檢卡 HTML").click()
            assert health.value.suggested_filename == "healthcard.html"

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
