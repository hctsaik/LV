"""Browser upload, save and case intake on the real local API and React bundle."""
from __future__ import annotations

import io
import re
import zipfile

import pytest
from PIL import Image

from react_web_shell import create_app
from .test_react_web_shell_e2e import ROOT, _start_api


pytestmark = [pytest.mark.e2e, pytest.mark.react_default_locale]


def _png(color):
    output = io.BytesIO()
    Image.new("RGB", (32, 16), color).save(output, format="PNG")
    return output.getvalue()


def test_reference_dataset_upload_and_import_into_new_and_existing_case(tmp_path, monkeypatch):
    if not (ROOT / "web" / "dist" / "index.html").is_file():
        pytest.skip("build React before running the browser test")
    from playwright.sync_api import expect, sync_playwright

    monkeypatch.setenv("LV_CASES_DIR", str(tmp_path / "cases"))
    monkeypatch.setenv("LV_OUTPUT_DIR", str(tmp_path / "output"))
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("NATIVEAPP_APP_ID", raising=False)
    entries = {"camA/part.png": _png("red"), "camA/part.txt": b"0 .5 .5 .5 .5", "camB/part.png": _png("blue")}
    bundle = io.BytesIO()
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    server, thread, url = _start_api(create_app(model_catalog=lambda: []))
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1400, "height": 1000})
            page.goto(url)
            page.get_by_role("button", name="功能地圖").click()
            page.get_by_test_id("open-fp-cases").click()
            page.get_by_text("調查資料庫", exact=True).click()
            library = page.get_by_test_id("reference-dataset-library")
            library.get_by_label("圖片與紀錄").set_input_files({
                "name": "fixture.zip", "mimeType": "application/zip", "buffer": bundle.getvalue(),
            })
            library.get_by_label("資料集名稱").fill("套件瀏覽器資料")
            library.get_by_label(re.compile("^紀錄角色")).select_option("ground_truth")
            library.get_by_text("類別對應", exact=True).click()
            library.get_by_label("LV 類別名稱").fill("scratch")
            library.get_by_test_id("preview-reference-dataset").click()
            preview = library.get_by_test_id("reference-dataset-preview")
            expect(preview).to_contain_text("配對成功")
            expect(preview).to_contain_text("缺紀錄")
            expect(preview.locator("img")).to_have_js_property("naturalWidth", 32)
            list_url = f"{url}/api/v1/fp-reference-datasets"
            assert page.request.get(list_url).json()["items"] == []
            library.get_by_label("框格式").select_option("xyxy")
            expect(library.get_by_test_id("save-reference-dataset")).to_be_disabled()
            library.get_by_label("框格式").select_option("cxcywh")
            library.get_by_test_id("save-reference-dataset").click()
            expect(library.get_by_role("status")).to_contain_text("已保存 套件瀏覽器資料")
            dataset = page.request.get(list_url).json()["items"][0]

            page.get_by_text("批次收案／由資料集建立案件", exact=True).click()
            intake = page.get_by_test_id("reference-dataset-intake")
            intake.get_by_test_id("intake-reference-dataset").select_option(dataset["id"])
            intake.get_by_label("本批案件名稱").fill("瀏覽器批次案件")
            with page.expect_response(lambda response: response.url.endswith("/intake")) as grouped:
                intake.get_by_test_id("confirm-reference-dataset-intake").click()
            assert grouped.value.ok, grouped.value.text()
            record = grouped.value.json()["cases"][0]
            expect(page.get_by_test_id("fp-case-title-readback")).to_have_text("瀏覽器批次案件")
            assert len(record["sources"]) == 2 and record["items"][0]["origin"] == "imported_ground_truth"
            assert record["items"][0]["review"]["verdict"] == "pending"

            page.reload()
            expect(page.get_by_test_id("fp-case-title-readback")).to_have_text("瀏覽器批次案件")
            page.get_by_text("補入多張圖片／匯入紀錄", exact=True).click()
            intake.get_by_test_id("intake-reference-dataset").select_option(dataset["id"])
            intake.get_by_label("本批影像來源").select_option("screenshot")
            with page.expect_response(lambda response: response.url.endswith("/intake")) as appended:
                intake.get_by_test_id("confirm-reference-dataset-intake").click()
            assert appended.value.ok, appended.value.text()
            updated = appended.value.json()["cases"][0]
            assert updated["id"] == record["id"] and updated["revision"] == record["revision"] + 1
            assert [source["kind"] for source in updated["sources"]] == ["original", "original", "screenshot", "screenshot"]
            assert all(item["review"]["verdict"] == "pending" for item in updated["items"])
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
