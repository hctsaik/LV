"""Saved dataset evidence review through the real LV browser and preparation API."""
from __future__ import annotations

import json
from io import BytesIO
from urllib.parse import urlencode
from zipfile import ZipFile

import pytest
from PIL import Image

from fp_case_store import FalsePositiveCaseStore
from react_web_shell import create_app
from .test_react_web_shell_e2e import ROOT, _start_api


pytestmark = [pytest.mark.e2e, pytest.mark.react_default_locale]


def png(color):
    output = BytesIO()
    Image.new("RGB", (48, 30), color).save(output, format="PNG")
    return output.getvalue()


def review_dataset():
    normal = png("teal")
    contents = BytesIO()
    with ZipFile(contents, "w") as archive:
        archive.writestr("01-正常.png", normal)
        archive.writestr("01-正常.txt", "")
        archive.writestr("02-瑕疵.png", png("maroon"))
        archive.writestr("02-瑕疵.txt", "0 .5 .5 .4 .4")
        archive.writestr("03-重複.png", normal)
    return contents.getvalue()


def test_saved_evaluation_requires_review_and_invalidates_prepared_snapshot(tmp_path, monkeypatch):
    if not (ROOT / "web" / "dist" / "index.html").is_file():
        pytest.skip("build React before running the browser test")
    from playwright.sync_api import expect, sync_playwright

    monkeypatch.setenv("LV_CASES_DIR", str(tmp_path / "cases"))
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    store = FalsePositiveCaseStore()
    case = store.create(store.ingest(png("silver"), "報案.png", "original"), "評估人工真值")
    server, thread, url = _start_api(create_app(model_catalog=lambda: []))
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1350, "height": 950})
            page.goto(f"{url}/?{urlencode({'inv_case': case['id']})}")
            review = page.get_by_test_id("reference-dataset-evaluation")
            expect(review).to_contain_text("請先在「調查資料庫」上傳並儲存評估圖片與人工標註")

            previews = f"{url}/api/v1/fp-reference-datasets/previews"
            preview = page.request.post(previews, multipart={
                "files": {"name": "評估樣本.zip", "mimeType": "application/zip", "buffer": review_dataset()},
                "options": json.dumps({"annotation_role": "ground_truth", "class_map": {"0": "刮痕"}}),
            })
            assert preview.ok, preview.text()
            saved = page.request.post(f"{previews}/{preview.json()['preview_id']}", data={"name": "已儲存正常與瑕疵"})
            assert saved.ok, saved.text()
            dataset_id = saved.json()["id"]
            endpoint = f"{url}/api/v1/fp-reference-datasets/{dataset_id}/evaluation-manifest"

            review.get_by_role("button", name="重新整理資料集").click()
            expect(review.get_by_test_id("reference-evaluation-dataset")).to_have_value(dataset_id)
            image = review.get_by_test_id("reference-evaluation-preview")
            expect(image).to_have_attribute("alt", "01-正常.png")
            expect(image).to_have_js_property("naturalWidth", 48)
            expect(review.get_by_label("整張圖片真值")).to_have_value("")
            expect(review.get_by_label("已人工檢查整張圖片")).not_to_be_checked()
            review.get_by_label("常用覆核者（新圖片預填）").fill("工程師甲")
            expect(review.get_by_label("本張覆核者")).to_have_value("工程師甲")
            review.get_by_label("整張圖片真值").select_option("normal")
            review.get_by_label("已人工檢查整張圖片").check()
            review.get_by_label("已確認整張框標註完整").check()
            review.get_by_label("本張批次／群組").fill("lot-1")
            prepare = review.get_by_test_id("prepare-reference-evaluation")
            expect(prepare).to_be_disabled()
            review.get_by_role("button", name="保存並看下一張").click()
            expect(image).to_have_attribute("alt", "02-瑕疵.png")
            expect(review.get_by_label("已確認整張框標註完整")).not_to_be_checked()
            expect(review.get_by_label("本張覆核者")).to_have_value("工程師甲")

            review.get_by_role("radio", name="表格編輯").check()
            table = review.get_by_test_id("reference-evaluation-table")
            expect(table.get_by_label("01-正常.png 真值")).to_have_value("normal")
            expect(table.get_by_label("01-正常.png 批次／群組")).to_have_value("lot-1")
            expect(table.get_by_label("納入 03-重複.png")).not_to_be_checked()
            table.get_by_label("02-瑕疵.png 真值").select_option("defect")
            table.get_by_label("已人工確認 02-瑕疵.png").check()
            table.get_by_label("02-瑕疵.png 覆核者").fill("工程師乙")
            table.get_by_label("02-瑕疵.png 框標註完整").check()
            table.get_by_label("02-瑕疵.png 批次／群組").fill("lot-2")

            with page.expect_response(endpoint) as regression:
                prepare.click()
            response = regression.value
            assert response.ok, response.text()
            prepared = review.get_by_test_id("reference-evaluation-prepared")
            expect(prepared).to_contain_text("共 2 張圖片")
            entries = response.json()["manifest"]["items"]
            assert [(item["truth"], item["reviewer"], item["group_id"]) for item in entries] == [
                ("normal", "工程師甲", "lot-1"), ("defect", "工程師乙", "lot-2"),
            ]
            assert entries[0]["boxes"] == []
            assert len(entries[1]["boxes"]) == 1
            assert all("path" not in item for item in entries)
            assert str(tmp_path) not in response.text()

            review.get_by_label("評估用途").select_option("independent")
            expect(prepared).to_have_count(0)
            with page.expect_response(endpoint) as rejected:
                prepare.click()
            assert not rejected.value.ok
            expect(review.get_by_role("alert")).to_contain_text("獨立")
            review.get_by_label("確認未用於訓練、選樣或調整門檻").check()
            review.get_by_label("獨立切分依據").fill("未用於開發的另一批次")
            with page.expect_response(endpoint) as independent:
                prepare.click()
            assert independent.value.ok, independent.value.text()
            assert independent.value.request.post_data_json["split_basis"] == "未用於開發的另一批次"
            expect(prepared).to_be_visible()

            review.get_by_role("radio", name="逐張看圖確認").check()
            expect(review.get_by_label("本張覆核者")).to_have_value("工程師乙")
            review.get_by_label("本張覆核者").fill("工程師丙")
            expect(prepared).to_have_count(0)
            expect(prepare).to_be_disabled()
            review.get_by_role("button", name="保存本張確認").click()
            with page.expect_response(endpoint) as revised:
                prepare.click()
            assert revised.value.ok, revised.value.text()
            assert revised.value.json()["manifest"]["items"][1]["reviewer"] == "工程師丙"
            expect(prepared).to_be_visible()
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
