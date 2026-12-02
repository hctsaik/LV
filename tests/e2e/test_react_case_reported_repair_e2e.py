"""Recover exact case image bytes and edit reported context without losing review evidence."""
from __future__ import annotations

from io import BytesIO
from urllib.parse import urlencode

import pytest
from PIL import Image

from fp_case_store import FalsePositiveCaseStore
from react_web_shell import create_app
from .test_react_web_shell_e2e import ROOT, _start_api


pytestmark = [pytest.mark.e2e, pytest.mark.react_default_locale]


def image_bytes(color):
    buffer = BytesIO()
    Image.new("RGB", (92, 63), color).save(buffer, format="PNG")
    return buffer.getvalue()


def test_report_context_conflict_and_exact_original_source_repair(tmp_path, monkeypatch):
    if not (ROOT / "web" / "dist" / "index.html").is_file():
        pytest.skip("build React before running the browser test")
    from playwright.sync_api import expect, sync_playwright

    monkeypatch.setenv("LV_CASES_DIR", str(tmp_path / "cases"))
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    store = FalsePositiveCaseStore()
    original = image_bytes("navy")
    source = store.ingest(original, "報案原圖.png", "original")
    case = store.create(source, "影像修復", "原先報案", "前版", "0.55", "score=.6")
    item = store.add_region(case, source["id"], [.2, .3, .8, .9], "待查區域")
    store.review_region(case, item["id"], "normal", "覆核者", "檢查原圖")
    case = store.save(case)
    original_evidence = list(case["evidence"])
    asset = store.image_path(source)
    asset.write_bytes(b"wrong bytes")

    server, thread, base_url = _start_api(create_app(model_catalog=lambda: []))
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1410, "height": 1000})
            query = urlencode({"inv_case": case["id"], "inv_source": source["id"], "inv_item": item["id"]})
            page.goto(f"{base_url}/?{query}")
            repair = page.get_by_test_id("fp-restore-source")
            expect(repair).to_be_visible()
            file = repair.get_by_role("button", name="驗證並修復案件圖片")
            source_path = f"{base_url}/api/v1/fp-cases/{case['id']}/sources/{source['id']}"
            with page.expect_response(lambda result: result.url == source_path + "/restore") as rejected:
                repair.get_by_label("補回原始檔案").set_input_files({
                    "name": "報案原圖.png", "mimeType": "image/png", "buffer": image_bytes("red"),
                })
                file.click()
            assert rejected.value.status == 422
            assert asset.read_bytes() == b"wrong bytes"
            expect(page.get_by_test_id("fp-case-error")).to_contain_text("SHA-256 不符")
            with page.expect_response(lambda result: result.url == source_path + "/restore") as restored:
                repair.get_by_label("補回原始檔案").set_input_files({
                    "name": "同一份原圖.png", "mimeType": "image/png", "buffer": original,
                })
                file.click()
            assert restored.value.ok and restored.value.json()["source_id"] == source["id"]
            expect(repair).to_have_count(0)
            expect(page.get_by_test_id("fp-source-image")).to_have_js_property("naturalWidth", 92)
            expect(page.get_by_test_id("fp-selected-region-roi").locator("rect")).to_have_attribute("x", "0.2")
            expect(page.get_by_test_id("fp-review-verdict")).to_have_value("normal")
            assert asset.read_bytes() == original
            assert store.load(case["id"]) == case

            context = page.get_by_test_id("fp-reported-context")
            context.get_by_text("報案資訊／模型輸出", exact=True).click()
            description = context.get_by_label("報案描述")
            expect(description).to_have_value("原先報案")
            description.fill("本頁待保存資料")
            context.get_by_label("模型版本").fill("   新版   ")
            context.get_by_label("門檻", exact=True).fill("0.67")
            context.get_by_label("原始輸出紀錄").fill("score=.74")
            context_url = f"{base_url}/api/v1/fp-cases/{case['id']}/reported-context"
            external = page.request.patch(context_url, data={
                "expected_revision": case["revision"], "description": "另一視窗先保存",
                "external_model_id": "前版", "threshold": "0.55", "raw_output": "score=.6",
            })
            assert external.ok, external.text()
            with page.expect_response(lambda result: result.url == context_url) as conflict:
                context.get_by_role("button", name="儲存報案資訊").click()
            assert conflict.value.status == 409
            expect(description).to_have_value("本頁待保存資料")
            page.get_by_role("button", name="重新載入案件").click()
            expect(page.get_by_test_id("fp-case-notice")).to_contain_text("已重新載入案件")
            expect(description).to_have_value("本頁待保存資料")
            with page.expect_response(lambda result: result.url == context_url) as saved:
                context.get_by_role("button", name="儲存報案資訊").click()
            assert saved.value.ok, saved.value.text()
            updated = store.load(case["id"])
            assert updated["description"] == "本頁待保存資料"
            assert updated["external"] == {"model_id": "新版", "threshold": "0.67", "raw_output": "score=.74",
                                           "replay_status": "not_replayed"}
            assert updated["evidence"][:len(original_evidence)] == original_evidence
            assert [row["role"] for row in updated["evidence"][-2:]] == ["reported_output", "reported_output"]
            assert updated["sources"] == case["sources"] and updated["items"] == case["items"]
            page.reload()
            expect(page.get_by_test_id("fp-source-image")).to_have_js_property("naturalWidth", 92)
            context.get_by_text("報案資訊／模型輸出", exact=True).click()
            expect(description).to_have_value("本頁待保存資料")
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
