"""Saved LV case links restore the case, source, and reviewed region."""

import io
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

import pytest
from PIL import Image

from fp_case_store import FalsePositiveCaseStore
from react_web_shell import create_app

from .test_react_web_shell_e2e import _start_api


pytestmark = [pytest.mark.e2e, pytest.mark.react_default_locale]
ROOT = Path(__file__).resolve().parents[2]


def _image_bytes(color):
    buffer = io.BytesIO()
    Image.new("RGB", (32, 32), color).save(buffer, format="PNG")
    return buffer.getvalue()


def test_legacy_case_link_loads_exact_saved_case_and_recovers_unavailable_links(tmp_path, monkeypatch):
    if not (ROOT / "web" / "dist" / "index.html").is_file():
        pytest.skip("build React before running the browser test")
    from playwright.sync_api import expect, sync_playwright

    monkeypatch.setenv("LV_CASES_DIR", str(tmp_path / "cases"))
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("LV_OUTPUT_DIR", str(tmp_path / "output"))
    store = FalsePositiveCaseStore()
    screenshot = store.ingest(_image_bytes("gray"), "capture.png", "screenshot")
    original = store.ingest(_image_bytes("white"), "inspection.png", "original")
    case = store.create(screenshot, "既有檢驗案件")
    store.add_source(case, original)
    first_region = store.add_region(case, screenshot["id"], [0.1, 0.1, 0.3, 0.3], "初步覆核")
    region = store.add_region(case, original["id"], [0.5, 0.4, 0.7, 0.8], "正式覆核")
    case = store.save(case)
    other = store.create(store.ingest(_image_bytes("black"), "other.png", "original"), "較新但非目標案件")
    database_before = store.db.read_bytes()

    server, thread, url = _start_api(create_app(model_catalog=lambda: []))
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page()
            title = page.get_by_test_id("fp-case-title-readback")
            region_tab = page.get_by_test_id(f"fp-region-tab-{region['id']}")
            source = page.get_by_test_id(f"fp-source-{original['id']}")
            queries = {"inv_case": case["id"], "inv_source": original["id"], "inv_item": region["id"]}
            case_requests = []
            page.on("request", lambda request: case_requests.append(request) if "/api/v1/fp-cases" in request.url else None)

            page.goto(f"{url}/?{urlencode({**queries, 'campaign': 'keep', 'inv_workspace': '../outside'})}")
            expect(title).to_have_text("既有檢驗案件")
            expect(source).to_have_attribute("aria-pressed", "true")
            expect(region_tab).to_have_attribute("aria-current", "step")
            expect(page.get_by_test_id("fp-source-image")).to_have_attribute("alt", "原圖 inspection.png")
            expect(page.get_by_test_id("fp-selected-region-roi").locator("rect")).to_have_attribute("x", "0.5")
            assert parse_qs(urlparse(page.url).query)["campaign"] == ["keep"]
            page.reload()
            expect(region_tab).to_have_attribute("aria-current", "step")

            diagnostic_query = urlencode({"diagnostic_case": case["id"], "diagnostic_item": region["id"]})
            page.goto(f"{url}/?{diagnostic_query}")
            diagnostics = page.get_by_test_id("detector-attribution-workspace")
            expect(diagnostics.get_by_role("heading", name="外部 YOLO 模型診斷")).to_be_visible()
            expect(diagnostics.get_by_role("img", name="inspection.png")).to_be_visible()
            expect(diagnostics.get_by_test_id("detector-attribution-unavailable")).to_be_visible()
            expect(diagnostics.get_by_role("button", name="分析所選框")).to_have_count(0)
            diagnostics.get_by_role("button", name="返回原案件").click()
            expect(title).to_have_text("既有檢驗案件")
            expect(source).to_have_attribute("aria-pressed", "true")
            expect(region_tab).to_have_attribute("aria-current", "step")
            assert parse_qs(urlparse(page.url).query) == {key: [value] for key, value in queries.items()}

            unknown_target = urlencode({"inv_case": case["id"], "inv_item": "i_0123456789ab", "inv_source": "s_0123456789ab"})
            page.goto(f"{url}/?{unknown_target}")
            expect(title).to_have_text("既有檢驗案件")
            expect(page.get_by_test_id(f"fp-region-tab-{first_region['id']}")).to_have_attribute("aria-current", "step")

            page.goto(f"{url}/?inv_case=case_0000000000000000&campaign=keep")
            expect(page.get_by_test_id("fp-case-error")).to_have_text("無法從連結開啟案件。請從左側選擇已保存的案件。")
            page.get_by_test_id(f"fp-open-case-{other['id']}").click()
            expect(title).to_have_text("較新但非目標案件")
            assert parse_qs(urlparse(page.url).query)["inv_case"] == [other["id"]]
            assert parse_qs(urlparse(page.url).query)["campaign"] == ["keep"]

            requests_before = len(case_requests)
            page.goto(f"{url}/?inv_case=../outside&unknown=1", wait_until="networkidle")
            expect(page.get_by_role("main", name="資料探索", exact=True)).to_be_visible()
            assert len(case_requests) == requests_before
            assert case_requests and all(request.method == "GET" for request in case_requests)
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=5)

    assert store.db.read_bytes() == database_before
