"""Real browser verification for case region correction and recovery."""
from __future__ import annotations

import io
from urllib.parse import urlencode

import pytest
from PIL import Image

from fp_case_report import upsert_claim
from fp_case_review import review_candidate
from fp_case_store import FalsePositiveCaseStore
from react_web_shell import create_app
from .test_react_web_shell_e2e import ROOT, _start_api


pytestmark = [pytest.mark.e2e, pytest.mark.react_default_locale]


def image_bytes():
    stream = io.BytesIO()
    Image.new("RGB", (96, 64), (85, 31, 120)).save(stream, format="PNG")
    return stream.getvalue()


def test_draw_and_correct_region_withdraw_candidate_restore_pending(tmp_path, monkeypatch):
    if not (ROOT / "web" / "dist" / "index.html").is_file():
        pytest.skip("build React before running the browser test")
    from playwright.sync_api import expect, sync_playwright

    monkeypatch.setenv("LV_CASES_DIR", str(tmp_path / "cases"))
    monkeypatch.setenv("LV_OUTPUT_DIR", str(tmp_path / "output"))
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("NATIVEAPP_APP_ID", raising=False)
    store = FalsePositiveCaseStore()
    source = store.ingest(image_bytes(), "原圖.png", "original")
    case = store.create(source, "瀏覽器區域修正")
    item = store.add_region(case, source["id"], [.1, .1, .7, .7], "原始瑕疵")
    store.review_region(case, item["id"], "defect", "原覆核者", "原判斷")
    claim = upsert_claim(case, "fact", "引用舊區域", [item["evidence_id"]])
    reference = store.ingest(image_bytes(), "對照.png", "reference")
    candidate = {"id": "candidate_fixture", "source": reference, "roi": [.2, .2, .8, .8], "similarity": .9,
                 "evidence_id": item["evidence_id"], "reference_category": "normal", "label_status": "supplied_folder_label",
                 "reason": "對照原因"}
    case["candidates"].append(candidate)
    review_candidate(case, candidate["id"], "normal", "原候選覆核", "原候選依據")
    case = store.save(case)
    query = urlencode({"inv_case": case["id"], "inv_item": item["id"]})
    path = f"/api/v1/fp-cases/{case['id']}"
    server, thread, url = _start_api(create_app(model_catalog=lambda: []))
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1400, "height": 1200})
            page.goto(f"{url}/?{query}")
            expect(page.get_by_test_id("fp-case-title-readback")).to_have_text(case["title"])
            page.get_by_role("button", name="在影像上框選 ROI").click()
            image = page.get_by_test_id("fp-source-image")
            image.scroll_into_view_if_needed()
            bounds = image.bounding_box()
            assert bounds
            page.mouse.move(bounds["x"] + .25 * bounds["width"], bounds["y"] + .3 * bounds["height"])
            page.mouse.down()
            page.mouse.move(bounds["x"] + .8 * bounds["width"], bounds["y"] + .9 * bounds["height"], steps=5)
            page.mouse.up()
            expect(page.get_by_test_id("fp-drawn-region-roi")).to_be_visible()

            editor = page.get_by_test_id("case-region-revision-editor")
            editor.get_by_text("修正／撤回這個區域", exact=True).click()
            expect(editor.get_by_test_id("save-region-revision")).to_be_disabled()
            editor.get_by_label("修正類別／爭議名稱").fill("重畫瑕疵")
            editor.get_by_label("修正／撤回原因").fill("框選較完整範圍")
            editor.get_by_label("使用上方最新圈選範圍").check()
            with page.expect_response(lambda response: response.url.endswith(f"/regions/{item['id']}/revision")) as changed:
                editor.get_by_test_id("save-region-revision").click()
            assert changed.value.ok, changed.value.text()
            current = changed.value.json()["case"]
            assert current["items"][0]["roi"] == pytest.approx([.25, .3, .8, .9], abs=.035)
            assert current["items"][0]["review"]["verdict"] == "pending"
            expect(page.get_by_test_id(f"fp-claim-{claim['id']}")).to_contain_text("請重新核對")

            editor.get_by_label("修正／撤回原因").fill("改由新的影像追查")
            editor.get_by_test_id("withdraw-region").click()
            expect(page.get_by_test_id(f"fp-region-tab-{item['id']}")).to_have_count(0)
            page.goto(f"{url}/?{query}")
            expect(page.get_by_test_id("fp-case-title-readback")).to_have_text(case["title"])
            expect(page.get_by_test_id(f"fp-region-tab-{item['id']}")).to_have_count(0)
            assert page.request.get(f"{url}{path}/regions/{item['id']}/detector-attribution").status == 404

            candidate_row = page.get_by_test_id(f"fp-candidate-review-{candidate['id']}")
            candidate_row.get_by_text("修正／撤回候選", exact=True).click()
            candidate_row.get_by_label("修正／撤回原因").fill("須由第二位覆核者確認")
            candidate_row.get_by_test_id("withdraw-candidate").click()
            expect(candidate_row).to_have_count(0)
            withdrawn = page.get_by_test_id("withdrawn-case-regions")
            withdrawn.get_by_text("已撤回區域與候選", exact=True).click()
            withdrawn.get_by_label("恢復項目").select_option(label="候選 · 對照.png · candidate_fixture")
            withdrawn.get_by_label("恢復原因").fill("新增獨立覆核")
            withdrawn.get_by_test_id("restore-case-region").click()
            expect(candidate_row.get_by_label("候選 對照.png 覆核結果")).to_have_value("pending")
            withdrawn.get_by_label("恢復原因").fill("重新檢視實體")
            withdrawn.get_by_test_id("restore-case-region").click()
            expect(page.get_by_test_id(f"fp-region-tab-{item['id']}")).to_be_visible()
            latest = page.request.get(f"{url}{path}").json()
            assert latest["items"][0]["review"]["verdict"] == "pending"
            assert latest["region_history"][0]["item"]["review"]["reviewer"] == "原覆核者"
            assert [row["operation"] for row in latest["region_history"]] == ["revise", "withdraw", "withdraw", "restore", "restore"]
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
