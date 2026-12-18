from contextlib import contextmanager
from statistics import median
from time import perf_counter

import pytest
from playwright.sync_api import expect, sync_playwright

from react_web_shell import create_app
from .test_react_label_quality_e2e import (
    _cleanlab_cross_page_fixture, _cross_page_fixture_model, _source_hashes, _start_api,
    _cleanlab_yolo_fixture, _worker_object_fixture_model,
)

pytestmark = pytest.mark.e2e


@contextmanager
def workspace(tmp_path, monkeypatch, objects=False, language="en", second=False):
    if objects:
        root = _cleanlab_yolo_fixture(tmp_path)
        (root / "classes.txt").write_text("cat\ndog\nfox\n")
    else:
        root = _cleanlab_cross_page_fixture(tmp_path)
    before = _source_hashes(root)
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    def loader(model_id):
        if model_id == "separated":
            import numpy as np
            return lambda path: np.eye(3, dtype=np.float32)[int(path.parent.name == "dog")]
        return (_worker_object_fixture_model if objects else _cross_page_fixture_model)(model_id)

    app = create_app(model_catalog=lambda: ["fixture-model", "separated"] if second else ["fixture-model"],
                     model_loader=loader)
    server, thread, url = _start_api(app)
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.set_default_timeout(7000)
            setup = '{"mode":"detector","unit":"object"}' if objects else '{"mode":"classifier","unit":"image"}'
            page.add_init_script(f"localStorage.setItem('lv.interfaceLanguage.v2','{language}');"
                                 f"localStorage.setItem('lv.visualize.setup','{setup}')")
            page.goto(url, wait_until="networkidle")
            page.get_by_test_id("model-choice-fixture-model").check()
            if second:
                models = page.get_by_test_id("visualize-models")
                if not models.evaluate("el => el.open"):
                    models.locator("summary").click()
                page.get_by_test_id("model-choice-separated").check()
            models = page.get_by_test_id("visualize-models")
            if models.evaluate("element => element.open"):
                models.locator("summary").click()
            projections = page.get_by_test_id("visualize-projections").locator("summary")
            projections.click()
            page.get_by_test_id("projection-sumap").uncheck()
            page.get_by_test_id("projection-pca").check()
            projections.click()
            zh = language == "zh-Hant"
            page.get_by_label("影像資料夾" if zh else "Image folder", exact=True).fill(str(root))
            page.get_by_role("button", name="加入資料夾" if zh else "Add folder", exact=True).click()
            page.get_by_role("button", name="開始分析" if zh else "Run analysis", exact=True).click()
            expect(page.get_by_test_id("job-status")).to_contain_text("完成" if zh else "Completed", timeout=90000)
            page.locator("details.visualize-label-quality-disclosure > summary").click()
            page.get_by_test_id("label-quality-tab-suspected").click()
            expect(page.get_by_test_id("cleanlab-review-candidate")).to_have_count(4 if objects else 30)
            yield page, f"{url}/api/v1/runs/{app.state.current_run_id}/cleanlab"
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        assert _source_hashes(root) == before


def test_w6_same_page_benchmark(tmp_path, monkeypatch):
    import object_eval
    with workspace(tmp_path, monkeypatch) as (page, _):
        requests, main, evidence, rounds = [], [], [], []
        page.on("request", lambda req: requests.append(req.url) if "/cleanlab/candidates?" in req.url else None)
        monkeypatch.setattr(object_eval, "neighbor_confusion", lambda *a, **kw: pytest.fail("ranking recomputed"))
        for cycle in range(4):
            requests.clear()
            for rank in range(1, 11):
                button = page.get_by_test_id("cleanlab-start") if rank == 1 else page.get_by_role("button", name="Next", exact=True)
                start = perf_counter()
                button.click()
                page.wait_for_function("""rank => {
                    const img = document.querySelector('.cleanlab-image-art img');
                    return img?.complete && img.naturalWidth && img.src.endsWith('/images/' + (309 + rank));
                }""", arg=rank)
                elapsed = (perf_counter() - start) * 1000
                page.locator(".cleanlab-vote-counts").wait_for()
                if cycle:
                    main.append(elapsed)
                    evidence.append((perf_counter() - start) * 1000)
            page.get_by_role("button", name="Return to suspected labels").click()
            if cycle:
                rounds.append(len(requests))
        for label, values in (("image", main), ("evidence", evidence)):
            print(label, "requests", rounds, "median/p95 ms", round(median(values), 1), round(sorted(values)[-2], 1))
        assert rounds == [1, 1, 1]


def listing(page, base, **query):
    response = page.request.get(base + "/candidates", params={"model_id": "fixture-model", **query})
    assert response.ok, response.text()
    return response.json()


def seed(page, base, actions):
    first = listing(page, base)
    rows = first["candidates"] + listing(page, base, offset=30)["candidates"]
    for rank, decision in actions.items():
        row = rows[rank-1]
        body = dict(model_id="fixture-model", snapshot_id=first["snapshot_id"], ranking_id=first["ranking_id"],
                    decision=decision, expected_revision=row["record_revision"], suggested_label=row["suggested"],
                    operation_id=f"seed-{rank}-{row['record_revision']}")
        if decision == "relabel":
            body["label"] = "cat"
        result = page.request.put(base + "/reviews/" + row["record_id"], data=body)
        assert result.ok, result.text()


def btn(page, name):
    return page.get_by_role("button", name=name, exact=True)


def test_w1_progress_filter_jump_and_resume(tmp_path, monkeypatch):
    with workspace(tmp_path, monkeypatch) as (page, base):
        seed(page, base, {1:"accept_suggestion", 2:"defer", 3:"keep_original", 4:"relabel", 5:"exclude", 31:"defer"})
        page.get_by_test_id("cleanlab-start").click()
        position = page.get_by_test_id("cleanlab-position")
        expect(position).to_contain_text("Result 6 of 31")
        counts = page.locator(".cleanlab-counts")
        for label in ["Unreviewed 25", "Decided 4", "Deferred 2", "All ranked 31"]:
            expect(counts).to_contain_text(label)
        btn(page, "Deferred 2").click()
        expect(position).to_contain_text("Result 1 of 2")
        page.get_by_label("Filter current label").select_option("dog")
        page.get_by_label("Filter suggested label").select_option("cat")
        search = page.get_by_label("Filename search")
        search.press_sequentially("IMAGE-30-10", delay=70)
        expect(position).to_contain_text("Result 1 of 1 · rank #31")
        expect(counts).to_contain_text("Unreviewed 25")
        search.fill("no-match")
        expect(page.get_by_test_id("cleanlab-empty")).to_be_visible()
        btn(page, "Clear filters").click()
        expect(position).to_contain_text("Result 1 of 31")
        jump = page.get_by_label("Jump to result")
        for invalid in ["0","32","3.5"]:
            jump.fill(invalid)
            expect(btn(page, "Go")).to_be_disabled()
        jump.fill("31")
        btn(page, "Go").click()
        expect(position).to_contain_text("Result 31 of 31")
        expect(btn(page, "Next")).to_be_disabled()
        btn(page, "Return to suspected labels").click()
        page.get_by_test_id("cleanlab-start").click()
        expect(position).to_contain_text("Result 6 of 31")
        btn(page, "Return to suspected labels").click()
        page.get_by_test_id("label-quality-select-candidates").click()
        expect(page.get_by_test_id("label-quality-workspace")).to_contain_text("Selected 30")


def test_w2_object_preview_and_retry(tmp_path, monkeypatch):
    with workspace(tmp_path, monkeypatch, objects=True) as (page, base):
        data = listing(page, base)
        assert data["unit"] == "object" and "fox" in data["valid_labels"]
        current = data["candidates"][0]
        evidence = page.request.get(base + "/evidence/" + current["record_id"], params={
            "model_id":"fixture-model", "snapshot_id":data["snapshot_id"], "ranking_id":data["ranking_id"]}).json()
        neighbor = evidence["voters"][0]
        page.route(f"**/images/{neighbor['index']}/crop", lambda route: route.fulfill(status=404), times=1)
        page.get_by_test_id("cleanlab-start").click()
        expect(page.get_by_test_id("cleanlab-target-box")).to_have_count(1)
        crop = page.get_by_test_id("cleanlab-crop")
        expect(crop).to_have_attribute("src", f"/api/v1/runs/{base.split('/runs/')[1].split('/')[0]}/images/{current['index']}/crop")
        page.get_by_label("Keep original label").check()
        cards = page.locator(".cleanlab-evidence-items").first.locator("article")
        expect(cards).to_have_count(10)
        card = cards.first
        card.scroll_into_view_if_needed()
        btn(card, "Retry thumbnail").click()
        expect(card).to_contain_text("same image")
        card.locator("img").click()
        dialog = page.get_by_role("dialog")
        expect(dialog.locator("rect")).to_have_count(1)
        assert float(dialog.locator("rect").get_attribute("x")) == pytest.approx((neighbor["obj_index"]+.5-.41)/44, abs=1e-6)
        btn(dialog, "Close").click()
        expect(page.get_by_label("Keep original label")).to_be_checked()
        expect(page.get_by_test_id("cleanlab-position")).to_contain_text("Result 1 of 4")
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.locator(".cleanlab-decision-panel").bounding_box()["y"] < page.locator(".cleanlab-evidence").bounding_box()["y"]
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")


def test_w3_no_candidates_other_model_restore_and_retry(tmp_path, monkeypatch):
    with workspace(tmp_path, monkeypatch, second=True) as (page, base):
        page.get_by_test_id("cleanlab-start").click()
        page.get_by_label("Exclude", exact=True).check()
        page.get_by_test_id("cleanlab-save").click()
        expect(page.get_by_test_id("cleanlab-saved-decision")).to_contain_text("Excluded")
        btn(page, "Return to suspected labels").click()
        page.get_by_label("Display model").select_option("separated")
        page.get_by_test_id("label-quality-tab-suspected").click()
        expect(page.get_by_test_id("label-quality-no-candidates")).to_be_visible()
        btn(page, "Review history").click()
        history = page.locator(".cleanlab-history-panel")
        history.get_by_role("button").filter(has_text="image-00-10").click()
        versions = history.locator(".cleanlab-history-versions")
        expect(versions).to_contain_text("fixture-model")
        expect(versions).to_contain_text("dog")
        requests = []
        def intercept(route):
            requests.append(route.request.post_data_json)
            if len(requests) == 1:
                assert route.fetch().ok
                route.fulfill(status=500, json={"message":"Lost response"})
            else:
                route.continue_()
        page.route("**/restore", intercept)
        page.once("dialog", lambda dialog: dialog.dismiss())
        btn(history, "Restore").click()
        assert not requests and listing(page, base)["counts"]["exclude"] == 1
        page.once("dialog", lambda dialog: dialog.accept())
        btn(history, "Restore").click()
        btn(history, "Retry restore").click()
        expect(versions.locator("li")).to_have_count(3)
        assert len(requests) == 2 and requests[0] == requests[1]
        restored = listing(page, base)["candidates"][0]
        assert restored["record_revision"] == 2 and restored["review"] is None


def test_w4_keyboard_continuous_and_filtered_save(tmp_path, monkeypatch):
    with workspace(tmp_path, monkeypatch) as (page, base):
        seed(page, base, {1:"accept_suggestion", 2:"defer", 3:"keep_original", 4:"relabel", 5:"exclude", 31:"defer"})
        page.get_by_test_id("cleanlab-start").click()
        pos = page.get_by_test_id("cleanlab-position")
        expect(pos).to_contain_text("rank #6")
        expect(page.locator(".cleanlab-vote-counts")).to_be_visible()
        expect(page.locator("#cleanlab-title")).to_be_focused()
        page.keyboard.press("?")
        expect(page.locator(".cleanlab-keyboard-help")).to_be_visible()
        page.keyboard.press("?")
        page.keyboard.press("2")
        expect(page.get_by_label("Keep original label")).to_be_checked()
        page.keyboard.press("Control+Shift+Enter")
        expect(pos).to_contain_text("rank #7")
        expect(page.get_by_label("Exclude", exact=True)).to_be_enabled()
        page.keyboard.press("5")
        page.keyboard.press("Control+Enter")
        expect(page.get_by_test_id("cleanlab-saved-decision")).to_contain_text("Excluded")
        expect(pos).to_contain_text("rank #7")
        expect(pos).to_contain_text("no longer matches")
        page.get_by_label("Jump to result").fill("23")
        btn(page, "Go").click()
        expect(pos).to_contain_text("rank #30")
        page.get_by_label("Keep original label").check()
        btn(page, "Save and next unreviewed").click()
        expect(pos).to_contain_text("rank #8")
        page.get_by_label("Filename search").fill("image-07-10")
        expect(pos).to_contain_text("Result 1 of 1")
        page.get_by_label("Defer for review").check()
        btn(page, "Save and next unreviewed").click()
        expect(page.locator(".cleanlab-status")).to_contain_text("No more unreviewed")
        expect(pos).to_contain_text("rank #8")
        expect(page.get_by_test_id("cleanlab-review-state")).to_contain_text("Deferred")


def test_w4_saved_navigation_retry_only_get(tmp_path, monkeypatch):
    with workspace(tmp_path, monkeypatch) as (page, base):
        page.get_by_test_id("cleanlab-start").click()
        page.get_by_label("Keep original label").check()
        puts = []
        page.on("request", lambda req: puts.append(req.post_data_json) if req.method == "PUT" else None)
        page.route("**/cleanlab/candidates?**", lambda r: r.fulfill(status=500, json={"message":"offline"}), times=1)
        btn(page, "Save and next unreviewed").click()
        btn(page, "Retry navigation").click()
        expect(page.get_by_test_id("cleanlab-position")).to_contain_text("rank #2")
        assert len(puts) == 1 and listing(page, base)["candidates"][0]["record_revision"] == 1


def test_w5_preview_cancel_commit_two_pages(tmp_path, monkeypatch):
    with workspace(tmp_path, monkeypatch) as (page, base):
        page.get_by_test_id("cleanlab-start").click()
        rows = page.locator(".cleanlab-candidate-row")
        btn(page, "Select page").click()
        expect(page.locator(".cleanlab-batch-controls")).to_contain_text("30 selected")
        btn(page, "Clear selection").click()
        rows.first.get_by_role("checkbox").check()
        btn(page, "Next page").click()
        expect(rows).to_have_count(1)
        rows.first.get_by_role("checkbox").check()
        btn(page, "Deferred 0").click()
        btn(page.get_by_role("alertdialog"), "Continue").click()
        expect(page.locator(".cleanlab-batch-controls")).to_contain_text("2 selected")
        dialog = page.get_by_role("dialog")
        for confirm in [False, True]:
            btn(page, "Batch review").click()
            dialog.get_by_label("Decision").select_option("accept_suggestion")
            btn(dialog, "Preview batch").click()
            expect(dialog.locator(".cleanlab-batch-preview-list > div")).to_have_count(2)
            assert listing(page, base)["counts"]["unreviewed"] == 31
            btn(dialog, "Confirm batch" if confirm else "Cancel").click()
            expect(dialog).not_to_be_visible()
        assert listing(page, base)["counts"]["accept_suggestion"] == 2
        for offset in (0, 30):
            row = listing(page, base, offset=offset)["candidates"][0]
            assert row["review"]["revision"] == 1 and row["review"]["resolved_label"] == "cat"


def test_w2_w6_ignore_late_evidence_and_revalidate_same_page(tmp_path, monkeypatch):
    with workspace(tmp_path, monkeypatch) as (page, base):
        ranking = listing(page, base)
        late = []
        page.route("**/cleanlab/evidence/" + ranking["candidates"][29]["record_id"] + "?**",
                   lambda route: late.append((route, route.fetch())), times=1)
        page.get_by_test_id("cleanlab-review-candidate").last.click()
        pos = page.get_by_test_id("cleanlab-position")
        expect(pos).to_contain_text("rank #30")
        btn(page, "Next").click()
        expect(pos).to_contain_text("rank #31")
        examples = page.locator(".cleanlab-evidence-items").first
        expect(examples).to_contain_text("image-30-")
        assert len(late) == 1
        late[0][0].fulfill(response=late[0][1])
        expect(examples).not_to_contain_text("image-29-")
        expect(page.get_by_test_id("cleanlab-target-box")).to_have_count(0)
        assert examples.locator("img").first.get_attribute("src").endswith("/thumbnail")
        btn(page, "Previous").click()
        expect(examples).to_contain_text("image-29-")
        seed(page, base, {29:"exclude"})
        btn(page, "Previous").click()
        expect(page.get_by_test_id("cleanlab-saved-decision")).to_contain_text("Excluded")
        expect(pos).to_contain_text("rank #29")
        expect(page.locator(".cleanlab-counts")).to_contain_text("Decided 1")


@pytest.mark.parametrize("lang", ["zh-Hant", "en"])
def test_w2_w3_w4_responsive_and_keyboard(tmp_path, monkeypatch, lang):
    with workspace(tmp_path, monkeypatch, objects=True, language=lang) as (page, base):
        zh = lang == "zh-Hant"
        page.get_by_test_id("cleanlab-start").click()
        expect(page.locator(".cleanlab-vote-counts")).to_be_visible()
        for width, height in ((1440, 900), (390, 844)):
            page.set_viewport_size({"width":width, "height":height})
            expect(page.get_by_test_id("cleanlab-target-box")).to_have_count(1)
            img = page.locator(".cleanlab-image-art img").bounding_box()
            assert img["height"] and img["width"]
            assert tuple(img.values()) == pytest.approx(tuple(page.get_by_test_id("cleanlab-target-box").bounding_box().values()), abs=1)
            for button in page.locator(".cleanlab-save-actions button").all():
                box = button.bounding_box()
                assert box["width"] and box["x"] >= 0 and box["x"] + box["width"] <= width
            page.keyboard.press("Tab")
            expect(btn(page, "覆核紀錄" if zh else "Review history")).to_be_focused()
            page.keyboard.press("Shift+Tab")
            # The programmatically focused heading is outside the ordinary tab order.
            btn(page, "放大檢視" if zh else "Open full-size image").click()
            page.keyboard.press("5")
            page.keyboard.press("Escape")
            expect(page.get_by_role("dialog")).to_have_count(0)
            expect(page.get_by_role("radio", name="排除" if zh else "Exclude")).not_to_be_checked()
            btn(page, "下一筆" if zh else "Next").click()
            expect(page.locator(".cleanlab-vote-counts")).to_be_visible()
        page.keyboard.press("3")
        relabel = page.get_by_label("新類別" if zh else "New class")
        relabel.select_option("fox")
        relabel.click()
        expect(relabel).to_be_focused()
        relabel.select_option("fox")
        page.keyboard.press("Control+Enter")
        assert listing(page, base)["counts"]["unreviewed"] == 4
        page.get_by_test_id("cleanlab-save").click()
        expect(page.get_by_test_id("cleanlab-saved-decision")).to_contain_text("fox")
        btn(page, "返回疑似標錯清單" if zh else "Return to suspected labels").click()
        page.get_by_test_id("cleanlab-review-candidate").nth(2).click()
        expect(page.get_by_test_id("cleanlab-saved-decision")).to_contain_text("fox")
        assert listing(page, base)["candidates"][2]["record_revision"] == 1


def test_w5_conflict_keeps_selection_for_repreview(tmp_path, monkeypatch):
    with workspace(tmp_path, monkeypatch) as (page, base):
        page.get_by_test_id("cleanlab-start").click()
        checks = page.locator(".cleanlab-candidate-row").get_by_role("checkbox")
        checks.nth(0).check()
        checks.nth(1).check()
        btn(page, "Batch review").click()
        dialog = page.get_by_role("dialog")
        btn(dialog, "Preview batch").click()
        expect(btn(dialog, "Confirm batch")).to_be_enabled()
        seed(page, base, {2:"keep_original"})
        btn(dialog, "Confirm batch").click()
        expect(dialog.get_by_role("alert").first).to_be_visible()
        btn(dialog, "Edit preview").click()
        btn(dialog, "Preview batch").click()
        expect(btn(dialog, "Confirm batch")).to_be_disabled()
        expect(dialog.locator(".cleanlab-batch-preview-list")).to_contain_text("image-01-10")
        btn(dialog, "Cancel").click()
        expect(page.locator(".cleanlab-batch-controls")).to_contain_text("2 selected")
        counts = listing(page, base)["counts"]
        assert counts["keep_original"] == 1 and counts["unreviewed"] == 30


def test_w4_repeat_failure_filtered_neighbors_and_deferred_only(tmp_path, monkeypatch):
    with workspace(tmp_path, monkeypatch, objects=True) as (page, base):
        seed(page, base, {1:"defer"})
        page.get_by_test_id("cleanlab-start").click()
        btn(page, "Unreviewed 3").click()
        pos = page.get_by_test_id("cleanlab-position")
        expect(pos).to_contain_text("Result 1 of 3")
        btn(page, "Next").click()
        expect(pos).to_contain_text("rank #3")
        expect(page.get_by_label("Keep original label")).to_be_enabled()
        page.keyboard.press("2")
        requests = []
        def fail_once(route):
            requests.append(route.request.post_data_json)
            if len(requests) == 1:
                route.fulfill(status=500, json={"message":"Retry this operation"})
            else:
                route.continue_()
        page.route("**/cleanlab/reviews/**", fail_once)
        page.keyboard.down("Control")
        page.keyboard.down("Enter")
        page.keyboard.down("Enter")
        page.keyboard.up("Enter")
        page.keyboard.up("Control")
        expect(btn(page, "Retry save")).to_be_visible()
        assert len(requests) == 1
        expect(page.get_by_label("Keep original label")).to_be_checked()
        btn(page, "Retry save").click()
        expect(pos).to_contain_text("no longer matches")
        assert requests == [requests[0], requests[0]]
        btn(page, "Previous").click()
        expect(pos).to_contain_text("rank #2")
        btn(page, "Next").click()
        expect(pos).to_contain_text("rank #4")
        page.get_by_label("Defer for review").check()
        btn(page, "Save and next unreviewed").click()
        expect(pos).to_contain_text("rank #2")
        page.get_by_label("Keep original label").check()
        btn(page, "Save and next unreviewed").click()
        expect(page.locator(".cleanlab-progress")).to_contain_text("2 awaiting review")
        expect(page.locator(".cleanlab-progress")).not_to_contain_text("All decisions complete")
        expect(page.locator(".cleanlab-status")).to_contain_text("No more unreviewed")
        assert [row["record_revision"] for row in listing(page, base)["candidates"]] == [1]*4
