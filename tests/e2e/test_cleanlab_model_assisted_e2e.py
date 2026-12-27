"""Real browser, FastAPI worker and local out-of-fold training."""
from contextlib import contextmanager
from threading import Event
import json
import shutil

import numpy as np
from PIL import Image
import pytest
from playwright.sync_api import sync_playwright, expect

from react_web_shell import create_app
from .cleanlab_model_fixtures import fixture_images, fixture_objects, pattern_vector, hashes
from .test_cleanlab_workspace_e2e import btn
from .test_react_label_quality_e2e import _start_api

pytestmark = pytest.mark.e2e


@contextmanager
def workspace(tmp_path, monkeypatch, kind="image", zh=False, multi=False):
    root = tmp_path / "input"
    objects = kind == "object"
    vector = pattern_vector
    if kind == "three":
        # A single blue A has 10 blue B neighbors. The larger cyan C cluster
        # wins the real linear classifier's vote despite its greater distance.
        for label, count, color in [("A", 13, "red"), ("B", 12, "blue"), ("C", 54, "cyan")]:
            folder = root / "train" / label
            folder.mkdir(parents=True)
            for i in range(count):
                image = Image.new("RGB", (96, 96), "blue" if (label, i) == ("A", 0) else color)
                image.putpixel((0, 0), (ord(label), i, 0))
                image.save(folder / f"{label}-{i:02}.png")
        folders = [root / "train"]

        def vector(source):
            if not isinstance(source, Image.Image):
                with Image.open(source) as image:
                    return vector(image)
            red, green, _ = source.getpixel((10, 10))
            return np.array([-1 if red else 1, .2 if green else 0, 0], dtype=np.float32)
    elif objects:
        folders = fixture_objects(root)
    else:
        folders = fixture_images(root, swapped=kind != "clean")
        if kind == "unsplit":
            shutil.copytree(folders[0], root / "unsplit")
            folders = [root / "unsplit"]
        elif kind == "clean":
            folders = folders[:1]
    before = hashes(root)
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    models = ["fixture-model", "second-model"] if multi else ["fixture-model"]
    app = create_app(model_catalog=lambda: models, model_loader=lambda _: vector,
                     object_model_loader=lambda _, **kw: vector)
    server, thread, url = _start_api(app)
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.set_default_timeout(8000)
            setup = {"mode": "detector" if objects else "classifier", "unit": "object" if objects else "image"}
            page.add_init_script(f"localStorage.setItem('lv.interfaceLanguage.v2','{'zh-Hant' if zh else 'en'}');"
                                 f"localStorage.setItem('lv.visualize.setup','{json.dumps(setup)}')")
            page.goto(url, wait_until="networkidle")
            model_menu = page.get_by_test_id("visualize-models").locator("summary")
            if multi:
                model_menu.click()
            for model in models:
                page.get_by_test_id(f"model-choice-{model}").check()
            if multi:
                model_menu.click()
            projections = page.get_by_test_id("visualize-projections").locator("summary")
            projections.click()
            page.get_by_test_id("projection-sumap").uncheck()
            page.get_by_test_id("projection-pca").check()
            projections.click()
            for folder in folders:
                page.get_by_label("影像資料夾" if zh else "Image folder", exact=True).fill(str(folder))
                btn(page, "加入資料夾" if zh else "Add folder").click()
            btn(page, "開始分析" if zh else "Run analysis").click()
            expect(page.get_by_test_id("job-status")).to_contain_text("完成" if zh else "Completed", timeout=90000)
            page.locator("details.visualize-label-quality-disclosure > summary").click()
            page.get_by_test_id("label-quality-tab-suspected").click()
            yield page, app
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
        assert hashes(root) == before


@pytest.mark.parametrize("kind", ["image", "unsplit", "clean"])
def test_m08_explicit_scope_empty_and_return(tmp_path, monkeypatch, kind):
    with workspace(tmp_path, monkeypatch, kind) as (page, app):
        expect(btn(page, "Neighbors")).to_have_attribute("aria-pressed", "true")
        if kind == "clean":
            expect(page.get_by_test_id("label-quality-no-candidates")).to_be_visible()
        assert not app.state.cleanlab_model_jobs
        btn(page, "Local model assistance").click()
        train = btn(page, "Start training")
        if kind == "unsplit":
            expect(train).to_be_disabled()
            page.get_by_role("checkbox", name="This dataset contains no held-out validation or test data.").check()
        expect(train).to_be_enabled()
        assert not app.state.cleanlab_model_jobs
        train.dblclick()
        panel = page.get_by_test_id("model-training")
        expect(panel).to_contain_text("3 / 3")
        expect(panel).to_contain_text("23 scored" if kind == "image" else "24 scored")
        if kind == "image":
            expect(panel).to_contain_text("3 outside training")
            expect(panel).to_contain_text("1 duplicate")
        assert len(app.state.cleanlab_model_jobs) == 1
        if kind == "clean":
            expect(panel).to_contain_text("No candidates met the criteria")
        else:
            expect(btn(page, "Review model candidates")).to_be_visible()
        btn(page, "Neighbors").click()
        expect(panel).to_have_count(0)
        assert app.state.cleanlab_review_store.list_revisions(next(iter(app.state.cleanlab_model_jobs.values())).request.snapshot_id) == {}


def test_m08_cancel_retry_poll_and_ignore_late_response(tmp_path, monkeypatch):
    import cleanlab_model_assisted as model
    original = model.LogisticRegression.fit
    release, entered = Event(), Event()
    def slow(*args, **kwargs):
        entered.set()
        assert release.wait(15)
        return original(*args, **kwargs)
    monkeypatch.setattr(model.LogisticRegression, "fit", slow)
    with workspace(tmp_path, monkeypatch) as (page, app):
        btn(page, "Local model assistance").click()
        page.route("**/model-jobs/*", lambda route: route.fulfill(status=500, json={}), times=1)
        btn(page, "Start training").click()
        try:
            expect(btn(page, "Retry status")).to_be_visible()
            assert entered.is_set()
            btn(page, "Retry status").click()
            expect(page.get_by_test_id("model-training")).to_contain_text("0 / 3")
            assert len(app.state.cleanlab_model_jobs) == 1
            btn(page, "Cancel training").click()
        finally:
            release.set()
        expect(page.get_by_test_id("model-training")).to_contain_text("Training cancelled")
        late = []
        page.route("**/model-jobs/*", lambda route: late.append((route, route.fetch())), times=1)
        with page.expect_request("**/model-jobs/*"):
            btn(page, "Start training").click()
        btn(page, "Neighbors").click()
        route, response = late[0]
        route.fulfill(response=response)
        expect(page.get_by_test_id("model-training")).to_have_count(0)
        expect(page.get_by_test_id("cleanlab-start")).to_be_visible()
        btn(page, "Local model assistance").click()
        expect(btn(page, "Review model candidates")).to_be_visible()
        assert len(app.state.cleanlab_model_jobs) == 2


@pytest.mark.parametrize("zh", [False, True])
def test_m09_target_scores_and_single_accept(tmp_path, monkeypatch, zh):
    with workspace(tmp_path, monkeypatch, "object", zh) as (page, app):
        def action(en, tw):
            return btn(page, tw if zh else en)
        action("Local model assistance", "本機模型輔助").click()
        action("Start training", "開始訓練").click()
        panel = page.get_by_test_id("model-training")
        expect(panel).to_contain_text("已評分 26 筆" if zh else "26 scored")
        action("Review model candidates", "檢視模型候選").click()
        ranking = next(iter(app.state.cleanlab_model_rankings.values()))
        assert len(ranking["candidates"]) == 2
        first = ranking["candidates"][0]
        scores = page.get_by_test_id("model-scores")
        expect(scores).to_contain_text("原標籤品質" if zh else "Original label quality")
        expect(scores).to_contain_text("並非標錯機率" if zh else "not the probability")
        for key in ("label_quality", "suggested_score"):
            expect(scores).to_contain_text(f"{first[key]:.2f}")
        expect(page.locator(".cleanlab-neighbor-ratio")).to_have_count(0)
        expect(page.locator(".cleanlab-vote-counts")).to_contain_text("/10")
        expect(page.locator(".cleanlab-source-panel figcaption")).to_contain_text("pair-00.png")
        expect(page.get_by_test_id("cleanlab-current-label")).to_have_text(first["own"])
        rect = page.get_by_test_id("cleanlab-target-box").locator("rect")
        expect(rect).to_have_count(1)
        assert float(rect.get_attribute("x")) == pytest.approx(.025 if first["own"] == "B" else .525)
        if not zh:
            btn(page, "Select page").click()
            btn(page, "Batch review").click()
            expect(page.get_by_role("dialog").locator("option[value=accept_suggestion]")).to_have_count(0)
            btn(page, "Cancel").click()
            btn(page, "Clear selection").click()
        expect(page.get_by_label("接受建議" if zh else "Accept suggestion", exact=True)).to_be_enabled()
        page.get_by_test_id("cleanlab-position").focus()
        page.keyboard.press("1")
        expect(page.get_by_test_id("cleanlab-save")).to_be_enabled()
        page.keyboard.press("Control+Enter")
        expect(page.get_by_test_id("cleanlab-saved-decision")).to_contain_text("本機模型輔助" if zh else "Local model assistance")
        action("Neighbors", "近鄰").click()
        page.get_by_test_id("cleanlab-start").click()
        page.locator(".cleanlab-candidate-open").filter(has_text="接受建議" if zh else "Accepted suggestion").click()
        expect(page.get_by_test_id("cleanlab-saved-decision")).to_contain_text(f"{first['label_quality']:.2f}")
        expect(page.get_by_label("接受建議" if zh else "Accept suggestion", exact=True)).not_to_be_checked()
        expect(page.get_by_test_id("cleanlab-save")).to_be_disabled()


def test_m09_real_three_class_keyboard_restore_and_export(tmp_path, monkeypatch):
    from .test_cleanlab_export_e2e import take
    with workspace(tmp_path, monkeypatch, "three") as (page, app):
        page.get_by_test_id("cleanlab-start").click()
        expect(page.get_by_test_id("cleanlab-current-label")).to_have_text("A")
        expect(page.get_by_test_id("cleanlab-suggested-label")).to_have_text("B")
        accept = page.get_by_label("Accept suggestion", exact=True)
        accept.check()
        page.get_by_test_id("cleanlab-save").click()
        saved = page.get_by_test_id("cleanlab-saved-decision")
        expect(saved).to_contain_text("Neighbors")
        btn(page, "Local model assistance").click()
        btn(page, "Start training").click()
        review = btn(page, "Review model candidates")
        review.click()
        target = page.locator(".cleanlab-candidate-open").filter(has_text="A-00.png")
        target.click()
        expect(saved).to_contain_text("Accepted suggestion · B")
        expect(page.get_by_test_id("cleanlab-suggested-label")).to_have_text("C")
        expect(accept).not_to_be_checked()
        expect(page.get_by_test_id("cleanlab-save")).to_be_disabled()
        expect(page.locator(".cleanlab-vote-counts")).to_contain_text("B 10/10")
        position = page.get_by_test_id("cleanlab-position")
        position.focus()
        page.keyboard.press("2")
        btn(page, "Neighbors").press("Enter")
        btn(page, "Continue reviewing").press("Enter")
        expect(page.get_by_label("Keep original label", exact=True)).to_be_checked()
        btn(page, "Neighbors").press("Enter")
        btn(page, "Discard draft").press("Enter")
        btn(page, "Local model assistance").click()
        review.click()
        target.click()
        expect(accept).to_be_enabled()
        expect(page.locator(".cleanlab-decisions :checked")).to_have_count(0)
        position.focus()
        page.keyboard.press("1")
        expect(accept).to_be_checked()
        page.keyboard.press("Control+Enter")
        expect(saved).to_contain_text("Accepted suggestion · C")
        btn(page, "Neighbors").click()
        page.get_by_test_id("cleanlab-start").click()
        expect(saved).to_contain_text("Accepted suggestion · C")
        expect(accept).not_to_be_checked()
        expect(page.locator(".cleanlab-progress")).to_contain_text("1 / 1")
        btn(page, "Preview and export").click()
        data = json.loads(take(page, "Download JSON", ".json"))
        row = next(r for r in data["rows"] if r["filename"] == "A-00.png")
        assert row["record_revision"] == 2 and row["ranking_source"] == "oof"
        assert row["output_label"] == "C" and row["suggested_score"] > .5
        btn(page.get_by_role("dialog"), "Close preview").click()
        btn(page, "Review history").click()
        page.locator(".cleanlab-history-panel li button").filter(has_text="A-00.png").click()
        versions = page.locator(".cleanlab-history-versions li")
        expect(versions.first).to_contain_text(f"{row['suggested_score']:.2f}")
        page.once("dialog", lambda dialog: dialog.accept())
        btn(versions.filter(has_text="v1 ·"), "Restore").click()
        expect(saved).to_contain_text("Accepted suggestion · B")
        btn(page, "Preview and export").click()
        restored = json.loads(take(page, "Download JSON", ".json"))
        row = next(r for r in restored["rows"] if r["filename"] == "A-00.png")
        assert row["record_revision"] == 3 and row["ranking_source"] == "knn"
        assert row["output_label"] == "B" and row["label_quality"] is None
        assert len(app.state.cleanlab_model_jobs) == 1


def test_m08_training_failure_retry_and_collapse(tmp_path, monkeypatch):
    import cleanlab_model_assisted as model

    with workspace(tmp_path, monkeypatch) as (page, app):
        btn(page, "Local model assistance").click()
        with monkeypatch.context() as m:
            def broken(*args, **kwargs):
                raise ValueError("private error")
            m.setattr(model.LogisticRegression, "fit", broken)
            btn(page, "Start training").click()
            expect(page.get_by_test_id("model-training")).to_contain_text("Training failed")
            assert not app.state.cleanlab_model_rankings
        btn(page, "Train again").click()
        review = btn(page, "Review model candidates")
        expect(review).to_be_visible()
        disclosure = page.locator("details.visualize-label-quality-disclosure > summary")
        disclosure.click()
        expect(page.get_by_test_id("model-training")).to_have_count(0)
        disclosure.click()
        expect(review).to_be_visible()
        assert len(app.state.cleanlab_model_jobs) == 2
