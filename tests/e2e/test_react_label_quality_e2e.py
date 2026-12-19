from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import pytest
from PIL import Image

from react_web_shell import create_app
from .test_react_web_shell_e2e import (
    _free_port,
    _pinned_dinov2_models_dir,
    _start_api,
    _start_streamlit_for_react_parity,
    _worker_fixture_model,
)

pytestmark = pytest.mark.e2e

ROOT = Path(__file__).resolve().parents[2]


def _label_quality_fixture(root: Path) -> Path:
    train = root / "train"
    specs = [("apple", (220 - index % 5, 35 + index % 6, 45 + index % 4)) for index in range(12)]
    # Deliberately mislabeled: its image features match the banana group.
    specs.append(("apple", (30, 190, 70)))
    specs.extend(
        ("banana", (30 + index % 5, 190 + index % 6, 70 + index % 4))
        for index in range(10)
    )
    for index, (label, color) in enumerate(specs):
        folder = train / label
        folder.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (64, 64), color).save(folder / f"img-{index:02}.png")
    return train


def _cleanlab_cross_page_fixture(root: Path) -> Path:
    """Create 31 image groups with one planted, uniquely ranked issue each."""
    train = root / "train"
    for group in range(31):
        color_red = 30 + group * 7
        for member in range(11):
            label = "dog" if member == 10 else "cat"
            path = train / label / f"image-{group:02}-{member:02}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            image = Image.new("RGB", (16, 12), (color_red, 40 + member, 80))
            image.putpixel((15, 11), (color_red, 40 + member, 80 + group % 100))
            image.save(path)
    return train


def _cross_page_fixture_model(_model_id: str):
    import numpy as np

    def embed(path: Path) -> np.ndarray:
        with Image.open(path) as source:
            red = int(source.convert("RGB").getpixel((0, 0))[0])
        vector = np.zeros(31, dtype=np.float32)
        vector[(red - 30) // 7] = 1.0
        return vector

    return embed


def _cleanlab_cross_model_fixture(root: Path) -> Path:
    train = root / "train"
    images = [("A", "target.png")] + [("B", f"b-{index:02}.png") for index in range(11)]
    images += [("C", f"c-{index:02}.png") for index in range(11)]
    for class_name, filename in images:
        folder = train / class_name
        folder.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (24, 20), ((ord(class_name) * 3) % 256, len(filename), ord(filename[0]))).save(folder / filename)
    return train


def _cross_model_fixture_model(model_id: str):
    import numpy as np

    def embed(path: Path) -> np.ndarray:
        class_name = path.parent.name
        if class_name == "A":
            suggested = "B" if model_id == "fixture-model-a" else "C"
            class_name = suggested
        return np.asarray({
            "B": [1.0, 0.0, 0.0],
            "C": [0.0, 1.0, 0.0],
        }[class_name], dtype=np.float32)

    return embed


def _cleanlab_yolo_fixture(root: Path) -> Path:
    from PIL import ImageDraw

    dataset = root / "cleanlab-yolo"
    images = dataset / "images" / "train"
    labels = dataset / "labels" / "train"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    (dataset / "classes.txt").write_text("cat\ndog\n", encoding="utf-8")
    width, height = 2200, 120
    image = Image.new("RGB", (width, height), (5, 5, 5))
    draw = ImageDraw.Draw(image)
    colors = [(240, 35, 30), (30, 220, 35), (30, 40, 240), (235, 220, 25)]
    rows = []
    total = 44
    box_width = 1.0 / total * 0.82
    for group, color in enumerate(colors):
        majority = "cat" if group % 2 == 0 else "dog"
        minority = "dog" if majority == "cat" else "cat"
        for member in range(11):
            index = group * 11 + member
            cx = (index + 0.5) / total
            pixel_x = cx * width
            draw.rectangle((pixel_x - 18, 15, pixel_x + 18, 105), fill=color)
            label = minority if member == 10 else majority
            class_id = 0 if label == "cat" else 1
            rows.append(f"{class_id} {cx:.8f} 0.5 {box_width:.8f} 0.75")
    image.save(images / "scene.png")
    (labels / "scene.txt").write_text("\n".join(rows), encoding="utf-8")
    return dataset


def _worker_object_fixture_model(_model_id: str):
    import numpy as np

    def embed(source):
        image = source.convert("RGB") if isinstance(source, Image.Image) else Image.open(source).convert("RGB")
        with image:
            pixels = np.asarray(image, dtype=np.float32)
        return pixels.mean(axis=(0, 1))

    return embed


def _source_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*") if path.is_file()
    }


def _add_visible_streamlit_folder(page, path: Path) -> None:
    """Enter a folder through the visible Streamlit control after transient reruns."""
    selector = ".st-key-viz_folder_list_add input"
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        inputs = page.locator(selector)
        for index in range(inputs.count() - 1, -1, -1):
            candidate = inputs.nth(index)
            try:
                if not candidate.is_visible(timeout=250) or not candidate.is_enabled(timeout=250):
                    continue
                candidate.fill(str(path))
                candidate.press("Enter")
                page.wait_for_function(
                    "([s, p]) => Array.from(document.querySelectorAll(s))"
                    ".filter(el => el.offsetParent !== null)"
                    ".every(el => el.value !== p)",
                    arg=[selector, str(path)],
                    timeout=15000,
                )
                from .conftest import wait_idle

                wait_idle(page)
                from playwright.sync_api import expect

                expect(page.get_by_text(str(path), exact=True).last).to_be_visible(timeout=8000)
                return
            except Exception:
                continue
        page.wait_for_timeout(100)
    raise AssertionError(f"no stable visible Streamlit folder input for {path}")


def test_lv_web_01_lq_01_visible_confusion_and_mislabel_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    """The React label-quality screen finds a planted label issue from raw features."""
    if not (ROOT / "web" / "dist" / "index.html").is_file():
        pytest.skip("build the React workspace with npm run build before this E2E")

    train = _label_quality_fixture(tmp_path / "label-quality-fixture")
    before = _source_hashes(train)
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    application = create_app(
        model_catalog=lambda: ["fixture-model"],
        model_loader=_worker_fixture_model,
    )
    server = server_thread = None
    try:
        server, server_thread, base_url = _start_api(application)
        from playwright.sync_api import expect, sync_playwright

        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1450, "height": 1050})
            page.set_default_timeout(30000)
            page.add_init_script("window.localStorage.setItem('lv.interfaceLanguage.v2', 'en'); window.localStorage.setItem('lv.visualize.setup', JSON.stringify({mode:'classifier',unit:'image'}))")
            page.goto(base_url, wait_until="networkidle")
            page.get_by_test_id("model-choice-fixture-model").check()
            model_picker = page.get_by_test_id("visualize-models")
            if model_picker.evaluate("element => element.open"):
                model_picker.locator("summary").click()
            page.get_by_test_id("visualize-projections").locator("summary").click()
            page.get_by_test_id("projection-sumap").uncheck()
            page.get_by_test_id("projection-pca").check()
            page.get_by_test_id("visualize-projections").locator("summary").click()
            page.get_by_label("Image folder").fill(str(train))
            page.get_by_role("button", name="Add folder").click()
            page.get_by_role("button", name="Run analysis").click()
            expect(page.get_by_test_id("job-status")).to_contain_text("Completed", timeout=30000)
            expect(page.get_by_test_id("embedding-point")).to_have_count(23)

            page.locator("details.visualize-label-quality-disclosure > summary").click()
            expect(page.get_by_test_id("label-quality-workspace")).to_be_visible()
            expect(page.get_by_test_id("label-quality-confusion-matrix")).to_be_visible()
            expect(page.get_by_test_id("label-quality-scale")).to_contain_text("鄰居 %")
            expect(page.get_by_test_id("label-quality-scale").get_by_text("0%", exact=True)).to_be_visible()
            expect(page.get_by_test_id("label-quality-scale").get_by_text("100%", exact=True)).to_be_visible()
            expect(page.get_by_text("對角線是分離度", exact=False)).to_be_visible()
            expect(page.get_by_test_id("label-quality-summary")).to_contain_text("1 suspected label issue")
            page.get_by_test_id("label-quality-tab-suspected").click()
            candidate = page.get_by_test_id("label-quality-candidate")
            expect(candidate).to_have_count(1)
            expect(candidate).to_contain_text("apple → banana")
            expect(candidate.get_by_role("img", name="img-12.png")).to_be_visible()

            candidate.get_by_test_id("cleanlab-review-candidate").click()
            expect(page.get_by_test_id("cleanlab-workspace")).to_be_visible()
            expect(page.get_by_test_id("cleanlab-position")).to_contain_text("Result 1 of 1")
            expect(page.get_by_test_id("cleanlab-current-label")).to_have_text("apple")
            expect(page.get_by_test_id("cleanlab-suggested-label")).to_have_text("banana")
            page.get_by_label("Accept suggestion").check()
            page.get_by_test_id("cleanlab-save").click()
            expect(page.get_by_test_id("cleanlab-saved-decision")).to_contain_text("Accepted suggestion")
            expect(page.get_by_test_id("cleanlab-position")).to_contain_text("Result 1 of 1")
            page.get_by_role("button", name="Return to suspected labels").click()
            expect(page.get_by_test_id("label-quality-candidate-grid")).to_be_visible()
            page.get_by_test_id("label-quality-candidate").get_by_test_id("cleanlab-review-candidate").click()
            expect(page.get_by_test_id("cleanlab-saved-decision")).to_contain_text("Accepted suggestion")
            expect(page.get_by_test_id("cleanlab-review-state")).to_contain_text("Accepted suggestion")
            page.get_by_role("button", name="Return to suspected labels").click()

            empty_response = {
                "snapshot_id": "e" * 64, "total": 0, "offset": 0, "limit": 30,
                "unit": "image", "ranking_source": "knn", "ranking_id": "f" * 64,
                "ranking_total": 0,
                "counts": {"unreviewed": 0, "accept_suggestion": 0, "keep_original": 0,
                           "relabel": 0, "defer": 0, "exclude": 0},
                "first_unreviewed_offset": None, "next_unreviewed_offset": None,
                "classes": ["apple", "banana"], "valid_labels": ["apple", "banana"], "candidates": [],
            }
            page.route("**/cleanlab/candidates**", lambda route: route.fulfill(
                status=200, content_type="application/json", body=json.dumps(empty_response),
            ))
            page.get_by_test_id("label-quality-candidate").get_by_test_id("cleanlab-review-candidate").click()
            expect(page.get_by_test_id("cleanlab-empty")).to_be_visible()
            page.unroute("**/cleanlab/candidates**")
            page.get_by_role("button", name="Return to suspected labels").click()

            def fail_candidate_load(route):
                route.fulfill(status=503, content_type="application/json", body=json.dumps({
                    "code": "CLEANLAB_STORE_UNAVAILABLE",
                    "message": "Forced temporary candidate-load failure",
                    "request_id": "fixture-load-error",
                }))

            page.route("**/cleanlab/candidates**", fail_candidate_load)
            page.get_by_test_id("label-quality-candidate").get_by_test_id("cleanlab-review-candidate").click()
            expect(page.get_by_role("alert")).to_contain_text("Forced temporary candidate-load failure")
            expect(page.get_by_role("button", name="Retry")).to_be_visible()
            page.unroute("**/cleanlab/candidates**", fail_candidate_load)
            page.get_by_role("button", name="Retry").click()
            expect(page.get_by_test_id("cleanlab-saved-decision")).to_contain_text("Accepted suggestion")
            page.get_by_role("button", name="Return to suspected labels").click()

            page.get_by_test_id("label-quality-select-candidates").click()
            expect(page.locator(".label-quality-workspace .label-quality-notice")).to_contain_text("Selected 1 suspected record(s) in Visualize.")
            expect(page.get_by_test_id("selection-count")).to_have_text("1 selected")
            browser.close()
    finally:
        if server is not None:
            server.should_exit = True
        if server_thread is not None:
            server_thread.join(timeout=10)

    assert _source_hashes(train) == before


def test_cleanlab_object_review_decisions_retry_guard_and_bbox_responsive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    """Exercise the object-level reviewer in the visible React LV workspace."""
    if not (ROOT / "web" / "dist" / "index.html").is_file():
        pytest.skip("build the React workspace with npm run build before this E2E")

    dataset = _cleanlab_yolo_fixture(tmp_path)
    before = _source_hashes(dataset)
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cleanlab-cache"))
    application = create_app(
        model_catalog=lambda: ["fixture-model"],
        model_loader=_worker_object_fixture_model,
    )
    server = server_thread = None
    try:
        server, server_thread, base_url = _start_api(application)
        from playwright.sync_api import expect, sync_playwright

        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1450, "height": 1050})
            page.set_default_timeout(30000)
            page.add_init_script("window.localStorage.setItem('lv.interfaceLanguage.v2', 'en'); window.localStorage.setItem('lv.visualize.setup', JSON.stringify({mode:'detector',unit:'object'}))")
            candidate_pages = []
            save_bodies = []
            failed_once = False

            def capture_response(response):
                if "/cleanlab/candidates" in response.url and response.ok:
                    candidate_pages.append(response.json())

            def fail_first_save(route):
                nonlocal failed_once
                save_bodies.append(json.loads(route.request.post_data or "{}"))
                if not failed_once:
                    failed_once = True
                    route.fulfill(status=500, content_type="application/json", body=json.dumps({
                        "code": "CLEANLAB_STORE_UNAVAILABLE",
                        "message": "Forced temporary write failure",
                        "request_id": "fixture-error",
                    }))
                else:
                    route.continue_()

            page.on("response", capture_response)
            page.route("**/cleanlab/reviews/**", fail_first_save)
            page.goto(base_url, wait_until="networkidle")
            page.evaluate("window.localStorage.setItem('lv.visualize.setup', JSON.stringify({mode:'detector',unit:'object'})); window.location.reload()")
            page.wait_for_load_state("networkidle")
            expect(page.get_by_test_id("analysis-mode-detector")).to_be_checked()
            expect(page.get_by_test_id("detector-unit-object")).to_be_checked()
            page.get_by_test_id("model-choice-fixture-model").check()
            model_picker = page.get_by_test_id("visualize-models")
            if model_picker.evaluate("element => element.open"):
                model_picker.locator("summary").click()
            page.get_by_test_id("visualize-projections").locator("summary").click()
            page.get_by_test_id("projection-sumap").uncheck()
            page.get_by_test_id("projection-pca").check()
            page.get_by_test_id("visualize-projections").locator("summary").click()
            page.get_by_label("Image folder").fill(str(dataset))
            page.get_by_role("button", name="Add folder").click()
            page.get_by_role("button", name="Run analysis").click()
            expect(page.get_by_test_id("job-status")).to_contain_text("Completed", timeout=60000)
            expect(page.get_by_text("44 objects", exact=False)).to_be_visible()
            page.locator("details.visualize-label-quality-disclosure > summary").click()
            expect(page.get_by_test_id("label-quality-workspace")).to_be_visible()
            expect(page.get_by_test_id("label-quality-summary")).to_contain_text("4 suspected label issue")
            page.get_by_test_id("label-quality-tab-suspected").click()
            expect(page.get_by_test_id("label-quality-candidate")).to_have_count(4)
            page.get_by_test_id("label-quality-candidate").nth(1).get_by_test_id("cleanlab-review-candidate").click()
            expect(page.get_by_test_id("cleanlab-position")).to_contain_text("Result 2 of 4")
            expect(page.locator(".cleanlab-source-panel figcaption")).to_contain_text("scene.png")
            expect(page.get_by_test_id("cleanlab-target-box")).to_have_count(1)
            page.get_by_role("button", name="Return to suspected labels").click()
            page.get_by_test_id("cleanlab-start").click()
            expect(page.get_by_test_id("cleanlab-position")).to_contain_text("Result 1 of 4")
            expect(page.get_by_test_id("cleanlab-current-label")).to_be_visible()
            expect(page.get_by_test_id("cleanlab-suggested-label")).to_be_visible()
            expect(page.get_by_test_id("cleanlab-target-box")).to_have_count(1)
            expect(page.get_by_test_id("cleanlab-review-state")).to_have_text("Not reviewed")
            expect(page.get_by_test_id("cleanlab-save")).to_be_disabled()
            assert candidate_pages and candidate_pages[-1]["total"] == 4

            selected = candidate_pages[-1]["candidates"][0]
            rect = page.get_by_test_id("cleanlab-target-box").locator("rect")
            for attribute, expected in zip(("x", "y", "width", "height"), (
                selected["bbox"][0] - selected["bbox"][2] / 2,
                selected["bbox"][1] - selected["bbox"][3] / 2,
                selected["bbox"][2], selected["bbox"][3],
            ), strict=True):
                assert abs(float(rect.get_attribute(attribute)) - expected) < 1e-8

            page.set_viewport_size({"width": 390, "height": 844})
            expect(page.get_by_test_id("cleanlab-target-box")).to_have_count(1)
            alignment = page.locator(".cleanlab-image-art").evaluate("""art => {
                const image = art.querySelector('img').getBoundingClientRect();
                const box = art.querySelector('svg').getBoundingClientRect();
                return Math.max(Math.abs(image.x-box.x), Math.abs(image.y-box.y), Math.abs(image.width-box.width), Math.abs(image.height-box.height));
            }""")
            assert alignment < 1.0
            page.get_by_role("button", name="Open full-size image").click()
            dialog = page.locator(".source-preview-dialog")
            expect(dialog).to_be_visible()
            expect(dialog.get_by_role("button", name="100%", exact=True)).to_be_enabled()
            for control in ("100%", "Fit"):
                dialog.get_by_role("button", name=control, exact=True).click()
                modal_alignment = dialog.locator(".source-preview-art").evaluate("""art => {
                    const image = art.querySelector('img').getBoundingClientRect();
                    const box = art.querySelector('svg').getBoundingClientRect();
                    return Math.max(Math.abs(image.x-box.x), Math.abs(image.y-box.y), Math.abs(image.width-box.width), Math.abs(image.height-box.height));
                }""")
                assert modal_alignment < 1.0
            dialog.get_by_role("button", name="Close").click()

            # Simulate a storage error: the selected choice stays visible, and
            # retry reuses the same operation ID so a lost response is safe.
            page.get_by_label("Accept suggestion").check()
            expect(page.get_by_test_id("cleanlab-save")).to_be_enabled()
            page.get_by_test_id("cleanlab-save").click()
            expect(page.get_by_role("alert")).to_contain_text("Forced temporary write failure")
            expect(page.get_by_label("Accept suggestion")).to_be_checked()
            expect(page.get_by_role("button", name="Retry save")).to_be_visible()
            page.get_by_role("button", name="Retry save").click()
            expect(page.get_by_test_id("cleanlab-saved-decision")).to_contain_text("Accepted suggestion")
            assert len(save_bodies) == 2
            assert save_bodies[0]["operation_id"] == save_bodies[1]["operation_id"]
            expect(page.get_by_test_id("cleanlab-position")).to_contain_text("Result 1 of 4")

            # Unsaved navigation offers both continue and discard without
            # silently changing the candidate.
            page.get_by_role("button", name="Next", exact=True).click()
            expect(page.get_by_test_id("cleanlab-position")).to_contain_text("Result 2 of 4")
            expect(page.locator(".cleanlab-source-panel figcaption")).to_contain_text("scene.png")
            selected_second = candidate_pages[-1]["candidates"][1]
            assert selected_second["obj_index"] != selected["obj_index"]
            page.get_by_label("Keep original label").check()
            page.get_by_role("button", name="Next", exact=True).click()
            guard = page.get_by_role("alertdialog", name="Unsaved decision")
            expect(guard).to_be_visible()
            guard.get_by_role("button", name="Continue reviewing").click()
            expect(page.get_by_label("Keep original label")).to_be_checked()
            page.get_by_test_id("cleanlab-save").click()
            expect(page.get_by_test_id("cleanlab-saved-decision")).to_contain_text("Kept original label")

            def fail_with_revision_conflict(route):
                route.fulfill(status=409, content_type="application/json", body=json.dumps({
                    "code": "CLEANLAB_REVIEW_CONFLICT",
                    "message": "Forced concurrent review conflict",
                    "request_id": "fixture-conflict",
                }))

            page.route("**/cleanlab/reviews/**", fail_with_revision_conflict)
            page.get_by_label("Accept suggestion").check()
            page.get_by_test_id("cleanlab-save").click()
            expect(page.get_by_role("alert")).to_contain_text("Forced concurrent review conflict")
            expect(page.get_by_role("button", name="Reload current decision")).to_be_visible()
            page.unroute("**/cleanlab/reviews/**", fail_with_revision_conflict)
            page.get_by_role("button", name="Reload current decision").click()
            expect(page.get_by_test_id("cleanlab-saved-decision")).to_contain_text("Kept original label")
            expect(page.get_by_label("Keep original label")).to_be_checked()
            page.get_by_role("button", name="Next", exact=True).click()
            expect(page.get_by_test_id("cleanlab-position")).to_contain_text("Result 3 of 4")

            page.get_by_label("Keep original label").check()
            page.get_by_role("button", name="Next", exact=True).click()
            page.get_by_role("alertdialog").get_by_role("button", name="Discard draft").click()
            expect(page.get_by_test_id("cleanlab-position")).to_contain_text("Result 4 of 4")
            page.get_by_role("button", name="Previous").click()
            expect(page.get_by_test_id("cleanlab-position")).to_contain_text("Result 3 of 4")
            page.get_by_role("radio", name="Relabel").check()
            relabel = page.get_by_label("New class")
            other_class = "dog" if page.get_by_test_id("cleanlab-current-label").inner_text() == "cat" else "cat"
            relabel.select_option(label=other_class)
            page.get_by_test_id("cleanlab-save").click()
            expect(page.get_by_test_id("cleanlab-saved-decision")).to_contain_text("Relabeled")
            expect(page.get_by_test_id("cleanlab-position")).to_contain_text("Result 3 of 4")

            def fail_source_image(route):
                route.fulfill(status=404, content_type="application/json", body=json.dumps({
                    "code": "NOT_FOUND", "message": "Forced missing source image", "request_id": "fixture-image-error",
                }))

            page.route("**/api/v1/runs/*/images/*", fail_source_image)
            page.get_by_role("button", name="Next", exact=True).click()
            expect(page.get_by_test_id("cleanlab-position")).to_contain_text("Result 4 of 4")
            expect(page.get_by_role("alert")).to_contain_text("source image or target box is unavailable")
            expect(page.get_by_test_id("cleanlab-save")).to_be_disabled()
            page.unroute("**/api/v1/runs/*/images/*", fail_source_image)
            page.get_by_role("button", name="Retry image").click()
            page.wait_for_function("() => { const image = document.querySelector('.cleanlab-image-art img'); return Boolean(image && image.complete && image.naturalWidth > 0); }")
            page.get_by_label("Defer for review").focus()
            page.keyboard.press("Space")
            page.get_by_test_id("cleanlab-save").focus()
            page.keyboard.press("Enter")
            expect(page.get_by_test_id("cleanlab-review-state")).to_have_text("Deferred for review")
            expect(page.get_by_test_id("cleanlab-saved-decision")).to_contain_text("Deferred for review")
            expect(page.get_by_role("button", name="Next", exact=True)).to_be_disabled()

            page.get_by_role("button", name="Return to suspected labels").click()
            expect(page.get_by_test_id("label-quality-candidate-grid")).to_be_visible()
            page.get_by_test_id("label-quality-candidate").nth(0).get_by_test_id("cleanlab-review-candidate").click()
            expect(page.get_by_test_id("cleanlab-saved-decision")).to_contain_text("Accepted suggestion")
            expect(page.get_by_test_id("cleanlab-position")).to_contain_text("Result 1 of 4")
            def decisions():
                rows = page.request.get(f"{base_url}/api/v1/runs/{application.state.current_run_id}/cleanlab/candidates",
                                        params={"model_id": "fixture-model"}).json()["candidates"]
                return [row["review"] for row in rows]

            original = decisions()
            assert [row["decision"] for row in original] == ["accept_suggestion", "keep_original", "relabel", "defer"]
            page.get_by_role("button", name="Return to suspected labels").click()
            page.get_by_test_id("cleanlab-review-candidate").nth(3).click()
            page.get_by_label("Keep original label").check()
            page.get_by_test_id("cleanlab-save").click()
            expect(page.get_by_test_id("cleanlab-review-state")).to_have_text("Kept original label")
            page.get_by_role("button", name="Return to suspected labels").click()
            page.get_by_test_id("cleanlab-review-candidate").nth(3).click()
            expect(page.get_by_label("Keep original label")).to_be_checked()
            updated = decisions()
            assert original[:3] == updated[:3] and updated[3]["revision"] == original[3]["revision"] + 1
            browser.close()
    finally:
        if server is not None:
            server.should_exit = True
        if server_thread is not None:
            server_thread.join(timeout=10)

    assert _source_hashes(dataset) == before


def test_cleanlab_r3_crosses_candidate_30_and_resumes_first_unreviewed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    if not (ROOT / "web" / "dist" / "index.html").is_file():
        pytest.skip("build the React workspace with npm run build before this E2E")

    train = _cleanlab_cross_page_fixture(tmp_path / "cleanlab-cross-page")
    before = _source_hashes(train)
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cleanlab-cache"))
    application = create_app(
        model_catalog=lambda: ["fixture-model"],
        model_loader=_cross_page_fixture_model,
    )
    server = server_thread = None
    try:
        server, server_thread, base_url = _start_api(application)
        from playwright.sync_api import expect, sync_playwright

        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1450, "height": 1050})
            page.set_default_timeout(30000)
            page.add_init_script("window.localStorage.setItem('lv.interfaceLanguage.v2', 'en'); window.localStorage.setItem('lv.visualize.setup', JSON.stringify({mode:'classifier',unit:'image'}))")
            page.goto(base_url, wait_until="networkidle")
            page.get_by_test_id("model-choice-fixture-model").check()
            model_picker = page.get_by_test_id("visualize-models")
            if model_picker.evaluate("element => element.open"):
                model_picker.locator("summary").click()
            projections = page.get_by_test_id("visualize-projections")
            projections.locator("summary").click()
            page.get_by_test_id("projection-sumap").uncheck()
            page.get_by_test_id("projection-pca").check()
            projections.locator("summary").click()
            page.get_by_label("Image folder").fill(str(train))
            page.get_by_role("button", name="Add folder").click()
            page.get_by_role("button", name="Run analysis").click()
            expect(page.get_by_test_id("job-status")).to_contain_text("Completed", timeout=90000)
            expect(page.get_by_test_id("embedding-point")).to_have_count(341)
            with page.expect_response(
                lambda response: response.url.endswith("/label-quality") and response.ok,
                timeout=30000,
            ) as quality_response_info:
                page.locator("details.visualize-label-quality-disclosure > summary").click()
            expect(page.get_by_test_id("label-quality-summary")).to_contain_text("31 suspected label issue")
            quality_result = quality_response_info.value.json()
            assert quality_result["mismatch_count"] == 31
            run_id = quality_result["run_id"]
            initial = page.request.get(
                f"{base_url}/api/v1/runs/{run_id}/cleanlab/candidates",
                params={"model_id": "fixture-model", "offset": 0, "limit": 30},
            )
            assert initial.ok, initial.text()
            first_page = initial.json()
            assert first_page["total"] == 31 and len(first_page["candidates"]) == 30
            for offset, candidate in enumerate(first_page["candidates"][:29]):
                decision = "defer" if offset == 0 else ("accept_suggestion" if offset % 2 else "keep_original")
                saved = page.request.put(
                    f"{base_url}/api/v1/runs/{run_id}/cleanlab/reviews/{candidate['record_id']}",
                    data={
                        "model_id": "fixture-model", "snapshot_id": first_page["snapshot_id"],
                        "expected_revision": 0, "operation_id": f"r3-prefill-{offset}",
                        "decision": decision, "suggested_label": candidate["suggested"],
                    },
                )
                assert saved.ok, saved.text()

            page.get_by_test_id("label-quality-tab-suspected").click()
            expect(page.get_by_test_id("label-quality-candidate")).to_have_count(30)
            page.get_by_test_id("cleanlab-review-candidate").nth(29).click()
            expect(page.get_by_test_id("cleanlab-position")).to_contain_text("Result 30 of 31")
            expect(page.get_by_test_id("cleanlab-position")).to_contain_text("image-29-10.png")
            assert "/images/339" in page.locator(".cleanlab-image-art img").get_attribute("src")
            page.get_by_label("Keep original label").check()
            page.get_by_test_id("cleanlab-save").click()
            expect(page.get_by_test_id("cleanlab-saved-decision")).to_contain_text("Kept original label")
            page.get_by_role("button", name="Next", exact=True).click()
            expect(page.get_by_test_id("cleanlab-position")).to_contain_text("image-30-10.png")
            expect(page.get_by_role("button", name="Next", exact=True)).to_be_disabled()
            last = page.request.get(f"{base_url}/api/v1/runs/{run_id}/cleanlab/candidates",
                                    params={"model_id": "fixture-model", "offset": 30}).json()["candidates"][0]
            assert last["record_id"] != first_page["candidates"][29]["record_id"]
            page.get_by_role("button", name="Previous", exact=True).click()
            expect(page.get_by_test_id("cleanlab-saved-decision")).to_contain_text("Kept original label")
            page.get_by_role("button", name="Return to suspected labels").click()
            expect(page.get_by_test_id("cleanlab-review-candidate").nth(29)).to_be_focused()

            # The first 30 positions are paged from the complete ranking. Once
            # #30 is final, first-unreviewed lookup opens #31 on page two.
            page.get_by_test_id("cleanlab-start").click()
            expect(page.get_by_test_id("cleanlab-position")).to_contain_text("Result 31 of 31")
            expect(page.get_by_test_id("cleanlab-position")).to_contain_text("image-30-10.png")
            assert "/images/340" in page.locator(".cleanlab-image-art img").get_attribute("src")
            page.get_by_label("Accept suggestion").check()
            page.get_by_test_id("cleanlab-save").click()
            expect(page.get_by_test_id("cleanlab-review-state")).to_contain_text("Accepted suggestion")
            expect(page.get_by_role("button", name="Next", exact=True)).to_be_disabled()
            page.get_by_role("button", name="Return to suspected labels").click()
            page.get_by_test_id("label-quality-candidate").nth(29).get_by_test_id("cleanlab-review-candidate").click()
            expect(page.get_by_test_id("cleanlab-position")).to_contain_text("Result 30 of 31")
            expect(page.get_by_test_id("cleanlab-saved-decision")).to_contain_text("Kept original label")
            page.get_by_role("button", name="Return to suspected labels").click()
            page.get_by_test_id("cleanlab-start").click()
            expect(page.get_by_test_id("cleanlab-position")).to_contain_text("Result 1 of 31")
            expect(page.get_by_test_id("cleanlab-review-state")).to_have_text("Deferred for review")
            page.set_viewport_size({"width": 390, "height": 844})
            expect(page.locator("#cleanlab-title")).to_be_focused()
            for target, rank in (("Next", 2), ("Previous", 1)):
                button = page.get_by_role("button", name=target, exact=True)
                for _ in range(160):
                    if button.evaluate("b => b === document.activeElement"):
                        break
                    page.keyboard.press("Tab")
                expect(button).to_be_focused()
                page.keyboard.press("Enter")
                expect(page.get_by_test_id("cleanlab-position")).to_contain_text(f"Result {rank} of 31")
                expect(page.locator("#cleanlab-title")).to_be_focused()
            browser.close()
    finally:
        if server is not None:
            server.should_exit = True
        if server_thread is not None:
            server_thread.join(timeout=10)

    assert _source_hashes(train) == before


def test_cleanlab_r4_requires_confirmation_when_model_suggestion_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    if not (ROOT / "web" / "dist" / "index.html").is_file():
        pytest.skip("build the React workspace with npm run build before this E2E")

    train = _cleanlab_cross_model_fixture(tmp_path / "cleanlab-cross-model")
    before = _source_hashes(train)
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cleanlab-cache"))
    application = create_app(
        model_catalog=lambda: ["fixture-model-a", "fixture-model-b"],
        model_loader=_cross_model_fixture_model,
    )
    server = server_thread = None
    try:
        server, server_thread, base_url = _start_api(application)
        from playwright.sync_api import expect, sync_playwright

        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1450, "height": 1050})
            page.set_default_timeout(30000)
            page.add_init_script("window.localStorage.setItem('lv.interfaceLanguage.v2', 'en'); window.localStorage.setItem('lv.visualize.setup', JSON.stringify({mode:'classifier',unit:'image'}))")
            saved_bodies = []
            saved_records = []
            jobs = []
            page.on("request", lambda req: jobs.append(req.url)
                    if req.method == "POST" and req.url.endswith("/api/v1/visualize/jobs") else None)

            def record_save(route):
                saved_records.append(route.request.url.split("/reviews/")[-1].split("?")[0])
                saved_bodies.append(json.loads(route.request.post_data or "{}"))
                route.continue_()

            page.route("**/cleanlab/reviews/**", record_save)
            page.goto(base_url, wait_until="networkidle")
            models = page.get_by_test_id("visualize-models")
            if not models.evaluate("element => element.open"):
                models.locator("summary").click()
            page.get_by_test_id("model-choice-fixture-model-a").check()
            page.get_by_test_id("model-choice-fixture-model-b").check()
            if models.evaluate("element => element.open"):
                models.locator("summary").click()
            projections = page.get_by_test_id("visualize-projections")
            projections.locator("summary").click()
            page.get_by_test_id("projection-sumap").uncheck()
            page.get_by_test_id("projection-pca").check()
            projections.locator("summary").click()
            page.get_by_label("Image folder").fill(str(train))
            page.get_by_role("button", name="Add folder").click()
            page.get_by_role("button", name="Run analysis").click()
            expect(page.get_by_test_id("job-status")).to_contain_text("Completed", timeout=60000)
            expect(page.get_by_test_id("embedding-point")).to_have_count(23)

            model_picker = page.get_by_label("Display model")
            model_picker.select_option("fixture-model-a")
            page.locator("details.visualize-label-quality-disclosure > summary").click()
            expect(page.get_by_test_id("label-quality-summary")).to_contain_text("1 suspected label issue")
            page.get_by_test_id("label-quality-tab-suspected").click()
            expect(page.get_by_test_id("label-quality-candidate")).to_have_count(1)
            page.get_by_test_id("cleanlab-review-candidate").click()
            expect(page.get_by_test_id("cleanlab-current-label")).to_have_text("A")
            expect(page.get_by_test_id("cleanlab-suggested-label")).to_have_text("B")

            # A model change must preserve or explicitly discard an unsaved
            # choice before the candidate workspace is remounted.
            page.get_by_label("Keep original label").check()
            expect(page.get_by_test_id("cleanlab-workspace")).to_have_attribute("data-dirty", "true")
            page.get_by_role("button", name="Show run setup").click()
            page.get_by_role("button", name="Run analysis", exact=True).click()
            guard = page.get_by_role("alertdialog", name="Unsaved decision")
            guard.get_by_role("button", name="Continue reviewing").click()
            expect(page.get_by_label("Keep original label")).to_be_checked()
            assert len(jobs) == 1
            previous_run = application.state.current_run_id
            page.get_by_role("button", name="Run analysis", exact=True).click()
            with page.expect_response(lambda res: res.url.endswith("/api/v1/visualize/jobs")
                                      and res.request.method == "POST") as launched:
                guard.get_by_role("button", name="Discard draft").click()
            assert launched.value.ok
            expect(page.get_by_test_id("job-status")).to_contain_text("Completed", timeout=60000)
            expect(page.get_by_test_id("embedding-point")).to_have_count(23)
            assert len(jobs) == 2 and application.state.current_run_id != previous_run
            assert not saved_bodies
            model_picker.select_option("fixture-model-a")
            disclosure = page.locator("details.visualize-label-quality-disclosure")
            if not disclosure.evaluate("el => el.open"):
                disclosure.locator("summary").click()
            page.get_by_test_id("label-quality-tab-suspected").click()
            page.get_by_test_id("cleanlab-review-candidate").click()
            expect(page.get_by_label("Keep original label")).not_to_be_checked()
            page.get_by_label("Keep original label").check()
            model_picker.select_option("fixture-model-b")
            guard = page.get_by_role("alertdialog", name="Unsaved decision")
            expect(guard).to_be_visible()
            expect(model_picker).to_have_value("fixture-model-a")
            guard.get_by_role("button", name="Continue reviewing").click()
            expect(page.get_by_label("Keep original label")).to_be_checked()
            model_picker.select_option("fixture-model-b")
            guard = page.get_by_role("alertdialog", name="Unsaved decision")
            expect(guard).to_be_visible()
            guard.get_by_role("button", name="Discard draft").click()
            expect(model_picker).to_have_value("fixture-model-b")
            model_picker.select_option("fixture-model-a")
            expect(page.get_by_test_id("label-quality-summary")).to_contain_text("1 suspected label issue")
            page.get_by_test_id("label-quality-tab-suspected").click()
            page.get_by_test_id("cleanlab-review-candidate").click()
            expect(page.get_by_test_id("cleanlab-suggested-label")).to_have_text("B")

            page.get_by_label("Accept suggestion").check()
            page.get_by_test_id("cleanlab-save").click()
            expect(page.get_by_test_id("cleanlab-saved-decision")).to_contain_text("Accepted suggestion · B")
            assert saved_bodies[-1]["suggested_label"] == "B"
            page.get_by_role("button", name="Return to suspected labels").click()

            model_picker.select_option("fixture-model-b")
            expect(page.get_by_test_id("label-quality-summary")).to_contain_text("1 suspected label issue")
            page.get_by_test_id("label-quality-tab-suspected").click()
            page.get_by_test_id("cleanlab-review-candidate").click()
            expect(page.get_by_test_id("cleanlab-suggested-label")).to_have_text("C")
            expect(page.get_by_test_id("cleanlab-saved-decision")).to_contain_text("Accepted suggestion")
            expect(page.get_by_test_id("cleanlab-saved-decision")).to_contain_text("fixture-model-a: B was suggested")
            expect(page.get_by_label("Accept suggestion")).not_to_be_checked()
            expect(page.get_by_test_id("cleanlab-save")).to_be_disabled()
            assert len(saved_bodies) == 1

            page.get_by_role("button", name="Return to suspected labels").click()
            expect(page.get_by_role("alertdialog")).to_have_count(0)
            page.get_by_test_id("cleanlab-review-candidate").click()
            expect(page.get_by_test_id("cleanlab-save")).to_be_disabled()
            expect(page.get_by_test_id("cleanlab-suggested-label")).to_have_text("C")
            assert len(saved_bodies) == 1
            page.get_by_label("Accept suggestion").check()
            expect(page.get_by_test_id("cleanlab-save")).to_be_enabled()
            pending = []
            page.route("**/cleanlab/reviews/**", lambda route: pending.append(route), times=1)
            page.get_by_test_id("cleanlab-save").click()
            expect(page.get_by_test_id("cleanlab-save")).to_be_disabled()
            page.get_by_role("button", name="Compare", exact=True).click()
            expect(page.get_by_role("alertdialog")).to_have_count(0)
            expect(page.get_by_test_id("cleanlab-workspace")).to_be_visible()
            assert len(pending) == 1
            attempted = pending[0].request.post_data_json
            pending[0].fulfill(status=500, json={"code": "WRITE_FAILED", "message": "Retry needed", "request_id": "r5"})
            expect(page.get_by_label("Accept suggestion")).to_be_checked()
            page.get_by_role("button", name="Retry save").click()
            expect(page.get_by_test_id("cleanlab-saved-decision")).to_contain_text("Accepted suggestion · C")
            assert saved_bodies[-1] == attempted
            assert len(saved_bodies) == 2
            assert saved_bodies[-1]["suggested_label"] == "C"
            assert saved_bodies[-1]["expected_revision"] == 1
            assert [body["model_id"] for body in saved_bodies] == ["fixture-model-a", "fixture-model-b"]
            assert saved_bodies[0]["snapshot_id"] == saved_bodies[1]["snapshot_id"]
            assert saved_records[0] and saved_records[0] == saved_records[1]
            stored = page.request.get(
                f"{base_url}/api/v1/runs/{application.state.current_run_id}/cleanlab/candidates",
                params={"model_id": "fixture-model-b"},
            ).json()["candidates"][0]["review"]
            assert stored["revision"] == 2 and stored["suggested_label"] == "C"

            page.get_by_label("Keep original label").check()
            page.get_by_role("button", name="Compare", exact=True).click()
            dialog = page.get_by_role("alertdialog", name="Unsaved decision")
            expect(dialog).to_be_visible()
            assert page.get_by_role("button", name="Visualize", exact=True).get_attribute("aria-current") == "page"
            dialog.get_by_role("button", name="Continue reviewing").click()
            expect(dialog).to_have_count(0)
            expect(page.get_by_label("Keep original label")).to_be_checked()
            page.get_by_role("button", name="Compare", exact=True).click()
            dialog = page.get_by_role("alertdialog", name="Unsaved decision")
            expect(dialog).to_be_visible()
            dialog.get_by_role("button", name="Discard draft").click()
            expect(page.get_by_role("button", name="Compare", exact=True)).to_have_attribute("aria-current", "page")
            browser.close()
    finally:
        if server is not None:
            server.should_exit = True
        if server_thread is not None:
            server_thread.join(timeout=10)

    assert _source_hashes(train) == before


def test_cleanlab_r5_keyboard_review_and_focus_return(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    if not (ROOT / "web" / "dist" / "index.html").is_file():
        pytest.skip("build the React workspace with npm run build before this E2E")

    train = _label_quality_fixture(tmp_path / "cleanlab-keyboard")
    before = _source_hashes(train)
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cleanlab-cache"))
    application = create_app(
        model_catalog=lambda: ["fixture-model"],
        model_loader=_worker_fixture_model,
    )
    server = server_thread = None
    try:
        server, server_thread, base_url = _start_api(application)
        from playwright.sync_api import expect, sync_playwright

        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1450, "height": 1050})
            page.set_default_timeout(30000)
            page.add_init_script("window.localStorage.setItem('lv.interfaceLanguage.v2', 'en'); window.localStorage.setItem('lv.visualize.setup', JSON.stringify({mode:'classifier',unit:'image'}))")
            page.goto(base_url, wait_until="networkidle")
            page.get_by_test_id("model-choice-fixture-model").check()
            models = page.get_by_test_id("visualize-models")
            if models.evaluate("element => element.open"):
                models.locator("summary").click()
            projections = page.get_by_test_id("visualize-projections")
            projections.locator("summary").click()
            page.get_by_test_id("projection-sumap").uncheck()
            page.get_by_test_id("projection-pca").check()
            projections.locator("summary").click()
            page.get_by_label("Image folder").fill(str(train))
            page.get_by_role("button", name="Add folder").click()
            page.get_by_role("button", name="Run analysis").click()
            expect(page.get_by_test_id("job-status")).to_contain_text("Completed", timeout=60000)
            expect(page.get_by_test_id("embedding-point")).to_have_count(23)

            page.set_viewport_size({"width": 390, "height": 844})
            page.route("**/label-quality", lambda route: route.fulfill(status=500, json={
                "code": "LABEL_QUALITY_FAILED", "message": "Analysis failed", "request_id": "test",
            }), times=1)

            def tab_until(selector: str, *, reverse: bool = False, limit: int = 100) -> None:
                for _ in range(limit):
                    if page.evaluate("selector => document.activeElement?.matches(selector) || false", selector):
                        return
                    page.keyboard.press("Shift+Tab" if reverse else "Tab")
                state = page.evaluate("() => ({active: document.activeElement?.outerHTML?.slice(0,240), candidates: Array.from(document.querySelectorAll('button[data-testid]')).filter(element => element.offsetParent !== null).map(element => element.dataset.testid)})")
                raise AssertionError(f"keyboard focus did not reach {selector}; {state}")

            tab_until("details.visualize-label-quality-disclosure > summary")
            page.keyboard.press("Enter")
            expect(page.get_by_test_id("label-quality-workspace")).to_be_visible()
            expect(page.locator(".label-quality-error")).to_be_visible()
            expect(page.get_by_test_id("cleanlab-start")).to_have_count(0)
            tab_until(".label-quality-error button")
            page.keyboard.press("Enter")
            expect(page.get_by_test_id("label-quality-summary")).to_be_visible()
            expect(page.get_by_test_id("label-quality-tab-suspected")).to_be_visible()
            tab_until("button[data-testid='label-quality-tab-suspected']")
            page.keyboard.press("Enter")
            expect(page.get_by_test_id("cleanlab-start")).to_be_visible()
            tab_until("button[data-testid='cleanlab-review-candidate']")
            page.keyboard.press("Enter")
            expect(page.get_by_test_id("cleanlab-workspace")).to_be_visible()
            expect(page.get_by_test_id("cleanlab-current-label")).to_be_visible()
            expect(page.get_by_test_id("cleanlab-suggested-label")).to_be_visible()
            page.wait_for_function("() => { const image=document.querySelector('.cleanlab-image-art img'); return Boolean(image && image.complete && image.naturalWidth > 0); }")

            expect(page.locator("#cleanlab-title")).to_be_focused()
            expect(page.get_by_test_id("cleanlab-target-box")).to_have_count(0)
            # Evidence is a separate request. Disabled radio groups are skipped by Tab.
            expect(page.locator("input[name='cleanlab-decision'][value='accept_suggestion']")).to_be_enabled()
            tab_until("input[name='cleanlab-decision'][value='accept_suggestion']")
            page.keyboard.press("Space")
            page.keyboard.press("ArrowDown")
            page.keyboard.press("ArrowDown")
            tab_until(".cleanlab-relabel-label select")
            page.keyboard.press("ArrowDown")
            expect(page.get_by_label("New class")).to_have_value("banana")
            tab_until("button[data-testid='cleanlab-save']")
            page.keyboard.press("Enter")
            expect(page.get_by_test_id("cleanlab-saved-decision")).to_contain_text("Relabeled")

            tab_until("header.cleanlab-header button:last-child", reverse=True)
            page.keyboard.press("Enter")
            expect(page.get_by_test_id("label-quality-candidate-grid")).to_be_visible()
            expect(page.get_by_test_id("cleanlab-review-candidate")).to_be_focused()
            tab_until("button[data-testid='cleanlab-start']", reverse=True)
            page.keyboard.press("Enter")
            expect(page.get_by_test_id("cleanlab-saved-decision")).to_contain_text("Relabeled")
            tab_until("header.cleanlab-header button:last-child")
            page.keyboard.press("Enter")
            expect(page.get_by_test_id("cleanlab-start")).to_be_focused()
            browser.close()
    finally:
        if server is not None:
            server.should_exit = True
        if server_thread is not None:
            server_thread.join(timeout=10)

    assert _source_hashes(train) == before


def test_lv_web_01_lq_01_visible_streamlit_react_real_model_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    """Run the same pinned-model label-quality journey in both visible UIs."""
    if not (ROOT / "web" / "dist" / "index.html").is_file():
        pytest.skip("build the React workspace with npm run build before this E2E")

    import base64
    import numpy as np
    from _utils import available_models, load_model
    from .conftest import _ensure_sidebar, _stop_process_tree, load_app, wait_idle

    models_dir = _pinned_dinov2_models_dir(tmp_path)
    train = _label_quality_fixture(tmp_path / "shared-label-quality-fixture")
    before = _source_hashes(train)
    cache_dir = tmp_path / "shared-cache"
    monkeypatch.setenv("LV_CACHE_DIR", str(cache_dir))
    application = create_app(
        model_catalog=lambda: available_models(models_dir),
        model_loader=lambda model_id: load_model(model_id, models_dir=models_dir),
    )
    server = server_thread = legacy_process = legacy_log = browser = None
    try:
        server, server_thread, base_url = _start_api(application)
        parity_root = tmp_path / "streamlit-reference"
        parity_root.mkdir()
        legacy_process, legacy_log, legacy_url = _start_streamlit_for_react_parity(
            models_dir, parity_root, cache_dir=cache_dir,
        )

        from playwright.sync_api import expect, sync_playwright

        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            react_page = browser.new_page(viewport={"width": 1500, "height": 1100})
            react_page.set_default_timeout(30000)
            react_page.add_init_script("window.localStorage.setItem('lv.interfaceLanguage.v2', 'en'); window.localStorage.setItem('lv.visualize.setup', JSON.stringify({mode:'classifier',unit:'image'}))")
            label_quality_payloads = []

            def capture_label_quality(response):
                if response.ok and "/label-quality" in response.url:
                    label_quality_payloads.append(response.json())

            react_page.on("response", capture_label_quality)
            react_page.goto(base_url, wait_until="networkidle")
            react_page.get_by_test_id("model-choice-dinov2_vits14").check()
            model_picker = react_page.get_by_test_id("visualize-models")
            if model_picker.evaluate("element => element.open"):
                model_picker.locator("summary").click()
            react_page.get_by_test_id("visualize-projections").locator("summary").click()
            react_page.get_by_test_id("projection-sumap").uncheck()
            react_page.get_by_test_id("projection-pca").check()
            react_page.get_by_test_id("visualize-projections").locator("summary").click()
            react_page.get_by_label("Image folder").fill(str(train))
            react_page.get_by_role("button", name="Add folder").click()
            react_page.get_by_role("button", name="Run analysis").click()
            expect(react_page.get_by_test_id("job-status")).to_contain_text(
                "Completed", timeout=300000,
            )
            expect(react_page.get_by_test_id("embedding-point")).to_have_count(23)
            react_page.locator("details.visualize-label-quality-disclosure > summary").click()
            expect(react_page.get_by_test_id("label-quality-confusion-matrix")).to_be_visible()
            assert label_quality_payloads, "React did not request label-quality results"
            react_result = label_quality_payloads[-1]
            assert react_result["model_id"] == "dinov2_vits14"
            assert react_result["k"] == 10
            assert react_result["record_count"] == 23
            react_page.get_by_test_id("label-quality-tab-suspected").click()
            react_candidates = react_page.get_by_test_id("label-quality-candidate").all_inner_texts()
            assert len(react_candidates) == len(react_result["candidates"])
            for candidate, visible_candidate in zip(
                react_result["candidates"], react_candidates, strict=True,
            ):
                assert f"{candidate['own']} → {candidate['suggested']}" in visible_candidate
                assert candidate["filename"] in visible_candidate
                suggested_pct = round(candidate["suggested_frac"] * 100)
                assert f"Suggested class in {suggested_pct}% of neighbors" in visible_candidate

            react_page.get_by_test_id("label-quality-tab-confusion").click()
            react_matrix = react_page.get_by_test_id("label-quality-confusion-matrix")
            react_visible_confusion = [
                [float(value.removesuffix("%")) for value in row.locator("td").all_text_contents()]
                for row in react_matrix.locator("tbody tr").all()
            ]
            np.testing.assert_array_equal(
                np.asarray(react_visible_confusion),
                np.round(np.asarray(react_result["confusion"]) * 100, 1),
            )

            legacy_page = browser.new_page(viewport={"width": 1920, "height": 1080})
            legacy_page.set_default_timeout(30000)
            load_app(legacy_page, legacy_url)
            legacy_page.locator(".st-key-viz_mode").get_by_text("Image Classifier").click()
            wait_idle(legacy_page)
            _add_visible_streamlit_folder(legacy_page, train)
            methods = legacy_page.locator(".st-key-viz_methods")
            methods.get_by_role("button", name="Clear all").click()
            wait_idle(legacy_page)
            methods.locator("[data-baseweb='select']").click()
            legacy_page.get_by_role("option", name="PCA", exact=True).click()
            legacy_page.keyboard.press("Escape")
            wait_idle(legacy_page)
            _ensure_sidebar(legacy_page)
            legacy_page.locator(".st-key-run_viz button").click()
            legacy_page.wait_for_selector(
                ".st-key-viz_scatter_wrap g.points path", timeout=300000,
            )
            wait_idle(legacy_page, timeout=60000)

            expander = legacy_page.locator(
                "details summary", has_text="標錯偵測 / 類別混淆",
            ).first
            expander.click()
            legacy_page.get_by_role("tab", name="🩹 疑似標錯").click()
            legacy_visible_text = legacy_page.locator("[data-testid='stMain']").inner_text()
            expected_candidates = react_result["candidates"]
            if expected_candidates:
                assert f"共 {len(expected_candidates)} 個物件" in legacy_visible_text
                for candidate in expected_candidates:
                    pair = f"{candidate['own']} → {candidate['suggested']}"
                    pct = f"({round(candidate['suggested_frac'] * 100):.0f}%)"
                    assert pair in legacy_visible_text, pair
                    assert pct in legacy_visible_text, (pair, pct)
            else:
                assert "沒有明顯的疑似標錯" in legacy_visible_text

            legacy_page.get_by_role("tab", name="🔀 類別混淆 / 分離度").click()
            legacy_plot = legacy_page.locator(
                ".st-key-conf_hm_dinov2_vits14 .js-plotly-plot",
            )
            legacy_plot.wait_for(state="visible")
            assert legacy_plot.evaluate("plot => plot.data[0].zmin === 0 && plot.data[0].zmax === 100")
            expect(react_page.get_by_test_id("label-quality-scale")).to_contain_text("鄰居 %")
            streamlit_visible_confusion = legacy_plot.evaluate("plot => plot.data[0].z")
            if isinstance(streamlit_visible_confusion, dict) and "bdata" in streamlit_visible_confusion:
                encoded = base64.b64decode(streamlit_visible_confusion["bdata"])
                values = np.frombuffer(encoded, dtype=streamlit_visible_confusion["dtype"])
                shape = tuple(
                    int(value) for value in streamlit_visible_confusion.get("shape", "").split(",")
                    if value
                )
                streamlit_visible_confusion = values.reshape(shape)
            np.testing.assert_array_equal(
                np.asarray(streamlit_visible_confusion, dtype=float),
                np.round(np.asarray(react_result["confusion"]) * 100, 1),
            )
            assert _source_hashes(train) == before
            browser.close()
            browser = None
    finally:
        if legacy_process is not None:
            _stop_process_tree(legacy_process)
        if legacy_log is not None:
            legacy_log.close()
        if server is not None:
            server.should_exit = True
        if server_thread is not None:
            server_thread.join(timeout=10)
    assert _source_hashes(train) == before
