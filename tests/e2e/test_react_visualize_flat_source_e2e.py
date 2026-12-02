"""Compare flat annotated detector sources through both Visualize interfaces."""

from __future__ import annotations

import hashlib
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from _utils import available_models, load_model
from react_web_shell import create_app

from .conftest import _ensure_sidebar, _stop_process_tree, load_app, wait_idle
from .test_react_class_similarity_parity_e2e import (
    _create_streamlit_reference_worktree,
    _remove_streamlit_reference_worktree,
)
from .test_react_label_quality_e2e import _add_visible_streamlit_folder
from .test_react_web_shell_e2e import (
    ROOT,
    _is_run_summary_response,
    _pinned_dinov2_models_dir,
    _start_api,
    _start_streamlit_for_react_parity,
)

pytestmark = [pytest.mark.e2e, pytest.mark.react_default_locale]


def test_flat_detector_annotations_and_yaml_match_streamlit_in_visualize(tmp_path, monkeypatch):
    """Both UIs use the same flat images, class IDs, and real PCA projection."""
    if not (ROOT / "web" / "dist" / "index.html").is_file():
        pytest.skip("build the React workspace before running this E2E")
    pytest.importorskip("hnswlib")
    pytest.importorskip("streamlit")
    from playwright.sync_api import expect, sync_playwright

    models_dir = _pinned_dinov2_models_dir(tmp_path)
    dataset = tmp_path / "dataset"
    folder = dataset / "flat"
    (folder / "labels").mkdir(parents=True)
    (dataset / "data.yaml").write_text("names: {0: scratch, 1: stain}\n", encoding="utf-8")
    (folder / "classes.txt").write_text("wrong-first\nwrong-second\n", encoding="utf-8")
    (folder / "labels" / "02.txt").write_text("1 0.5 0.5 0.4 0.4\n", encoding="utf-8")
    labels = {"01.png": "scratch", "02.png": "stain", "03.png": "scratch", "04.png": "dent"}
    colors = [(220, 35, 45), (30, 190, 70), (35, 65, 215), (210, 180, 25)]
    for (filename, label), color in zip(labels.items(), colors):
        image = folder / filename
        Image.new("RGB", (64, 64), color).save(image)
        if filename != "02.png":
            image.with_suffix(".json").write_text(json.dumps({
                "imagePath": filename, "imageWidth": 64, "imageHeight": 64,
                "shapes": [{"label": label, "shape_type": "rectangle", "points": [[8, 10], [28, 34]]}],
            }), encoding="utf-8")

    def source_hashes():
        return {path.relative_to(dataset): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in dataset.rglob("*") if path.is_file()}

    original_hashes = source_hashes()
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "react-cache"))
    monkeypatch.delenv("NATIVEAPP_APP_ID", raising=False)
    application = create_app(
        model_catalog=lambda: available_models(models_dir),
        model_loader=lambda model_id: load_model(model_id, models_dir=models_dir),
    )
    legacy_root = _create_streamlit_reference_worktree(tmp_path / "streamlit-reference")
    react_server = react_thread = legacy_worker = legacy_log = None
    try:
        react_server, react_thread, react_url = _start_api(application)
        legacy_worker, legacy_log, legacy_url = _start_streamlit_for_react_parity(
            models_dir, tmp_path / "streamlit-run", source_root=legacy_root,
        )
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            react = browser.new_page(viewport={"width": 1560, "height": 1000})
            react.goto(react_url, wait_until="networkidle")
            react.get_by_test_id("analysis-mode").select_option("detector")
            react.get_by_test_id("detector-unit").select_option("image")
            react.get_by_test_id("model-choice-dinov2_vits14").check()
            react.get_by_test_id("projection-pca").check()
            react.get_by_test_id("projection-sumap").uncheck()
            react.get_by_role("textbox", name="影像資料夾").fill(str(folder))
            react.get_by_role("button", name="加入資料夾").click()
            with react.expect_response(lambda response: response.ok and _is_run_summary_response(response),
                                       timeout=120_000) as response:
                react.get_by_role("button", name="開始分析").click()
            run = response.value.json()
            expect(react.get_by_test_id("job-status")).to_contain_text("已完成", timeout=120_000)
            expect(react.get_by_test_id("embedding-point")).to_have_count(len(labels))
            titles = react.get_by_test_id("embedding-point").locator("title").all_text_contents()
            title_lines = [title.splitlines() for title in titles]
            visible_labels = {lines[0]: lines[1].removeprefix("類別：") for lines in title_lines}
            assert visible_labels == labels
            view = next(view for view in run["views"] if view["method"] == "pca")
            actual = {point["filename"]: [point["x"], point["y"]] for point in view["points"]}

            react.get_by_label("依類別篩選").select_option("dent")
            points = react.get_by_test_id("embedding-point")
            expect(points).to_have_count(1)
            points.click()
            react.get_by_test_id("selection-thumbnail").click()
            expect(react.get_by_test_id("selected-image-name")).to_have_text("04.png")
            react.get_by_label("顯示標註框").check()
            displayed = react.get_by_test_id("selected-image")
            expect(displayed).to_have_attribute("alt", "04.png")
            overlay_path = displayed.get_attribute("src")
            assert overlay_path.endswith("/overlay")
            overlay = react.request.get(react_url + overlay_path)
            assert overlay.ok
            with Image.open(BytesIO(overlay.body())) as overlaid_image:
                assert overlaid_image.convert("RGB").getpixel((8, 10)) == (231, 76, 60)

            legacy = browser.new_page(viewport={"width": 1920, "height": 1080})
            load_app(legacy, legacy_url)
            legacy.locator(".st-key-viz_mode").get_by_text("Object Detector", exact=True).click()
            wait_idle(legacy)
            legacy.locator(".st-key-viz_granularity").get_by_text("整張影像", exact=True).click()
            wait_idle(legacy)
            _add_visible_streamlit_folder(legacy, folder)
            methods = legacy.locator(".st-key-viz_methods")
            methods.get_by_role("button", name="Clear all").click()
            wait_idle(legacy)
            methods.locator("[data-baseweb='select']").click()
            legacy.get_by_role("option", name="PCA", exact=True).click()
            legacy.keyboard.press("Escape")
            wait_idle(legacy)
            _ensure_sidebar(legacy)
            legacy.locator(".st-key-run_viz button").click()
            points = legacy.locator(".st-key-viz_scatter_wrap g.points path")
            expect(points).to_have_count(len(labels), timeout=120_000)
            legacy_plot = legacy.locator(".st-key-viz_scatter_wrap .js-plotly-plot")
            reference = legacy_plot.evaluate("""plot => Object.fromEntries(plot.data.flatMap(trace =>
                trace.text.map((file, index) => [file, [trace.legendgroup, trace.x[index], trace.y[index]]])
            ))""")
            assert {name: values[0] for name, values in reference.items()} == labels
            react_xy = np.asarray([actual[name] for name in labels])
            legacy_xy = np.asarray([reference[name][1:] for name in labels])
            np.testing.assert_allclose(
                np.linalg.norm(react_xy[:, None] - react_xy[None, :], axis=2),
                np.linalg.norm(legacy_xy[:, None] - legacy_xy[None, :], axis=2),
                rtol=2e-4, atol=1e-5,
            )
            browser.close()
        assert source_hashes() == original_hashes
    finally:
        if react_server is not None:
            react_server.should_exit = True
        if react_thread is not None:
            react_thread.join(timeout=10)
        if legacy_worker is not None:
            _stop_process_tree(legacy_worker)
        if legacy_log is not None:
            legacy_log.close()
        _remove_streamlit_reference_worktree(legacy_root, temp_root=tmp_path)
