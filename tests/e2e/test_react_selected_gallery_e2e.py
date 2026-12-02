"""Visualize galleries use ranked defaults and keep selected batch operations uncapped."""
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pytest
from PIL import Image
from playwright.sync_api import expect, sync_playwright

from interaction import spatial_order
from react_web_shell import create_app
from .test_react_web_shell_e2e import _start_api


pytestmark = pytest.mark.e2e
ROOT = Path(__file__).resolve().parents[2]


def test_selected_gallery_sorts_pages_and_keeps_full_labeling_batch(tmp_path, monkeypatch):
    if not (ROOT / "web" / "dist" / "index.html").is_file():
        pytest.skip("build the React frontend before running this E2E")

    total = 245
    training_count = 123
    dataset = tmp_path / "gallery-input"
    for index in range(total):
        split = "train" if index < training_count else "test"
        path = dataset / split / ("apple" if index % 2 else "banana") / f"image-{total - index:03d}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (18, 18), (20 + index % 191, 10 + index * 17 % 227, 16 + index * 41 % 229)).save(path)

    def loader(_model):
        def embed(path):
            n = int(path.stem.rsplit("-", 1)[1])
            return np.asarray([1, *[np.sin(n * scale) for scale in (0.17, 0.29, 0.31, 0.43)]], dtype=np.float32)

        return embed

    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    server, thread, url = _start_api(create_app(model_catalog=lambda: ["fixture-model"], model_loader=loader))
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1520, "height": 1100})
            page.set_default_timeout(15_000)
            page.goto(url, wait_until="networkidle")
            page.get_by_test_id("projection-pca").check()
            page.get_by_test_id("projection-sumap").uncheck()
            for split in ("train", "test"):
                page.get_by_label("Image folder", exact=True).fill(str(dataset / split))
                page.get_by_role("button", name="Add folder", exact=True).click()

            def is_run(response):
                parts = urlparse(response.url).path.split("/")
                return response.ok and response.request.method == "GET" and parts[1:4] == ["api", "v1", "runs"] and len(parts) == 5

            with page.expect_response(is_run) as run_response:
                page.get_by_role("button", name="Run analysis", exact=True).click()
            run = run_response.value.json()
            run_url = run_response.value.url
            expect(page.get_by_test_id("embedding-point")).to_have_count(total)

            def ranked_indices(metric, limit):
                response = page.request.get(run_url + "/rankings", params={"model_id": "fixture-model", "metric": metric})
                assert response.ok
                return [row["index"] for row in response.json()["results"][:limit]]

            ranked_gallery = page.get_by_test_id("default-ranking-gallery")
            ranked_thumbnails = ranked_gallery.get_by_test_id("default-ranking-thumbnail")
            expect(ranked_thumbnails).to_have_count(50)
            outliers = ranked_indices("outlier", 50)
            assert ranked_thumbnails.evaluate_all("items => items.map(item => Number(item.dataset.index))") == outliers
            expect(ranked_gallery.get_by_test_id("default-ranking-gallery-status")).to_contain_text("No selection · Top 50 by Outlier score")
            expect(page.get_by_test_id("selection-count")).to_have_text("0 selected")
            expect(page.get_by_test_id("visualize-labeling-selection")).to_have_count(0)
            find_similar = page.get_by_test_id("find-selection-similar")
            expect(find_similar).to_be_disabled()
            ranked_thumbnails.first.click()
            expect(page.get_by_test_id("selected-image-name")).to_have_text(run["records"][outliers[0]]["filename"])
            page.get_by_role("button", name="Next ranked image").click()
            expect(page.get_by_test_id("selected-image-name")).to_have_text(run["records"][outliers[1]]["filename"])
            expect(page.get_by_test_id("selection-count")).to_have_text("0 selected")
            expect(page.get_by_test_id("add-selection-to-curation")).to_have_count(0)
            expect(page.get_by_test_id("ranking-export")).to_be_visible()

            rank_sort = ranked_gallery.get_by_label("Sort image thumbnails")
            rank_sort.select_option("disagreement")
            disagreements = ranked_indices("disagreement", 50)
            expect(ranked_gallery.get_by_test_id("default-ranking-gallery-status")).to_contain_text("Top 50 by Label disagreement")
            assert ranked_thumbnails.evaluate_all("items => items.map(item => Number(item.dataset.index))") == disagreements
            page.get_by_label("Filter by split").select_option("train")
            assert ranked_thumbnails.evaluate_all("items => items.map(item => Number(item.dataset.index))") == disagreements
            page.get_by_label("Filter by split").select_option("all")
            rank_sort.select_option("spatial")

            page.get_by_test_id("embedding-selection-mode-box").click()
            plot = page.locator("svg.visualize-scatter")
            corners = plot.evaluate("""svg => {
                svg.scrollIntoView({ block: 'center' });
                const view = svg.viewBox.baseVal;
                const matrix = svg.getScreenCTM();
                return [[view.x + 5, view.y + 5], [view.x + view.width - 5, view.y + view.height - 5]]
                    .map(([x, y]) => { const p = new DOMPoint(x, y).matrixTransform(matrix); return [p.x, p.y]; });
            }""")
            page.mouse.move(*corners[0])
            page.mouse.down()
            page.mouse.move(*corners[1], steps=10)
            page.mouse.up()
            expect(page.get_by_test_id("selection-count")).to_have_text(f"{total} selected")
            expect(ranked_gallery).to_have_count(0)
            expect(page.get_by_test_id("selected-image-name")).to_have_count(0)
            expect(page.get_by_test_id("selected-image-name")).to_have_count(0)

            def search_from_selection(index):
                with page.expect_response(lambda response: response.ok and response.url == run_url + "/similar") as similar:
                    find_similar.click()
                assert similar.value.request.post_data_json["query_index"] == index
                panel = page.get_by_test_id("similar-panel")
                expect(panel).to_contain_text(run["records"][index]["filename"])
                expect(panel.get_by_test_id("similar-result")).to_have_count(9)
                panel.get_by_role("button", name="Close similar search", exact=True).click()

            search_from_selection(0)

            gallery = page.get_by_test_id("selection-gallery")
            sort = gallery.get_by_label("Sort selected images")
            thumbnails = gallery.get_by_test_id("selection-thumbnail")
            expect(thumbnails).to_have_count(60)
            expect(sort).to_have_value("spatial")
            coordinates = np.empty((total, 2))
            for point in run["views"][0]["points"]:
                coordinates[point["index"]] = point["x"], point["y"]
            selection = list(range(total))

            def gallery_indices():
                return thumbnails.evaluate_all("items => items.map(item => Number(item.dataset.index))")

            assert gallery_indices() == spatial_order(coordinates, selection)[:60]
            sort.select_option("filename")
            filename_order = sorted(selection, key=lambda index: run["records"][index]["filename"])
            assert gallery_indices() == filename_order[:60]
            thumbnails.first.click()
            expect(page.get_by_test_id("selected-image-name")).to_have_text(run["records"][filename_order[0]]["filename"])
            page.get_by_test_id("selected-image-next").click()
            expect(page.get_by_test_id("selected-image-name")).to_have_text(run["records"][filename_order[1]]["filename"])
            search_from_selection(filename_order[1])

            for metric in ("disagreement", "outlier"):
                sort.select_option(metric)
                page.wait_for_function("""indices => JSON.stringify([...document.querySelectorAll('[data-testid=selection-thumbnail]')]
                    .map(item => Number(item.dataset.index))) === JSON.stringify(indices)""", arg=ranked_indices(metric, 60))

            page.get_by_label("Filter by split").select_option("train")
            status = gallery.get_by_test_id("selection-gallery-status")
            expect(status).to_contain_text(f"Showing 60 of {training_count}")
            expect(status).to_contain_text(f"{total} selected across all splits")
            page.get_by_label("Filter by split").select_option("all")

            load_more = gallery.get_by_role("button", name="Load more (+60)", exact=True)
            for count in (120, 180, 240):
                load_more.click()
                expect(thumbnails).to_have_count(count)
            expect(load_more).to_be_disabled()
            expect(gallery.get_by_test_id("selection-gallery-cap")).to_contain_text(f"all {total} selected records")
            details = gallery.get_by_test_id("selection-gallery-table")
            details.locator("summary").click()
            expect(details.locator("tbody tr")).to_have_count(240)
            assert [int(value) for value in details.locator("tbody td:first-child").all_text_contents()] == gallery_indices()

            labeling = gallery.get_by_test_id("visualize-labeling-selection")
            labeling.locator("summary").click()
            expect(labeling.get_by_label("Labeling task")).to_have_value("verify")
            page.route("**/review-handoff", lambda route: route.fulfill(json={
                "handoff_id": "gallery-test", "round_id": "gallery-round", "sent": total, "skipped_handled": 0,
            }))
            with page.expect_request(lambda request: request.method == "POST" and request.url.endswith("/review-handoff")) as handoff:
                labeling.get_by_role("button", name="Send", exact=True).click()
            assert handoff.value.post_data_json["indices"] == selection
            assert handoff.value.post_data_json["selection_task"] == "verify"
            expect(labeling.get_by_role("status")).to_contain_text(f"Sent {total} samples")
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
