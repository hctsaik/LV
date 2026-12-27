"""Verify bound geometry, pair triage, downloads and rescoring in real Chromium."""

import json

import pytest
from playwright.sync_api import expect

from .test_cleanlab_model_assisted_e2e import btn, workspace

pytestmark = pytest.mark.e2e


def test_audit_pairs_annotation_and_downloads(tmp_path, monkeypatch):
    monkeypatch.setenv("CIM_LOG_DIR", str(tmp_path / "logs"))
    with workspace(tmp_path, monkeypatch, "object") as (page, _):
        panel = page.get_by_test_id("cleanlab-audit")
        panel.locator("button").first.click()
        btn(panel, "Scan images").click()
        btn(panel, "Identical 1").click()
        expect(panel.locator(".audit-images img")).to_have_count(2)
        expect(panel.locator(".audit-photo span")).to_have_count(4)
        btn(panel, "Flag second for exclusion").click()
        expect(btn(panel, "Flag second for exclusion")).to_have_attribute("aria-pressed", "true")
        with page.expect_download() as file:
            btn(panel, "Download audit JSON").click()
        rows = json.loads(file.value.path().read_text())["rows"]
        assert [row["kind"] for row in rows if row["decision"] == "skip_right"] == ["exact"]
        btn(panel, "Scan images").click()
        btn(panel, "Identical 1").click()
        expect(btn(panel, "Flag second for exclusion")).to_have_attribute("aria-pressed", "true")
        btn(panel, "Edit original copy in Annotation").click()
        read = btn(panel, "Read saved boxes")
        read.click()
        expect(panel.get_by_role("alert")).to_be_visible()
        (sidecar,) = list((tmp_path / "logs/lv_labeling_handoff").glob("*/images/*.json"))
        doc = json.loads(sidecar.read_text())
        assert len(doc["shapes"]) == 2
        doc["shapes"][0]["points"] = [[16, 16], [144, 144]]
        sidecar.write_text(json.dumps(doc))
        read.click()
        expect(panel).to_contain_text("Returned in green")
        with page.expect_download() as file:
            panel.get_by_text("Save YOLO TXT copy").click()
        assert file.value.path().read_text().splitlines()[0] == "0 0.25 0.5 0.4 0.8"
        for width in (1440, 390):
            page.set_viewport_size({"width": width, "height": 900})
            expect(panel.locator("img").first).to_be_visible()
            assert panel.evaluate("el=>el.scrollWidth <= el.clientWidth + 2")
        panel.locator("summary").click()
        expect(panel).to_contain_text("fixture-model · knn")


def test_reviewed_model_option_and_leakage(tmp_path, monkeypatch):
    with workspace(tmp_path, monkeypatch, "image") as (page, _):
        panel = page.get_by_test_id("cleanlab-audit")
        panel.locator("button").first.click()
        btn(panel, "Scan images").click()
        panel.get_by_role("button", name="Across splits", exact=False).click()
        expect(panel).to_contain_text("test")
        expect(panel).to_contain_text("train")
        panel.locator("button").first.click()
        btn(page, "Local model assistance").click()
        page.get_by_label("Rescore with reviewed labels", exact=False).check()
        btn(page, "Start training").click()
        expect(page.get_by_test_id("model-training")).to_contain_text("Corrected training labels")
        expect(btn(page, "Review model candidates")).to_be_visible()


@pytest.mark.parametrize("y_height", [("0.503035", "0.971671"), ("0.590908", "0.818185")])
def test_review_saves_object_touching_edge(tmp_path, monkeypatch, y_height):
    from . import test_cleanlab_model_assisted_e2e as fixture

    original = fixture.fixture_objects

    def edge_objects(root):
        folders = original(root)
        label = root / "labels/train/pair-00.txt"
        y, height = y_height
        label.write_text(label.read_text().replace("0.75 0.5 0.45 0.9", f"0.699625 {y} 0.60075 {height}"))
        return folders

    monkeypatch.setattr(fixture, "fixture_objects", edge_objects)
    with workspace(tmp_path, monkeypatch, "object") as (page, _):
        page.get_by_test_id("cleanlab-start").click()
        if page.get_by_test_id("cleanlab-current-label").inner_text().strip() != "A":
            btn(page, "Next").click()
        expect(page.get_by_test_id("cleanlab-current-label")).to_have_text("A")
        rect = page.get_by_test_id("cleanlab-target-box").locator("rect")
        assert float(rect.get_attribute("width")) == pytest.approx(0.60075)
        page.get_by_label("Keep original label", exact=True).check()
        page.get_by_test_id("cleanlab-save").click()
        expect(page.get_by_test_id("cleanlab-saved-decision")).to_be_visible()
