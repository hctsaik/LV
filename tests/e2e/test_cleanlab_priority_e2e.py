"""Review, persist and return to the complete list using the real worker."""
import pytest
from playwright.sync_api import expect

from .test_cleanlab_model_assisted_e2e import btn, workspace

pytestmark = pytest.mark.e2e


def test_single_model_priority_and_empty_queue(tmp_path, monkeypatch):
    with workspace(tmp_path, monkeypatch, "clean") as (page, _):
        expect(page.get_by_label("Model consensus")).to_be_disabled()
        page.get_by_label("Automatic class thresholds").check()
        expect(page.get_by_test_id("priority-empty")).to_be_visible()
        btn(page, "Show full list").click()
        expect(page.get_by_test_id("label-quality-no-candidates")).to_be_visible()


def test_priority_review_and_saved_decision_across_modes(tmp_path, monkeypatch):
    with workspace(tmp_path, monkeypatch, "object", multi=True) as (page, _):
        panel = page.get_by_test_id("cleanlab-priority")
        panel.get_by_label("Model consensus").check()
        panel.get_by_label("Automatic class thresholds").check()
        expect(panel.get_by_test_id("priority-summary")).to_contain_text("2 of 2")
        panel.locator("summary").click()
        expect(panel.locator("table")).to_contain_text("second-model")
        expect(panel.locator("table")).to_contain_text("≥")
        page.set_viewport_size({"width": 390, "height": 900})
        assert panel.evaluate("el => el.scrollWidth <= el.clientWidth + 2")
        page.set_viewport_size({"width": 1440, "height": 900})
        page.get_by_test_id("cleanlab-start").click()
        expect(page.get_by_test_id("priority-votes")).to_contain_text("2 / 2")
        expect(page.get_by_test_id("priority-votes")).to_contain_text("second-model")
        page.get_by_label("Keep original label", exact=True).check()
        page.get_by_test_id("cleanlab-save").click()
        expect(page.get_by_test_id("cleanlab-saved-decision")).to_be_visible()
        btn(page, "Return to suspected labels").click()
        btn(page, "Show full list").click()
        page.get_by_test_id("cleanlab-review-candidate").first.click()
        expect(page.get_by_test_id("cleanlab-saved-decision")).to_be_visible()
        expect(page.get_by_test_id("priority-votes")).to_have_count(0)
