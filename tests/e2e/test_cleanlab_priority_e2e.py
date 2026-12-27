"""Review, persist and return to the complete list using the real worker."""
import pytest
from PIL import Image
from playwright.sync_api import expect

from . import test_cleanlab_model_assisted_e2e as fixture
from .test_cleanlab_model_assisted_e2e import btn, workspace

pytestmark = pytest.mark.e2e


def test_single_model_priority_and_empty_queue(tmp_path, monkeypatch):
    with workspace(tmp_path, monkeypatch, "clean") as (page, _):
        expect(page.get_by_label("Model consensus")).to_be_disabled()
        page.get_by_label("Automatic class thresholds").check()
        expect(page.get_by_test_id("priority-summary")).to_contain_text("0 of 0")
        expect(page.get_by_test_id("label-quality-no-candidates")).to_be_visible()
        btn(page, "Restore original order").click()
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
        btn(page, "Restore original order").click()
        page.get_by_test_id("cleanlab-review-candidate").first.click()
        expect(page.get_by_test_id("cleanlab-saved-decision")).to_be_visible()
        expect(page.get_by_test_id("priority-votes")).to_have_count(0)

def test_priority_and_standard_share_one_review_list(tmp_path, monkeypatch):
    def mixed_images(root, swapped):
        for group, count_a in enumerate((10, 6)):
            for i in range(11):
                target = root / "train" / ("A" if i < count_a else "B")
                target.mkdir(parents=True, exist_ok=True)
                image = Image.new("RGB", (96, 96), "red" if group == 0 else "blue")
                image.putpixel((0, 0), (group, i, 0))
                image.save(target / f"{group}-{i}.png")
        return [root / "train"]

    monkeypatch.setattr(fixture, "fixture_images", mixed_images)
    with workspace(tmp_path, monkeypatch, multi=True) as (page, _):
        panel = page.get_by_test_id("cleanlab-priority")
        panel.get_by_label("Model consensus").check()
        panel.get_by_label("Automatic class thresholds").check()
        expect(panel.get_by_test_id("priority-summary")).to_contain_text("1 of 6")
        expect(page.get_by_test_id("label-quality-candidate")).to_have_count(6)
        page.get_by_test_id("cleanlab-start-remaining").click()
        expect(page.get_by_test_id("cleanlab-position")).to_contain_text("2 of 6")
        expect(page.get_by_test_id("cleanlab-priority-tier")).to_have_text("Standard")
        btn(page, "Previous").click()
        expect(page.get_by_test_id("cleanlab-priority-tier")).to_have_text("Priority")
        btn(page, "Next").click()
        expect(page.get_by_test_id("priority-votes")).to_contain_text("0 / 2")
        page.get_by_label("Keep original label", exact=True).check()
        page.get_by_test_id("cleanlab-save").click()
        expect(page.get_by_test_id("cleanlab-saved-decision")).to_be_visible()
        btn(page, "Return to suspected labels").click()
        expect(page.get_by_test_id("cleanlab-start-remaining")).to_be_focused()
        btn(page, "Restore original order").click()
        page.get_by_test_id("cleanlab-review-candidate").nth(1).click()
        expect(page.get_by_test_id("cleanlab-saved-decision")).to_be_visible()


def test_page_turn_waits_for_review_refresh(tmp_path, monkeypatch):
    from .test_cleanlab_workspace_e2e import workspace as paged_workspace

    with paged_workspace(tmp_path, monkeypatch) as (page, _):
        page.get_by_test_id("cleanlab-start").click()
        page.get_by_label("Keep original label", exact=True).check()
        waiting = []
        page.route("**/cleanlab/candidates?**", lambda route: waiting.append(route), times=1)
        with page.expect_request("**/cleanlab/candidates?**"):
            page.get_by_test_id("cleanlab-save").click()
        expect(page.get_by_test_id("cleanlab-saved-decision")).to_be_visible()
        turn = btn(page, "Next page")
        try:
            expect(turn).to_be_disabled(timeout=2000)
        finally:
            waiting[0].continue_()
        turn.click()
        expect(page.get_by_test_id("cleanlab-position")).to_contain_text("31 of 31")
        # The page turn already selected this row. Clicking it again must not
        # lose the loaded image when React reuses the same image element.
        expect(page.get_by_label("Keep original label", exact=True)).to_be_enabled()
        page.locator(".cleanlab-candidate-open").first.click()
        page.get_by_label("Keep original label", exact=True).check()
        expect(page.get_by_test_id("cleanlab-save")).to_be_enabled(timeout=3000)
        page.get_by_test_id("cleanlab-save").click()
        expect(page.get_by_test_id("cleanlab-saved-decision")).to_be_visible()
