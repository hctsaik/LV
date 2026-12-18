"""Exercise actual browser downloads against the built React app and live worker."""
import csv
import hashlib
import io
import json
import zipfile

import pytest
from playwright.sync_api import expect

from .test_cleanlab_workspace_e2e import btn, seed, workspace

pytestmark = pytest.mark.e2e


def take(page, button, suffix):
    with page.expect_download() as event:
        btn(page, button).click()
    download = event.value
    assert download.failure() is None
    assert download.suggested_filename.startswith("cleanlab-") and download.suggested_filename.endswith(suffix)
    return download.path().read_bytes()


def test_export_downloads_draft_and_return(tmp_path, monkeypatch):
    with workspace(tmp_path, monkeypatch, objects=True) as (page, base):
        page.get_by_test_id("cleanlab-start").click()
        for choice in ("Relabel", "Exclude", "Defer for review"):
            page.get_by_label(choice, exact=True).check()
            if choice == "Relabel":
                page.get_by_label("New class", exact=True).select_option("fox")
            page.get_by_test_id("cleanlab-save").click()
            expect(page.get_by_test_id("cleanlab-saved-decision")).to_be_visible()
            btn(page, "Next").click()
        page.get_by_label("Filename search").fill("scene.png")
        expect(page.get_by_test_id("cleanlab-position")).to_contain_text("of 4")
        btn(page, "Unreviewed 1").click()
        expect(page.get_by_test_id("cleanlab-position")).to_contain_text("rank #4")
        page.get_by_label("Keep original label", exact=True).check()
        btn(page, "Preview and export").click()
        dialog = page.get_by_role("dialog")
        expect(dialog).to_contain_text("Only saved decisions")
        expect(dialog).to_contain_text("44 records")
        btn(page, "Changes only").click()
        expect(dialog.get_by_test_id("export-row")).to_have_count(2)
        expect(dialog).to_contain_text("fox")
        data = json.loads(take(page, "Download JSON", ".json"))
        rows = list(csv.DictReader(io.StringIO(take(page, "Download CSV", ".csv").decode())))
        assert len(rows) == len(data["rows"]) == 44
        assert [r["record_id"] for r in rows] == [r["record_id"] for r in data["rows"]]
        assert all(r["export_version"] == data["export_version"] for r in rows)
        assert data["counts"].items() >= dict(reviewed=2, unreviewed=41, deferred=1, relabel=1, exclude_object=1).items()
        expect(dialog).to_contain_text(data["export_version"][:12])
        btn(page, "Download YOLO ZIP").click()
        expect(dialog).to_contain_text("44 → 43")
        btn(page, "Cancel ZIP").click()
        btn(page, "Download YOLO ZIP").click()
        raw = take(page, "Confirm ZIP download", ".zip")
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            manifest = json.loads(archive.read("cleanlab-manifest.json"))
            assert manifest["export_version"] == data["export_version"]
            for name, sha in manifest["files"].items():
                assert hashlib.sha256(archive.read(name)).hexdigest() == sha
            assert len(archive.read("labels/train/scene.txt").splitlines()) == 43
            assert archive.read("labels/train/scene.txt").splitlines()[10].startswith(b"2 ")
        btn(page, "Close preview").click()
        expect(btn(page, "Preview and export")).to_be_focused()
        expect(page.get_by_label("Keep original label", exact=True)).to_be_checked()
        expect(page.get_by_test_id("cleanlab-position")).to_contain_text("rank #4")
        expect(page.get_by_label("Filename search")).to_have_value("scene.png")


def test_export_no_candidates_keyboard_and_pages(tmp_path, monkeypatch):
    with workspace(tmp_path, monkeypatch, second=True) as (page, base):
        seed(page, base, {31: "accept_suggestion"})
        page.get_by_label("Display model").select_option("separated")
        page.get_by_test_id("label-quality-tab-suspected").click()
        expect(page.get_by_test_id("label-quality-no-candidates")).to_be_visible()
        trigger = btn(page, "Preview and export")
        trigger.focus()
        page.keyboard.press("Enter")
        dialog = page.get_by_role("dialog")
        expect(dialog).to_contain_text("341 records")
        expect(btn(page, "Download YOLO ZIP")).to_be_disabled()
        expect(dialog).to_contain_text("YOLO detection dataset")
        expect(btn(page, "Close preview")).to_be_focused()
        btn(page, "Next page").press("Enter")
        expect(dialog).to_contain_text("31–60 / 341")
        btn(page, "Previous page").click()
        expect(dialog).to_contain_text("1–30 / 341")
        btn(page, "Changes only").press("Space")
        expect(dialog.get_by_test_id("export-row")).to_have_count(1)
        for text in ("image-30-10.png", "fixture-model", "dog → cat", "v1", "Accepted suggestion"):
            expect(dialog).to_contain_text(text)
        assert len(json.loads(take(page, "Download JSON", ".json"))["rows"]) == 341
        page.keyboard.press("Escape")
        expect(trigger).to_be_focused()


def test_export_narrow_zh_expiry_retry_and_pending(tmp_path, monkeypatch):
    with workspace(tmp_path, monkeypatch, objects=True, language="zh-Hant") as (page, base):
        page.set_viewport_size({"width": 390, "height": 844})
        page.route("**/exports/preview?**", lambda route: route.fulfill(status=500, json={}), times=1)
        btn(page, "預覽與匯出").click()
        dialog = page.get_by_role("dialog")
        expect(dialog.get_by_role("alert")).to_be_visible()
        btn(page, "重試").click()
        expect(dialog).to_contain_text("44 筆紀錄")
        assert dialog.evaluate("d => d.scrollWidth <= d.clientWidth && d.getBoundingClientRect().right <= innerWidth")
        assert dialog.locator(".cl-export-shell").evaluate("d => d.scrollWidth <= d.clientWidth")
        btn(page, "僅看改動").click()
        expect(dialog).to_contain_text("目前沒有改動")
        seed(page, base, {1: "exclude"})
        btn(page, "下載 CSV").click()
        expect(dialog).to_contain_text("重新預覽")
        expect(btn(page, "下載 CSV")).to_have_count(0)
        btn(page, "重新預覽").click()
        expect(dialog).to_contain_text("排除物件1")
        pending = []
        page.route("**/exports/download", lambda route: pending.append(route), times=1)
        btn(page, "下載 JSON").click()
        for name in ["下載 CSV", "下載 JSON", "下載 YOLO ZIP", "下一頁"]:
            expect(btn(page, name)).to_be_disabled()
        assert len(pending) == 1
        pending[0].fulfill(status=500, json={"message": "failure"})
        expect(dialog.get_by_role("alert")).to_contain_text("重試")
        assert json.loads(take(page, "重試", ".json"))["counts"]["exclude_object"] == 1
        btn(page, "下載 YOLO ZIP").click()
        expect(dialog).to_contain_text("移除 1 個物件框")
        btn(page, "取消 ZIP").click()
        btn(page, "關閉預覽").click()
        expect(btn(page, "預覽與匯出")).to_be_focused()
