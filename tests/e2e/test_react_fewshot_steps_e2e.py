"""Verify the three Fewshot panels and their shared state through the local worker."""
from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import react_web_shell
from object_eval import dataset_cache_dir
from .test_react_web_shell_e2e import _start_api


pytestmark = [pytest.mark.e2e, pytest.mark.react_default_locale]
ROOT = Path(__file__).resolve().parents[2]


def _write_labeled_images(folder: Path) -> None:
    (folder / "images").mkdir(parents=True)
    (folder / "labels").mkdir()
    (folder / "classes.txt").write_text("scratch\nstain\n", encoding="utf-8")
    for index, color in enumerate(((220, 30, 40), (20, 180, 80))):
        Image.new("RGB", (48, 40), color).save(folder / "images" / f"example-{index}.png")
        (folder / "labels" / f"example-{index}.txt").write_text(
            f"{index} 0.5 0.5 0.5 0.5\n", encoding="utf-8",
        )


def test_fewshot_three_steps_retain_reviews_and_use_safe_default_folders(tmp_path, monkeypatch):
    if not (ROOT / "web" / "dist" / "index.html").is_file():
        pytest.skip("build the React workspace before running the browser test")
    from playwright.sync_api import expect, sync_playwright

    samples, targets = tmp_path / "samples", tmp_path / "targets"
    custom_export, custom_monitor = tmp_path / "custom-export", tmp_path / "custom-monitor"
    _write_labeled_images(samples)
    _write_labeled_images(targets)
    custom_export.mkdir()
    custom_monitor.mkdir()
    source_files = {path: path.read_bytes() for root in (samples, targets)
                    for path in root.rglob("*") if path.is_file()}

    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("NATIVEAPP_APP_ID", "fixture-lv")
    grants = {"samples": samples, "targets": targets, "export": custom_export, "monitor": custom_monitor}

    def resolve_grant(grant_id: str, app_id: str) -> Path:
        assert app_id == "fixture-lv"
        return grants[grant_id]

    monkeypatch.setattr(react_web_shell, "_resolve_nativeapp_folder_grant", resolve_grant)
    application = react_web_shell.create_app(
        model_catalog=lambda: ["fixture-model"],
        model_loader=lambda _model: lambda crop: np.asarray(
            list(np.asarray(crop.convert("RGB")).mean(axis=(0, 1))) + [1], dtype=np.float32,
        ),
    )
    server, thread, base_url = _start_api(application)
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1360, "height": 960}, accept_downloads=True)
            page.add_init_script("window.cimHost = { chooseFile: async () => window.fixtureFolderChoice };")
            page.goto(base_url, wait_until="networkidle")
            page.get_by_role("button", name=re.compile(r"^功能地圖")).click()
            page.get_by_test_id("open-fewshot-samples").click()
            samples_tab, scan_tab, monitor_tab = [
                page.get_by_test_id(f"fewshot-step-{step}") for step in ("samples", "scan", "monitor")
            ]

            def choose(grant_id: str, label: str, button: str) -> None:
                page.evaluate("selection => { window.fixtureFolderChoice = selection; }",
                              {"grant_id": grant_id, "display_name": label})
                page.get_by_role("button", name=button, exact=True).click()

            expect(samples_tab).to_have_attribute("aria-selected", "true")
            expect(page.get_by_role("tabpanel")).to_have_count(1)
            expect(page.get_by_test_id("fewshot-object-source")).to_have_value("yolo")
            expect(page.get_by_test_id("fewshot-target-folders")).to_have_count(0)
            expect(page.get_by_test_id("fewshot-monitor-directory")).to_have_count(0)

            samples_tab.focus()
            samples_tab.press("ArrowRight")
            expect(scan_tab).to_be_focused()
            expect(page.get_by_role("tabpanel")).to_contain_text("請先建立、讀回或匯入樣本集")
            expect(page.get_by_test_id("fewshot-sample-folders")).to_have_count(0)
            expect(page.get_by_test_id("fewshot-scan")).to_have_count(0)
            scan_tab.press("End")
            expect(monitor_tab).to_be_focused()
            expect(page.get_by_test_id("fewshot-monitor-init")).to_have_count(0)
            page.get_by_role("button", name="前往樣本集").click()
            expect(samples_tab).to_be_focused()

            choose("samples", "樣本影像", "選擇樣本資料夾")
            expect(page.get_by_text("樣本影像", exact=True)).to_be_visible()
            page.get_by_test_id("fewshot-build-bank").click()
            expect(page.get_by_test_id("fewshot-bank-summary")).to_contain_text("2 個樣本")
            bank_id = page.get_by_test_id("fewshot-bank-id").input_value()
            monitor_tab.click()
            expect(page.get_by_role("tabpanel")).to_contain_text("選擇目標資料夾")
            page.get_by_role("button", name="前往選擇目標資料夾").click()
            expect(scan_tab).to_be_focused()
            expect(page.get_by_test_id("fewshot-top-k")).to_have_value("100")
            expect(page.get_by_test_id("fewshot-min-confidence")).to_have_value("0")
            expect(page.get_by_test_id("fewshot-theta")).to_have_value("0.3")
            choose("targets", "待搜尋資料", "選擇目標資料夾")
            page.get_by_test_id("fewshot-scan").click()
            candidates = page.get_by_test_id("fewshot-candidate")
            expect(candidates).to_have_count(2, timeout=30_000)
            first, second = candidates.nth(0), candidates.nth(1)
            expect(first.get_by_role("checkbox")).to_be_checked()
            expect(second.get_by_role("checkbox")).to_be_checked()
            first.get_by_role("checkbox").uncheck()
            corrected_class = next(name for name in ("scratch", "stain")
                                   if name != second.get_by_role("combobox").input_value())
            second.get_by_role("combobox").select_option(corrected_class)

            monitor_tab.click()
            expect(page.get_by_role("tabpanel")).to_have_count(1)
            expect(page.get_by_test_id("fewshot-candidate")).to_have_count(0)
            expect(page.get_by_test_id("fewshot-monitor-top-k")).to_have_value("100")
            expect(page.get_by_test_id("fewshot-monitor-directory")).to_have_value("")
            expect(page.get_by_test_id("fewshot-monitor-export-profile")).to_be_disabled()
            page.get_by_test_id("fewshot-monitor-scan").click()
            expect(page.get_by_test_id("fewshot-monitor-summary")).to_contain_text("待確認 2 項", timeout=30_000)
            default_monitor = dataset_cache_dir(targets, "fewshot_watch")
            assert (default_monitor / "profile.yaml").is_file()
            page.get_by_test_id("fewshot-monitor-skip-0").click()
            expect(page.get_by_test_id("fewshot-monitor-queue-item").first).to_contain_text("已略過")

            samples_tab.click()
            expect(page.get_by_test_id("fewshot-bank-id")).to_have_value(bank_id)
            expect(page.get_by_text("樣本影像", exact=True)).to_be_visible()
            sample_paths = page.get_by_test_id("fewshot-sample-folders")
            sample_paths.fill(str(tmp_path / "not-granted"))
            page.get_by_test_id("fewshot-build-bank").click()
            expect(page.get_by_test_id("fewshot-error")).to_be_visible()
            expect(page.get_by_test_id("fewshot-bank-id")).to_have_value(bank_id)
            expect(page.get_by_test_id("fewshot-bank-summary")).to_contain_text("2 個樣本")
            sample_paths.clear()
            scan_tab.click()
            expect(page.get_by_text("待搜尋資料", exact=True)).to_be_visible()
            expect(first.get_by_role("checkbox")).not_to_be_checked()
            expect(second.get_by_role("combobox")).to_have_value(corrected_class)
            output = page.get_by_test_id("fewshot-export-directory")
            expect(output).to_have_value("")
            expect(page.get_by_test_id("fewshot-export-copy-images")).to_be_checked()
            page.get_by_test_id("fewshot-export").click()
            expect(page.get_by_test_id("fewshot-export-notice")).to_contain_text("已匯出 1 個 YOLO 標註")
            default_export = dataset_cache_dir(targets, "fewshot_out")
            with (default_export / "retrieval_report.csv").open(encoding="utf-8") as csv_file:
                rows = list(csv.DictReader(csv_file))
            assert sorted(row["decision"] for row in rows) == ["relabeled", "skipped"]
            assert len(list((default_export / "images").glob("*.png"))) == 1

            choose("export", "手動輸出資料夾", "選擇輸出資料夾")
            expect(output).to_have_value("手動輸出資料夾")
            page.get_by_test_id("fewshot-export").click()
            expect(page.get_by_test_id("fewshot-export-notice")).to_contain_text(str(custom_export))
            assert (custom_export / "retrieval_report.csv").read_bytes() == (default_export / "retrieval_report.csv").read_bytes()

            monitor_tab.click()
            expect(page.get_by_test_id("fewshot-monitor-queue-item").first).to_contain_text("已略過")
            choose("monitor", "手動監看工作區", "選擇監看工作區資料夾")
            expect(page.get_by_test_id("fewshot-monitor-directory")).to_have_value("手動監看工作區")
            expect(page.get_by_test_id("fewshot-monitor-export-profile")).to_be_disabled()
            expect(page.get_by_test_id("fewshot-monitor-queue-item")).to_have_count(0)
            page.get_by_test_id("fewshot-monitor-init").click()
            expect(page.get_by_test_id("fewshot-monitor-summary")).to_contain_text("監看已初始化")
            with page.expect_download() as downloaded:
                page.get_by_test_id("fewshot-monitor-export-profile").click()
            assert Path(downloaded.value.path()).read_bytes() == (custom_monitor / "profile.yaml").read_bytes()
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)

    assert {path: path.read_bytes() for root in (samples, targets)
            for path in root.rglob("*") if path.is_file()} == source_files
