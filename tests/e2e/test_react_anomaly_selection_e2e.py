"""Exercise the resumable batch and persistent monitor from the visible step 2 screen."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import al_batch
import al_workspace
from object_eval import dataset_cache_dir
from react_web_shell import create_app
from .test_react_web_shell_e2e import _fixture_anomaly_model_builder, _start_api


pytestmark = [pytest.mark.e2e, pytest.mark.react_default_locale]
ROOT = Path(__file__).resolve().parents[2]


def test_step_two_batch_keeps_checkpoint_and_monitor_restores_without_init(tmp_path, monkeypatch):
    if not (ROOT / "web" / "dist" / "index.html").is_file():
        pytest.skip("build the React workspace before running this test")
    from playwright.sync_api import expect, sync_playwright

    target = tmp_path / "target"
    target.mkdir()
    for index in range(65):
        Image.new("RGB", (32, 32), (index, 53, 109)).save(target / f"{index:02d}.png")
    original = {path.name: path.read_bytes() for path in target.iterdir()}
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    score_calls = []

    def scorer(records, *_):
        score_calls.append(len(records))
        return np.asarray([int(Path(row["image_path"]).stem) / 100 for row in records]), None, {}

    def builder(request, *, progress=None):
        bundle = _fixture_anomaly_model_builder(request, progress=progress)
        bundle["meta"]["object_source"] = "whole_image"
        return bundle

    monkeypatch.setattr(al_batch, "_score_batch", scorer)

    def open_worker():
        return _start_api(create_app(
            model_catalog=lambda: ["fixture-model"], model_loader=lambda _model: None, anomaly_model_builder=builder,
        ))

    server, thread, base_url = open_worker()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1360, "height": 960}, accept_downloads=True)

            def open_anomaly(url):
                page.goto(url, wait_until="networkidle")
                page.get_by_role("button", name=re.compile(r"^功能地圖")).click()
                page.get_by_test_id("open-anomaly-bank").click()

            open_anomaly(base_url)
            page.get_by_test_id("anomaly-train-folders").fill(str(target))
            page.get_by_test_id("anomaly-object-source").locator('input[value="whole_image"]').check()
            page.get_by_test_id("anomaly-build").click()
            expect(page.get_by_test_id("anomaly-model-status")).to_be_visible(timeout=20_000)
            page.get_by_test_id("anomaly-step-apply").click()
            page.get_by_test_id("anomaly-target-folders").fill(str(target))
            selection = page.get_by_test_id("anomaly-selection-workspace")
            batch_start = selection.get_by_test_id("anomaly-batch-start")
            batch_resume = selection.get_by_test_id("anomaly-batch-resume")
            batch_candidates = selection.get_by_test_id("anomaly-batch-candidate")
            expect(selection.get_by_role("spinbutton", name="保留候選數", exact=True)).to_have_value("100")
            batch_start.click()
            expect(batch_candidates).to_have_count(60, timeout=20_000)
            assert score_calls == [20, 20, 20, 5]
            for button in (batch_start, batch_resume):
                with page.expect_response(lambda response: response.url.endswith("/api/v1/anomaly/batch/jobs")) as response:
                    button.click()
                assert response.value.request.post_data_json["resume"] is True
                expect(button).to_be_enabled(timeout=20_000)
            assert score_calls == [20, 20, 20, 5]

            selection.get_by_role("button", name="載入更多候選", exact=True).click()
            expect(batch_candidates).to_have_count(65)
            expect(selection.get_by_role("img", name="依排名顯示異常分數")).to_be_visible()
            expect(selection.get_by_role("slider", name=re.compile("每列張數"))).to_have_value("3")
            thumbnail_size = selection.get_by_role("slider", name=re.compile("縮圖高度"))
            expect(thumbnail_size).to_have_value("200")
            thumbnail_size.press("ArrowRight")
            expect(batch_candidates.first.locator("img")).to_have_css("height", "210px")
            selection.get_by_role("spinbutton", name="最低異常分數").fill("0.60")
            expect(selection.get_by_test_id("anomaly-batch-filter-count")).to_contain_text("5／65")
            selection.get_by_role("button", name="將 5 個候選加入策展").click()
            expect(selection.get_by_text("已將 5 張原圖加入策展清單。", exact=True)).to_be_visible()
            assert {row["filename"] for row in page.request.get(base_url + "/api/v1/curation/items").json()["items"]} == {
                f"{index:02d}.png" for index in range(60, 65)
            }

            selection.get_by_role("combobox", name="選樣目標", exact=True).select_option("confusion")
            expect(batch_start).to_be_disabled()
            panel = selection.get_by_test_id("anomaly-monitor")
            panel.get_by_text("監看新影像", exact=True).click()
            expect(panel.get_by_role("combobox", name="監看選樣目標")).to_have_value("novelty")
            monitor_k = panel.get_by_role("spinbutton", name="每次監看保留候選數")
            expect(monitor_k).to_have_value("100")
            monitor_k.fill("10")
            workspace = dataset_cache_dir(target, "al_watch")
            assert not (workspace / "profile.yaml").exists()
            scan = panel.get_by_role("button", name="立即掃描一次")
            scan.click()
            pending = panel.get_by_test_id("anomaly-monitor-candidate")
            expect(pending).to_have_count(10, timeout=20_000)
            expect(panel.get_by_test_id("anomaly-monitor-last-run")).to_contain_text("新增 65 張")
            assert al_workspace.load_profile(workspace)["k"] == 10
            skipped = pending.filter(has_text="64.png")
            reviewed = pending.filter(has_text="63.png")
            skip = skipped.get_by_role("button", name="略過", exact=True)
            good = reviewed.get_by_role("button", name="正常", exact=True)
            skip.click()
            expect(skip).to_have_attribute("aria-pressed", "true")
            good.click()
            expect(good).to_have_attribute("aria-pressed", "true")
            scan.click()
            expect(reviewed).to_have_count(0, timeout=20_000)
            expect(skip).to_have_attribute("aria-pressed", "true")
            expect(panel.get_by_test_id("anomaly-monitor-last-run")).to_contain_text("新增 0 張")
            profile = (workspace / "profile.yaml").read_bytes()
            with page.expect_download() as downloaded:
                panel.get_by_role("link", name="匯出監看設定").click()
            assert downloaded.value.suggested_filename == "al_profile_al_watch.yaml"
            assert downloaded.value.path().read_bytes() == profile

            server.should_exit = True
            thread.join(timeout=10)
            assert not thread.is_alive()
            server, thread, reopened_url = open_worker()
            open_anomaly(reopened_url)
            page.get_by_test_id("anomaly-load").click()
            expect(page.get_by_test_id("anomaly-model-status")).to_be_visible(timeout=20_000)
            page.get_by_test_id("anomaly-step-apply").click()
            page.get_by_test_id("anomaly-target-folders").fill(str(target))
            panel.get_by_text("監看新影像", exact=True).click()
            expect(panel.get_by_test_id("anomaly-monitor-last-run")).to_contain_text("新增 0 張", timeout=15_000)
            expect(monitor_k).to_have_value("10")
            expect(pending).to_have_count(10)
            expect(reviewed).to_have_count(0)
            expect(skip).to_have_attribute("aria-pressed", "true")
            assert (workspace / "profile.yaml").read_bytes() == profile
            assert original == {path.name: path.read_bytes() for path in target.iterdir()}
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
