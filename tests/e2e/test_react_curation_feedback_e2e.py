"""Verify the legacy labeling history and new readbacks through the React workspace."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import labeling_handoff
import readback_store
import round_ledger
from react_web_shell import create_app
from .test_react_web_shell_e2e import _start_api


pytestmark = [pytest.mark.e2e, pytest.mark.react_default_locale]
ROOT = Path(__file__).resolve().parents[2]


def test_labeling_feedback_recovers_history_and_shows_exact_batch_changes_after_restart(tmp_path, monkeypatch):
    if not (ROOT / "web" / "dist" / "index.html").is_file():
        pytest.skip("build the React workspace before running the browser test")
    from playwright.sync_api import expect, sync_playwright

    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("LV_OUTPUT_DIR", str(tmp_path / "output"))
    monkeypatch.setenv("CIM_LOG_DIR", str(tmp_path / "inbox"))
    round_id = round_ledger.start_round("legacy-review", {}, "cart")
    for batch_id, size, corrected in (("legacy-a", 21, "reviewed-a"), ("legacy-b", 1, "reviewed-b"), ("legacy-c", 0, "")):
        labeling_handoff.update_pending(
            batch_id, status=labeling_handoff.STATUS_READ, n_total=max(1, size), n_annotated=max(1, size),
            dir=str(tmp_path / batch_id), source="cart", task=labeling_handoff.TASK_RELABEL,
        )
        readback_store.record_corrections([
            {
                "sha256": hashlib.sha256(f"{batch_id}-{index}".encode()).hexdigest(),
                "filename": f"frame-{index:02}.png", "old_label": "original", "new_label": corrected,
            }
            for index in range(size)
        ], batch_id=batch_id, round_id=round_id, annotator="Legacy Reviewer")
    round_ledger.record_readback("missing-round", {"batch_id": "legacy-z", "n_labeled": 1, "n_changed": 0})

    dataset = tmp_path / "train"
    class_dir = dataset / "old-label"
    class_dir.mkdir(parents=True)
    source = class_dir / "live.png"
    Image.new("RGB", (24, 24), (220, 24, 50)).save(source)
    Image.new("RGB", (24, 24), (40, 140, 200)).save(class_dir / "other.png")
    original = source.read_bytes()
    digest = hashlib.sha256(original).hexdigest()
    pending = labeling_handoff.send_to_labeling(
        [{"path": source, "label": "old-label"}], [0], source="cart", task=labeling_handoff.TASK_RELABEL,
        class_options=["old-label", "reviewed-live"],
    )
    (pending / "answers.csv").write_text(f"sha256,label\n{digest},reviewed-live\n", encoding="utf-8")
    pending_id = labeling_handoff.load_spec(pending)["handoff_id"]

    def embed(path: Path) -> np.ndarray:
        with Image.open(path) as image:
            return np.asarray(image.convert("RGB")).mean(axis=(0, 1))

    def open_worker():
        return _start_api(create_app(
            model_catalog=lambda: ["fixture-model"],
            model_loader=lambda _model: embed,
        ))

    server, thread, base_url = open_worker()
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(viewport={"width": 1360, "height": 960})
            page.add_init_script("""localStorage.setItem('lv.visualize.setup', '{"mode":"classifier","unit":"image"}');""")
            page.goto(base_url, wait_until="networkidle")
            page.get_by_test_id("open-curation").click()
            audit = page.get_by_test_id("labeling-readback-audit")
            history = page.get_by_test_id("labeling-batch-history")
            rows = page.get_by_test_id("labeling-handoff-row")

            expect(audit).to_contain_text("22 筆事件")
            expect(audit.locator("tbody tr")).to_have_count(20)
            expect(audit).to_contain_text("顯示 20／22 筆")
            expect(audit.get_by_role("columnheader", name="時間")).to_be_visible()
            expect(audit.locator("time").first).to_have_attribute("datetime", readback_store.load_changelog()[-1]["ts"])
            audit.get_by_role("button", name="顯示較早的變更").click()
            expect(audit.locator("tbody tr")).to_have_count(22)
            expect(audit.get_by_role("button", name="顯示較早的變更")).to_have_count(0)

            for batch_id, size, label in (("legacy-a", 21, "reviewed-a"), ("legacy-b", 1, "reviewed-b")):
                batch = rows.filter(has_text=batch_id)
                batch.get_by_role("button", name="查看批次變更").click()
                expect(batch.get_by_role("button", name="查看批次變更")).to_have_attribute("aria-expanded", "true")
                expect(history).to_contain_text(batch_id)
                expect(history.locator("tbody tr")).to_have_count(size)
                frame = history.get_by_role("row").filter(has_text="frame-00.png")
                expect(frame).to_have_count(1)
                expect(frame).to_contain_text(label)
                expect(page.get_by_test_id(f"labeling-readback-{batch_id}")).to_be_disabled()
            rows.filter(has_text="legacy-c").get_by_role("button", name="查看批次變更").click()
            expect(history).to_contain_text("這個批次沒有標籤變更紀錄。")
            expect(page.get_by_test_id("active-learning-orphan-events")).to_contain_text("有 1 筆事件")
            round_ledger.record_readback("another-missing-round", {"batch_id": "legacy-y", "n_labeled": 1, "n_changed": 0})
            page.get_by_role("button", name="重新整理回合").click()
            expect(page.get_by_test_id("active-learning-orphan-events")).to_contain_text("有 2 筆事件")

            apply = page.get_by_test_id(f"labeling-readback-{pending_id}")
            expect(apply).to_be_disabled()
            page.get_by_role("button", name="資料探索", exact=True).click()
            page.get_by_test_id("model-choice-fixture-model").check()
            for method in page.locator('input[data-testid^="projection-"]:checked').all():
                method.uncheck()
            page.get_by_test_id("projection-pca").check()
            page.get_by_role("textbox", name="影像資料夾").fill(str(dataset))
            page.get_by_role("button", name="加入資料夾", exact=True).click()
            page.get_by_role("button", name="開始分析", exact=True).click()
            expect(page.get_by_test_id("embedding-point")).to_have_count(2, timeout=30_000)
            page.get_by_test_id("open-curation").click()
            expect(apply).to_be_enabled()
            apply.click()
            expect(history).to_contain_text(pending_id, timeout=15_000)
            live_row = history.get_by_role("row").filter(has_text="live.png")
            expect(live_row).to_contain_text("old-label")
            expect(live_row).to_contain_text("reviewed-live")
            expect(apply).to_be_disabled()

            server.should_exit = True
            thread.join(timeout=10)
            assert not thread.is_alive()
            server, thread, reopened_url = open_worker()
            page.goto(reopened_url, wait_until="networkidle")
            page.get_by_test_id("open-curation").click()
            rows.filter(has_text=pending_id).get_by_role("button", name="查看批次變更").click()
            expect(history.get_by_role("row").filter(has_text="live.png")).to_contain_text("reviewed-live")
            expect(apply).to_be_disabled()
            assert source.read_bytes() == original
            browser.close()
    finally:
        server.should_exit = True
        thread.join(timeout=10)
