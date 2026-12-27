"""Drive the real trusted Viewer page for the F15 two-image journey.

Open the trusted Viewer via NativeApp with the isolated dataset selected. The
caller drives the actual Annotation window between each send and decision. This
module does not inject a bridge, answer a request, or modify Viewer storage.
"""

import hashlib
import json
import re
from pathlib import Path
from zipfile import ZipFile

from playwright.sync_api import expect


class ViewerUI:
    def __init__(self, page, fixture, out, *, download=None):
        self.page = page
        self.root = Path(fixture).resolve()
        self.out = Path(out).resolve()
        if not __debug__ or self.out.is_relative_to(self.root):
            raise ValueError("Use assertions and an output folder outside the dataset")
        self.out.mkdir(parents=True, exist_ok=True)
        self.download = download
        self.predictions = json.loads((self.root / "detections.json").read_text())
        self.a, self.b = [row["image"] for row in self.predictions]
        assert self.a != self.b
        assert (
            self.predictions[0]["detections"] and not self.predictions[1]["detections"]
        )
        self.check_sources()

    def check_sources(self):
        for row in self.predictions:
            file = (self.root / "images" / row["image"]).resolve()
            assert file.is_relative_to(self.root / "images")
            assert hashlib.sha256(file.read_bytes()).hexdigest() == row["source_sha256"]

    def button(self, name):
        return self.page.get_by_role("button", name=name, exact=True)

    def _ready(self):
        expect(self.page.locator(".trusted-inspection-filename")).to_be_visible(
            timeout=30000
        )
        expect(self.button("重設視野")).to_be_enabled(timeout=30000)

    def _show(self, name):
        self._ready()
        current = self.page.locator(".trusted-inspection-filename")
        if current.inner_text().strip() != name:
            self.page.locator(".trusted-inspection").press(
                "ArrowRight" if name == self.b else "ArrowLeft"
            )
        expect(current).to_have_text(name)
        self._ready()

    def _first_box(self):
        self._show(self.a)
        inspector = self.page.locator(".trusted-inspection")
        inspector.press("Escape")
        inspector.press("ArrowDown")
        label = self.predictions[0]["detections"][0]["label"]
        expect(self.page.locator(".cv-dispatch strong")).to_contain_text(label)

    def _issues(self, show):
        toggle = (
            self.page.locator(".vision-tools button").filter(has_text="記問題").first
        )
        if (toggle.get_attribute("aria-expanded") == "true") != show:
            toggle.click()

    def _zero(self):
        expect(
            self.page.get_by_text(re.compile(r"外部偵測完成\s*·\s*0 個框"))
        ).to_be_visible()

    def prepare(self):
        """After the real Host's automatic folder.pick, queue one object and one issue."""
        p = self.page
        p.locator("button.preview-open").first.click(timeout=60000)
        self._show(self.a)
        p.get_by_label("載入偵測結果 JSON", exact=True).set_input_files(
            self.root / "detections.json"
        )
        expect(p.get_by_label("參考框顯示分數")).to_be_visible(timeout=15000)
        self._first_box()
        p.locator(".trusted-inspection").press("q")
        expect(p.locator(".cv-task-count")).to_contain_text(re.compile(r"交辦清單\s+1"))
        self._show(self.b)
        self._zero()
        self._issues(True)
        self.button("標點").click()
        canvas = p.locator(".viewer-canvas")
        bounds = canvas.bounding_box()
        assert bounds
        canvas.click(position={"x": bounds["width"] / 2, "y": bounds["height"] * 0.4})
        p.get_by_placeholder("問題備註").fill("補標橘色目標")
        self.button("儲存問題").click()
        entry = p.locator(".vision-entry")
        expect(entry).to_have_count(1)
        entry.get_by_role("button", name="待辦", exact=True).click()
        expect(p.locator(".cv-task-count")).to_contain_text(re.compile(r"交辦清單\s+2"))
        self._issues(False)

    def send_a(self):
        self._first_box()
        self.page.locator(".trusted-inspection").press("a")

    def send_b(self, focus=None):
        self._show(self.b)
        self._zero()
        self._issues(True)
        expect(self.page.locator(".vision-entry")).to_have_count(1)
        if focus:
            focus()
        self.button("交辦補標").press("Enter")

    def _decision(self, action, reason):
        comparison = self.page.locator(".cv-compare")
        expect(comparison).to_be_visible(timeout=30000)
        if reason:
            comparison.get_by_placeholder("僅保存在本機交辦紀錄").fill(reason)
        comparison.get_by_role("button", name=action, exact=True).click()
        expect(comparison).to_have_count(0, timeout=15000)
        self._issues(False)

    def reject(self, reason="重新核對物件範圍"):
        self._decision("退回待修", reason)

    def accept(self, reason="確認修正範圍"):
        self._decision("接受修正", reason)

    def defer(self):
        self._decision("稍後決定", "")

    def compare(self):
        self.page.locator(".trusted-inspection").press("b")
        expect(self.page.locator(".cv-compare")).to_be_visible()

    def cancelled(self):
        expect(self.page.get_by_text(re.compile("交辦已取消")).first).to_be_visible(
            timeout=30000
        )
        self._issues(False)

    def reopen(self):
        """Requires another real folder authorization after reload."""
        window = self.page.locator("body").page
        if window == self.page:
            window.reload(wait_until="domcontentloaded")
        else:
            frame = self.page.locator("body").element_handle().owner_frame()
            assert frame
            frame.goto(frame.url, wait_until="domcontentloaded")
        self._ready()
        expect(self.page.locator(".cv-task-count")).to_contain_text(
            re.compile(r"交辦清單\s+2")
        )
        self._show(self.b)
        self._zero()

    def _save(self, label, name, ext):
        path = (self.out / name).resolve()
        if path.suffix != ext:
            path = path.with_name(path.name + ext)
        if path.parent != self.out or path.exists():
            raise ValueError("Use a fresh output filename")
        button = self.button(label)
        if self.download:
            self.download(self.page, button, path)
        else:
            with button.page.expect_download(timeout=15000) as event:
                button.click()
            event.value.save_as(path)
        return path

    def _check(self, data):
        assert (
            data["kind"] == "cv_image_viewer_selection_evidence"
            and data["version"] == 1
        )
        raw = json.dumps(data)
        assert "/Users/" not in raw and "relayasset_" not in raw
        items = {row["sourceName"]: row for row in data["items"]}
        assert 0 < len(items) == len(data["items"])
        assert set(items) <= {self.a, self.b}
        for pred in self.predictions:
            if pred["image"] not in items:
                continue
            row = items[pred["image"]]
            assert row["sourceSha256"] == pred["source_sha256"]
            assert (row["sourceWidth"], row["sourceHeight"]) == (
                pred["width"],
                pred["height"],
            )
            run = row["run"]
            assert run["inference"] == pred["inference"]
            assert run["sourceVersion"] == pred["source_version"]
            assert run["detectionRunId"] == pred["detection_run_id"]
            assert [
                {key: value for key, value in box.items() if key != "roi"}
                for box in run["originalDetections"]
            ] == pred["detections"]
            if pred["image"] == self.a:
                assert row["slot"] == 0 and len(row["base"]) == 2
            else:
                assert row["slot"] is None and not row["base"] and row["issue"]["point"]
        self.check_sources()
        return items

    def evidence(self, name):
        """Export all decisions, including attempted and cancelled ones."""
        self.page.locator(".cv-task-count").click()
        path = self._save("匯出選取對照", name, ".json")
        self.button("關閉視窗").click()
        data = json.loads(path.read_text())
        assert len(self._check(data)) == 2
        return data

    def accepted(self, name):
        """Export the app-generated LabelMe ZIP, retaining original pixel coordinates."""
        path = self._save("匯出已接受標註", name, ".zip")
        with ZipFile(path) as archive:
            assert archive.testzip() is None
            assert len(archive.namelist()) == len(set(archive.namelist()))
            items = self._check(json.loads(archive.read("selection.json")))
            for src in (self.a, self.b):
                target = "results/" + str(Path(src).with_suffix(".json"))
                if src not in items:
                    assert target not in archive.namelist()
                    continue
                row = items[src]
                assert row["status"] == "accepted"
                doc = json.loads(archive.read(target))
                assert doc["flags"]["cv_viewer_task_ids"] == [row["taskId"]]
                assert doc["imagePath"] == Path(src).name
                assert len(doc["shapes"]) == (2 if src == self.a else 1)
                if src == self.a:
                    assert doc["shapes"][1]["label"] == "reference"
                    assert doc["shapes"][1]["points"] == [[400, 300], [520, 390]]
        return path
