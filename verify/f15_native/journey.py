"""Playwright steps for the two-image F15 journey. Invoked by run.py only."""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

from f15_annotation_ui import edit
from f15_viewer_ui import ViewerUI
from playwright.sync_api import expect, sync_playwright

d = Path(os.environ["D"]).resolve()
if not __debug__ or (d / ".f15-isolated").read_text() != "LV F15":
    raise RuntimeError("Requires an isolated F15 store and Python assertions")
for name in ["viewer", "dataset", "center", "evidence"]:
    if not (d / name).resolve().is_relative_to(d):
        raise ValueError(name)
out = d / "evidence"
out.mkdir(exist_ok=True)
origin = "https://nativeapp-cv-image-viewer.leafy-seed-3581.chatgpt.site"
port = (d / "profile/DevToolsActivePort").read_text().splitlines()[0]


def dump(file, data):
    (out / file).write_text(json.dumps(data, ensure_ascii=False, indent=2))


def read(file):
    return json.loads((out / file).read_text())


pw = sync_playwright().start()
browser = pw.chromium.connect_over_cdp("http://127.0.0.1:" + port)


def pages():
    return [p for c in browser.contexts for p in c.pages]


shell = next(p for p in pages() if p.url.endswith("/renderer/index.html"))


def viewer():
    return next((p for p in pages() if p.url.startswith(origin)), None)


def lv():
    for _ in range(50):
        for frame in shell.frames:
            if "127.0.0.1" in frame.url and "#cv-review" not in frame.url:
                return frame
        shell.wait_for_timeout(160)
    raise RuntimeError([f.url for f in shell.frames])


automatic = os.environ.get("F15_AUTO") == "1"


def action(act):
    if act == "open":
        shell.evaluate(
            "origin=>window.nativeapp.openTrustedWebsite(origin,true)", origin
        )
        for _ in range(80):
            shell.wait_for_timeout(100)
            if viewer():
                break
        assert viewer()
        shell.wait_for_timeout(3000)
        return
    v = viewer()
    if v:
        v.set_default_timeout(12000)

    def download(pg, btn, path):
        folder = d / "downloads"
        before = set(folder.glob("*"))
        btn.click()
        for _ in range(100):
            pg.wait_for_timeout(130)
            for item in set(folder.glob("*")) - before:
                if item.suffix == path.suffix and item.stat().st_size:
                    path.write_bytes(item.read_bytes())
                    return
        raise ValueError("missing " + str(path))

    ui = ViewerUI(v, d / "viewer", out, download=download)
    if v and not getattr(v, "handled", False):
        v.handled = True
        v.on("dialog", lambda x: None)

    def screenshot(p, key):
        p.screenshot(path=str(out / (key + ".png")), timeout=5000)

    def editor():
        f = shell.locator("#cv-review-editor iframe")
        expect(f).to_be_visible(timeout=25000)
        return f.element_handle().content_frame()

    def receipt(mode, target=None):
        frame = editor()
        print("frame", frame.url)
        result = edit(
            frame, mode, host_dialogs=True, **({"target": target} if target else {})
        )
        if result:
            dump(act + ".json", result)
            print(
                "real candidate",
                result["candidate_id"],
                result["annotation"]["shapes"][0]["points"],
            )
        else:
            shell.once("dialog", lambda prompt: None)
            shell.get_by_role("button", name="取消並返回 Viewer", exact=True).click()
        expect(shell.locator("#cv-review-editor")).not_to_be_visible(timeout=14000)
        v.wait_for_timeout(500)

    def focus():
        mark = d / "focus-viewer"
        mark.touch()
        for _ in range(30):
            v.wait_for_timeout(150)
            if not mark.exists():
                break
        assert not mark.exists(), "Viewer focus failed"
        print("focus", v.evaluate("document.hasFocus()"))

    def center(op, **args):
        return shell.evaluate(
            "([op,props])=>window.nativeapp.datasets(op,props)", [op, args]
        )

    model = "dinov2_vits14"
    f = lv()
    q = f.locator
    t = f.get_by_test_id
    from urllib.error import HTTPError
    from urllib.parse import urlsplit
    from urllib.request import Request, urlopen

    from cleanlab_viewer_import import convert

    shell.set_default_timeout(8500)

    def api(path="", body=None, status=200):
        url = (
            f.url.rstrip("/")
            + "/api/v1/runs/"
            + read("run.json")
            + "/cleanlab/"
            + ("active" if path == "active" else "versions" + path)
        )
        assert urlsplit(url).hostname == "127.0.0.1"
        try:
            with urlopen(
                Request(
                    url,
                    data=None if body is None else json.dumps(body).encode(),
                    headers={"Content-Type": "application/json"},
                ),
                timeout=30,
            ) as r:
                assert r.status == status
                return json.load(r)
        except HTTPError as e:
            msg = e.read().decode()[:300]
            print(e.code, msg)
            assert e.code == status

    def pool():
        return api("active", dict(model_id=model, budget=2))["items"]

    def panel():
        box = t("cl-versions")
        if not box.count():
            f.get_by_text("CleanLab", exact=True).first.click()
        if not box.evaluate("e=>e.open"):
            box.locator("summary").first.click()
        return box

    def select(n):
        return api(f"/{n}/selection")

    def native(n):
        return read(f"native{n}.json")["id"]

    key = read("center-id.json") if (out / "center-id.json").exists() else None

    def compare(a, b):
        return center("compare", id=key, before=native(a), after=native(b))

    def history():
        return center("versions", id=key)["versions"]

    def unchanged():
        root = Path(os.environ["V"]) / "tests/fixtures/vision-platform"
        assert (d / "dataset/classes.txt").read_text() == "defect\nreference\n"
        assert (
            d / "dataset/data.yaml"
        ).read_text() == "train: images/train\nnames: [defect, reference]\n"
        for file in (d / "viewer").rglob("*"):
            if file.is_file():
                rel = file.relative_to(d / "viewer")
                assert file.read_bytes() == (root / rel).read_bytes(), rel
                if rel.parts[0] in ["images", "labels"]:
                    assert (
                        d / "dataset" / rel.parts[0] / "train" / Path(*rel.parts[1:])
                    ).read_bytes() == file.read_bytes()
        assert not (d / "dataset/labels/train/line-b/001.txt").exists()

    def check_s2():
        s = select(2)
        a, b = sorted(s["items"], key=lambda i: i["relative"])
        orig = read("s1.json")
        assert (
            s["parent"] == orig["revision"]
            and s["revision"] == read("receipt.json")["revision"]
        )
        assert [len(t["objects"]) for t in [a, b]] == [2, 1]
        assert (
            next(o for o in orig["items"][0]["objects"] if o["class_id"] == 1)
            in a["objects"]
        )
        assert all(t["route"] == "revise" for t in [a, b])
        for row, name in [(a, "A"), (b, "B")]:
            xy = next(o for o in row["objects"] if o["class_id"] == 0)["xyxy"]
            points = read("accept" + name + ".json")["annotation"]["shapes"][0][
                "points"
            ]
            assert all(
                abs(a - b) < 0.0001
                for a, b in zip(xy, points[0] + points[1], strict=True)
            )
        if not automatic:
            assert api("/selection", read("review.json")) == read("receipt.json")
        else:
            assert not list((d / "downloads").iterdir())
            assert s["batches"][-1]["receipt"] == read("receipt.json")
        assert {tuple(i["kinds"]) for i in api("/1/2")["changes"]} == {
            ("geometry",),
            ("box_added",),
        }
        unchanged()
        return s

    if act == "autoInit":
        for _ in range(80):
            found = [
                row
                for row in center("list")["datasets"]
                if row["path"] == str(d / "dataset")
            ]
            if found:
                break
            shell.wait_for_timeout(150)
        assert len(found) == 1
        dump("center-id.json", found[0]["id"])
        assert not center("versions", id=found[0]["id"])["versions"]
    elif act == "autoPanel":
        box = panel()
        expect(box.locator("ol")).to_contain_text("V1", timeout=15000)
    elif act == "autoRecover":
        if v.locator("button.preview-open").first.is_visible():
            v.locator("button.preview-open").first.click()
        ui._ready()
        ui._show(ui.b)
        ui._zero()
        expect(v.get_by_test_id("review-sync")).to_contain_text(
            "已同步進度", timeout=20000
        )
    elif act == "noSync":
        assert len(api()["versions"]) == 1 and not history()
    elif act in ("autoA", "autoCancel", "autoB"):
        applied = act == "autoB"
        notice = v.get_by_test_id("review-sync")
        expect(notice).to_contain_text(
            "已同步至 LV" if applied else "已同步進度", timeout=24000
        )
        target = (
            "accepted"
            if applied
            else ("cancelled" if act == "autoCancel" else "pending")
        )
        for _ in range(80):
            state = select(2 if applied else 1)
            batch = state["batches"][-1]
            if sorted(r["status"] for r in batch["items"]) == sorted(
                ["accepted", target]
            ):
                break
            shell.wait_for_timeout(200)
        else:
            raise AssertionError(batch)
        versions = history()
        assert len(versions) == len(api()["versions"]) == (2 if applied else 1)
        dump(act + ".json", batch)
        screenshot(v, act)
        if applied:
            assert batch["task_id"] == read("partial.json")["task_id"]
            assert versions[-1]["revision"] == state["revision"]
            expect(notice).to_contain_text(versions[-1]["id"][:12])
            dump("receipt.json", batch["receipt"])
            dump("native2.json", versions[1])
            expect(t("cl-versions").locator("ol")).to_contain_text("V2", timeout=10000)
            screenshot(shell, "lv-synced")
        else:
            dump("native1.json", versions[0])
            dump("partial.json", batch)
            assert len(pool()) == 1
    elif act == "cancelExit":
        (d / "test-cancel").touch()
        for _ in range(100):
            shell.wait_for_timeout(160)
            if (d / "quit-cancelled").exists():
                break
        assert (d / "quit-cancelled").exists()
        assert history() == [read("native1.json")]
    elif act == "closeViewer":
        shell.locator('button[title="關閉 CV Image Viewer"]').click(timeout=5000)
        expect(shell.locator('button[title="關閉 CV Image Viewer"]')).to_have_count(
            0, timeout=7000
        )
        shell.wait_for_timeout(900)
    elif act == "recover":
        if v.locator("button.preview-open").first.is_visible():
            v.locator("button.preview-open").first.click()
        ui._ready()
        data = ui.evidence("evidenceReopened")
        assert sorted(data["items"], key=lambda i: i["sourceName"]) == sorted(
            read("evidenceCancel.json")["items"], key=lambda i: i["sourceName"]
        )
        ui._show(ui.b)
        ui._zero()
        screenshot(v, act)
    elif act == "prepare":
        ui.prepare()
        screenshot(v, act)
    elif act.startswith("evidence"):
        ui.evidence(act)
    elif act == "sendA":
        focus()
        ui.send_a()
        v.wait_for_timeout(800)
    elif act == "sendB":
        ui.send_b(focus)
        v.wait_for_timeout(800)
    elif act == "rejectA":
        receipt("correct", (34, 32, 120, 90))
        screenshot(v, act)
        ui.reject()
    elif act == "acceptA":
        receipt("correct")
        screenshot(v, act)
        ui.accept()
    elif act == "cancelB":
        receipt("cancel")
        ui.cancelled()
        screenshot(v, act)
    elif act == "outageB":
        file = d / "dataset/classes.txt"
        original = file.read_bytes()
        try:
            file.write_bytes(b"reference\ndefect\n")
            action("acceptB")
            expect(v.get_by_test_id("review-sync")).to_contain_text(
                "同步未完成", timeout=18000
            )
            screenshot(v, "failed")
            assert len(history()) == 1
        finally:
            file.write_bytes(original)
    elif act == "nativePanel":
        shell.locator("#btn-datasets").click()
        dialog = shell.locator("#dataset-center")
        dialog.locator(".review-bar").get_by_role(
            "button", name="版本與發布", exact=True
        ).click()
        expect(dialog.locator(".dv")).to_contain_text("Viewer 自動同步", timeout=10000)
        expect(dialog.get_by_role("combobox", name="預覽與發布版本")).to_have_value(
            native(2)
        )
        dialog.get_by_role("button", name="比較差異", exact=True).click()
        expect(
            dialog.get_by_role("combobox", name="變更檔案").locator("option")
        ).to_have_count(2)
        screenshot(shell, "native-synced")
        dialog.get_by_role("button", name="關閉", exact=True).click()
    elif act == "acceptB":
        receipt("add")
        screenshot(v, act)
        ui.accept()
    elif act == "resume":
        ui.reopen()
        screenshot(v, act)
    elif act.startswith("accepted"):
        print(ui.accepted(act))

    elif act == "center":
        r = center("add")
        key = r["id"]
        assert any(
            row["id"] == key and row["path"] == str(d / "center")
            for row in center("list")["datasets"]
        )
        dump("center-id.json", key)
        s = center("snapshot", id=key, name="S1", reviewed=False)
        dump("native1.json", s)
        print(s)
    elif act == "run":
        shell.set_default_timeout(9000)

        def record(response):
            match = re.search(r"/api/v1/runs/([0-9a-f]{32})$", response.url)
            if match and response.status == 200:
                dump("run.json", match[1])

        shell.on("response", record)

        q("nav.workspace-navigation > button").first.click()
        if not q("#visualize-setup").is_visible():
            q('button[aria-controls="visualize-setup"]').click()
        t("analysis-mode-detector").press("Space")
        t("detector-unit-object").press("Space")
        for key, settings in [
            ("visualize-models", [("model-choice-" + model, True)]),
            (
                "visualize-projections",
                [("projection-sumap", False), ("projection-pca", True)],
            ),
        ]:
            menu = t(key)
            if not menu.evaluate("e=>e.open"):
                menu.locator("summary").click()
            for k, want in settings:
                if t(k).is_checked() != want:
                    t(k).press("Space")
            menu.locator("summary").click()
        while q("#visualize-setup .folder-list button").count():
            q("#visualize-setup .folder-list button").last.click()
        q("#visualize-setup button.host-picker:visible").first.click()
        expect(q("#visualize-setup .folder-chip-name").first).to_be_visible()

        q("#visualize-setup .run-button").click()
        expect(t("embedding-point")).to_have_count(2, timeout=90000)
        screenshot(shell, "lv-run")

    elif act == "partial":
        r = convert(
            out / "acceptedA.zip",
            d / "viewer/detections.json",
            read("s1.json"),
            evidence=out / "evidenceCancel.json",
        )
        dump("partial.json", r)
        assert [i["status"] for i in r["items"]] == ["accepted", "cancelled"]
        checkpoint = api("/selection", r)
        assert not checkpoint["applied"] and checkpoint["number"] == 1
        assert len(api()["versions"]) == 1 and len(pool()) == 1
        assert select(1)["items"] == read("s1.json")["items"]
        print("checkpoint", r["task_id"])
    elif act == "pending":
        assert select(1)["batches"][0]["task_id"] == read("partial.json")["task_id"]
        assert len(api()["versions"]) == 1 and len(pool()) == 1
    elif act == "protect":
        root = d / "dataset"
        for suffix, data in [
            (
                "images/train/line-b/001.png",
                (root / "images/train/line-a/001.png").read_bytes(),
            ),
            ("classes.txt", b"reference\ndefect\n"),
            ("labels/train/line-a/001.txt", b"1 .5 .5 .5 .5\n"),
        ]:
            file = root / suffix
            original = file.read_bytes()
            try:
                file.write_bytes(data)
                api("/selection", read("review.json"), 409)
            finally:
                file.write_bytes(original)
        assert len(api()["versions"]) == 1
    elif act == "base":
        print("pool", len(pool()))
        state = api()
        if not state["versions"]:
            api("", {"token": state["token"], "name": "S1", "model_id": model})
        s = select(1)
        dump("s1.json", s)
        print([(i["relative"], i["route"]) for i in s["items"]])
        assert len(pool()) == 1
    elif act == "convert":
        r = convert(
            out / "accepted.zip",
            d / "viewer/detections.json",
            read("s1.json"),
            evidence=out / "evidenceFinal.json",
        )
        dump("review.json", r)
        print("review", r["task_id"], len(r["items"]))
    elif act == "preview":
        box = panel()
        print(box.inner_text()[:430])
        file = box.locator("input[type=file]")
        file.set_input_files(out / "review.json")
        draft = t("cl-review-preview")
        expect(draft).to_be_visible()
        screenshot(shell, "preview")
        print(draft.inner_text()[:460])
        draft.get_by_text("取消匯入", exact=True).click()
        assert len(api()["versions"]) == 1
        wrong = read("review.json")
        wrong["items"][0]["sha256"] = "0" * 64
        api("/selection", wrong, 409)
        assert len(api()["versions"]) == 1
    elif act == "confirm":
        box = panel()
        box.locator("input[type=file]").set_input_files(out / "review.json")
        with shell.expect_response(
            lambda r: (
                r.url.endswith("/versions/selection") and r.request.method == "POST"
            )
        ) as result:
            t("cl-review-preview").get_by_text("確認匯入", exact=True).click()
        assert result.value.status == 200
        dump("receipt.json", result.value.json())
        screenshot(shell, "confirmed")

    elif act == "relink":
        import shutil

        from playwright.sync_api import Error

        source = d / "center"
        invalid = d / "invalid"
        shutil.copytree(source, invalid)
        shutil.copyfile(
            invalid / "images/train/line-a/001.png",
            invalid / "images/train/line-b/001.png",
        )
        source.rename(d / "relocated")
        try:
            center("relink", id=key)
        except Error as exc:
            assert "內容不符" in str(exc), exc
            print("changed image refused")
        else:
            raise AssertionError("changed source was linked")
        invalid.rename(d / "refused-copy")
        print("relink", center("relink", id=key))
        assert next(i for i in center("list")["datasets"] if i["id"] == key)[
            "path"
        ] == str(d / "relocated")
    elif act == "check":
        s = check_s2()
        if not automatic:
            other = dict(read("review.json"), task_id="stale-revision-probe")
            api("/selection", other, 409)
        assert not pool() and len(api()["versions"]) == 2
        dump("s2.json", s)
        print("2 versions, 2 corrections, 3 boxes, 0 unlabelled")
    elif act == "publishCopy":
        assert history() == [read("native1.json")]
        s = check_s2()
        for row in s["items"]:
            rel = Path(row["relative"])
            assert rel.as_posix() in [
                "images/train/line-a/001.png",
                "images/train/line-b/001.png",
            ]
            assert (
                hashlib.sha256((d / "center" / rel).read_bytes()).hexdigest()
                == row["sha256"]
            )
            txt = (d / "center/labels" / Path(*rel.parts[1:])).with_suffix(".txt")
            assert not txt.is_symlink() and txt.resolve().is_relative_to(d / "center")
            x, y, r, b = next(o for o in row["objects"] if o["class_id"] == 0)["xyxy"]
            vals = [(x + r) / 1280, (y + b) / 960, (r - x) / 640, (b - y) / 480]
            other = (
                (d / "dataset/labels/train/line-a/001.txt")
                .read_text()
                .splitlines(keepends=True)[1]
                if rel.parent.name == "line-a"
                else ""
            )
            txt.write_text("0 " + " ".join(map(str, vals)) + "\n" + other)
        s2 = center(
            "snapshot",
            id=key,
            head=native(1),
            name="S2 LV " + s["revision"],
            reviewed=False,
        )
        dump("native2.json", s2)
        print(s2)
    elif act == "diff":
        diff = compare(1, 2)
        print(diff)
        dump("native-diff.json", diff)
        assert [r["counts"] for r in diff["rows"]] == [
            [0, 0, 1],
            [1, 0, 0],
        ] and not diff["classes_changed"]
        assert len(history()) == 2
    elif act == "restore":
        assert check_s2() == read("s2.json")
        res = api("/1/restore", dict(token=api()["token"]))
        assert len(res["versions"]) == 3
        third = select(3)
        dump("s3.json", third)
    elif act == "hostRestore":
        s3 = center(
            "restore-version",
            id=key,
            before=native(1),
            after=native(2),
            scope="all",
            head=native(2),
            name="S3 LV " + read("s3.json")["revision"],
        )
        dump("native3.json", s3)
        print(s3)
    elif act == "final":
        assert check_s2() == read("s2.json")
        s3 = select(3)
        s1 = read("s1.json")
        assert (
            s3["items"] == s1["items"]
            and s3["restored_from"] == s1["revision"]
            and s3["parent"] == read("s2.json")["revision"]
        )
        assert (
            not api("/1/3")["changes"]
            and len(api()["versions"]) == 3
            and len(pool()) == 1
        )
        assert not compare(1, 3)["rows"] and compare(1, 2) == read("native-diff.json")
        assert [i["id"] for i in history()] == [native(i) for i in (1, 2, 3)]
        print("Native + LV original restored, S2 retained, 3 revisions, 1 unlabelled")
    else:
        raise ValueError(act)


try:
    for step in sys.argv[1:]:
        print("RUN", step, flush=True)
        action(step)
        print("OK", step, flush=True)
finally:
    pw.stop()
