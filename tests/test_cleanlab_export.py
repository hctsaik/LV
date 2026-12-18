"""Real detector discovery, isolated review databases and downloaded artifacts."""
import csv
import hashlib
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from cleanlab_review_store import CleanLabReviewStore, review_identity
from react_visualize import run_image_visualization
from react_web_shell import create_app
from test_cleanlab_review_store import _save, _seed_image_run

BASE = "/api/v1/runs/export/cleanlab/exports"
NAMES = ["dog", "cat", "bird", "unused"]
BOXES = ["0.250 0.50 0.2 0.4", "0.750 0.50 0.2 0.4"]


def hashes(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    root = tmp_path / "F1"
    (tmp_path / "private.txt").write_text("never copy")
    for i, (stem, ids) in enumerate({"train/a": [0, 1], "train/b": [1], "val/a": [1, 0],
                                      "test/c": [2], "test/empty": []}.items()):
        image = root / "images" / (stem + ".png")
        label = root / "labels" / (stem + ".txt")
        image.parent.mkdir(parents=True, exist_ok=True)
        label.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (96, 96), (i * 50, 10 + i, 120)).save(image)
        label.write_text("\n\n".join(f"{cid} {BOXES[j]}" for j, cid in enumerate(ids)))
    (root / "classes.txt").write_text("\n".join(NAMES) + "\n")
    (root / "data.yaml").write_text("train: images/train\nval: images/val\ntest: images/test\n"
                                    "names: [dog, cat, bird, unused]\n")
    return root


def analyze(root, unit="object", **kwargs):
    def embed(image):
        return np.asarray(image.convert("RGB"), dtype=np.float32).mean(axis=(0, 1))

    def embed_path(path):
        with Image.open(path) as image:
            return embed(image)

    return run_image_visualization(root if isinstance(root, list) else [root], model_name="fixture-model",
        mode="detector", unit=unit, model_loader=lambda _: embed_path,
        object_model_loader=lambda _, **policy: embed, **kwargs)


def prepare(root, unit="object", **kwargs):
    run = analyze(root, unit, **kwargs)
    app = create_app(model_catalog=lambda: ["fixture-model"])
    app.state.runs["export"] = run
    app.state.current_run_id = "export"
    app.state.cleanlab_review_store = CleanLabReviewStore(Path(root if isinstance(root, Path) else root[0]).parent / "cache/review.db")
    return app


def decide(app, changes):
    run = app.state.runs["export"]
    identity = review_identity(run)
    store = app.state.cleanlab_review_store
    saved = {}
    for rid, i in identity["record_ids"].items():
        row = run["records"][i]
        key = (row["split"] + "/" + Path(row["filename"]).stem, row.get("obj_index"))
        if key in changes:
            decision, label = changes[key]
            store.save(snapshot_id=identity["snapshot_id"], record_id=rid, expected_revision=0,
                operation_id=rid, decision=decision, original_label=row["label"],
                suggested_label="cat" if row["label"] != "cat" else "dog",
                resolved_label=label, model_id="fixture-model", k=10)
            saved[key] = rid
    assert len(saved) == len(changes)
    return saved


@pytest.fixture
def f1(dataset):
    app = prepare(dataset)
    decide(app, {("train/a", 0): ("accept_suggestion", "cat"), ("train/a", 1): ("keep_original", "cat"),
                 ("train/b", 0): ("exclude", None), ("val/a", 0): ("relabel", "bird"),
                 ("val/a", 1): ("defer", None)})
    return app


@pytest.fixture
def f2(tmp_path, monkeypatch):
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    app = create_app(model_catalog=lambda: ["fixture-model", "separated"])
    run, paths = _seed_image_run(app, tmp_path / "F2", run_id="export")
    app.state.raw_embeddings[run]["separated"] = np.eye(2)[[int(i % 11 == 10) for i in range(len(paths))]]
    with TestClient(app) as client:
        url = BASE.removesuffix("/exports") + "/candidates"
        page = client.get(url, params={"model_id": "fixture-model", "offset": 30}).json()
        last = page["candidates"][0]
        assert last["rank"] == 31
        assert _save(client, run, last, page, "accept_suggestion")[0].status_code == 200
        first = client.get(url, params={"model_id": "fixture-model"}).json()["candidates"][0]
        assert _save(client, run, first, page, "exclude", operation="op-2")[0].status_code == 200
        app.state.cleanlab_review_store.restore(snapshot_id=page["snapshot_id"], record_id=first["record_id"],
            expected_revision=1, target_revision=0, operation_id="undo")
        assert client.get(url, params={"model_id": "separated"}).json()["total"] == 0
    return app, last["record_id"], first["record_id"]


def test_fixture_f1(f1, dataset):
    run = f1.state.runs["export"]
    assert run["class_names"] == NAMES
    assert Counter(r["split"] for r in run["records"]) == {"train": 3, "val": 2, "test": 1}
    assert len(set(run["image_paths"])) == 4
    assert len(hashes(dataset)) == 12
    assert all(p.is_relative_to(dataset) for p in run["image_paths"])
    assert len(analyze(dataset, "image")["records"]) == 5


def test_fixture_f2(f2):
    app, last, first = f2
    run = app.state.runs["export"]
    assert len(run["records"]) == 341
    reviews, versions = app.state.cleanlab_review_store.snapshot_state(review_identity(run)["snapshot_id"])
    assert reviews.keys() == {last} and versions == {first: 2, last: 1}


def test_inventory_preserves_negatives_privately(f1, dataset):
    run = f1.state.runs["export"]
    source = run["_cleanlab_inventory"]
    assert source["roots"] == [dataset]
    assert source["files"][0] == hashes(dataset)
    assert len(source["images"]) == 5
    assert {p["split"] for p in source["images"]} == {"train", "val", "test"}
    assert next(p for p in source["images"] if p["path"].stem == "empty")["label_path"].stat().st_size == 0
    run["_cleanlab_grants"] = ["test-grant"]
    with TestClient(f1) as client:
        response = client.get("/api/v1/runs/export")
        assert response.status_code == 200
        assert all(key not in response.text for key in [str(dataset), "test-grant", "_cleanlab", "label_path"])


def plan(app):
    from cleanlab_export import build_plan
    return build_plan(app.state.runs["export"], app.state.cleanlab_review_store)


def test_plan_f1_actions_and_immutable_sources(f1, dataset):
    before = hashes(dataset)
    data = plan(f1)
    assert data.counts.items() >= dict(records=6, reviewed=4, unreviewed=1, deferred=1,
        keep=3, relabel=2, exclude_object=1, exclude_image=0).items()
    assert [row["record_id"] for row in data.rows] == sorted(set(r["record_id"] for r in data.rows))
    rows = {(r["split"], r["filename"], r["obj_index"]): r for r in data.rows}
    assert rows["train", "a.png", 0]["output_label"] == rows["train", "a.png", 1]["output_label"] == "cat"
    assert rows["val", "a.png", 0]["output_label"] == "bird"
    assert rows["val", "a.png", 1]["output_label"] == "dog"
    assert rows["train", "b.png", 0]["output_label"] is None
    assert rows["test", "c.png", 0]["record_revision"] == 0
    assert rows["val", "a.png", 0]["source_key"] != rows["train", "a.png", 0]["source_key"]
    assert hashes(dataset) == before


def test_plan_model_b_withdrawal_and_snapshot_isolation(f2):
    app, last, first = f2
    data = plan(app)
    rows = {r["record_id"]: r for r in data.rows}
    assert len(rows) == 341
    assert rows[last]["suggested_label"] == rows[last]["output_label"] == "cat"
    assert rows[last]["model_id"] == "fixture-model" and rows[last]["record_revision"] == 1
    assert rows[first]["decision"] is None and rows[first]["record_revision"] == 2
    assert rows[first]["action"] == "keep" and rows[first]["output_label"] == "dog"
    app.state.runs["export"]["records"][0]["label"] = "other"
    assert plan(app).counts["unreviewed"] == 341


@pytest.mark.parametrize("wrong_id", [False, True])
def test_plan_mismatched_review_rejected(f1, wrong_id):
    from cleanlab_export import ExportConflict
    data = plan(f1)
    row = next(r for r in data.rows if r["decision"] is None)
    f1.state.cleanlab_review_store.save(snapshot_id=data.snapshot_id,
        record_id="0" * 64 if wrong_id else row["record_id"], expected_revision=0, operation_id="orphan",
        decision="exclude", original_label="dog", suggested_label="cat", resolved_label=None,
        model_id="fixture-model", k=10)
    with pytest.raises(ExportConflict):
        plan(f1)


def preview(client, **kwargs):
    res = client.get(BASE + "/preview", params=kwargs)
    assert res.status_code == 200, res.text
    return res.json()


def test_preview_pages_changed_and_expired(f1):
    with TestClient(f1) as client:
        p = preview(client, limit=2)
        version = p["export_version"]
        assert len(version) == 64 and len(p["rows"]) == 2 and p["total"] == 6
        changed = preview(client, view="changed", export_version=version)
        assert changed["total"] == 3 and changed["counts"] == p["counts"]
        assert all(r["action"] != "keep" for r in changed["rows"])
        assert not preview(client, offset=6, export_version=version)["rows"]
        for params in ({"offset": -1}, {"limit": 0}, {"limit": 101}, {"view": "edit"},
                       {"model_id": "other"}, {"offset": 1}, {"export_version": "x"}):
            assert client.get(BASE + "/preview", params=params).status_code == 422
        decide(f1, {("test/c", 0): ("exclude", None)})
        assert client.get(BASE + "/preview", params={"export_version": version, "offset": 2}).status_code == 409
        assert preview(client)["export_version"] != version
        assert client.get(BASE.replace("runs/export/", "runs/missing/") + "/preview").status_code == 404


def test_preview_complete_and_empty_change(f2):
    app, last, first = f2
    with TestClient(app) as client:
        p = preview(client)
        version = p["export_version"]
        rows = [r for offset in range(0, 341, 100)
                for r in preview(client, offset=offset, limit=100, export_version=version)["rows"]]
        assert len(rows) == len({r["record_id"] for r in rows}) == 341
        assert [r["record_id"] for r in rows if r["action"] != "keep"] == [last]
        app.state.cleanlab_review_store.restore(snapshot_id=p["snapshot_id"], record_id=last,
            expected_revision=1, target_revision=0, operation_id="undo-last")
        assert preview(client, view="changed")["total"] == 0


def download(client, p, fmt, **extra):
    return client.post(BASE + "/download", json={"snapshot_id": p["snapshot_id"],
        "export_version": p["export_version"], "format": fmt, **extra})


def test_report_both_formats_are_complete(f1, dataset):
    with TestClient(f1) as client:
        p = preview(client, view="changed")
        expected = preview(client)["rows"]
        assert len(p["rows"]) == 3
        response = download(client, p, "json")
        assert response.status_code == 200 and response.headers["content-type"].startswith("application/json")
        assert str(dataset) not in response.text and "_cleanlab" not in response.text
        assert response.json() == {**{k: p[k] for k in ("schema_version", "export_version", "snapshot_id", "counts")},
                                   "rows": expected}
        report = download(client, p, "csv")
        assert report.headers["content-type"].startswith("text/csv")
        assert "cleanlab-" + p["export_version"][:12] + ".csv" in report.headers["content-disposition"]
        rows = list(csv.DictReader(io.StringIO(report.content.decode("utf-8"))))
        assert len(rows) == 6 and list(rows[0])[:4] == ["schema_version", "export_version", "snapshot_id", "record_id"]
        for row, record in zip(rows, expected, strict=True):
            assert row == {key: ("" if val is None else json.dumps(val, separators=(",", ":"))
                           if key == "bbox" else str(val)) for key, val in record.items()}
        assert download(client, p, "csv", destination="outside").status_code == 422
        assert download(client, p, "other").status_code == 422


def test_report_classifier_safe_text_and_nulls(f2):
    app, _, _ = f2
    run = app.state.runs["export"]
    names = ['=SUM(1,2)', '+中文,"類別"', '-formula', '@test', '  =bad', '鳥,"dog"']
    for i, label in enumerate(names):
        run["records"][i]["label"] = label
    with TestClient(app) as client:
        p = preview(client)
        data = download(client, p, "json").json()
        csv_rows = list(csv.DictReader(io.StringIO(download(client, p, "csv").text)))
        assert len(csv_rows) == len(data["rows"]) == 341
        labels = {r["original_label"]: c["original_label"] for r, c in zip(data["rows"], csv_rows, strict=True)}
        for name in names:
            assert labels[name] == ("'" if name != names[-1] else "") + name
        assert all(r[k] is None for r in data["rows"] for k in (
            "decision", "obj_index", "bbox", "suggested_label", "model_id", "k", "updated_at"))


@pytest.mark.parametrize("case", [
    "multiple", "mixed", "coco", "score", "polygon", "malformed", "invalid_width", "nonfinite",
    "out_of_range", "duplicate_class", "class_conflict", "missing", "orphan", "duplicate",
    "overlay", "symlink", "backslash", "case_collision", "unicode_collision", "unreadable",
    "wrong_split", "wrong_bbox", "missing_id", "classification",
])
def test_unsupported_zip_but_reports_available(dataset, case):
    root = dataset
    label = root / "labels/train/b.txt"
    other = root.parent / "other"
    image = root / "images/train/b.png"
    if case in ("mixed", "coco"):
        (root / "annotations.json").write_text('{"images":[],"categories":[],"annotations":[]}')
        if case == "coco":
            for file in root.glob("labels/*/*.txt"):
                file.unlink()
    elif case in ("score", "polygon", "malformed", "invalid_width", "nonfinite", "out_of_range"):
        label.write_text({"score": "1 0.2 0.5 0.2 0.4 0.9", "polygon": "1 0 0 0 1 1 1 1 0",
            "malformed": "not a box", "invalid_width": "0 0.5 0.5 0 0.2",
            "nonfinite": "bad nan 0.5 0.5 0.5", "out_of_range": "55 " + BOXES[0]}[case])
    elif case == "duplicate_class":
        (root / "classes.txt").write_text("dog\ncat\nbird\ndog\n")
    elif case == "class_conflict":
        (root / "classes.txt").write_text("cat\ndog\nbird\nunused\n")
    elif case == "missing":
        (root / "labels/test/empty.txt").unlink()
    elif case == "orphan":
        (root / "labels/train/unmatched.txt").write_text("")
    elif case == "duplicate":
        Image.new("RGB", (96, 96), "blue").save(image.with_suffix(".jpg"))
    elif case == "symlink":
        (root / "images/train/link.png").symlink_to(image)
    elif case == "backslash":
        image.with_name("bad\\name.png").write_bytes(image.read_bytes())
    elif case == "case_collision":
        image.with_name("B.PNG").write_bytes(image.read_bytes())
        if len(list(image.parent.iterdir())) == 2:  # case-insensitive filesystem
            (root / "labels/train/A.TXT").unlink()
            (root / "labels/train/A.TXT").write_text("0 " + BOXES[0])
    elif case == "unicode_collision":
        for name in ("café", "cafe\u0301"):
            image.with_name(name + ".png").write_bytes(image.read_bytes())
    elif case == "unreadable":
        image.write_bytes(b"broken")
    elif case == "multiple":
        import shutil
        shutil.copytree(root, other)
    app = prepare([root, other] if case == "multiple" else root, "image" if case == "coco" else "object")
    run = app.state.runs["export"]
    if case == "overlay":
        run["records"][0]["label"] = "manual override"
    if case == "wrong_bbox":
        run["records"][0]["bbox"][0] += 0.02
    if case == "wrong_split":
        run["records"][0]["split"] = "test"
    if case == "missing_id":
        decide(app, {("train/a", 0): ("relabel", "unknown-id")})
    if case == "classification":
        run["mode"] = "classifier"
        run.pop("_cleanlab_inventory")
    with TestClient(app) as client:
        p = preview(client)
        assert not p["zip_available"] and p["zip_blockers"][0]["code"]
        assert download(client, p, "yolo_zip").status_code == 422
        assert download(client, p, "json").status_code == 200


@pytest.mark.parametrize("paths", [["../a"], ["/a"], ["a/../b"], ["C:/bad"], ["a\\b"],
                                    ["A.png", "a.png"], ["café.png", "cafe\u0301.png"]])
def test_unsupported_archive_names(paths):
    from cleanlab_export import InvalidDataset, validate_names
    with pytest.raises(InvalidDataset):
        validate_names(paths)


def outputs(app):
    from cleanlab_export import rewrite
    data = plan(app)
    assert not data.blockers, data.blockers
    return {pair.label: rewrite(pair) for pair in data.pairs}


def test_rewrite_f1_exact_bytes(f1, dataset):
    written = outputs(f1)
    assert written["labels/train/a.txt"] == f"1 {BOXES[0]}\n\n1 {BOXES[1]}".encode()
    assert written["labels/val/a.txt"] == f"2 {BOXES[0]}\n\n0 {BOXES[1]}".encode()
    assert written["labels/train/b.txt"] == written["labels/test/empty.txt"] == b""
    assert written["labels/test/c.txt"] == (dataset / "labels/test/c.txt").read_bytes()


def test_rewrite_original_positions_crlf_and_identical_boxes(dataset):
    (dataset / "labels/train/a.txt").write_bytes(b"0 0.250 0.50 0.2 0.4\r\n\r\n  0\t0.250 0.50 0.2 0.4")
    app = prepare(dataset)
    decide(app, {("train/a", 0): ("exclude", None), ("train/a", 1): ("relabel", "bird")})
    assert outputs(app)["labels/train/a.txt"] == b"\r\n  2\t0.250 0.50 0.2 0.4"


def test_rewrite_whole_image_same_name_and_single_box(dataset):
    app = prepare(dataset, "image")
    decide(app, {("train/a", None): ("exclude", None), ("train/b", None): ("relabel", "bird")})
    written = outputs(app)
    assert written["labels/train/a.txt"] is None
    assert written["labels/train/b.txt"] == f"2 {BOXES[0]}".encode()
    assert written["labels/val/a.txt"] == (dataset / "labels/val/a.txt").read_bytes()
    assert plan(app).counts.items() >= {"images_after": 4, "boxes_after": 4, "exclude_image": 1}.items()
    decide(app, {("val/a", None): ("relabel", "bird")})
    assert plan(app).blockers[0]["code"] == "OBJECT_REQUIRED"


def unpack(client, p, target):
    response = download(client, p, "yolo_zip")
    assert response.status_code == 200, response.content[:100]
    assert response.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert archive.testzip() is None and len(set(archive.namelist())) == len(archive.namelist())
        archive.extractall(target)
    manifest = json.loads((target / "cleanlab-manifest.json").read_text())
    assert manifest["export_version"] == p["export_version"] and manifest["snapshot_id"] == p["snapshot_id"]
    assert manifest["counts"] == p["counts"]
    assert manifest["files"] == {k: v for k, v in hashes(target).items() if k != "cleanlab-manifest.json"}
    assert str(target.parent) not in json.dumps(manifest)
    return manifest


def test_roundtrip_zip_real_visualization(f1, dataset, tmp_path, monkeypatch):
    before = hashes(dataset)
    target = tmp_path / "copy"
    with TestClient(f1) as client:
        p = preview(client)
        assert p["zip_available"]
        assert p["counts"].items() >= dict(images_before=5, images_after=5, boxes_before=6, boxes_after=5).items()
        manifest = unpack(client, p, target)
        assert sorted((x["image"], x["obj_index"], x["old_id"], x["new_id"]) for x in manifest["changes"]) == [
            ("images/train/a.png", 0, 0, 1), ("images/train/b.png", 0, 1, None), ("images/val/a.png", 0, 1, 2)]
        assert {c["record_id"] for c in manifest["changes"]} == {r["record_id"] for r in p["rows"] if r["action"] != "keep"}
        assert all(c["record_revision"] == 1 for c in manifest["changes"])
        assert not manifest["sidecar_adjustments"]
    assert manifest["files"].keys() == before.keys()
    for key in before:
        if key not in {"labels/train/a.txt", "labels/train/b.txt", "labels/val/a.txt"}:
            assert manifest["files"][key] == before[key]
    assert (target / "labels/train/b.txt").read_bytes() == b""
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "new-cache"))
    again = analyze(target)
    assert again["class_names"] == NAMES
    assert [(r["split"], r["class_id"]) for r in again["records"]] == [
        ("train", 1), ("train", 1), ("val", 2), ("val", 0), ("test", 2)]
    assert len(again["_cleanlab_inventory"]["images"]) == 5
    new = review_identity(again)["snapshot_id"]
    assert new != p["snapshot_id"] and not f1.state.cleanlab_review_store.list_snapshot(new)
    assert hashes(dataset) == before


@pytest.mark.parametrize("yaml_source", ["absolute", "missing"])
def test_roundtrip_image_exclusion_and_portable_yaml(dataset, tmp_path, yaml_source):
    config = dataset / "data.yaml"
    if yaml_source == "absolute":
        config.write_text(f"path: {dataset}\ndownload: unsafe-command\n" + config.read_text())
    else:
        config.unlink()
    app = prepare(dataset, "image")
    decide(app, {("train/a", None): ("exclude", None)})
    target = tmp_path / "out"
    with TestClient(app) as client:
        p = preview(client)
        manifest = unpack(client, p, target)
    assert manifest["sidecar_adjustments"]
    assert all(s not in (target / "data.yaml").read_text() for s in [str(dataset), "download", "unsafe-command"])
    assert not (target / "images/train/a.png").exists() and not (target / "labels/train/a.txt").exists()
    assert (target / "images/val/a.png").exists() and (target / "labels/val/a.txt").exists()
    assert len(analyze(target)["records"]) == 4


@pytest.mark.parametrize("change", ["decision", "withdraw", "replace", "reorder", "add", "empty", "classes",
                                    "yaml", "delete", "run", "grant"])
def test_safety_preview_to_download_revalidation(f1, dataset, change, monkeypatch):
    grants = {"active": True}
    if change == "grant":
        import react_web_shell as shell
        monkeypatch.setenv("NATIVEAPP_APP_ID", "test")
        def resolve(grant, app_id):
            assert grant == "private-grant" and app_id == "test"
            if not grants["active"]:
                raise shell._folder_permission_error(403, "FOLDER_GRANT_REJECTED", "Choose again.")
            return dataset
        monkeypatch.setattr(shell, "_resolve_nativeapp_folder_grant", resolve)
        f1.state.runs["export"].update(_cleanlab_grants=["private-grant"], _cleanlab_folders=[str(dataset)])
    with TestClient(f1) as client:
        p = preview(client)
        if change == "decision":
            decide(f1, {("test/c", 0): ("exclude", None)})
        elif change == "withdraw":
            f1.state.cleanlab_review_store.restore(snapshot_id=p["snapshot_id"],
                record_id=next(r["record_id"] for r in p["rows"] if r["decision"] == "relabel"),
                expected_revision=1, target_revision=0, operation_id="undo-before-export")
        elif change == "replace":
            (dataset / "images/train/a.png").write_bytes((dataset / "images/val/a.png").read_bytes())
        elif change == "reorder":
            path = dataset / "labels/train/a.txt"
            path.write_text("\n".join(reversed(path.read_text().splitlines())))
        elif change == "add":
            Image.new("RGB", (96, 96)).save(dataset / "images/train/new.png")
        elif change == "empty":
            (dataset / "labels/test/empty.txt").write_text(" ")
        elif change in ("classes", "yaml"):
            with (dataset / ("data.yaml" if change == "yaml" else "classes.txt")).open("a") as stream:
                stream.write("\n")
        elif change == "delete":
            (dataset / "images/test/empty.png").unlink()
        elif change == "run":
            f1.state.current_run_id = "another"
        else:
            grants["active"] = False
        responses = [client.get(BASE + "/preview", params={"offset": 1, "export_version": p["export_version"]})]
        responses.extend(download(client, p, fmt) for fmt in ("csv", "json", "yolo_zip"))
        for response in responses:
            assert response.status_code == (403 if change == "grant" else 409)
            assert "content-disposition" not in response.headers
            assert str(dataset) not in response.text and "private-grant" not in response.text
            assert {"code", "message", "request_id"} <= response.json().keys()


@pytest.mark.parametrize("change", ["decision", "image", "end", "disk", "corrupt"])
def test_safety_changes_during_pack_and_cleanup(f1, dataset, monkeypatch, change):
    import cleanlab_export as export
    import cleanlab_export_api as api
    streams = []
    original_file = api.tempfile.TemporaryFile
    def track(*args, **kwargs):
        stream = original_file(*args, **kwargs)
        streams.append(stream)
        return stream
    monkeypatch.setattr(api.tempfile, "TemporaryFile", track)
    before = hashes(dataset)
    original_copy, original_write = export.copy_image, export.write_archive

    def fault(archive, root, pair):
        if pair.image == "images/train/a.png":
            if change == "decision":
                decide(f1, {("test/c", 0): ("exclude", None)})
            if change == "image":
                (root / pair.image).write_bytes((root / "images/val/a.png").read_bytes())
            if change == "disk":
                raise OSError("do not expose " + str(root))
            if change == "corrupt":
                raise zipfile.BadZipFile("bad local temporary file")
        original_copy(archive, root, pair)

    def end(plan, stream):
        original_write(plan, stream)
        if change == "end":
            f1.state.current_run_id = "late change"

    monkeypatch.setattr(export, "copy_image", fault)
    monkeypatch.setattr(export, "write_archive", end)
    with TestClient(f1, raise_server_exceptions=False) as client:
        p = preview(client)
        response = download(client, p, "yolo_zip")
        assert response.status_code == (500 if change in ("disk", "corrupt") else 409)
        assert response.json()["code"] and str(dataset) not in response.text
        assert streams and all(s.closed for s in streams)
        if change == "image":
            return
        assert hashes(dataset) == before
        f1.state.current_run_id = "export"
        monkeypatch.setattr(export, "copy_image", original_copy)
        monkeypatch.setattr(export, "write_archive", original_write)
        updated = preview(client)
        state = f1.state.cleanlab_review_store.snapshot_state(p["snapshot_id"])
        first = unpack(client, updated, dataset.parent / "one")
        second = unpack(client, updated, dataset.parent / "two")
        assert first["files"] == second["files"]
        assert all(s.closed for s in streams) and hashes(dataset) == before
        assert state == f1.state.cleanlab_review_store.snapshot_state(p["snapshot_id"])


def test_safety_client_disconnect_closes_file(tmp_path):
    import asyncio
    from cleanlab_export_api import Attachment
    stream = (tmp_path / "example").open("w+b")
    stream.write(b"download")
    response = Attachment(stream, "application/zip", "download.zip")

    async def disconnect(message):
        if message["type"] == "http.response.body":
            raise OSError("disconnected")

    from starlette.requests import ClientDisconnect
    with pytest.raises((ClientDisconnect, OSError)):
        asyncio.run(response({"type": "http", "asgi": {"spec_version": "2.4"}}, None, disconnect))
    assert stream.closed


def test_safety_decision_during_final_validation(f1, monkeypatch):
    import cleanlab_export as export
    original = export.validate_dataset
    checks = []

    def late_change(*args):
        original(*args)
        checks.append(True)
        if len(checks) == 2:
            decide(f1, {("test/c", 0): ("exclude", None)})

    with TestClient(f1) as client:
        p = preview(client)
        monkeypatch.setattr(export, "validate_dataset", late_change)
        response = download(client, p, "yolo_zip")
        assert response.status_code == 409
        assert response.json()["code"] == "CLEANLAB_EXPORT_CHANGED"


def test_unsupported_nonfinite_numeric_coordinates():
    from cleanlab_export import InvalidDataset, parse_boxes
    for value in (b"nan", b"-inf", b"inf"):
        with pytest.raises(InvalidDataset):
            parse_boxes([b"0 " + value + b" 0.5 0.3 0.2"], NAMES)

