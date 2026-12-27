import io
import json
import sqlite3
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from pathlib import Path
from threading import Barrier

import numpy as np
import pytest
from cleanlab_unified import patch
from cleanlab_versions import ap50, assess
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from test_cleanlab_active import _active_app
from test_cleanlab_export import BASE, decide, hashes, prepare
from test_cleanlab_export import dataset as dataset

url = BASE.replace("exports", "versions")
cleanset = BASE.replace("exports", "cleanset")


def test_restore_after_restart_and_guard(dataset):
    before = hashes(dataset)
    app = prepare(dataset)
    with TestClient(app) as c:

        def save(name):
            token = c.get(url).json()["token"]
            r = c.post(url, json=dict(name=name, token=token, model_id="fixture-model"))
            assert r.status_code == 200, r.text
            return r.json()

        first = save("v1")
        v = c.get(cleanset).json()
        rows = {i["relative"]: i for i in v["images"]}
        store = app.state.cleanlab_review_store
        patch(
            store,
            v["snapshot_id"],
            rows["images/train/b.png"]["id"],
            dict(returned=[[1, 0.31, 0.5, 0.2, 0.4]], use_return=True, split="val"),
        )
        patch(store, v["snapshot_id"], rows["images/val/a.png"]["id"], dict(excluded=True))
        decide(app, {("train/a", 0): ("relabel", "cat")})
        second = save("v2")
        assert first["token"] != second["token"]
    with TestClient(prepare(dataset)) as c:
        assert len(c.get(url).json()["versions"]) == 2
        r = c.get(url + "/1/2")
        assert r.status_code == 200, r.text
        assert {k for d in r.json()["changes"] for k in d["kinds"]} >= {
            "removed",
            "split",
            "label",
            "geometry",
        }
        assert c.post(url + "/1/restore", json=dict(token=first["token"])).status_code == 409
        response = c.post(url + "/1/restore", json=dict(token=second["token"]))
        assert response.status_code == 200, response.text
        assert len(response.json()["versions"]) == 3
        assert c.get(url + "/1/3").json()["changes"] == []
        assert c.get(url + "/1/2").json()["changes"]
        assert c.get(cleanset).json()["counts"] == v["counts"]
        assert hashes(dataset) == before
        (dataset / "labels/train/a.txt").write_text("1 0.5 0.5 0.2 0.2")
        assert c.post(url + "/2/restore", json=dict(token=response.json()["token"])).status_code == 409
    with TestClient(prepare(dataset)) as c:
        assert c.get(url).json()["versions"] == []


def test_fair_metrics():
    rows = [
        dict(
            id=str(i),
            sha=str(i),
            output_split="train" if i < 6 else "test",
            excluded=False,
            after=[[i % 2]],
            before=[[i % 2]],
        )
        for i in range(8)
    ]
    values = np.eye(2)[np.arange(8) % 2]
    index = {(str(i), ()): i for i in range(8)}
    a = assess(rows, values, index)
    assert a["accuracy"] == 1 and a["test"] == 2 and a["candidates"] == 0
    rows[0]["sha"] = "7"
    assert "accuracy" not in assess(rows, values, index)
    rows[0].update(sha="0", split="test")
    assert assess(rows, values, index)["reason"].startswith("Held-out")
    gt = {"a": [[0, 0.5, 0.5, 0.2, 0.2]], "b": [[1, 0.5, 0.5, 0.2, 0.2]]}
    pred = {"a": [[*gt["a"][0], 0.9]], "b": []}
    assert ap50(gt, pred) == 0.5


def test_supplied_detector_results_and_different_conditions(dataset):
    pred = dataset.parent / "pred"
    pred.mkdir()
    (pred / "empty.txt").write_text("")
    (pred / "c.txt").write_text("2 .25 .5 .2 .4 .9")
    app = prepare(dataset)
    app.state.raw_embeddings["export"] = {"fixture-model": np.eye(6, dtype=float)}
    with TestClient(app) as c:

        def save(name):
            audit = c.post(url.replace("versions", "audit"), json={"prediction_folder": str(pred)})
            assert audit.status_code == 200, audit.text
            r = c.post(url, json=dict(name=name, model_id="fixture-model", token=c.get(url).json()["token"]))
            assert r.status_code == 200, r.text

        save("A")
        (pred / "c.txt").write_text("2 .8 .5 .2 .4 .9")
        save("B")
        d = c.get(url + "/1/2").json()
        assert d["map_comparable"] and d["comparable"], d
        assert [m["map50"] for m in d["metrics"]] == [1, 0]
        app.state.raw_embeddings["export"]["fixture-model"][0, 1] = 0.25
        save("C")
        assert not c.get(url + "/1/3").json()["comparable"]

        # Either holdout split changing invalidates both comparisons, even
        # with identical feature vectors, predictions and test filenames.
        for previous, (image, label) in enumerate(
            [("test/c", "cat"), ("val/a", "dog")], start=3
        ):
            decide(app, {(image, 0): ("relabel", label)})
            save(f"Changed {image}")
            result = c.get(f"{url}/{previous}/{previous + 1}").json()
            assert result["conditions"][0] == result["conditions"][1]
            assert all("accuracy" in m and "map50" in m for m in result["metrics"])
            assert not result["map_comparable"] and not result["comparable"]


def test_comparison_ignores_box_reordering():
    from cleanlab_versions import compare

    a, b = [0, 0.3, 0.5, 0.1, 0.2], [1, 0.7, 0.5, 0.1, 0.2]

    def version(boxes):
        return dict(
            rows={"x": dict(after=boxes, relative="x", output_split="train", excluded=False)},
            metrics={},
            conditions={},
            test=None,
        )

    assert compare(version([a, b]), version([b, a]))["changes"] == []
    assert compare(version([a, b]), version([b]))["changes"][0]["kinds"] == ["box_removed"]


@pytest.fixture
def inspection(tmp_path, monkeypatch):
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("CIM_LOG_DIR", str(tmp_path / "logs"))
    return make_inspection(tmp_path)


def make_inspection(tmp_path):
    """Roadmap 6.1, using the existing YOLO images/train mapping."""
    root = tmp_path / "inspection"
    for line, color in (("line-a", "red"), ("line-b", "green")):
        path = root / "images/train" / line / "001.png"
        path.parent.mkdir(parents=True)
        image = Image.new("RGB", (640, 480), (9, 7, 11))
        draw = ImageDraw.Draw(image)
        draw.rectangle((12, 24, 112, 88), fill=color)
        if line == "line-a":
            draw.rectangle((416, 144, 543, 335), fill="blue")
        image.save(path)
    label = root / "labels/train/line-a/001.txt"
    label.parent.mkdir(parents=True)
    label.write_text("0 .25 .50 .20 .40\n1 .75 .50 .20 .40\n")
    (root / "classes.txt").write_text("dog\ncat\n")
    (root / "data.yaml").write_text("train: images/train\nnames: [dog, cat]\n")
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    (predictions / "line-a.json").write_text(
        json.dumps([dict(class_id=0, xyxy=[10.4, 20.8, 110.1, 80.2], score=0.95)])
    )
    (predictions / "line-b.json").write_text("[]")
    return root


def _reopen(root):
    return TestClient(_active_app(root, root.parent / "cache/review.db"))


def _selection(client, number):
    result = client.get(f"{url}/{number}/selection")
    assert result.status_code == 200, result.text
    return result.json()


def _save_s1(client):
    token = client.get(url).json()["token"]
    save = client.post(url, json=dict(name="S1", model_id="fixture-model", token=token))
    assert save.status_code == 200, save.text
    return _selection(client, 1)


def _items(selection):
    return {i["relative"]: i for i in selection["items"]}


def _decisions(root, first):
    items = _items(first)
    a, b = (items[f"images/train/line-{line}/001.png"] for line in "ab")
    target = next(obj for obj in a["objects"] if obj["class_id"] == 0)

    def accept(row, line, xyxy):
        original = root.parent / "predictions" / f"line-{line}.json"
        return dict(
            item_id=row["item_id"],
            sha256=row["sha256"],
            target_id=target["object_id"] if line == "a" else None,
            attempt_id=f"{line}1",
            status="accepted",
            reviewer="tester",
            reason="manual correction" if line == "a" else "missed object",
            predictions=json.loads(original.read_text()),
            box=dict(class_id=0, xyxy=xyxy),
        )

    return dict(
        format="lv.review.v1",
        dataset_id=first["dataset_id"],
        revision=first["revision"],
        task_id="task-ab",
        items=[accept(a, "a", [12, 24, 113, 89]), accept(b, "b", [14, 24, 114, 88])],
    )


def _pool(client):
    response = client.post(
        BASE.replace("exports", "active"), json=dict(model_id="fixture-model", budget=2)
    )
    assert response.status_code == 200, response.text
    return response.json()["items"]


def test_selection_cancel_resume_replay_restore_and_source_integrity(inspection):
    root = inspection
    predictions = root.parent / "predictions"
    before = hashes(root), hashes(predictions)
    endpoint = url + "/selection"
    with _reopen(root) as client:
        initial = client.get(cleanset).json()
        a, b = sorted(initial["images"], key=lambda row: row["relative"])
        assert [i["id"] for i in _pool(client)] == [b["id"]]
        original = _save_s1(client)
        assert original["format"] == "lv.selection.v1"
        assert original["coordinates"] == "original-pixel-xyxy-half-open"
        assert original["classes"] == ["dog", "cat"]
        assert original["parent"] is None and original["number"] == 1
        assert str(root.parent) not in json.dumps(original)
        first_items = _items(original)
        assert set(first_items) == {a["relative"], b["relative"]}
        left, right = first_items[a["relative"]], first_items[b["relative"]]
        assert left["route"] == "revise" and right["route"] == "unlabelled"
        assert left["item_id"] != right["item_id"] and left["sha256"] != right["sha256"]
        assert not right["objects"] and len(left["objects"]) == 2
        for item in (left, right):
            assert item["sha256"] == before[0][item["relative"]]
            assert (item["width"], item["height"], item["orientation"]) == (640, 480, 1)
        accepted = _decisions(root, original)
        cancelled = deepcopy(accepted)
        cancelled["items"][1].update(status="cancelled", box=None, reason="stopped")
        response = client.post(endpoint, json=cancelled)
        assert response.status_code == 200, response.text
        assert response.json()["number"] == 1 and not response.json()["applied"]
        assert client.get(cleanset).json()["images"] == initial["images"]
    with _reopen(root) as client:
        waiting = _selection(client, 1)
        assert waiting["revision"] == original["revision"]
        assert _items(waiting) == first_items and waiting["batches"]
        (attempt,) = waiting["batches"]
        states = {row["item_id"]: row["status"] for row in attempt["items"]}
        assert states == {left["item_id"]: "accepted", right["item_id"]: "cancelled"}
        assert client.post(endpoint, json=accepted).status_code == 409
        accepted["items"][1]["attempt_id"] = "b2"
        override = deepcopy(accepted)
        override["items"][0].update(attempt_id="a2", reason="silently changed")
        assert client.post(endpoint, json=override).status_code == 409
        assert _selection(client, 1) == waiting
        saved = client.post(endpoint, json=accepted)
        assert saved.status_code == 200, saved.text
        assert saved.json()["applied"] and saved.json()["number"] == 2
        second = _selection(client, 2)
        assert second["parent"] == original["revision"] != second["revision"]
        assert str(root.parent) not in json.dumps(second)
        (receipt,) = second["batches"]
        assert receipt["task_id"] == "task-ab" and receipt["receipt"] == saved.json()
        decisions = {item["item_id"]: item for item in receipt["items"]}
        for submitted in accepted["items"]:
            actual = decisions[submitted["item_id"]]
            assert {key: actual[key] for key in submitted} == submitted
        a2, b2 = (_items(second)[i["relative"]] for i in (a, b))
        assert a2["item_id"] == left["item_id"] and b2["item_id"] == right["item_id"]
        unchanged = next(obj for obj in left["objects"] if obj["class_id"] == 1)
        assert unchanged in a2["objects"] and len(a2["objects"]) == 2
        assert len(b2["objects"]) == 1 and b2["route"] == "revise"
        mapping = {row["item_id"]: row for row in saved.json()["mapping"]}
        assert len(mapping) == len(saved.json()["mapping"]) == 2
        for source, row, decision in zip((left, right), (a2, b2), accepted["items"], strict=True):
            updated = next(obj for obj in row["objects"] if obj["class_id"] == 0)
            assert updated["xyxy"] == pytest.approx(decision["box"]["xyxy"])
            assert mapping[source["item_id"]] == dict(
                item_id=source["item_id"],
                attempt_id=decision["attempt_id"],
                from_route=source["route"],
                to_route="revise",
                from_object=decision["target_id"],
                to_object=updated["object_id"],
            )
        assert {frozenset(change["kinds"]) for change in client.get(url + "/1/2").json()["changes"]} == {
            frozenset(["geometry"]), frozenset(["box_added"])
        }
    with _reopen(root) as client:
        replay = dict(accepted, items=accepted["items"][::-1])
        repeat = client.post(endpoint, json=replay)
        assert repeat.status_code == 200 and repeat.json() == saved.json()
        assert _selection(client, 2) == second
        assert len(client.get(url).json()["versions"]) == 2
        assert _pool(client) == []
        restore = client.post(url + "/1/restore", json=dict(token=client.get(url).json()["token"]))
        assert restore.status_code == 200, restore.text
        assert len(restore.json()["versions"]) == 3
    with _reopen(root) as client:
        restored = _selection(client, 3)
        assert restored["parent"] == second["revision"]
        assert restored["restored_from"] == original["revision"]
        assert restored["revision"] not in {original["revision"], second["revision"]}
        assert _items(restored) == first_items and _selection(client, 2) == second
        assert client.get(url + "/1/3").json()["changes"] == []
        assert client.post(endpoint, json=accepted).json() == saved.json()
        assert len(client.get(url).json()["versions"]) == 3
        assert [i["id"] for i in _pool(client)] == [b["id"]]
    assert (hashes(root), hashes(predictions)) == before


def test_same_named_yolo_images_and_label_files_remain_paired(inspection):
    before = hashes(inspection)
    with _reopen(inspection) as client:
        view = client.get(cleanset).json()
        assert not view["blockers"]
        assert len({row["output"] for row in view["images"]}) == 2
        response = client.post(
            cleanset + "/download", json=dict(version=view["version"], format="yolo")
        )
        assert response.status_code == 200
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            assert len(set(archive.namelist())) == len(archive.namelist())
            for row in view["images"]:
                output = row["output"]
                assert archive.read(output) == (inspection / row["relative"]).read_bytes()
                label = archive.read(f"labels/train/{Path(output).stem}.txt")
                assert [list(map(float, s.split())) for s in label.splitlines()] == row["before"]
    assert hashes(inspection) == before


def test_selection_rejects_mismatched_or_invalid_batch_without_partial_writes(inspection):
    root = inspection
    before = hashes(root)
    with _reopen(root) as client:
        first = _save_s1(client)
        proposal = _decisions(root, first)
        initial = client.get(cleanset).json()
        for changed in (
            dict(sha256=proposal["items"][0]["sha256"]),
            dict(item_id=proposal["items"][0]["item_id"]),
            dict(target_id=proposal["items"][0]["target_id"]),
            dict(box=None),
            dict(reason="/private/credentials"),
            dict(grant_id="private-grant"),
            dict(box=dict(class_id=0, xyxy=[1, 2, 641, 480])),
            dict(box=dict(class_id=2, xyxy=[1, 2, 100, 100])),
        ):
            invalid = deepcopy(proposal)
            invalid["items"][1].update(changed)
            result = client.post(url + "/selection", json=invalid)
            assert result.status_code in (409, 422), result.text
        for changed in (
            dict(format="lv.review.v999"),
            dict(revision="0" * 64),
            dict(dataset_id="0" * 64),
        ):
            result = client.post(url + "/selection", json=dict(proposal, **changed))
            assert result.status_code in (409, 422), result.text
        assert _selection(client, 1) == first
        assert client.get(cleanset).json() == initial
        assert len(client.get(url).json()["versions"]) == 1
    assert hashes(root) == before


def test_selection_rechecks_files_before_applying(inspection):
    with _reopen(inspection) as client:
        first = _save_s1(client)
        proposal = _decisions(inspection, first)
        for relative, unexpected in (
            ("images/train/line-b/001.png", (inspection / "images/train/line-a/001.png").read_bytes()),
            ("classes.txt", b"cat\ndog\n"),
            ("labels/train/line-a/001.txt", b"1 .75 .50 .20 .40\n"),
        ):
            path = inspection / relative
            original = path.read_bytes()
            path.write_bytes(unexpected)
            before = hashes(inspection)
            result = client.post(url + "/selection", json=proposal)
            assert result.status_code == 409, result.text
            assert hashes(inspection) == before
            path.write_bytes(original)
        assert len(client.get(url).json()["versions"]) == 1
        assert _selection(client, 1) == first


def test_selection_rolls_back_failed_version_write_and_retries(inspection):
    db_path = inspection.parent / "cache/review.db"
    before = hashes(inspection)
    with _reopen(inspection) as client:
        first = _save_s1(client)
        proposal = _decisions(inspection, first)
        initial = client.get(cleanset).json()
        with closing(sqlite3.connect(db_path)) as db, db:
            db.execute(
                """CREATE TRIGGER fail_s2 BEFORE INSERT ON cleanlab_versions
                   BEGIN SELECT RAISE(ABORT, 'simulated failed version write'); END"""
            )
        failed = client.post(url + "/selection", json=proposal)
        assert failed.status_code == 503
        with closing(sqlite3.connect(db_path)) as db, db:
            db.execute("DROP TRIGGER fail_s2")
    with _reopen(inspection) as client:
        assert _selection(client, 1) == first
        assert client.get(cleanset).json() == initial
        assert len(client.get(url).json()["versions"]) == 1
        result = client.post(url + "/selection", json=proposal)
        assert result.status_code == 200 and result.json()["number"] == 2
    assert hashes(inspection) == before


def test_selection_keeps_identical_content_records_separate(inspection):
    source = inspection / "images/train/line-b/001.png"
    twin = source.with_name("twin.png")
    twin.write_bytes(source.read_bytes())
    before = hashes(inspection)
    with _reopen(inspection) as client:
        assert len(_pool(client)) == 1
        first = _save_s1(client)
        copies = [r for r in first["items"] if r["route"] == "unlabelled"]
        assert len(copies) == 2
        assert copies[0]["sha256"] == copies[1]["sha256"]
        assert copies[0]["item_id"] != copies[1]["item_id"]
        result = client.post(url + "/selection", json=_decisions(inspection, first))
        assert result.status_code == 200, result.text
        second = _items(_selection(client, 2))
        assert not second["images/train/line-b/twin.png"]["objects"]
        assert len(second["images/train/line-b/001.png"]["objects"]) == 1
        assert _pool(client) == []
    assert hashes(inspection) == before


def test_selection_cannot_train_on_held_or_confirmed_background(inspection):
    root = inspection
    held = root / "images/test/holdout.png"
    held.parent.mkdir()
    Image.new("RGB", (640, 480), "yellow").save(held)
    (root / "images/train/duplicate.png").write_bytes(held.read_bytes())
    Image.new("RGB", (640, 480), "pink").save(root / "images/train/clear.png")
    (root / "labels/train/clear.txt").write_text("")
    with (root / "data.yaml").open("a") as config:
        config.write("test: images/test\n")
    before = hashes(root)
    with _reopen(root) as client:
        assert len(_pool(client)) == 1
        first = _save_s1(client)
        by_path = _items(first)
        for relative, route in (
            ("images/test/holdout.png", "held"),
            ("images/train/duplicate.png", "held"),
            ("images/train/clear.png", "background"),
        ):
            item = by_path[relative]
            assert item["route"] == route
            attempt = _decisions(root, first)
            attempt["items"][1].update(item_id=item["item_id"], sha256=item["sha256"])
            response = client.post(url + "/selection", json=attempt)
            assert response.status_code == 422, response.text
        assert _selection(client, 1) == first
        assert len(client.get(url).json()["versions"]) == 1
    assert hashes(root) == before


def test_selection_concurrent_replay_returns_one_receipt(inspection):
    root = inspection
    before = hashes(root)
    endpoint = url + "/selection"
    with _reopen(root) as one, _reopen(root) as two:
        first = _save_s1(one)
        proposal = _decisions(root, first)
        barrier = Barrier(2)

        def submit(client):
            barrier.wait(timeout=10)
            response = client.post(endpoint, json=proposal)
            assert response.status_code == 200, response.text
            return response.json()

        with ThreadPoolExecutor(max_workers=2) as workers:
            receipt, repeated = workers.map(submit, (one, two))
        assert receipt == repeated and receipt["number"] == 2
        assert len(_selection(one, 2)["batches"]) == 1
        assert len(two.get(url).json()["versions"]) == 2
    assert hashes(root) == before


def test_selection_replay_preserves_next_active_round(inspection):
    root = inspection
    Image.new("RGB", (640, 480), "orange").save(root / "images/train/next.png")
    endpoint = url + "/selection"
    active = BASE.replace("exports", "active")
    with _reopen(root) as client:
        first = _save_s1(client)
        proposal = _decisions(root, first)
        receipt = client.post(endpoint, json=proposal).json()
        assert receipt["number"] == 2
        settings = dict(model_id="fixture-model", budget=2)
        current = client.post(active, json=settings).json()
        (pending,) = current["items"]
        assert pending["filename"] == "next.png"
        prior = client.get(url).json()
        assert client.post(endpoint, json=proposal).json() == receipt
        assert client.get(url).json() == prior
        cancel = f"{active}/{current['token']}/{pending['id']}/cancel"
        assert client.post(cancel).status_code == 200


def test_selection_relink_by_rescanning_and_matching_revision(inspection):
    before = hashes(inspection)
    with _reopen(inspection) as client:
        first = _save_s1(client)
        decisions = _decisions(inspection, first)
    moved = inspection.rename(inspection.with_name("relocated"))
    with _reopen(moved) as client:
        # Explicit local relink: scan and save the same checkpoint at the new
        # location. No access to the old path or remembered folder grant.
        assert _save_s1(client) == first
        saved = client.post(url + "/selection", json=decisions)
        assert saved.status_code == 200 and saved.json()["number"] == 2
    with _reopen(moved) as client:
        assert _selection(client, 2)["parent"] == first["revision"]
    assert hashes(moved) == before


def _multi_object_batch(root, first):
    batch = _decisions(root, first)
    left, right = first["items"]
    a1, b1 = batch["items"]
    assert left["item_id"] == a1["item_id"] and right["item_id"] == b1["item_id"]
    a2 = dict(
        a1,
        attempt_id="a2",
        target_id=left["objects"][1]["object_id"],
        box=dict(class_id=1, xyxy=[420, 120, 536, 312]),
    )
    b1.update(addition_id="new-1")
    b2 = dict(
        b1,
        attempt_id="b2",
        addition_id="new-2",
        box=dict(class_id=1, xyxy=[140, 150, 213, 238]),
    )
    return dict(batch, items=[b2, a2, b1, a1])


def test_selection_multi_object_pending_resume_replay_and_followup(inspection):
    before = hashes(inspection)
    endpoint = url + "/selection"
    with _reopen(inspection) as client:
        first = _save_s1(client)
        accepted = _multi_object_batch(inspection, first)
        waiting = deepcopy(accepted)
        waiting["items"][0].update(status="cancelled", attempt_id="cancel-b2", box=None)
        checkpoint = client.post(endpoint, json=waiting)
        assert checkpoint.status_code == 200, checkpoint.text
        assert not checkpoint.json()["applied"]
        assert _selection(client, 1)["items"] == first["items"]
        assert len(client.get(url).json()["versions"]) == 1
    with _reopen(inspection) as client:
        for index, change in [
            (0, dict(addition_id="different")),
            (1, dict(attempt_id="rewrite")),
            (2, dict(box=dict(class_id=0, xyxy=[21, 22, 40, 61]))),
        ]:
            conflict = deepcopy(accepted)
            conflict["items"][index].update(change)
            assert client.post(endpoint, json=conflict).status_code == 409
        saved = client.post(endpoint, json=accepted)
        assert saved.status_code == 200, saved.text
        receipt = saved.json()
        assert receipt["applied"] and receipt["number"] == 2
        second = _selection(client, 2)
        assert second["parent"] == first["revision"]
        a, b = second["items"]
        assert len(a["objects"]) == len(b["objects"]) == 2
        mapping = {m["attempt_id"]: m for m in receipt["mapping"]}
        assert set(mapping) == {"a1", "a2", "b1", "b2"}
        for decision in accepted["items"]:
            attempt = decision["attempt_id"]
            obj = (a if attempt[0] == "a" else b)["objects"][int(attempt[1]) - 1]
            assert obj["xyxy"] == pytest.approx(decision["box"]["xyxy"])
            assert obj["class_id"] == decision["box"]["class_id"]
            assert mapping[attempt]["from_object"] == decision["target_id"]
            assert mapping[attempt]["to_object"] == obj["object_id"]
        assert _pool(client) == []
    with _reopen(inspection) as client:
        reordered = dict(accepted, items=accepted["items"][::-1])
        assert client.post(endpoint, json=reordered).json() == receipt
        assert _selection(client, 2) == second
        # Correct the second object on both images, including the previous addition.
        changes = []
        for image, item in zip("ab", second["items"], strict=True):
            original = next(d for d in accepted["items"] if d["attempt_id"] == image + "2")
            change = dict(
                original,
                target_id=item["objects"][1]["object_id"],
                attempt_id=image + "3",
                box=dict(class_id=0, xyxy=[225, 225, 410, 415]),
            )
            change.pop("addition_id", None)
            changes.append(change)
        batch = dict(accepted, items=changes, revision=second["revision"], task_id="round-2")
        result = client.post(endpoint, json=batch)
        assert result.status_code == 200, result.text
        assert result.json()["number"] == 3
        third = _selection(client, 3)
        assert third["parent"] == second["revision"]
        for previous, current in zip(second["items"], third["items"], strict=True):
            assert len(current["objects"]) == 2
            assert current["objects"][0] == previous["objects"][0]
            assert current["objects"][1]["xyxy"] == pytest.approx([225, 225, 410, 415])
        assert client.post(endpoint, json=accepted).json() == receipt
        assert client.post(endpoint, json=batch).json() == result.json()
        assert len(client.get(url).json()["versions"]) == 3
        assert _selection(client, 2)["items"] == second["items"]
    assert hashes(inspection) == before


def test_selection_duplicate_assignments_are_atomic_and_v1_digest_is_stable(inspection):
    from cleanlab_selection import Batch

    with _reopen(inspection) as client:
        first = _save_s1(client)
        original = _decisions(inspection, first)
        encoded = Batch.model_validate(original).model_dump(mode="json")
        assert all("addition_id" not in row for row in encoded["items"])
        accepted = _multi_object_batch(inspection, first)
        b2, a2, b1, a1 = accepted["items"]
        for row, extra in [
            (a2, dict(target_id=a1["target_id"])),
            (a2, dict(attempt_id=a1["attempt_id"])),
            (a2, dict(addition_id="invalid")),
            (a2, dict(target_id=None)),
            (b2, dict(addition_id=b1["addition_id"])),
            (b2, dict(addition_id=None)),
            (b2, dict(box=b1["box"])),
        ]:
            proposal = dict(accepted, items=[dict(d, **extra) if d is row else d for d in accepted["items"]])
            assert client.post(url + "/selection", json=proposal).status_code in {409, 422}
        assert _selection(client, 1) == first
        assert len(client.get(url).json()["versions"]) == 1


def test_selection_old_attempts_locked_after_multiple_retries_and_index_rebuild(inspection):
    root = inspection
    with _reopen(root) as client:
        first = _save_s1(client)
        batch = _multi_object_batch(root, first)
        endpoint = url + "/selection"
        for attempt in ["start", "retry"]:
            waiting = deepcopy(batch)
            waiting["items"][0].update(status="cancelled", attempt_id=attempt, box=None)
            saved = client.post(endpoint, json=waiting)
            assert saved.status_code == 200, saved.text
            assert not saved.json()["applied"]
    with _reopen(root) as client:
        stale = deepcopy(batch)
        stale["items"][0]["attempt_id"] = "start"
        assert client.post(endpoint, json=stale).status_code == 409
        # Simulate a database written before indexing was introduced.
        with closing(sqlite3.connect(root.parent / "cache/review.db")) as db, db:
            db.execute("DROP TABLE cleanlab_selection_attempts")
        assert client.post(endpoint, json=stale).status_code == 409
        waiting["items"][0]["attempt_id"] = "retry-again"
        assert client.post(endpoint, json=waiting).status_code == 200
        assert client.post(endpoint, json=stale).status_code == 409
        result = client.post(endpoint, json=batch)
        assert result.status_code == 200 and result.json()["number"] == 2
        assert len(_selection(client, 1)["batches"]) == 4


def test_selection_500_objects_have_distinct_receipts_and_reordered_replay(inspection):
    before = hashes(inspection)
    endpoint = url + "/selection"
    with _reopen(inspection) as client:
        first = _save_s1(client)
        batch = _decisions(inspection, first)
        template = batch["items"][1]
        objects = []
        for i in range(501):
            x, y = 20 * (i % 25), 20 * (i // 25)
            objects.append(
                dict(
                    template,
                    attempt_id=f"attempt-{i}",
                    addition_id=f"append-{i:03}",
                    box=dict(class_id=i % 2, xyxy=[x, y, x + 12, y + 10]),
                )
            )
        assert client.post(endpoint, json=dict(batch, items=objects)).status_code == 422
        assert _selection(client, 1) == first
        batch["items"] = objects[:500]
        saved = client.post(endpoint, json=batch)
        assert saved.status_code == 200, saved.text
        receipt = saved.json()
        assert receipt["applied"] and receipt["number"] == 2
        second = _selection(client, 2)
        left, right = second["items"]
        assert left == first["items"][0]
        assert len(right["objects"]) == len(receipt["mapping"]) == 500
        mapping = {row["attempt_id"]: row["to_object"] for row in receipt["mapping"]}
        assert len(set(mapping.values())) == 500
        for obj, decision in zip(right["objects"], batch["items"], strict=True):
            assert obj["object_id"] == mapping[decision["attempt_id"]]
            assert obj["xyxy"] == pytest.approx(decision["box"]["xyxy"])
    with _reopen(inspection) as client:
        batch["items"].reverse()
        assert client.post(endpoint, json=batch).json() == receipt
        assert _selection(client, 2) == second
        assert len(client.get(url).json()["versions"]) == 2
    assert hashes(inspection) == before
