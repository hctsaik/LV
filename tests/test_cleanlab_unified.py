"""S9. Format round trips and explicit review protection."""

import io
import zipfile
import json

import pytest
from fastapi.testclient import TestClient
from test_cleanlab_export import dataset, prepare, analyze, decide, hashes, BASE
from cleanlab_unified import merge_boxes


def test_box_identity_and_conflicts():
    a = [0, 0.2, 0.3, 0.2, 0.25]
    b = [1, 0.6, 0.6, 0.1, 0.2]
    move = [0, 0.21, 0.3, 0.2, 0.25]
    add = [2, 0.8, 0.8, 0.2, 0.2]
    assert merge_boxes([a, b], [add, move], {0: 1}) == [add, [1, *move[1:]]]
    assert merge_boxes([a, b], [b, a], {0: None}) == [b]
    for bad in ([b], [[2, *move[1:]], b], [a, a, b]):
        with pytest.raises(ValueError):
            merge_boxes([a, b], bad, {0: 1})


@pytest.mark.parametrize("fmt", ["yolo", "coco", "voc", "labelme"])
def test_unified_roundtrip_and_stale_preview(dataset, fmt):
    initial = hashes(dataset)
    app = prepare(dataset)
    decide(app, {("train/a", 0): ("relabel", "cat"), ("train/a", 1): ("exclude", None)})
    route = BASE.replace("/exports", "/cleanset")
    with TestClient(app) as c:
        r = c.get(route)
        assert r.status_code == 200, r.text
        view = r.json()
        assert not view["blockers"]
        rows = {row["relative"]: row for row in view["images"]}
        assert rows["images/train/a.png"]["after"][0][0] == 1
        for name, change in [
            ("images/val/a.png", dict(excluded=True)),
            ("images/train/b.png", dict(split="val")),
        ]:
            prev = view["version"]
            response = c.put(route + "/" + rows[name]["id"], json=dict(version=prev, **change))
            assert response.status_code == 200, response.text
            view = response.json()
            assert c.post(route + "/download", json=dict(version=prev, format=fmt)).status_code == 409
        assert view["counts"]["images"] == 4 and view["counts"]["boxes"] == 3
        r = c.post(route + "/download", json=dict(version=view["version"], format=fmt))
        assert r.status_code == 200, r.text[:200] if r.status_code != 200 else ""
        target = dataset.parent / ("result-" + fmt)
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            z.extractall(target)
            assert z.testzip() is None
            manifest = json.loads(z.read("cleanlab-manifest.json"))
            assert manifest["version"] == view["version"]
        rerun = analyze(target)
        assert sorted((r["filename"], r["label"], r["split"]) for r in rerun["records"]) == [
            ("a.png", "cat", "train"),
            ("b.png", "cat", "val"),
            ("c.png", "bird", "test"),
        ]
        assert len(rerun["_cleanlab_inventory"]["images"]) == 4
        assert next(r for r in rerun["records"] if r["filename"] == "a.png")["bbox"] == pytest.approx(
            [0.25, 0.5, 0.2, 0.4], abs=0.011
        )
        next_app = prepare(target)
        with TestClient(next_app) as new_client:
            next_view = new_client.get(route).json()
            assert next_view["blockers"] == [] and next_view["counts"]["boxes"] == 3
        (dataset / "labels/train/b.txt").write_text("")
        assert c.post(route + "/download", json=dict(version=view["version"], format=fmt)).status_code == 409
        (dataset / "labels/train/b.txt").write_text("1 0.250 0.50 0.2 0.4")
        assert hashes(dataset) == initial
