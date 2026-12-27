import json
import shutil

import pytest
from cleanlab_audit import geometry
from cleanlab_review_store import review_identity
from e2e.cleanlab_model_fixtures import analyze, fixture_objects, hashes
from fastapi.testclient import TestClient
from PIL import Image
from test_cleanlab_model_assisted import (
    BASE,
    MODEL,
    get_page,
    review_request,
    score,
    start,
    wait,
    worker,
)

URL = BASE + "/audit"


def test_geometry_thresholds_conflicts_and_suppression():
    a = (0, 0.4, 0.5, 0.3, 0.3)
    b = (1, 0.8, 0.5, 0.2, 0.2, 0.7)
    boxes = list(geometry([a, a], [b, b, (1, *a[1:], 0.8)], 0.7))
    assert [r["kind"] for r in boxes] == ["duplicate_box", "missing"]
    assert not list(geometry([], [b], 0.71))
    assert not list(geometry([a], [(*a, 0.9)], 0.7))
    for kind, box in [
        ("large", (0.4, 0.5, 0.15, 0.15)),
        ("small", (0.4, 0.5, 0.6, 0.6)),
        ("shift", (0.52, 0.5, 0.3, 0.3)),
    ]:
        assert next(geometry([a], [(0, *box, 0.9)], 0.7))["kind"] == kind


@pytest.fixture
def audit(tmp_path, monkeypatch):
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("CIM_LOG_DIR", str(tmp_path))
    root = tmp_path / "data"
    fixture_objects(root)
    for name in ("images", "labels"):
        (root / name / "val").mkdir()
    shutil.copyfile(root / "images/train/copy.png", root / "images/val/dupe.png")
    (root / "labels/val/dupe.txt").write_text("")
    Image.new("RGB", (80, 80), "green").save(root / "images/val/empty.png")
    (root / "labels/val/empty.txt").write_text("")
    pred = tmp_path / "pred"
    pred.mkdir()
    (pred / "empty.txt").write_text("0 0.5 0.5 0.8 0.8 0.75")
    (pred / "pair-00.txt").write_text("1 0.25 0.5 0.2 0.4 0.78")
    before = hashes(root)
    run, vectors = analyze([root], True)
    app, payload = worker((run, vectors, review_identity(run)))
    with TestClient(app) as client:
        yield client, app, pred, payload
    assert before == hashes(root)


def scan(client, pred):
    response = client.post(URL, json={"prediction_folder": str(pred)})
    assert response.status_code == 200, response.text
    data = response.json()
    assert str(pred.parent) not in response.text
    return data


def route(data, kind):
    return URL + "/" + data["token"] + "/" + next(i["id"] for i in data["issues"] if i["kind"] == kind)


def test_inventory_pairing_negative_images_and_stale_links(audit):
    client, app, pred, _ = audit
    data = scan(client, pred)
    assert data["counts"]["images"] == 15
    assert data["counts"]["missing"] == data["counts"]["large"] == 1
    assert data["counts"]["missing_file"] == 13
    assert data["counts"]["exact"] == 3
    assert any(r.get("leakage") and r["kind"] == "exact" for r in data["issues"])
    assert any(r["kind"] == "near" for r in data["issues"])
    assert client.get(route(data, "exact") + "/image?peer=true").headers["content-type"] == "image/jpeg"
    path = route(data, "missing")
    assert client.get(path + "/image").status_code == 200
    hid = client.post(path + "/send").json()["handoff_id"]
    (seed,) = (pred.parent / "lv_labeling_handoff" / hid / "images").glob("*.json")
    assert json.loads(seed.read_text())["shapes"][0]["score"] == 0.75
    assert client.post(path + "/return/" + hid).status_code == 409
    (pred / "empty.txt").write_text("0 0.5 0.5 0.8 0.8")
    assert client.get(path + "/image").status_code == client.post(path + "/send").status_code == 409
    assert client.post(URL, json={"prediction_folder": str(pred)}).status_code == 422
    (pred / "empty.txt").write_text("0 0.5 0.5 0.8 0.8 nan")
    assert client.post(URL, json={"prediction_folder": str(pred)}).status_code == 422
    (pred / "empty.txt").unlink()
    (pred / "empty.txt").symlink_to(pred.parent / "data/classes.txt")
    assert client.post(URL, json={"prediction_folder": str(pred)}).status_code == 403
    app.state.current_run_id = "another"
    assert client.get(URL + "/metrics").status_code == 409


def test_annotation_seed_return_and_source_binding(audit):
    client, _, pred, _ = audit
    data = scan(client, pred)
    path = route(data, "large")
    hid = client.post(path + "/send").json()["handoff_id"]
    handoff = pred.parent / "lv_labeling_handoff" / hid
    (ann,) = list((handoff / "images").glob("*.json"))
    doc = json.loads(ann.read_text())
    assert [s["label"] for s in doc["shapes"]] == ["B", "A"]
    assert doc["shapes"][0]["description"] == "CleanLab"
    endpoint = path + "/return/" + hid
    assert client.post(endpoint).status_code == 409
    assert (
        client.post("/api/v1/labeling/handoffs/" + hid + "/readback", json={"run_id": "local"}).status_code
        == 409
    )
    doc["shapes"][0]["points"] = [[16, 16], [144, 144]]
    ann.write_text(json.dumps(doc))
    returned = client.post(endpoint).json()
    assert returned["boxes"][0] == [1, 0.25, 0.5, 0.4, 0.8]
    assert returned["filename"] == "pair-00.txt" and len(returned["yolo"].splitlines()) == 2
    assert client.post(route(data, "missing") + "/return/" + hid).status_code == 409
    doc["shapes"][1]["label"] = "invalid"
    ann.write_text(json.dumps(doc))
    assert client.post(endpoint).status_code == 422
    assert client.post(path + "/send").json()["handoff_id"] == hid
    assert json.loads(ann.read_text()) == doc
    assert client.get("/api/v1/labeling/handoffs").json().get("items", []) == []


def test_rescore_and_ranking_coverage(tmp_path, monkeypatch):
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    root = tmp_path / "data"
    run, vectors = analyze(fixture_objects(root), True)
    app, payload = worker((run, vectors, review_identity(run)))
    with TestClient(app) as client:
        original = score(client, payload)
        page = get_page(client, original)
        for index, row in enumerate(page["candidates"]):
            req = review_request(
                page, row, "decision-" + str(index), "exclude" if index else "accept_suggestion"
            )
            assert client.put(BASE + "/reviews/" + row["record_id"], json=req).status_code == 200
        report = client.get(URL + "/metrics").json()
        assert report["totals"]["changed"] == report["totals"]["judged"] == report["totals"]["exclude"] == 1
        assert {r["method"] for r in report["rankings"]} == {"knn", "oof"}
        assert all(r["correct"] == r["judged"] == 1 for r in report["rankings"])
        result = wait(client, start(client, {**payload, "use_reviews": True}))
        assert result["corrected_count"] == result["excluded_by_reason"]["review_excluded"] == 1
        assert result["previous_count"] == 2 and result["raw_count"] == 0
        assert result["scored_count"] == 25 and result["candidate_count"] == 0
        assert result["ranking_id"] != original["ranking_id"]
        assert get_page(client, {"model_id": MODEL})["counts"]["exclude"] == 1
        assert score(client, payload) == original


def test_triage_survives_rescan_and_rejects_stale_edits(audit):
    client, _, pred, _ = audit
    data = scan(client, pred)
    endpoint = route(data, "exact") + "/decision"
    body = dict(revision=0, decision="skip_right")
    assert client.put(route(data, "missing") + "/decision", json=body).status_code == 422
    assert client.put(endpoint, json=body).json() == dict(revision=1, decision="skip_right")
    assert client.put(endpoint, json=body).status_code == 409
    fresh = scan(client, pred)
    assert client.put(endpoint, json=body).status_code == 409
    assert fresh["decisions"][endpoint.split("/")[-2]] == dict(revision=1, decision="skip_right")
    assert (
        client.put(
            route(fresh, "exact") + "/decision", json=dict(revision=1, decision="pending")
        ).status_code
        == 200
    )


@pytest.mark.parametrize("bbox,status", [
    ([0.699625, 0.503035, 0.60075, 0.971671], 200),
    ([0.699626, 0.503035, 0.60075, 0.971671], 422),
    ([0.429445, 0.590908, 0.843578, 0.818185], 200),
    ([0.429445, 0.590909, 0.843578, 0.818185], 422),
    ([0.125, 0.5, 0.250001, 0.8], 200),
    ([0.125, 0.5, 0.250002, 0.8], 422),
    ([0.5, 0.5, 1.000001, 0.8], 422),
])
def test_yolo_edge_box_review(tmp_path, monkeypatch, bbox, status):
    """Allow rounded COCO edges but reject oversized and truly out-of-bounds boxes."""
    from react_web_shell import create_app
    from test_cleanlab_review_store import _save, _seed_object_run

    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    app = create_app(model_catalog=lambda: [MODEL])
    run_id, _, _ = _seed_object_run(app, tmp_path / "data")
    app.state.runs[run_id]["records"][5]["bbox"] = bbox
    with TestClient(app) as client:
        page = client.get(f"/api/v1/runs/{run_id}/cleanlab/candidates", params={"model_id": MODEL}).json()
        row = next(item for item in page["candidates"] if item["index"] == 5)
        response, _ = _save(client, run_id, row, page, "keep_original")
        assert response.status_code == status, response.text
