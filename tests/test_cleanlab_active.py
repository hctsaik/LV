import json
import shutil
from PIL import Image
from fastapi.testclient import TestClient
from test_cleanlab_export import BASE, analyze, hashes
from e2e.cleanlab_model_fixtures import fixture_objects, pattern_vector
from react_web_shell import create_app
from cleanlab_review_store import CleanLabReviewStore

route = BASE.replace("exports", "active")


def _active_app(root, db):
    app = create_app(
        model_catalog=lambda: ["fixture-model"], object_model_loader=lambda *a, **kw: pattern_vector
    )
    app.state.runs["export"] = analyze(root)
    app.state.current_run_id = "export"
    app.state.cleanlab_review_store = CleanLabReviewStore(db)
    return app


def test_pool_handoff_retrain(tmp_path, monkeypatch):
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("CIM_LOG_DIR", str(tmp_path / "logs"))
    root = tmp_path / "data"
    fixture_objects(root)
    pred = tmp_path / "pred"
    pred.mkdir()
    images = root / "images/train"
    for i, name in enumerate(["high", "low", "none", "background", "held"]):
        Image.new("RGB", (90, 90), (10, 10, i * 50)).save(images / (name + ".png"))
    (root / "labels/train/background.txt").write_text("")
    (root / "images/test").mkdir()
    shutil.copyfile(images / "held.png", root / "images/test/held-copy.png")
    shutil.copyfile(images / "none.png", images / "duplicate.png")
    (pred / "high.txt").write_text("1 .5 .5 .2 .2 .95\n0 .2 .2 .1 .1 .88")
    (pred / "low.txt").write_text("2 .3 .3 .2 .2 .51")
    before = hashes(root)

    def create():
        return _active_app(root, tmp_path / "cache/store.db")

    def run(c, **kw):
        r = c.post(route, json=dict(model_id="fixture-model", **kw))
        assert r.status_code == 200, r.text
        return r.json()

    with TestClient(create()) as c:
        pool = run(c, budget=100)
        assert len(pool["items"]) == 3 and all(i["score"] is None for i in pool["items"])
        p = dict(prediction_folder=str(pred))
        small = run(c, budget=1, strategy="rare", **p)
        assert [i["filename"] for i in small["items"]] == ["low.png"]
        data = run(c, threshold=0.8, **p)
        high = next(i for i in data["items"] if i["filename"] == "high.png")
        assert len(high["seeds"]) == 2
        path = route + "/" + data["token"] + "/" + high["id"]
        assert c.post(path + "/confirm").status_code == 409
        hid = c.post(path + "/send").json()["handoff_id"]
        assert c.post(path + "/send").json()["handoff_id"] == hid
        (seed,) = list((tmp_path / "logs/lv_labeling_handoff" / hid / "images").glob("*.json"))
        saved = json.loads(seed.read_text())
        assert len(saved["shapes"]) == 2
        saved["shapes"] = saved["shapes"][:1]
        saved["shapes"][0]["label"] = "A"
        seed.write_text(json.dumps(saved))
        assert c.post(path + "/read").json()["boxes"][0][0] == 0

        def view():
            return next(
                i
                for i in c.get(route.replace("active", "cleanset")).json()["images"]
                if i["id"] == high["id"]
            )

        assert not view()["after"]
        assert c.post(path + "/confirm").status_code == 200
        assert len(view()["after"]) == 1 and view()["after"][0][0] == 0
        assert c.post(path + "/confirm").status_code == 409
    with TestClient(create()) as c:
        second = run(c, retrain=True)
        assert second["completed"] == 1 and len(second["items"]) == 2
        assert second["training"]["incorporated"] == 1 and second["training"]["after"] is not None
        assert all(i["filename"] != "high.png" for i in second["items"])
        assert all(i["score"] is not None for i in second["items"])
        item = second["items"][0]
        url = route + "/" + second["token"] + "/" + item["id"]
        assert c.post(url + "/cancel").status_code == 200
        assert c.post(url + "/send").status_code == 409
    assert hashes(root) == before


def test_background_empty_pool_and_threshold(tmp_path, monkeypatch):
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    root = tmp_path / "data"
    fixture_objects(root)
    pred = tmp_path / "pred"
    pred.mkdir()
    Image.new("RGB", (100, 100), "red").save(root / "images/train/new.png")
    (pred / "new.txt").write_text("0 .5 .5 .8 .8 .79")

    def pool():
        app = create_app(
            model_catalog=lambda: ["fixture-model"], object_model_loader=lambda *a, **kw: pattern_vector
        )
        app.state.runs["export"] = analyze(root)
        app.state.current_run_id = "export"
        return app

    with TestClient(pool()) as c:
        settings = dict(model_id="fixture-model", prediction_folder=str(pred))
        a = c.post(route, json=settings).json()
        assert not a["items"][0]["seeds"]
        b = c.post(route, json=dict(**settings, threshold=0.75)).json()
        assert len(b["items"][0]["seeds"]) == 1
        assert c.post(route + "/" + a["token"] + "/" + a["items"][0]["id"] + "/send").status_code == 409
    (root / "labels/train/new.txt").write_text("")
    with TestClient(pool()) as c:
        assert c.post(route, json=settings).json()["items"] == []


def test_f10_six_missing_budget_two_prelabels_are_candidates(tmp_path, monkeypatch):
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("CIM_LOG_DIR", str(tmp_path / "logs"))
    root, db, pred = tmp_path / "data", tmp_path / "cache/review.db", tmp_path / "pred"
    fixture_objects(root)
    pred.mkdir()
    for i in range(7):
        Image.new("RGB", (96, 96), (10, i * 32, 20)).save(root / f"images/train/new-{i}.png")
    (root / "labels/train/new-6.txt").write_bytes(b"")
    for i, confidence in ((0, 0.51), (1, 0.95), (6, 0.4)):
        (pred / f"new-{i}.txt").write_text(f"1 .5 .5 .25 .25 {confidence}\n")
    original = hashes(root), hashes(pred)
    settings = dict(
        model_id="fixture-model", prediction_folder=str(pred),
        threshold=0.8, budget=2, strategy="uncertain",
    )
    cleanset = route.replace("active", "cleanset")
    with TestClient(_active_app(root, db)) as client:
        result = client.post(route, json=settings)
        assert result.status_code == 200, result.text
        first = result.json()
        assert first["available"] == 6 and first["completed"] == 0
        low, high = first["items"]
        assert (low["filename"], low["score"], low["seeds"]) == ("new-0.png", 0.51, [])
        assert (high["filename"], high["score"]) == ("new-1.png", 0.95)
        assert high["seeds"] == [[1, 0.5, 0.5, 0.25, 0.25, 0.95]]
        paths = [f"{route}/{first['token']}/{row['id']}" for row in (low, high)]
        for path, count in zip(paths, (0, 1), strict=True):
            hid = client.post(path + "/send").json()["handoff_id"]
            (seed,) = (tmp_path / "logs/lv_labeling_handoff" / hid / "images").glob("*.json")
            doc = json.loads(seed.read_text())
            assert len(doc["shapes"]) == count
            assert client.post(path + "/read").status_code == 409
        assert doc["shapes"][0]["description"] == "CleanLab · unconfirmed prediction"
        assert client.post(paths[0] + "/cancel").json() == {"cancelled": True}
        assert client.post(paths[0] + "/send").status_code == 409
        doc["shapes"][0]["label"] = "A"
        seed.write_text(json.dumps(doc))
        assert client.post(paths[1] + "/read").json()["boxes"] == [[0, 0.5, 0.5, 0.25, 0.25]]
        pending = {row["id"]: row for row in client.get(cleanset).json()["images"]}
        assert not pending[low["id"]]["after"] and not pending[high["id"]]["after"]
        assert client.post(paths[1] + "/confirm").json() == {"confirmed": True}
        assert client.post(paths[1] + "/confirm").status_code == 409
    with TestClient(_active_app(root, db)) as client:
        second = client.post(route, json=dict(settings, budget=10, retrain=True)).json()
        assert [r["number"] for r in second["history"]] == [1, 2]
        assert second["completed"] == 1 and second["available"] == 5
        assert second["training"]["incorporated"] == 1
        assert {r["filename"] for r in second["items"]} == {
            f"new-{i}.png" for i in (0, 2, 3, 4, 5)
        }
    assert original == (hashes(root), hashes(pred))


def test_f10_same_content_accepted_elsewhere_invalidates_pending_copy(tmp_path, monkeypatch):
    from cleanlab_unified import patch

    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("CIM_LOG_DIR", str(tmp_path / "logs"))
    root, db = tmp_path / "data", tmp_path / "cache/review.db"
    fixture_objects(root)
    train = root / "images/train"
    Image.new("RGB", (96, 96), "navy").save(train / "sample.png")
    shutil.copyfile(train / "sample.png", train / "twin.png")
    for split in ("val", "test"):
        (root / "images" / split).mkdir()
        path = train / f"copy-{split}.png"
        Image.new("RGB", (96, 96), "yellow" if split == "val" else "red").save(path)
        shutil.copyfile(path, root / "images" / split / "held.png")
    original = hashes(root)
    settings = dict(model_id="fixture-model", budget=10)
    cleanset = route.replace("active", "cleanset")
    app = _active_app(root, db)
    with TestClient(app) as client:
        first = client.post(route, json=settings).json()
        (item,) = first["items"]
        assert item["filename"] == "sample.png" and first["available"] == 1
        view = client.get(cleanset).json()
        twins = [r for r in view["images"] if r["relative"].endswith(("/sample.png", "/twin.png"))]
        assert len(twins) == 2 and twins[0]["id"] != twins[1]["id"] and twins[0]["sha"] == twins[1]["sha"]
        other = next(row for row in twins if row["id"] != item["id"])
        path = f"{route}/{first['token']}/{item['id']}"
        hid = client.post(path + "/send").json()["handoff_id"]
        (seed,) = (tmp_path / "logs/lv_labeling_handoff" / hid / "images").glob("*.json")
        doc = json.loads(seed.read_text())
        doc["shapes"] = [dict(label="A", shape_type="rectangle", points=[[3, 3], [50, 50]])]
        seed.write_text(json.dumps(doc))
        assert client.post(path + "/read").status_code == 200
        # Simulate an approved decision persisted by another entry point (F15).
        patch(
            app.state.cleanlab_review_store, view["snapshot_id"], other["id"],
            dict(returned=[[1, 0.5, 0.5, 0.25, 0.25]], use_return=True, active_status="confirmed"),
            other["revision"],
        )
        assert client.post(path + "/send").status_code == 409
        assert client.post(path + "/read").status_code == 409
        assert client.post(path + "/confirm").status_code == 409
    with TestClient(_active_app(root, db)) as client:
        second = client.post(route, json=settings).json()
        assert second["items"] == [] and second["completed"] == 1
        rows = {r["id"]: r for r in client.get(cleanset).json()["images"]}
        assert not rows[item["id"]]["after"]
        assert rows[other["id"]]["after"] == [[1, 0.5, 0.5, 0.25, 0.25]]
    assert original == hashes(root)
