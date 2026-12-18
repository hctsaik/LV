"""Model-assisted review acceptance. All model fits are real unless explicitly stubbed."""
import csv
import io
import json
import shutil
import time
import warnings
import zipfile
from collections import Counter
from threading import Event

import numpy as np
import pytest
from fastapi.testclient import TestClient

from react_web_shell import create_app

from cleanlab_review_store import review_identity
from e2e.cleanlab_model_fixtures import analyze, fixture_images, fixture_objects, hashes


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))


@pytest.fixture(params=[False, True], ids=["image", "object"])
def sample(request, tmp_path):
    objects = request.param
    root = tmp_path / "data"
    folders = (fixture_objects if objects else fixture_images)(root)
    before = hashes(root)
    run, vectors = analyze(folders, objects)
    yield run, vectors, review_identity(run)
    assert hashes(root) == before


def prepare(sample, scope="train_only"):
    from cleanlab_model_assisted import prepare_inputs
    return prepare_inputs(*sample, scope=scope)


def test_m02_training_scope_and_folds(sample):
    run, _, _ = sample
    inputs = prepare(sample)
    objects = run["unit"] == "object"
    assert len(run["records"]) == (26 if objects else 27)
    assert len(inputs.indices) == (26 if objects else 23)
    assert inputs.excluded == {"non_training": 0 if objects else 3, "cross_split_duplicate": 0 if objects else 1}
    assert len(set(inputs.groups)) == (12 if objects else 23)
    assert list(inputs.classes) == ["A", "B"]
    assert list(inputs.ids) == sorted(inputs.ids)
    assert np.allclose(np.linalg.norm(inputs.features, axis=1), 1)
    scored = []
    assert len(inputs.folds) == 3
    for train, held in inputs.folds:
        assert not set(inputs.groups[train]) & set(inputs.groups[held])
        assert set(inputs.labels[train]) == {"A", "B"}
        scored.extend(inputs.indices[held].tolist())
    assert Counter(scored) == Counter(inputs.indices.tolist())
    excluded_hashes = {s for s, row in zip(run["_source_sha256"], run["records"]) if row["split"] != "train"}
    assert not excluded_hashes.intersection(inputs.groups)


def test_m02_unsplit_requires_confirmation(tmp_path):
    from cleanlab_model_assisted import ModelInputError
    folders = fixture_images(tmp_path / "data")
    folder = tmp_path / "unsplit"
    shutil.copytree(folders[0], folder)
    run, vectors = analyze([folder])
    sample = (run, vectors, review_identity(run))
    with pytest.raises(ModelInputError, match="confirm"):
        prepare(sample)
    assert len(prepare(sample, "confirmed_unsplit").indices) == 24
    for split in ("test", " VAL ", "Testing", "valid", "validation", "other", "train"):
        run["records"][0]["split"] = split
        with pytest.raises(ModelInputError):
            prepare((run, vectors, review_identity(run)), "confirmed_unsplit")


@pytest.mark.parametrize("issue", ["one_class", "too_few", "single_image", "wrong_rows", "blank", "inf",
                                   "nan", "zero", "no_features", "bad_group", "missing_id", "fold", "detector_image"])
def test_m03_invalid_input(tmp_path, issue, monkeypatch):
    import cleanlab_model_assisted as model
    run, x = analyze(fixture_objects(tmp_path / "objects"), True)
    ids = review_identity(run)
    if issue == "one_class":
        for r in run["records"]:
            r["label"] = "A"
    elif issue in ("too_few", "single_image"):
        run["_source_sha256"] = [str(i % (2 if issue == "too_few" else 1)) * 64 for i in range(len(x))]
    elif issue == "blank":
        run["records"][0]["label"] = " "
    elif issue in ("nan", "inf", "zero"):
        x[0] = 0 if issue == "zero" else float(issue)
    elif issue == "wrong_rows":
        x = x[:-1]
    elif issue == "no_features":
        x = x[:, :0]
    elif issue == "bad_group":
        run["_source_sha256"][0] = ""
    elif issue == "missing_id":
        ids["record_ids"].popitem()
    elif issue == "detector_image":
        run["unit"] = "image"
    elif issue == "fold":
        monkeypatch.setattr(model.StratifiedGroupKFold, "split",
            lambda self, features, labels, groups: [(np.where(labels == "A")[0], np.where(labels == "B")[0])] * 3)
    with pytest.raises(model.ModelInputError) as failure:
        prepare((run, x, ids))
    assert str(failure.value).strip()


def test_m03_preflight_errors_do_not_launch_training(tmp_path):
    root = tmp_path / "data"
    fixture_objects(root)
    # Leave a single physical image with both labels.
    for folder in ("images/train", "labels/train"):
        for path in (root / folder).glob("*"):
            if path.stem != "pair-00":
                path.unlink()
    before = hashes(root)
    run, vectors = analyze([root], True)
    app, payload = worker((run, vectors, review_identity(run)))
    with TestClient(app) as client:
        for code in ("NEED_GROUPS", "INVALID_FEATURES"):
            if code == "INVALID_FEATURES":
                vectors[0] = np.nan
            result = client.post(JOBS, json=payload)
            assert result.status_code == 422, result.text
            assert result.json()["code"] == code and result.json()["message"]
            assert not app.state.cleanlab_model_jobs and not app.state.cleanlab_model_rankings
    assert hashes(root) == before


def test_m02_m04_real_fits_and_permutation(sample, monkeypatch):
    import cleanlab_model_assisted as model
    from sklearn.linear_model import LogisticRegression
    inputs = prepare(sample)
    observed, predicted = [], []
    original_fit = LogisticRegression.fit
    original_predict = LogisticRegression.predict_proba

    def fit(self, x, y, **kwargs):
        train = inputs.folds[len(observed)][0]
        np.testing.assert_array_equal(inputs.features[train], x)
        np.testing.assert_array_equal(inputs.labels[train], y)
        observed.append(inputs.indices[train])
        return original_fit(self, x, y, **kwargs)

    def predict(self, x):
        held = inputs.folds[len(predicted)][1]
        np.testing.assert_array_equal(inputs.features[held], x)
        proba = original_predict(self, x)
        predicted.append((held, proba, list(self.classes_)))
        return proba

    with monkeypatch.context() as m:
        m.setattr(LogisticRegression, "fit", fit)
        m.setattr(LogisticRegression, "predict_proba", predict)
        result = model.train(inputs, "fixture-model")
    assert len(observed) == len(predicted) == 3
    run, vectors, identity = sample
    group = np.asarray(run["_source_sha256"])
    for train_rows, (held, proba, columns) in zip(observed, predicted, strict=True):
        assert not set(group[train_rows]) & set(group[inputs.indices[held]])
        for j, idx in enumerate(held):
            assert result["scores"][inputs.ids[idx]]["label_quality"] == proba[j, columns.index(inputs.labels[idx])]
    assert len(result["scores"]) == len(inputs.indices)
    swapped = {"item-00.png", "item-12.png"} if run["unit"] == "image" else {"pair-00.png"}
    assert {run["records"][r["index"]]["filename"] for r in result["candidates"]} == swapped
    assert len(result["candidates"]) == 2
    order = np.random.default_rng(5).permutation(len(vectors))
    shuffled = {**run, **{key: [run[key][i] for i in order] for key in (
        "records", "image_paths", "_source_sha256", "_cleanlab_record_dependencies")}}
    rerun = model.train(prepare((shuffled, vectors[order], review_identity(shuffled))), "fixture-model")
    assert result["ranking_id"] == rerun["ranking_id"]
    assert [c["record_id"] for c in result["candidates"]] == [c["record_id"] for c in rerun["candidates"]]
    for rid, item in result["scores"].items():
        assert rerun["scores"][rid]["label_quality"] == pytest.approx(item["label_quality"], abs=1e-6)


def test_m04_fixed_probabilities_ties_boundary_and_reverse_columns():
    from cleanlab_model_assisted import rank_predictions
    probs = np.array([[.12, .88, 0]] * 31 + [[.30, .70, 0], [0, .5, .5], [.3, .45, .25],
                     [.6, .4, 0], [0, .500000001, .499999999]])
    ids = [f"{i:064x}" for i in reversed(range(len(probs)))]
    def ranked(matrix, columns):
        return rank_predictions(ids, range(len(ids)), ["A"] * len(ids), columns, matrix)
    rows = ranked(probs, ["A", "B", "C"])
    assert len(rows) == 32
    assert [r["record_id"] for r in rows[:31]] == sorted(ids[:31])
    assert [r["rank"] for r in rows] == list(range(1, 33))
    assert rows[0]["label_quality"] == .12 and rows[-1]["label_quality"] == .30
    assert rows[0]["suggested"] == "B" and rows[0]["suggested_score"] == .88
    assert rows == ranked(probs[:, ::-1], ["C", "B", "A"])
    assert ranked(np.tile([.9, .1, 0], (len(ids), 1)), ["A", "B", "C"]) == []



BASE = "/api/v1/runs/local/cleanlab"
JOBS = BASE + "/model-jobs"
MODEL = "fixture-model"


def worker(sample):
    run, vectors, identity = sample
    app = create_app(model_catalog=lambda: [MODEL])
    app.state.runs["local"] = run
    app.state.current_run_id = "local"
    app.state.raw_embeddings["local"] = {MODEL: vectors}
    return app, dict(snapshot_id=identity["snapshot_id"], scope="train_only", model_id=MODEL)


def start(client, payload):
    response = client.post(JOBS, json=payload)
    assert response.status_code == 202, response.text
    return JOBS + "/" + response.json()["job_id"]


def wait(client, url, expected="completed"):
    for _ in range(300):
        response = client.get(url)
        assert response.status_code == 200, response.text
        data = response.json()
        if data["state"] not in ("queued", "running", "cancelling"):
            assert data["state"] == expected, data
            return data
        time.sleep(.01)
    pytest.fail("model job did not finish")


def test_m01_job_explicit_local_and_read_only(sample, monkeypatch):
    from sklearn.linear_model import LogisticRegression
    import socket
    monkeypatch.setattr(socket, "create_connection", lambda *a, **kw: pytest.fail("network"))
    app, payload = worker(sample)
    calls = []
    original = LogisticRegression.fit
    def fit(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)
    monkeypatch.setattr(LogisticRegression, "fit", fit)
    with TestClient(app) as client:
        initial = client.get(BASE + "/candidates", params={"model_id": MODEL}).json()
        assert initial["ranking_source"] == "knn" and not calls
        assert client.get(JOBS + "/missing").status_code == 404
        assert client.delete(JOBS + "/missing").status_code == 404
        assert client.post(JOBS, json={**payload, "scope": "confirmed_unsplit"}).status_code == 422
        assert client.post(JOBS, json={**payload, "snapshot_id": "0" * 64}).status_code == 409
        assert client.post(JOBS, json={**payload, "features": []}).status_code == 422
        assert not calls
        url = start(client, payload)
        result = wait(client, url)
        assert result["completed_folds"] == result["total_folds"] == len(calls) == 3
        assert result["scored_count"] == (26 if sample[0]["unit"] == "object" else 23)
        assert result["candidate_count"] == 2 and len(result["ranking_id"]) == 64
        assert not set(result) & {"features", "groups", "candidates", "scores", "paths"}
        assert sample[0]["_source_sha256"][0] not in str(result)
        assert client.delete(url).status_code == 409
        assert client.get(BASE + "/candidates", params={"model_id": MODEL}).json() == initial
        assert app.state.cleanlab_review_store.snapshot_state(payload["snapshot_id"]) == ({}, {})


def test_m05_cancel_reject_duplicate_and_retry(sample, monkeypatch):
    import cleanlab_model_assisted as model
    app, payload = worker(sample)
    entered, release = Event(), Event()
    original = model.LogisticRegression.fit
    def slow(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(*args, **kwargs)
    with TestClient(app) as client:
        with monkeypatch.context() as m:
            m.setattr(model.LogisticRegression, "fit", slow)
            url = start(client, payload)
            try:
                assert entered.wait(3)
                current = client.get(url).json()
                assert current["state"] == "running" and current["completed_folds"] == 0
                assert client.post(JOBS, json=payload).json()["code"] == "JOB_ALREADY_RUNNING"
                assert client.delete(url).status_code == 202
                assert client.get(url).json()["state"] == "cancelling"
            finally:
                release.set()
            assert "ranking_id" not in wait(client, url, "cancelled")
            assert not app.state.cleanlab_model_rankings
        assert wait(client, start(client, payload))["candidate_count"] == 2


@pytest.mark.parametrize("failure", ["exception", "convergence", "nan", "range", "sum"])
def test_m05_failure_no_partial_result_and_retry(tmp_path, monkeypatch, failure):
    import cleanlab_model_assisted as model
    run, vectors = analyze(fixture_images(tmp_path / "input"))
    app, payload = worker((run, vectors, review_identity(run)))
    original = model.LogisticRegression.predict_proba
    def fault(self, x):
        if failure == "exception":
            raise RuntimeError(str(tmp_path))
        output = original(self, x)
        output[0] = {"nan": [np.nan, .5], "range": [-.1, 1.1], "sum": [.1, .1]}[failure]
        return output
    with TestClient(app) as client:
        with monkeypatch.context() as m:
            if failure == "convergence":
                def nonconverging_fit(*args, **kwargs):
                    warnings.warn("did not converge", model.ConvergenceWarning)
                    pytest.fail("training did not stop on convergence warning")
                m.setattr(model.LogisticRegression, "fit", nonconverging_fit)
            else:
                m.setattr(model.LogisticRegression, "predict_proba", fault)
            failed = wait(client, start(client, payload), "failed")
            assert failed["error"]["request_id"] and str(tmp_path) not in str(failed)
            assert "ranking_id" not in failed and not app.state.cleanlab_model_rankings
        assert wait(client, start(client, payload))["candidate_count"] == 2
        assert client.get(BASE + "/candidates", params={"model_id": MODEL}).status_code == 200


def score(client, payload):
    result = wait(client, start(client, payload))
    return dict(model_id=MODEL, ranking_source="oof", ranking_id=result["ranking_id"])


def get_page(client, query, **params):
    result = client.get(BASE + "/candidates", params={**query, **params})
    assert result.status_code == 200, result.text
    return result.json()


def review_request(page, record, operation="save-one", decision="accept_suggestion"):
    return dict(model_id=MODEL, ranking_id=page["ranking_id"], ranking_source=page["ranking_source"],
                snapshot_id=page["snapshot_id"], expected_revision=record["record_revision"],
                suggested_label=record["suggested"], decision=decision, operation_id=operation)


def batch_request(page, decision="exclude"):
    return dict(model_id=MODEL, ranking_id=page["ranking_id"], ranking_source=page["ranking_source"],
                snapshot_id=page["snapshot_id"], decision=decision, items=[
                    dict(record_id=r["record_id"], suggested_label=r["suggested"], expected_revision=r["record_revision"])
                    for r in page["candidates"]])


def test_m04_independent_page_and_evidence(sample):
    app, payload = worker(sample)
    with TestClient(app) as client:
        query = score(client, payload)
        assert not app.state.label_quality_results
        page = get_page(client, query)
        assert page["ranking_source"] == "oof" and page["ranking_total"] == page["total"] == 2
        assert not app.state.label_quality_results
        assert page["counts"]["unreviewed"] == 2
        filtered = get_page(client, query, suggested="B", status="unreviewed")
        assert filtered["total"] == 1 and filtered["counts"] == page["counts"]
        for row in page["candidates"]:
            assert row["label_quality"] < .5 < row["suggested_score"]
            assert row["filename"] and "suggested_frac" not in row
            req = client.get(BASE + "/evidence/" + row["record_id"], params={**query, "snapshot_id": page["snapshot_id"]})
            assert req.status_code == 200 and req.json()["effective_k"] == 10
            assert all(v["label"] == row["suggested"] for v in req.json()["suggested_examples"])
        assert get_page(client, {"model_id": MODEL})["ranking_id"] != query["ranking_id"]


def test_m04_simulated_cross_page_independent_of_empty_knn(tmp_path, monkeypatch):
    import cleanlab_model_assisted as model
    from test_cleanlab_review_store import _seed_image_run
    app = create_app(model_catalog=lambda: [MODEL])
    _seed_image_run(app, tmp_path / "large", run_id="local", groups=32)
    run = app.state.runs["local"]
    app.state.raw_embeddings["local"][MODEL] = np.eye(2)[[int(row["label"] == "dog") for row in run["records"]]]
    def simulated(self, x):
        assert list(self.classes_) == ["cat", "dog"]
        return np.tile([.88, .12], (len(x), 1))
    monkeypatch.setattr(model.LogisticRegression, "predict_proba", simulated)
    with TestClient(app) as client:
        page = get_page(client, {"model_id": MODEL})
        assert page["total"] == 0
        query = score(client, dict(snapshot_id=page["snapshot_id"], model_id=MODEL, scope="train_only"))
        first, second = (get_page(client, query, offset=i) for i in (0, 30))
        rows = first["candidates"] + second["candidates"]
        assert len(rows) == len(set(r["record_id"] for r in rows)) == 32
        assert [r["rank"] for r in rows] == list(range(1, 33))
        assert all(r["label_quality"] == .12 for r in rows)
        assert [r["record_id"] for r in rows] == sorted(r["record_id"] for r in rows)
        assert client.get(BASE + "/evidence/" + rows[30]["record_id"],
            params={**query, "snapshot_id": page["snapshot_id"]}).status_code == 200
        assert get_page(client, {"model_id": MODEL}) == page


@pytest.mark.parametrize("change", ["annotation", "classes", "overlay", "run", "model", "features", "version"])
def test_m06_reject_stale_read_evidence_save_and_batch(tmp_path, change):
    root = tmp_path / "objects"
    run, x = analyze(fixture_objects(root), True)
    app, payload = worker((run, x, review_identity(run)))
    with TestClient(app) as client:
        query = score(client, payload)
        page = get_page(client, query)
        row = page["candidates"][0]
        batch = batch_request(page)
        preview = client.post(BASE + "/batch/preview", json=batch)
        assert preview.status_code == 200, preview.text
        commit = {**batch, "preview_id": preview.json()["preview_id"], "operation_id": "stale-batch"}
        assert client.get(BASE + "/candidates", params={"model_id": MODEL, "ranking_source": "oof"}).status_code == 422
        assert client.get(BASE + "/candidates", params={**query, "ranking_source": "knn"}).status_code == 409
        if change in ("annotation", "classes"):
            path = root / ("classes.txt" if change == "classes" else "labels/train/pair-00.txt")
            path.write_text(path.read_text() + "\n")
        elif change == "run":
            app.state.current_run_id = "other"
        elif change == "overlay":
            run["records"][0]["label"] = "changed"
        elif change == "model":
            app.state.raw_embeddings["local"]["other"] = x.copy()
            query["model_id"] = "other"
        elif change == "features":
            x[0, 0] += .1
        else:
            query["ranking_id"] = "a" * 64
        responses = [
            client.get(BASE + "/candidates", params=query),
            client.get(BASE + "/evidence/" + row["record_id"], params={**query, "snapshot_id": page["snapshot_id"]}),
            client.put(BASE + "/reviews/" + row["record_id"], json={**review_request(page, row), **query}),
            client.post(BASE + "/batch/commit", json={**commit, **query}),
        ]
        assert [r.status_code for r in responses] == [409] * 4
        assert app.state.cleanlab_review_store.list_revisions(page["snapshot_id"]) == {}


def test_m06_source_changed_during_fit(tmp_path, monkeypatch):
    import cleanlab_model_assisted as model
    run, x = analyze(fixture_images(tmp_path / "images"))
    app, payload = worker((run, x, review_identity(run)))
    original = model.train
    def changed(*args, **kwargs):
        ranking = original(*args, **kwargs)
        run["image_paths"][0].write_bytes(b"replacement")
        return ranking
    monkeypatch.setattr(model, "train", changed)
    with TestClient(app) as client:
        failed = wait(client, start(client, payload), "failed")
        assert failed["error"]["code"] == "CLEANLAB_STALE_SOURCE"
        assert not app.state.cleanlab_model_rankings


def test_m07_scores_history_export_and_restore(sample):
    app, payload = worker(sample)
    with TestClient(app) as client:
        knn = get_page(client, {"model_id": MODEL})
        before = client.get(BASE + "/exports/preview").json()
        query = score(client, payload)
        page = get_page(client, query)
        assert client.get(BASE + "/exports/preview").json()["export_version"] == before["export_version"]
        row = page["candidates"][0]
        rid = row["record_id"]
        uri = BASE + "/reviews/" + rid
        save = review_request(page, row)
        assert client.put(uri, json={**save, "label_quality": .99}).status_code == 422
        first = client.put(uri, json=save)
        assert first.status_code == 200, first.text
        saved = first.json()["review"]
        assert client.put(uri, json=save).json() == first.json()
        assert saved["k"] is None and saved["ranking_source"] == "oof"
        assert saved["label_quality"] == row["label_quality"] and saved["suggested_score"] == row["suggested_score"]
        assert saved["algorithm_version"] and saved["revision"] == 1
        previous = get_page(client, {"model_id": MODEL})
        neighbor = next(r for r in previous["candidates"] if r["record_id"] == rid)
        assert neighbor["review"] == saved
        response = client.put(uri, json=review_request(knn, neighbor, "other", "keep_original"))
        assert response.json()["review"]["label_quality"] is None
        restored = client.post(uri + "/restore", json=dict(snapshot_id=payload["snapshot_id"], expected_revision=2,
            target_revision=1, operation_id="restore")).json()["review"]
        assert restored["revision"] == 3
        history = client.get(uri + "/history", params={"snapshot_id": payload["snapshot_id"]}).json()["history"]
        assert len(history) == 4
        for key in ("ranking_source", "ranking_id", "label_quality", "suggested_score", "algorithm_version", "k"):
            assert restored[key] == saved[key] == history[0][key] == history[2][key]
        p = client.get(BASE + "/exports/preview").json()
        assert p["schema_version"] == 2
        def download(fmt):
            return client.post(BASE + "/exports/download", json=dict(format=fmt, snapshot_id=p["snapshot_id"],
                export_version=p["export_version"]))
        data = download("json").json()
        assert data["schema_version"] == 2
        rows = list(csv.DictReader(io.StringIO(download("csv").text)))
        keys = ["ranking_source", "ranking_id", "label_quality", "suggested_score", "algorithm_version"]
        assert list(rows[0])[-5:] == keys
        for record, csv_row in zip(data["rows"], rows, strict=True):
            for key in keys:
                assert record[key] == (saved[key] if record["record_id"] == rid else None)
                assert csv_row[key] == (str(saved[key]) if record["record_id"] == rid else "")
        if sample[0]["unit"] == "object":
            with zipfile.ZipFile(io.BytesIO(download("yolo_zip").content)) as z:
                assert len(json.loads(z.read("cleanlab-manifest.json"))["changes"]) == 1
                original = (sample[0]["_cleanlab_inventory"]["roots"][0] / "labels/train/pair-00.txt").read_text()
                lines = original.splitlines(keepends=True)
                i = row["obj_index"]
                lines[i] = str(i) + lines[i][1:]
                assert z.read("labels/train/pair-00.txt").decode() == "".join(lines)


def test_m07_model_batch_restrictions_and_replay(sample):
    app, payload = worker(sample)
    with TestClient(app) as client:
        page = get_page(client, score(client, payload))
        body = batch_request(page)
        accepted = {**body, "decision": "accept_suggestion"}
        assert client.post(BASE + "/batch/preview", json=accepted).status_code == 422
        preview = client.post(BASE + "/batch/preview", json=body).json()
        commit = {**body, "preview_id": preview["preview_id"], "operation_id": "batch"}
        assert client.post(BASE + "/batch/commit", json={**commit, "decision": "accept_suggestion"}).status_code == 422
        response = client.post(BASE + "/batch/commit", json=commit)
        assert response.status_code == 200, response.text
        assert client.post(BASE + "/batch/commit", json=commit).json() == response.json()
        updated = get_page(client, {"model_id": MODEL})
        assert updated["counts"]["exclude"] == 2
        for item in response.json()["items"]:
            assert item["review"]["label_quality"] is not None and item["review"]["k"] is None


def test_m07_competing_modes_and_stale_batch(sample):
    from concurrent.futures import ThreadPoolExecutor
    app, payload = worker(sample)
    with TestClient(app) as client:
        page = get_page(client, score(client, payload))
        body = batch_request(page)
        preview = client.post(BASE + "/batch/preview", json=body).json()
        knn = get_page(client, {"model_id": MODEL})
        row = page["candidates"][0]
        near = next(r for r in knn["candidates"] if r["record_id"] == row["record_id"])
        def compete(pair):
            return client.put(BASE + "/reviews/" + row["record_id"],
                              json=review_request(*pair, operation=pair[0]["ranking_source"])).status_code
        with ThreadPoolExecutor(2) as pool:
            assert sorted(pool.map(compete, [(page, row), (knn, near)])) == [200, 409]
        assert client.post(BASE + "/batch/commit", json={**body, "preview_id": preview["preview_id"],
                                                       "operation_id": "late"}).status_code == 409
        assert app.state.cleanlab_review_store.list_revisions(page["snapshot_id"]) == {row["record_id"]: 1}


def test_m07_legacy_migration_and_reopen(tmp_path):
    from test_cleanlab_workspace import _legacy_db
    from cleanlab_review_store import CleanLabReviewStore
    db = tmp_path / "old.sqlite3"
    _legacy_db(db)
    store = CleanLabReviewStore(db)
    sk, rk = "a" * 64, "b" * 64
    legacy = store.get(sk, rk)
    assert legacy["ranking_source"] == "knn" and legacy["label_quality"] is None
    item = store.save(snapshot_id=sk, record_id=rk, expected_revision=3, operation_id="new",
        decision="accept_suggestion", original_label="dog", suggested_label="cat", resolved_label="cat",
        model_id=MODEL, k=0, ranking_source="oof", ranking_id="c" * 64,
        label_quality=.1, suggested_score=.9, algorithm_version="v1")
    assert item["revision"] == 4
    assert CleanLabReviewStore(db).list_changed(sk)[0][0]["review"] == item
    assert store.history(sk, rk)[-1]["label_quality"] is None

