from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from cleanlab_review_store import CleanLabReviewStore, CleanLabStoreConflict
from react_web_shell import create_app
from test_cleanlab_review_store import _save, _seed_image_run


def _legacy_db(path: Path) -> None:
    connection = sqlite3.connect(path)
    connection.executescript("""
        CREATE TABLE reviews (
            snapshot_id TEXT NOT NULL, record_id TEXT NOT NULL, decision TEXT NOT NULL,
            original_label TEXT NOT NULL, suggested_label TEXT NOT NULL, resolved_label TEXT,
            model_id TEXT NOT NULL, k INTEGER NOT NULL, updated_at TEXT NOT NULL,
            revision INTEGER NOT NULL, PRIMARY KEY(snapshot_id, record_id)
        );
        CREATE TABLE operations (
            operation_id TEXT PRIMARY KEY, request_hash TEXT NOT NULL,
            snapshot_id TEXT NOT NULL, record_id TEXT NOT NULL, result_revision INTEGER NOT NULL
        );
    """)
    connection.execute(
        "INSERT INTO reviews VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        ("a" * 64, "b" * 64, "keep_original", "dog", "cat", "dog", "fixture-model", 10,
         "2026-01-01T00:00:00+00:00", 3),
    )
    payload = {
        "snapshot_id": "a" * 64, "record_id": "b" * 64, "expected_revision": 2,
        "decision": "keep_original", "original_label": "dog", "suggested_label": "cat",
        "resolved_label": "dog", "model_id": "fixture-model", "k": 10,
    }
    import json
    request_hash = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    connection.execute("INSERT INTO operations VALUES (?, ?, ?, ?, ?)",
                       ("old-operation", request_hash, "a" * 64, "b" * 64, 3))
    connection.commit()
    connection.close()


def test_w3_migration_keeps_legacy_revision_and_operation_without_fabricating_history(tmp_path: Path):
    database = tmp_path / "old.sqlite3"
    _legacy_db(database)
    store = CleanLabReviewStore(database)
    assert store.record_revision("a" * 64, "b" * 64) == 3
    history = store.history("a" * 64, "b" * 64)
    assert len(history) == 1
    assert history[0]["revision"] == 3 and history[0]["action"] == "legacy"
    assert history[0]["restorable"] is True  # The baseline itself is known, earlier revisions are not.
    with pytest.raises(CleanLabStoreConflict, match="not available"):
        store.restore(snapshot_id="a" * 64, record_id="b" * 64,
                      expected_revision=3, target_revision=2, operation_id="unknown-revision")
    replay = store.save(snapshot_id="a" * 64, record_id="b" * 64,
                        expected_revision=2, operation_id="old-operation", decision="keep_original",
                        original_label="dog", suggested_label="cat", resolved_label="dog",
                        model_id="fixture-model", k=10)
    assert replay["revision"] == 3
    # Opening the same database a second time is an idempotent migration.
    reopened = CleanLabReviewStore(database)
    assert len(reopened.history("a" * 64, "b" * 64)) == 1


def test_w3_restore_history_and_monotonic_unreviewed_revision(tmp_path: Path):
    store = CleanLabReviewStore(tmp_path / "reviews.sqlite3")
    first = store.save(snapshot_id="a" * 64, record_id="b" * 64, expected_revision=0,
        operation_id="save-1", decision="accept_suggestion", original_label="dog",
        suggested_label="cat", resolved_label="cat", model_id="model-a", k=10)
    second = store.save(snapshot_id="a" * 64, record_id="b" * 64, expected_revision=1,
        operation_id="save-2", decision="relabel", original_label="dog",
        suggested_label="cat", resolved_label="fox", model_id="model-b", k=10,
        ranking_source="oof", ranking_id="c" * 64)
    assert (first["revision"], second["revision"]) == (1, 2)
    restored, revision = store.restore(snapshot_id="a" * 64, record_id="b" * 64,
        expected_revision=2, target_revision=1, operation_id="restore-1")
    assert revision == 3
    assert restored["decision"] == "accept_suggestion" and restored["model_id"] == "model-a"
    assert restored["resolved_label"] == "cat"
    unreviewed, revision = store.restore(snapshot_id="a" * 64, record_id="b" * 64,
        expected_revision=3, target_revision=0, operation_id="restore-2")
    assert unreviewed is None and revision == 4
    assert store.get("a" * 64, "b" * 64) is None
    assert store.record_revision("a" * 64, "b" * 64) == 4
    saved = store.save(snapshot_id="a" * 64, record_id="b" * 64, expected_revision=4,
        operation_id="save-after-restore", decision="keep_original", original_label="dog",
        suggested_label="cat", resolved_label="dog", model_id="model-a", k=10)
    assert saved["revision"] == 5
    assert [item["revision"] for item in store.history("a" * 64, "b" * 64)] == [5, 4, 3, 2, 1]
    items, total = store.list_changed("a" * 64)
    assert total == 1 and items[0]["record_revision"] == 5


def test_fixture_w1_filtered_counts_rank_and_after_rank_and_w2_evidence(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    application = create_app(model_catalog=lambda: ["fixture-model"])
    run_id, _paths = _seed_image_run(application, tmp_path / "dataset", groups=31)
    application.state.runs[run_id]["class_names"] = ["cat", "dog", "fox"]
    with TestClient(application) as client:
        url = f"/api/v1/runs/{run_id}/cleanlab/candidates"
        page = client.get(url, params={"model_id": "fixture-model", "offset": 0, "limit": 30}).json()
        assert page["ranking_total"] == page["total"] == 31
        assert page["ranking_source"] == "knn" and len(page["ranking_id"]) == 64
        assert page["counts"]["unreviewed"] == 31
        assert [row["rank"] for row in page["candidates"][:2]] == [1, 2]
        first = page["candidates"][0]
        evidence_response = client.get(
            f"/api/v1/runs/{run_id}/cleanlab/evidence/{first['record_id']}",
            params={"model_id": "fixture-model", "snapshot_id": page["snapshot_id"],
                    "ranking_id": page["ranking_id"]},
        )
        assert evidence_response.status_code == 200, evidence_response.text
        evidence = evidence_response.json()
        assert evidence["consensus"] == "majority" and evidence["effective_k"] == 10
        assert sum(evidence["vote_counts"].values()) == 10
        assert evidence["voters"] and evidence["own_examples"] and evidence["suggested_examples"]
        assert str(tmp_path) not in evidence_response.text
        stale_evidence = client.get(
            f"/api/v1/runs/{run_id}/cleanlab/evidence/{first['record_id']}",
            params={"model_id": "fixture-model", "snapshot_id": page["snapshot_id"],
                    "ranking_id": "0" * 64},
        )
        assert stale_evidence.status_code == 409
        for candidate, action in zip(page["candidates"][:5],
             [("accept_suggestion", None), ("defer", None), ("keep_original", None), ("relabel", "cat"), ("exclude", None)], strict=True):
            decision, label = action
            response, _ = _save(client, run_id, candidate, page, decision,
                                operation=f"w1-{candidate['rank']}", label=label)
            assert response.status_code == 200, response.text
        last_page = client.get(url, params={"model_id": "fixture-model", "offset": 30, "limit": 30}).json()
        defer_31, _ = _save(client, run_id, last_page["candidates"][0], last_page, "defer", operation="w1-31")
        assert defer_31.status_code == 200, defer_31.text
        filtered = client.get(url, params={"model_id": "fixture-model", "status": "defer",
             "own": "dog", "suggested": "cat", "q": "image-30-10", "offset": 0}).json()
        assert filtered["total"] == 1 and filtered["candidates"][0]["rank"] == 31
        assert filtered["counts"] == dict(unreviewed=25, defer=2, keep_original=1,
                                          accept_suggestion=1, relabel=1, exclude=1)
        assert page["ranking_id"] == filtered["ranking_id"]
        for query in ({"offset": -1}, {"limit": 31}, {"limit": 0}, {"ranking_source": "oof"}):
            assert client.get(url, params={"model_id": "fixture-model", **query}).status_code == 422
        reverse = client.get(url, params={"model_id": "fixture-model", "own": "cat", "suggested": "dog"}).json()
        assert reverse["total"] == 0 and reverse["ranking_total"] == 31
        assert reverse["counts"] == filtered["counts"]
        for rank, expected in ((6, 1), (30, 0), (31, 0)):
            assert client.get(url, params={"model_id": "fixture-model", "status": "unreviewed",
                "after_rank": rank}).json()["next_unreviewed_offset"] == expected
        assert filtered["candidates"][0]["record_revision"] == 1
        next_item = client.get(url, params={"model_id": "fixture-model", "status": "unreviewed",
             "after_rank": 5}).json()
        assert next_item["next_unreviewed_offset"] == 0
        assert next_item["candidates"][0]["rank"] == 6
        assert client.get(url, params={"model_id": "fixture-model", "status": "unknown"}).status_code == 422
        changed = client.get(url, params={"model_id": "fixture-model", "ranking_id": "0" * 64})
        assert changed.status_code == 409
        records = client.get(f"/api/v1/runs/{run_id}/cleanlab/reviews", params={
            "snapshot_id": page["snapshot_id"],
        })
        assert records.status_code == 200 and records.json()["total"] == 6
        record = next(item for item in records.json()["items"] if item["review"]["decision"] == "exclude")
        history = client.get(f"/api/v1/runs/{run_id}/cleanlab/reviews/{record['record_id']}/history",
                             params={"snapshot_id": page["snapshot_id"]})
        assert history.status_code == 200 and history.json()["history"][0]["decision"] == "exclude"
        restored = client.post(f"/api/v1/runs/{run_id}/cleanlab/reviews/{record['record_id']}/restore", json={
            "snapshot_id": page["snapshot_id"], "expected_revision": 1,
            "target_revision": 0, "operation_id": "restore-excluded",
        })
        assert restored.status_code == 200 and restored.json()["review"] is None
        assert restored.json()["record_revision"] == 2


def test_w5_batch_preview_commit_replay_and_stale_preview(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    application = create_app(model_catalog=lambda: ["fixture-model"])
    run_id, _paths = _seed_image_run(application, tmp_path / "dataset", groups=4)
    with TestClient(application) as client:
        base = f"/api/v1/runs/{run_id}/cleanlab"
        page = client.get(f"{base}/candidates", params={"model_id": "fixture-model"}).json()
        items = [{"record_id": row["record_id"], "expected_revision": 0,
                  "suggested_label": row["suggested"]} for row in page["candidates"][:2]]
        request = {"snapshot_id": page["snapshot_id"], "model_id": "fixture-model",
                   "ranking_source": "knn", "ranking_id": page["ranking_id"],
                   "decision": "accept_suggestion", "items": items}
        preview_response = client.post(f"{base}/batch/preview", json=request)
        assert preview_response.status_code == 200, preview_response.text
        preview = preview_response.json()
        assert preview["can_commit"] is True and preview["unit"] == "image"
        assert len(preview["items"]) == 2 and preview["blockers"] == []
        assert str(tmp_path) not in preview_response.text
        unchanged = client.get(f"{base}/candidates", params={"model_id": "fixture-model"}).json()
        assert unchanged["counts"]["unreviewed"] == 4
        body = {**request, "preview_id": preview["preview_id"], "operation_id": "batch-op-1"}
        committed = client.post(f"{base}/batch/commit", json=body)
        assert committed.status_code == 200, committed.text
        result = committed.json()
        assert result["batch_id"] and len(result["items"]) == 2
        assert all(item["review"]["revision"] == 1 for item in result["items"])
        repeated = client.post(f"{base}/batch/commit", json=body)
        assert repeated.status_code == 200 and repeated.json() == result
        refreshed = client.get(f"{base}/candidates", params={"model_id": "fixture-model"}).json()
        assert refreshed["counts"]["accept_suggestion"] == 2
        assert refreshed["counts"]["unreviewed"] == 2
        second_items = [{"record_id": row["record_id"], "expected_revision": row["record_revision"],
                         "suggested_label": row["suggested"]} for row in refreshed["candidates"][2:]]
        stale_preview = {**request, "items": second_items}
        stale_plan = client.post(f"{base}/batch/preview", json=stale_preview).json()
        assert stale_plan["can_commit"] is True
        stale_body = {**stale_preview, "preview_id": stale_plan["preview_id"], "operation_id": "batch-op-2"}
        # A decision after preview invalidates the entire batch instead of silently skipping that row.
        update = client.get(f"{base}/candidates", params={"model_id": "fixture-model", "offset": 0}).json()
        target = next(row for row in update["candidates"] if row["record_id"] == second_items[0]["record_id"])
        saved, _ = _save(client, run_id, target, update, "keep_original", operation="race-batch")
        assert saved.status_code == 200
        rejected = client.post(f"{base}/batch/commit", json=stale_body)
        assert rejected.status_code == 409
        assert rejected.json()["message"]


def test_w5_batch_storage_rolls_back_every_table_on_mid_transaction_failure(tmp_path: Path):
    store = CleanLabReviewStore(tmp_path / "atomic.sqlite3")
    with sqlite3.connect(store.path) as connection:
        connection.execute("""
            CREATE TRIGGER fail_second_batch_history BEFORE INSERT ON review_history
            WHEN NEW.record_id = 'd' || substr(NEW.record_id, 2)
            BEGIN SELECT RAISE(ABORT, 'injected history write failure'); END
        """)
    items = []
    for record_id in ("a" * 64, "d" * 64):
        items.append({"record_id": record_id, "expected_revision": 0, "decision": "defer",
                      "original_label": "dog", "suggested_label": "cat", "resolved_label": None,
                      "model_id": "fixture-model", "k": 10, "ranking_source": "knn",
                      "ranking_id": "c" * 64})
    with pytest.raises(sqlite3.IntegrityError, match="injected"):
        store.save_batch(snapshot_id="b" * 64, batch_id="batch-1", operation_id="batch-op",
                         request_hash="f" * 64, items=items)
    assert store.list_snapshot("b" * 64) == {}
    assert store.list_revisions("b" * 64) == {}
    assert store.history("b" * 64, "a" * 64) == []
    assert store.replay_batch("batch-op", "f" * 64) is None
    with sqlite3.connect(store.path) as connection:
        connection.execute("DROP TRIGGER fail_second_batch_history")
    saved = store.save_batch(snapshot_id="b" * 64, batch_id="batch-2", operation_id="batch-op",
                             request_hash="f" * 64, items=items)
    assert len(saved["items"]) == 2
    assert [store.record_revision("b" * 64, item["record_id"]) for item in items] == [1, 1]


def test_w3_migration_rollback_and_restore_known_legacy_value(tmp_path, monkeypatch):
    path = tmp_path / "legacy.sqlite"
    _legacy_db(path)
    original = CleanLabReviewStore._open

    def interrupt(store):
        db = original(store)
        db.set_authorizer(lambda event, arg, *_: sqlite3.SQLITE_DENY
                          if event == sqlite3.SQLITE_INSERT and arg == "review_history"
                          else sqlite3.SQLITE_OK)
        return db

    with monkeypatch.context() as patch:
        patch.setattr(CleanLabReviewStore, "_open", interrupt)
        with pytest.raises(sqlite3.DatabaseError):
            CleanLabReviewStore(path)
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 0
        assert "ranking_id" not in {col[1] for col in db.execute("PRAGMA table_info(reviews)")}
        assert db.execute("SELECT revision FROM reviews").fetchone()[0] == 3
    store = CleanLabReviewStore(path)
    key = dict(snapshot_id="a"*64, record_id="b"*64)
    store.save(**key, expected_revision=3, operation_id="exclude", decision="exclude", original_label="dog",
               suggested_label="cat", resolved_label=None, model_id="model-b", k=10)
    with pytest.raises(CleanLabStoreConflict):
        store.restore(**key, expected_revision=4, target_revision=0, operation_id="unknown-initial")
    value, revision = store.restore(**key, expected_revision=4, target_revision=3, operation_id="restore")
    assert value["decision"] == "keep_original" and revision == 5
    store = CleanLabReviewStore(path)
    assert [item["revision"] for item in store.history(**key)] == [5, 4, 3]
    assert store.restore(**key, expected_revision=4, target_revision=3, operation_id="restore") == (value, 5)


def test_w3_restore_after_withdrawal_recovers_decision_and_ranking(tmp_path):
    store = CleanLabReviewStore(tmp_path / "history.sqlite")
    key = dict(snapshot_id="a"*64, record_id="b"*64)
    store.save(**key, expected_revision=0, operation_id="save", decision="relabel", original_label="dog",
               suggested_label="cat", resolved_label="fox", model_id="model-b", k=10, ranking_id="f"*64)
    assert store.restore(**key, expected_revision=1, target_revision=0, operation_id="undo") == (None, 2)
    value, revision = store.restore(**key, expected_revision=2, target_revision=1, operation_id="redo")
    assert value and value["resolved_label"] == "fox" and value["ranking_id"] == "f"*64 and revision == 3
    assert store.restore(**key, expected_revision=3, target_revision=2, operation_id="again") == (None, 4)
    assert store.get(**key) is None


def test_fixture_w3_decision_w6_shared_sources(tmp_path, monkeypatch):
    import cleanlab_review_store as reviews
    import react_web_shell as shell
    from collections import Counter
    from test_cleanlab_review_store import _seed_object_run, _sha

    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    app = create_app(model_catalog=lambda: ["fixture-model"])
    root = tmp_path / "data"
    root.mkdir()
    (root / "classes.txt").write_text("cat\ndog\nfox\n")
    run, image, labels = _seed_object_run(app, root)
    before = {p: _sha(p) for p in root.iterdir()}
    reads = Counter()
    digest = reviews.sha256_file

    def track(path):
        reads[Path(path).name] += 1
        return digest(path)

    monkeypatch.setattr(reviews, "sha256_file", track)
    monkeypatch.setattr(shell, "_sha256_file", track)
    with TestClient(app) as client:
        url = f"/api/v1/runs/{run}/cleanlab/candidates"
        page = client.get(url, params={"model_id": "fixture-model"}).json()
        assert page["valid_labels"] == ["cat", "dog", "fox"]
        a, b = page["candidates"]
        print("F2 GET", reads)
        assert reads == {p.name: 1 for p in before}
        reads.clear()
        saved, body = _save(client, run, a, page, "relabel", label="fox")
        assert saved.json()["review"]["resolved_label"] == "fox"
        print("F2 PUT", reads)
        assert reads == {p.name: 2 for p in before}
        endpoint = f"/api/v1/runs/{run}/cleanlab/reviews/{a['record_id']}"
        for extra in ({"label": "unknown"}, {"label": "dog"}, {"label": ""}, {"decision": "exclude"},
                      {"resolved_label": "fox"}, {"ranking_source": "oof"}):
            assert client.put(endpoint, json={**body, **extra}).status_code == 422
        excluded, _ = _save(client, run, b, page, "exclude", operation="exclude")
        assert excluded.json()["review"]["resolved_label"] is None
        assert {p: _sha(p) for p in root.iterdir()} == before
        for path in before:
            original = path.read_bytes()
            try:
                path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
                assert client.get(url, params={"model_id": "fixture-model"}).status_code == 409
                assert client.put(endpoint, json=body).status_code == 409
            finally:
                path.write_bytes(original)


def _batch(page, rows, decision="accept_suggestion", **extra):
    return {
        "model_id": "fixture-model", "ranking_source": "knn", "ranking_id": page["ranking_id"],
        "snapshot_id": page["snapshot_id"], "decision": decision,
        "items": [{"record_id": row["record_id"], "expected_revision": row["record_revision"],
                   "suggested_label": row["suggested"]} for row in rows], **extra,
    }


@pytest.mark.parametrize("labels,expected", [
    (["cat"]*5 + ["dog"]*5, "tie"), (["cat"]*4 + ["dog"]*3 + ["fox"]*3, "weak"),
    (["cat"]*7 + ["dog"]*3, "majority"), (["cat"]*3, "majority"),
])
def test_fixture_w2_w5_consensus_and_voters(tmp_path, monkeypatch, labels, expected):
    import object_eval
    from collections import Counter

    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    app = create_app(model_catalog=lambda: ["fixture-model"])
    run_id, paths = _seed_image_run(app, tmp_path / "data", groups=1)
    run = app.state.runs[run_id]
    n = len(labels) + 1
    for name in ("records", "image_paths", "_source_sha256", "_cleanlab_record_dependencies"):
        run[name] = run[name][:n]
    run["class_names"] = sorted(set(labels + ["dog"]))
    for record, label in zip(run["records"], ["dog"] + labels, strict=True):
        record["label"] = label
    vectors = app.state.raw_embeddings[run_id]["fixture-model"][:n]
    app.state.raw_embeddings[run_id]["fixture-model"] = vectors
    original = object_eval.neighbor_confusion(vectors, ["dog"] + labels, include_neighbors=True)
    base = f"/api/v1/runs/{run_id}/cleanlab"
    with TestClient(app) as client:
        page = client.get(base + "/candidates", params={"model_id": "fixture-model"}).json()
        row = next(i for i in page["candidates"] if i["index"] == 0)
        assert row["consensus"] == expected and row["suggested"] == "cat"
        monkeypatch.setattr(object_eval, "neighbor_confusion", lambda *_a, **_kw: pytest.fail("recomputed"))
        params = dict(model_id="fixture-model", snapshot_id=page["snapshot_id"], ranking_id=page["ranking_id"])
        url = base + "/evidence/" + row["record_id"]
        evidence = client.get(url, params=params).json()
        assert evidence["effective_k"] == len(labels) and evidence["consensus"] == expected
        assert Counter(evidence["vote_counts"]) == Counter(labels)
        assert [i["index"] for i in evidence["voters"]] == original["neighbor_indices"][0].tolist()
        assert all(i["in_vote"] and not i["same_image"] and i["index"] for i in evidence["voters"])
        for key, cls in [("own_examples", "dog"), ("suggested_examples", "cat")]:
            assert [i["index"] for i in evidence[key]] == [j+1 for j, c in enumerate(labels) if c == cls][:5]
        # In the tie/weak fixtures even the cat examples can themselves be candidates.
        if expected == "majority":
            other = evidence["suggested_examples"][0]
            assert other["index"] not in {r["index"] for r in page["candidates"]}
            assert client.get(base + "/evidence/" + other["record_id"], params=params).status_code == 404
        plan = client.post(base + "/batch/preview", json=_batch(page, [row])).json()
        assert plan["can_commit"] == (expected == "majority")
        if expected != "majority":
            assert plan["blockers"][0]["reason"] == "neighbor_consensus_not_majority"
            assert client.post(base + "/batch/commit", json={**_batch(page, [row]),
                "preview_id": plan["preview_id"], "operation_id": "blocked"}).status_code == 409
        saved, _ = _save(client, run_id, row, page, "accept_suggestion")
        assert saved.status_code == (422 if expected == "tie" else 200)
        if expected == "tie":
            assert _save(client, run_id, row, page, "relabel", label="cat")[0].status_code == 200
        paths[0].write_bytes(b"changed")
        assert client.get(url, params=params).status_code == 409


def test_fixture_w1_w5_full_pages_and_boundaries(tmp_path, monkeypatch):
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    app = create_app(model_catalog=lambda: ["fixture-model"])
    run_id, _ = _seed_image_run(app, tmp_path / "data", groups=101)
    base = f"/api/v1/runs/{run_id}/cleanlab"
    with TestClient(app) as client:
        pages = [client.get(base + "/candidates", params={"model_id": "fixture-model", "offset": offset}).json()
                 for offset in (0, 30, 60, 90)]
        page = pages[0]
        rows = [r for p in pages for r in p["candidates"]]
        assert len(set(r["record_id"] for r in rows)) == len(rows) == 101
        assert {p["ranking_id"] for p in pages} == {page["ranking_id"]}
        for items in ([], [rows[0], rows[0]], rows):
            assert client.post(base + "/batch/preview", json=_batch(page, items)).status_code == 422
        body = _batch(page, rows[:100])
        plan = client.post(base + "/batch/preview", json=body).json()
        assert plan["can_commit"] and len(plan["items"]) == 100
        commit = {**body, "preview_id": plan["preview_id"], "operation_id": "batch-of-100"}
        res = client.post(base + "/batch/commit", json=commit)
        assert res.status_code == 200 and len(res.json()["items"]) == 100
        assert client.post(base + "/batch/commit", json=commit).json() == res.json()
        last = client.get(base + "/candidates", params={"model_id": "fixture-model", "status": "unreviewed"}).json()
        assert last["total"] == 1 and last["candidates"][0]["rank"] == 101


@pytest.mark.parametrize("table", [["dog", "cat"], ["cat", "dog", "dog"], ["cat", "dog", " "]])
def test_w3_decision_rejects_ambiguous_taxonomy(tmp_path, monkeypatch, table):
    from test_cleanlab_review_store import _seed_object_run
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    app = create_app(model_catalog=lambda: ["fixture-model"])
    run, *_ = _seed_object_run(app, tmp_path / "data")
    app.state.runs[run]["class_names"] = table
    base = f"/api/v1/runs/{run}/cleanlab"
    with TestClient(app) as client:
        page = client.get(base + "/candidates", params={"model_id": "fixture-model"}).json()
        assert page["valid_labels"] == []
        row = page["candidates"][0]
        assert _save(client, run, row, page, "relabel", label="cat")[0].status_code == 422
        assert client.post(base + "/batch/preview", json=_batch(page, [row], "relabel", label="cat")).status_code == 422


def test_w3_restore_other_model_empty_ranking_replay_and_restart(tmp_path, monkeypatch):
    import numpy as np
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    for attempt in range(2):
        app = create_app(model_catalog=lambda: ["fixture-model", "separated"])
        run, paths = _seed_image_run(app, tmp_path / "data", run_id=f"run-{attempt}", groups=12)
        base = f"/api/v1/runs/{run}/cleanlab"
        app.state.raw_embeddings[run]["separated"] = np.eye(2)[[int(i % 11 == 10) for i in range(132)]]
        with TestClient(app) as client:
            page = client.get(base + "/candidates", params={"model_id": "fixture-model"}).json()
            row = page["candidates"][0]
            key = {"snapshot_id": page["snapshot_id"]}
            uri = base + "/reviews/" + row["record_id"]
            if not attempt:
                assert _save(client, run, row, page, "exclude")[0].status_code == 200
            other = client.get(base + "/candidates", params={"model_id": "separated"}).json()
            assert not other["total"] and other["snapshot_id"] == page["snapshot_id"]
            assert client.get(base + "/candidates", params={"model_id": "separated",
                              "ranking_id": page["ranking_id"]}).status_code == 409
            records = client.get(base + "/reviews", params=key).json()
            assert records["total"] == 1 and records["items"][0]["record_id"] == row["record_id"]
            payload = {**key, "target_revision": 0, "expected_revision": 1, "operation_id": "withdraw-item"}
            response = client.post(uri + "/restore", json=payload)
            assert response.json() == {"review": None, "record_revision": 2}
            history = client.get(uri + "/history", params=key).json()
            assert [i["revision"] for i in history["history"]] == [2, 1, 0]
            if attempt:
                assert row["review"] is None and row["record_revision"] == 2
                assert _save(client, run, row, page, "defer", operation="late")[0].status_code == 409
                assert _save(client, run, row, page, "defer", revision=2, operation="withdraw-item")[0].status_code == 409
                assert _save(client, run, row, page, "defer", revision=2, operation="fresh")[0].status_code == 200
                assert client.post(uri + "/restore", json=payload).status_code == 409
                paths[0].write_bytes(b"new source")
                assert client.get(uri + "/history", params=key).status_code == 409
                assert client.post(uri + "/restore", json={**payload, "expected_revision": 3,
                                   "operation_id": "stale-source"}).status_code == 409


def test_w2_same_image_distinct_neighbor_and_same_filename_elsewhere(tmp_path, monkeypatch):
    from test_cleanlab_review_store import _seed_object_run
    import shutil
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    app = create_app(model_catalog=lambda: ["fixture-model"])
    run, image, _ = _seed_object_run(app, tmp_path / "data")
    (tmp_path / "other").mkdir()
    other = tmp_path / "other" / image.name
    shutil.copyfile(image, other)
    app.state.runs[run]["image_paths"][1] = other
    base = f"/api/v1/runs/{run}/cleanlab"
    with TestClient(app) as client:
        page = client.get(base + "/candidates", params={"model_id": "fixture-model"}).json()
        row = page["candidates"][0]
        params = dict(model_id="fixture-model", snapshot_id=page["snapshot_id"], ranking_id=page["ranking_id"])
        ev = client.get(base + "/evidence/" + row["record_id"], params=params).json()
        assert [v["index"] for v in ev["suggested_examples"]] == list(range(5))
        assert ev["suggested_examples"][0]["same_image"] and not ev["suggested_examples"][1]["same_image"]
        assert all(v["obj_index"] == v["index"] != row["index"] for v in ev["voters"])
        assert len(set(v["record_id"] for v in ev["voters"])) == 10
        assert str(tmp_path) not in str(ev)


@pytest.mark.parametrize("decision", ["accept_suggestion", "keep_original", "relabel", "defer", "exclude"])
def test_w5_cross_page_tamper_and_replay(tmp_path, monkeypatch, decision):
    from concurrent.futures import ThreadPoolExecutor
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    app = create_app(model_catalog=lambda: ["fixture-model"])
    run, sources = _seed_image_run(app, tmp_path / "data")
    base = f"/api/v1/runs/{run}/cleanlab"
    with TestClient(app) as client:
        def get(offset=0):
            return client.get(base + "/candidates", params={"model_id": "fixture-model", "offset": offset}).json()
        page = get()
        rows = [page["candidates"][0], get(30)["candidates"][0]]
        body = _batch(page, rows, decision, **({"label": "cat"} if decision == "relabel" else {}))
        preview, commit = base + "/batch/preview", base + "/batch/commit"
        plan = client.post(preview, json=body).json()
        assert plan["can_commit"] and get()["counts"]["unreviewed"] == 31
        submit = {**body, "preview_id": plan["preview_id"], "operation_id": "issue"}
        for extra in ({"preview_id": "0"*32}, {"ranking_id": "0"*64},
                      {"items": [{**body["items"][0], "suggested_label": "dog"}, body["items"][1]]}):
            assert client.post(commit, json={**submit, **extra}).status_code == 409
        assert client.post(preview, json={**body, "items": [{**body["items"][0],
                           "resolved_label": "cat"}]}).status_code == 422
        if decision == "exclude":
            original = sources[0].read_bytes()
            sources[0].write_bytes(b"changed")
            assert client.post(commit, json=submit).status_code == 409
            sources[0].write_bytes(original)
        assert get()["counts"]["unreviewed"] == 31
        with ThreadPoolExecutor(2) as pool:
            competing = [submit, {**submit, "operation_id": "race"}]
            results = list(pool.map(lambda obj: client.post(commit, json=obj), competing))
        assert sorted(r.status_code for r in results) == [200, 409]
        winner = next(i for i, r in enumerate(results) if r.status_code == 200)
        response = results[winner].json()
        assert client.post(commit, json=competing[winner]).json() == response
        assert get()["counts"][decision] == 2 and get()["counts"]["unreviewed"] == 29
        for offset in (0, 30):
            row = get(offset)["candidates"][0]
            assert row["review"]["revision"] == 1 and row["review"]["decision"] == decision
            assert row["review"]["resolved_label"] == {"accept_suggestion":"cat", "keep_original":"dog",
                                                        "relabel":"cat"}.get(decision)
            versions = client.get(base + "/reviews/" + row["record_id"] + "/history",
                                  params={"snapshot_id": page["snapshot_id"]}).json()["history"]
            assert versions[0]["batch_id"] == response["batch_id"]
        other = _batch(page, page["candidates"][1:3])
        new_plan = client.post(preview, json=other).json()
        assert client.post(commit, json={**other, "preview_id": new_plan["preview_id"],
            "operation_id": competing[winner]["operation_id"]}).status_code == 409
        assert client.post(base + "/reviews/" + row["record_id"] + "/restore", json={
            "snapshot_id": page["snapshot_id"], "expected_revision": 1,
            "operation_id": "withdraw-one", "target_revision": 0}).status_code == 200
        assert client.post(commit, json=competing[winner]).status_code == 409
        assert get()["counts"][decision] == 1


def test_w6_prebuilt_ranking_10000_objects(tmp_path, monkeypatch):
    from collections import Counter
    from time import perf_counter
    import cleanlab_review_store as reviews
    import numpy as np
    import object_eval
    from test_cleanlab_review_store import _seed_object_run, _sha

    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    app = create_app(model_catalog=lambda: ["fixture-model"])
    run_id, image, annotation = _seed_object_run(app, tmp_path / "data")
    run = app.state.runs[run_id]
    n = 10000
    run["records"] = [{**run["records"][i % 12], "index": i, "obj_index": i} for i in range(n)]
    annotation.write_text("".join(f"{item['class_id']} " + " ".join(map(str, item["bbox"])) + "\n"
                                  for item in run["records"]))
    run["_cleanlab_source_dependencies"][0]["sha256"] = _sha(annotation)
    for field in ("_cleanlab_record_dependencies", "image_paths", "_source_sha256"):
        run[field] = [run[field][0]] * n
    app.state.raw_embeddings[run_id]["fixture-model"] = np.ones((n, 2), dtype=np.float32)
    key = (run_id, "fixture-model", 10, 0)
    app.state.label_quality_results[key] = {"classes": ["cat", "dog"], "k": 10}
    app.state.label_quality_full_candidates[key] = [
        {"index": i, "obj_index": i, "bbox": item["bbox"], "filename": image.name,
         "own": "dog", "suggested": "cat", "_neighbor_indices": [0,1,2,3,4,6,7,8,9,10]}
        for i, item in enumerate(run["records"]) if item["label"] == "dog"
    ]
    monkeypatch.setattr(object_eval, "neighbor_confusion", lambda *a, **kw: pytest.fail("recomputed"))
    reads = Counter()
    sha = reviews.sha256_file

    def track(path):
        reads[Path(path).name] += 1
        return sha(path)

    monkeypatch.setattr(reviews, "sha256_file", track)
    with TestClient(app) as client:
        start = perf_counter()
        page = client.get(f"/api/v1/runs/{run_id}/cleanlab/candidates",
                          params={"model_id": "fixture-model", "offset": 30}).json()
        size = {p.name: p.stat().st_size for p in image.parent.iterdir()}
        print("10k GET ms/bytes/hashes", round((perf_counter()-start)*1000), size, reads)
        assert len(page["candidates"]) == 30 and page["ranking_total"] == 1666
        assert reads == {name: 1 for name in size}
        reads.clear()
        start = perf_counter()
        assert _save(client, run_id, page["candidates"][0], page, "exclude")[0].status_code == 200
        print("10k PUT ms/hashes", round((perf_counter()-start)*1000), reads)
        assert reads == {name: 2 for name in size}


@pytest.mark.parametrize("broken", ["box", "image"])
def test_w2_w5_invalid_evidence_blocks_writes(tmp_path, monkeypatch, broken):
    from test_cleanlab_review_store import _seed_object_run, _sha
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    app = create_app(model_catalog=lambda: ["fixture-model"])
    run_id, image, _ = _seed_object_run(app, tmp_path / "data")
    run = app.state.runs[run_id]
    if broken == "image":
        image.write_bytes(b"unreadable")
        run["_source_sha256"] = [_sha(image)] * len(run["records"])
    else:
        run["records"][5]["bbox"] = [0.5,0.5,0,0]
    base = f"/api/v1/runs/{run_id}/cleanlab"
    with TestClient(app) as client:
        page = client.get(base + "/candidates", params={"model_id":"fixture-model"}).json()
        row = next(r for r in page["candidates"] if r["index"] == 5)
        plan = client.post(base + "/batch/preview", json=_batch(page, page["candidates"], "exclude")).json()
        assert not plan["can_commit"] and plan["blockers"]
        rejected, _ = _save(client, run_id, row, page, "exclude")
        assert rejected.status_code == 422
        assert not app.state.cleanlab_review_store.list_snapshot(page["snapshot_id"])
