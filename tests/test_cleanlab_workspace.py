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
    assert history[0]["restorable"] is False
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


def test_w3_history_restore_and_monotonic_unreviewed_revision(tmp_path: Path):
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


def test_w1_filtered_counts_rank_and_after_rank_and_w2_evidence(tmp_path: Path, monkeypatch):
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
             [("accept_suggestion", None), ("defer", None), ("keep_original", None), ("relabel", "fox"), ("exclude", None)], strict=True):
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
        assert filtered["counts"]["unreviewed"] == 25 and filtered["counts"]["defer"] == 2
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
