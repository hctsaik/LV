"""Review queues must remain traceable to the original kNN suggestion."""
from cleanlab_priority import class_threshold, prioritize
from fastapi.testclient import TestClient
from react_web_shell import create_app
from test_cleanlab_review_store import _seed_image_run
from test_cleanlab_workspace import _batch


def test_class_support_is_bounded_and_stricter_for_small_or_noisy_classes():
    assert 50 < class_threshold(1000, 1) < class_threshold(2, 1) < class_threshold(2, 0) <= 80
    assert class_threshold(10, 0.25) == 70


def test_primary_vote_and_strict_model_majority_with_abstentions_and_ties():
    quality = dict(classes=["A"], counts=[10], confusion=[[0.25]])
    models = {m: quality for m in "abc"}

    def row(i, share=0.7, suggested="B"):
        return dict(index=i, own="A", suggested=suggested, suggested_frac=share)

    rankings = {
        "a": [row(0), row(1), row(2, 0.5), row(3), row(4, 0.6), row(5)],
        "b": [row(0), row(1, suggested="C"), row(2), row(3), row(4)],
        "c": [row(1, 0.5), row(2), row(3)],
    }
    rows, info = prioritize("a", "consensus_adaptive", models, rankings)
    assert [r["index"] for r in rows] == [3, 0]
    assert rows[1]["model_votes"][2]["share"] is None
    assert info["required"] == 2 and info["classes"][0]["after"] == 2
    assert "model_votes" not in rankings["a"][0]
    rows, _ = prioritize("a", "consensus", models, rankings)
    assert [r["index"] for r in rows] == [3, 0, 4]
    rows, _ = prioritize("a", "adaptive", {"a": quality}, {"a": rankings["a"]})
    assert [r["index"] for r in rows] == [0, 1, 3, 5]


def test_priority_paging_evidence_batch_persistence_and_stale_rankings(tmp_path, monkeypatch):
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    app = create_app(model_catalog=lambda: ["fixture-model", "second"])
    run_id, paths = _seed_image_run(app, tmp_path / "input", groups=31)
    base = f"/api/v1/runs/{run_id}/cleanlab"
    url = base + "/candidates"
    params = dict(model_id="fixture-model", ranking_source="consensus_adaptive")
    with TestClient(app) as client:
        assert client.get(url, params=params).status_code == 422
        features = app.state.raw_embeddings[run_id]
        features["second"] = features["fixture-model"].copy()
        page = client.get(url, params=params).json()
        assert page["priority"]["models"] == ["fixture-model", "second"]
        assert page["total"] == 31
        first = page["candidates"][0]
        assert first["agreeing_models"] == 2 and "_neighbor_indices" not in first
        key = dict(**params, ranking_id=page["ranking_id"])
        last = client.get(url, params=dict(**key, offset=30)).json()["candidates"]
        assert [row["rank"] for row in last] == [31]
        evidence = client.get(base + "/evidence/" + first["record_id"],
                              params=dict(**key, snapshot_id=page["snapshot_id"]))
        assert evidence.status_code == 200 and evidence.json()["effective_k"] == 10
        save = base + "/reviews/" + first["record_id"]
        body = dict(**params, suggested_label=first["suggested"], snapshot_id=page["snapshot_id"],
                    decision="keep_original", expected_revision=0, operation_id="priority-save")
        assert client.put(save, json=body).status_code == 409
        assert client.put(save, json=dict(**body, ranking_id=page["ranking_id"])).status_code == 200
        batch = _batch(page, last, ranking_source=params["ranking_source"])
        preview = client.post(base + "/batch/preview", json=batch).json()
        commit = dict(**batch, preview_id=preview["preview_id"], operation_id="priority-batch")
        assert client.post(base + "/batch/commit", json=commit).status_code == 200
        baseline = client.get(url, params={"model_id": "fixture-model"}).json()
        assert baseline["ranking_id"] != page["ranking_id"]
        assert baseline["counts"]["accept_suggestion"] == baseline["counts"]["keep_original"] == 1
        assert baseline["candidates"][0]["review"]["ranking_source"] == "consensus_adaptive"
        assert "model_votes" not in baseline["candidates"][0]
        assert client.get(url, params={**key, "ranking_source": "adaptive"}).status_code == 409
        features["third"] = features["second"].copy()
        assert client.get(url, params=key).status_code == 409
        paths[0].write_bytes(b"changed")
        assert client.get(url, params=params).status_code == 409
