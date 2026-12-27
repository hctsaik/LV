"""Review queues must remain traceable to the original kNN suggestion."""
import numpy as np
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
    assert [r["index"] for r in rows] == [3, 0, 1, 2, 4, 5]
    assert [r["is_priority"] for r in rows] == [True, True, False, False, False, False]
    assert rows[3]["agreeing_models"] == 2  # The primary model tied.
    assert rows[4]["mean_support"] == 0.7 and rows[4]["agreeing_models"] == 1
    assert rows[1]["model_votes"][2]["share"] is None
    assert info["required"] == 2 and info["classes"][0]["after"] == 2
    assert "model_votes" not in rankings["a"][0]
    rows, info = prioritize("a", "consensus", models, rankings)
    assert [r["index"] for r in rows] == [3, 0, 4, 1, 2, 5]
    assert info["after"] == 3
    rows, info = prioritize("a", "adaptive", {"a": quality}, {"a": rankings["a"]})
    assert [r["index"] for r in rows] == [0, 1, 3, 5, 2, 4]
    assert info["after"] == 4


def test_no_agreement_retains_every_candidate_in_primary_order():
    quality = dict(classes=["A"], counts=[4], confusion=[[0.0]])
    base = [dict(index=i, own="A", suggested="B", suggested_frac=0.5) for i in (9, 7, 2)]
    for source in ("adaptive", "consensus", "consensus_adaptive"):
        models = ["a"] if source == "adaptive" else ["a", "b"]
        rows, info = prioritize("a", source, dict.fromkeys(models, quality),
                                {m: base if m == "a" else [] for m in models})
        assert [r["index"] for r in rows] == [9, 7, 2]
        assert not any(row["is_priority"] for row in rows)
        assert all(row["mean_support"] == row["agreeing_models"] == 0 for row in rows)
        assert info["before"] == 3 and info["after"] == 0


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
        # All but the first outlier still have a strict majority in both models.
        # Give ten outliers a secondary shared direction, and the first only that direction.
        second = np.pad(features["fixture-model"], ((0, 0), (0, 1)))
        second[21:121:11, -1] = 1
        second[10] = 0
        second[10, -1] = 1
        features["second"] = second
        page = client.get(url, params=params).json()
        assert page["priority"]["models"] == ["fixture-model", "second"]
        assert page["total"] == page["ranking_total"] == page["counts"]["unreviewed"] == 31
        assert page["priority"]["after"] == 30
        assert all(row["is_priority"] for row in page["candidates"])
        first = page["candidates"][0]
        assert first["agreeing_models"] == 2 and "_neighbor_indices" not in first
        key = dict(**params, ranking_id=page["ranking_id"])
        last = client.get(url, params=dict(**key, offset=30)).json()["candidates"]
        assert [row["rank"] for row in last] == [31]
        assert last[0]["index"] == 10 and not last[0]["is_priority"]
        assert last[0]["model_votes"][1]["share"] is None
        match = client.get(url, params=dict(**key, q=last[0]["filename"])).json()
        assert match["candidates"] == last and match["total"] == 1 and match["ranking_total"] == 31
        evidence = client.get(base + "/evidence/" + last[0]["record_id"],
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
        assert baseline["candidates"][0]["review"]["decision"] == "accept_suggestion"
        kept = client.get(url, params=dict(model_id="fixture-model", status="keep_original")).json()
        assert kept["total"] == 1 and kept["candidates"][0]["record_id"] == first["record_id"]
        assert kept["candidates"][0]["review"]["decision"] == "keep_original"
        assert "model_votes" not in baseline["candidates"][0]
        assert client.get(url, params={**key, "ranking_source": "adaptive"}).status_code == 409
        features["third"] = features["second"].copy()
        assert client.get(url, params=key).status_code == 409
        paths[0].write_bytes(b"changed")
        assert client.get(url, params=params).status_code == 409
