from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from threading import Event

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from cleanlab_review_store import CleanLabReviewStore, CleanLabStoreConflict, review_identity
from react_web_shell import create_app


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _seed_image_run(application, root: Path, *, run_id: str = "run-image", groups: int = 31):
    root.mkdir(parents=True, exist_ok=True)
    records = []
    paths = []
    source_hashes = []
    vectors = []
    for group in range(groups):
        vector = np.zeros(groups, dtype=np.float32)
        vector[group] = 1.0
        for member in range(11):
            label = "dog" if member == 10 else "cat"
            path = root / f"image-{group:02}-{member:02}.png"
            Image.new("RGB", (16, 12), (group, member, 80)).save(path)
            records.append({"index": len(records), "filename": path.name, "label": label, "split": "train"})
            paths.append(path)
            source_hashes.append(_sha(path))
            vectors.append(vector.copy())
    application.state.runs[run_id] = {
        "records": records,
        "image_paths": paths,
        "_source_sha256": source_hashes,
        "_cleanlab_record_dependencies": [[] for _ in records],
        "_cleanlab_source_dependencies": [],
        "unit": "image",
        "mode": "classifier",
        "class_names": ["cat", "dog"],
    }
    application.state.current_run_id = run_id
    application.state.raw_embeddings[run_id] = {"fixture-model": np.asarray(vectors, dtype=np.float32)}
    return run_id, paths


def _seed_object_run(application, root: Path, *, run_id: str = "run-object"):
    root.mkdir(parents=True, exist_ok=True)
    image = root / "objects.png"
    annotation = root / "objects.txt"
    taxonomy = root / "classes.txt"
    if not image.exists():
        Image.new("RGB", (200, 100), (20, 80, 140)).save(image)
    if not annotation.exists():
        annotation.write_text("\n".join(
            f"{0 if index % 6 != 5 else 1} {(index + 1) / 13:.6f} 0.5 0.08 0.2"
            for index in range(12)
        ), encoding="utf-8")
    if not taxonomy.exists():
        taxonomy.write_text("cat\ndog\n", encoding="utf-8")
    class_names = taxonomy.read_text(encoding="utf-8").splitlines()
    annotation_dependency = {"path": str(annotation.resolve()), "sha256": _sha(annotation)}
    taxonomy_dependency = {"path": str(taxonomy.resolve()), "sha256": _sha(taxonomy)}
    records = []
    vectors = []
    for index in range(12):
        group = index // 6
        label = "dog" if index % 6 == 5 else "cat"
        records.append({
            "index": index, "filename": image.name, "label": label, "split": "train",
            "class_id": class_names.index(label),
            "bbox": [(index + 1) / 13, 0.5, 0.08, 0.2], "obj_index": index,
        })
        vector = [1.0, 0.0] if group == 0 else [0.0, 1.0]
        vectors.append(vector)
    application.state.runs[run_id] = {
        "records": records,
        "image_paths": [image] * len(records),
        "_source_sha256": [_sha(image)] * len(records),
        "_cleanlab_record_dependencies": [[annotation_dependency] for _ in records],
        "_cleanlab_source_dependencies": [annotation_dependency, taxonomy_dependency],
        "unit": "object",
        "mode": "detector",
        "class_names": class_names,
    }
    application.state.current_run_id = run_id
    application.state.raw_embeddings[run_id] = {"fixture-model": np.asarray(vectors, dtype=np.float32)}
    return run_id, image, annotation


def _save(client, run_id: str, candidate: dict, page: dict, decision: str, *, revision=0, operation="op-1", label=None):
    body = {
        "model_id": "fixture-model",
        "snapshot_id": page["snapshot_id"],
        "expected_revision": revision,
        "operation_id": operation,
        "decision": decision,
        "suggested_label": candidate["suggested"],
    }
    if label is not None:
        body["label"] = label
    return client.put(
        f"/api/v1/runs/{run_id}/cleanlab/reviews/{candidate['record_id']}", json=body,
    ), body


def test_record_identity_distinguishes_same_filename_in_different_folders(tmp_path: Path):
    left = tmp_path / "left" / "same.png"
    right = tmp_path / "right" / "same.png"
    left.parent.mkdir()
    right.parent.mkdir()
    Image.new("RGB", (16, 12), (20, 80, 140)).save(left)
    Image.new("RGB", (16, 12), (20, 80, 140)).save(right)
    digest = _sha(left)
    assert _sha(right) == digest
    run = {
        "records": [
            {"index": 0, "filename": "same.png", "label": "cat", "split": "train"},
            {"index": 1, "filename": "same.png", "label": "cat", "split": "train"},
        ],
        "image_paths": [left, right],
        "_source_sha256": [digest, digest],
        "_cleanlab_record_dependencies": [[], []],
        "_cleanlab_source_dependencies": [],
        "unit": "image", "mode": "classifier", "class_names": ["cat"],
    }
    identity = review_identity(run)
    assert identity is not None
    assert len(identity["record_ids"]) == 2


def test_cleanlab_r1_public_run_hides_private_source_dependencies_and_rejects_stale_review(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    application = create_app(model_catalog=lambda: ["fixture-model"])
    run_id, _image, annotation = _seed_object_run(application, tmp_path / "dataset")
    application.state.runs[run_id]["_cleanlab_source_version"] = "private-version-token"
    with TestClient(application) as client:
        public_run = client.get(f"/api/v1/runs/{run_id}")
        assert public_run.status_code == 200, public_run.text
        assert not any(key.startswith("_") for key in public_run.json())
        assert "image_paths" not in public_run.json()
        assert str(tmp_path) not in public_run.text

        quality = client.post(f"/api/v1/runs/{run_id}/label-quality", json={
            "model_id": "fixture-model", "k": 5,
        })
        assert quality.status_code == 200, quality.text
        page = client.get(f"/api/v1/runs/{run_id}/cleanlab/candidates", params={
            "model_id": "fixture-model",
        })
        assert page.status_code == 200, page.text
        first = page.json()["candidates"][0]
        saved, body = _save(client, run_id, first, page.json(), "accept_suggestion")
        assert saved.status_code == 200, saved.text

        for response in (public_run, quality, page, saved):
            assert str(tmp_path) not in response.text
            assert "_cleanlab_" not in response.text and "private-version-token" not in response.text
        assert first["filename"] == _image.name and first["bbox"]
        assert public_run.json()["records"][first["index"]]["bbox"] == first["bbox"]
        annotation.write_text(annotation.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        stale_page = client.get(f"/api/v1/runs/{run_id}/cleanlab/candidates", params={
            "model_id": "fixture-model",
        })
        assert stale_page.status_code == 409
        stale_write = client.put(
            f"/api/v1/runs/{run_id}/cleanlab/reviews/{first['record_id']}", json=body,
        )
        assert stale_write.status_code == 409


def test_cleanlab_r2_label_readback_invalidates_all_rankings_and_blocks_late_computation(
    tmp_path: Path, monkeypatch,
):
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("LV_OUTPUT_DIR", str(tmp_path / "output"))
    monkeypatch.setenv("CIM_LOG_DIR", str(tmp_path / "labeling-inbox"))
    application = create_app(model_catalog=lambda: ["fixture-model", "fixture-model-2"])
    run_id, paths = _seed_image_run(application, tmp_path / "dataset", groups=4)
    application.state.raw_embeddings[run_id]["fixture-model-2"] = application.state.raw_embeddings[run_id]["fixture-model"].copy()

    import object_eval

    entered_slow_ranking = Event()
    release_slow_ranking = Event()
    original_neighbor_confusion = object_eval.neighbor_confusion

    def delayed_neighbor_confusion(embeddings, labels, *, k=10, include_neighbors=False):
        if k == 7:
            entered_slow_ranking.set()
            if not release_slow_ranking.wait(timeout=5):
                raise TimeoutError("timed out waiting to release the delayed ranking")
        return original_neighbor_confusion(embeddings, labels, k=k, include_neighbors=include_neighbors)

    monkeypatch.setattr(object_eval, "neighbor_confusion", delayed_neighbor_confusion)
    with TestClient(application) as client:
        old_pages = {}
        for model_id in ("fixture-model", "fixture-model-2"):
            for k in (5, 10):
                summary = client.post(f"/api/v1/runs/{run_id}/label-quality", json={
                    "model_id": model_id, "k": k,
                })
                assert summary.status_code == 200, summary.text
                assert summary.json()["mismatch_count"] == 4
                if k == 10:
                    page = client.get(f"/api/v1/runs/{run_id}/cleanlab/candidates", params={
                        "model_id": model_id,
                    })
                    assert page.status_code == 200, page.text
                    old_pages[model_id] = page.json()
        target = old_pages["fixture-model"]["candidates"][0]
        saved, _old_body = _save(client, run_id, target, old_pages["fixture-model"], "accept_suggestion")
        assert saved.status_code == 200, saved.text

        with ThreadPoolExecutor(max_workers=1) as executor:
            slow_result = executor.submit(
                client.post,
                f"/api/v1/runs/{run_id}/label-quality",
                json={"model_id": "fixture-model", "k": 7},
            )
            assert entered_slow_ranking.wait(timeout=3), "slow label-quality calculation never started"

            application.state.curation_store.add([{
                "path": str(paths[10]), "filename": paths[10].name, "label": "dog",
                "split": "train", "source": "manual",
            }])
            item_id = application.state.curation_store.list_items()[0]["id"]
            sent = client.post("/api/v1/curation/labeling-handoff/send", json={"item_ids": [item_id]})
            assert sent.status_code == 201, sent.text
            handoff_id = sent.json()["handoff_id"]
            handoff_dir = tmp_path / "labeling-inbox" / "lv_labeling_handoff" / handoff_id
            spec = json.loads((handoff_dir / "_handoff.json").read_text(encoding="utf-8"))
            sidecar = handoff_dir / "images" / Path(spec["items"][0]["image"]).with_suffix(".json").name
            sidecar.write_text(json.dumps({
                "shapes": [{"label": "cat"}], "annotator": "r2-test",
            }), encoding="utf-8")
            readback = client.post(
                f"/api/v1/labeling/handoffs/{handoff_id}/readback", json={"run_id": run_id},
            )
            assert readback.status_code == 200, readback.text
            assert readback.json()["n_changed"] == 1
            assert not any(key[0] == run_id for key in application.state.label_quality_results)
            assert not any(key[0] == run_id for key in application.state.label_quality_full_candidates)
            release_slow_ranking.set()
            late = slow_result.result(timeout=8)
            assert late.status_code == 409
            assert late.json()["code"] == "STALE_LABEL_QUALITY_SOURCE"

        for model_id in ("fixture-model", "fixture-model-2"):
            summary_5 = client.post(f"/api/v1/runs/{run_id}/label-quality", json={
                "model_id": model_id, "k": 5,
            })
            summary_10 = client.post(f"/api/v1/runs/{run_id}/label-quality", json={
                "model_id": model_id, "k": 10,
            })
            assert summary_5.status_code == summary_10.status_code == 200
            assert summary_5.json()["counts"] == summary_10.json()["counts"] == [41, 3]
            assert summary_5.json()["mismatch_count"] == summary_10.json()["mismatch_count"] == 3
            current = client.get(f"/api/v1/runs/{run_id}/cleanlab/candidates", params={
                "model_id": model_id,
            })
            assert current.status_code == 200
            assert current.json()["total"] == 3
            assert current.json()["snapshot_id"] != old_pages[model_id]["snapshot_id"]
            assert [row["index"] for row in current.json()["candidates"]] == [21, 32, 43]
            assert all(row["review"] is None for row in current.json()["candidates"])
            assert [row["index"] for row in summary_5.json()["candidates"]] == [21, 32, 43]
            stale_write = client.put(
                f"/api/v1/runs/{run_id}/cleanlab/reviews/{target['record_id']}",
                json={
                    "model_id": model_id, "snapshot_id": old_pages[model_id]["snapshot_id"],
                    "expected_revision": 0, "operation_id": "r2-stale-write",
                    "decision": "accept_suggestion", "suggested_label": target["suggested"],
                },
            )
            assert stale_write.status_code == 409


def test_cleanlab_api_preserves_top_30_and_paginates_complete_stable_ranking(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    application = create_app(model_catalog=lambda: ["fixture-model"])
    run_id, _paths = _seed_image_run(application, tmp_path / "images")
    with TestClient(application) as client:
        old = client.post(f"/api/v1/runs/{run_id}/label-quality", json={"model_id": "fixture-model"})
        assert old.status_code == 200, old.text
        assert old.json()["mismatch_count"] == 31
        assert len(old.json()["candidates"]) == 30
        first = client.get(f"/api/v1/runs/{run_id}/cleanlab/candidates", params={
            "model_id": "fixture-model", "offset": 0, "limit": 30,
        })
        assert first.status_code == 200, first.text
        second = client.get(f"/api/v1/runs/{run_id}/cleanlab/candidates", params={
            "model_id": "fixture-model", "offset": 30, "limit": 30,
        })
        assert second.status_code == 200, second.text
        first_json, second_json = first.json(), second.json()
        assert first_json["total"] == second_json["total"] == 31
        assert len(first_json["candidates"]) == 30
        assert len(second_json["candidates"]) == 1
        ids = [item["index"] for item in first_json["candidates"] + second_json["candidates"]]
        assert ids == [group * 11 + 10 for group in range(31)]
        assert len({item["record_id"] for item in first_json["candidates"] + second_json["candidates"]}) == 31
        assert first_json["snapshot_id"] == second_json["snapshot_id"]
        assert str(tmp_path) not in first.text
        assert [item["index"] for item in old.json()["candidates"]] == ids[:30]
        assert first_json["first_unreviewed_offset"] == 0
        assert client.get(f"/api/v1/runs/{run_id}/cleanlab/candidates", params={
            "model_id": "fixture-model", "offset": -1,
        }).status_code == 422
        assert client.get(f"/api/v1/runs/{run_id}/cleanlab/candidates", params={
            "model_id": "fixture-model", "limit": 31,
        }).status_code == 422


def test_cleanlab_four_decisions_revision_conflict_and_idempotent_retry(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    application = create_app(model_catalog=lambda: ["fixture-model"])
    run_id, _paths = _seed_image_run(application, tmp_path / "images", groups=4)
    with TestClient(application) as client:
        page = client.get(f"/api/v1/runs/{run_id}/cleanlab/candidates", params={"model_id": "fixture-model"}).json()
        assert page["total"] == 4
        actions = [
            ("accept_suggestion", None, "cat"),
            ("keep_original", None, "dog"),
            ("relabel", "cat", "cat"),
            ("defer", None, None),
        ]
        for index, invalid in enumerate(("", "  ", "not-in-taxonomy")):
            rejected, _ = _save(client, run_id, page["candidates"][0], page, "relabel",
                                operation=f"invalid-{index}", label=invalid)
            assert rejected.status_code == 422, rejected.text
        for candidate, (decision, label, resolved) in zip(page["candidates"], actions, strict=True):
            response, body = _save(client, run_id, candidate, page, decision, operation=f"save-{decision}", label=label)
            assert response.status_code == 200, response.text
            review = response.json()["review"]
            assert review["decision"] == decision
            assert review["resolved_label"] == resolved
            assert review["revision"] == 1
            assert datetime.fromisoformat(review["updated_at"]).tzinfo is not None
            retry = client.put(
                f"/api/v1/runs/{run_id}/cleanlab/reviews/{candidate['record_id']}", json=body,
            )
            assert retry.status_code == 200, retry.text
            assert retry.json()["review"] == review
            if decision == "accept_suggestion":
                first_request = body

        reviewed = client.get(f"/api/v1/runs/{run_id}/cleanlab/candidates", params={"model_id": "fixture-model"}).json()
        assert reviewed["first_unreviewed_offset"] is None
        assert [row["review"]["decision"] for row in reviewed["candidates"]] == [row[0] for row in actions]
        bad_relabel, _ = _save(client, run_id, page["candidates"][0], page, "relabel", operation="bad-own", label="dog")
        assert bad_relabel.status_code == 422
        missing_relabel, _ = _save(client, run_id, page["candidates"][0], page, "relabel", operation="missing-label")
        assert missing_relabel.status_code == 422
        extra_label = client.put(
            f"/api/v1/runs/{run_id}/cleanlab/reviews/{page['candidates'][0]['record_id']}",
            json={"model_id": "fixture-model", "snapshot_id": page["snapshot_id"], "expected_revision": 0,
                  "operation_id": "extra-label", "decision": "defer", "suggested_label": "cat", "label": None},
        )
        assert extra_label.status_code == 422

        candidate = page["candidates"][0]
        newer, newer_body = _save(client, run_id, candidate, page, "keep_original", revision=1, operation="newer-save")
        assert newer.status_code == 200, newer.text
        stale, _ = _save(client, run_id, candidate, page, "accept_suggestion", revision=0, operation="stale-write")
        assert stale.status_code == 409
        stale_replay = client.put(
            f"/api/v1/runs/{run_id}/cleanlab/reviews/{candidate['record_id']}",
            json={**newer_body, "expected_revision": 0, "operation_id": "save-accept_suggestion"},
        )
        assert stale_replay.status_code == 409
        late_retry = client.put(
            f"/api/v1/runs/{run_id}/cleanlab/reviews/{candidate['record_id']}", json=first_request,
        )
        assert late_retry.status_code == 409
        current = client.get(f"/api/v1/runs/{run_id}/cleanlab/candidates",
                             params={"model_id": "fixture-model"}).json()
        assert current["candidates"][0]["review"] == newer.json()["review"]


def test_cleanlab_isolates_objects_persists_across_worker_and_rejects_changed_annotations(tmp_path: Path, monkeypatch):
    cache = tmp_path / "cache"
    monkeypatch.setenv("LV_CACHE_DIR", str(cache))
    app_one = create_app(model_catalog=lambda: ["fixture-model"])
    run_one, image, annotation = _seed_object_run(app_one, tmp_path / "dataset")
    taxonomy = annotation.with_name("classes.txt")
    image_before, annotation_before, taxonomy_before = _sha(image), _sha(annotation), _sha(taxonomy)
    with TestClient(app_one) as client:
        page = client.get(f"/api/v1/runs/{run_one}/cleanlab/candidates", params={"model_id": "fixture-model"})
        assert page.status_code == 200, page.text
        first_page = page.json()
        assert first_page["total"] == 2
        left, right = first_page["candidates"]
        assert left["filename"] == right["filename"] == image.name
        assert left["obj_index"] != right["obj_index"]
        saved, _body = _save(client, run_one, left, first_page, "accept_suggestion")
        assert saved.status_code == 200, saved.text
        after = client.get(f"/api/v1/runs/{run_one}/cleanlab/candidates", params={"model_id": "fixture-model"}).json()
        by_id = {candidate["record_id"]: candidate for candidate in after["candidates"]}
        assert by_id[left["record_id"]]["review"]["decision"] == "accept_suggestion"
        assert by_id[right["record_id"]]["review"] is None

    app_two = create_app(model_catalog=lambda: ["fixture-model"])
    run_two, _image_two, _annotation_two = _seed_object_run(app_two, tmp_path / "dataset", run_id="different-run-id")
    assert run_two != run_one
    with TestClient(app_two) as client:
        restored = client.get(f"/api/v1/runs/{run_two}/cleanlab/candidates", params={"model_id": "fixture-model"})
        assert restored.status_code == 200, restored.text
        restored_rows = restored.json()["candidates"]
        restored_left = next(row for row in restored_rows if row["record_id"] == left["record_id"])
        assert restored.json()["snapshot_id"] == first_page["snapshot_id"]
        assert restored_left["review"]["decision"] == "accept_suggestion"
        assert _sha(image) == image_before
        assert _sha(annotation) == annotation_before
        assert _sha(taxonomy) == taxonomy_before
        annotation.write_text("\n".join(reversed(annotation.read_text(encoding="utf-8").splitlines())), encoding="utf-8")
        stale = client.get(f"/api/v1/runs/{run_two}/cleanlab/candidates", params={"model_id": "fixture-model"})
        assert stale.status_code == 409
        assert stale.json()["code"] == "CLEANLAB_STALE_SOURCE"
        stale_save, _ = _save(client, run_two, left, first_page, "accept_suggestion", operation="changed-annotation")
        assert stale_save.status_code == 409
        assert stale_save.json()["code"] == "CLEANLAB_STALE_SOURCE"

    app_three = create_app(model_catalog=lambda: ["fixture-model"])
    run_three, _image_three, _annotation_three = _seed_object_run(app_three, tmp_path / "dataset", run_id="updated-source-run")
    with TestClient(app_three) as client:
        current = client.get(f"/api/v1/runs/{run_three}/cleanlab/candidates", params={"model_id": "fixture-model"})
        assert current.status_code == 200, current.text
        assert current.json()["snapshot_id"] != first_page["snapshot_id"]
        assert all(item["review"] is None for item in current.json()["candidates"])
        taxonomy.write_text("cat\ndog\nbird\n", encoding="utf-8")
        stale_taxonomy = client.get(f"/api/v1/runs/{run_three}/cleanlab/candidates", params={"model_id": "fixture-model"})
        assert stale_taxonomy.status_code == 409
        assert stale_taxonomy.json()["code"] == "CLEANLAB_STALE_SOURCE"
        blocked, _ = _save(client, run_three, current.json()["candidates"][0], current.json(),
                           "keep_original", operation="changed-taxonomy")
        assert blocked.status_code == 409 and blocked.json()["code"] == "CLEANLAB_STALE_SOURCE"

    app_four = create_app(model_catalog=lambda: ["fixture-model"])
    run_four, _image_four, _annotation_four = _seed_object_run(app_four, tmp_path / "dataset", run_id="updated-taxonomy-run")
    with TestClient(app_four) as client:
        current_taxonomy = client.get(f"/api/v1/runs/{run_four}/cleanlab/candidates", params={"model_id": "fixture-model"})
        assert current_taxonomy.status_code == 200, current_taxonomy.text
        assert current_taxonomy.json()["snapshot_id"] != current.json()["snapshot_id"]
        with Image.open(image) as source:
            updated_image = source.copy()
        updated_image.putpixel((0, 0), (255, 0, 0))
        updated_image.save(image)
        stale_image = client.get(f"/api/v1/runs/{run_four}/cleanlab/candidates", params={"model_id": "fixture-model"})
        assert stale_image.status_code == 409
        assert stale_image.json()["code"] == "CLEANLAB_STALE_SOURCE"
        stale_image_save, _ = _save(
            client, run_four, current_taxonomy.json()["candidates"][0], current_taxonomy.json(),
            "accept_suggestion", operation="changed-image",
        )
        assert stale_image_save.status_code == 409
        assert stale_image_save.json()["code"] == "CLEANLAB_STALE_SOURCE"


def test_review_store_rolls_back_on_failure_and_serializes_competing_writes(tmp_path: Path):
    store = CleanLabReviewStore(tmp_path / "reviews.sqlite3")
    with store._connect() as connection:
        connection.execute("""
            CREATE TRIGGER fail_operation BEFORE INSERT ON operations
            BEGIN SELECT RAISE(FAIL, 'forced operation log failure'); END
        """)
    values = dict(
        snapshot_id="a" * 64, record_id="b" * 64, expected_revision=0, operation_id="same-operation",
        decision="accept_suggestion", original_label="dog", suggested_label="cat",
        resolved_label="cat", model_id="fixture-model", k=10,
    )
    with pytest.raises(Exception):
        store.save(**values)
    assert store.get("a" * 64, "b" * 64) is None
    with store._connect() as connection:
        connection.execute("DROP TRIGGER fail_operation")
    saved = store.save(**values)
    assert saved["revision"] == 1
    assert store.save(**values) == saved

    def compete(operation_id: str):
        return store.save(**{**values, "expected_revision": 1, "operation_id": operation_id, "decision": "defer", "resolved_label": None})

    with ThreadPoolExecutor(max_workers=2) as executor:
        outcomes = list(executor.map(lambda operation_id: _save_outcome(compete, operation_id), ("race-a", "race-b")))
    assert sorted(outcomes) == ["conflict", "saved"]
    with pytest.raises(CleanLabStoreConflict):
        store.save(**{**values, "decision": "keep_original", "resolved_label": "dog"})


def _save_outcome(callback, operation_id: str) -> str:
    try:
        callback(operation_id)
        return "saved"
    except CleanLabStoreConflict:
        return "conflict"
