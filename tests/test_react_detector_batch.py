"""Pinned detector batch jobs, evidence controls, and real image provenance."""
from __future__ import annotations

import time

import pytest

from test_react_detector_attribution import RUNTIME, _json, _live_api, _new_case, make_yolov8_checkpoint


def _wait_batch(client, path, condition):
    deadline = time.monotonic() + 60
    batch = None
    while time.monotonic() < deadline:
        batch = _json(client.get(path))
        if condition(batch):
            return batch
        if batch["state"] not in {"queued", "running"}:
            break
        time.sleep(.06)
    pytest.fail(f"Batch never reached requested state: {batch}")


def test_failed_legacy_batch_retries_only_failed_and_unscheduled(tmp_path, monkeypatch):
    from investigation_jobs import JobStore
    import react_detector_batch as batch

    store = JobStore(tmp_path)
    planned = [{"case_id": "case", "item_id": key, "target_identity": "same"}
               for key in ("success", "failure", "unscheduled")]
    good = store.submit("gradcam", planned[0], "good", context={"case_id": "case"})
    bad = store.submit("gradcam", planned[1], "bad", context={"case_id": "case"})
    store._update(good["id"], {"state": "succeeded"}, expected_states={"queued"})
    store._update(bad["id"], {"state": "failed"}, expected_states={"queued"})
    parent = store.submit("batch_gradcam", {"items": planned}, "parent", context={"case_id": "case"})
    parent = store._update(parent["id"], {"state": "failed"}, expected_states={"queued"})
    manager = type("Manager", (), {"store": store})()
    monkeypatch.setattr(batch.detector, "resolve_target", lambda case, item_id: ({"id": item_id}, {}, None, {}))
    monkeypatch.setattr(batch.detector, "target_identity", lambda item, source: "same")
    monkeypatch.setattr(batch, "submit", lambda manager, case, registry, items, fractions, **kwargs: {"items": items, **kwargs})
    result = batch.retry(manager, parent, {}, None)
    assert result["items"] == ["failure", "unscheduled"]
    assert store.get(good["id"])["state"] == "succeeded"


def test_legacy_batch_preserves_each_targets_settings_and_mask(tmp_path, monkeypatch):
    from investigation_jobs import JobStore
    from fp_case_store import FalsePositiveCaseStore
    import react_detector_batch as batch
    from test_react_detector_attribution import png_bytes

    store = JobStore(tmp_path)
    mask = FalsePositiveCaseStore(tmp_path).ingest(png_bytes(mask=True), "mask.png", "reference")
    manager = type("Manager", (), {"store": store, "submit": lambda self, task, payload, key, context: payload})()
    case = {"id": "case"}
    monkeypatch.setattr(batch.detector, "resolve_target", lambda case, item_id: (
        {"id": item_id, "label": "scratch"}, {"id": "source", "sha256": "sha", "size": [96, 48]}, {}, {}))
    monkeypatch.setattr(batch.detector, "target_identity", lambda item, source: "same")
    monkeypatch.setattr(batch, "_checkpoint", lambda *args: ("model-sha", "legacy-8.3.203"))
    monkeypatch.setattr(batch, "snapshot_cohort", lambda *args: {})
    old = {"a": {"seed": 17, "method": "signed", "fractions": [.05], "mask_source": mask},
           "b": {"seed": 19, "fractions": [.1, .25, .5], "randomization": True}}
    result = batch.submit(manager, case, None, ["a", "b"], [.05], legacy_items=old)
    assert result["mixed_settings"]
    first, second = result["items"]
    assert first["settings"]["seed"] == 17 and first["settings"]["method"] == "signed"
    assert first["settings"]["fractions"] == [.05] and first["mask"]["sha256"] == mask["sha256"]
    assert second["settings"]["seed"] == 19 and second["settings"]["randomization"] is True


def test_pinned_batch_cancels_and_retries_only_missing_targets(tmp_path, monkeypatch):
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    model = make_yolov8_checkpoint(tmp_path / "fixture")
    with _live_api(tmp_path) as (client, _pid):
        model_asset = _json(client.post("/api/v1/external-model-assets", params={"filename": model.name},
                                       content=model.read_bytes(), headers={"Content-Type": "application/octet-stream"}), 201)
        sha = model_asset["sha256"]
        inspection = _json(client.post(f"/api/v1/external-model-assets/{sha}/inspect", json={
            "runtime_id": RUNTIME, "trusted": True,
        }))["inspection"]
        profile = _json(client.post("/api/v1/external-model-profiles", json={
            "name": "Batch fixture", "asset_sha256": sha,
            "config": {**inspection["default_config"], "input_size": [256, 256], "threshold": 0., "max_detections": 15},
        }), 201)
        case = _new_case(client, title="同圖兩框")
        other = _new_case(client, title="另一案件")
        case_path = f"/api/v1/fp-cases/{case['id']}"
        collection = case_path + "/detector-attribution/batches"
        inferred = _json(client.post(case_path + "/external-runs", json={
            "expected_revision": case["revision"], "source_id": case["sources"][0]["id"],
            "profile_id": profile["id"], "profile_revision": profile["revision"],
        }), 201)
        case, run = inferred["case"], inferred["run"]
        unique_boxes = {}
        for detection in run["prediction"]["detections"]:
            unique_boxes.setdefault((tuple(detection["box"]), detection["class"]), detection)
        assert len(unique_boxes) >= 2
        region_ids = []
        for detection in list(unique_boxes.values())[:2]:
            bound = _json(client.post(case_path + f"/external-runs/{run['id']}/target", json={
                "expected_revision": case["revision"], "output_index": detection["output_index"], "class_name": detection["class"],
            }))
            item_id = bound["item_id"]
            region_ids.append(item_id)
            case = _json(client.patch(case_path + f"/regions/{item_id}/review", json={
                "expected_revision": bound["case"]["revision"], "verdict": "defect", "reviewer": "fixture analyst",
                "reason": "使用已知合成的瑕疵真值。",
            }))
            declared = _json(client.patch(case_path + f"/regions/{item_id}/detector-attribution/cohort", json={
                "expected_revision": case["revision"], "group_id": "fixture lot", "role": "true_defect",
                "reviewer": "fixture analyst", "reason": "同來源圖與人工核對分類一致。", "verified": True,
            }))
            assert declared["cohort"]["verified"] is True
            case = _json(client.get(case_path))

        context = _json(client.get(collection))
        assert {target["item_id"] for target in context["targets"] if target["available"]} == set(region_ids)
        assert all(target["cohort"]["verified"] for target in context["targets"])
        request = {"expected_revision": case["revision"], "item_ids": region_ids, "fractions": [.1, .25, .5]}
        assert client.post(collection, json={**request, "item_ids": [region_ids[0]] * 2}).status_code == 422
        batch = _json(client.post(collection, json=request), 202)
        path = f"{collection}/{batch['id']}"
        assert client.get(path.replace(case["id"], other["id"])).status_code == 404

        midflight = _wait_batch(client, path, lambda value: value["succeeded"] == 1 and value["state"] in {"queued", "running"})
        retained = next(row for row in midflight["items"] if row["status"] == "succeeded")
        cancelled = _json(client.post(path + "/cancel"))
        assert cancelled["state"] == "partial" and cancelled["succeeded"] == 1
        stopped = next(row for row in cancelled["items"] if row["status"] == "cancelled")
        retry = _json(client.post(path + "/retry"), 202)
        assert retry["id"] == batch["id"]
        complete = _wait_batch(client, path, lambda value: value["state"] == "succeeded")
        latest = {row["item_id"]: row for row in complete["items"]}
        assert latest[retained["item_id"]]["job_id"] == retained["job_id"]
        assert latest[stopped["item_id"]]["job_id"] != stopped["job_id"]
        assert complete["correspondence_support"]["requested_targets"] == 2
        assert complete["correspondence_support"]["matched_targets"] == 2
        assert complete["correspondence_support"]["unique_images"] == 1
        assert {row["source_sha256"] for row in complete["items"]} == {run["image_sha256"]}
        assert complete["summary"]["requested_targets"] == 2
        assert complete["summary"]["measured_targets"] >= 1
        assert complete["cohort_summary"]["verified_images"] == 1
        assert complete["cohort_summary"]["unique_groups"] == 1
        assert complete["cohort_summary"]["partitions"]
        assert all(partition["unique_images"] == 1 for partition in complete["cohort_summary"]["partitions"])
        contrasts = [row for partition in complete["cohort_summary"]["partitions"] for row in partition["contrasts"]["rows"]]
        assert contrasts and all(row["unique_images"] == row["unique_groups"] == 1 for row in contrasts)
        assert complete["summary"]["fractions"]
        assert all(entry["protocol_version"] == 2 for entry in complete["summary"]["fractions"].values())
        assert not _json(client.get(case_path)).get("attributions")
        recorded = _json(client.post(path + "/evidence", json={"expected_revision": case["revision"]}))
        evidence_id = recorded["evidence_id"]
        assert _json(client.get(path))["published_evidence_id"] == evidence_id

    with _live_api(tmp_path) as (client, _pid):
        reopened = _json(client.get(path))
        assert reopened["state"] == "succeeded" and reopened["published_evidence_id"] == evidence_id
        assert reopened["correspondence_support"] == complete["correspondence_support"]
