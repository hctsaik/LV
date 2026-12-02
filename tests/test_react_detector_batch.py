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
