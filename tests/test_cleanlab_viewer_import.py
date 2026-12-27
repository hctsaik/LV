"""Contract tests using independent Viewer v1 files and a real LV review database."""

import json
from copy import deepcopy
from zipfile import ZipFile

import pytest
from cleanlab_viewer_import import convert
from test_cleanlab_versions import (
    _reopen,
    _save_s1,
    _selection,
    make_inspection,
    url,
)
from test_cleanlab_versions import (
    inspection as inspection,
)


def _write(path, files):
    with ZipFile(path, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, json.dumps(data))


@pytest.fixture(scope="module")
def baseline(tmp_path_factory):
    # All malformed archive cases can share one immutable API response.
    root = tmp_path_factory.mktemp("viewer-s1")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("LV_CACHE_DIR", str(root / "cache"))
        patch.setenv("CIM_LOG_DIR", str(root / "logs"))
        with _reopen(make_inspection(root)) as client:
            return _save_s1(client)


def _exchange(parent, s1):
    manifest = dict(
        kind="cv_image_viewer_selection_evidence",
        version=1,
        coordinates=dict(bbox="normalized_xywh", xyxy="source_pixels_half_open"),
        items=[],
    )
    files = {"selection.json": manifest}
    predictions = []
    for is_b, row in enumerate(s1["items"]):
        name = row["relative"].removeprefix("images/train/")
        tid = ("b" if is_b else "a") * 32
        accepted = ("d" if is_b else "c") * 32
        slot = None if is_b else 0
        base = (
            []
            if is_b
            else [
                dict(cls="dog", bbox=[0.15, 0.3, 0.2, 0.4]),
                dict(cls="cat", bbox=[0.65, 0.3, 0.2, 0.4]),
            ]
        )
        detection = dict(label="dog", xyxy=[10.4, 20.8, 110.1, 80.2], score=0.91)
        original = dict(
            image=name,
            source_sha256=row["sha256"],
            width=640,
            height=480,
            source_version="S1",
            detection_run_id=f"run-{is_b}",
            inference=dict(
                model_id="camera", model_sha256="f" * 64, confidence=0.25, iou=0.45
            ),
            detections=[] if is_b else [detection],
        )
        predictions.append(original)
        result = [dict(cls="dog", bbox=[0.125, 0.25, 0.25, 0.25])]
        task = dict(
            datasetKey="fixture",
            taskId=tid,
            sourceName=name,
            sourceSha256=row["sha256"],
            sourceWidth=640,
            sourceHeight=480,
            source="dataset",
            slot=slot,
            base=base,
            result=result,
            sourceVersion=None if is_b else "source",
            labelSetId="yolo:base",
            derivedVersion="derived",
            status="accepted",
            run=dict(
                detectionRunId=original["detection_run_id"],
                sourceVersion="S1",
                inference=original["inference"],
                originalDetections=[]
                if is_b
                else [dict(detection, roi=[10, 20, 111, 81])],
            ),
            attempts=[
                dict(transferId=tid, status="cancelled" if is_b else "returned"),
                dict(
                    transferId=accepted,
                    destination="annotation",
                    status="returned",
                    result=result,
                ),
            ],
            decisions=[
                dict(
                    transferId=accepted,
                    reviewer="local-anonymous",
                    status="accepted",
                    previousVersion="yolo:base" if is_b else "source",
                    derivedVersion="derived",
                    at=1798241269285,
                )
            ],
        )
        manifest["items"].append(task)
        result_name = "results/" + name.replace(".png", ".json")
        shapes = [
            dict(shape_type="rectangle", label="dog", points=[[80, 120], [240, 240]])
        ]
        if not is_b:
            shapes.append(
                dict(
                    shape_type="rectangle", label="cat", points=[[416, 144], [544, 336]]
                )
            )
        files[result_name] = dict(
            flags=dict(cv_viewer_task_ids=[tid]),
            imagePath="001.png",
            imageWidth=640,
            imageHeight=480,
            shapes=shapes,
        )
        files[f"results/{tid}-handoff.json"] = dict(
            kind="cv_image_viewer_returned_annotation",
            schema_version=1,
            task_id=tid,
            destination="annotation",
            source_image=name,
            source_sha256=row["sha256"],
            original_index=slot,
            original=None if is_b else base[0],
            revised=result,
            notes="private note",
            annotation_file=result_name,
        )
    detections = parent / "detections.json"
    detections.write_text(json.dumps(predictions))
    return parent / "accepted.zip", detections, files


def _interrupted(parent, s1):
    archive, detections, files = _exchange(parent, s1)
    manifest = files["selection.json"]
    _, b = manifest["items"]
    b["attempts"][0].update(
        destination="annotation",
        portable=False,
        width=640,
        height=480,
        started=1798241267000,
        finished=1798241268000,
    )
    _write(archive, files)
    evidence = deepcopy(manifest)
    cancelled = evidence["items"][1]
    cancelled.update(
        status="cancelled", decisions=[], attempts=cancelled["attempts"][:1]
    )
    del cancelled["result"], cancelled["derivedVersion"]
    manifest["items"].pop()
    del files["results/line-b/001.json"], files[f"results/{b['taskId']}-handoff.json"]
    partial = parent / "acceptedA.zip"
    _write(partial, files)
    return partial, detections, evidence, archive


def test_cancelled_viewer_attempt_reopens_and_resumes_once(inspection):
    with _reopen(inspection) as client:
        s1 = _save_s1(client)
    partial, detections, evidence, final = _interrupted(inspection.parent, s1)
    evidence["items"].reverse()
    path = inspection.parent / "evidenceCancel.json"
    path.write_text(json.dumps(evidence))
    source = {p: p.read_bytes() for p in (partial, detections, path, final)}
    progress = convert(partial, detections, s1, evidence=path)
    batch = convert(final, detections, s1)
    assert progress["task_id"] == batch["task_id"]
    assert progress["items"][0] == batch["items"][0]
    b = progress["items"][1]
    assert b["status"] == "cancelled" and b["box"] is None and b["predictions"] == []
    assert b["attempt_id"] != batch["items"][1]["attempt_id"]
    with _reopen(inspection) as client:
        result = client.post(url + "/selection", json=progress)
        assert result.status_code == 200 and result.json()["applied"] is False
        assert result.json()["number"] == 1
    with _reopen(inspection) as client:
        assert client.post(url + "/selection", json=progress).json() == result.json()
        stored = _selection(client, 1)
        assert stored["items"] == s1["items"] and len(stored["batches"]) == 1
        assert (
            next(
                r for r in stored["batches"][0]["items"] if r["item_id"] == b["item_id"]
            )["status"]
            == "cancelled"
        )
        stale = deepcopy(batch)
        stale["items"][1]["attempt_id"] = b["attempt_id"]
        assert client.post(url + "/selection", json=stale).status_code == 409
        saved = client.post(url + "/selection", json=batch)
        assert saved.status_code == 200 and saved.json()["number"] == 2
        assert client.post(url + "/selection", json=batch).json() == saved.json()
        assert len(client.get(url).json()["versions"]) == 2
    assert all(p.read_bytes() == data for p, data in source.items())


@pytest.mark.parametrize(
    "case",
    [
        "changed_acceptance",
        "missing_acceptance",
        "extra_acceptance",
        "cancelled_result",
        "wrong_task",
        "wrong_source",
        "wrong_size",
        "wrong_run",
        "wrong_labels",
        "wrong_dataset",
        "wrong_transfer",
        "wrong_destination",
        "stale_status",
        "duplicate_item",
        "unknown_format",
    ],
)
def test_reject_unbound_cancel_evidence(tmp_path, baseline, case):
    partial, detections, evidence, _ = _interrupted(tmp_path, baseline)
    a, b = evidence["items"]
    attempt = b["attempts"][0]
    if case == "changed_acceptance":
        a["decisions"][0]["reviewer"] = "other"
    elif case == "missing_acceptance":
        evidence["items"].pop(0)
    elif case == "extra_acceptance":
        b["status"] = "accepted"
    elif case == "cancelled_result":
        b["result"] = a["result"]
    elif case == "wrong_task":
        b["taskId"] = "9" * 32
    elif case == "wrong_source":
        b["sourceSha256"] = a["sourceSha256"]
    elif case == "wrong_size":
        b["sourceWidth"] -= 1
    elif case == "wrong_run":
        b["run"]["detectionRunId"] = a["run"]["detectionRunId"]
    elif case == "wrong_labels":
        b["labelSetId"] = "yolo:other"
    elif case == "wrong_dataset":
        b["datasetKey"] = "other"
    elif case == "wrong_transfer":
        attempt["transferId"] = a["taskId"]
    elif case == "wrong_destination":
        attempt["destination"] = "segmentation"
    elif case == "stale_status":
        attempt["status"] = "returned"
    elif case == "duplicate_item":
        evidence["items"].append(b)
    elif case == "unknown_format":
        evidence["version"] = 2
    path = tmp_path / "evidenceCancel.json"
    path.write_text(json.dumps(evidence))
    with pytest.raises(ValueError):
        convert(partial, detections, baseline, evidence=path)


def test_accepted_viewer_zip_roundtrip(inspection):
    with _reopen(inspection) as client:
        s1 = _save_s1(client)
    archive, detections, files = _exchange(inspection.parent, s1)
    files["selection.json"]["items"].reverse()
    _write(archive, files)
    sources = {p: p.read_bytes() for p in (archive, detections)}
    batch = convert(archive, detections, s1)
    assert "private note" not in json.dumps(batch)
    a, b = batch["items"]
    assert a["attempt_id"] == "c" * 32 and b["attempt_id"] == "d" * 32
    assert "a" * 32 in a["reason"] and "b" * 32 in b["reason"]
    assert a["predictions"] == [
        dict(class_id=0, xyxy=[10.4, 20.8, 110.1, 80.2], score=0.91)
    ]
    assert b["predictions"] == [] and b["target_id"] is None
    with _reopen(inspection) as client:
        saved = client.post(url + "/selection", json=batch)
        assert saved.status_code == 200, saved.text
        assert saved.json()["number"] == 2
    with _reopen(inspection) as client:
        assert client.post(url + "/selection", json=batch).json() == saved.json()
        second = _selection(client, 2)
        assert second["items"][0]["objects"][1] == s1["items"][0]["objects"][1]
        assert second["items"][1]["objects"][0]["xyxy"] == [80, 120, 240, 240]
    assert all(p.read_bytes() == data for p, data in sources.items())


@pytest.mark.parametrize(
    "case",
    [
        "wrong_image",
        "changed_prediction",
        "changed_baseline",
        "unrelated_object",
        "cancelled",
        "stale_revision",
        "wrong_decision",
        "wrong_labelme",
        "wrong_sidecar",
        "missing_result",
        "duplicate_task",
        "invalid_class",
        "invalid_coordinates",
        "unknown_format",
        "duplicate_transfer",
        "unreferenced_evidence",
        "invalid_model",
    ],
)
def test_reject_inconsistent_evidence(tmp_path, baseline, case):
    s1 = deepcopy(baseline)
    archive, detections, files = _exchange(tmp_path, s1)
    a, b = files["selection.json"]["items"]
    if case == "wrong_image":
        b["sourceSha256"] = a["sourceSha256"]
    elif case == "changed_prediction":
        a["run"]["originalDetections"][0]["score"] = 0.1
    elif case == "changed_baseline":
        a["base"][1]["bbox"][0] = 0.01
    elif case == "unrelated_object":
        files["results/line-a/001.json"]["shapes"][1]["points"][0][1] += 1
    elif case == "cancelled":
        b["status"] = "cancelled"
    elif case == "stale_revision":
        s1["revision"] = "0" * 64
    elif case == "wrong_decision":
        b["decisions"][-1]["transferId"] = b["taskId"]
    elif case == "wrong_labelme":
        files["results/line-b/001.json"]["imageWidth"] = 320
    elif case == "wrong_sidecar":
        files[f"results/{a['taskId']}-handoff.json"]["original_index"] = 1
    elif case == "missing_result":
        del files["results/line-a/001.json"]
    elif case == "duplicate_task":
        b["taskId"] = a["taskId"]
    elif case == "invalid_class":
        b["result"][0]["cls"] = "unknown"
    elif case == "invalid_coordinates":
        b["result"][0]["bbox"][0] = float("nan")
    elif case == "unknown_format":
        files["selection.json"]["version"] = 2
    elif case == "duplicate_transfer":
        b["attempts"][0]["transferId"] = a["attempts"][0]["transferId"]
    elif case == "unreferenced_evidence":
        files["results/other.json"] = {}
    elif case == "invalid_model":
        a["run"]["inference"]["model_id"] = "other"
    _write(archive, files)
    with pytest.raises(ValueError):
        convert(archive, detections, s1)


SYNC = url + "/viewer-sync"


def _sync(client, evidence, *, commit=False, expected=None, code=200):
    payload = dict(evidence=evidence, commit=commit)
    if expected is not None:
        payload["expected_revision"] = expected
    response = client.post(SYNC, json=payload)
    assert response.status_code == code, response.text
    return response.json()


def test_viewer_sync_pending_preflight_restart_replay(inspection):
    with _reopen(inspection) as client:
        first = _save_s1(client)
        partial, detections, cancelled, final = _interrupted(inspection.parent, first)
        with ZipFile(final) as archive:
            accepted = json.loads(archive.read("selection.json"))
        queued = deepcopy(cancelled)
        queued["items"][1].update(status="queued", attempts=[])
        before = {p: p.read_bytes() for p in inspection.rglob("*") if p.is_file()}
        db = inspection.parent / "cache/review.db"
        raw = db.read_bytes()
        initial = _sync(client, queued)
        assert db.read_bytes() == raw
        assert (
            initial["status"] == "pending" and initial["revision"] == first["revision"]
        )
        assert len(initial["items"]) == 1
        (a,) = initial["items"]
        assert a["relative"] == "images/train/line-a/001.png"
        assert (
            a["before"][1]
            == a["after"][1]
            == dict(label="cat", xyxy=[416, 144, 544, 336])
        )
        assert a["after"][0]["xyxy"] == [80, 120, 240, 240]
        assert not _selection(client, 1)["batches"]
        assert _sync(client, queued, commit=True) == initial
        assert _sync(client, cancelled, commit=True) == initial
        assert _sync(client, cancelled, commit=True) == initial
        assert len(_selection(client, 1)["batches"]) == 2
        assert _selection(client, 1)["items"] == first["items"]
        assert len(client.get(url).json()["versions"]) == 1

    with _reopen(inspection) as client:
        preview = _sync(client, accepted)
        assert preview["status"] == "ready" and preview["number"] == 1
        assert preview["batch"] == initial["batch"]
        assert preview["items"][0] == a and preview["items"][1]["before"] == []
        assert len(_selection(client, 1)["batches"]) == 2
        assert len(client.get(url).json()["versions"]) == 1
        _sync(client, accepted, commit=True, expected="0" * 64, code=409)
        accepted["items"].reverse()
        applied = _sync(client, accepted, commit=True, expected=preview["revision"])
        assert applied["status"] == "applied" and applied["number"] == 2
        assert applied["items"] == preview["items"]
        assert applied["revision"] == _selection(client, 2)["revision"]

    with _reopen(inspection) as client:
        assert _sync(client, accepted) == applied
        assert (
            _sync(client, accepted, commit=True, expected=preview["revision"])
            == applied
        )
        assert (
            _sync(client, accepted, commit=True, expected=applied["revision"])
            == applied
        )
        assert len(_selection(client, 1)["batches"]) == 3
        assert len(client.get(url).json()["versions"]) == 2
        # The older archive import and live bridge share exactly one decision.
        original = convert(final, detections, first)
        assert client.post(url + "/selection", json=original).json()["number"] == 2
        assert len(client.get(url).json()["versions"]) == 2
    assert all(p.read_bytes() == data for p, data in before.items())


def test_viewer_sync_rejection_and_conflicts(inspection):
    with _reopen(inspection) as client:
        first = _save_s1(client)
        _, _, _, final = _interrupted(inspection.parent, first)
        with ZipFile(final) as archive:
            accepted = json.loads(archive.read("selection.json"))
        reject = deepcopy(accepted)
        b = reject["items"][1]
        b.update(status="rejected", derivedVersion=None)
        attempt = b["attempts"][-1]
        attempt.update(transferId="9" * 32)
        rejected = b["decisions"][-1]
        rejected.update(
            status="rejected", transferId=attempt["transferId"], derivedVersion=None
        )
        pending = _sync(client, reject, commit=True)
        assert pending["status"] == "pending" and len(pending["items"]) == 1
        for field, value in [
            ("sourceSha256", "1" * 64),
            ("datasetKey", "other"),
            ("sourceWidth", 320),
            ("taskId", "8" * 32),
            ("labelSetId", "other"),
        ]:
            wrong = deepcopy(accepted)
            wrong["items"][1][field] = value
            _sync(
                client, wrong, commit=True, code=422 if field == "datasetKey" else 409
            )
        wrong = deepcopy(accepted)
        wrong["items"][1]["run"]["inference"]["confidence"] = 0.5
        _sync(client, wrong, commit=True, code=409)
        wrong = deepcopy(accepted)
        wrong["items"].pop()
        _sync(client, wrong, commit=True, code=409)
        wrong = deepcopy(accepted)
        wrong["items"][0]["decisions"][0]["reviewer"] = "another-reviewer"
        _sync(client, wrong, commit=True, code=409)
        assert len(_selection(client, 1)["batches"]) == 1
        accepted["items"][1]["attempts"].insert(-1, attempt)
        accepted["items"][1]["decisions"].insert(0, rejected)
        assert _sync(client, accepted, commit=True)["number"] == 2


def test_viewer_sync_stale_baseline_and_invalid_evidence(inspection):
    with _reopen(inspection) as client:
        first = _save_s1(client)
        _, _, files = _exchange(inspection.parent, first)
        accepted = files["selection.json"]
        for change in (
            dict(status="failed"),
            dict(sourceSha256="0" * 64),
            dict(sourceWidth=1),
            dict(sourceName="other.png"),
            dict(slot=2),
            dict(derivedVersion="unknown"),
            dict(result=[]),
        ):
            invalid = deepcopy(accepted)
            invalid["items"][0].update(change)
            _sync(client, invalid, commit=True, code=422)
        assert not _selection(client, 1)["batches"]
        preview = _sync(client, accepted)
        token = client.get(url).json()["token"]
        assert client.post(
            url, json=dict(name="S2", model_id="fixture-model", token=token)
        ).is_success
        _sync(client, accepted, commit=True, expected=preview["revision"], code=409)
        assert len(client.get(url).json()["versions"]) == 2
        for task in accepted["items"]:
            task["run"]["sourceVersion"] = "S2"
        assert _sync(client, accepted, commit=True)["number"] == 3
