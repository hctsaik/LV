from __future__ import annotations

import io
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from fp_case_store import FalsePositiveCaseStore
from fp_external_evaluation import evaluation_runtime_config, paired_evaluation
from fp_external_models import ExternalModelRegistry
from fp_reference_datasets import PREFIX, ReferenceDatasetRegistry, reference_dataset_router
from fp_reference_evaluation import (
    ReferenceEvaluationSelection,
    reference_evaluation_router,
    resolve_reference_evaluation,
)
from test_react_detector_attribution import RUNTIME, make_yolov8_checkpoint
from yolo_attribution_worker import run_yolo_worker


def _png(color: str) -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (96, 48), color).save(output, format="PNG")
    return output.getvalue()


def _reference_dataset(tmp_path):
    registry = ReferenceDatasetRegistry(FalsePositiveCaseStore(tmp_path / "cases"))
    app = FastAPI()
    app.include_router(reference_dataset_router(registry))
    app.include_router(reference_evaluation_router(registry))
    client = TestClient(app)
    files = [
        ("good.png", _png("white")),
        ("good.txt", b""),
        ("fault.png", _png("red")),
        ("fault.txt", b"0 .5 .5 .5 .5"),
        ("prediction.png", _png("blue")),
        ("prediction.txt", b"0 .5 .5 .5 .5 .8"),
        ("missing.png", _png("green")),
        ("duplicate.png", _png("white")),
    ]
    options = {
        "annotation_role": "ground_truth",
        "annotation_roles": {"prediction.txt": "prediction"},
        "class_map": {"0": "scratch"},
    }
    preview = client.post(
        f"{PREFIX}/previews",
        data={"options": json.dumps(options)},
        files=[("files", (name, data)) for name, data in files],
    )
    assert preview.status_code == 200, preview.text
    saved = client.post(f"{PREFIX}/previews/{preview.json()['preview_id']}", json={"name": "人工覆核資料"})
    assert saved.status_code == 200, saved.text
    dataset = saved.json()
    rows = {row["name"]: row for row in dataset["images"]}
    return client, registry, dataset, rows


def _confirmation(truth, group, *, complete=True):
    return {
        "include": True,
        "truth": truth,
        "verified": True,
        "reviewer": "覆核者",
        "annotations_complete": complete,
        "group_id": group,
    }


def _body(rows, *, independent=False):
    return {
        "purpose": "independent" if independent else "case_regression",
        "independent_declared": independent,
        "split_basis": "按不同產線批次保留，未參與訓練或調整門檻" if independent else "",
        "confirmations": {
            rows["good.png"]["id"]: _confirmation("normal", "lot A"),
            rows["fault.png"]["id"]: _confirmation("defect", "lot B"),
        },
    }


def _validate(client, dataset, body):
    return client.post(f"{PREFIX}/{dataset['id']}/evaluation-manifest", json=body)


def _selection(dataset, body, response):
    assert response.status_code == 200, response.text
    return ReferenceEvaluationSelection(
        dataset_id=dataset["id"], dataset_fingerprint=response.json()["dataset_fingerprint"], **body
    )


def test_manifest_uses_only_human_confirmed_saved_truth_and_omits_local_paths(tmp_path):
    client, registry, dataset, rows = _reference_dataset(tmp_path)
    body = _body(rows)
    body["confirmations"][rows["missing.png"]["id"]] = _confirmation("normal", "", complete=False)
    body["confirmations"][rows["prediction.png"]["id"]] = _confirmation("defect", "lot A", complete=False)
    body["confirmations"][rows["duplicate.png"]["id"]] = {"include": False}
    response = _validate(client, dataset, body)
    selection = _selection(dataset, body, response)
    result = response.json()
    manifest = result["manifest"]
    assert manifest["dataset_id"] == dataset["id"]
    assert manifest["purpose"] == "case_regression"
    assert str(tmp_path) not in response.text
    assert all("source" not in row and "path" not in row for row in manifest["items"])
    by_id = {row["id"]: row for row in manifest["items"]}
    assert by_id[rows["good.png"]["id"]]["boxes"] == []
    assert by_id[rows["fault.png"]["id"]]["boxes"] == [{"class": "scratch", "box": [0.25, 0.25, 0.75, 0.75]}]
    assert by_id[rows["fault.png"]["id"]]["group_id"] == "lot B"
    assert "boxes" not in by_id[rows["prediction.png"]["id"]]
    assert "boxes" not in by_id[rows["missing.png"]["id"]]
    assert rows["duplicate.png"]["id"] not in by_id
    private = resolve_reference_evaluation(registry, selection)
    assert all(Path(row["path"]).is_file() for row in private["items"])
    assert _validate(client, dataset, {**body, "confirmations": dict(reversed(body["confirmations"].items()))}).json() == result

    selection.confirmations[rows["fault.png"]["id"]].reviewer = "不同覆核者"
    with pytest.raises(ValueError, match="重新驗證"):
        resolve_reference_evaluation(registry, selection)


@pytest.mark.parametrize(
    ("name", "truth", "error"),
    [
        ("prediction.png", "defect", "模型預測"),
        ("missing.png", "normal", "缺檔"),
        ("good.png", "defect", "真值與完整瑕疵框"),
        ("fault.png", "normal", "真值與完整瑕疵框"),
    ],
)
def test_manifest_rejects_invalid_complete_ground_truth(tmp_path, name, truth, error):
    client, _, dataset, rows = _reference_dataset(tmp_path)
    response = _validate(client, dataset, {"confirmations": {rows[name]["id"]: _confirmation(truth, "")}})
    assert response.status_code == 422
    assert error in response.json()["detail"]


def test_manifest_rejects_duplicate_bytes_missing_review_and_unknown_rows(tmp_path):
    client, _, dataset, rows = _reference_dataset(tmp_path)
    body = _body(rows)
    body["confirmations"][rows["duplicate.png"]["id"]] = _confirmation("normal", "", complete=False)
    response = _validate(client, dataset, body)
    assert response.status_code == 422 and "重複影像" in response.text
    del body["confirmations"][rows["duplicate.png"]["id"]]
    body["confirmations"][rows["good.png"]["id"]]["reviewer"] = " "
    response = _validate(client, dataset, body)
    assert response.status_code == 422 and "覆核者" in response.text
    stale = _validate(client, dataset, {"confirmations": {"removed-image": {"include": False}}})
    assert stale.status_code == 422 and "重新載入" in stale.text
    empty = _validate(client, dataset, {"confirmations": {}})
    assert empty.status_code == 422
    injected = _validate(
        client, dataset, {"confirmations": {rows["good.png"]["id"]: {**_confirmation("normal", ""), "path": "/tmp/arbitrary.png"}}}
    )
    assert injected.status_code == 422


@pytest.mark.parametrize("overlap", ["sources", "candidates", "searches", "training_exports"])
def test_independent_holdout_detects_new_overlap_in_all_known_case_material(tmp_path, overlap):
    client, registry, dataset, rows = _reference_dataset(tmp_path)
    body = _body(rows, independent=True)
    assert _validate(client, dataset, {**body, "independent_declared": False}).status_code == 422
    assert _validate(client, dataset, {**body, "split_basis": "   "}).status_code == 422
    selection = _selection(dataset, body, _validate(client, dataset, body))
    saved_row = next(row for row in registry.load(dataset["id"])["images"] if row["name"] == "good.png")
    source = registry.store.ingest(_png("black"), "different.png", "original")
    case = registry.store.create(source)
    if overlap == "sources":
        case[overlap].append(saved_row["source"])
    elif overlap == "candidates":
        case[overlap].append({"source": saved_row["source"]})
    elif overlap == "searches":
        case[overlap].append({"groups": {"comparison": [{"sha256": saved_row["sha256"]}]}})
    else:
        case[overlap].append({"image_sha256": [saved_row["sha256"]]})
    registry.store.save(case)
    with pytest.raises(ValueError, match="重疊"):
        resolve_reference_evaluation(registry, selection)
    assert _validate(client, dataset, body).status_code == 422
    assert _validate(client, dataset, _body(rows)).status_code == 200


def test_validated_manifest_rechecks_original_asset_bytes(tmp_path):
    client, registry, dataset, rows = _reference_dataset(tmp_path)
    body = _body(rows)
    selection = _selection(dataset, body, _validate(client, dataset, body))
    private = resolve_reference_evaluation(registry, selection)
    Path(private["items"][0]["path"]).write_bytes(_png("black"))
    with pytest.raises(ValueError, match="副本指紋"):
        resolve_reference_evaluation(registry, selection)


def _yolo_profile(registry, checkpoint, name, threshold):
    asset = registry.ingest(checkpoint.read_bytes(), checkpoint.name)
    inspection = run_yolo_worker(
        "inspect", runtime_id=RUNTIME, checkpoint=registry.asset_path(asset["sha256"]),
        checkpoint_sha256=asset["sha256"], trusted=True, config={"head_path": "one_to_many"},
    )
    inspection = registry.record_inspection(asset["sha256"], RUNTIME, inspection)
    return registry.create(name, asset["sha256"], {
        **inspection["default_config"], "input_size": [64, 64], "threshold": threshold, "max_detections": 5,
    })


def test_fixed_evaluation_runs_two_real_pinned_yolo_profiles_on_same_holdout(tmp_path, monkeypatch):
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    baseline_checkpoint = make_yolov8_checkpoint(tmp_path / "baseline", seed=34)
    candidate_checkpoint = make_yolov8_checkpoint(tmp_path / "candidate", seed=42)
    client, registry, dataset, rows = _reference_dataset(tmp_path)
    body = _body(rows, independent=True)
    prepared = _validate(client, dataset, body)
    manifest = resolve_reference_evaluation(registry, _selection(dataset, body, prepared))
    model_registry = ExternalModelRegistry(registry.store.root)
    baseline = _yolo_profile(model_registry, baseline_checkpoint, "A", 0.0)
    candidate = _yolo_profile(model_registry, candidate_checkpoint, "B", 1.0)
    case = registry.store.new_case(registry.store.ingest(_png("black"), "reported.png", "original"))
    progress = []
    result = paired_evaluation(
        case,
        registry.store,
        evaluation_runtime_config(model_registry, baseline["id"], baseline["revision"]),
        evaluation_runtime_config(model_registry, candidate["id"], candidate["revision"]),
        manifest,
        min_support=1,
        progress=lambda done, total: progress.append((done, total)),
    )
    assert progress == [(1, 2), (2, 2)]
    assert result["dataset_fingerprint"] == prepared.json()["dataset_fingerprint"]
    assert result["baseline"]["false_alarms"] == 1 and result["candidate"]["false_alarms"] == 0
    assert result["baseline"]["misses"] == 0 and result["candidate"]["misses"] == 1
    assert result["baseline"]["detection"]["iou"] == 0.5
    assert result["gate"]["status"] == "failed"
    for label, profile in (("baseline", baseline), ("candidate", candidate)):
        identity = result[f"{label}_identity"]
        assert identity["contract"]["model_sha256"] == profile["asset"]["sha256"]
        assert identity["runtime"]["version"] == "8.3.203"
        for row in result["per_image"]:
            assert row[f"{label}_provenance"]["contract_id"] == identity["contract_id"]
            assert len(row[f"{label}_provenance"]["input_sha256"]) == 64
            assert len(row[f"{label}_provenance"]["output_sha256"]) == 64
    assert all(row["baseline_provenance"]["input_sha256"] == row["candidate_provenance"]["input_sha256"]
               for row in result["per_image"])
    assert str(tmp_path) not in json.dumps(result)


def test_nested_yolo_watchdog_exits_when_parent_pipe_closes(tmp_path):
    started = tmp_path / "started"
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    worker = """
import sys
import threading
import time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from yolo_attribution_worker import _monitor_parent_pipe
threading.Thread(target=_monitor_parent_pipe, daemon=True).start()
Path(sys.argv[2]).touch()
time.sleep(30)
"""
    with subprocess.Popen(
        [sys.executable, "-Bs", "-c", worker, str(scripts), str(started)],
        stdin=subprocess.PIPE,
    ) as child:
        try:
            deadline = time.monotonic() + 5
            while not started.is_file() and child.poll() is None and time.monotonic() < deadline:
                time.sleep(0.01)
            assert started.is_file() and child.poll() is None
            assert child.stdin is not None
            child.stdin.close()
            assert child.wait(timeout=2) == 1
        finally:
            if child.poll() is None:
                child.kill()
