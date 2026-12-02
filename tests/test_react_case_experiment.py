from __future__ import annotations

import copy
import io
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fp_case_store import FalsePositiveCaseStore, digest
from fp_external_models import ExternalModelRegistry
from fp_external_runtime import Runtime
from fp_onnx_demo import make_demo_model
from react_case_experiment import (
    ExperimentSettings,
    _legacy_context,
    check_experiment_context,
    prepare_experiment,
    work,
)
from react_detector_attribution import bind_detection
from test_react_detector_attribution import RUNTIME, make_yolov8_checkpoint
from yolo_attribution_worker import run_yolo_worker


def _image_data():
    image = Image.new("RGB", (101, 53), (234, 232, 230))
    image.paste((198, 196, 194), (15, 10, 50, 30))
    output = io.BytesIO()
    image.save(output, "JPEG", quality=100)
    return output.getvalue()


class _JobContext:
    job_id = "job_controlled_experiment"

    def __init__(self, root, label):
        self.workspace_root = root
        self.artifact_dir = root / label
        self.artifact_dir.mkdir()
        self.stages = []

    def progress(self, fraction, message):
        self.stages.append((fraction, message))

    def write_artifact(self, name, data):
        (self.artifact_dir / name).write_bytes(data)


def _saved_case(store, profile, original_bytes, run, config, detection):
    case = store.new_case(store.ingest(original_bytes, "sample.jpg", "original"))
    source, = case["sources"]
    baseline = {
        **run, "source_id": source["id"], "source_context_id": source["sha256"],
        "profile_id": profile["id"], "profile_revision": profile["revision"],
        "profile_asset_sha256": profile["asset"]["sha256"],
        "config": {key: value for key, value in config.items() if key != "model_path"},
    }
    case["external_runs"] = [baseline]
    if detection:
        chosen = run["prediction"]["detections"][0]
        item, _ = bind_detection(store, case, baseline, chosen["output_index"], chosen["class"])
    else:
        item = store.add_region(case, source["id"], [0.18, 0.17, 0.58, 0.71], "crack")
    return store.save(case), baseline, item


def _registered_onnx(tmp_path, *, detection=False):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    store = FalsePositiveCaseStore(tmp_path / "cases")
    registry = ExternalModelRegistry(store.root)
    model = make_demo_model(tmp_path / "model.onnx", detection=detection)
    asset = registry.ingest(model.read_bytes(), model.name)
    profile = registry.create("Executable fixture", asset["sha256"], {
        "output_format": "xyxy" if detection else "classification",
        "class_names": ["crack"] if detection else ["good", "crack"],
        "normal_classes": [] if detection else ["good"],
        "input_size": [32, 32],
        "resize": "letterbox",
        "threshold": 0.6 if detection else 0.5,
    })
    data = _image_data()
    config = registry.runtime_config(profile["id"], profile["revision"])
    run = Runtime(config).infer(data)
    case, baseline, item = _saved_case(store, profile, data, run, config, detection)
    return store, registry, case, baseline, item


def _settings(item, **parameters):
    return ExperimentSettings(
        **{
            "target_item_id": item["id"], "target_class": item["label"],
            "intervention_roi": item["roi"], "target_preserved": True, **parameters,
        }
    )


def _artifact(context, fields, key):
    path = context.artifact_dir / fields[f"{key}_artifact"]
    assert digest(path.read_bytes()) == fields[f"{key}_sha256"]
    return path


def test_real_onnx_brightness_replays_jpeg_and_uses_actual_unchanged_model_input(tmp_path):
    store, registry, case, baseline, item = _registered_onnx(tmp_path)
    settings = _settings(item, mode="brightness", factor=0.5)
    payload = prepare_experiment(case, registry, baseline["id"], settings)
    context = _JobContext(store.root, "brightness")
    result = work(payload, context)
    experiment = result["experiment"]
    selected, control = experiment["variants"]
    assert experiment["requested_controls"] == experiment["available_controls"] == 1
    assert experiment["source_sha256"] == digest(_image_data()) == baseline["image_sha256"]
    assert experiment["source_sha256"] != experiment["original_image_sha256"]  # JPEG bytes vs PNG preview.
    assert experiment["baseline_target"]["score"] == baseline["prediction"]["scores"]["crack"]
    assert 0 < selected["target"]["score"] < control["target"]["score"]
    assert selected["score_drop"] > 0 and control["score_drop"] == 0
    assert selected["intervention_roi"] == control["intervention_roi"]
    assert selected["run"]["input_sha256"] != baseline["input_sha256"]
    assert control["run"]["input_sha256"] == baseline["input_sha256"]
    assert control["run"]["output_sha256"] == baseline["output_sha256"]
    assert selected["status"] == control["status"] == "single_image_sensitivity"
    assert control["factor"] == 1.0
    assert _artifact(context, experiment, "original_image").read_bytes() == _artifact(context, control, "image").read_bytes()
    assert Image.open(_artifact(context, selected, "image")).size == (101, 53)
    assert Image.open(_artifact(context, selected, "model_input")).size == (32, 32)
    assert context.stages[0][0] == 0 and context.stages[-1][0] == 1
    assert result["evidence"]["experiment_id"] == experiment["id"]
    assert str(tmp_path) not in json.dumps(result)
    assert not store.load(case["id"]).get("experiments", [])


def test_real_onnx_detector_preserves_exact_bound_target_without_inventing_absent_score(tmp_path):
    store, registry, case, baseline, item = _registered_onnx(tmp_path, detection=True)
    settings = _settings(item, mode="occlusion", intervention_roi=[0, 0, 1, 1], fill=0, controls=5)
    context = _JobContext(store.root, "occlusion")
    result = work(prepare_experiment(case, registry, baseline["id"], settings), context)
    experiment = result["experiment"]
    assert experiment["baseline_target"]["selected_output_index"] == item["external_target"]["output_index"]
    assert experiment["baseline_target"]["matched_box"] == item["roi"]
    assert experiment["requested_controls"] == 5 and experiment["available_controls"] == 0
    selected, = experiment["variants"]
    assert selected["target"]["status"] == "unmatched"
    assert selected["target"]["score"] is None and selected["score_drop"] is None
    assert selected["target"]["matched_box"] is None and not selected["target"]["final_present"]
    assert selected["status"] == "inconclusive"
    assert not selected["target"]["raw_available"]
    with Image.open(_artifact(context, selected, "overlay")) as overlay:
        assert overlay.size == (101, 53) and overlay.getbbox() is None

    other = copy.deepcopy(case)
    other["items"][0]["external_target"]["run_id"] = "run_different"
    with pytest.raises(ValueError, match="另一筆推論"):
        prepare_experiment(other, registry, baseline["id"], settings)


def test_real_onnx_equal_area_controls_are_exact_pixels_reproducible_and_gated(tmp_path):
    store, registry, case, baseline, item = _registered_onnx(tmp_path)
    settings = _settings(item, intervention_roi=[0.173, 0.177, 0.532, 0.609], controls=4, target_preserved=False, fill=12)
    payload = prepare_experiment(case, registry, baseline["id"], settings)
    first_context = _JobContext(store.root, "first")
    second_context = _JobContext(store.root, "second")
    first = work(payload, first_context)["experiment"]
    second = work(payload, second_context)["experiment"]
    assert first["available_controls"] == first["requested_controls"] == 4
    assert [row["intervention_roi"] for row in first["variants"]] == [row["intervention_roi"] for row in second["variants"]]
    assert len({tuple(row["intervention_roi"]) for row in first["variants"]}) == 5
    assert [row["image_sha256"] for row in first["variants"]] == [row["image_sha256"] for row in second["variants"]]
    with Image.open(_artifact(first_context, first, "original_image")) as original:
        source_pixels = np.asarray(original)
    all_areas = []
    for variant in first["variants"]:
        assert variant["status"] == "inconclusive" and variant["score_drop"] is None
        assert variant["target"]["score"] is not None
        with Image.open(_artifact(first_context, variant, "image")) as image:
            changes = np.any(np.asarray(image) != source_pixels, axis=2)
            assert np.all(np.asarray(image)[changes] == 12)
        all_areas.append(int(np.count_nonzero(changes)))
    assert all_areas == [36 * 23] * 5


@pytest.mark.parametrize(("altered", "message"), [
    ("input_sha256", "基準輸出未重現"),
    ("output_sha256", "基準輸出未重現"),
    ("contract_id", "基準輸出未重現"),
    ("config", "模型設定已變更"),
    ("prediction", "基準目標分數或座標未重現"),
])
def test_replay_rejects_baseline_tampering_before_any_artifact(tmp_path, altered, message):
    store, registry, case, baseline, item = _registered_onnx(tmp_path)
    recorded = case["external_runs"][0]
    if altered == "config":
        recorded["config"]["threshold"] = 0.85
    elif altered == "prediction":
        recorded["prediction"]["scores"]["crack"] = 0.2
    else:
        recorded[altered] = "a" * 64
    case = store.save(case)
    context = _JobContext(store.root, "tampered")
    payload = prepare_experiment(case, registry, baseline["id"], _settings(item))
    with pytest.raises(ValueError, match=message):
        work(payload, context)
    assert list(context.artifact_dir.iterdir()) == []


def test_protected_legacy_context_and_current_region_version_are_bound(tmp_path):
    _, registry, case, baseline, item = _registered_onnx(tmp_path)
    recorded = case["external_runs"][0]
    recorded.pop("source_context_id")
    recorded["item_id"] = item["id"]
    recorded["context_id"] = _legacy_context(case, item, case["sources"][0])
    payload = prepare_experiment(case, registry, baseline["id"], _settings(item))
    check_experiment_context(case, payload)

    changed = copy.deepcopy(case)
    changed["external"]["raw_output"] = "不同報案輸出"
    with pytest.raises(ValueError, match="區域或報案資訊已變更"):
        check_experiment_context(changed, payload)
    changed = copy.deepcopy(case)
    changed["items"][0]["region_version"] = 1
    with pytest.raises(ValueError, match="目標已變更"):
        check_experiment_context(changed, payload)


def test_old_unregistered_onnx_replays_only_with_exact_original_weights(tmp_path):
    store, registry, case, baseline, item = _registered_onnx(tmp_path)
    recorded = case["external_runs"][0]
    for name in ("source_context_id", "profile_id", "profile_revision", "profile_asset_sha256"):
        recorded.pop(name)
    recorded["item_id"] = item["id"]
    recorded["context_id"] = _legacy_context(case, item, case["sources"][0])
    original_model = tmp_path / "model.onnx"
    recorded["config"]["model_path"] = str(original_model)
    registry.asset_path(baseline["contract"]["model_sha256"]).unlink()
    case = store.save(case)
    payload = prepare_experiment(case, registry, recorded["id"], _settings(item, mode="brightness", factor=0.6))
    result = work(payload, _JobContext(store.root, "old-onnx"))["experiment"]
    assert result["baseline_id"] == recorded["id"]
    assert result["variants"][1]["run"]["output_sha256"] == recorded["output_sha256"]
    assert str(tmp_path) not in json.dumps(result)
    original_model.write_bytes(b"checkpoint with different bytes")
    with pytest.raises(ValueError, match="相同指紋的原始 ONNX"):
        prepare_experiment(case, registry, recorded["id"], _settings(item))


@pytest.mark.parametrize(("material", "message"), [
    ("model", "模型檔案完整性檢查失敗"),
    ("source", "影像副本指紋不符"),
])
def test_replay_rejects_changed_bytes_of_registered_material(tmp_path, material, message):
    store, registry, case, baseline, item = _registered_onnx(tmp_path)
    payload = prepare_experiment(case, registry, baseline["id"], _settings(item))
    path = (registry.asset_path(payload["profile"]["asset_sha256"]) if material == "model"
            else store.image_path(case["sources"][0]))
    path.write_bytes(b"changed after job preparation")
    context = _JobContext(store.root, "changed-bytes")
    with pytest.raises(ValueError, match=message):
        work(payload, context)
    assert list(context.artifact_dir.iterdir()) == []


def test_controlled_experiment_uses_attested_pinned_yolo_runtime(tmp_path, monkeypatch):
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    checkpoint = make_yolov8_checkpoint(tmp_path / "fixture")
    store = FalsePositiveCaseStore(tmp_path / "cases")
    registry = ExternalModelRegistry(store.root)
    asset = registry.ingest(checkpoint.read_bytes(), checkpoint.name)
    arguments = {
        "runtime_id": RUNTIME, "checkpoint": registry.asset_path(asset["sha256"]),
        "checkpoint_sha256": asset["sha256"], "trusted": True,
    }
    inspection = registry.record_inspection(asset["sha256"], RUNTIME, run_yolo_worker(
        "inspect", **arguments, config={"head_path": "one_to_many"},
    ))
    profile = registry.create("YOLO fixture", asset["sha256"], {
        **inspection["default_config"], "input_size": [64, 64], "threshold": 0.0, "max_detections": 5,
    })
    config = registry.runtime_config(profile["id"], profile["revision"])
    data = _image_data()
    run = run_yolo_worker("infer", **arguments, config=config, image=data)
    case, baseline, item = _saved_case(store, profile, data, run, config, True)
    context = _JobContext(store.root, "pinned-yolo")
    result = work(prepare_experiment(case, registry, baseline["id"], _settings(item, mode="brightness")), context)
    selected, control = result["experiment"]["variants"]
    assert selected["run"]["runtime"]["version"] == "8.3.203"
    assert selected["run"]["contract"]["model_sha256"] == asset["sha256"]
    assert control["run"]["input_sha256"] == baseline["input_sha256"]
    assert control["run"]["output_sha256"] == baseline["output_sha256"]
    assert Image.open(_artifact(context, selected, "model_input")).size == (64, 64)
