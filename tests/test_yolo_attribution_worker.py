import hashlib
import io
import os
import subprocess

import pytest
from PIL import Image

from yolo_attribution_worker import match_detector_target, probe_yolo_runtime, run_yolo_worker, yolo_worker_configuration


def test_same_checkpoint_output_uses_native_candidate_and_rejects_ambiguous_counterpart():
    row = {"box": [.1, .1, .5, .5], "score": .8, "class": "part", "output_index": 13}
    run = {"prediction": {"task": "detection", "detections": [row]}, "input_sha256": "input",
           "output_sha256": "output", "contract_id": "native"}
    assert match_detector_target(run, run, row)[1]["status"] == "native_matched"
    counterpart = {**run, "contract_id": "different", "prediction": {
        "task": "detection", "detections": [{**row, "output_index": 17}],
    }}
    assert match_detector_target(run, counterpart, row)[0]["output_index"] == 17
    with pytest.raises(ValueError, match="輸入 tensor 不同"):
        match_detector_target(run, {**counterpart, "input_sha256": "changed"}, row)
    counterpart["prediction"]["detections"].append({**row, "output_index": 18})
    with pytest.raises(ValueError, match="無唯一對應"):
        match_detector_target(run, counterpart, row)


@pytest.mark.parametrize(("runtime_id", "profile", "architecture", "head"), [
    ("legacy-8.3.203", "LEGACY", "yolov8n.yaml", "one_to_many"),
    ("modern-8.4.142", "MODERN", "yolo26n.yaml", "one_to_one"),
])
def test_pinned_isolated_worker_replays_exact_detection(tmp_path, runtime_id, profile, architecture, head):
    if not (os.environ.get(f"LV_YOLO_{profile}_PYTHON") or os.environ.get(f"LV_YOLO_{profile}_PROFILE")):
        pytest.skip(f"set LV_YOLO_{profile}_PYTHON or LV_YOLO_{profile}_PROFILE for the pinned runtime test")
    readiness = probe_yolo_runtime(runtime_id)
    assert readiness["installed"] and readiness["package_versions"]["ultralytics"] == runtime_id.split("-")[1]
    interpreter, env = yolo_worker_configuration(runtime_id)
    env.update(YOLO_CONFIG_DIR=str(tmp_path / "fixture-settings"), MPLCONFIGDIR=str(tmp_path / "fixture-plot"))
    checkpoint = tmp_path / "trusted-fixture.pt"
    create_model = """
import sys
import torch
from ultralytics.nn.tasks import DetectionModel
torch.set_num_threads(1)
torch.manual_seed(34)
model = DetectionModel(sys.argv[1], ch=3, nc=2, verbose=False)
model.names = {0: 'scratch', 1: 'dent'}
torch.save({'model': model.eval()}, sys.argv[2])
"""
    subprocess.run([str(interpreter), "-Bs", "-c", create_model, architecture, str(checkpoint)],
                   cwd=tmp_path, env=env, check=True, capture_output=True, timeout=40)
    sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    args = {"runtime_id": runtime_id, "checkpoint": checkpoint, "checkpoint_sha256": sha, "trusted": True}
    with pytest.raises(ValueError, match="請先確認"):
        run_yolo_worker("inspect", **{**args, "trusted": False})
    with pytest.raises(ValueError, match="完整性檢查失敗"):
        run_yolo_worker("inspect", **{**args, "checkpoint_sha256": "a" * 64})

    inspection = run_yolo_worker("inspect", **args, config={"head_path": head})
    assert inspection["model_sha256"] == sha and inspection["head_path"] == head
    assert inspection["runtime_release"] == runtime_id.split("-")[1]
    assert inspection["package_versions"]["torch"] == "2.6.0"
    assert "model_path" not in inspection["default_config"]
    config = {**inspection["default_config"], "input_size": [64, 64], "threshold": 0.0, "max_detections": 10}
    canvas = Image.new("RGB", (96, 48), (40, 80, 100))
    canvas.paste((190, 110, 30), (12, 12, 34, 35))
    image = io.BytesIO()
    canvas.save(image, format="PNG")
    mask = io.BytesIO()
    Image.new("L", canvas.size, 255).save(mask, format="PNG")
    run = run_yolo_worker("infer", **args, config=config, image=image.getvalue())
    chosen = run["prediction"]["detections"][0]
    evidence = run_yolo_worker(
        "gradcam", **args, config=config, image=image.getvalue(), artifact_root=tmp_path / "artifacts",
        options={"output_index": chosen["output_index"], "method": "signed", "mask": mask.getvalue()},
    )
    assert evidence["forward_parity"]["status"] == "matched"
    assert evidence["target"]["output_index"] == chosen["output_index"]
    assert evidence["target"]["model_sha256"] == sha
    assert evidence["target"]["input_sha256"] == run["input_sha256"]
    assert evidence["score"] == pytest.approx(chosen["score"], abs=1e-7)
    assert evidence["gradient_abs_max"] > 0.0
    assert (tmp_path / "artifacts" / evidence["id"] / "overlay.png").is_file()
