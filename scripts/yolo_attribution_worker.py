"""Server-only entry points for isolated, trusted local YOLO checkpoints.

The caller must resolve the content-addressed checkpoint and consent before
dispatch. A separate process limits worker lifetime and keeps Torch/pickle out
of the web process. It does not sandbox executable trusted checkpoints.
"""
from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
RUNTIME_RELEASES = {"legacy-8.3.203": "8.3.203", "modern-8.4.142": "8.4.142"}
_OPERATIONS = {"inspect", "infer", "gradcam"}
_MAX_CHECKPOINT_BYTES = 1024 * 1024 * 1024
_GRADCAM_OPTIONS = {
    "output_index", "class_index", "scalar", "method", "fractions", "controls", "seed", "mask",
    "profile_revision", "case_context", "layer_level", "protocol_version", "fill_methods",
    "max_overlap", "control_strategy", "randomization",
}


def yolo_worker_configuration(runtime_id):
    if not isinstance(runtime_id, str) or runtime_id not in RUNTIME_RELEASES:
        raise ValueError("未知的 YOLO 執行環境。")
    legacy = runtime_id == "legacy-8.3.203"
    key = "LEGACY" if legacy else "MODERN"
    suffix = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    default = ROOT / (".venv" if legacy else ".runtimes/yolo-modern-8.4.142") / suffix
    configured = os.environ.get(f"LV_YOLO_{key}_PYTHON")
    if configured:
        interpreter = Path(configured).expanduser().absolute()
    else:
        interpreter = default if default.is_file() or not legacy else Path(sys.executable)
    if not interpreter.is_file():
        raise ValueError(f"找不到已設定的 YOLO {RUNTIME_RELEASES[runtime_id]} 執行環境。")

    paths = [str(SCRIPT_DIR), str(ROOT)]
    wheel_profile = os.environ.get(f"LV_YOLO_{key}_PROFILE")
    if wheel_profile:
        directory = Path(wheel_profile).expanduser().resolve()
        if not directory.is_dir():
            raise ValueError("YOLO 套件目錄不存在，請確認本機執行環境。")
        paths.insert(0, str(directory))
    allowed_env = {
        "PATH", "SystemRoot", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "LANG", "LC_ALL",
        "TMP", "TEMP", "TMPDIR", "LV_CACHE_DIR", "LV_CASES_DIR", "LV_OUTPUT_DIR",
    }
    env = {key: value for key, value in os.environ.items() if key in allowed_env}
    settings = Path(os.environ.get("LV_CACHE_DIR") or tempfile.gettempdir()) / "lv-yolo-settings" / runtime_id
    env.update(
        PYTHONPATH=os.pathsep.join(paths), PYTHONNOUSERSITE="1", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1",
        YOLO_CONFIG_DIR=str(settings), MPLCONFIGDIR=str(settings / "matplotlib"),
        YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true", WANDB_MODE="disabled",
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
        LV_MODEL_RUNTIME_ID=runtime_id,
    )
    return interpreter, env


def probe_yolo_runtime(runtime_id):
    """Report exact package versions without importing either runtime into the API."""
    if not isinstance(runtime_id, str) or runtime_id not in RUNTIME_RELEASES:
        raise ValueError("未知的 YOLO 執行環境。")
    result = {"runtime_id": runtime_id, "runtime_release": RUNTIME_RELEASES[runtime_id],
              "installed": False, "state": "missing", "package_versions": {}}
    try:
        interpreter, env = yolo_worker_configuration(runtime_id)
    except ValueError:
        return result
    probe = """
import importlib.metadata as metadata
import json
versions = {}
for package in ('torch', 'ultralytics', 'yolov5'):
    try:
        versions[package] = metadata.version(package)
    except metadata.PackageNotFoundError:
        pass
print(json.dumps(versions))
"""
    try:
        process = subprocess.run(
            [str(interpreter), "-Bs", "-c", probe], env=env, check=True, capture_output=True,
            text=True, timeout=10, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        versions = json.loads(process.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        return {**result, "state": "incomplete"}
    release = versions.get("ultralytics")
    torch = versions.get("torch", "").split("+")[0]
    ready = release == RUNTIME_RELEASES[runtime_id] and torch == "2.6.0"
    return {**result, "installed": ready, "state": "ready" if ready else "incompatible",
            "package_versions": versions, "original_yolov5_available": ready and runtime_id == "legacy-8.3.203"
            and versions.get("yolov5") == "7.0.14"}


def _validate(operation, runtime_id, checkpoint, checkpoint_sha256, trusted):
    if not isinstance(operation, str) or operation not in _OPERATIONS:
        raise ValueError("未知的 YOLO 工作項目。")
    if not isinstance(runtime_id, str) or runtime_id not in RUNTIME_RELEASES:
        raise ValueError("未知的 YOLO 執行環境。")
    if trusted is not True:
        raise ValueError("請先確認 PyTorch checkpoint 的來源，再於隔離程式載入。")
    if not isinstance(checkpoint_sha256, str) or not re.fullmatch(r"[a-f0-9]{64}", checkpoint_sha256):
        raise ValueError("PyTorch 模型內容指紋格式無效。")
    candidate = Path(checkpoint)
    if candidate.suffix.lower() != ".pt" or candidate.is_symlink() or not candidate.is_file():
        raise ValueError("找不到已確認來源的原始 YOLO .pt 模型。")
    if not 0 < candidate.stat().st_size <= _MAX_CHECKPOINT_BYTES:
        raise ValueError("PyTorch 模型大小須介於 1 byte 與 1 GiB。")
    return candidate.resolve()


def _image_mask(value):
    import numpy as np
    from PIL import Image

    source = io.BytesIO(value) if isinstance(value, bytes) else Path(value)
    with Image.open(source) as image:
        return np.asarray(image.convert("L")) > 0


def execute_yolo_operation(
    operation, *, runtime_id, checkpoint, checkpoint_sha256, trusted,
    config=None, image=None, artifact_root=None, options=None, cancelled=None,
):
    """Execute in a previously isolated, pinned worker (never a request thread)."""
    checkpoint = _validate(operation, runtime_id, checkpoint, checkpoint_sha256, trusted)
    config = dict(config or {})
    if config.get("runtime_id") not in {None, runtime_id} or config.get("runtime_release") not in {None, RUNTIME_RELEASES[runtime_id]}:
        raise ValueError("模型設定與指定執行環境的版本不一致。")
    config.update(model_path=str(checkpoint), runtime_id=runtime_id, runtime_release=RUNTIME_RELEASES[runtime_id])
    if cancelled and cancelled():
        raise ValueError("工作已取消。")
    from yolo_attribution import YoloRuntime, inspect_model

    if operation == "inspect":
        result = inspect_model(checkpoint, trusted=True, config=config, expected_sha256=checkpoint_sha256)
        result["default_config"].pop("model_path", None)
        return result
    if not isinstance(image, bytes) or not image:
        raise ValueError("請提供原始影像內容。")

    runtime = YoloRuntime(config, trusted=True, expected_sha256=checkpoint_sha256)
    if operation == "infer":
        return runtime.infer(image, artifact_root=artifact_root)
    values = dict(options or {})
    if set(values) - _GRADCAM_OPTIONS or type(values.get("output_index")) is not int:
        raise ValueError("請選取本次推論的實際偵測框及有效的歸因設定。")
    randomization = values.pop("randomization", False)
    if values.get("mask") is not None:
        values["mask"] = _image_mask(values["mask"])
    result = runtime.gradcam(image, artifact_root=artifact_root, cancelled=cancelled, **values)
    result["randomization_sanity"] = (
        runtime.randomization_sanity(image, result["target"], seed=values.get("seed", 42), cancelled=cancelled)
        if randomization else {"status": "unavailable", "reason": "未執行權重隨機化檢查"}
    )
    return result


def run_yolo_worker(
    operation, *, runtime_id, checkpoint, checkpoint_sha256, trusted,
    config=None, image=None, artifact_root=None, options=None,
):
    """Run a bounded subprocess for inspection or a single inference operation."""
    checkpoint = _validate(operation, runtime_id, checkpoint, checkpoint_sha256, trusted)
    interpreter, env = yolo_worker_configuration(runtime_id)
    with tempfile.TemporaryDirectory(prefix="lv-yolo-worker-") as working:
        private = Path(working)
        request = private / "request.json"
        result = private / "result.json"
        values = dict(options or {})
        if isinstance(values.get("mask"), bytes):
            mask = private / "mask.png"
            mask.write_bytes(values["mask"])
            values["mask"] = str(mask)
        elif isinstance(values.get("mask"), Path):
            values["mask"] = str(values["mask"].resolve())
        request.write_text(json.dumps({
            "operation": operation, "runtime_id": runtime_id, "checkpoint": str(checkpoint),
            "checkpoint_sha256": checkpoint_sha256, "trusted": trusted, "config": config,
            "artifact_root": str(Path(artifact_root).resolve()) if artifact_root is not None else None,
            "options": values,
        }), encoding="utf-8")
        if image is not None:
            (private / "image").write_bytes(image)
        env.update(YOLO_CONFIG_DIR=str(private / "settings"), MPLCONFIGDIR=str(private / "matplotlib"))
        try:
            with subprocess.Popen(
                [str(interpreter), "-Bs", str(Path(__file__).resolve()), str(private), "--monitor-parent"],
                cwd=private, env=env, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            ) as process:
                try:
                    returncode = process.wait(timeout=1800 if operation == "gradcam" else 120)
                except BaseException:
                    process.kill()
                    process.wait()
                    raise
            response = json.loads(result.read_text(encoding="utf-8")) if returncode == 0 else {}
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            raise ValueError("YOLO 執行程序中斷；請檢查本機固定版本環境再試。") from exc
        if "value" not in response:
            raise ValueError(response.get("error") or "YOLO 執行程序未回傳可用結果。")
        return response["value"]


def match_detector_target(deployment_run, gradient_run, selected, *, box_atol=.01, score_atol=.01):
    """Match the whole per-image output before mapping the chosen native candidate."""
    deploy = deployment_run["prediction"]
    gradient = gradient_run["prediction"]
    if deploy["task"] != "detection" or gradient["task"] != "detection":
        raise ValueError("此功能需要偵測模型輸出")
    source_rows, target_rows = deploy["detections"], gradient["detections"]
    if selected not in source_rows:
        raise ValueError("所選框不屬於此推論結果")
    matched_input = deployment_run.get("input_sha256") and gradient_run.get("input_sha256")
    if matched_input and deployment_run["input_sha256"] != gradient_run["input_sha256"]:
        raise ValueError("配套模型的實際輸入 tensor 不同，請先核對縮放、色彩與正規化；不能把其他輸入的熱圖套回原模型")
    identity = {"deployment_contract": deployment_run["contract_id"], "gradient_contract": gradient_run["contract_id"]}
    index = source_rows.index(selected)
    if (identity["deployment_contract"] == identity["gradient_contract"] and matched_input
            and deployment_run.get("output_sha256") and deployment_run["output_sha256"] == gradient_run.get("output_sha256")
            and source_rows == target_rows):
        return target_rows[index], {**identity, "status": "native_matched", "scope": "相同模型、設定與完整輸出；使用原始候選索引"}
    matches = []
    for row in source_rows:
        candidates = [candidate for candidate in target_rows if candidate["class"] == row["class"]
                      and max(abs(a - b) for a, b in zip(candidate["box"], row["box"])) <= box_atol
                      and abs(candidate["score"] - row["score"]) <= score_atol]
        if len(candidates) != 1:
            raise ValueError("部署與歸因模型的框無唯一對應；請核對設定或在配套模型另建調查")
        matches.append(candidates[0])
    if len(source_rows) != len(target_rows) or len({(row["output_index"], row["class"]) for row in matches}) != len(target_rows):
        raise ValueError("部署與歸因模型完整輸出不一致，不能直接沿用原框")
    return matches[index], {**identity, "status": "per_case_matched", "box_atol": box_atol, "score_atol": score_atol,
                            "scope": "本圖完整輸出對齊；不代表兩個計算圖或梯度等價"}


def _worker(private):
    request = json.loads((private / "request.json").read_text(encoding="utf-8"))
    operation = request.pop("operation")
    image = (private / "image").read_bytes() if (private / "image").is_file() else None
    try:
        response = {"value": execute_yolo_operation(operation, image=image, **request)}
    except ValueError as exc:
        message = str(exc)
        # Do not forward machine-local paths or implementation errors through the API.
        for value in (str(private), request["checkpoint"], request.get("artifact_root")):
            if value:
                message = message.replace(value, "本機資料")
        response = {"error": message[:500]}
    (private / "result.json").write_text(json.dumps(response, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def _monitor_parent_pipe():
    # Only the parent holds the write endpoint. Its exit or cancellation
    # closes the pipe on Windows and POSIX even if it cannot run cleanup code.
    try:
        os.read(sys.stdin.fileno(), 1)
    except OSError:
        pass
    os._exit(1)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[2] == "--monitor-parent":
        threading.Thread(target=_monitor_parent_pipe, name="lv-yolo-parent-pipe", daemon=True).start()
        _worker(Path(sys.argv[1]))
    elif len(sys.argv) == 2:
        _worker(Path(sys.argv[1]))
