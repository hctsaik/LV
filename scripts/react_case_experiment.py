"""Controlled inference against the exact saved model and case image."""
from __future__ import annotations

import copy
import io
import tempfile
import uuid
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance
from pydantic import BaseModel, ConfigDict, Field, StrictBool

from fp_case_store import FalsePositiveCaseStore, checked_roi, digest, utc_now
from fp_external_evaluation import evaluation_runtime_config
from fp_external_models import ExternalModelRegistry
from fp_external_runtime import Runtime, _file_digest, canonical, iou
from react_detector_attribution import resolve_target, target_identity


TASK = "react_case_experiment"
REPLAY_KEYS = ("contract_id", "contract", "image_sha256", "input_sha256", "output_sha256")
LIMITATION = "僅為此圖片在指定修改下的敏感性證據；未證明根因，框消失不等於原始分數為零。"


class ExperimentSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_item_id: str = Field(min_length=1, max_length=64)
    target_class: str = Field(min_length=1, max_length=256)
    intervention_roi: list[float] = Field(min_length=4, max_length=4)
    mode: Literal["occlusion", "brightness"] = "occlusion"
    factor: float = Field(default=0.8, ge=0.1, le=2, allow_inf_nan=False)
    fill: int = Field(default=114, ge=0, le=255, strict=True)
    controls: int = Field(default=3, ge=1, le=10, strict=True)
    seed: int = Field(default=42, ge=0, strict=True)
    target_preserved: StrictBool = False


def _legacy_context(case, item, source):
    return digest(canonical({
        "source_sha256": source["sha256"],
        "item_id": item["id"],
        "roi": item["roi"],
        "label": item["label"],
        "reported": {key: case.get("external", {}).get(key) for key in ("model_id", "threshold", "raw_output")},
    }).encode())


def _resolve(case, baseline_id, target_item_id):
    baseline = next((row for row in case.get("external_runs", []) if row["id"] == baseline_id), None)
    if baseline is None:
        raise KeyError("找不到基準推論")
    item, source, _, _ = resolve_target(case, target_item_id)
    baseline_source_id = baseline.get("source_id")
    if baseline.get("source_context_id"):
        if baseline.get("source_context_id") != source["sha256"]:
            raise ValueError("基準推論的影像來源已變更，請重新執行")
    else:
        original, original_source, _, _ = resolve_target(case, baseline.get("item_id"))
        if baseline.get("context_id") != _legacy_context(case, original, original_source):
            raise ValueError("基準推論的原始區域或報案資訊已變更，請重新執行")
        baseline_source_id = baseline_source_id or original_source["id"]
        if baseline_source_id != original_source["id"]:
            raise ValueError("基準推論的影像來源已變更，請重新執行")
    if baseline_source_id != source["id"] or baseline.get("image_sha256") != source["sha256"]:
        raise ValueError("所選區域不屬於此基準影像")
    if not all(baseline.get(key) for key in REPLAY_KEYS) or not isinstance(baseline.get("config"), dict):
        raise ValueError("基準推論缺少重播紀錄，請重新執行")
    return baseline, item, source


def target_observation(prediction, label, roi, match_iou=0.1):
    if prediction["task"] == "classification":
        score = prediction["scores"].get(label)
        return {
            "status": "matched" if score is not None else "unavailable",
            "score": score,
            "final_present": prediction["class"] == label and prediction["decision"] != "abstain",
            "raw_available": True,
        }

    def match(rows):
        matching = [(iou(row["box"], roi), row) for row in rows if row["class"] == label]
        matching = [(overlap, row) for overlap, row in matching if overlap >= match_iou]
        return max(matching, key=lambda pair: (pair[0], pair[1]["score"]))[1] if matching else None

    final = match(prediction["detections"])
    raw_available = prediction["raw_candidates_available"]
    raw = match(prediction.get("candidates", [])) if raw_available else None
    chosen = raw or final
    return {
        "status": "matched" if chosen else "unmatched",
        "score": chosen["score"] if chosen else None,
        "matched_box": chosen["box"] if chosen else None,
        "final_present": final is not None,
        "raw_available": raw_available,
        "candidate_json_truncated": prediction.get("candidate_json_truncated", False),
    }


def _baseline_target(prediction, baseline_id, item, label):
    observation = target_observation(prediction, label, item["roi"])
    binding = item.get("external_target")
    if binding:
        if binding.get("run_id") != baseline_id:
            raise ValueError("所選預測框屬於另一筆推論，請選擇對應的基準紀錄")
        if binding.get("class") != label or item["label"] != label:
            raise ValueError("固定目標類別必須與所選預測框一致")
        exact = [
            row for row in prediction.get("detections", [])
            if row.get("output_index") == binding.get("output_index") and row["class"] == label and row["box"] == item["roi"]
        ]
        if len(exact) != 1:
            raise ValueError("所選框身分或座標已改變，請重新選框")
        observation.update(score=exact[0]["score"], matched_box=exact[0]["box"],
                           selected_output_index=exact[0]["output_index"])
    if observation["score"] is None:
        raise ValueError("基準推論找不到同類別且位置相符的目標，請核對爭議區域／類別")
    return observation


def _baseline_identity(baseline):
    snapshot = {key: baseline.get(key) for key in (
        *REPLAY_KEYS, "native_output_sha256", "source_id", "source_context_id", "context_id", "item_id",
        "config", "prediction", "profile_id", "profile_revision", "profile_asset_sha256",
    )}
    return digest(canonical(snapshot).encode())


def _legacy_onnx_config(baseline, registry, expected_sha):
    """Resolve an old ONNX run by its recorded weight fingerprint."""
    saved = baseline["config"]
    try:
        asset = registry.asset(expected_sha)
        if asset["format"] == "onnx":
            return {**saved, "model_path": str(registry.asset_path(expected_sha))}
    except (OSError, ValueError):
        pass
    location = saved.get("model_path")
    if isinstance(location, str) and location:
        try:
            path = Path(location).expanduser()
            if path.is_absolute() and path.suffix.lower() == ".onnx" and path.is_file():
                if _file_digest(path) == expected_sha:
                    return {**saved, "model_path": str(path.resolve())}
        except (OSError, ValueError):
            pass
    raise ValueError("此舊基準需要相同指紋的原始 ONNX 模型或已檢查的固定版本，請重新選擇模型後推論")


def prepare_experiment(case, registry, baseline_id, settings: ExperimentSettings) -> dict:
    baseline, item, source = _resolve(case, baseline_id, settings.target_item_id)
    if settings.target_class not in baseline["config"]["class_names"]:
        raise ValueError("目標類別不在模型類別表中")
    _baseline_target(baseline["prediction"], baseline_id, item, settings.target_class)
    sha = baseline["contract"].get("model_sha256")
    if baseline.get("profile_id") and baseline.get("profile_revision"):
        profile = registry.get(baseline["profile_id"], baseline["profile_revision"])
        if profile["asset"]["sha256"] != sha or baseline.get("profile_asset_sha256", sha) != sha:
            raise ValueError("基準模型的權重指紋不符，請重新執行基準推論")
        snapshot = {"id": profile["id"], "revision": profile["revision"], "asset_sha256": sha}
    else:
        _legacy_onnx_config(baseline, registry, sha)
        snapshot = {"asset_sha256": sha}
    return {
        "case_id": case["id"],
        "case_revision": case["revision"],
        "baseline_id": baseline_id,
        "baseline_identity": _baseline_identity(baseline),
        "target_item_id": item["id"],
        "target_identity": target_identity(item, source),
        "profile": snapshot,
        "settings": {
            **settings.model_dump(mode="json", include=set(ExperimentSettings.model_fields)),
            "intervention_roi": checked_roi(settings.intervention_roi),
        },
    }


def check_experiment_context(case, payload):
    if case["id"] != payload["case_id"]:
        raise ValueError("對照實驗不屬於此案件")
    baseline, item, source = _resolve(case, payload["baseline_id"], payload["target_item_id"])
    if target_identity(item, source) != payload["target_identity"] or _baseline_identity(baseline) != payload["baseline_identity"]:
        raise ValueError("基準或實驗目標已變更，請重新核對推論與選框")
    return baseline, item, source


def _interventions(mode, roi, width, height, factor, controls, seed):
    x1, y1, x2, y2 = roi
    left, top = int(x1 * width), int(y1 * height)
    if mode == "brightness":
        rect = (left, top, max(left + 1, int(x2 * width)), max(top + 1, int(y2 * height)))
        return [("selected", rect, factor), ("control", rect, 1.0)]

    rw = max(1, round((x2 - x1) * width))
    rh = max(1, round((y2 - y1) * height))
    rng = np.random.default_rng(seed)
    variants = [("selected", (left, top, left + rw, top + rh), factor)]
    used = {(left, top)}
    for _ in range(controls * 100):
        x = int(rng.integers(0, width - rw + 1))
        y = int(rng.integers(0, height - rh + 1))
        rect = (x, y, x + rw, y + rh)
        if (x, y) in used or iou(_normalized_rect(rect, width, height), roi) > 0.8:
            continue
        used.add((x, y))
        variants.append(("control", rect, factor))
        if len(variants) - 1 == controls:
            break
    return variants


def _normalized_rect(rect, width, height):
    left, top, right, bottom = rect
    return [left / width, top / height, right / width, bottom / height]


def _intervene(original, mode, rect, factor, fill):
    image = original.copy()
    left, top, right, bottom = rect
    if mode == "occlusion":
        ImageDraw.Draw(image).rectangle((left, top, right - 1, bottom - 1), fill=(fill,) * 3)
    else:
        image.paste(ImageEnhance.Brightness(image.crop(rect)).enhance(factor), (left, top))
    return image


def _png(image):
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _overlay(image, detections):
    preview = image.copy()
    draw = ImageDraw.Draw(preview)
    width, height = preview.size
    for detection in detections:
        x1, y1, x2, y2 = detection["box"]
        left, top = min(width - 1, int(x1 * width)), min(height - 1, int(y1 * height))
        right, bottom = min(width - 1, int(x2 * width)), min(height - 1, int(y2 * height))
        draw.rectangle((left, top, right, bottom), outline="red", width=max(2, width // 200))
    return _png(preview)


def _inference_backend(config):
    if "_evaluation_checkpoint_sha256" not in config:
        return Runtime(config).infer
    from yolo_attribution_worker import run_yolo_worker

    config = dict(config)
    sha = config.pop("_evaluation_checkpoint_sha256")
    checkpoint = config.pop("model_path")

    def infer(data, artifact_root=None):
        return run_yolo_worker("infer", runtime_id=config["runtime_id"], checkpoint=checkpoint,
                               checkpoint_sha256=sha, trusted=True, config=config, image=data,
                               artifact_root=artifact_root)

    return infer


def _variant_artifacts(context, run, artifact_root, stem, image, image_bytes):
    runtime_dir = Path(run["artifact_dir"]).resolve()
    if not runtime_dir.is_relative_to(artifact_root.resolve()):
        raise ValueError("模型輸入預覽不在本次實驗資料內")
    model_input = (runtime_dir / "model_input.png").read_bytes()
    fields = {}
    files = {"image": (f"{stem}.png", image_bytes), "model_input": (f"{stem}-model-input.png", model_input)}
    if run["prediction"]["task"] == "detection":
        files["overlay"] = (f"{stem}-overlay.png", _overlay(image, run["prediction"]["detections"]))
    for key, (name, data) in files.items():
        context.write_artifact(name, data)
        fields[f"{key}_artifact"] = name
        fields[f"{key}_sha256"] = digest(data)
    return fields


def work(payload, context):
    store = FalsePositiveCaseStore(context.workspace_root)
    case = store.load(payload["case_id"])
    baseline, item, source = check_experiment_context(case, payload)
    settings = ExperimentSettings.model_validate(payload["settings"])
    registry = ExternalModelRegistry(store.root)
    known = payload["profile"]
    if "id" in known:
        profile = registry.get(known["id"], known["revision"])
        if profile["asset"]["sha256"] != known["asset_sha256"]:
            raise ValueError("基準模型的權重指紋不符，請重新執行基準推論")
        config = evaluation_runtime_config(registry, known["id"], known["revision"])
    else:
        config = _legacy_onnx_config(baseline, registry, known["asset_sha256"])
    registered = {key: value for key, value in config.items() if key not in {"model_path", "_evaluation_checkpoint_sha256"}}
    saved = {key: value for key, value in baseline["config"].items() if key != "model_path"}
    if ((baseline.get("profile_asset_sha256") and registered != saved)
            or any(key not in registered or registered[key] != value for key, value in saved.items())):
        raise ValueError("基準模型設定已變更，請重新執行基準推論")
    context.progress(0, "核對並重播基準推論")
    infer = _inference_backend(config)
    original_bytes = store.image_path(source).read_bytes()
    if digest(original_bytes) != source["sha256"]:
        raise ValueError("基準影像內容已變更，請重新執行基準推論")
    repeated = infer(original_bytes)
    replay_keys = (*REPLAY_KEYS, "native_output_sha256")
    if any(repeated.get(key) != baseline.get(key) for key in replay_keys):
        raise ValueError("同一來源的基準輸出未重現，請先排查輸入或非決定性推論")
    original_target = _baseline_target(baseline["prediction"], baseline["id"], item, settings.target_class)
    if _baseline_target(repeated["prediction"], baseline["id"], item, settings.target_class) != original_target:
        raise ValueError("基準目標分數或座標未重現，請重新執行基準推論")

    with Image.open(io.BytesIO(original_bytes)) as source_image:
        original = source_image.convert("RGB")
    original_png = _png(original)
    context.write_artifact("original.png", original_png)
    definitions = _interventions(settings.mode, checked_roi(settings.intervention_roi), *original.size,
                                 settings.factor, settings.controls, settings.seed)
    variants = []
    for index, (role, rect, factor) in enumerate(definitions):
        context.progress((index + 1) / (len(definitions) + 1), f"外部模型對照實驗 {index + 1}/{len(definitions)}")
        stem = "selected" if role == "selected" else f"control-{index}"
        modified = _intervene(original, settings.mode, rect, factor, settings.fill)
        transformed = _png(modified)
        with tempfile.TemporaryDirectory(dir=context.artifact_dir) as temp:
            artifact_root = Path(temp)
            run = infer(transformed, artifact_root)
            if (run.get("image_sha256") != digest(transformed) or run.get("contract_id") != baseline["contract_id"]
                    or run.get("contract") != baseline["contract"]):
                raise ValueError("對照實驗未使用固定模型設定或影像，請重新執行")
            if settings.mode == "brightness" and factor == 1.0 and any(
                run.get(key) != repeated.get(key) for key in ("input_sha256", "output_sha256", "native_output_sha256")
            ):
                raise ValueError("原亮度控制未重現基準張量與結果，請重新核對來源")
            files = _variant_artifacts(context, run, artifact_root, stem, modified, transformed)
        observation = target_observation(run["prediction"], settings.target_class, item["roi"])
        interpretable = settings.target_preserved and observation["score"] is not None
        safe_run = {key: run[key] for key in (
            "id", "at", "contract_id", "contract", "runtime", "image_sha256", "geometry", "input_sha256",
            "output_sha256", "input_shape", "output_shape", "origin", "native_output_sha256",
            "native_output_shape", "execution",
        ) if key in run}
        safe_run["prediction"] = {key: value for key, value in run["prediction"].items() if key != "candidates"}
        variants.append({
            "role": role,
            "intervention_roi": _normalized_rect(rect, *original.size),
            "factor": factor,
            "run": safe_run,
            "target": observation,
            "score_drop": original_target["score"] - observation["score"] if interpretable else None,
            "status": "single_image_sensitivity" if interpretable else "inconclusive",
            **files,
        })

    evidence_id = "e_" + uuid.uuid4().hex[:12]
    experiment = {
        "id": "experiment_" + uuid.uuid4().hex[:12],
        "evidence_id": evidence_id,
        "at": utc_now(),
        "baseline_id": baseline["id"],
        "baseline_identity": payload["baseline_identity"],
        "context_id": _legacy_context(case, item, source),
        "target_identity": payload["target_identity"],
        "item_id": item["id"],
        "source_id": source["id"],
        "source_sha256": source["sha256"],
        "submitted_case_revision": payload["case_revision"],
        "job_id": context.job_id,
        "contract_id": baseline["contract_id"],
        "target_class": settings.target_class,
        "target_roi": item["roi"],
        "mode": settings.mode,
        "seed": settings.seed,
        "fill": settings.fill,
        "target_preserved_declared": settings.target_preserved,
        "baseline_target": original_target,
        "requested_controls": settings.controls if settings.mode == "occlusion" else 1,
        "available_controls": len(variants) - 1,
        "original_image_artifact": "original.png",
        "original_image_sha256": digest(original_png),
        "variants": variants,
        "limitation": LIMITATION,
    }
    evidence = {
        "id": evidence_id, "role": "external_experiment", "text": "外部模型對照實驗（單圖敏感性）",
        "at": experiment["at"], "experiment_id": experiment["id"], "baseline_id": baseline["id"],
        "item_id": item["id"], "source_id": source["id"], "target_class": settings.target_class,
        "mode": settings.mode, "target_preserved_declared": settings.target_preserved,
        "baseline_target": copy.deepcopy(original_target),
        "variants": [{
            **{key: copy.deepcopy(row[key]) for key in ("role", "intervention_roi", "factor", "target", "score_drop", "status")},
            "run_id": row["run"]["id"],
        } for row in variants],
        "limitation": LIMITATION,
    }
    context.progress(1, "對照實驗完成")
    return {"experiment": experiment, "evidence": evidence}
