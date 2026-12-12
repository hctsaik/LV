"""Bind the original detector Grad-CAM worker to durable React case records."""

from __future__ import annotations

import copy
import json
import re
import uuid
from pathlib import Path

from PIL import Image

from fp_case_store import FalsePositiveCaseStore, digest, public_case, utc_now
from fp_external_models import ExternalModelRegistry
from fp_external_runtime import canonical


TASK = "react_detector_gradcam"
ATTESTATION_ASSETS = {"source.png", "model_input.png", "overlay.png", "localization_mask.png",
                      "maps.npz", "tensors.npz", "attribution.json"}
LEGACY_OPTIONAL_SETTINGS = ("seed", "layer_level", "protocol_version", "fill_methods", "max_overlap", "control_strategy")


def bind_detection(store, case, run, output_index, class_name):
    detection = next((row for row in run.get("prediction", {}).get("detections", [])
                      if row.get("output_index") == output_index and row.get("class") == class_name), None)
    if detection is None:
        raise ValueError("所選框不屬於這次模型推論的最終偵測結果。")
    source_id = run.get("source_id")
    source = next((row for row in case["sources"] if row["id"] == source_id), None)
    if source is None or (run.get("source_context_id") or run.get("image_sha256")) != source.get("sha256"):
        raise ValueError("原始影像已變更，請重新執行推論再選框。")
    identity = {"run_id": run["id"], "output_index": output_index, "class": class_name}
    items = [item for item in case["items"] if not item.get("withdrawn")]
    previous = next((item for item in items if item.get("external_target") == identity), None)
    if previous is not None:
        return previous, False
    item = next((row for row in items if row["source_id"] == source_id
                 and row["roi"] == detection["box"] and row["label"] == class_name), None)
    if item is None:
        item = store.add_region(case, source_id, detection["box"], class_name, detection["score"],
                                str(output_index), "external_inference")
    item["external_target"] = identity
    return item, True


def target_identity(item, source):
    snapshot = {"source": source["sha256"], "id": item["id"], "roi": item["roi"],
                "label": item["label"], "target": item.get("external_target"),
                "withdrawn": bool(item.get("withdrawn"))}
    if item.get("region_version"):
        snapshot["region_version"] = item["region_version"]
    return digest(canonical(snapshot).encode())


def resolve_target(case, item_id):
    item = next((row for row in case["items"] if row["id"] == item_id and not row.get("withdrawn")), None)
    if item is None:
        raise KeyError("所選區域已撤回或不存在，請回到案件重新選擇。")
    source = next((row for row in case["sources"] if row["id"] == item["source_id"]), None)
    if source is None:
        raise KeyError("找不到所選區域的原始影像。")
    link = item.get("external_target")
    run = next((row for row in case.get("external_runs", [])
                if link and row["id"] == link.get("run_id")), None)
    detection = None
    if run is not None and run.get("source_id") == source["id"] and (run.get("source_context_id") or run.get("image_sha256")) == source["sha256"]:
        detection = next((row for row in run.get("prediction", {}).get("detections", [])
                          if row.get("output_index") == link["output_index"] and row.get("class") == link["class"]), None)
    return item, source, run, detection


def checkpoint_profile(registry, run):
    profile = registry.get(run["profile_id"], run["profile_revision"])
    asset = profile.get("gradient_asset") or profile["asset"]
    if asset["format"] != "pt":
        raise ValueError("這個模型目前只能推論。請在模型庫加上對應的 PyTorch 模型，或回案件進行對照實驗。")
    config = registry.runtime_config(profile["id"], profile["revision"], gradient=True)
    return profile, asset, config


def safe_report(value, artifact):
    """Convert only generated files under the case's job directory to relative names."""
    if isinstance(value, dict):
        return {key: safe_report(item, artifact) for key, item in value.items()}
    if isinstance(value, list):
        return [safe_report(item, artifact) for item in value]
    if isinstance(value, str) and Path(value).is_absolute():
        path = Path(value)
        return path.relative_to(artifact).as_posix() if path.is_relative_to(artifact) else ""
    return value


def work(payload, context):
    from yolo_attribution_worker import execute_yolo_operation, match_detector_target

    store = FalsePositiveCaseStore(context.workspace_root)
    case = store.load(payload["case_id"])
    item, source, run, selected = resolve_target(case, payload["item_id"])
    if selected is None or target_identity(item, source) != payload["target_identity"]:
        raise ValueError("所選區域或模型框已改變，請回案件重新選擇。")
    profile, asset, config = checkpoint_profile(ExternalModelRegistry(store.root), run)
    if asset["sha256"] != payload["checkpoint_sha256"] or config.get("runtime_id") != payload["runtime_id"]:
        raise ValueError("所選框的模型內容已變更，請回案件重新選擇。")
    checkpoint = Path(config.pop("model_path"))
    image = store.image_path(source).read_bytes()
    worker = dict(runtime_id=payload["runtime_id"], checkpoint=checkpoint,
                  checkpoint_sha256=asset["sha256"], trusted=True, config=config, image=image,
                  cancelled=context.check_cancelled)
    context.progress(.1, "核對完整原圖與所選模型框")
    current = execute_yolo_operation("infer", **worker)
    mapped, correspondence = match_detector_target(run, current, selected)
    context.progress(.3, "計算所選框的模型歸因")
    settings = payload["settings"]
    mask = payload.get("mask")
    options = {
        **{key: settings[key] for key in ("method", "scalar", "fractions", "controls", "randomization")},
        **{key: settings[key] for key in LEGACY_OPTIONAL_SETTINGS if key in settings},
        "output_index": mapped["output_index"], "class_index": config["class_names"].index(mapped["class"]),
        "profile_revision": str(profile["revision"]),
        "case_context": {"case_id": case["id"], "item_id": item["id"], "source_id": source["id"],
                         "target_identity": payload["target_identity"], "run_id": run["id"]},
    }
    if mask:
        options["mask"] = store.image_path(mask)
    result = execute_yolo_operation("gradcam", artifact_root=context.artifact_dir, options=options, **worker)
    artifact = Path(result["artifact_dir"]).resolve()
    if not artifact.is_relative_to(context.artifact_dir.resolve()):
        raise ValueError("歸因結果的資產位置無效。")
    if mask:
        with Image.open(store.image_path(mask)) as original:
            binary = original.convert("L").point(lambda value: 255 if value else 0)
            binary.save(artifact / "localization_mask.png")
        result["localization_mask"] = {"source_sha256": mask["sha256"], "artifact": "localization_mask.png",
                                       "artifact_sha256": digest((artifact / "localization_mask.png").read_bytes()),
                                       "conversion": "L > 0", "size": mask["size"]}
    result.update(case_id=case["id"], item_id=item["id"], source_id=source["id"], source_sha256=source["sha256"],
                  run_id=run["id"], target_identity=payload["target_identity"], profile_id=profile["id"],
                  profile_revision=profile["revision"], correspondence=correspondence,
                  historical_parity=run.get("parity"), attribution_source="PyTorch 模型歸因",
                  deployment_detection=selected)
    result["artifact_relative"] = artifact.relative_to(context.artifact_dir).as_posix()
    context.progress(.98, "保存熱圖、原始數值與檢查結果")
    report = public_case(safe_report(result, artifact))
    (artifact / "attribution.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                                               encoding="utf-8")
    return {"attribution": report, "source": {"id": source["id"], "sha256": source["sha256"]}}


def artifact_entries(job, result):
    base = result.get("artifact_relative", "")
    for entry in job["artifacts"]:
        path = Path(entry["path"])
        if not base or not path.is_relative_to(base):
            continue
        name = path.relative_to(base).as_posix()
        if name in ATTESTATION_ASSETS or re.fullmatch(r"perturbations/variant_\d{3,5}\.png", name):
            yield name, entry


def stored_report(store, job, *, verify_all=False):
    """Read newly generated reports and the protected Streamlit artifact format."""
    result = store.result(job["id"], verify_all=verify_all)["attribution"]
    if "artifact_relative" in result:
        return result
    root = store.artifact_dir(job["id"]).resolve()
    directory = result.get("artifact_dir", "")
    if directory.startswith("@artifact/"):
        directory = root / directory.removeprefix("@artifact/")
    directory = Path(directory).resolve()
    if directory == root or not directory.is_relative_to(root):
        raise ValueError("舊版熱圖的資產位置無效。")

    def resolve_reference(value):
        if isinstance(value, dict):
            return {key: resolve_reference(item) for key, item in value.items()}
        if isinstance(value, list):
            return [resolve_reference(item) for item in value]
        if isinstance(value, str) and value.startswith("@artifact/"):
            return str((root / value.removeprefix("@artifact/")).resolve())
        return value

    public = public_case(safe_report(resolve_reference(result), directory))
    return {**public, "artifact_relative": directory.relative_to(root).as_posix()}


def job_settings(job):
    payload = job["payload"]
    if job["task"] == TASK:
        return payload["settings"]
    settings = {"method": payload.get("method", "positive"), "scalar": payload.get("scalar", "confidence"),
                "fractions": payload.get("fractions", [0.1, 0.25, 0.5]), "controls": payload.get("controls", 3),
                "randomization": payload.get("randomization", False)}
    settings.update({key: payload[key] for key in LEGACY_OPTIONAL_SETTINGS if key in payload})
    if source := payload.get("mask_source"):
        settings["mask_sha256"] = source.get("sha256")
    return settings


def job_is_for_region(job, case_id, item_id):
    if job.get("context", {}).get("case_id") != case_id or job.get("payload", {}).get("item_id") != item_id:
        return False
    return job["task"] == TASK or (job["task"] == "gradcam" and job["state"] == "succeeded")


def attach_case_evidence(case, result, overlay_sha):
    item, source, _, _ = resolve_target(case, result["item_id"])
    if target_identity(item, source) != result["target_identity"]:
        raise ValueError("案件區域已變更；已完成熱圖仍保留於工作紀錄。")
    attributions = case.setdefault("attributions", [])
    previous = next((row for row in attributions if row["id"] == result["id"]), None)
    if previous:
        return previous["evidence_id"], False
    evidence_id = "e_" + uuid.uuid4().hex[:12]
    attributions.append({**copy.deepcopy(result), "evidence_id": evidence_id, "overlay_sha256": overlay_sha})
    details = {key: result[key] for key in ("item_id", "source_id", "profile_id", "profile_revision", "target_identity", "correspondence")}
    case["evidence"].append({"id": evidence_id, "role": "model_attribution", "text": "所選框的 PyTorch 模型歸因",
                             "at": utc_now(), "attribution_id": result["id"], **details})
    return evidence_id, True
