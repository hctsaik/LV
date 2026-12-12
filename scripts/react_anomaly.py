"""React worker helpers for building and persisting LV anomaly banks."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np


class MissingYoloTrainingObjects(ValueError):
    """Training images exist but yielded no YOLO objects."""


def cache_root() -> Path:
    repo = Path(__file__).resolve().parent.parent
    return Path(os.environ.get("LV_CACHE_DIR") or (repo / ".lv_cache")).resolve()


def saved_anomaly_model_dir(model_id: str) -> Path:
    if not re.fullmatch(r"am_[0-9a-f]{16}", model_id):
        raise ValueError("模型識別碼格式無效")
    return cache_root() / "react_anomaly_models" / model_id



def dataset_anomaly_model_slot(training_folder: str) -> tuple[Path, str]:
    from object_eval import dataset_cache_dir

    folder = Path(training_folder).expanduser().resolve(strict=True)
    if not folder.is_dir():
        raise ValueError("訓練位置不是資料夾")
    slot = dataset_cache_dir(folder, "anomaly_model")
    directory = slot.parent.resolve()
    root = cache_root()
    if not directory.is_relative_to(root) or directory.is_relative_to(folder):
        raise ValueError("模型暫存目錄必須在資料集之外的應用程式快取")
    target = directory / slot.name
    return target, ".lv_cache/" + target.relative_to(root).as_posix()


def _dataset_slot_snapshot(slot: Path) -> Path:
    snapshot = slot.resolve(strict=True)
    if snapshot.parent != slot.parent / ".lv-model-versions":
        raise ValueError("模型暫存目錄位置無效")
    saved_anomaly_model_dir(snapshot.name)
    return snapshot


def _snapshot_matches_saved_model(snapshot: Path) -> bool:
    manifest = snapshot / "manifest.json"
    if manifest.is_symlink() or not manifest.is_file():
        return False
    return json.loads(manifest.read_text(encoding="utf-8")).get("model_id") == snapshot.name


def publish_dataset_anomaly_model(model_id: str, training_folder: str) -> str | None:
    slot, display = dataset_anomaly_model_slot(training_folder)
    package = saved_anomaly_model_dir(model_id)
    previous = None
    if slot.is_symlink():
        previous = _dataset_slot_snapshot(slot)
        if not _snapshot_matches_saved_model(previous):
            return None
    elif slot.exists():
        return None
    slot.parent.mkdir(parents=True, exist_ok=True)
    snapshots = slot.parent / ".lv-model-versions"
    if snapshots.is_symlink():
        raise ValueError("模型暫存目錄位置無效")
    snapshots.mkdir(exist_ok=True)
    snapshot = snapshots / model_id
    with tempfile.TemporaryDirectory(prefix=".model-link-", dir=slot.parent) as stage:
        link = Path(stage) / slot.name
        # Streamlit can write to this path. Keep that compatibility copy
        # independent from the immutable ID-addressed React package.
        staged_package = Path(stage) / "package"
        shutil.copytree(package, staged_package)
        os.replace(staged_package, snapshot)
        try:
            link.symlink_to(os.path.relpath(snapshot, slot.parent), target_is_directory=True)
            os.replace(link, slot)
        except OSError:
            shutil.rmtree(snapshot, ignore_errors=True)
            raise
    if previous is not None:
        shutil.rmtree(previous, ignore_errors=True)
    return display


def load_dataset_anomaly_model(training_folder: str) -> tuple[dict, dict, str]:
    slot, display = dataset_anomaly_model_slot(training_folder)
    snapshot = _dataset_slot_snapshot(slot) if slot.is_symlink() else None
    if snapshot and _snapshot_matches_saved_model(snapshot):
        bundle, view = load_bundle(snapshot.name)
    else:
        # Existing Streamlit directories are read as-is, without modifying their packages.
        bundle = load_legacy_bundle(snapshot or slot)
        model_id = "am_" + os.urandom(8).hex()
        saved = save_bundle(model_id, bundle, [training_folder])
        view = _view(model_id, bundle, source="loaded", saved_at=saved["saved_at"])
    bundle["_default_training_folder"] = training_folder
    return bundle, view, display



def scan_anomaly_candidates(model_dir: Path, targets: list[Path], objective: str, k: int, reference, *, resume: bool, progress) -> dict:
    from al_batch import run_batched
    from anomaly_bank_store import load_bank
    from object_eval import classes_for, dataset_cache_dir, list_images

    paths = list(dict.fromkeys(path for directory in targets for path in list_images(directory)))
    if not paths:
        raise ValueError("目標資料夾內找不到影像")
    class_names = next((classes for directory in targets if (classes := classes_for(directory))), None)
    checkpoint_name = f"al_batch_{objective}"
    if reference is not None:
        checkpoint_name += "_" + hashlib.sha256(np.asarray(reference, dtype=np.float32).tobytes()).hexdigest()[:8]
    checkpoint = dataset_cache_dir(targets[0], checkpoint_name)
    return run_batched(
        paths, model_dir=model_dir, checkpoint_dir=checkpoint, objective=objective, k=k,
        object_source=load_bank(model_dir)["meta"].get("object_source", "yolo"),
        class_names=class_names, dataset_dirs=targets, progress=progress, resume=resume,
        on_identity_mismatch="restart", ref_vector=reference, batch_size=20,
    )


def build_model(request: dict, *, progress=None, confirmed_objects=None) -> dict:
    """Build a Normal Bank using the same framework-free LV pipeline as Streamlit."""
    from anomaly_bank_store import confirmed_to_fewshot
    from anomaly_project import fit_projector
    from anomaly_tool import head_unlock_state, run_pipeline
    from dino_explain import checkpoint_identity
    from dino_head import train_head
    from head_adapter import attach_provenance
    from object_eval import DEFAULT_POLICY, classes_for, dataset_cache_dir, list_images
    from _utils import _DEFAULT_MODELS_DIR

    roots = [Path(value).expanduser().resolve(strict=True) for value in request["train_folders"]]
    if not roots or any(not root.is_dir() for root in roots):
        raise ValueError("請選擇存在的訓練／參考資料夾")
    image_paths: list[Path] = []
    class_names = list(request.get("class_names") or []) or None
    for root in roots:
        image_paths.extend(list_images(root))
        class_names = class_names or classes_for(root)
    image_paths = list(dict.fromkeys(image_paths))
    if not image_paths:
        raise ValueError("訓練資料夾內找不到可讀影像")

    score_mode = request["score_mode"]
    target_res = int(request["target_res"]) if score_mode == "patch" else 224
    model_name = request["model_id"]
    cache = dataset_cache_dir(roots[0], f"anomaly_patch_{score_mode}_{model_name}_r{target_res}")
    def report(frac, message):
        if progress:
            progress(max(0, min(75, round(float(frac) * 75))), 100, str(message))

    result = run_pipeline(
        image_paths,
        class_names,
        mode=request.get("mode", "two_stage"),
        score_mode=score_mode,
        sample_n=int(request["sample_n"]),
        model=model_name,
        target_res=target_res,
        confirmed={int(key): value for key, value in request.get("confirmed", {}).items()},
        confirmed_objects=confirmed_objects,
        object_source=request["object_source"],
        cache_dir=cache,
        progress=report,
    )
    if not result.get("records") or result.get("obj_emb") is None:
        if request["object_source"] == "yolo":
            raise MissingYoloTrainingObjects("找不到可用的 YOLO 標註框。可改用整張影像建立模型。")
        raise ValueError("找不到可用的 YOLO 物件或影像；請檢查資料集與物件來源設定")

    obj_emb = np.asarray(result["obj_emb"], dtype=np.float32)
    if progress:
        progress(80, 100, "建立固定參考投影與密度基準")
    normal_set = result.get("normal_set") or []
    good_mask = np.zeros(len(obj_emb), dtype=bool)
    if normal_set:
        good_mask[np.asarray(normal_set, dtype=int)] = True
    projection = fit_projector(obj_emb, good_mask if good_mask.any() else None)
    memory_bank = result.get("bank")
    vectors = getattr(memory_bank, "vectors", None)
    if score_mode == "patch" and vectors is None:
        raise ValueError("patch 模式無法建立 Normal Bank；請確認參考資料含正常物件，或改用物件級分數")
    confirmed = result.get("confirmed", request.get("confirmed")) or {}
    fewshot = confirmed_to_fewshot(confirmed, result["records"]) if confirmed else None

    from anomaly_tool import label_semantic_hint
    semantic_hint = label_semantic_hint(result["records"])
    semantic = "object" if request["object_source"] == "whole_image" else request["label_semantic"]
    labels = [row.get("label", "") for row in result["records"]]
    unlock = head_unlock_state(label_semantic=semantic, labels=labels, n_min=int(request["n_min"]))
    checkpoint = _DEFAULT_MODELS_DIR / model_name / f"{model_name}.pth"
    if not checkpoint.exists():
        checkpoint = _DEFAULT_MODELS_DIR / f"{model_name}.pth"
    recipe = {
        "model_id": model_name,
        "checkpoint_id": checkpoint_identity(checkpoint if checkpoint.exists() else None),
        "embedding_dim": int(obj_emb.shape[1]),
        "keep_aspect": True,
        "target_res": int(DEFAULT_POLICY["target_res"]),
        "pooling": str(DEFAULT_POLICY["head"]),
        "l2norm": True,
        "scope": "object_crop",
        "pad": float(DEFAULT_POLICY["pad"]),
    }
    head = None
    if semantic == "defect" and unlock["unlocked"]:
        if progress:
            progress(88, 100, "訓練語義允許的瑕疵分類頭")
        eligible = set(unlock["eligible_classes"])
        keep = [index for index, label in enumerate(labels) if label in eligible]
        head = train_head(obj_emb[keep], [labels[index] for index in keep])
        head["_model_name"] = model_name
        head["_eligible"] = sorted(eligible)
        recipe["l2norm"] = bool(head.get("l2norm", True))
        head = attach_provenance(head, **recipe)

    meta = {
        "model": model_name,
        "target_res": target_res,
        "score_mode": score_mode,
        "object_source": request["object_source"],
        "patch_dim": int(vectors.shape[1]) if vectors is not None else None,
        "obj_dim": int(obj_emb.shape[1]),
        "n_objects": len(result["records"]),
        "embedding_recipe": recipe,
        "label_semantic": semantic,
        "semantic_hint": semantic_hint,
    }
    training = None
    if result.get("scores") is not None and result.get("ranking") is not None:
        training = {
            "records": result["records"],
            "obj_emb": obj_emb,
            "scores": np.asarray(result["scores"], dtype=np.float64),
            "labels": np.asarray([record["verdict"] for record in result["records"]], dtype=object),
            "ranking": list(result["ranking"]),
            "score_projection": anomaly_score_projection(obj_emb, projection),
            "confirmed": {str(index): verdict for index, verdict in confirmed.items()},
        }
    return {
        "meta": meta,
        "bank_vectors": np.asarray(vectors, dtype=np.float32) if vectors is not None else None,
        "projection": projection,
        "fewshot": fewshot,
        "head": head,
        "_training": training,
        "built_at": time.time(),
        "summary": {
            "n_images": len(image_paths),
            "n_objects": len(result["records"]),
            "has_normal_bank": vectors is not None,
            "has_head": head is not None,
            "head_status": "能分辨瑕疵種類" if head else "只做異常偵測(不分種類)",
            "eligible_classes": (head or {}).get("_eligible") or [],
        },
    }


def score_targets(request: dict, bundle: dict, *, progress=None) -> dict:
    """Apply a built/loaded bank to target folders without changing the model package."""
    from anomaly_score import MemoryBank
    from anomaly_tool import run_pipeline
    from object_eval import classes_for, dataset_cache_dir, list_images

    roots = [Path(value).expanduser().resolve(strict=True) for value in request["target_folders"]]
    if not roots or any(not root.is_dir() for root in roots):
        raise ValueError("請選擇存在的目標資料夾")
    image_paths: list[Path] = []
    class_names = list(request.get("class_names") or []) or None
    for root in roots:
        image_paths.extend(list_images(root))
        class_names = class_names or classes_for(root)
    if not image_paths:
        raise ValueError("目標資料夾內找不到可用影像")

    meta = bundle["meta"]
    model_name = str(meta["model"])
    score_mode = str(meta["score_mode"])
    target_res = int(meta["target_res"])
    object_source = str(meta["object_source"])
    bank_vectors = bundle.get("bank_vectors")
    external_bank = MemoryBank(np.asarray(bank_vectors, dtype=np.float32)) if bank_vectors is not None else None
    projection = bundle.get("projection") or {}
    external_ref = np.asarray(projection.get("good_obj_emb"), dtype=np.float32)
    if score_mode == "patch" and external_bank is None:
        raise ValueError("patch scoring 模型缺少 Normal Bank，請重新載入有效模型")
    if score_mode == "object" and (external_ref.ndim != 2 or len(external_ref) == 0):
        raise ValueError("object scoring 模型缺少正常特徵參照，請重新載入有效模型")

    cache_dir = dataset_cache_dir(roots[0], f"anomaly_patch_{score_mode}_{model_name}_r{target_res}")
    def report(frac, message):
        if progress:
            progress(max(0, min(92, round(float(frac) * 92))), 100, str(message))

    result = run_pipeline(
        image_paths,
        class_names,
        mode="one_stage",
        score_mode=score_mode,
        sample_n=64,
        model=model_name,
        target_res=target_res,
        object_source=object_source,
        cache_dir=cache_dir,
        external_bank=external_bank,
        external_ref=external_ref if score_mode == "object" else None,
        confirmed={},
        contamination=float(request["contamination"]),
        progress=report,
    )
    if not result.get("records"):
        if object_source == "yolo":
            raise ValueError(
                "找不到 YOLO 標註：目標資料夾需含 images/ 與 labels/（YOLO .txt）。"
                "若沒有標註框，請改選「整張影像」模式。"
            )
        raise ValueError("目標資料夾內找不到符合整張影像模式的影像。")
    from anomaly_classify import classify

    scores = np.asarray(result["scores"], dtype=np.float64)
    if len(scores) != len(result["records"]) or not np.isfinite(scores).all():
        raise ValueError("模型產生的目標分數無效或索引未對齊")
    classification = classify(scores, confirmed={}, contamination=float(request["contamination"]))
    fewshot = bundle.get("fewshot") or []
    aligned, unmatched = ({}, 0)
    if fewshot:
        from anomaly_bank_store import match_fewshot_to_indices
        aligned, unmatched = match_fewshot_to_indices(fewshot, result["records"])
    identity_vectors = bank_vectors if bank_vectors is not None else external_ref
    model_bank_sha256 = hashlib.sha256(
        str(identity_vectors.dtype).encode("ascii")
        + json.dumps(list(identity_vectors.shape), separators=(",", ":")).encode("ascii")
        + np.ascontiguousarray(identity_vectors, dtype=np.float32).tobytes()
    ).hexdigest()
    return {
        "records": result["records"],
        # The React prelabel workflow reuses the same object-level embeddings and
        # model head as Streamlit; keep them worker-private, never in the API view.
        "obj_emb": np.asarray(result["obj_emb"], dtype=np.float32)
        if result.get("obj_emb") is not None else None,
        "cluster": result.get("cluster"),
        "scores": scores,
        "labels": np.asarray(classification["labels"], dtype=object),
        "ranking": list(classification["ranking"]),
        "threshold": float(classification["threshold"]),
        "n_bad": int(classification["n_bad"]),
        "auroc": classification.get("auroc"),
        "score_mode": score_mode,
        "model_id": model_name,
        "model_meta": copy.deepcopy(meta),
        "model_bank_sha256": model_bank_sha256,
        "object_source": object_source,
        "target_folders": [str(root) for root in roots],
        "cache_dir": str(cache_dir),
        "bank": result.get("bank"),
        "skipped_count": len(result.get("skipped") or []),
        "fewshot_aligned": {str(key): value for key, value in aligned.items()},
        "fewshot_unmatched": int(unmatched),
        "confirmed": {},
        "contamination": float(request["contamination"]),
        "revision": 1,
        "created_at": time.time(),
    }


def anomaly_run_view(run: dict) -> dict:
    scores = np.asarray(run["scores"], dtype=float)
    labels = sorted({str(row.get("label") or "") for row in run["records"] if row.get("label")})
    verdicts = np.asarray(run["labels"], dtype=object)
    return {
        "run_id": run["run_id"],
        "revision": int(run["revision"]),
        "model_id": run["model_id"],
        "model_bundle_id": run.get("model_bundle_id"),
        "model_meta": {key: value for key, value in run["model_meta"].items()},
        "model_bank_sha256": run["model_bank_sha256"],
        "score_mode": run["score_mode"],
        "object_source": run["object_source"],
        "n_objects": len(run["records"]),
        "n_bad": int(run["n_bad"]),
        "threshold": float(run["threshold"]),
        "auroc": run.get("auroc"),
        "score_min": float(scores.min()) if len(scores) else None,
        "score_max": float(scores.max()) if len(scores) else None,
        "class_labels": labels,
        "verdict_counts": {
            "good": int(np.count_nonzero(verdicts == "good")),
            "bad": int(np.count_nonzero(verdicts == "bad")),
        },
        "confirmed_count": len(run.get("confirmed") or {}),
        "fewshot_aligned": len(run.get("fewshot_aligned") or {}),
        "fewshot_unmatched": int(run.get("fewshot_unmatched") or 0),
        "skipped_count": int(run.get("skipped_count") or 0),
        "created_at": run["created_at"],
    }


def anomaly_method_snapshot(run: dict) -> dict:
    return {
        "model_id": run["model_id"],
        "score_mode": run["score_mode"],
        "threshold": float(run["threshold"]),
        "n_objects": len(run["records"]),
        "targets": tuple(sorted({str(Path(path).expanduser().resolve()) for path in run["target_folders"]})),
        "records": [
            {"path": row.get("image_path") or row.get("path"), "obj_index": row["obj_index"], "verdict": str(label)}
            for row, label in zip(run["records"], run["labels"], strict=True)
        ],
    }


def anomaly_sampling_options(run: dict, head: dict | None, *, k: int, per_cluster: int) -> dict:
    from active_learning import priority_score, select_for_labeling
    from active_loop import confusion_targeted_priority
    from anomaly_tool import gate_threshold
    from dino_head import gated_predict, predict_head

    scores = run["scores"]
    embeddings = run.get("obj_emb")
    proba = None
    clusters = (run.get("cluster") or {}).get("labels")
    verdicts = ["可疑" if verdict == "bad" else "正常" for verdict in run["labels"]]
    if head is not None and embeddings is not None:
        try:
            predicted, _confidence, proba = predict_head(head, embeddings)
            gate = gate_threshold(scores, contamination=0.05, confirmed=run["confirmed"], mode="quantile")
            verdicts = gated_predict(head, embeddings, scores, anomaly_threshold=gate["threshold"], min_conf=0.5)
            clusters = predicted
        except (ValueError, TypeError, KeyError, AttributeError):
            proba = None
    options = {}
    for mode, weight in (("novelty", 0.4), ("confusion", None), ("balanced", 1.0), ("pure", 0.0)):
        if proba is None and mode != "pure":
            options[mode] = None
            continue
        priority = (confusion_targeted_priority(scores, proba, w_novelty=1.0, w_entropy=1.0)
                    if weight is None else priority_score(scores, head_proba=proba, anomaly_threshold=run["threshold"],
                                                         w_boundary=weight, w_disagreement=weight))
        selected = select_for_labeling(priority, k=k, cluster_labels=clusters, max_per_cluster=per_cluster)
        options[mode] = [anomaly_sampling_item(run, index, float(priority[index]), verdicts[index]) for index in selected]
    return options


def anomaly_sampling_item(run: dict, index: int, priority: float, verdict: str) -> dict:
    record = run["records"][index]
    return {
        "index": index, "filename": Path(record["image_path"]).name, "label": str(record.get("label") or ""),
        "obj_index": int(record["obj_index"]), "score": float(run["scores"][index]),
        "priority": priority, "verdict": verdict,
    }


ANOMALY_PREDICTION_PREFIX = "lv-anomaly-predictions:"


def anomaly_prediction_directory(artifact_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", artifact_id):
        raise ValueError("無效的異常預測識別碼")
    directory = cache_root() / "react_anomaly_predictions" / artifact_id
    if directory.parent.is_symlink() or directory.is_symlink():
        raise ValueError("無效的異常預測資料夾")
    return directory


def write_anomaly_patch_predictions(run: dict, artifact_id: str, *, quantile: float, min_area_frac: float, progress) -> dict:
    from anomaly_bank_store import assert_safe_bank_dir
    from anomaly_score import score_object
    from heatmap_to_boxes import boxes_by_image, write_boxes
    from interaction import bbox_to_pixels
    from object_eval import _adaptive_pad_px, dataset_cache_dir
    from patch_features import embed_objects_patch
    from safe_io import safe_open_image

    roots = [Path(folder).resolve() for folder in run["target_folders"]]
    destination = anomaly_prediction_directory(artifact_id)
    assert_safe_bank_dir(destination, roots)
    records = run["records"]
    record_paths = [Path(record["image_path"]).resolve(strict=True) for record in records]
    if not all(any(path.is_relative_to(root) for root in roots) for path in record_paths):
        raise ValueError("有影像位於原始目標資料夾以外")
    paths_by_stem = {path.stem: path for path in record_paths}
    if len(paths_by_stem) != len(set(record_paths)):
        raise ValueError("偵測結果含同名影像，請分開各來源資料夾產生 YOLO 預標。")

    model, res = (run["model_meta"][key] for key in ("model", "target_res"))
    features = embed_objects_patch(
        records, model=model, target_res=res,
        cache_dir=dataset_cache_dir(roots[0], f"anomaly_patch_patch_{model}_r{res}"),
        progress=lambda done, total: progress({"images_processed": done, "images_total": total}),
    )
    sizes = {}
    objects = []
    for record, path, feature in zip(records, record_paths, features, strict=True):
        if path not in sizes:
            image = safe_open_image(path)
            sizes[path] = image.size if image is not None else None
        if sizes[path] is None:
            continue
        width, height = sizes[path]
        _, scores = score_object(feature["feats"], feature["grid"], run["bank"])
        region = bbox_to_pixels(*record["bbox"], width, height, pad_px=_adaptive_pad_px(record["bbox"], width, height, 0.12))
        objects.append({"image_path": str(path), "pmap": scores, "image_size": (width, height), "region": region})
    if not objects:
        raise ValueError("找不到可供預標的影像。")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".predictions-", dir=destination.parent) as stage:
        payload = Path(stage) / "payload"
        summary = write_boxes(boxes_by_image(objects, quantile=quantile, min_area_frac=min_area_frac), payload)
        (payload / "manifest.json").write_text(json.dumps({"schema_version": 1, "target_folders": [str(root) for root in roots]}), encoding="utf-8")
        os.replace(payload, destination)
    return {"prediction_folder": ANOMALY_PREDICTION_PREFIX + artifact_id, "n_images": summary["n_images"], "n_boxes": summary["n_boxes"]}


def explain_anomaly_record(record: dict, meta: dict, head: dict | None, options: dict) -> dict:
    from base64 import b64encode

    from dino_explain import ExplainRequest, attention_map
    from explanation_render import export_png_bytes, metadata_dict, render_grid, render_overlay
    from gradcam_explain import target_positive_norm, token_gradcam_map
    from head_adapter import provenance_of
    from interaction import bbox_to_pixels, crop_bbox
    from object_eval import DEFAULT_POLICY, _adaptive_pad_px
    from safe_io import safe_open_image

    model = str(meta["model"])
    if not model.startswith("dinov2"):
        raise ValueError("DINO Attention 與 Grad-CAM 需要 DINOv2 模型。")
    gradcam = options["method"] == "gradcam"
    if gradcam and head is None:
        raise ValueError("此模型沒有可微分的瑕疵分類頭。")
    scope = options["scope"]
    recipe = (provenance_of(head) if gradcam else dict(meta.get("embedding_recipe") or {})) or {}
    if recipe.get("scope") != scope:
        recipe = {}
    path = Path(record["image_path"])
    image = safe_open_image(path)
    if image is None:
        raise ValueError("無法讀取原始影像。")
    is_crop = scope == "object_crop"
    pad = float(recipe.get("pad", DEFAULT_POLICY["pad"])) if is_crop else None
    crop_pixels = None
    input_image = image
    if is_crop:
        bbox = record["bbox"]
        pad_px = _adaptive_pad_px(bbox, *image.size, pad)
        crop_pixels = bbox_to_pixels(*bbox, *image.size, pad_px=pad_px)
        input_image = crop_bbox(image, *bbox, pad_px=pad_px)
    source_id = hashlib.sha256(f"{path}:{record['obj_index']}:{path.stat().st_mtime_ns}".encode("utf-8")).hexdigest()
    request = ExplainRequest(
        image=input_image, source_id=source_id, scope=scope, model_id=model,
        keep_aspect=bool(recipe.get("keep_aspect", is_crop)), target_res=int(recipe.get("target_res", 224)),
        pooling=str(recipe.get("pooling", DEFAULT_POLICY["head"] if is_crop else "cls")),
        method=options["attention_method"], head_index=options["head_index"],
        original_size=image.size, crop_bbox_px=crop_pixels, pad=pad,
    )
    if gradcam:
        result = token_gradcam_map(request, head, target_class=options["target_class"])
        signed = options["display_mode"] == "signed"
        scores = result.display_patch_scores if signed else target_positive_norm(result.raw_patch_scores)
    else:
        result = attention_map(request)
        signed = False
        scores = result.display_patch_scores
    def render_scores(values, opacity, is_signed):
        return render_overlay(result.input_image, values, alpha=opacity,
                              cmap="blue_white_red" if gradcam else "viridis", signed=is_signed)

    overlay = render_scores(scores, options["opacity"], signed)
    if options["grid"]:
        overlay = render_grid(overlay, result.grid)
    image.thumbnail((900, 900))
    payload = {"method": options["method"], "metadata": metadata_dict(result),
               "grid": list(result.grid), "input_size": list(result.input_image.size), **{
        key: b64encode(export_png_bytes(bitmap)).decode("ascii")
        for key, bitmap in (("overlay", overlay), ("original", image), ("model_input", result.input_image),
                            ("overlay_default", render_scores(result.display_patch_scores, 0.45, gradcam)),
                            ("overlay_full_strength", render_scores(result.display_patch_scores, 1.0, gradcam)))
    }}
    if gradcam:
        positive = target_positive_norm(result.raw_patch_scores)
        for key, opacity in (("positive_overlay_default", 0.45), ("positive_overlay_full_strength", 1.0)):
            payload[key] = b64encode(export_png_bytes(render_scores(positive, opacity, False))).decode("ascii")
    return payload


def compare_anomaly_methods(a: dict, b: dict, run: dict, *, group_by_folder: bool, metadata: dict | None = None, metadata_field: str | None = None) -> dict:
    from paired_compare import paired_compare
    from run_pairing import compare_inputs, pair_runs

    current = anomaly_method_snapshot(run)
    if a["targets"] != b["targets"] or a["targets"] != current["targets"]:
        raise ValueError("A、B 和目前人工確認結果必須來自相同的目標資料夾。")
    inputs = compare_inputs(a["records"], b["records"], run.get("confirmed") or {}, current["records"])
    paired = pair_runs(inputs["run_a_err"], inputs["run_b_err"])
    files = [item_id.rsplit("#", 1)[0] for item_id in paired["ids"]]
    if metadata_field:
        values = metadata or {}
        groups = [values.get(path, {}).get(metadata_field) or "(無資料)" for path in files]
    else:
        groups = [Path(path).parent.name for path in files] if group_by_folder else None
    stats = paired_compare(paired["a"], paired["b"], higher_is_better=False, groups=groups) if paired["n_common"] else None
    return {
        "stats": stats,
        "n_labeled": inputs["n_labeled"],
        "only_a": len(paired["only_a"]),
        "only_b": len(paired["only_b"]),
        "dropped": len(paired["dropped"]),
    }


def anomaly_score_projection(obj_emb, model_projection: dict | None) -> dict | None:
    """Project scored objects exactly as the Streamlit score scatter does."""
    if obj_emb is None:
        return None
    embeddings = np.asarray(obj_emb)
    if embeddings.ndim != 2 or min(embeddings.shape) < 2 or not np.isfinite(embeddings).all():
        return None
    reference = np.empty((0, 2), dtype=float)
    mean = np.asarray((model_projection or {}).get("mean", []))
    components = np.asarray((model_projection or {}).get("components", []))
    if (model_projection and mean.shape == (embeddings.shape[1],)
            and components.ndim == 2 and components.shape[1] == embeddings.shape[1]):
        from anomaly_project import transform_new

        coords = transform_new(model_projection, embeddings)
        reference = np.asarray(model_projection.get("ref_coords", reference), dtype=float)
        method = "fixed_reference"
    else:
        embeddings = np.asarray(embeddings, dtype=float)
        centered = embeddings - embeddings.mean(axis=0, keepdims=True)
        try:
            left, values, _ = np.linalg.svd(centered, full_matrices=False)
            coords = left[:, :2] * values[:2]
        except np.linalg.LinAlgError:
            coords = centered[:, :2]
        method = "centered_svd"
    if coords.ndim != 2 or coords.shape[1] < 2 or not np.isfinite(coords[:, :2]).all():
        return None
    if reference.ndim != 2 or reference.shape[1] < 2:
        reference = np.empty((0, 2), dtype=float)
    reference = reference[np.isfinite(reference[:, :2]).all(axis=1), :2]
    return {"coords": coords[:, :2], "reference": reference, "method": method}


def _anomaly_filtered_indices(
    run: dict,
    verdict: str | None,
    class_label: str | None,
    score_min: float | None,
    score_max: float | None,
    class_labels: list[str] | None = None,
) -> list[int]:
    scores, labels, records = run["scores"], run["labels"], run["records"]
    return [
        int(index) for index in run["ranking"]
        if (not verdict or labels[index] == verdict)
        and (not class_label or str(records[index].get("label") or "") == class_label)
        and (not class_labels or str(records[index].get("label") or "") in class_labels)
        and (score_min is None or scores[index] >= score_min)
        and (score_max is None or scores[index] <= score_max)
    ]


def anomaly_run_objects(
    run: dict,
    *,
    offset: int = 0,
    limit: int = 60,
    verdict: str | None = None,
    class_label: str | None = None,
    class_labels: list[str] | None = None,
    score_min: float | None = None,
    score_max: float | None = None,
) -> dict:
    offset = max(0, int(offset))
    limit = min(200, max(1, int(limit)))
    scores = np.asarray(run["scores"], dtype=float)
    labels = np.asarray(run["labels"], dtype=object)
    indices = _anomaly_filtered_indices(run, verdict, class_label, score_min, score_max, class_labels)
    visible = []
    for index in indices[offset:offset + limit]:
        row = run["records"][index]
        visible.append({
            "index": int(index),
            "filename": Path(str(row["image_path"])).name,
            "label": str(row.get("label") or ""),
            "split": str(row.get("split") or ""),
            "bbox": [float(value) for value in row["bbox"]],
            "obj_index": int(row.get("obj_index") or 0),
            "score": float(scores[index]),
            "verdict": str(labels[index]),
            "confirmed": (run.get("confirmed") or {}).get(str(index), ""),
        })
    return {
        "run_id": run["run_id"],
        "revision": int(run["revision"]),
        "offset": offset,
        "limit": limit,
        "total": len(indices),
        "items": visible,
    }


def anomaly_projection_view(
    run: dict,
    *,
    verdict: str | None,
    class_label: str | None,
    score_min: float | None,
    score_max: float | None,
    class_labels: list[str] | None = None,
) -> dict:
    """Expose bounded coordinates and identities, never source paths or embeddings."""
    projection = run.get("score_projection")
    scores, labels, records = run["scores"], run["labels"], run["records"]
    indices = _anomaly_filtered_indices(run, verdict, class_label, score_min, score_max, class_labels)
    points = []
    reference = np.empty((0, 2), dtype=float)
    reference_total = 0
    if projection is not None and len(projection["coords"]) == len(records):
        visible = set(indices)
        shown = list(indices)
        shown.extend(int(index) for index in run["ranking"] if index not in visible)
        for index in shown:
            row = records[index]
            x, y = projection["coords"][index]
            points.append({
                "index": index, "x": float(x), "y": float(y),
                "filename": Path(str(row["image_path"])).name, "label": str(row.get("label") or ""),
                "obj_index": int(row.get("obj_index") or 0), "score": float(scores[index]),
                "verdict": str(labels[index]), "matches_filter": index in visible,
            })
        reference = projection["reference"]
        reference_total = len(reference)
    return {
        "run_id": run["run_id"], "revision": int(run["revision"]),
        "method": projection["method"] if projection is not None and points else None,
        "total": len(records), "matching": len(indices), "points": points,
        "reference_total": reference_total, "reference": reference.tolist(),
        "score_min": float(np.min(scores)) if len(scores) else None,
        "score_max": float(np.max(scores)) if len(scores) else None,
    }


def anomaly_cost_curve_view(run: dict, cost_ratio: int) -> dict:
    """Estimate alternate thresholds without mutating the run or reading unreviewed labels."""
    from cost_curve import cost_curve

    scores = run["scores"]
    reviewed = [(int(index), verdict) for index, verdict in (run.get("confirmed") or {}).items()
                if verdict in {"good", "bad"} and 0 <= int(index) < len(scores)]
    n_bad = sum(verdict == "bad" for _, verdict in reviewed)
    n_good = len(reviewed) - n_bad
    curve = None
    if n_bad >= 5 and n_good >= 5:
        curve = cost_curve(
            [float(scores[index]) for index, _ in reviewed], [int(verdict == "bad") for _, verdict in reviewed],
            cost_miss=cost_ratio, cost_fa=1, current_threshold=float(run["threshold"]),
        )
    return {
        "run_id": run["run_id"], "revision": int(run["revision"]), "cost_ratio": cost_ratio,
        "n_good": n_good, "n_bad": n_bad, "minimum_per_class": 5, "curve": curve,
    }


def reclassify_anomaly_run(
    run: dict,
    *,
    expected_revision: int,
    confirmed: dict[str, str],
    contamination: float,
) -> dict:
    if int(expected_revision) != int(run["revision"]):
        raise ValueError("偵測結果已更新，請重新載入後再套用標註")
    from anomaly_classify import classify

    normalized = {str(key): value for key, value in (run.get("confirmed") or {}).items()}
    for raw_index, value in confirmed.items():
        try:
            index = int(raw_index)
        except (TypeError, ValueError):
            raise ValueError("標註物件索引無效") from None
        if index < 0 or index >= len(run["scores"]) or value not in {"good", "bad", ""}:
            raise ValueError("標註內容無效，請重新選擇正常或異常")
        if value:
            normalized[str(index)] = value
        else:
            normalized.pop(str(index), None)
    if not 0.0 <= float(contamination) <= 1.0:
        raise ValueError("污染率必須介於 0 與 1")
    result = classify(run["scores"], confirmed={int(k): v for k, v in normalized.items()}, contamination=contamination)
    run["confirmed"] = normalized
    run["labels"] = np.asarray(result["labels"], dtype=object)
    run["ranking"] = list(result["ranking"])
    run["threshold"] = float(result["threshold"])
    run["n_bad"] = int(result["n_bad"])
    run["auroc"] = result.get("auroc")
    run["contamination"] = float(contamination)
    run["revision"] += 1
    return run


def _view(model_id: str, bundle: dict, *, source: str, saved_at=None) -> dict:
    meta = copy.deepcopy(bundle["meta"])
    meta.setdefault("schema_version", 1)
    summary = bundle.get("summary") or {
        "n_images": 0,
        "n_objects": int(meta.get("n_objects") or 0),
        "has_normal_bank": bundle.get("bank_vectors") is not None,
        "has_head": bundle.get("head") is not None,
        "head_status": "能分辨瑕疵種類" if bundle.get("head") else "只做異常偵測(不分種類)",
        "eligible_classes": (bundle.get("head") or {}).get("_eligible") or [],
    }
    return {
        "model_id": model_id,
        "source": source,
        "saved": saved_at is not None,
        "saved_at": saved_at,
        "built_at": bundle.get("built_at"),
        "meta": {key: value for key, value in meta.items() if key != "embedding_recipe"} | {
            "embedding_recipe": copy.deepcopy(meta.get("embedding_recipe") or {})
        },
        "summary": summary,
        "training_available": bool(bundle.get("_training")),
        "training_confirmed": (bundle.get("_training") or {}).get("confirmed", {}),
    }


def save_bundle(model_id: str, bundle: dict, selected_folders=(), *, destination: Path | None = None) -> dict:
    from anomaly_bank_store import assert_safe_bank_dir, save_bank
    from dino_head import save_head

    destination = destination if destination is not None else saved_anomaly_model_dir(model_id)
    root = destination.parent
    if destination.exists():
        raise ValueError("此模型版本已保存；請重新建模後保存新的版本")
    assert_safe_bank_dir(destination, selected_folders)
    root.mkdir(parents=True, exist_ok=True)
    staged = Path(tempfile.mkdtemp(prefix=".model-", dir=root))
    try:
        meta = copy.deepcopy(bundle["meta"])
        save_bank(
            staged,
            vectors=bundle.get("bank_vectors"),
            projection=bundle.get("projection"),
            meta=meta,
            fewshot=bundle.get("fewshot"),
        )
        head = bundle.get("head")
        if head:
            save_head(staged / "head.joblib", head)
        saved_at = time.time()
        manifest = {
            "schema_version": 1,
            "model_id": model_id,
            "model": meta.get("model"),
            "target_res": meta.get("target_res"),
            "score_mode": meta.get("score_mode"),
            "label_semantic": meta.get("label_semantic", "object"),
            "eligible_classes": (head or {}).get("_eligible") or [],
            "has_head": bool(head),
            "built_at": bundle.get("built_at"),
            "saved_at": saved_at,
        }
        if bundle.get("_legacy_model_path_sha256"):
            manifest["legacy_model_path_sha256"] = bundle["_legacy_model_path_sha256"]
        (staged / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )
        os.replace(staged, destination)
        view = _view(model_id, bundle, source="saved", saved_at=saved_at)
        if destination == saved_anomaly_model_dir(model_id) and bundle.get("_default_training_folder"):
            try:
                display = publish_dataset_anomaly_model(model_id, bundle["_default_training_folder"])
            except (OSError, ValueError):
                display = None
            if display:
                view["default_model_location"] = display
            else:
                view["default_location_unavailable"] = True
        return view
    except Exception:
        shutil.rmtree(staged, ignore_errors=True)
        raise


def list_saved() -> list[dict]:
    root = cache_root() / "react_anomaly_models"
    if not root.exists():
        return []
    root_real = root.resolve()
    items = []
    for folder in root.iterdir():
        if not folder.is_dir() or not re.fullmatch(r"am_[0-9a-f]{16}", folder.name):
            continue
        resolved = folder.resolve()
        if folder.is_symlink() or not resolved.is_relative_to(root_real):
            continue
        manifest_path = folder / "manifest.json"
        if not manifest_path.is_file() or not (folder / "meta.json").is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        items.append({
            "model_id": folder.name,
            "source": "saved",
            "saved": True,
            "saved_at": manifest.get("saved_at"),
            "built_at": manifest.get("built_at"),
            "meta": {key: value for key, value in meta.items() if key != "embedding_recipe"} | {
                "embedding_recipe": meta.get("embedding_recipe") or {}
            },
            "summary": {
                "n_images": 0,
                "n_objects": int(meta.get("n_objects") or 0),
                "has_normal_bank": (folder / "bank.npz").is_file(),
                "has_head": bool(manifest.get("has_head")) and (folder / "head.joblib").is_file(),
                "head_status": "能分辨瑕疵種類" if manifest.get("has_head") else "只做異常偵測(不分種類)",
                "eligible_classes": manifest.get("eligible_classes") or [],
            },
        })
    return sorted(items, key=lambda item: float(item.get("saved_at") or 0), reverse=True)


def load_bundle(model_id: str) -> tuple[dict, dict]:
    candidate = saved_anomaly_model_dir(model_id)
    root = candidate.parent.resolve()
    if candidate.is_symlink():
        raise ValueError("模型目錄位置無效")
    folder = candidate.resolve(strict=True)
    if not folder.is_relative_to(root):
        raise ValueError("模型目錄位置無效")
    bundle, manifest = _read_bundle(folder, model_id=model_id)
    return bundle, _view(model_id, bundle, source="loaded", saved_at=manifest.get("saved_at"))


def load_legacy_bundle(folder: Path) -> dict:
    """Read the Streamlit model directory without modifying its files."""
    if not folder.is_dir():
        raise FileNotFoundError("找不到舊版模型資料夾")
    bundle, _ = _read_bundle(folder, model_id=None)
    return bundle


def _read_bundle(folder: Path, *, model_id: str | None) -> tuple[dict, dict]:
    from anomaly_bank_store import load_bank
    from dino_head import load_head

    filenames = ("bank.npz", "meta.json", "projection.npz", "fewshot.json", "manifest.json", "head.joblib")
    if any((folder / name).is_symlink() for name in filenames):
        raise ValueError("模型套件檔案不能是符號連結")
    bank = load_bank(folder)
    meta = bank.get("meta") or {}
    if not meta.get("model") or meta.get("target_res") in (None, ""):
        raise ValueError("模型 meta 缺少 model／target_res，無法安全載入")
    if meta.get("score_mode") not in {"patch", "object"}:
        raise ValueError("模型 meta 缺少有效 score_mode")
    vectors = bank.get("vectors")
    if meta["score_mode"] == "patch" and vectors is None:
        raise ValueError("patch scoring 模型缺少 Normal Bank 向量")
    if vectors is not None and (vectors.ndim != 2 or not len(vectors)):
        raise ValueError("bank.npz 維度無效")
    if vectors is not None and meta.get("patch_dim") not in (None, int(vectors.shape[1])):
        raise ValueError("bank.npz 維度與 meta.patch_dim 不符")
    projection = bank.get("projection")
    if projection is None:
        raise ValueError("模型套件缺少固定參考投影")
    manifest_path = folder / "manifest.json"
    if model_id is None:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
        meta = {
            **meta,
            "object_source": meta.get("object_source") or "yolo",
            "label_semantic": meta.get("label_semantic") or manifest.get("label_semantic") or "object",
            "obj_dim": meta.get("obj_dim") or len(projection.get("mean", [])),
            "embedding_recipe": meta.get("embedding_recipe") or {},
        }
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("model_id") != model_id:
            raise ValueError("manifest 模型識別碼不符")
    if meta.get("label_semantic") not in {"object", "defect"} or meta.get("object_source") not in {"yolo", "whole_image"}:
        raise ValueError("模型物件來源或標籤語義不相容")
    obj_dim = int(meta.get("obj_dim") or 0)
    if obj_dim < 1 or np.asarray(projection.get("mean")).shape != (obj_dim,):
        raise ValueError("固定投影維度與 meta.obj_dim 不符")
    if np.asarray(projection.get("components")).ndim != 2 or np.asarray(projection["components"]).shape[1] != obj_dim:
        raise ValueError("固定投影 components 維度無效")
    if np.asarray(projection.get("good_obj_emb")).ndim != 2 or np.asarray(projection["good_obj_emb"]).shape[1] != obj_dim:
        raise ValueError("固定投影 good embedding 維度無效")
    for key in ("model", "target_res", "score_mode", "label_semantic"):
        if (model_id is not None or key in manifest) and manifest.get(key) != meta.get(key):
            raise ValueError(f"manifest 與 meta.{key} 不符")
    head_path = folder / "head.joblib"
    has_head_file = head_path.is_file()
    if (model_id is not None or "has_head" in manifest) and bool(manifest.get("has_head")) != has_head_file:
        raise ValueError("分類頭檔與 manifest 不一致")
    if has_head_file and meta.get("label_semantic", "object") != "defect":
        raise ValueError("物件類別語義的模型不應含分類頭")
    head = load_head(head_path) if has_head_file else None
    bundle = {
        "meta": meta,
        "bank_vectors": vectors,
        "projection": projection,
        "fewshot": bank.get("fewshot"),
        "head": head,
        "built_at": manifest.get("built_at"),
        "summary": {
            "n_images": 0,
            "n_objects": int(meta.get("n_objects") or 0),
            "has_normal_bank": vectors is not None,
            "has_head": head is not None,
            "head_status": "能分辨瑕疵種類" if head else "只做異常偵測(不分種類)",
            "eligible_classes": (head or {}).get("_eligible") or [],
        },
    }
    original_path_digest = manifest.get("legacy_model_path_sha256")
    if model_id is not None and isinstance(original_path_digest, str) and re.fullmatch(r"[0-9a-f]{64}", original_path_digest):
        bundle["_legacy_model_path_sha256"] = original_path_digest
    return bundle, manifest
