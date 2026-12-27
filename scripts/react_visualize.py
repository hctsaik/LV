"""Framework-free LV React visualization pipeline for LV-WEB-01-IC-01."""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Callable, Sequence
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.decomposition import PCA

from _utils import extract_embeddings, load_model, yaml_class_names
from interaction import compute_label_disagreement_with_pairs, compute_outlier_scores
from cleanlab_export import capture_inventory
from cleanlab_review_store import capture_review_dependencies, dependencies_current
from manifest import (
    manifest_path_for,
    rel_key,
    set_embedding_refs,
    update_manifest,
    write_manifest,
)
from safe_io import partition_readable, safe_open_image, safe_read_text
from visualize_embeddings import detector_image_label, discover_detector_images, discover_images_classifier


class JobCancelled(Exception):
    """Raised when a web job observes its cancellation request."""


class VisualizationInputError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _is_under(path: Path, folder: Path) -> bool:
    try:
        path.resolve().relative_to(folder.resolve())
        return True
    except ValueError:
        return False


def _project_embeddings(
    embeddings: np.ndarray,
    labels: Sequence[str],
    methods: Sequence[str],
    *,
    umap_keys: Sequence[str] = (),
    umap_ref_path: Path | None = None,
    use_umap_reference: bool = False,
    rebuild_umap_reference: bool = False,
) -> tuple[dict[str, np.ndarray], list[str], dict[str, dict[str, int | bool]]]:
    """Project image embeddings with the same parameters as the legacy Visualize flow."""
    from sklearn.manifold import TSNE

    allowed = {"pca", "tsne", "umap", "lda", "sumap"}
    n_samples = len(embeddings)
    n_components = min(3, max(1, n_samples - 2))
    projections: dict[str, np.ndarray] = {}
    warnings: list[str] = []
    umap_reference_status: dict[str, dict[str, int | bool]] = {}

    def pad_to_2d(values: np.ndarray) -> np.ndarray:
        return values if values.shape[1] >= 2 else np.hstack([values, np.zeros((len(values), 1))])

    class_names = np.unique(np.asarray(labels))
    label_ids = np.searchsorted(class_names, np.asarray(labels))

    def pca_coordinates() -> np.ndarray:
        # A one-image dataset has no variance to estimate. Place its single
        # point at the origin instead of dividing by (n_samples - 1).
        if n_samples == 1:
            return np.zeros((1, n_components), dtype=np.float64)
        return PCA(n_components=n_components, random_state=42).fit_transform(embeddings)

    for method in methods:
        if method not in allowed:
            raise VisualizationInputError("METHOD_UNAVAILABLE", "A selected projection method is unavailable.")
        if method in {"tsne", "umap", "lda", "sumap"} and n_samples < 4:
            warnings.append(f"{method} skipped because at least four images are required.")
            continue
        if method in {"lda", "sumap"} and len(class_names) < 2:
            warnings.append(f"{method} skipped because at least two classes are required.")
            continue
        try:
            if method == "pca":
                coordinates = pca_coordinates()
            elif method == "tsne":
                perplexity = min(30, max(1, n_samples - 1))
                tsne = TSNE(
                    n_components=n_components,
                    random_state=42,
                    perplexity=perplexity,
                )
                if n_samples < 32:
                    # For tiny image sets, Windows ARM64 OpenMP/BLAS scheduling
                    # costs far more than the t-SNE work. Keep the same sklearn
                    # parameters and seed while avoiding that thread overhead.
                    from threadpoolctl import threadpool_limits

                    with threadpool_limits(limits=1):
                        coordinates = tsne.fit_transform(embeddings)
                else:
                    coordinates = tsne.fit_transform(embeddings)
            elif method == "umap":
                neighbors = min(15, max(2, n_samples - 1))
                if use_umap_reference:
                    if umap_ref_path is None or len(umap_keys) != n_samples:
                        raise VisualizationInputError(
                            "INVALID_UMAP_REFERENCE",
                            "A fixed UMAP reference needs one content key per image and an app cache path.",
                        )
                    from umap_ref import load_ref, stable_umap

                    # Keep the reference's dimensionality as the collection grows.
                    # The general projection default may move from 2D to 3D when
                    # sample count crosses a threshold; that must not invalidate
                    # a user-pinned frame unless they explicitly request rebuild.
                    umap_components = n_components
                    if not rebuild_umap_reference:
                        reference = load_ref(umap_ref_path)
                        if (reference is not None
                                and reference.get("dim") == embeddings.shape[1]):
                            umap_components = int(reference["coords"].shape[1])

                    coordinates, new_points, refitted = stable_umap(
                        embeddings,
                        umap_keys,
                        umap_ref_path,
                        umap_components,
                        neighbors,
                        rebuild=rebuild_umap_reference,
                    )
                    umap_reference_status = {
                        "refitted": bool(refitted),
                        "new_points": int(new_points),
                    }
                else:
                    import umap

                    coordinates = umap.UMAP(
                        n_components=n_components,
                        n_neighbors=neighbors,
                        random_state=42,
                    ).fit_transform(embeddings)
            elif method == "lda":
                from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

                components = min(n_components, len(class_names) - 1)
                if components < 1:
                    warnings.append("lda skipped because the labels have one class.")
                    continue
                coordinates = LinearDiscriminantAnalysis(n_components=components).fit_transform(
                    embeddings, label_ids
                )
            else:
                import umap

                neighbors = min(15, max(2, n_samples - 1))
                coordinates = umap.UMAP(
                    n_components=n_components,
                    n_neighbors=neighbors,
                    random_state=42,
                ).fit_transform(embeddings, y=label_ids)
            coordinates = np.asarray(coordinates, dtype=np.float32)
            if coordinates.ndim != 2 or coordinates.shape[0] != n_samples:
                warnings.append(f"{method} did not return one coordinate row per image.")
                continue
            if not np.isfinite(coordinates).all():
                warnings.append(f"{method} returned invalid coordinates.")
                continue
            projections[method] = pad_to_2d(coordinates)
        except (ImportError, ModuleNotFoundError):
            warnings.append(f"{method} is unavailable in this local runtime.")
        except ValueError as exc:
            # Preserve usable methods and report a projection-specific boundary.
            # The legacy UI also skips undefined small-sample projections.
            warnings.append(f"{method} could not be computed: {str(exc).splitlines()[0][:180]}")

    if not projections:
        projections["pca"] = pad_to_2d(pca_coordinates())
        warnings.append("PCA was used because none of the selected projections were available.")
    return projections, warnings, umap_reference_status


def _detector_class_names(
    folders: Sequence[Path], manual: Sequence[str], *, coverage_discovery: bool = False,
    class_sources: list[Path] | None = None,
) -> list[str]:
    """Resolve the shared detector taxonomy used to label every selected split.

    Visualize checks classes.txt then data.yaml at each location around the
    first selected folder. Coverage checks all selected folders and looks
    through all classes.txt locations before falling back to data.yaml.
    """
    detected: list[list[str]] = []
    source_folders = folders if coverage_discovery else folders[:1]
    for folder in source_folders:
        names: list[str] | None = None
        source: Path | None = None
        roots = (folder.parent, folder, folder.parent.parent)
        for root in roots:
            candidate = root / "classes.txt"
            if candidate.is_file():
                names = [line.strip() for line in safe_read_text(candidate).splitlines() if line.strip()]
                if names:
                    source = candidate
            if not names and not coverage_discovery:
                names = yaml_class_names(root / "data.yaml")
                if names:
                    source = root / "data.yaml"
            if names:
                break
        if not names and coverage_discovery:
            for root in roots:
                names = yaml_class_names(root / "data.yaml")
                if names:
                    source = root / "data.yaml"
                    break
        if names:
            detected.append(names)
            if source is not None and class_sources is not None:
                class_sources.append(source)
    if detected:
        first = detected[0]
        if any(names != first for names in detected[1:]):
            raise VisualizationInputError(
                "CLASS_NAMES_MISMATCH",
                "Selected detector folders use different classes.txt taxonomies.",
            )
        return first

    fallback = [name.strip() for name in manual if name.strip()]
    if fallback:
        return list(dict.fromkeys(fallback)) if coverage_discovery else fallback
    if coverage_discovery:
        return []
    raise VisualizationInputError(
        "CLASS_NAMES_UNAVAILABLE",
        "No classes.txt was found with usable class names, and no data.yaml provides them. "
        "Enter class names separated by commas to continue.",
    )


def legacy_object_crop_name(path: Path, index: int) -> str:
    return f"{path.stem}__obj{index}.jpg"


def legacy_object_crop_jpeg(image: Image.Image | None, bbox: Sequence[float], pad: float) -> bytes | None:
    """Recreate the Q88 JPEG used as the object record in Streamlit handoffs."""
    from interaction import crop_bbox

    if image is None:
        return None
    long_side = max(float(bbox[2]) * image.width, float(bbox[3]) * image.height)
    pad_px = int(min(64, max(8, round(pad * long_side))))
    try:
        with BytesIO() as output:
            crop_bbox(image, *bbox, pad_px=pad_px).save(output, format="JPEG", quality=88)
            return output.getvalue()
    except (OSError, ValueError):
        return None


def _verified_source_image(path: Path, expected_sha: str) -> Image.Image:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as source, tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024) as copy:
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
                copy.write(chunk)
            if digest.hexdigest() != expected_sha:
                raise VisualizationInputError("SOURCE_CHANGED", "影像在分析期間已變更，請重新開始分析。")
            copy.seek(0)
            image = safe_open_image(copy)
            if image is None:
                raise VisualizationInputError("SOURCE_CHANGED", "影像在分析期間無法讀取，請重新開始分析。")
            return image
    except OSError as exc:
        raise VisualizationInputError("SOURCE_CHANGED", "影像在分析期間無法讀取，請重新開始分析。") from exc


def _store_object_crop(content: bytes, cache_dir: Path) -> Path:
    destination = cache_dir / (hashlib.sha256(content).hexdigest() + ".jpg")
    temporary = None
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        if destination.is_file() and destination.read_bytes() == content:
            return destination
        with tempfile.NamedTemporaryFile(dir=cache_dir, prefix=".crop-", delete=False) as output:
            temporary = Path(output.name)
            output.write(content)
        os.replace(temporary, destination)
        return destination
    except OSError as exc:
        raise VisualizationInputError("CROP_CACHE_FAILED", "無法保存物件裁圖，請檢查快取空間與權限。") from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def run_image_visualization(
    folders: Sequence[str | Path],
    model_name: str | None = None,
    *,
    model_names: Sequence[str] | None = None,
    methods: Sequence[str] = ("pca",),
    mode: str = "classifier",
    unit: str = "image",
    class_names: Sequence[str] = (),
    prefer_class_names: bool = False,
    coverage_discovery: bool = False,
    coverage_candidate_discovery: bool = False,
    coverage_candidate_recursive: bool | None = None,
    object_policy: dict | None = None,
    label_overrides: dict[str, str] | None = None,
    object_label_overrides: dict[str, str] | None = None,
    snapshot_object_crops: bool = False,
    umap_reference: bool = False,
    umap_rebuild: bool = False,
    model_loader: Callable[[str], Callable[[Path], np.ndarray]] = load_model,
    object_model_loader: Callable[..., Callable] | None = None,
    include_raw_embeddings: bool = False,
    progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> dict:
    """Run a Visualize flow without Streamlit state.

    Discovery, per-model content-hash embedding caches, projection parameters,
    object crops, and label/split alignment follow the existing Visualize path.
    Every write is routed through LV's app-side manifest/cache helpers, never
    into selected source folders.
    """
    def check_cancelled() -> None:
        if cancelled is not None and cancelled():
            raise JobCancelled()

    resolved_folders: list[Path] = []
    seen: set[str] = set()
    for value in folders:
        folder = Path(value).expanduser()
        try:
            folder = folder.resolve(strict=True)
        except OSError as exc:
            raise VisualizationInputError("INVALID_FOLDER", "A selected folder is unavailable.") from exc
        if not folder.is_dir():
            raise VisualizationInputError("INVALID_FOLDER", "A selected folder is not a directory.")
        key = str(folder).casefold()
        if key not in seen:
            seen.add(key)
            resolved_folders.append(folder)
    if not resolved_folders:
        raise VisualizationInputError("NO_FOLDERS", "Choose at least one image folder.")

    selected_models = list(model_names or ([model_name] if model_name else []))
    selected_models = list(dict.fromkeys(selected_models))
    if not selected_models:
        raise VisualizationInputError("MODEL_UNAVAILABLE", "Choose at least one installed model.")
    if any(not re.fullmatch(r"[A-Za-z0-9_.-]+", name) for name in selected_models):
        raise VisualizationInputError("MODEL_UNAVAILABLE", "A selected model is unavailable.")

    selected_methods = list(dict.fromkeys(methods))
    if not selected_methods or len(selected_methods) > 5:
        raise VisualizationInputError("METHOD_UNAVAILABLE", "Choose at least one supported projection method.")
    if any(method not in {"pca", "tsne", "umap", "lda", "sumap"} for method in selected_methods):
        raise VisualizationInputError("METHOD_UNAVAILABLE", "A selected projection method is unavailable.")

    if unit not in {"image", "object"}:
        raise VisualizationInputError("INVALID_UNIT", "Choose whole-image or object-level analysis.")
    if unit == "object" and mode != "detector":
        raise VisualizationInputError("INVALID_UNIT", "Object-level analysis requires Object Detector mode.")
    if umap_rebuild and not umap_reference:
        raise VisualizationInputError("INVALID_UMAP_REFERENCE", "Enable the fixed UMAP reference before requesting a rebuild.")
    if umap_reference and unit != "image":
        raise VisualizationInputError("INVALID_UMAP_REFERENCE", "The fixed UMAP reference is available for whole-image analysis only.")
    if umap_reference and "umap" not in selected_methods:
        raise VisualizationInputError("INVALID_UMAP_REFERENCE", "Select UMAP to use its fixed reference frame.")

    resolved_object_policy: dict | None = None
    if unit == "object":
        from object_eval import DEFAULT_POLICY

        resolved_object_policy = dict(DEFAULT_POLICY)
        if object_policy is not None:
            resolved_object_policy.update(object_policy)
        if (
            not isinstance(resolved_object_policy.get("pad"), (int, float))
            or not 0 <= float(resolved_object_policy["pad"]) <= 0.5
            or resolved_object_policy.get("target_res") not in {168, 196, 224, 280, 336, 392, 448}
            or resolved_object_policy.get("head") not in {"cls", "meanpool"}
        ):
            raise VisualizationInputError("INVALID_OBJECT_POLICY", "The object crop policy is invalid.")

    cleanlab_source_dependencies: list[dict] = []
    cleanlab_source_records: list[dict] = []
    cleanlab_record_dependencies: list[list[dict]] = []
    check_cancelled()
    if mode == "classifier":
        resolved_class_names: list[str] = []
        if coverage_candidate_discovery:
            records = discover_images_classifier(resolved_folders)
            use_recursive = coverage_candidate_recursive if coverage_candidate_recursive is not None else not records
            if use_recursive:
                records = []
                seen_paths: set[Path] = set()
                for folder in resolved_folders:
                    paths = sorted(path for ext in ("*.jpg", "*.jpeg", "*.png")
                                   for path in folder.rglob(ext) if path.is_file())
                    for path in paths:
                        resolved = path.resolve()
                        if resolved in seen_paths:
                            continue
                        seen_paths.add(resolved)
                        records.append({"path": path, "split": path.parent.name, "label": ""})
        else:
            records = discover_images_classifier(resolved_folders, allow_flat=True)
            if coverage_discovery:
                # Classification discovery only looks one level deep. Merge
                # detector discovery per annotated source so a YOLO root with
                # both flat and split images cannot silently lose the latter.
                from react_coverage import coverage_has_annotations

                detector_rows = []
                detected_paths: set[Path] = set()
                for folder in resolved_folders:
                    if not coverage_has_annotations([str(folder)]):
                        continue
                    rows, _ = discover_detector_images([folder])
                    names = (list(class_names) if prefer_class_names and class_names
                             else _detector_class_names([folder], class_names, coverage_discovery=True))
                    for row in rows:
                        path = Path(row["path"]).resolve()
                        if path in detected_paths:
                            continue
                        row["label"] = detector_image_label(row, names)
                        detector_rows.append(row)
                        detected_paths.add(path)
                records = detector_rows + [row for row in records if Path(row["path"]).resolve() not in detected_paths]
    elif mode == "detector":
        explicit_names = [name.strip() for name in class_names if name.strip()] if prefer_class_names else []
        records, invalid = discover_detector_images(resolved_folders)
        if invalid and (not coverage_discovery or not records):
            raise VisualizationInputError(
                "INVALID_DETECTOR_DATASET",
                "Choose a YOLO dataset root, a folder with same-name image and YOLO TXT files, "
                "or a folder with COCO JSON, VOC XML, LabelMe, or NDJSON annotations.",
            )
        taxonomy_before = capture_review_dependencies(
            [], mode="detector", unit=unit, folders=resolved_folders,
            prefer_manual_classes=prefer_class_names, coverage_discovery=coverage_discovery,
        )[1]
        try:
            resolved_class_names = explicit_names or _detector_class_names(
                resolved_folders, class_names, coverage_discovery=coverage_discovery,
            )
        except VisualizationInputError as exc:
            if exc.code != "CLASS_NAMES_UNAVAILABLE" or not any(
                record["label_path"] == record["path"].with_suffix(".txt") for record in records
            ):
                raise
            resolved_class_names = []
        cleanlab_source_records = [dict(record) for record in records]
        cleanlab_record_dependencies, cleanlab_source_dependencies = capture_review_dependencies(
            cleanlab_source_records, mode=mode, unit=unit, folders=resolved_folders,
            prefer_manual_classes=prefer_class_names, coverage_discovery=coverage_discovery,
        )
        if not dependencies_current(taxonomy_before):
            raise VisualizationInputError(
                "SOURCE_CHANGED", "The class mapping changed during analysis. Run Visualize again.",
            )
        for record in records:
            record["label"] = detector_image_label(record, resolved_class_names)
    else:
        raise VisualizationInputError("INVALID_MODE", "Choose Image Classifier or Object Detector.")
    if not records:
        raise VisualizationInputError("NO_IMAGES", "No images were found in the selected folders.")

    readable, unreadable = partition_readable([record["path"] for record in records])
    inventory = capture_inventory(resolved_folders, records, mode == "detector", unreadable, check_cancelled)
    readable_keys = {str(path.resolve()) for path in readable}
    records = [record for record in records if str(Path(record["path"]).resolve()) in readable_keys]
    if not records:
        raise VisualizationInputError("NO_IMAGES", "No readable images were found in the selected folders.")
    source_records = records
    label_paths = {row["path"]: row["label_path"] for row in source_records} if mode == "detector" else {}
    object_records: list[dict] | None = None
    if unit == "object":
        if not cleanlab_source_records:
            cleanlab_source_records = [dict(record) for record in source_records]
            cleanlab_record_dependencies, cleanlab_source_dependencies = capture_review_dependencies(
                cleanlab_source_records, mode=mode, unit=unit, folders=resolved_folders,
                prefer_manual_classes=prefer_class_names, coverage_discovery=coverage_discovery,
            )
        from interaction import discover_yolo_objects

        object_records = discover_yolo_objects(
            [Path(record["path"]) for record in source_records],
            resolved_class_names,
            label_for=label_paths.get,
        )
        if not object_records:
            raise VisualizationInputError("NO_OBJECTS", "No supported annotated objects were found in the selected folders.")
        source_by_path = {str(Path(record["path"]).resolve()): record for record in source_records}
        records = [
            {
                "path": Path(item["image_path"]),
                "split": str(source_by_path[str(Path(item["image_path"]).resolve())]["split"]),
                "label": str(item["label"]),
                "class_id": int(item["class_id"]) if item.get("class_id") is not None else None,
                "bbox": [float(value) for value in item["bbox"]],
                "obj_index": int(item["obj_index"]),
                "score": float(item["score"]) if item.get("score") is not None else None,
            }
            for item in object_records
        ]
    if cleanlab_source_records:
        dependencies_by_image = {
            str(Path(source["path"]).resolve()): dependencies
            for source, dependencies in zip(cleanlab_source_records, cleanlab_record_dependencies, strict=True)
        }
        cleanlab_record_dependencies = [
            dependencies_by_image.get(str(Path(record["path"]).resolve()), [])
            for record in records
        ]
    check_cancelled()

    manifest_by_folder: dict[Path, dict[str, dict]] = {}
    paths_by_folder: dict[Path, list[Path]] = {}
    folder_by_path: dict[Path, Path] = {}
    folder_records: dict[Path, list[dict]] = {}
    for record in source_records:
        path = Path(record["path"]).resolve()
        folder = record.get("dataset_root") or next(folder for folder in resolved_folders if _is_under(path, folder))
        folder_by_path[path] = folder
        folder_records.setdefault(folder, []).append(record)
    for folder in resolved_folders:
        rows = folder_records.get(folder)
        if not rows:
            continue
        manifest_by_folder[folder] = update_manifest(folder, rows)
        paths_by_folder[folder] = [Path(record["path"]) for record in rows]

    def load_verified_object_source(source: Path) -> Image.Image:
        path = Path(source).resolve()
        folder = folder_by_path[path]
        expected_sha = manifest_by_folder[folder][rel_key(folder, path)]["sha256"]
        return _verified_source_image(path, expected_sha)

    object_crop_paths: list[Path] = []
    if unit == "object" and (snapshot_object_crops or object_label_overrides):
        previous_path = None
        source_image = None
        for record in records:
            check_cancelled()
            path = Path(record["path"]).resolve()
            folder = folder_by_path[path]
            if path != previous_path:
                source_image = load_verified_object_source(path)
                previous_path = path
            content = legacy_object_crop_jpeg(source_image, record["bbox"], float(resolved_object_policy["pad"]))
            if content is None:
                raise VisualizationInputError("CROP_CACHE_FAILED", "無法建立物件裁圖，請重新開始分析。")
            object_crop_paths.append(_store_object_crop(content, manifest_path_for(folder).parent / "object_crops"))

    if label_overrides and unit == "image":
        for record in source_records:
            path = Path(record["path"]).resolve()
            folder = folder_by_path[path]
            source_sha = manifest_by_folder[folder][rel_key(folder, path)]["sha256"]
            corrected_label = label_overrides.get(source_sha)
            if corrected_label:
                record["label"] = str(corrected_label)
    if object_label_overrides and unit == "object":
        for record, crop_path in zip(records, object_crop_paths):
            check_cancelled()
            digest = crop_path.stem
            if digest in object_label_overrides:
                record["label"] = object_label_overrides[digest]

    completed = 0
    total = len(records) * len(selected_models)
    embeddings_by_model: dict[str, np.ndarray] = {}
    projections_by_model: dict[str, dict[str, np.ndarray]] = {}
    umap_reference_by_model: dict[str, dict[str, int | bool]] = {}
    embedding_shapes: dict[str, list[int]] = {}
    warnings: list[str] = []
    labels = [str(record["label"]) for record in records]
    if mode == "classifier":
        resolved_class_names = sorted(set(labels))

    for selected_model in selected_models:
        check_cancelled()
        def on_item(done: int, _item_total: int) -> None:
            check_cancelled()
            if progress is not None:
                progress(completed + done, total)

        if unit == "object" and object_records is not None and resolved_object_policy is not None:
            from object_eval import embed_objects, policy_tag

            cache_keys = []
            for record in records:
                path = Path(record["path"]).resolve()
                folder = folder_by_path[path]
                source_sha = manifest_by_folder[folder][rel_key(folder, path)]["sha256"]
                key_data = {
                    "path": str(path),
                    "sha256": source_sha,
                    "bbox": record["bbox"],
                    "obj_index": record["obj_index"],
                    "model": selected_model,
                    "policy": resolved_object_policy,
                }
                cache_keys.append(hashlib.sha256(
                    json.dumps(key_data, sort_keys=True, separators=(",", ":")).encode("utf-8")
                ).hexdigest())
            cache_path = (
                manifest_path_for(resolved_folders[0]).parent
                / f"object_embeddings_{selected_model}_{policy_tag(resolved_object_policy)}"
                / "embeddings.npz"
            )
            raw, short_px = embed_objects(
                object_records,
                selected_model,
                resolved_object_policy,
                cache_path=cache_path,
                progress=on_item,
                model_loader=object_model_loader or model_loader,
                cache_keys=cache_keys,
                image_loader=load_verified_object_source if snapshot_object_crops else None,
            )
            for record, value in zip(records, short_px):
                record["short_px"] = int(round(float(value)))
            completed += len(records)
        else:
            embed_fn = model_loader(selected_model)
            all_embeddings: list[np.ndarray] = []
            for folder in resolved_folders:
                paths = paths_by_folder.get(folder, [])
                if not paths:
                    continue
                check_cancelled()
                entries = manifest_by_folder[folder]
                keys = [entries[rel_key(folder, path)]["sha256"] for path in paths]
                cache_path = manifest_path_for(folder).parent / f"embeddings_{selected_model}" / "embeddings.npz"

                folder_embeddings = extract_embeddings(
                    paths,
                    embed_fn,
                    cache_path=cache_path,
                    progress_cb=on_item,
                    cache_keys=keys,
                )
                set_embedding_refs(entries, folder, selected_model, paths)
                all_embeddings.append(folder_embeddings)
                completed += len(paths)
            raw = np.vstack(all_embeddings).astype(np.float32, copy=False)
        if raw.ndim != 2 or raw.shape[0] != len(records) or not np.isfinite(raw).all():
            raise VisualizationInputError("INVALID_EMBEDDINGS", "The selected model returned invalid embeddings.")
        nonzero = bool(np.all(np.linalg.norm(raw, axis=1) > 0))
        if not nonzero:
            raise VisualizationInputError("INVALID_EMBEDDINGS", "The selected model returned an empty embedding.")
        embeddings_by_model[selected_model] = raw
        embedding_shapes[selected_model] = [int(raw.shape[0]), int(raw.shape[1])]
        umap_keys: list[str] = []
        umap_ref_path: Path | None = None
        if umap_reference:
            for record in records:
                path = Path(record["path"]).resolve()
                folder = folder_by_path[path]
                umap_keys.append(str(manifest_by_folder[folder][rel_key(folder, path)]["sha256"]))
            from umap_ref import ref_path_for

            umap_ref_path = ref_path_for(resolved_folders[0], selected_model)
        projections, projection_warnings, umap_status = _project_embeddings(
            raw,
            labels,
            selected_methods,
            umap_keys=umap_keys,
            umap_ref_path=umap_ref_path,
            use_umap_reference=umap_reference,
            rebuild_umap_reference=umap_rebuild,
        )
        projections_by_model[selected_model] = projections
        if umap_status:
            umap_reference_by_model[selected_model] = umap_status
        warnings.extend(f"{selected_model}: {warning}" for warning in projection_warnings)
        check_cancelled()

    for folder, entries in manifest_by_folder.items():
        write_manifest(folder, entries)

    public_records = [
        {
            "index": index,
            "filename": Path(record["path"]).name,
            "split": str(record["split"]),
            "label": str(record["label"]),
            **({
                "class_id": record["class_id"],
                "bbox": record["bbox"],
                "obj_index": record["obj_index"],
                "score": record["score"],
                "short_px": record["short_px"],
            } if unit == "object" else {}),
        }
        for index, record in enumerate(records)
    ]

    # Preserve the existing Visualize review signals for every mode/unit. The
    # worker keeps only these scalar arrays; raw vectors remain private and
    # are not added to the public run response.
    ranking_scores: dict[str, dict[str, object]] = {}
    if len(records) >= 3:
        k = min(5, len(records) - 1)
        for selected_model, raw in embeddings_by_model.items():
            disagreement, cross_class_pairs = compute_label_disagreement_with_pairs(raw, labels, k=k)
            ranking_scores[selected_model] = {
                "k": k,
                "outlier": compute_outlier_scores(
                    raw, raw, k=k, candidates_in_reference=True,
                ).astype(float).tolist(),
                "disagreement": disagreement.astype(float).tolist(),
                "cross_class_pairs": cross_class_pairs,
            }

    views: list[dict] = []
    for selected_model in selected_models:
        for method, coordinates in projections_by_model[selected_model].items():
            points = [
                {
                    **public_records[index],
                    "x": float(coordinates[index, 0]),
                    "y": float(coordinates[index, 1]),
                    "z": float(coordinates[index, 2]) if coordinates.shape[1] > 2 else 0.0,
                }
                for index in range(len(records))
            ]
            views.append({
                "model_id": selected_model,
                "method": method,
                "points": points,
                "embedding_shape": embedding_shapes[selected_model],
                "embedding_finite": bool(np.isfinite(embeddings_by_model[selected_model]).all()),
                "embedding_nonzero": True,
            })
    if not views:
        raise VisualizationInputError("PROJECTION_UNAVAILABLE", "No selected projection could be computed.")

    primary = views[0]
    base_warnings = ([f"Skipped {len(unreadable)} unreadable image(s)."] if unreadable else [])
    record_manifests = []
    for record in records:
        path = Path(record["path"]).resolve()
        folder = folder_by_path[path]
        record_manifests.append(manifest_by_folder[folder][rel_key(folder, path)])
    if not dependencies_current(cleanlab_source_dependencies):
        raise VisualizationInputError(
            "SOURCE_CHANGED", "An annotation or class mapping changed during analysis. Run Visualize again.",
        )
    return {
        "mode": mode,
        "unit": unit,
        "object_policy": resolved_object_policy,
        "class_names": resolved_class_names,
        "model_id": primary["model_id"],
        "method": primary["method"],
        "records": public_records,
        "points": primary["points"],
        "views": views,
        "models": selected_models,
        "methods": list(dict.fromkeys(view["method"] for view in views)),
        "embedding_shapes": embedding_shapes,
        "embedding_shape": primary["embedding_shape"],
        "embedding_finite": primary["embedding_finite"],
        "embedding_nonzero": primary["embedding_nonzero"],
        "warnings": base_warnings + warnings,
        "umap_reference": {
            "enabled": bool(umap_reference),
            "by_model": umap_reference_by_model,
        },
        "image_paths": [Path(record["path"]).resolve() for record in records],
        **({"_object_crop_paths": object_crop_paths} if unit == "object" and snapshot_object_crops else {}),
        "_yolo_label_paths": [label_paths.get(record["path"]) for record in records] if mode == "detector" else [],
        "_cleanlab_inventory": inventory,
        "_cleanlab_record_dependencies": cleanlab_record_dependencies or [[] for _ in records],
        "_cleanlab_source_dependencies": cleanlab_source_dependencies,
        # Keep the content identity aligned with the manifest keys used by
        # embedding extraction. The web adapter stores this privately so a
        # later diagnostics handoff can detect edits made after this run.
        "_source_sha256": [entry["sha256"] for entry in record_manifests],
        "_record_manifests": record_manifests,
        # dHash values are computed and cached by the run's manifest. Keep them
        # worker-private and aligned to records for duplicate review.
        "_phashes": [entry.get("phash") for entry in record_manifests] if unit == "image" else [],
        # Kept only in the local worker for 3D block drilldown. The HTTP run
        # response deliberately omits this field.
        "_raw_embeddings": embeddings_by_model
        if (mode == "classifier" and unit == "image") or include_raw_embeddings else {},
        "_ranking_scores": ranking_scores,
    }
