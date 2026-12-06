"""Stateless calculations for the image-level embedding coverage workflow."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

from interaction import (
    CAUSE_H0, CAUSE_H1, CAUSE_H5, annotation_boxes_for_image, bbox_to_pixels, diagnose_sparse_points,
    parse_yolo_boxes, sparsity_scores, yolo_label_path_for,
)
from safe_io import safe_open_image
from signal_strength import SIGNAL_UNKNOWN, load_calibration, signal_level_for_image
from visualize_embeddings import discover_detector_images, discover_images_classifier

CoverageMethod = Literal["pca", "tsne", "umap", "lda", "sumap"]
COVERAGE_SPARSE_PERCENTILE = 80


def coverage_has_annotations(folders: Sequence[str]) -> bool:
    roots = [Path(folder) for folder in folders if Path(folder).is_dir()]
    detector_records, unrecognized = discover_detector_images(roots)
    for record in detector_records:
        if record["label_path"] is not None or annotation_boxes_for_image(record["path"]) is not None:
            return True
    records = discover_images_classifier(unrecognized, allow_flat=True)
    for record in records[:25]:
        path = Path(record["path"])
        if yolo_label_path_for(path).exists() or annotation_boxes_for_image(path) is not None:
            return True
    return False


def _l2_normalize_rows(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError("Coverage embeddings must be a two-dimensional matrix.")
    return array / (np.linalg.norm(array, axis=1, keepdims=True) + 1e-9)


def coverage_projection(
    embeddings: np.ndarray,
    labels: Sequence[str],
    method: CoverageMethod,
    dimension: int,
) -> tuple[np.ndarray, str, list[str]]:
    """Return deterministic coverage coordinates in the legacy cosine space.

    Projection is a display-only view. Sparsity is calculated separately from
    the original, unprojected feature matrix by ``sparsity_scores``.
    """
    if dimension not in (2, 3):
        raise ValueError("Coverage projection dimension must be 2 or 3.")
    values = _l2_normalize_rows(embeddings)
    if len(values) == 0 or len(labels) != len(values):
        raise ValueError("Coverage records and embeddings must have matching rows.")

    sample_count = len(values)
    component_count = min(dimension, max(1, sample_count - 1), values.shape[1])
    warnings: list[str] = []

    def pca() -> np.ndarray:
        if sample_count == 1:
            coordinates = np.zeros((1, component_count), dtype=np.float64)
        else:
            coordinates = PCA(
                n_components=component_count,
                random_state=42,
            ).fit_transform(values)
        return _pad_coordinates(coordinates, dimension)

    selected_method = method
    unique_labels = np.unique(np.asarray(labels, dtype=str))
    if method in {"tsne", "umap"} and sample_count < 4:
        warnings.append(f"{method} needs at least four images; PCA is shown instead.")
        selected_method = "pca"
    elif method in {"lda", "sumap"} and (sample_count < 4 or len(unique_labels) < 2):
        warnings.append(f"{method} needs at least four images from two classes; PCA is shown instead.")
        selected_method = "pca"
    elif method in {"umap", "sumap", "lda"} and dimension + 1 >= sample_count:
        minimum_images = dimension + 2
        warnings.append(
            f"{method} needs at least {minimum_images} images for a {dimension}D layout; PCA is shown instead."
        )
        selected_method = "pca"

    try:
        if selected_method == "pca":
            coordinates = pca()
        elif selected_method == "tsne":
            coordinates = TSNE(
                n_components=component_count,
                random_state=42,
                perplexity=min(30, max(1, sample_count - 1)),
            ).fit_transform(values)
        elif selected_method == "umap":
            import umap

            coordinates = umap.UMAP(
                n_components=component_count,
                n_neighbors=min(15, max(2, sample_count - 1)),
                random_state=42,
            ).fit_transform(values)
        elif selected_method == "lda":
            from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

            label_ids = np.searchsorted(unique_labels, np.asarray(labels, dtype=str))
            components = min(component_count, len(unique_labels) - 1)
            coordinates = LinearDiscriminantAnalysis(
                n_components=components,
            ).fit_transform(values, label_ids)
        else:  # supervised UMAP
            import umap

            label_ids = np.searchsorted(unique_labels, np.asarray(labels, dtype=str))
            coordinates = umap.UMAP(
                n_components=component_count,
                n_neighbors=min(15, max(2, sample_count - 1)),
                random_state=42,
            ).fit_transform(values, y=label_ids)
    except (ImportError, ModuleNotFoundError):
        warnings.append(f"{selected_method} is unavailable; PCA is shown instead.")
        selected_method = "pca"
        coordinates = pca()
    except ValueError as exc:
        warnings.append(f"{selected_method} could not be computed; PCA is shown instead.")
        selected_method = "pca"
        coordinates = pca()

    coordinates = _pad_coordinates(np.asarray(coordinates, dtype=np.float64), dimension)
    if coordinates.shape[0] != sample_count or not np.isfinite(coordinates).all():
        raise ValueError("Coverage projection did not return finite coordinates for every image.")
    return coordinates, selected_method, warnings


def _pad_coordinates(values: np.ndarray, dimension: int) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 2:
        raise ValueError("Coverage projection must return a two-dimensional matrix.")
    if result.shape[1] >= dimension:
        return result[:, :dimension]
    return np.hstack([result, np.zeros((len(result), dimension - result.shape[1]))])


def coverage_sparsity(embeddings: np.ndarray, k: int) -> np.ndarray:
    """Mean cosine distance to k nearest other images in full feature space."""
    values = np.asarray(embeddings)
    if values.ndim != 2:
        raise ValueError("Coverage embeddings must be a two-dimensional matrix.")
    if len(values) < 2:
        return np.zeros(len(values), dtype=np.float64)
    bounded_k = min(max(1, int(k)), len(values) - 1)
    return sparsity_scores(values, k=bounded_k)


def sparse_threshold(
    scores: np.ndarray, percentile: float = COVERAGE_SPARSE_PERCENTILE,
) -> tuple[float, int]:
    values = np.asarray(scores, dtype=np.float64)
    if values.size == 0:
        return 0.0, 0
    threshold = float(np.percentile(values, percentile))
    return threshold, int(np.sum(values >= threshold))


def coverage_radius(embeddings: np.ndarray) -> float:
    if len(embeddings) < 2:
        return 0.0
    neighbors = NearestNeighbors(metric="cosine", n_neighbors=2).fit(embeddings)
    distances, _ = neighbors.kneighbors(embeddings)
    return float(np.percentile(distances[:, 1], 75))


def coverage_object_blocks(embeddings: np.ndarray, block_count: int) -> np.ndarray:
    # The legacy block fitter uses the first three coordinates. Candidate
    # matching separately uses the centroid of the full embedding vectors.
    fitted = KMeans(n_clusters=min(block_count, len(embeddings)), n_init=4, random_state=42)
    points = _pad_coordinates(np.asarray(embeddings, dtype=float), 3)
    return fitted.fit_predict(points)


def coverage_block_projection(
    main: np.ndarray, candidates: np.ndarray, method: CoverageMethod, dimension: int,
) -> tuple[np.ndarray, str, list[str]]:
    combined = np.vstack([main, candidates])
    if method == "sumap" or method == "lda":
        groups = ["主資料"] * len(main) + ["候選"] * len(candidates)
        coordinates, used_method, warnings = coverage_projection(combined, groups, method, dimension)
        if used_method == "lda":
            components = min(dimension - 1, combined.shape[1])
            complement = PCA(n_components=components, random_state=42).fit_transform(_l2_normalize_rows(combined))
            coordinates = _pad_coordinates(np.column_stack([coordinates[:, 0], complement]), dimension)
        return coordinates, used_method, warnings
    if not len(candidates):
        return coverage_projection(main, ["主資料"] * len(main), method, dimension)

    values = _l2_normalize_rows(main)
    targets = _l2_normalize_rows(candidates)
    components = min(dimension, len(values) - 1, values.shape[1])
    warnings = []
    if method == "umap" and len(values) > components + 1:
        try:
            import umap

            reducer = umap.UMAP(n_components=components, n_neighbors=min(15, len(values) - 1), random_state=42)
            training = reducer.fit_transform(values)
            projected = reducer.transform(targets)
            return _pad_coordinates(np.vstack([training, projected]), dimension), "umap", warnings
        except (ImportError, ValueError):
            warnings.append("UMAP 無法投影候選資料。已改用 PCA。")
    elif method == "umap":
        warnings.append("主資料樣本不足以投影 UMAP。已改用 PCA。")
    elif method == "tsne":
        warnings.append("t-SNE 無法將候選投影至既有座標。已改用 PCA。")

    reducer = PCA(n_components=components, random_state=42).fit(values)
    coordinates = np.vstack([reducer.transform(values), reducer.transform(targets)])
    return _pad_coordinates(coordinates, dimension), "pca", warnings


def coverage_root_causes(
    embeddings: np.ndarray, records: Sequence[dict], paths: Sequence[Path],
    *, k: int, s1_consistency: float,
) -> dict:
    scores = coverage_sparsity(embeddings, k)
    threshold, _ = sparse_threshold(scores)
    indices = [int(index) for index in np.argsort(scores)[::-1][:50] if scores[index] >= threshold]
    result: dict = {"sample_count": len(records), "sparse_count": len(indices), "causes": [],
                    "add_data_count": 0, "physical_limit_count": 0}
    if not indices or len(records) < 30:
        return result

    type_from = (load_calibration() or {}).get("type_from")

    def signal_for(index: int) -> str:
        path, record = Path(paths[index]), records[index]
        bbox = record.get("bbox")
        if bbox is None:
            boxes = parse_yolo_boxes(yolo_label_path_for(path))
            if len(boxes) != 1:
                return SIGNAL_UNKNOWN
            bbox = boxes[0][1:]
        image = safe_open_image(path, mode=None)
        if image is None:
            return SIGNAL_UNKNOWN
        image_type = None
        if type_from in ("class", "label"):
            image_type = str(record.get("label") or "") or None
        elif type_from == "parent":
            image_type = path.parent.name
        return signal_level_for_image(path, bbox_to_pixels(*bbox, *image.size), image_type=image_type)

    diagnostics = diagnose_sparse_points(
        embeddings, [str(record.get("label", "")) for record in records], indices,
        s1_consistency=s1_consistency, radius=coverage_radius(embeddings), signal_level_for=signal_for,
    )
    counts = Counter(item["cause"] for item in diagnostics)
    return {**result, "causes": [{"cause": cause, "count": count} for cause, count in counts.most_common()],
            "add_data_count": counts[CAUSE_H1] + counts[CAUSE_H5], "physical_limit_count": counts[CAUSE_H0]}
