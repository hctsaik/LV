"""Loopback FastAPI adapter for LV's React web interface."""
from __future__ import annotations

import csv
import base64
import copy
import hashlib
import json
import logging
import math
import mimetypes
import os
import stat
import re
import sqlite3
import tempfile
import threading
import uuid
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable, Iterable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from io import BytesIO, StringIO
from pathlib import Path
from typing import Annotated, Callable, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from starlette.background import BackgroundTask
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.staticfiles import StaticFiles
from PIL import Image, ImageDraw

from _utils import (
    available_models,
    load_model,
    load_text_encoder,
    supports_text_query,
    yaml_class_names,
)
from interaction import (
    build_nn_index,
    crop_bbox,
    draw_yolo_boxes,
    discover_yolo_objects,
    find_similar_indices,
    find_similar_to_vector,
    find_duplicate_pairs_embedding,
    find_duplicate_pairs_phash,
    nearest_labels,
    rank_gap_fillers,
    reference_coverage,
    records_to_csv,
    snapshots_to_csv,
    zip_selected_images,
    yolo_label_path_for,
)
from curation_store import CurationStore, CurationStoreError, curation_item_id
from react_visualize_setup import VisualizeSetup, VisualizeSetupStore
from fp_case_store import MAX_IMAGE_BYTES as MAX_CASE_IMAGE_BYTES, FalsePositiveCaseStore, public_case, utc_now as fp_case_utc_now
from cleanlab_export_api import register_exports
from cleanlab_priority import RankingSource, VERSION as PRIORITY_VERSION, prioritize
from cleanlab_model_jobs import register_model_jobs, verify_ranking, stale_source
from cleanlab_review_store import (
    CleanLabReviewStore,
    CleanLabStoreConflict,
    cleanlab_database_path,
    review_identity,
)
from fp_external_models import ExternalModelRegistry, MAX_MODEL_BYTES
from fp_external_runtime import Runtime as ExternalOnnxRuntime, compare_reference as compare_external_reference
import react_detector_attribution as detector_attribution
import react_detector_batch as detector_batch
import react_detector_heatmap_region as detector_heatmap_region
import react_case_comparison as case_comparison
import react_case_evaluation as case_evaluation
import react_model_trial as model_trial
import react_case_experiment as case_experiment
from fp_case_region_revision import case_region_revision_router
from fp_reference_datasets import ReferenceDatasetRegistry, reference_dataset_router
from fp_reference_evaluation import ReferenceEvaluationSelection, reference_evaluation_router
from fp_reference_intake import reference_dataset_intake_router
from explanation_summary import (
    QUESTION_NEEDS, QUESTION_TYPES, build_explanation_summary, preservation_review,
    record_preservation_review, render_summary_text, save_cohort_summary, snapshot_cohort, variant_hashes,
    verified_item_review,
)
from fp_external_evaluation import export_training as export_fp_training
from fp_case_search import add_candidate as add_fp_search_candidate
from fp_case_search import record_search as record_fp_case_search
from fp_case_search import search_case as run_fp_case_search
from fp_case_report import report_json as fp_case_report_json
from fp_case_report import report_markdown as fp_case_report_markdown
from fp_case_report import set_reply_status as set_fp_case_reply_status
from fp_case_report import upsert_claim as upsert_fp_case_claim
from fp_case_review import apply_review_return as apply_fp_case_review_return
from fp_case_review import link_round as link_fp_case_review_round
from fp_case_review import prepare_batch as prepare_fp_case_review_batch
from fp_case_review import review_candidate as review_fp_case_candidate
from fp_case_review import review_counts as fp_case_review_counts
from fp_case_review import review_manifest as fp_case_review_manifest
from fp_case_review import review_zip as fp_case_review_zip
from completeness import (
    bucketize,
    build_completeness,
    categorical_buckets,
    cell_centroid,
    image_stats,
    mine_candidates,
)
from react_compare import (
    ComparisonInputError,
    fit_comparison_blocks,
    project_comparison,
    project_comparison_block,
    run_comparison,
)
from react_coverage import (
    COVERAGE_SPARSE_PERCENTILE,
    coverage_block_projection,
    coverage_has_annotations,
    coverage_object_blocks,
    coverage_projection,
    coverage_radius,
    coverage_root_causes,
    coverage_sparsity,
    sparse_threshold,
)
from react_evaluation import (
    EvaluationInputError,
    run_detection_evaluation,
    run_detection_evaluation_demo,
)
from class_similarity import analyze as analyze_class_similarity
from class_similarity import build_box_summary, ClassSimilarityError
from class_similarity_export import evaluation_template as class_similarity_evaluation_template
from class_similarity_export import export_report as export_class_similarity_report
from class_similarity_records import canonical_path as canonical_class_similarity_path
from class_similarity_records import prepare_records as prepare_class_similarity_records
from class_similarity_visuals import jitter_x as class_similarity_jitter_x
from class_similarity_visuals import sample_scatter_rows as sample_class_similarity_scatter_rows
from class_similarity_threshold import (
    candidate_mask as class_similarity_candidate_mask,
    evaluate_threshold as evaluate_class_similarity_threshold,
    parse_policy as parse_class_similarity_policy,
    precision_recall_curve as class_similarity_precision_recall_curve,
    preview_key as class_similarity_preview_key,
    make_operating_point as make_class_similarity_operating_point,
    score_protocol_key as class_similarity_score_protocol_key,
    source_group_id as class_similarity_source_group_id,
    summarize_candidates as summarize_class_similarity_candidates,
    validate_evaluation_manifest as validate_class_similarity_manifest,
    validate_heldout as validate_class_similarity_heldout,
    workload_curve as class_similarity_workload_curve,
)
from react_visualize import (
    JobCancelled, VisualizationInputError, _verified_source_image, legacy_object_crop_jpeg, legacy_object_crop_name, run_image_visualization,
)
from safe_io import is_readable_image, safe_open_image
from visualize_embeddings import discover_detector_images

API_VERSION = "1"
logger = logging.getLogger("lv.react_web")


def _configured_api_port() -> int:
    """Use the explicit LV setting, then NativeApp's dynamically chosen port."""
    return int(os.environ.get("LV_WEB_API_PORT") or os.environ.get("PORT") or "8765")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _named_object_crop(crop_path: Path, image_path: Path, obj_index: int) -> Path:
    """Materialize a verified readable export name under its content digest."""
    try:
        content = crop_path.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        if not re.fullmatch(r"[0-9a-f]{64}", crop_path.stem) or digest != crop_path.stem:
            raise OSError("object crop changed")
        name = legacy_object_crop_name(image_path, obj_index).replace("\\", "_")
        folder = crop_path.parent / "named_exports" / digest
        folder.mkdir(parents=True, exist_ok=True)
        destination = folder / name
        if destination.is_file() and _sha256_file(destination) == digest:
            return destination
        with tempfile.NamedTemporaryFile(dir=folder, prefix=".crop-", delete=False) as handle:
            temporary = Path(handle.name)
            try:
                handle.write(content)
                handle.flush()
            except BaseException:
                temporary.unlink(missing_ok=True)
                raise
        try:
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        return destination
    except (OSError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=409, detail="物件裁圖已遺失或變更，請重新分析。") from exc


class ComparisonObjectPolicy(BaseModel):
    pad: float = Field(ge=0.0, le=0.5)
    target_res: Literal[168, 196, 224, 280, 336, 392, 448]
    head: Literal["cls", "meanpool"]


class CreateVisualizationJob(BaseModel):
    folders: list[str] = Field(min_length=1)
    folder_grant_ids: list[str | None] = Field(default_factory=list)
    mode: Literal["classifier", "detector"] = "classifier"
    unit: Literal["image", "object"] = "image"
    class_names: list[str] = Field(default_factory=list)
    prefer_class_names: bool = False
    object_policy: ComparisonObjectPolicy | None = None
    model_id: str | None = Field(default=None, min_length=1, max_length=128)
    method: str = "pca"
    model_ids: list[str] = Field(default_factory=list)
    methods: list[str] = Field(default_factory=list, max_length=5)
    umap_reference: bool = False
    umap_rebuild: bool = False


class VisualizePredictionFolder(BaseModel):
    prediction_folder: str | None = Field(default=None, max_length=4096)
    prediction_folder_grant_id: str | None = Field(default=None, max_length=256)


class VisualizePredictionMining(VisualizePredictionFolder):
    iou: float = Field(default=0.5, ge=0.1, le=0.9)
    low_conf: float = Field(default=0.5, ge=0.05, le=0.95)


class VisualizeSampling(VisualizePredictionFolder):
    model_id: str = Field(min_length=1, max_length=128)
    count: int = Field(ge=1, le=200)
    strategy: Literal["fps", "hybrid"] = "fps"
    uncertainty: Literal["outlier", "disagreement", "low_conf"] = "outlier"
    seed_from_curation: bool = False
    oversample: int = Field(default=3, ge=2, le=10)
    weak_quota: bool = False
    skip_handled: bool = True


class VisualizeSampleExport(BaseModel):
    indices: list[int] = Field(min_length=1, max_length=200)


class VisualizeHandoffPreview(BaseModel):
    indices: list[int] = Field(min_length=1)
    include_handled: bool = False


class VisualizeReviewHandoff(VisualizePredictionMining):
    kind: Literal["sampling", "prediction", "selection"]
    indices: list[int] = Field(min_length=1)
    queue: Literal["fn", "fp", "confused", "low_conf"] = "fn"
    sampling_strategy: Literal["fps", "hybrid"] = "fps"
    uncertainty: Literal["outlier", "disagreement", "low_conf"] = "outlier"
    oversample: int = Field(default=3, ge=2, le=10)
    count: int = Field(default=12, ge=1, le=200)
    include_handled: bool = False
    selection_source: Literal["selection", "viewer"] = "selection"
    selection_task: Literal["fresh", "verify", "relabel", "adjudicate"] = "relabel"
    model_id: str | None = Field(default=None, min_length=1, max_length=128)
    seed_source: Literal["gt", "pred"] | None = None
    new_round: bool = True
    round_id: str | None = Field(default=None, min_length=1, max_length=128)


class CreateObjectPolicyAutotuneJob(BaseModel):
    folders: list[str] = Field(min_length=1)
    folder_grant_ids: list[str | None] = Field(default_factory=list)
    class_names: list[str] = Field(default_factory=list)
    prefer_class_names: bool = False
    model_id: str = Field(min_length=1, max_length=128)


class SaveObjectPolicyProfileRequest(BaseModel):
    name: str = Field(min_length=1, max_length=128)


class ObjectPolicyProfileMatchRequest(BaseModel):
    folders: list[str] = Field(min_length=1)
    folder_grant_ids: list[str | None] = Field(default_factory=list)
    class_names: list[str] = Field(default_factory=list)
    prefer_class_names: bool = False


class CreateClassSimilarityJob(BaseModel):
    model_id: str = Field(min_length=1, max_length=128)
    k: int = Field(default=5, ge=1, le=20)
    analysis_split: str = Field(default="all", max_length=128)


class CreateLabelQualityRequest(BaseModel):
    model_id: str = Field(min_length=1, max_length=128)
    k: int = Field(default=10, ge=1, le=20)


class CleanLabReviewSaveRequest(BaseModel, extra="forbid"):
    model_id: str = Field(min_length=1, max_length=128)
    snapshot_id: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")
    expected_revision: int = Field(ge=0)
    operation_id: str = Field(min_length=1, max_length=128)
    decision: Literal["accept_suggestion", "keep_original", "relabel", "defer", "exclude"]
    suggested_label: str = Field(min_length=1, max_length=256)
    label: str | None = Field(default=None, max_length=256)
    ranking_source: RankingSource = "knn"
    ranking_id: str | None = Field(default=None, min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")


class CleanLabRestoreRequest(BaseModel, extra="forbid"):
    snapshot_id: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")
    expected_revision: int = Field(ge=0)
    target_revision: int = Field(ge=0)
    operation_id: str = Field(min_length=1, max_length=128)


class CleanLabBatchItemRequest(BaseModel, extra="forbid"):
    record_id: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")
    expected_revision: int = Field(ge=0)
    suggested_label: str = Field(min_length=1, max_length=256)


class CleanLabBatchPreviewRequest(BaseModel, extra="forbid"):
    snapshot_id: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")
    model_id: str = Field(min_length=1, max_length=128)
    ranking_source: RankingSource = "knn"
    ranking_id: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")
    decision: Literal["accept_suggestion", "keep_original", "relabel", "defer", "exclude"]
    label: str | None = Field(default=None, max_length=256)
    items: list[CleanLabBatchItemRequest] = Field(min_length=1, max_length=100)


class CleanLabBatchCommitRequest(CleanLabBatchPreviewRequest):
    preview_id: str = Field(min_length=32, max_length=64)
    operation_id: str = Field(min_length=1, max_length=128)


class ClassSimilarityEvaluationTemplateRequest(BaseModel):
    scope: Literal["all", "selected"] = "all"
    purpose: Literal["tuning", "heldout"] = "tuning"
    selected_ids: list[str] = Field(default_factory=list)


class ClassSimilarityEvaluationRequest(BaseModel):
    manifest: dict
    policy: dict = Field(default_factory=lambda: {"mode": "threshold", "threshold": 0.0})


class ClassSimilarityEvaluationPreviewRequest(BaseModel):
    policy: dict = Field(default_factory=lambda: {"mode": "threshold", "threshold": 0.0})


class ClassSimilarityReportRequest(BaseModel):
    scope: Literal["all", "candidates", "selected"] = "all"
    selected_ids: list[str] = Field(default_factory=list)
    policy: dict = Field(default_factory=lambda: {"mode": "threshold", "threshold": 0.0})
    format: Literal["csv", "json"]


class ClassSimilarityOperatingPointRequest(BaseModel):
    policy: dict


class CreateDetectionEvaluationRequest(BaseModel):
    folders: list[str] = Field(default_factory=list)
    folder_grant_ids: list[str | None] = Field(default_factory=list)
    prediction_csv: str = Field(min_length=1)
    consensus_csv: str | None = None
    iou_thresh: float = Field(default=0.5, ge=0.1, le=0.9)
    conf_thresh: float = Field(default=0.0, ge=0.0, le=1.0)
    class_aware: bool = True


def _resolve_nativeapp_folder_grant(grant_id: str, app_id: str) -> Path:
    """Resolve a renderer's opaque Host grant through the public NativeApp API."""
    base = os.environ.get("NATIVEAPP_API", "").rstrip("/")
    parsed = urllib.parse.urlsplit(base)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
        or parsed.username
        or parsed.password
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
    ):
        raise _folder_permission_error(
            503,
            "NATIVEAPP_HOST_UNAVAILABLE",
            "The NativeApp host connection is unavailable. Reopen the app from NativeApp and choose the folder again.",
        )
    body = {"app_id": app_id, "grant_id": grant_id}
    instance_id = os.environ.get("NATIVEAPP_INSTANCE_ID", "").strip()
    if instance_id:
        body["instance_id"] = instance_id
    request = urllib.request.Request(
        base + "/host/grants/resolve",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise _folder_permission_error(
            403,
            "FOLDER_GRANT_REJECTED",
            "NativeApp rejected this folder permission. Choose the folder again.",
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise _folder_permission_error(
            503,
            "NATIVEAPP_HOST_UNAVAILABLE",
            "The NativeApp host could not verify folder permission. Reopen the app and choose the folder again.",
        ) from exc
    if not isinstance(payload, dict) or payload.get("app_id") != app_id:
        raise _folder_permission_error(
            403,
            "FOLDER_GRANT_REJECTED",
            "NativeApp returned a folder permission for a different app.",
        )
    try:
        selected_path = payload.get("path")
        if not isinstance(selected_path, str) or not Path(selected_path).is_absolute():
            raise ValueError("invalid absolute path in grant response")
        selected = Path(selected_path).resolve(strict=True)
    except (OSError, RuntimeError, ValueError) as exc:
        raise _folder_permission_error(
            403,
            "FOLDER_GRANT_REJECTED",
            "The granted folder is no longer available. Choose it again.",
        ) from exc
    if not selected.is_dir():
        raise _folder_permission_error(
            403,
            "FOLDER_GRANT_REJECTED",
            "The granted location is not a folder. Choose a folder again.",
        )
    return selected


def _folder_permission_error(status_code: int, code: str, message: str) -> HTTPException:
    return HTTPException(
        status_code=status_code,
        detail={"code": code, "message": message, "request_id": uuid.uuid4().hex},
    )


def _resolve_nativeapp_folder_list(
    folders: list[str], folder_grant_ids: list[str | None],
) -> list[str]:
    app_id = os.environ.get("NATIVEAPP_APP_ID", "").strip()
    if not app_id:
        if any(folder_grant_ids):
            raise _folder_permission_error(
                403,
                "FOLDER_GRANT_REJECTED",
                "A NativeApp folder permission cannot be used outside its managed app session.",
            )
        return folders
    if len(folder_grant_ids) != len(folders):
        raise _folder_permission_error(
            403,
            "FOLDER_GRANT_REQUIRED",
            "Choose each image folder with the NativeApp folder picker before running the analysis.",
        )

    resolved: list[str] = []
    for submitted_path, grant_id in zip(folders, folder_grant_ids):
        if not grant_id:
            raise _folder_permission_error(
                403,
                "FOLDER_GRANT_REQUIRED",
                "Choose each image folder with the NativeApp folder picker before running the analysis.",
            )
        if submitted_path.startswith("@nativeapp-folder:"):
            if submitted_path != f"@nativeapp-folder:{grant_id}":
                raise _folder_permission_error(
                    403,
                    "FOLDER_GRANT_MISMATCH",
                    "The selected folder no longer matches its NativeApp permission. Choose it again.",
                )
            resolved.append(str(_resolve_nativeapp_folder_grant(grant_id, app_id)))
            continue
        granted_path = _resolve_nativeapp_folder_grant(grant_id, app_id)
        try:
            displayed_path = Path(submitted_path).expanduser().resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise _folder_permission_error(
                403,
                "FOLDER_GRANT_MISMATCH",
                "The selected folder no longer matches its NativeApp permission. Choose it again.",
            ) from exc
        if (
            not displayed_path.is_dir()
            or os.path.normcase(os.path.normpath(str(displayed_path)))
            != os.path.normcase(os.path.normpath(str(granted_path)))
        ):
            raise _folder_permission_error(
                403,
                "FOLDER_GRANT_MISMATCH",
                "The selected folder no longer matches its NativeApp permission. Choose it again.",
            )
        resolved.append(str(granted_path))
    return resolved


def _resolve_request_folders(
    request: (
        CreateVisualizationJob
        | CreateObjectPolicyAutotuneJob
        | ObjectPolicyProfileMatchRequest
        | CreateDetectionEvaluationRequest
        | CreateCoverageJob
        | CreateCoverageCandidateJob
        | CoverageCompletenessCandidateRequest
    ),
) -> list[str]:
    return _resolve_nativeapp_folder_list(request.folders, request.folder_grant_ids)


def _resolve_comparison_folders(request: CreateComparisonJob) -> tuple[list[str], list[str]]:
    return (
        _resolve_nativeapp_folder_list(request.folders_a, request.folder_grant_ids_a),
        _resolve_nativeapp_folder_list(request.folders_b, request.folder_grant_ids_b),
    )


class CreateDiagnosticReferenceRequest(BaseModel):
    run_id: str = Field(min_length=1, max_length=128)
    record_index: int = Field(ge=0)
    model_id: str = Field(min_length=1, max_length=128)


DiagnosticResolution = Literal[168, 196, 224, 280, 336, 392, 448]


class CreateDiagnosticHeadRequest(BaseModel):
    current_run_id: str = Field(min_length=1, max_length=128)
    resolution: DiagnosticResolution


class CreateDiagnosticExplanationRequest(BaseModel):
    current_run_id: str = Field(min_length=1, max_length=128)
    resolution: DiagnosticResolution
    method: Literal["attention", "gradcam"]
    scope: Literal["object_crop", "whole_image"] | None = None
    attention_method: Literal["last_layer_head_mean", "single_head", "rollout"] = "last_layer_head_mean"
    head_index: int | None = Field(default=None, ge=0, le=63)
    target_class: str | None = Field(default=None, min_length=1, max_length=256)
    attribution_method: Literal["global_channel", "token_gradient_product"] = "global_channel"
    display_mode: Literal["signed", "positive"] = "signed"


class FalsePositiveSourceInput(BaseModel):
    source_kind: Literal["original", "screenshot"]
    source_name: str | None = Field(default=None, min_length=1, max_length=512)
    source_base64: str | None = Field(default=None, min_length=1, max_length=70_000_000)
    local_image_path: str | None = Field(default=None, min_length=1, max_length=4096)
    source_folder: str | None = Field(default=None, min_length=1, max_length=4096)
    source_folder_grant_id: str | None = Field(default=None, min_length=1, max_length=256)


class CreateFalsePositiveCaseRequest(FalsePositiveSourceInput):
    title: str = Field(default="", max_length=240)
    description: str = Field(default="", max_length=10000)
    external_model_id: str = Field(default="", max_length=240)
    threshold: str = Field(default="", max_length=120)
    raw_output: str = Field(default="", max_length=20000)


class AddFalsePositiveSourceRequest(FalsePositiveSourceInput):
    expected_revision: int = Field(ge=1)


class RestoreFalsePositiveSourceRequest(BaseModel):
    expected_revision: int = Field(ge=1)
    source_base64: str = Field(min_length=1, max_length=70_000_000)


class UpdateFalsePositiveReportContextRequest(BaseModel):
    expected_revision: int = Field(ge=1)
    description: str = Field(max_length=10000)
    external_model_id: str = Field(max_length=240)
    threshold: str = Field(max_length=120)
    raw_output: str = Field(max_length=20000)


class StartFalsePositiveExperimentRequest(case_experiment.ExperimentSettings):
    expected_revision: int = Field(ge=1)
    baseline_id: str = Field(min_length=1, max_length=64)


class PublishFalsePositiveExperimentRequest(BaseModel):
    expected_revision: int | None = Field(default=None, ge=1)


class AddFalsePositiveRegionRequest(BaseModel):
    expected_revision: int = Field(ge=1)
    source_id: str = Field(min_length=1, max_length=64)
    roi: list[float] = Field(min_length=4, max_length=4)
    label: str = Field(default="", max_length=256)
    score: float | None = None
    prediction_id: str = Field(default="", max_length=256)


class ImportFalsePositivePredictionsRequest(BaseModel):
    expected_revision: int = Field(ge=1)
    source_id: str = Field(min_length=1, max_length=64)
    filename: str = Field(min_length=1, max_length=512)
    content: str = Field(min_length=1, max_length=2_000_000)


class RecordFalsePositiveEffortRequest(BaseModel):
    expected_revision: int = Field(ge=1)
    minutes: float = Field(ge=0, le=1_000_000, allow_inf_nan=False)
    mode: Literal["add", "set"]
    note: str = Field(default="", max_length=4000)


class FalsePositiveEffortMeasurementRequest(BaseModel):
    expected_revision: int = Field(ge=1)
    study_id: str = Field(default="", max_length=240)
    pair_id: str = Field(default="", max_length=240)
    case_group: str = Field(default="", max_length=240)
    reviewer: str = Field(default="", max_length=240)
    quality_reviewer: str = Field(default="", max_length=240)
    setup_minutes: float = Field(default=0, ge=0, le=1_000_000, allow_inf_nan=False)
    active_minutes: float = Field(default=0, ge=0, le=1_000_000, allow_inf_nan=False)
    waiting_minutes: float = Field(default=0, ge=0, le=1_000_000, allow_inf_nan=False)
    repeated_inputs: int = Field(default=0, ge=0, le=100000)
    wrong_target_rework: int = Field(default=0, ge=0, le=100000)
    evidence_returns: int = Field(default=0, ge=0, le=100000)
    quality_errors: int = Field(default=0, ge=0, le=100000)
    unsupported_claims: int = Field(default=0, ge=0, le=100000)
    condition: Literal["原有流程", "LV 查案流程"]
    order: Literal[1, 2]
    completed: bool = False
    quality_reviewed: bool = False


class FalsePositiveEffortCorrectionRequest(BaseModel):
    expected_revision: int = Field(ge=1)
    withdrawn: bool
    reason: str = Field(min_length=1, max_length=4000)


class ReviewFalsePositiveRegionRequest(BaseModel):
    expected_revision: int = Field(ge=1)
    verdict: Literal["pending", "normal", "defect", "disputed", "insufficient"]
    reviewer: str = Field(default="", max_length=256)
    reason: str = Field(default="", max_length=4000)


class CreateFalsePositiveSearchRequest(BaseModel):
    expected_revision: int = Field(ge=1)
    item_id: str = Field(min_length=1, max_length=64)
    normal_folder: str = Field(default="", max_length=4096)
    defect_folder: str = Field(default="", max_length=4096)
    normal_folder_grant_id: str | None = Field(default=None, max_length=256)
    defect_folder_grant_id: str | None = Field(default=None, max_length=256)
    normal_dataset_id: str | None = Field(default=None, max_length=80)
    defect_dataset_id: str | None = Field(default=None, max_length=80)
    candidate_scope: Literal["whole_image", "same_roi"] = "whole_image"
    limit: int = Field(default=300, ge=1, le=5000)
    top_k: int = Field(default=6, ge=1, le=100)
    include_history: bool = True
    attribution_evidence_id: str | None = Field(default=None, pattern=r"^e_[a-f0-9]{12}$")
    background: bool = False


class RetryFalsePositiveSearchRequest(BaseModel):
    normal_folder: str = Field(default="", max_length=4096)
    defect_folder: str = Field(default="", max_length=4096)
    normal_folder_grant_id: str | None = Field(default=None, max_length=256)
    defect_folder_grant_id: str | None = Field(default=None, max_length=256)


class AddFalsePositiveSearchCandidateRequest(BaseModel):
    expected_revision: int = Field(ge=1)
    category: Literal["normal", "defect", "history"]


class UpsertFalsePositiveClaimRequest(BaseModel):
    expected_revision: int = Field(ge=1)
    claim_id: str = Field(default="", max_length=64)
    kind: Literal["fact", "hypothesis", "action"]
    text: str = Field(min_length=1, max_length=10_000)
    evidence_ids: list[str] = Field(min_length=1, max_length=100)


class SetFalsePositiveReplyStatusRequest(BaseModel):
    expected_revision: int = Field(ge=1)
    status: Literal["draft", "replied"]


class ReviewFalsePositiveCandidateRequest(BaseModel):
    expected_revision: int = Field(ge=1)
    verdict: Literal["pending", "normal", "defect", "disputed", "insufficient"]
    reviewer: str = Field(default="", max_length=256)
    reason: str = Field(default="", max_length=4000)


class PrepareFalsePositiveReviewBatchRequest(BaseModel):
    expected_revision: int = Field(ge=1)


class ReturnFalsePositiveReviewBatchRequest(BaseModel):
    expected_revision: int = Field(ge=1)
    manifest: dict


class CreateExternalModelProfileRequest(BaseModel):
    metadata: dict | None = None
    name: str = Field(min_length=1, max_length=240)
    asset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    config: dict
    gradient_asset_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    gradient_config: dict | None = None


class InspectExternalCheckpointRequest(BaseModel):
    runtime_id: Literal["legacy-8.3.203", "modern-8.4.142"]
    trusted: bool = False
    head_path: Literal["one_to_many", "one_to_one"] | None = None


class ImportExternalModelPathRequest(BaseModel):
    folder: str = Field(min_length=1, max_length=4096)
    filename: str = Field(min_length=1, max_length=256)
    folder_grant_id: str | None = Field(default=None, max_length=256)


class BindDetectorOutputRequest(BaseModel):
    expected_revision: int = Field(ge=1)
    output_index: int = Field(ge=0)
    class_name: str = Field(min_length=1, max_length=256)


class StartDetectorAttributionRequest(BaseModel):
    expected_revision: int = Field(ge=1)
    method: Literal["positive", "signed"] = "positive"
    fractions: list[float] = Field(default_factory=lambda: [0.1, 0.25, 0.5], max_length=3)
    controls: int = Field(default=3, ge=1, le=10)
    scalar: Literal["confidence", "class"] = "confidence"
    randomization: bool = False
    mask_base64: str | None = Field(default=None, max_length=70_000_000)


class SaveDetectorEvidenceRequest(BaseModel):
    expected_revision: int = Field(ge=1)


class SetDetectorQuestionRequest(SaveDetectorEvidenceRequest):
    question: Literal["class_score", "box_localization", "postprocessing", "machine_alarm"]


class ReviewDetectorPerturbationsRequest(SaveDetectorEvidenceRequest):
    verdict: Literal["uncertain", "preserved", "changed"]
    reviewer: str = Field(max_length=256)
    reason: str = Field(max_length=4000)
    checked: bool


class ChooseDetectorComparisonRegionRequest(SaveDetectorEvidenceRequest):
    roi: list[float] | None = Field(default=None, min_length=4, max_length=4)


class CreateDetectorBatchRequest(SaveDetectorEvidenceRequest):
    item_ids: list[str] = Field(min_length=1, max_length=200)
    fractions: list[float] = Field(min_length=3, max_length=3)


class SetDetectorCohortRequest(SaveDetectorEvidenceRequest):
    group_id: str = Field(max_length=256)
    role: Literal["normal", "true_defect", "false_positive"]
    reviewer: str = Field(max_length=256)
    reason: str = Field(max_length=4000)
    verified: bool


class CreateAnomalyModelJobRequest(BaseModel):
    train_folders: list[str] = Field(min_length=1)
    folder_grant_ids: list[str | None] = Field(default_factory=list)
    model_id: str = Field(min_length=1, max_length=128)
    score_mode: Literal["patch", "object"] = "patch"
    target_res: Literal[224, 336, 448, 560] = 224
    mode: Literal["one_stage", "two_stage"] = "two_stage"
    sample_n: int = Field(default=64, ge=1, le=10000)
    label_semantic: Literal["object", "defect"] = "object"
    n_min: int = Field(default=8, ge=2, le=10000)
    object_source: Literal["yolo", "whole_image"] = "yolo"
    class_names: list[str] = Field(default_factory=list)
    confirmed: dict[str, Literal["good", "bad"]] = Field(default_factory=dict)
    training_model_id: str | None = Field(default=None, pattern=r"^am_[0-9a-f]{16}$")


class CreateFewshotSampleBankJobRequest(BaseModel):
    sample_folders: list[str] = Field(min_length=1)
    folder_grant_ids: list[str | None] = Field(default_factory=list)
    model_id: str = Field(min_length=1, max_length=128)
    object_source: Literal["yolo", "whole_image"] = "yolo"
    class_names: list[str] = Field(default_factory=list)


class CreateFewshotScanJobRequest(BaseModel):
    sample_bank_id: str = Field(min_length=36, max_length=36)
    target_folders: list[str] = Field(min_length=1)
    folder_grant_ids: list[str | None] = Field(default_factory=list)
    k: int = Field(default=100, ge=10, le=500, multiple_of=10)
    min_proposal_conf: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)


class AddFewshotCandidatesRequest(BaseModel):
    sample_bank_id: str = Field(min_length=36, max_length=36)
    scan_id: str = Field(min_length=36, max_length=36)
    item_ids: list[str] = Field(min_length=1, max_length=500)
    theta: float = Field(default=0.3, ge=0.0, le=1.0, allow_inf_nan=False)
    class_overrides: dict[str, str] = Field(default_factory=dict, max_length=500)


class ExportFewshotCandidatesRequest(BaseModel):
    sample_bank_id: str = Field(min_length=36, max_length=36)
    scan_id: str = Field(min_length=36, max_length=36)
    accepted_item_ids: list[str] = Field(default_factory=list, max_length=500)
    theta: float = Field(default=0.3, ge=0.0, le=1.0, allow_inf_nan=False)
    class_overrides: dict[str, str] = Field(default_factory=dict, max_length=500)
    output_dir: str | None = Field(default=None, max_length=4096)
    output_folder_grant_id: str | None = Field(default=None, min_length=1, max_length=256)
    copy_images: bool = True


class FewshotMonitorLocation(BaseModel):
    sample_bank_id: str = Field(min_length=36, max_length=36)
    target_folders: list[str] = Field(min_length=1)
    folder_grant_ids: list[str | None] = Field(default_factory=list)
    workspace_dir: str | None = Field(default=None, max_length=4096)
    workspace_folder_grant_id: str | None = Field(default=None, min_length=1, max_length=256)


class CreateFewshotMonitorWorkspaceRequest(FewshotMonitorLocation):
    k: int = Field(default=100, ge=10, le=500, multiple_of=10)


class CreateFewshotMonitorScanRequest(BaseModel):
    monitor_workspace_id: str = Field(min_length=36, max_length=36)


class LabelFewshotMonitorItemRequest(BaseModel):
    item_id: str = Field(min_length=1, max_length=256)
    decision: Literal["defect", "skip"]
    label: str = Field(default="", max_length=128)


class CreateAnomalyScoreJobRequest(BaseModel):
    model_id: str = Field(min_length=1, max_length=128)
    target_folders: list[str] = Field(min_length=1)
    folder_grant_ids: list[str | None] = Field(default_factory=list)
    contamination: float = Field(default=0.05, ge=0.0, le=1.0, allow_inf_nan=False)
    class_names: list[str] = Field(default_factory=list)
    previous_run_id: str | None = None
    confirmed: dict[str, Literal["good", "bad", ""]] = Field(default_factory=dict)


class ReapplyAnomalyRunRequest(BaseModel):
    expected_revision: int = Field(ge=1)
    contamination: float = Field(default=0.05, ge=0.0, le=1.0, allow_inf_nan=False)
    confirmed: dict[str, Literal["good", "bad", ""]] = Field(default_factory=dict)


class AnomalyCostDraftRequest(BaseModel):
    expected_revision: int = Field(ge=1)
    cost_ratio: int = Field(default=50, ge=1, le=1000)
    confirmed: dict[str, Literal["good", "bad", ""]] = Field(default_factory=dict)


class AnomalyMethodRunRequest(BaseModel):
    run_id: str = Field(min_length=1, max_length=128)
    expected_revision: int = Field(ge=1)
    group_by_folder: bool = False
    metadata_field: str | None = Field(default=None, min_length=1, max_length=256)
    confirmed: dict[str, Literal["good", "bad", ""]] = Field(default_factory=dict)


class AnomalyMethodMetadataRequest(BaseModel):
    expected_revision: int = Field(ge=1)
    csv_text: str = Field(min_length=1, max_length=5_000_000)


class AnomalyReferenceRequest(BaseModel):
    reference_run_id: str | None = Field(default=None, max_length=128)
    reference_model_id: str | None = Field(default=None, pattern=r"^am_[0-9a-f]{16}$")
    reference_index: int | None = Field(default=None, ge=0)


class AnomalySimilarRequest(AnomalyReferenceRequest):
    expected_revision: int = Field(ge=1)
    k: int = Field(default=12, ge=1, le=48)


class AnomalyPatchPredictionsRequest(BaseModel):
    expected_revision: int = Field(ge=1)
    quantile: float = Field(default=0.98, ge=0.90, le=0.999, allow_inf_nan=False)
    min_area_frac: float = Field(default=0.001, ge=0.0001, le=0.02, allow_inf_nan=False)


class ExplainAnomalyRecordRequest(BaseModel):
    expected_revision: int = Field(ge=1)
    method: Literal["attention", "gradcam"]
    scope: Literal["object_crop", "whole_image"] = "object_crop"
    attention_method: Literal["last_layer_head_mean", "single_head", "rollout"] = "last_layer_head_mean"
    head_index: int | None = Field(default=None, ge=0, le=63)
    target_class: str | None = Field(default=None, max_length=256)
    display_mode: Literal["signed", "positive"] = "signed"
    opacity: float = Field(default=0.45, ge=0.0, le=1.0, allow_inf_nan=False)
    grid: bool = False


class AnomalyQueueTransferRequest(BaseModel):
    expected_revision: int = Field(ge=1)
    indices: list[int] = Field(min_length=1, max_length=48)
    strategy: Literal["novelty", "confusion", "balanced", "pure", "similar"]
    include_handled: bool = False
    new_round: bool = True


class AnomalySelectionSources(BaseModel):
    target_folders: list[str] = Field(min_length=1)
    folder_grant_ids: list[str | None] = Field(default_factory=list)


class AnomalySelectionRequest(AnomalyReferenceRequest, AnomalySelectionSources):
    model_id: str = Field(min_length=1, max_length=128)
    objective: Literal["novelty", "uncertain", "confusion", "similar"] = "novelty"
    k: int = Field(default=100, ge=10, le=500, multiple_of=10)


class AnomalyBatchRequest(AnomalySelectionRequest):
    resume: bool = True


class AnomalyMonitorLocation(AnomalySelectionSources):
    model_id: str = Field(min_length=1, max_length=128)
    workspace_dir: str = Field(default="", max_length=4096)
    workspace_grant_id: str | None = Field(default=None, max_length=256)


class AnomalyMonitorRequest(AnomalySelectionRequest, AnomalyMonitorLocation):
    pass


class AnomalySelectionCurationRequest(BaseModel):
    indices: list[int] = Field(min_length=1, max_length=500)


class AnomalyMonitorLabelRequest(BaseModel):
    item_id: str = Field(min_length=1, max_length=256)
    decision: Literal["good", "defect", "skip"]



class AnomalyPrelabelRequest(BaseModel):
    expected_revision: int = Field(ge=1)
    min_conf: float = Field(default=0.5, ge=0.0, le=1.0, allow_inf_nan=False)
    target_classes: list[str] | None = Field(default=None, max_length=256)


class AnomalyPrelabelPreviewRequest(AnomalyPrelabelRequest):
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=40, ge=1, le=200)


class AnomalyPrelabelExportRequest(AnomalyPrelabelRequest):
    output_dir: str | None = Field(default=None, min_length=1, max_length=4096)
    output_folder_grant_id: str | None = Field(default=None, min_length=1, max_length=256)


class LoadAnomalyModelRequest(BaseModel):
    model_id: str | None = Field(default=None, min_length=1, max_length=64)
    training_folder: str | None = Field(default=None, min_length=1, max_length=4096)
    folder_grant_id: str | None = Field(default=None, min_length=1, max_length=256)


class ImportLegacyBankRequest(BaseModel):
    folder: str = Field(min_length=1, max_length=4096)
    folder_grant_id: str | None = Field(default=None, min_length=1, max_length=256)


class UpdateExternalModelLibraryRequest(BaseModel):
    expected_revision: int = Field(ge=1)
    name: str = Field(min_length=1, max_length=240)
    archived: bool


class ReviseExternalModelProfileRequest(BaseModel):
    metadata: dict | None = None
    expected_revision: int = Field(ge=1)
    name: str | None = Field(default=None, max_length=240)
    asset_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    config: dict | None = None
    gradient_asset_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    gradient_config: dict | None = None


class RunExternalModelRequest(BaseModel):
    expected_revision: int = Field(ge=1)
    source_id: str = Field(min_length=1, max_length=64)
    profile_id: str = Field(min_length=1, max_length=64)
    profile_revision: int = Field(default=1, ge=1)
    reference: dict | None = None
    score_atol: float = Field(default=0.001, ge=0.0, le=0.1)
    box_atol: float = Field(default=0.001, ge=0.0, le=0.1)


class CreateExternalModelTrialRequest(BaseModel):
    profile_revision: int = Field(ge=1)
    case_id: str | None = Field(default=None, min_length=1, max_length=64)
    source_id: str | None = Field(default=None, min_length=1, max_length=64)
    image: FalsePositiveSourceInput | None = None


class RunFalsePositiveEvaluationRequest(BaseModel):
    expected_revision: int = Field(ge=1)
    model_source: Literal["library", "case"] = "library"
    baseline_profile_id: str = Field(default="", max_length=64)
    baseline_profile_revision: int = Field(default=1, ge=1)
    candidate_profile_id: str = Field(default="", max_length=64)
    candidate_profile_revision: int = Field(default=1, ge=1)
    manifest: dict | None = None
    reference_dataset: ReferenceEvaluationSelection | None = None
    base_dir: str = Field(default="", max_length=4096)
    background: bool = False
    min_support: int = Field(default=10, ge=1, le=5000)
    max_miss_increase: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)
    min_fp_reduction: float = Field(default=0.0, ge=0.0, le=1.0, allow_inf_nan=False)


class SaveFalsePositiveEvaluationDefaults(BaseModel):
    expected_revision: int = Field(ge=1)
    baseline_profile_id: str = Field(min_length=1, max_length=64)
    baseline_profile_revision: int = Field(ge=1)
    candidate_profile_id: str = Field(min_length=1, max_length=64)
    candidate_profile_revision: int = Field(ge=1)


class SaveFalsePositiveCaseModel(BaseModel):
    expected_revision: int = Field(ge=1)
    role: Literal["baseline", "candidate"]
    folder: str = Field(min_length=1, max_length=4096)
    filename: str = Field(min_length=1, max_length=256)
    folder_grant_id: str | None = Field(default=None, max_length=256)
    config: dict


class ExportFalsePositiveTrainingRequest(BaseModel):
    expected_revision: int = Field(ge=1)
    complete_images: list[str] = Field(min_length=1, max_length=5000)
    class_assignments: dict[str, str] = Field(default_factory=dict, max_length=10000)
    class_names: list[str] = Field(min_length=1)
    reviewer: str = Field(min_length=1, max_length=256)
    reason: str = Field(min_length=1, max_length=4000)
    confirmed_complete: bool


class CreateComparisonJob(BaseModel):
    folders_a: list[str] = Field(min_length=1)
    folder_grant_ids_a: list[str | None] = Field(default_factory=list)
    folders_b: list[str] = Field(min_length=1)
    folder_grant_ids_b: list[str | None] = Field(default_factory=list)
    model_id: str = Field(min_length=1, max_length=128)
    unit: Literal["whole", "object"] = "object"
    class_names: list[str] = Field(default_factory=list)
    object_policy: ComparisonObjectPolicy | None = None
    tune_only: bool = False


class CreateCoverageJob(BaseModel):
    folders: list[str] = Field(min_length=1)
    folder_grant_ids: list[str | None] = Field(default_factory=list)
    model_id: str = Field(min_length=1, max_length=128)
    unit: Literal["image", "object", "auto"] = "image"
    method: Literal["pca", "tsne", "umap", "lda", "sumap"] = "sumap"
    dimension: Literal[2, 3] = 2
    k: int = Field(default=10, ge=1)
    object_policy: ComparisonObjectPolicy | None = None
    class_names: list[str] = Field(default_factory=list)


class CreateCoverageDemoJob(BaseModel):
    model_id: str = Field(min_length=1, max_length=128)
    method: Literal["pca", "tsne", "umap", "lda", "sumap"] = "sumap"
    dimension: Literal[2, 3] = 2
    k: int = Field(default=10, ge=1)


class CreateGroupDiffJob(BaseModel):
    good_dirs: list[str] = Field(min_length=1)
    bad_dirs: list[str] = Field(min_length=1)
    good_folder_grant_ids: list[str | None] = Field(default_factory=list)
    bad_folder_grant_ids: list[str | None] = Field(default_factory=list)
    model_id: str = Field(min_length=1, max_length=128)
    n_perm: Literal[100, 200, 500] = 200
    alpha: Literal[0.01, 0.05, 0.1] = 0.05
    top_k: int = Field(default=5, ge=1, le=10)
    seed: int = Field(default=0, ge=0, le=9999)


class GroupDiffExportRequest(BaseModel):
    output_dir: str = Field(min_length=1, max_length=4096)
    output_folder_grant_id: str | None = Field(default=None, min_length=1, max_length=256)


class CoverageProjectionRequest(BaseModel):
    method: Literal["pca", "tsne", "umap", "lda", "sumap"]
    dimension: Literal[2, 3] = 2


class CoverageSparsityRequest(BaseModel):
    k: int = Field(ge=1)


class CoverageCompletenessFrequency(BaseModel):
    x: int = Field(ge=0, le=8192)
    y: int = Field(ge=0, le=8192)
    frequency: Literal["高", "中", "低", "不適用"]


class CoverageCompletenessRequest(BaseModel):
    axis_x: Literal["label", "split", "brightness", "contrast", "sharpness", "aspect"] = "label"
    axis_y: Literal["label", "split", "brightness", "contrast", "sharpness", "aspect"] = "brightness"
    bins: int = Field(default=3, ge=2, le=8)
    t_abs: int = Field(default=10, ge=1, le=1_000_000)
    d_star: float = Field(default=0.6, ge=0.0, le=1.0)
    frequencies: list[CoverageCompletenessFrequency] = Field(default_factory=list)


class CoverageCompletenessCandidateRequest(BaseModel):
    query_id: str = Field(min_length=36, max_length=36)
    folders: list[str] = Field(min_length=1)
    folder_grant_ids: list[str | None] = Field(default_factory=list)
    axis_x: Literal["label", "split", "brightness", "contrast", "sharpness", "aspect"] = "label"
    axis_y: Literal["label", "split", "brightness", "contrast", "sharpness", "aspect"] = "brightness"
    bins: int = Field(default=3, ge=2, le=8)
    x: int = Field(ge=0, le=8192)
    y: int = Field(ge=0, le=8192)


class CoverageObjectViewRequest(BaseModel):
    class_label: str | None = Field(default=None, max_length=256)
    min_short_px: int = Field(default=0, ge=0, le=4096)
    confidence_min: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence_max: float = Field(default=1.0, ge=0.0, le=1.0)
    method: Literal["pca", "tsne", "umap", "lda", "sumap"] = "pca"
    dimension: Literal[2, 3] = 2
    k: int = Field(default=10, ge=1)
    block_k: int = Field(default=8, ge=3, le=20)


class CoverageRootCauseRequest(CoverageObjectViewRequest):
    s1_consistency: float = Field(default=0.9, ge=0, le=1)


class CreateCoverageCandidateJob(BaseModel):
    folders: list[str] = Field(min_length=1)
    folder_grant_ids: list[str | None] = Field(default_factory=list)
    class_names: list[str] = Field(default_factory=list)


class CoverageCandidateViewRequest(BaseModel):
    role: Literal["pool", "reference"] = "pool"
    class_label: str | None = Field(default=None, max_length=256)
    min_short_px: int = Field(default=0, ge=0, le=4096)
    confidence_min: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence_max: float = Field(default=1.0, ge=0.0, le=1.0)
    method: Literal["pca", "tsne", "umap", "lda", "sumap"] = "pca"
    dimension: Literal[2, 3] = 2
    k: int = Field(default=10, ge=1)
    limit: int = Field(default=12, ge=1, le=60)
    block_id: int | None = Field(default=None, ge=0, lt=20)
    block_k: int = Field(default=8, ge=3, le=20)


class AddCoverageCandidateCurationRequest(BaseModel):
    indices: list[int] = Field(min_length=1)
    source: Literal["reference", "reference_class", "gap_filler", "objcov_backfill"]
    scores: dict[int, float] = Field(default_factory=dict)
    reason: str = Field(default="", max_length=2000)
    block_view_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")


class CoverageRankedCandidatesRequest(BaseModel):
    view_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    count: int = Field(ge=1)


class CoverageCandidateLabelingRequest(CoverageRankedCandidatesRequest):
    include_handled: bool = False
    new_round: bool = True
    round_id: str | None = Field(default=None, max_length=128)


class ComparisonCurationSelection(BaseModel):
    group: Literal["A", "B"]
    index: int = Field(ge=0)


class AddComparisonCurationRequest(BaseModel):
    selections: list[ComparisonCurationSelection] = Field(min_length=1)
    reason: str = Field(default="", max_length=2000)


class ProjectComparisonRequest(BaseModel):
    label: str = Field(min_length=1, max_length=256)
    method: str = "sumap"
    dimension: int = Field(default=2, ge=2, le=3)
    min_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    max_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    min_short_px: int = Field(default=0, ge=0, le=4096)


class ProjectComparisonBlocksRequest(ProjectComparisonRequest):
    dimension: Literal[3] = 3
    k: int = Field(default=12, ge=4, le=30)
    block_id: int | None = Field(default=None, ge=0, le=29)


class KMeansBlocksRequest(BaseModel):
    model_id: str = Field(min_length=1, max_length=128)
    method: Literal["pca", "tsne", "umap", "lda", "sumap"]
    k: int = Field(default=12, ge=4, le=30)
    label_filter: str | None = Field(default=None, max_length=256)
    split_filter: str | None = Field(default=None, max_length=128)
    min_short_px: int = Field(default=0, ge=0, le=4096)
    confidence_min: float = Field(default=0.0, ge=0.0, le=1.0)
    confidence_max: float = Field(default=1.0, ge=0.0, le=1.0)
    block_id: int | None = Field(default=None, ge=0, le=29)


class SimilarSearchRequest(BaseModel):
    model_id: str = Field(min_length=1, max_length=128)
    query_index: int = Field(ge=0)
    k: int = Field(default=9, ge=1)


class TextSearchRequest(BaseModel):
    model_id: str = Field(min_length=1, max_length=128)
    query: str = Field(min_length=1, max_length=512)
    k: int = Field(default=9, ge=1)


class DuplicateScanRequest(BaseModel):
    method: Literal["phash", "embedding"] = "phash"
    model_id: str | None = Field(default=None, min_length=1, max_length=128)
    max_hamming: int = Field(default=4, ge=0, le=16)
    max_distance: float = Field(default=0.05, ge=0.0, le=0.5)
    cross_split_only: bool = False
    max_pairs: int = Field(default=200, ge=1, le=200)


class DuplicateLabelingHandoffRequest(DuplicateScanRequest):
    include_handled: bool = False
    new_round: bool = True
    round_id: str | None = Field(default=None, min_length=1, max_length=128)


class AddCurationRequest(BaseModel):
    indices: list[int] = Field(min_length=1)
    source: str = Field(default="manual", min_length=1, max_length=128)
    scores: dict[int, float] = Field(default_factory=dict)
    reason: str = Field(default="", max_length=2000)


class RunCurationStatusRequest(BaseModel):
    indices: list[int] = Field(min_length=1, max_length=240)


class AddCoverageMainCurationRequest(AddCurationRequest):
    source: Literal["sparse"] = "sparse"


class AddAnomalyCurationRequest(BaseModel):
    expected_revision: int = Field(ge=1)
    indices: Annotated[list[int], Field(min_length=1)] | Literal["all_bad"]


class SetCurationReasonRequest(BaseModel):
    item_ids: list[str] = Field(min_length=1)
    reason: str = Field(min_length=1, max_length=2000)


class CurationSubsetPreviewRequest(BaseModel):
    source: str = Field(default="all", max_length=128)
    destination: str = Field(min_length=1, max_length=4096)
    destination_folder_grant_id: str | None = Field(default=None, min_length=1, max_length=256)
    mode: Literal["copy", "symlink", "manifest-only"] = "copy"
    on_exists: Literal["skip", "rename", "overwrite"] = "skip"


class CurationSubsetExportRequest(CurationSubsetPreviewRequest):
    preview_token: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")


class CurationHandoffRequest(BaseModel):
    item_ids: list[str] = Field(min_length=1)
    include_handled: bool = False


class SaveCurationJournalRequest(BaseModel):
    indices: list[int] = Field(min_length=1)
    reason: str = Field(min_length=1, max_length=2000)


class SendCurationHandoffRequest(CurationHandoffRequest):
    new_round: bool = True
    round_id: str | None = Field(default=None, min_length=1, max_length=128)


class AttachRoundMetricRequest(BaseModel):
    name: str = Field(min_length=1, max_length=128)
    value: float = Field(allow_inf_nan=False)
    source: str = Field(default="manual", min_length=1, max_length=128)
    note: str = Field(default="", max_length=2000)


class AttachEvaluationToRoundRequest(BaseModel):
    evaluation_id: str = Field(min_length=1, max_length=128)


class ApplyLabelingReadbackRequest(BaseModel):
    run_id: str = Field(min_length=1, max_length=128)


class RunRoundProbeRequest(BaseModel):
    run_id: str = Field(min_length=1, max_length=128)


@dataclass
class _Job:
    job_id: str
    request: CreateVisualizationJob
    state: str = "queued"
    phase: str = "queued"
    done: int = 0
    total: int = 0
    message: str = "Waiting to start"
    run_id: str | None = None
    error: dict | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)


@dataclass
class _ObjectPolicyAutotuneJob:
    job_id: str
    request: CreateObjectPolicyAutotuneJob
    state: str = "queued"
    phase: str = "queued"
    done: int = 0
    total: int = 0
    message: str = "Waiting to start"
    result: dict | None = None
    error: dict | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)


@dataclass
class _ClassSimilarityJob:
    job_id: str
    run_id: str
    request: CreateClassSimilarityJob
    state: str = "queued"
    done: int = 0
    total: int = 0
    result: dict | None = None
    error: dict | None = None
    prepared: object | None = None
    analysis: object | None = None
    source_hashes: dict[str, str] = field(default_factory=dict)
    evaluation: dict | None = None
    tuning_evaluation: dict | None = None
    frozen_policy: dict | None = None
    heldout_used_ids: set[str] = field(default_factory=set)
    heldout_used_groups: set[str] = field(default_factory=set)
    cancel_event: threading.Event = field(default_factory=threading.Event)


@dataclass
class _ComparisonJob:
    job_id: str
    request: CreateComparisonJob
    state: str = "queued"
    phase: str = "queued"
    done: int = 0
    total: int = 0
    message: str = "Waiting to start"
    run_id: str | None = None
    tuning_result: dict | None = None
    error: dict | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)


@dataclass
class _CoverageJob:
    job_id: str
    request: CreateCoverageJob
    state: str = "queued"
    phase: str = "queued"
    done: int = 0
    total: int = 0
    message: str = "Waiting to start"
    run_id: str | None = None
    error: dict | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)


@dataclass
class _GroupDiffJob:
    job_id: str
    request: CreateGroupDiffJob
    state: str = "queued"
    phase: str = "queued"
    done: int = 0
    total: int = 100
    message: str = "Waiting to start"
    run_id: str | None = None
    error: dict | None = None


@dataclass
class _CoverageCandidateJob:
    job_id: str
    run_id: str
    request: CreateCoverageCandidateJob
    state: str = "queued"
    phase: str = "queued"
    done: int = 0
    total: int = 0
    message: str = "Waiting to start"
    error: dict | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)


@dataclass
class _AnomalyModelJob:
    job_id: str
    request: CreateAnomalyModelJobRequest
    state: str = "queued"
    phase: str = "queued"
    done: int = 0
    total: int = 0
    message: str = "Waiting to start"
    model_id: str | None = None
    result: dict | None = None
    error: dict | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)


@dataclass
class _AnomalySelectionJob:
    job_id: str
    state: str = "queued"
    phase: str = "queued"
    done: int = 0
    total: int = 0
    message: str = "等待開始"
    result: dict | None = None
    error: dict | None = None


@dataclass
class _FewshotSampleBankJob:
    job_id: str
    request: CreateFewshotSampleBankJobRequest
    state: str = "queued"
    phase: str = "queued"
    done: int = 0
    total: int = 0
    message: str = "Waiting to start"
    result: dict | None = None
    error: dict | None = None


@dataclass
class _FewshotScanJob:
    job_id: str
    request: CreateFewshotScanJobRequest
    state: str = "queued"
    phase: str = "queued"
    done: int = 0
    total: int = 0
    message: str = "Waiting to start"
    result: dict | None = None
    error: dict | None = None


@dataclass
class _FewshotMonitorScanJob:
    job_id: str
    monitor_workspace_id: str
    state: str = "queued"
    phase: str = "queued"
    done: int = 0
    total: int = 0
    message: str = "Waiting to start"
    result: dict | None = None
    error: dict | None = None


@dataclass
class _AnomalyScoreJob:
    job_id: str
    model_id: str
    request: CreateAnomalyScoreJobRequest
    state: str = "queued"
    phase: str = "queued"
    done: int = 0
    total: int = 0
    message: str = "Waiting to start"
    run_id: str | None = None
    result: dict | None = None
    error: dict | None = None


def _job_view(
    job: (
        _Job
        | _ObjectPolicyAutotuneJob
        | _ComparisonJob
        | _CoverageJob
        | _CoverageCandidateJob
        | _GroupDiffJob
    ),
) -> dict:
    return {
        "job_id": job.job_id,
        "state": job.state,
        "phase": job.phase,
        "done": job.done,
        "total": job.total,
        "percent": (job.done / job.total * 100.0) if job.total else 0.0,
        "message": job.message,
        "run_id": getattr(job, "run_id", None),
        "result": getattr(job, "result", None),
        "error": job.error,
        "can_cancel": job.state in {"queued", "running", "cancelling"} and not isinstance(job, _GroupDiffJob),
    }


def _anomaly_job_view(job: _AnomalyModelJob) -> dict:
    return {
        "job_id": job.job_id,
        "state": job.state,
        "phase": job.phase,
        "done": job.done,
        "total": job.total,
        "percent": (job.done / job.total * 100.0) if job.total else 0.0,
        "message": job.message,
        "model_id": job.model_id,
        "result": job.result,
        "error": job.error,
        "can_cancel": False,
    }


def _fewshot_sample_bank_job_view(
    job: _FewshotSampleBankJob | _FewshotScanJob | _FewshotMonitorScanJob | _AnomalySelectionJob,
) -> dict:
    return {
        "job_id": job.job_id,
        "state": job.state,
        "phase": job.phase,
        "done": job.done,
        "total": job.total,
        "percent": (job.done / job.total * 100.0) if job.total else 0.0,
        "message": job.message,
        "result": job.result,
        "error": job.error,
        "can_cancel": False,
    }


def _anomaly_score_job_view(job: _AnomalyScoreJob) -> dict:
    return {
        "job_id": job.job_id,
        "state": job.state,
        "phase": job.phase,
        "done": job.done,
        "total": job.total,
        "percent": (job.done / job.total * 100.0) if job.total else 0.0,
        "message": job.message,
        "run_id": job.run_id,
        "result": job.result,
        "error": job.error,
        "can_cancel": False,
    }


def create_app(
    *,
    model_catalog: Callable[[], list[str]] | None = None,
    model_loader: Callable[[str], Callable] | None = None,
    text_model_loader: Callable[[str], Callable[[str], np.ndarray]] | None = None,
    object_model_loader: Callable | None = None,
    diagnostic_model_loader: Callable[[str, int, bool, str], Callable] | None = None,
    groupdiff_extractor: Callable | None = None,
    case_search_model_provider: Callable[[], tuple[dict, Callable]] | None = None,
    anomaly_model_builder: Callable | None = None,
    anomaly_scorer: Callable | None = None,
    _investigation: tuple | None = None,
) -> FastAPI:
    catalog = model_catalog or available_models
    has_custom_model_loader = model_loader is not None
    has_custom_object_model_loader = object_model_loader is not None
    loader = model_loader or load_model
    text_loader = text_model_loader or load_text_encoder
    if object_model_loader is not None:
        object_loader = object_model_loader
    elif model_loader is None:
        object_loader = load_model
    else:
        # Test and host integrations often inject a simple one-argument loader;
        # it still exercises the exact crop and aggregation code without weights.
        object_loader = lambda model_id, **_kwargs: loader(model_id)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        try:
            yield
        finally:
            manager = getattr(application.state, "detector_job_manager", None)
            if manager is not None:
                manager.close()
            if _investigation is None:
                workspaces.close()

    app = FastAPI(title="VisualLatent Local API", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.worker_instance_id = uuid.uuid4().hex
    app.state.jobs = {}
    app.state.object_policy_jobs = {}
    app.state.class_similarity_jobs = {}
    app.state.runs = {}
    app.state.current_run_id = None
    app.state.diagnostic_references = {}
    app.state.diagnostic_heads = {}
    app.state.raw_embeddings = {}
    app.state.similar_indexes = {}
    app.state.similar_index_lock = threading.RLock()
    app.state.ranking_scores = {}
    app.state.label_quality_results = {}
    app.state.label_quality_full_candidates = {}
    app.state.cleanlab_review_store = None
    app.state.cleanlab_batch_previews = {}
    app.state.visualize_calibration_lock = threading.Lock()
    visualize_setup = VisualizeSetupStore()
    app.state.visualize_health_radii = {}
    app.state.text_encoders = {}
    app.state.text_vectors = {}
    app.state.block_cache = {}
    app.state.comparison_jobs = {}
    app.state.comparison_tuning_cache = {}
    app.state.comparison_tuning_lock = threading.Lock()
    app.state.comparison_runs = {}
    app.state.comparison_projections = {}
    app.state.comparison_block_layouts = {}
    app.state.coverage_jobs = {}
    app.state.coverage_runs = {}
    app.state.coverage_embeddings = {}
    app.state.coverage_sparsity = {}
    app.state.coverage_image_stats = {}
    app.state.coverage_completeness_candidates = {}
    app.state.coverage_candidate_jobs = {}
    app.state.coverage_candidates = {}
    app.state.groupdiff_jobs = {}
    app.state.groupdiff_runs = {}
    app.state.anomaly_jobs = {}
    app.state.anomaly_score_jobs = {}
    app.state.anomaly_selection_jobs = {}
    app.state.anomaly_batches = {}
    app.state.anomaly_monitor_workspaces = {}
    app.state.fewshot_sample_bank_jobs = {}
    app.state.fewshot_scan_jobs = {}
    app.state.fewshot_monitor_scan_jobs = {}
    app.state.fewshot_scans = {}
    app.state.fewshot_monitor_workspaces = {}
    app.state.fewshot_lock = threading.RLock()
    app.state.anomaly_runs = {}
    app.state.anomaly_review_marks = {}
    app.state.anomaly_method_slots = {}
    app.state.anomaly_method_metadata = None
    app.state.current_anomaly_run_id = None
    app.state.anomaly_models = {}
    app.state.current_anomaly_model_id = None
    app.state.anomaly_model_builder = anomaly_model_builder
    app.state.anomaly_scorer = anomaly_scorer
    app.state.curation_store = CurationStore()
    # Streamlit keeps this cart only for the current session. The event log is
    # durable for exports during this worker lifetime, but must not be replayed
    # when a new worker starts.
    if _investigation is None:
        app.state.curation_store.clear()
    app.state.curation_mode_snapshots = {}
    from react_investigation_workspace import InvestigationWorkspaces, InvestigationWorkspaceDispatch, investigation_workspace_router
    app.state.fp_case_store = FalsePositiveCaseStore(_investigation[1] if _investigation else None)
    workspaces = _investigation[0] if _investigation else InvestigationWorkspaces(app.state.fp_case_store.root)
    app.state.reference_dataset_registry = ReferenceDatasetRegistry(app.state.fp_case_store)
    app.include_router(reference_dataset_router(app.state.reference_dataset_registry))
    app.include_router(reference_evaluation_router(app.state.reference_dataset_registry))
    app.state.external_model_registry = ExternalModelRegistry(app.state.fp_case_store.root)
    app.state.case_search_model_provider = case_search_model_provider
    app.state.fp_case_lock = threading.RLock()
    app.include_router(investigation_workspace_router(workspaces, app.state.fp_case_store, app.state.fp_case_lock))
    if _investigation is None:
        app.add_middleware(
            InvestigationWorkspaceDispatch,
            workspaces=workspaces,
            factory=lambda root: create_app(case_search_model_provider=case_search_model_provider, _investigation=(workspaces, root)),
        )
    from react_investigation_reply import reply_router
    app.include_router(reply_router(app))
    app.include_router(reference_dataset_intake_router(app.state.reference_dataset_registry, app.state.fp_case_lock))
    app.include_router(case_region_revision_router(app.state.fp_case_store, app.state.fp_case_lock))
    app.state.lock = threading.RLock()
    app.state.evaluation_runs = {}

    def remember_anomaly_model(model_id: str, bundle: dict) -> None:
        """Keep a small, explicit model cache so another browser tab cannot
        silently redirect a scoring request to whichever model was loaded last."""
        app.state.anomaly_models.pop(model_id, None)
        app.state.anomaly_models[model_id] = bundle
        while len(app.state.anomaly_models) > 3:
            evicted_id = next(iter(app.state.anomaly_models))
            app.state.anomaly_models.pop(evicted_id, None)
            for run_id, run in list(app.state.anomaly_runs.items()):
                if run.get("model_bundle_id") == evicted_id:
                    app.state.anomaly_runs.pop(run_id, None)

    def has_active_job() -> bool:
        jobs = (
            list(app.state.jobs.values())
            + list(app.state.object_policy_jobs.values())
            + list(app.state.class_similarity_jobs.values())
            + list(app.state.cleanlab_model_jobs.values())
            + list(app.state.comparison_jobs.values())
            + list(app.state.coverage_jobs.values())
            + list(app.state.groupdiff_jobs.values())
            + list(app.state.coverage_candidate_jobs.values())
            + list(app.state.anomaly_jobs.values())
            + list(app.state.anomaly_score_jobs.values())
            + list(app.state.anomaly_selection_jobs.values())
            + list(app.state.fewshot_sample_bank_jobs.values())
            + list(app.state.fewshot_scan_jobs.values())
            + list(app.state.fewshot_monitor_scan_jobs.values())
        )
        return any(job.state in {"queued", "running", "cancelling"} for job in jobs)

    @app.exception_handler(HTTPException)
    async def http_error(_request: Request, exc: HTTPException) -> JSONResponse:
        if isinstance(exc.detail, dict) and {"code", "message", "request_id"} <= exc.detail.keys():
            payload = exc.detail
        else:
            code = {404: "NOT_FOUND", 409: "STATE_CONFLICT", 422: "INVALID_REQUEST"}.get(
                exc.status_code, "LOCAL_API_ERROR"
            )
            payload = {
                "code": code,
                "message": str(exc.detail) if isinstance(exc.detail, str) else "The request could not be completed.",
                "request_id": uuid.uuid4().hex,
            }
        return JSONResponse(status_code=exc.status_code, content=payload, headers=exc.headers)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_request: Request, _exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(status_code=422, content={
            "code": "INVALID_REQUEST",
            "message": "The request does not match the local API contract.",
            "request_id": uuid.uuid4().hex,
        })

    @app.get("/api/v1/health")
    def health() -> dict:
        try:
            models_available = len(catalog())
            model_catalog_ready = True
        except Exception:  # a broken model directory must not leak a traceback
            models_available = 0
            model_catalog_ready = False
        result = {
            "ok": True,
            "api_version": API_VERSION,
            "worker_instance_id": app.state.worker_instance_id,
            "model_catalog_ready": model_catalog_ready,
            "models_available": models_available,
        }
        release_commit = os.environ.get("LV_RELEASE_COMMIT", "").strip()
        if re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", release_commit):
            result["release_commit"] = release_commit
        return result

    @app.get("/api/v1/visualize/setup")
    def get_visualize_setup() -> dict:
        app_id = os.environ.get("NATIVEAPP_APP_ID", "").strip()
        return {"managed": bool(app_id), "setup": visualize_setup.read(app_id, _resolve_nativeapp_folder_grant)}

    @app.put("/api/v1/visualize/setup")
    def save_visualize_setup(setup: VisualizeSetup) -> dict:
        try:
            visualize_setup.write(setup, managed=bool(os.environ.get("NATIVEAPP_APP_ID", "").strip()))
        except OSError as exc:
            raise HTTPException(status_code=500, detail="Could not save the Visualize setup.") from exc
        return {"saved": True}

    def get_fp_case(case_id: str) -> dict:
        try:
            return app.state.fp_case_store.load(case_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="找不到誤逮案件") from exc

    def check_fp_revision(case: dict, expected_revision: int) -> None:
        if case["revision"] != expected_revision:
            raise HTTPException(status_code=409, detail={
                "code": "CASE_REVISION_CONFLICT",
                "message": "案件已在另一個視窗更新，請重新載入後再儲存。",
                "request_id": uuid.uuid4().hex,
            })

    def save_fp_case(case: dict) -> dict:
        try:
            return public_case(app.state.fp_case_store.save(case))
        except ValueError as exc:
            if "另一個視窗更新" in str(exc):
                raise HTTPException(status_code=409, detail={
                    "code": "CASE_REVISION_CONFLICT",
                    "message": str(exc),
                    "request_id": uuid.uuid4().hex,
                }) from exc
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    def decode_fp_image(source_base64: str) -> bytes:
        try:
            return base64.b64decode(source_base64, validate=True)
        except Exception as exc:
            raise HTTPException(status_code=422, detail="影像內容不是有效的 Base64") from exc

    def read_fp_image(request: FalsePositiveSourceInput) -> tuple[bytes, str]:
        if request.source_base64 is not None:
            if not request.source_name or request.local_image_path is not None or request.source_folder is not None or request.source_folder_grant_id is not None:
                raise ValueError("上傳來源須包含檔名與圖片內容，並且只能選擇一種來源。")
            return decode_fp_image(request.source_base64), request.source_name
        if not request.local_image_path or request.source_name is not None:
            raise ValueError("請上傳圖片，或填寫本機圖片路徑。")

        local_path = request.local_image_path.strip()
        if os.environ.get("NATIVEAPP_APP_ID", "").strip():
            if not request.source_folder or not request.source_folder_grant_id:
                raise _folder_permission_error(403, "FOLDER_GRANT_REQUIRED", "請先在 NativeApp 選擇包含影像的資料夾。")
            if not local_path or local_path in {".", ".."} or "/" in local_path or "\\" in local_path:
                raise ValueError("請填寫所選資料夾內的圖片檔名。")
            root = _resolve_nativeapp_folder_list([request.source_folder], [request.source_folder_grant_id])[0]
            path = Path(root) / local_path
        else:
            if request.source_folder or request.source_folder_grant_id:
                raise ValueError("本機瀏覽器請直接填寫完整的圖片路徑。")
            path = Path(local_path).expanduser()
            if not path.is_absolute():
                raise ValueError("請填寫完整的本機圖片路徑。")

        try:
            # A selected NativeApp folder authorizes regular files directly inside it.
            if request.source_folder and path.is_symlink():
                raise ValueError("請選擇資料夾內的實際圖片檔案。")
            flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NONBLOCK", 0)
            if request.source_folder:
                flags |= getattr(os, "O_NOFOLLOW", 0)
            with os.fdopen(os.open(path, flags), "rb") as source:
                if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
                    raise ValueError("本機圖片路徑須指向一般檔案。")
                data = source.read(MAX_CASE_IMAGE_BYTES + 1)
        except (OSError, RuntimeError) as exc:
            raise ValueError("無法讀取本機圖片，請確認路徑與讀取權限。") from exc
        return data, path.name

    @app.get("/api/v1/fp-cases")
    def list_fp_cases() -> dict:
        with app.state.fp_case_lock:
            cases = app.state.fp_case_store.list()
        rows = [public_case(model_trial.case_with_legacy_runs(case)) for case in cases]
        return {"items": rows, "total": len(rows)}

    @app.post("/api/v1/fp-cases/source-matches")
    def matching_fp_sources(request: FalsePositiveSourceInput) -> dict:
        try:
            image, _ = read_fp_image(request)
            digest = hashlib.sha256(image).hexdigest()
            with app.state.fp_case_lock:
                cases = app.state.fp_case_store.list()
            return {"items": [{"id": case["id"], "title": case["title"]} for case in cases
                              if any(source.get("sha256") == digest for source in case.get("sources", []))]}
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/v1/fp-cases", status_code=201)
    def create_fp_case(request: CreateFalsePositiveCaseRequest) -> dict:
        try:
            image, name = read_fp_image(request)
            source = app.state.fp_case_store.ingest(image, name, request.source_kind)
            with app.state.fp_case_lock:
                case = app.state.fp_case_store.create(
                    source,
                    title=request.title,
                    description=request.description,
                    model_id=request.external_model_id,
                    threshold=request.threshold,
                    raw_output=request.raw_output,
                )
            return public_case(case)
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/v1/fp-cases/{case_id}")
    def get_fp_case_route(case_id: str) -> dict:
        with app.state.fp_case_lock:
            return public_case(model_trial.case_with_legacy_runs(get_fp_case(case_id)))

    @app.get("/api/v1/fp-cases/{case_id}/effort")
    def compare_fp_effort(case_id: str) -> dict:
        from explanation_validation import compare_effort
        with app.state.fp_case_lock:
            return compare_effort(get_fp_case(case_id)["effort_measurements"])

    @app.post("/api/v1/fp-cases/{case_id}/effort")
    def record_fp_effort(case_id: str, request: RecordFalsePositiveEffortRequest) -> dict:
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            check_fp_revision(case, request.expected_revision)
            app.state.fp_case_store.record_effort(case, request.minutes, request.mode, request.note.strip())
            return save_fp_case(case)

    @app.post("/api/v1/fp-cases/{case_id}/effort/measurements")
    def record_fp_effort_measurement(case_id: str, request: FalsePositiveEffortMeasurementRequest) -> dict:
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            check_fp_revision(case, request.expected_revision)
            app.state.fp_case_store.record_effort_measurement(case, request.model_dump(exclude={"expected_revision"}))
            return save_fp_case(case)

    @app.patch("/api/v1/fp-cases/{case_id}/effort/measurements/{index}")
    def correct_fp_effort_measurement(case_id: str, index: int, request: FalsePositiveEffortCorrectionRequest) -> dict:
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            check_fp_revision(case, request.expected_revision)
            try:
                app.state.fp_case_store.correct_effort_measurement(case, index, request.withdrawn, request.reason)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            return save_fp_case(case)

    @app.patch("/api/v1/fp-cases/{case_id}/reported-context")
    def update_fp_report_context(case_id: str, request: UpdateFalsePositiveReportContextRequest) -> dict:
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            check_fp_revision(case, request.expected_revision)
            external = {"model_id": request.external_model_id.strip(), "threshold": request.threshold,
                        "raw_output": request.raw_output}
            if case["description"] == request.description and all(case["external"].get(key) == value for key, value in external.items()):
                return public_case(case)
            case["description"] = request.description
            case["external"].update(external, replay_status="not_replayed")
            case["evidence"].append({
                "id": "e_" + uuid.uuid4().hex[:12], "role": "reported_output", "at": fp_case_utc_now(),
                "text": "更新報案資訊（尚未重播）", "description": request.description, **external,
            })
            return save_fp_case(case)

    @app.get("/api/v1/fp-cases/{case_id}/sources/{source_id}/image")
    def get_fp_case_source_image(case_id: str, source_id: str) -> Response:
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            source = next((row for row in case["sources"] if row["id"] == source_id), None)
            if source is None:
                raise HTTPException(status_code=404, detail="找不到案件影像來源")
            try:
                path = app.state.fp_case_store.image_path(source)
                content = path.read_bytes()
            except ValueError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except OSError as exc:
                raise HTTPException(status_code=409, detail="案件影像無法讀取，請補回原始檔案。") from exc
        media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        return Response(content=content, media_type=media_type, headers={
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
        })

    @app.post("/api/v1/fp-cases/{case_id}/sources", status_code=201)
    def add_fp_case_source(case_id: str, request: AddFalsePositiveSourceRequest) -> dict:
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            check_fp_revision(case, request.expected_revision)
            try:
                image, name = read_fp_image(request)
                source = app.state.fp_case_store.ingest(image, name, request.source_kind)
                app.state.fp_case_store.add_source(case, source)
            except HTTPException:
                raise
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            return save_fp_case(case)

    @app.post("/api/v1/fp-cases/{case_id}/sources/{source_id}/restore")
    def restore_fp_case_source(case_id: str, source_id: str, request: RestoreFalsePositiveSourceRequest) -> dict:
        data = decode_fp_image(request.source_base64)
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            check_fp_revision(case, request.expected_revision)
            source = next((row for row in case["sources"] if row["id"] == source_id), None)
            if source is None:
                raise HTTPException(status_code=404, detail="找不到案件影像來源")
            sha = hashlib.sha256(data).hexdigest()
            name = source.get("asset", "")
            if sha != source["sha256"]:
                raise HTTPException(status_code=422, detail="補回影像與案件的原始 SHA-256 不符。請選擇同一份檔案。")
            if not re.fullmatch(re.escape(sha) + r"\.(png|jpg|jpeg|bmp|tif|tiff|webp)", name):
                raise HTTPException(status_code=409, detail="案件影像位置無法驗證。")
            folder = app.state.fp_case_store.assets
            destination = folder / name
            try:
                if destination.is_symlink() or not destination.is_file() or hashlib.sha256(destination.read_bytes()).hexdigest() != sha:
                    file_descriptor, temporary_name = tempfile.mkstemp(dir=folder)
                    temporary = Path(temporary_name)
                    try:
                        with os.fdopen(file_descriptor, "wb") as stream:
                            stream.write(data)
                            stream.flush()
                            os.fsync(stream.fileno())
                        os.replace(temporary, destination)
                    finally:
                        temporary.unlink(missing_ok=True)
            except OSError as exc:
                raise HTTPException(status_code=409, detail="無法修復已保存的案件影像。") from exc
            return {"source_id": source_id, "sha256": sha}

    @app.post("/api/v1/fp-cases/{case_id}/regions", status_code=201)
    def add_fp_case_region(case_id: str, request: AddFalsePositiveRegionRequest) -> dict:
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            check_fp_revision(case, request.expected_revision)
            try:
                item = app.state.fp_case_store.add_region(
                    case, request.source_id, request.roi, request.label, request.score, request.prediction_id,
                )
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            saved = save_fp_case(case)
            return {"case": saved, "item_id": item["id"]}

    @app.post("/api/v1/fp-cases/{case_id}/predictions/yolo", status_code=201)
    def import_fp_case_yolo(case_id: str, request: ImportFalsePositivePredictionsRequest) -> dict:
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            check_fp_revision(case, request.expected_revision)
            try:
                count = app.state.fp_case_store.import_yolo(case, request.source_id, request.content)
                case["evidence"].append({
                    "id": "e_" + uuid.uuid4().hex[:12],
                    "role": "prediction_file",
                    "text": "匯入外部 YOLO 預測",
                    "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "source_id": request.source_id,
                    "filename": Path(request.filename.replace("\\", "/")).name[:240],
                    "sha256": hashlib.sha256(request.content.encode("utf-8")).hexdigest(),
                    "region_count": count,
                })
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            return {"case": save_fp_case(case), "imported": count}

    @app.patch("/api/v1/fp-cases/{case_id}/regions/{item_id}/review")
    def review_fp_case_region(
        case_id: str,
        item_id: str,
        request: ReviewFalsePositiveRegionRequest,
    ) -> dict:
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            check_fp_revision(case, request.expected_revision)
            try:
                app.state.fp_case_store.review_region(
                    case, item_id, request.verdict, request.reviewer, request.reason,
                )
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            return save_fp_case(case)

    def comparison_folders(request):
        folders = {}
        for category in ("normal", "defect"):
            folder_key = f"{category}_folder"
            value = getattr(request, folder_key).strip()
            grant_id = getattr(request, f"{folder_key}_grant_id")
            if not value and grant_id:
                raise _folder_permission_error(403, "FOLDER_GRANT_MISMATCH", "請重新選擇對照資料夾。")
            folders[folder_key] = _resolve_nativeapp_folder_list([value], [grant_id])[0] if value else ""
        return folders

    def legacy_comparison_folders(payload, incoming):
        from types import SimpleNamespace

        values = {}
        managed = bool(os.environ.get("NATIVEAPP_APP_ID", "").strip())
        for category in ("normal", "defect"):
            key = f"{category}_folder"
            old = payload.get(key, "")
            if old and managed:
                if not incoming.get(key) or not incoming.get(f"{key}_grant_id"):
                    raise ValueError(f"請重新選擇{category}對照資料夾。")
                values[key] = incoming[key]
                values[f"{key}_grant_id"] = incoming[f"{key}_grant_id"]
            else:
                values[key] = old
                values[f"{key}_grant_id"] = None
        resolved = comparison_folders(SimpleNamespace(**values))
        for category in ("normal", "defect"):
            key = f"{category}_folder"
            if payload.get(key) and Path(resolved[key]).resolve() != Path(payload[key]).expanduser().resolve():
                raise ValueError("選取的對照資料夾與舊工作來源不同，請選擇原資料夾。")
        return resolved

    app.state.legacy_comparison_folders = legacy_comparison_folders
    app.state.legacy_prepare_evaluation = lambda case_id, body: case_evaluation.prepare_case_evaluation(
        app.state.fp_case_store, app.state.external_model_registry, app.state.reference_dataset_registry,
        case_id, RunFalsePositiveEvaluationRequest.model_validate(body),
    )

    def case_comparison_job_view(job):
        response = {key: job[key] for key in ("id", "state", "progress", "stage")}
        response["item_id"] = job["payload"]["item_id"]
        response["required_folders"] = [
            category for category in ("normal", "defect") if job["payload"]["settings"][f"{category}_folder"]
        ]
        if job.get("error") or job["state"] == "failed":
            response["error"] = ("工作已中斷，請重試搜尋。" if job["state"] == "interrupted"
                                 else "搜尋未完成，請檢查本機模型、來源資料或區域後重試。")
        if job["publication"]["state"] == "published":
            response["search_id"] = job["publication"]["evidence_id"]
        return response

    def get_case_comparison_job(case_id, job_id):
        store = detector_manager().store
        try:
            job = store.get(job_id)
        except ValueError:
            job = {}
        if job.get("task") != case_comparison.TASK or job["context"].get("case_id") != case_id:
            raise HTTPException(status_code=404, detail="找不到此案件的對照搜尋工作。")
        return store, job

    @app.post("/api/v1/fp-cases/{case_id}/searches", status_code=201)
    def search_fp_case(case_id: str, request: CreateFalsePositiveSearchRequest, response: Response) -> dict:
        store = app.state.fp_case_store
        with app.state.fp_case_lock:
            current = get_fp_case(case_id)
            check_fp_revision(current, request.expected_revision)
            case_snapshot = copy.deepcopy(current)
        folders = comparison_folders(request)
        dataset_ids = {category: value for category, value in (
            ("normal", request.normal_dataset_id), ("defect", request.defect_dataset_id),
        ) if value}
        settings = {
            **folders, **request.model_dump(include={"candidate_scope", "limit", "top_k", "include_history"}),
        }
        try:
            target = case_comparison.comparison_target(
                store, case_snapshot, request.item_id, request.attribution_evidence_id,
            )
            datasets = case_comparison.load_datasets(app.state.reference_dataset_registry, dataset_ids)
            if not any(folders.values()) and not datasets and not request.include_history:
                raise ValueError("請提供對照資料集或資料夾，或啟用已覆核歷史案件。")
            provider = app.state.case_search_model_provider
            if request.background and provider is None:
                payload = {"case_id": case_id, "item_id": request.item_id, "target": target,
                           "case_revision": request.expected_revision, "attribution_evidence_id": request.attribution_evidence_id,
                           "settings": settings, "datasets": dataset_ids}
                compute_key = hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()
                manager = detector_manager()
                job = manager.submit(case_comparison.TASK, payload, compute_key, context={"case_id": case_id})
                response.status_code = 202
                return {"job": case_comparison_job_view(job)}
            recipe, embed_fn = provider() if provider else (None, None)
            result = run_fp_case_search(
                case_snapshot, request.item_id, store, **settings, datasets=datasets, embed_fn=embed_fn, recipe=recipe,
            )
            detector_heatmap_region.record_heatmap_search(case_snapshot, result, target["attribution"])
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:  # local weights/backend failures must not leak paths or traces
            logger.exception("LV false-positive case retrieval failed")
            raise HTTPException(
                status_code=503,
                detail="本機 DINOv2 外觀搜尋失敗；案件原有內容未變更。",
            ) from exc
        with app.state.fp_case_lock:
            latest = get_fp_case(case_id)
            check_fp_revision(latest, request.expected_revision)
            saved = save_fp_case(case_snapshot)
        return {"case": saved, "search_id": result["id"]}

    comparison_job_path = "/api/v1/fp-cases/{case_id}/comparison-jobs"

    @app.get(comparison_job_path)
    def list_fp_case_comparison_jobs(case_id: str) -> dict:
        get_fp_case(case_id)
        store = detector_manager().store
        return {"items": [case_comparison_job_view(job) for job in store.list(case_id=case_id)
                          if job["task"] == case_comparison.TASK]}

    @app.get(comparison_job_path + "/{job_id}")
    def get_fp_case_comparison_job(case_id: str, job_id: str) -> dict:
        _, job = get_case_comparison_job(case_id, job_id)
        return case_comparison_job_view(job)

    @app.post(comparison_job_path + "/{job_id}/cancel")
    def cancel_fp_case_comparison_job(case_id: str, job_id: str) -> dict:
        store, _ = get_case_comparison_job(case_id, job_id)
        return case_comparison_job_view(store.cancel(job_id))

    @app.post(comparison_job_path + "/{job_id}/retry", status_code=202)
    def retry_fp_case_comparison_job(case_id: str, job_id: str, request: RetryFalsePositiveSearchRequest) -> dict:
        store, job = get_case_comparison_job(case_id, job_id)
        payload = job["payload"]
        try:
            case_comparison.validate_target(app.state.fp_case_store, get_fp_case(case_id), payload)
            if os.environ.get("NATIVEAPP_APP_ID", "").strip():
                if any(payload["settings"][key] != value for key, value in comparison_folders(request).items()):
                    raise ValueError("請重新選取這筆工作使用的原對照資料夾。若要更換來源，請開始新搜尋。")
            return case_comparison_job_view(store.retry(job_id))
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post(comparison_job_path + "/{job_id}/result")
    def publish_fp_case_comparison_job(case_id: str, job_id: str) -> dict:
        store, job = get_case_comparison_job(case_id, job_id)
        if job["state"] != "succeeded":
            raise HTTPException(status_code=409, detail="對照搜尋仍未完成。")
        try:
            result = store.result(job_id)
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=409, detail="已完成的對照結果缺失，請重新搜尋。") from exc
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            if any(row["id"] == result["id"] for row in case["searches"]):
                saved = public_case(case)
            else:
                try:
                    payload = job["payload"]
                    case_comparison.validate_target(app.state.fp_case_store, case, payload)
                    if (result["query_item_id"], result["query_sha256"], result["query_roi"]) != (
                        payload["item_id"], payload["target"]["source_sha256"], payload["target"]["roi"],
                    ):
                        raise ValueError("已完成的對照結果與原區域不符，請重新搜尋。")
                    record_fp_case_search(case, result)
                    detector_heatmap_region.record_heatmap_search(case, result, payload["target"]["attribution"])
                except ValueError as exc:
                    raise HTTPException(status_code=409, detail=str(exc)) from exc
                saved = save_fp_case(case)
        store.mark_published(job_id, case_id=case_id, evidence_id=result["id"])
        return {"case": saved, "search_id": result["id"]}

    def fp_case_search_row(case: dict, search_id: str, result_id: str, category: str | None = None) -> dict:
        result = next((row for row in case.get("searches", []) if row["id"] == search_id), None)
        if result is None:
            raise HTTPException(status_code=404, detail="找不到案件搜尋紀錄")
        for group_name, rows in result.get("groups", {}).items():
            if category is not None and group_name != category:
                continue
            for row in rows:
                if row["id"] == result_id:
                    return row
        raise HTTPException(status_code=404, detail="找不到對照項目")

    @app.get("/api/v1/fp-cases/{case_id}/searches/{search_id}/results/{result_id}/image")
    def get_fp_case_search_image(case_id: str, search_id: str, result_id: str) -> Response:
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            row = fp_case_search_row(case, search_id, result_id)
            source = row.get("source")
            if not isinstance(source, dict):
                raise HTTPException(status_code=404, detail="對照影像副本不存在")
            try:
                path = app.state.fp_case_store.image_path(source)
                content = path.read_bytes()
            except ValueError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
        media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        return Response(content=content, media_type=media_type, headers={
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
        })

    @app.post("/api/v1/fp-cases/{case_id}/searches/{search_id}/results/{result_id}/candidate", status_code=201)
    def add_fp_case_search_candidate(
        case_id: str,
        search_id: str,
        result_id: str,
        request: AddFalsePositiveSearchCandidateRequest,
    ) -> dict:
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            check_fp_revision(case, request.expected_revision)
            fp_case_search_row(case, search_id, result_id, request.category)
            try:
                added = add_fp_search_candidate(case, search_id, result_id, request.category)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            saved = save_fp_case(case) if added else public_case(case)
            return {"case": saved, "added": added}

    @app.put("/api/v1/fp-cases/{case_id}/claims")
    def save_fp_case_claim_route(case_id: str, request: UpsertFalsePositiveClaimRequest) -> dict:
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            check_fp_revision(case, request.expected_revision)
            try:
                claim = upsert_fp_case_claim(
                    case,
                    request.kind,
                    request.text,
                    request.evidence_ids,
                    request.claim_id,
                )
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            return {"case": save_fp_case(case), "claim_id": claim["id"]}

    @app.patch("/api/v1/fp-cases/{case_id}/reply-status")
    def update_fp_case_reply_status(case_id: str, request: SetFalsePositiveReplyStatusRequest) -> dict:
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            check_fp_revision(case, request.expected_revision)
            try:
                changed = set_fp_case_reply_status(case, request.status)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            saved = save_fp_case(case) if changed else public_case(case)
            return {"case": saved, "changed": changed}

    @app.get("/api/v1/fp-cases/{case_id}/report.md")
    def download_fp_case_markdown(case_id: str) -> Response:
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            content = fp_case_report_markdown(case).encode("utf-8")
        return Response(content, media_type="text/markdown; charset=utf-8", headers={
            "Content-Disposition": f'attachment; filename="{case_id}.md"',
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
        })

    @app.get("/api/v1/fp-cases/{case_id}/report.json")
    def download_fp_case_json(case_id: str) -> Response:
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            content = fp_case_report_json(case).encode("utf-8")
        return Response(content, media_type="application/json", headers={
            "Content-Disposition": f'attachment; filename="{case_id}.json"',
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
        })

    @app.patch("/api/v1/fp-cases/{case_id}/candidates/{candidate_id}/review")
    def review_fp_case_candidate_route(
        case_id: str,
        candidate_id: str,
        request: ReviewFalsePositiveCandidateRequest,
    ) -> dict:
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            check_fp_revision(case, request.expected_revision)
            try:
                review_fp_case_candidate(case, candidate_id, request.verdict, request.reviewer, request.reason)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            return save_fp_case(case)

    @app.get("/api/v1/fp-cases/{case_id}/candidates/{candidate_id}/image")
    def get_fp_case_candidate_image(case_id: str, candidate_id: str) -> Response:
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            candidate = next((row for row in case.get("candidates", []) if row.get("id") == candidate_id), None)
            if candidate is None:
                raise HTTPException(status_code=404, detail="找不到覆核候選")
            try:
                path = app.state.fp_case_store.image_path(candidate["source"])
                content = path.read_bytes()
            except ValueError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
        media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        return Response(content, media_type=media_type, headers={
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
        })

    @app.post("/api/v1/fp-cases/{case_id}/batches", status_code=201)
    def prepare_fp_case_review_batch_route(case_id: str, request: PrepareFalsePositiveReviewBatchRequest) -> dict:
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            check_fp_revision(case, request.expected_revision)
            try:
                batch = prepare_fp_case_review_batch(case)
                round_id = link_fp_case_review_round(case, batch["id"])
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            saved = save_fp_case(case)
            return {
                "case": saved,
                "batch_id": batch["id"],
                "round_id": round_id,
                "counts": fp_case_review_counts(saved["candidates"]),
            }

    @app.get("/api/v1/fp-cases/{case_id}/batches/{batch_id}/manifest")
    def download_fp_case_review_manifest(case_id: str, batch_id: str) -> Response:
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            try:
                manifest = fp_case_review_manifest(case, batch_id)
            except ValueError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            content = json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")
        return Response(content, media_type="application/json", headers={
            "Content-Disposition": f'attachment; filename="{batch_id}.json"',
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
        })

    @app.get("/api/v1/fp-cases/{case_id}/batches/{batch_id}/archive.zip")
    def download_fp_case_review_zip(case_id: str, batch_id: str) -> Response:
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            try:
                manifest = fp_case_review_manifest(case, batch_id)
                content = fp_case_review_zip(app.state.fp_case_store, case, manifest)
            except ValueError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
        return Response(content, media_type="application/zip", headers={
            "Content-Disposition": f'attachment; filename="{batch_id}.zip"',
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
        })

    @app.post("/api/v1/fp-cases/{case_id}/batches/{batch_id}/return")
    def read_fp_case_review_return(
        case_id: str,
        batch_id: str,
        request: ReturnFalsePositiveReviewBatchRequest,
    ) -> dict:
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            check_fp_revision(case, request.expected_revision)
            try:
                staged, applied = apply_fp_case_review_return(case, batch_id, request.manifest)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            return {"case": save_fp_case(staged), "applied": applied,
                    "counts": fp_case_review_counts(staged["candidates"]), "training_ready_images": 0}

    async def stage_external_model_asset(filename: str, request: Request, staging_dir: Path, publish: Callable[[Path], dict]) -> dict:
        format_name = "PyTorch" if filename.lower().endswith(".pt") else "ONNX"
        size_message = f"{format_name} 檔案超過 1 GiB 匯入上限"
        content_length = request.headers.get("content-length")
        if content_length:
            try:
                if int(content_length) > MAX_MODEL_BYTES:
                    raise HTTPException(status_code=413, detail=size_message)
            except ValueError as exc:
                if isinstance(exc, HTTPException):
                    raise
                raise HTTPException(status_code=400, detail="Content-Length 格式無效") from exc
        staged = None
        try:
            fd, staged_name = tempfile.mkstemp(prefix=".upload-", suffix=".tmp", dir=staging_dir)
            staged = Path(staged_name)
            total = 0
            with os.fdopen(fd, "wb") as stream:
                async for chunk in request.stream():
                    total += len(chunk)
                    if total > MAX_MODEL_BYTES:
                        raise HTTPException(status_code=413, detail=size_message)
                    stream.write(chunk)
                stream.flush()
                os.fsync(stream.fileno())
            return publish(staged)
        except HTTPException:
            raise
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        finally:
            if staged is not None:
                staged.unlink(missing_ok=True)

    @app.post("/api/v1/external-model-assets", status_code=201)
    async def upload_external_model_asset(filename: str, request: Request) -> dict:
        """Store uploaded bytes by content hash, without inspecting checkpoints."""
        registry = app.state.external_model_registry
        asset = await stage_external_model_asset(filename, request, registry.assets, lambda staged: registry.ingest_file(staged, filename))
        return {key: asset[key] for key in ("sha256", "name", "format", "size", "created_at")}

    @app.post("/api/v1/external-model-assets/from-folder", status_code=201)
    def import_external_model_from_folder(request: ImportExternalModelPathRequest) -> dict:
        import shutil
        import tempfile

        if Path(request.filename).name != request.filename or request.filename in {".", ".."}:
            raise HTTPException(status_code=422, detail="請輸入所選資料夾中的模型檔名。")
        folder = Path(_resolve_nativeapp_folder_list([request.folder], [request.folder_grant_id])[0]).resolve(strict=True)
        source = folder / request.filename
        registry = app.state.external_model_registry
        try:
            if source.is_symlink() or not source.is_file():
                raise ValueError("找不到所選資料夾中的模型檔案。")
            before = source.stat()
            if not 0 < before.st_size <= MAX_MODEL_BYTES:
                raise ValueError("模型檔案大小超出支援範圍。")
            fd, name = tempfile.mkstemp(prefix=".import-", suffix=".tmp", dir=registry.assets)
            try:
                with os.fdopen(fd, "wb") as target, source.open("rb") as model:
                    shutil.copyfileobj(model, target, length=1024 * 1024)
                after = source.stat()
                if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
                    raise ValueError("匯入期間模型檔案已變更，請重試。")
                asset = registry.ingest_file(name, request.filename)
            finally:
                Path(name).unlink(missing_ok=True)
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {key: asset[key] for key in ("sha256", "name", "format", "size", "created_at")}

    @app.post("/api/v1/external-model-assets/{sha256}/inspect-onnx")
    def inspect_external_onnx(sha256: str, profile_id: str | None = None, revision: int | None = None) -> dict:
        from fp_external_runtime import _session

        registry = app.state.external_model_registry
        try:
            profile = registry.get(profile_id, revision) if profile_id else None
            asset = profile["asset"] if profile else registry.asset(sha256)
            if asset["sha256"] != sha256:
                raise ValueError("模型版本與所選權重不符。")
            if asset["format"] != "onnx":
                raise ValueError("請選擇 ONNX 模型。")
            model_path = registry.runtime_config(profile_id, revision)["model_path"] if profile_id else registry.asset_path(sha256)
            session, _, version = _session(str(model_path), sha256)
            def ports(values):
                return [{"name": value.name, "shape": value.shape, "type": value.type} for value in values]
            return {"sha256": sha256, "runtime_version": version,
                    "inputs": ports(session.get_inputs()), "outputs": ports(session.get_outputs())}
        except (ValueError, OSError, RuntimeError, ImportError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/v1/external-model-assets/reattach")
    def external_model_attachment_status(profile_id: str, revision: Annotated[int, Query(ge=1)]) -> dict:
        try:
            items = app.state.external_model_registry.attachment_status(profile_id, revision)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"items": items}

    @app.post("/api/v1/external-model-assets/reattach", status_code=201)
    async def reattach_external_model_asset(
        request: Request, filename: str, profile_id: str, revision: Annotated[int, Query(ge=1)],
        role: Literal["deployment", "gradient"], sha256: Annotated[str, Query(pattern=r"^[0-9a-f]{64}$")],
    ) -> dict:
        registry = app.state.external_model_registry
        try:
            asset, destination = registry.prepare_reattachment(profile_id, revision, role, sha256)
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc) if isinstance(exc, ValueError) else "模型資料夾無法寫入") from exc

        def publish(staged: Path) -> dict:
            try:
                registry.reattach_file(staged, filename, asset, destination)
            except OSError as exc:
                raise HTTPException(status_code=422, detail="無法寫入模型權重。請確認工作區可寫入。") from exc
            return {"items": registry.attachment_status(profile_id, revision)}

        return await stage_external_model_asset(filename, request, destination.parent, publish)

    @app.get("/api/v1/external-model-runtimes")
    def list_external_model_runtimes() -> dict:
        from yolo_attribution_worker import probe_yolo_runtime

        runtimes = [probe_yolo_runtime(runtime) for runtime in ("legacy-8.3.203", "modern-8.4.142")]
        return {"items": [{**runtime, "id": runtime["runtime_id"], "release": runtime["runtime_release"]}
                          for runtime in runtimes]}

    @app.post("/api/v1/external-model-assets/{sha256}/inspect")
    def inspect_external_checkpoint(sha256: str, request: InspectExternalCheckpointRequest) -> dict:
        from yolo_attribution_worker import run_yolo_worker

        if not request.trusted:
            raise HTTPException(status_code=403, detail="請確認信任此 PyTorch 模型檔的來源，再檢查模型。")
        registry = app.state.external_model_registry
        try:
            asset = registry.asset(sha256)
            if asset["format"] != "pt":
                raise ValueError("此檢查只適用於 PyTorch 模型檔。")
            config = {"head_path": request.head_path} if request.head_path else {}
            inspection = run_yolo_worker("inspect", runtime_id=request.runtime_id,
                                         checkpoint=registry.asset_path(sha256), checkpoint_sha256=sha256,
                                         trusted=True, config=config)
            inspection = registry.record_inspection(sha256, request.runtime_id, inspection)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"inspection": inspection}

    @app.get("/api/v1/external-model-profiles")
    def list_external_model_profiles(include_archived: bool = False) -> dict:
        return {"items": app.state.external_model_registry.list(include_archived=include_archived)}

    @app.get("/api/v1/external-model-profiles/{profile_id}")
    def get_external_model_profile(profile_id: str, revision: int | None = Query(default=None, ge=1)) -> dict:
        try:
            return app.state.external_model_registry.get(profile_id, revision)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/v1/external-model-profiles", status_code=201)
    def create_external_model_profile(request: CreateExternalModelProfileRequest) -> dict:
        try:
            profile = app.state.external_model_registry.create(
                request.name, request.asset_sha256, request.config,
                gradient_asset_sha256=request.gradient_asset_sha256, gradient_config=request.gradient_config,
                metadata=request.metadata,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return profile

    @app.patch("/api/v1/external-model-profiles/{profile_id}")
    def revise_external_model_profile(
        profile_id: str,
        request: ReviseExternalModelProfileRequest,
    ) -> dict:
        try:
            return app.state.external_model_registry.revise(
                profile_id,
                request.expected_revision,
                name=request.name,
                asset_sha256=request.asset_sha256,
                config=request.config,
                gradient_asset_sha256=request.gradient_asset_sha256,
                gradient_config=request.gradient_config,
                metadata=request.metadata,
            )
        except ValueError as exc:
            status = 404 if "找不到" in str(exc) else 409 if "另一個視窗" in str(exc) else 422
            raise HTTPException(status_code=status, detail=str(exc)) from exc

    @app.patch("/api/v1/external-model-profiles/{profile_id}/library")
    def update_external_model_library(profile_id: str, request: UpdateExternalModelLibraryRequest) -> dict:
        try:
            return app.state.external_model_registry.update_library(
                profile_id, request.expected_revision, name=request.name, archived=request.archived,
            )
        except ValueError as exc:
            status = 404 if "找不到" in str(exc) else 409 if "另一個視窗" in str(exc) else 422
            raise HTTPException(status_code=status, detail=str(exc)) from exc

    @app.post("/api/v1/fp-cases/{case_id}/external-runs", status_code=201)
    def run_external_model(case_id: str, request: RunExternalModelRequest) -> dict:
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            check_fp_revision(case, request.expected_revision)
            source = next((row for row in case["sources"] if row["id"] == request.source_id), None)
            if source is None:
                raise HTTPException(status_code=404, detail="找不到案件影像來源")
            case_snapshot = copy.deepcopy(case)
            source_snapshot = copy.deepcopy(source)
        if request.reference is not None and len(json.dumps(request.reference, ensure_ascii=False).encode("utf-8")) > 2_000_000:
            raise HTTPException(status_code=413, detail="歷史部署紀錄不可超過 2 MB")
        registry = app.state.external_model_registry
        try:
            profile = registry.get(request.profile_id, request.profile_revision)
            config = registry.runtime_config(request.profile_id, request.profile_revision)
            source_bytes = app.state.fp_case_store.image_path(source_snapshot).read_bytes()
            artifact_root = app.state.fp_case_store.root / "external" / case_id
            if profile["asset"]["format"] == "pt":
                from yolo_attribution_worker import run_yolo_worker

                checkpoint = config.pop("model_path")
                run = run_yolo_worker("infer", runtime_id=config["runtime_id"], checkpoint=checkpoint,
                                      checkpoint_sha256=profile["asset"]["sha256"], trusted=True,
                                      config=config, image=source_bytes, artifact_root=artifact_root)
                safe_config = config
            else:
                runtime = ExternalOnnxRuntime(config)
                run = runtime.infer(source_bytes, artifact_root)
                safe_config = {key: value for key, value in runtime.config.items() if key != "model_path"}
            parity = compare_external_reference(
                run,
                request.reference,
                source_snapshot["kind"],
                score_atol=request.score_atol,
                box_atol=request.box_atol,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("LV external inference failed (case=%s)", case_id)
            raise HTTPException(status_code=503, detail={
                "code": "EXTERNAL_MODEL_FAILED",
                "message": "外部模型執行失敗；請確認本機模型執行環境與模型契約後重試。",
                "request_id": uuid.uuid4().hex,
            }) from exc

        run.update({
            "case_id": case_id,
            "source_id": source_snapshot["id"],
            "source_context_id": source_snapshot["sha256"],
            "source_kind": source_snapshot["kind"],
            "profile_id": profile["id"],
            "profile_revision": profile["revision"],
            "profile_name": profile["name"],
            "profile_asset_sha256": profile["asset"]["sha256"],
            "config": safe_config,
            "parity": parity,
        })
        from fp_external_runtime import compare_imported_records
        run["reported_comparisons"] = compare_imported_records(case_snapshot, source_snapshot, run)
        if request.reference is not None:
            run["historical_reference"] = copy.deepcopy(request.reference)
        evidence_id = "e_" + uuid.uuid4().hex[:12]
        run["evidence_id"] = evidence_id
        case_snapshot.setdefault("external_runs", []).append(run)
        case_snapshot.setdefault("evidence", []).append({
            "id": evidence_id,
            "role": "external_inference",
            "text": "外部模型本機推論與完整歷史輸出比對",
            "at": run["at"],
            "source_id": source_snapshot["id"],
            "run_id": run["id"],
            "contract_id": run["contract_id"],
            "parity_status": parity["status"],
        })
        run_root = Path(run["artifact_dir"])
        (run_root / "case_run.json").write_text(
            json.dumps(public_case(run), ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        with app.state.fp_case_lock:
            latest = get_fp_case(case_id)
            check_fp_revision(latest, request.expected_revision)
            current_source = next((row for row in latest["sources"] if row["id"] == request.source_id), None)
            if current_source is None or current_source["sha256"] != source_snapshot["sha256"]:
                raise HTTPException(status_code=409, detail="案件影像已變更，請重新載入後重跑")
            saved = save_fp_case(case_snapshot)
        saved_run = next(row for row in saved["external_runs"] if row["id"] == run["id"])
        return {"case": saved, "run": saved_run}

    @app.post("/api/v1/fp-cases/{case_id}/external-runs/{run_id}/target")
    def bind_external_detection(case_id: str, run_id: str, request: BindDetectorOutputRequest) -> dict:
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            check_fp_revision(case, request.expected_revision)
            run = next((row for row in case["external_runs"] if row["id"] == run_id), None)
            if run is None:
                raise HTTPException(status_code=404, detail="找不到指定的外部模型推論。")
            try:
                item, changed = detector_attribution.bind_detection(app.state.fp_case_store, case, run,
                                                                    request.output_index, request.class_name)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            return {"case": save_fp_case(case) if changed else public_case(case), "item_id": item["id"]}

    def detector_manager():
        from investigation_jobs import JobManager

        manager = JobManager.get(
            app.state.fp_case_store.root,
            {detector_attribution.TASK: "react_detector_attribution:work",
             detector_batch.TASK: "react_detector_batch:schedule",
             case_comparison.TASK: "react_case_comparison:work",
             case_evaluation.TASK: "react_case_evaluation:work",
             case_experiment.TASK: "react_case_experiment:work",
             model_trial.TASK: "react_model_trial:work"},
            runtime_selector=lambda task, payload, root: (
                None if task in {case_comparison.TASK, case_evaluation.TASK, case_experiment.TASK, model_trial.TASK}
                else detector_batch.runtime_for_task(task, payload, root)
            ),
        )
        app.state.detector_job_manager = manager
        return manager

    app.state.detector_manager_factory = detector_manager

    trial_path = "/api/v1/external-model-profiles/{profile_id}/trials"

    def trial_job_view(job):
        payload = job["payload"]
        publication = job["publication"]
        return {
            "id": job["id"], "state": job["state"], "progress": job["progress"], "created_at": job["created_at"],
            "profile_revision": payload["profile_revision"], "case_id": payload.get("case_id"),
            "source": public_case(payload["source"]),
            "published_case_id": publication.get("case_id") if publication["state"] == "published" else None,
            "error": "試跑未完成，請確認原圖、模型檔與執行環境後重試。" if job["state"] == "failed" else None,
        }

    def get_trial_job(profile_id, trial_id):
        store = detector_manager().store
        try:
            job = store.get(trial_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="找不到此模型的試跑紀錄。") from exc
        if not model_trial.matches_profile(job, profile_id):
            raise HTTPException(status_code=404, detail="找不到此模型的試跑紀錄。")
        return store, job

    @app.get(trial_path)
    def list_model_trials(profile_id: str) -> dict:
        store = detector_manager().store
        return {"items": [trial_job_view(job) for job in store.list() if model_trial.matches_profile(job, profile_id)]}

    @app.post(trial_path, status_code=202)
    def create_model_trial(profile_id: str, request: CreateExternalModelTrialRequest) -> dict:
        registry = app.state.external_model_registry
        case_store = app.state.fp_case_store
        try:
            if registry.get(profile_id, request.profile_revision).get("archived"):
                raise ValueError("請先恢復已封存的模型")
            registry.runtime_config(profile_id, request.profile_revision)
            if request.case_id and request.source_id and request.image is None:
                case = get_fp_case(request.case_id)
                source = next((row for row in case["sources"] if row["id"] == request.source_id), None)
                if source is None:
                    raise HTTPException(status_code=404, detail="找不到案件影像來源")
                case_store.image_path(source)
            elif not request.case_id and not request.source_id and request.image is not None and request.image.source_kind == "original":
                data, name = read_fp_image(request.image)
                source = case_store.ingest(data, name, "original")
            else:
                raise ValueError("請選擇一張試跑原圖或既有案件影像。")
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        payload = {"profile_id": profile_id, "profile_revision": request.profile_revision,
                   "case_id": request.case_id, "source": source}
        key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        job = detector_manager().submit(model_trial.TASK, payload, key, context={"case_id": request.case_id})
        return trial_job_view(job)

    @app.get(trial_path + "/{trial_id}/result")
    def get_model_trial_result(profile_id: str, trial_id: str) -> dict:
        store, job = get_trial_job(profile_id, trial_id)
        try:
            return public_case(model_trial.trial_result(store, job))
        except (KeyError, OSError, ValueError) as exc:
            raise HTTPException(status_code=409, detail="試跑結果尚未完成或結果檔案缺失。") from exc

    @app.get(trial_path + "/{trial_id}/{artifact_name}.png")
    def get_model_trial_image(profile_id: str, trial_id: str, artifact_name: str) -> Response:
        store, job = get_trial_job(profile_id, trial_id)
        name = artifact_name + ".png"
        if job["state"] != "succeeded" or name not in model_trial.PREVIEWS:
            raise HTTPException(status_code=404, detail="找不到試跑影像。")
        try:
            data = model_trial.read_preview(store, job, name)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="找不到試跑影像。") from exc
        except (KeyError, OSError, ValueError) as exc:
            raise HTTPException(status_code=409, detail="試跑影像缺失或內容已變更。") from exc
        return Response(data, media_type="image/png", headers={
            "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
        })

    @app.post(trial_path + "/{trial_id}/cancel")
    def cancel_model_trial(profile_id: str, trial_id: str) -> dict:
        store, _job = get_trial_job(profile_id, trial_id)
        return trial_job_view(store.cancel(trial_id))

    @app.post(trial_path + "/{trial_id}/retry", status_code=202)
    def retry_model_trial(profile_id: str, trial_id: str) -> dict:
        store, job = get_trial_job(profile_id, trial_id)
        try:
            return trial_job_view(model_trial.retry(store, job, app.state.fp_case_store, app.state.external_model_registry))
        except (KeyError, OSError, ValueError) as exc:
            detail = ("無法重試舊版試跑；請確認原始圖片、保存的設定版本及模型權重。"
                      if job["task"] == model_trial.LEGACY_TASK else "只能重試失敗、已取消或中斷的試跑。")
            raise HTTPException(status_code=409, detail=detail) from exc

    @app.post(trial_path + "/{trial_id}/publish")
    def publish_model_trial(profile_id: str, trial_id: str) -> dict:
        store, job = get_trial_job(profile_id, trial_id)
        if job["state"] != "succeeded":
            raise HTTPException(status_code=409, detail="請先等候試跑完成。")
        with app.state.fp_case_lock:
            publication = store.get(trial_id)["publication"]
            try:
                if publication["state"] == "published":
                    case = app.state.fp_case_store.load(publication["case_id"])
                else:
                    case = model_trial.publish(app.state.fp_case_store, store, job)
                if job["task"] == model_trial.LEGACY_TASK:
                    original = model_trial.trial_result(store, job)["run"]
                    run = next(row for row in case["external_runs"]
                               if all(row.get(key) == original.get(key) for key in ("id", "source_id", "source_context_id", "contract_id")))
                else:
                    run = next(row for row in case["external_runs"] if row.get("trial_job_id") == trial_id)
            except (KeyError, OSError, StopIteration, ValueError) as exc:
                raise HTTPException(status_code=409, detail="無法讀取或保存試跑案件；請確認原影像與工作結果完整。") from exc
            if publication["state"] != "published":
                store.mark_published(trial_id, case_id=case["id"], evidence_id=run["evidence_id"])
            return {"case": public_case(model_trial.case_with_legacy_runs(case)), "run_id": run["id"], "source_id": run["source_id"]}

    experiment_jobs_path = "/api/v1/fp-cases/{case_id}/experiment-jobs"
    experiments_path = "/api/v1/fp-cases/{case_id}/experiments"

    def experiment_job_view(job):
        value = {key: job[key] for key in ("id", "state", "stage", "progress")}
        value["baseline_id"] = job["context"]["baseline_id"]
        value["item_id"] = job["context"]["item_id"]
        if job["publication"]["state"] == "published":
            value["experiment_id"] = job["publication"]["evidence_id"]
        if job["state"] == "interrupted":
            value["error"] = "對照實驗已中斷，可以重試。"
        elif job["state"] == "failed":
            error = str(job.get("error") or "")
            known_messages = (
                "基準推論找不到", "同一來源的基準輸出未重現", "模型內容已變更", "所選框身分或座標已改變",
                "所選區域", "來源／區域或報案資訊已變更", "此區域已撤回", "原圖", "目標類別",
            )
            detail = error.removeprefix("ValueError: ").splitlines()[0] if error else ""
            value["error"] = (detail[:220] if detail.startswith(known_messages)
                              else "對照實驗未完成，請核對基準推論、來源影像與本機模型環境後重試。")
        return value

    def get_experiment_job(case_id, job_id):
        store = detector_manager().store
        try:
            job = store.get(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="找不到此案件的對照實驗工作。") from exc
        if job["task"] != case_experiment.TASK or job["context"].get("case_id") != case_id:
            raise HTTPException(status_code=404, detail="找不到此案件的對照實驗工作。")
        return store, job

    def experiment_result(store, job, *, verify_all=False):
        if job["state"] != "succeeded":
            raise HTTPException(status_code=409, detail="對照實驗尚未完成。")
        try:
            result = store.result(job["id"], verify_all=verify_all)
            if "experiment" not in result or "evidence" not in result:
                raise ValueError("experiment artifact is incomplete")
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=409, detail="對照實驗結果或影像已缺失，請重新執行。") from exc
        return result

    @app.post(experiments_path, status_code=202)
    def start_fp_experiment(case_id: str, request: StartFalsePositiveExperimentRequest) -> dict:
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            check_fp_revision(case, request.expected_revision)
            try:
                settings = case_experiment.ExperimentSettings.model_validate(
                    request.model_dump(exclude={"expected_revision", "baseline_id"})
                )
                payload = case_experiment.prepare_experiment(case, app.state.external_model_registry, request.baseline_id, settings)
            except (KeyError, OSError, ValueError) as exc:
                raise HTTPException(status_code=422, detail=str(exc.args[0])) from exc
        settings_key = {"payload": payload, "case_revision": request.expected_revision}
        compute_key = hashlib.sha256(json.dumps(settings_key, sort_keys=True, allow_nan=False).encode()).hexdigest()
        manager = detector_manager()
        job = manager.submit(case_experiment.TASK, payload, compute_key, context={
            "case_id": case_id, "baseline_id": request.baseline_id, "item_id": request.target_item_id,
        })
        return {"job": experiment_job_view(job)}

    @app.get(experiment_jobs_path)
    def list_fp_experiment_jobs(case_id: str) -> dict:
        get_fp_case(case_id)
        jobs = detector_manager().store.list(case_id=case_id)
        return {"items": [experiment_job_view(job) for job in jobs if job["task"] == case_experiment.TASK]}

    @app.get(experiment_jobs_path + "/{job_id}")
    def read_fp_experiment_job(case_id: str, job_id: str) -> dict:
        _, job = get_experiment_job(case_id, job_id)
        return experiment_job_view(job)

    @app.post(experiment_jobs_path + "/{job_id}/cancel")
    def cancel_fp_experiment_job(case_id: str, job_id: str) -> dict:
        store, _ = get_experiment_job(case_id, job_id)
        return experiment_job_view(store.cancel(job_id))

    @app.post(experiment_jobs_path + "/{job_id}/retry", status_code=202)
    def retry_fp_experiment_job(case_id: str, job_id: str) -> dict:
        store, job = get_experiment_job(case_id, job_id)
        try:
            case_experiment.check_experiment_context(get_fp_case(case_id), job["payload"])
            return experiment_job_view(store.retry(job_id))
        except (KeyError, OSError, ValueError) as exc:
            raise HTTPException(status_code=409, detail="已無法重試原對照實驗，請重新核對基準和目標後再執行。") from exc

    @app.get(experiment_jobs_path + "/{job_id}/result")
    def get_fp_experiment_result(case_id: str, job_id: str) -> dict:
        store, job = get_experiment_job(case_id, job_id)
        return {"experiment": public_case({**experiment_result(store, job)["experiment"], "job_id": job_id})}

    @app.post(experiment_jobs_path + "/{job_id}/publish")
    def publish_fp_experiment(case_id: str, job_id: str, request: PublishFalsePositiveExperimentRequest | None = None) -> dict:
        job_store, job = get_experiment_job(case_id, job_id)
        result = experiment_result(job_store, job, verify_all=True)
        report = {**result["experiment"], "job_id": job_id}
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            if any(row["id"] == report["id"] for row in case["experiments"]):
                saved = public_case(case)
            else:
                if request and request.expected_revision is not None:
                    check_fp_revision(case, request.expected_revision)
                try:
                    case_experiment.check_experiment_context(case, job["payload"])
                    if (report["baseline_id"], report["item_id"]) != (job["context"]["baseline_id"], job["context"]["item_id"]):
                        raise ValueError("對照實驗結果與原始基準或目標不符。")
                    source = next(row for row in case["sources"] if row["id"] == report["source_id"])
                    app.state.fp_case_store.image_path(source)
                except (KeyError, StopIteration, ValueError) as exc:
                    raise HTTPException(status_code=409, detail="基準影像或區域已變更；實驗可在工作紀錄查看。") from exc
                case["experiments"].append(report)
                case["evidence"].append(result["evidence"])
                saved = save_fp_case(case)
        job_store.mark_published(job_id, case_id=case_id, evidence_id=report["id"])
        published = next(row for row in saved["experiments"] if row["id"] == report["id"])
        return {"case": saved, "experiment": published}

    def read_fp_experiment_artifact(store, job, artifact_name):
        if job["state"] != "succeeded" or not re.fullmatch(r"[a-z][a-z0-9_-]{0,63}\.png", artifact_name):
            raise HTTPException(status_code=404, detail="找不到對照實驗影像。")
        manifest = next((row for row in job["artifacts"] if row["path"] == artifact_name), None)
        if manifest is None:
            raise HTTPException(status_code=404, detail="找不到對照實驗影像。")
        root = store.artifact_dir(job["id"]).resolve()
        try:
            path = (root / artifact_name).resolve()
            if path.parent != root or not path.is_file():
                raise ValueError
            data = path.read_bytes()
            if len(data) != manifest["size"] or hashlib.sha256(data).hexdigest() != manifest["sha256"]:
                raise ValueError
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=409, detail="對照實驗影像與存證指紋不符。") from exc
        return Response(data, media_type="image/png", headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})

    @app.get(experiment_jobs_path + "/{job_id}/artifacts/{artifact_name}")
    def get_fp_experiment_job_artifact(case_id: str, job_id: str, artifact_name: str) -> Response:
        store, job = get_experiment_job(case_id, job_id)
        return read_fp_experiment_artifact(store, job, artifact_name)

    @app.get(experiments_path + "/{experiment_id}/artifacts/{artifact_name}")
    def get_fp_saved_experiment_artifact(case_id: str, experiment_id: str, artifact_name: str) -> Response:
        case = get_fp_case(case_id)
        report = next((row for row in case["experiments"] if row["id"] == experiment_id), None)
        if not report or not report.get("job_id"):
            raise HTTPException(status_code=404, detail="找不到這筆已保存實驗的影像。")
        store, job = get_experiment_job(case_id, report["job_id"])
        if experiment_result(store, job)["experiment"]["id"] != experiment_id:
            raise HTTPException(status_code=409, detail="已保存的實驗與工作紀錄不符。")
        return read_fp_experiment_artifact(store, job, artifact_name)

    @app.get(experiments_path + "/{experiment_id}/legacy-variants/{variant_index}/{view}.png")
    def get_fp_legacy_experiment_image(case_id: str, experiment_id: str, variant_index: int, view: str) -> Response:
        if view not in {"model-input", "overlay"}:
            raise HTTPException(status_code=404, detail="找不到歷史實驗影像。")
        case = get_fp_case(case_id)
        report = next((row for row in case.get("experiments", []) if row.get("id") == experiment_id), None)
        variants = report.get("variants", []) if report else []
        if not 0 <= variant_index < len(variants):
            raise HTTPException(status_code=404, detail="找不到歷史實驗影像。")
        run = variants[variant_index].get("run") or {}
        run_id = run.get("id", "")
        if not re.fullmatch(r"run_[a-f0-9]{16}", run_id) or Path(str(run.get("artifact_dir", ""))).name != run_id:
            raise HTTPException(status_code=404, detail="找不到歷史實驗影像。")
        filename = "model_input.png" if view == "model-input" else "source.png"
        if job_id := report.get("legacy_job_id"):
            store = detector_manager().store
            try:
                job = store.get(job_id)
                if job["task"] != "experiment" or job.get("context", {}).get("case_id") != case_id:
                    raise ValueError("工作與案件不符")
                relative = f"{run_id}/{filename}"
                manifest = next(row for row in job["artifacts"] if row["path"] == relative)
                case_root = store.artifact_dir(job_id).resolve()
                path = (case_root / relative).resolve()
                if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != manifest["sha256"]:
                    raise ValueError("影像指紋不符")
            except (KeyError, OSError, StopIteration, ValueError) as exc:
                raise HTTPException(status_code=409, detail="歷史實驗影像缺失或內容已變更。") from exc
        else:
            case_root = (app.state.fp_case_store.root / "external" / case_id).resolve()
            path = (case_root / run_id / filename).resolve()
        if not path.is_relative_to(case_root) or not path.is_file():
            raise HTTPException(status_code=404, detail="歷史實驗影像不存在。")
        image = safe_open_image(path)
        if image is None:
            raise HTTPException(status_code=404, detail="歷史實驗影像無法讀取。")
        if view == "overlay":
            draw = ImageDraw.Draw(image)
            width, height = image.size
            for detection in run.get("prediction", {}).get("detections", []):
                box = detection.get("box", [])
                if len(box) == 4:
                    draw.rectangle([box[0] * width, box[1] * height, box[2] * width, box[3] * height], outline="red", width=max(2, width // 200))
        output = BytesIO()
        image.save(output, format="PNG")
        return Response(output.getvalue(), media_type="image/png", headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})

    def detector_job_result(store, job, *, verify_all=False):
        try:
            result = detector_attribution.stored_report(store, job, verify_all=verify_all)
        except (KeyError, OSError, ValueError) as exc:
            raise HTTPException(status_code=409, detail="已保存的歸因報告或影像資產缺失，請重新分析。") from exc
        return {**result, "asset_names": [name for name, _ in detector_attribution.artifact_entries(job, result)]}

    def detector_job_view(store, job, *, include_result=True):
        response = {key: job[key] for key in ("id", "state", "stage", "progress")}
        response["settings"] = detector_attribution.job_settings(job)
        if job.get("error"):
            error = str(job["error"])
            workspace = str(app.state.fp_case_store.root)
            response["error"] = error.replace(workspace, "本機案件資料")[:500]
        if job["state"] == "succeeded" and include_result:
            response["result"] = detector_job_result(store, job)
        if evidence_id := job.get("publication", {}).get("evidence_id"):
            response["published_evidence_id"] = evidence_id
        return response

    def load_detector_job(case_id, item_id, job_id):
        store = detector_manager().store
        try:
            job = store.get(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="找不到此區域的歸因工作。") from exc
        if not detector_attribution.job_is_for_region(job, case_id, item_id):
            raise HTTPException(status_code=404, detail="找不到此區域的歸因工作。")
        return store, job

    def case_detector_target(case_id, item_id):
        case = get_fp_case(case_id)
        try:
            return case, *detector_attribution.resolve_target(case, item_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc.args[0])) from exc

    detector_path = "/api/v1/fp-cases/{case_id}/regions/{item_id}/detector-attribution"

    @app.get(detector_path)
    def detector_context(case_id: str, item_id: str) -> dict:
        from yolo_attribution_worker import probe_yolo_runtime

        with app.state.fp_case_lock:
            case, item, source, run, detection = case_detector_target(case_id, item_id)
        response = {
            "case_id": case_id, "case_revision": case["revision"], "case_title": case["title"],
            "item_id": item_id, "label": item["label"], "roi": item["roi"],
            "source": public_case(source), "run_id": run["id"] if run else None,
            "target_identity": detector_attribution.target_identity(item, source),
            "target": {"output_index": detection["output_index"], "class_name": detection["class"],
                       "score": detection["score"]} if detection else None,
            "profile": None, "availability": "target_missing",
            "message": "先用外部模型推論完整原圖，再選取該次結果中的偵測框。",
        }
        registry = app.state.external_model_registry
        if detection:
            response["availability"] = "gradient_missing"
            try:
                profile = registry.get(run["profile_id"], run["profile_revision"])
                inspection = profile.get("gradient_inspection") or profile.get("inspection") or {}
                response["profile"] = {**{key: profile[key] for key in ("id", "revision", "name", "latest_revision")},
                                       "family": inspection.get("family")}
                profile, asset, config = detector_attribution.checkpoint_profile(registry, run)
                if probe_yolo_runtime(config["runtime_id"])["installed"]:
                    response.update(availability="ready", message="已連結所選框的模型版本與完整來源影像。")
                else:
                    response.update(availability="runtime_unavailable", message="所選框的固定版本 YOLO 執行環境尚未備妥。")
            except (KeyError, ValueError) as exc:
                response["message"] = str(exc.args[0]) if isinstance(exc, ValueError) else "找不到此推論的模型設定版本。"
        elif item.get("external_target"):
            response.update(availability="target_invalid", message="舊的偵測框已無法還原，請回案件重新執行推論並選框。")
        store = detector_manager().store
        history = [row for row in store.list(case_id=case_id) if detector_attribution.job_is_for_region(row, case_id, item_id)]
        response["jobs"] = [detector_job_view(store, row, include_result=False) for row in history]
        return response

    @app.post(detector_path + "/jobs", status_code=202)
    def start_detector_attribution(case_id: str, item_id: str, request: StartDetectorAttributionRequest) -> dict:
        from yolo_attribution_worker import probe_yolo_runtime

        settings = request.model_dump(exclude={"expected_revision", "mask_base64"})
        if settings["fractions"] not in ([], [0.1, 0.25, 0.5], [0.02, 0.05, 0.1]):
            raise HTTPException(status_code=422, detail="請選擇標準、較小遮擋比例，或關閉遮擋檢查。")
        mask = None
        with app.state.fp_case_lock:
            case, item, source, run, detection = case_detector_target(case_id, item_id)
            check_fp_revision(case, request.expected_revision)
            if detection is None:
                raise HTTPException(status_code=422, detail="請先選擇外部模型的實際偵測框。")
            try:
                profile, asset, config = detector_attribution.checkpoint_profile(app.state.external_model_registry, run)
                if request.scalar == "class" and config.get("family") != "yolov5":
                    raise ValueError("只有 YOLOv5 支援在偵測框分數與純類別分數間切換。")
                if request.mask_base64:
                    data = decode_fp_image(request.mask_base64)
                    with Image.open(BytesIO(data)) as image:
                        if image.format != "PNG" or list(image.size) != source["size"]:
                            raise ValueError("人工 mask 必須是與完整來源影像同尺寸的 PNG。")
                    mask = app.state.fp_case_store.ingest(data, "localization-mask.png", "reference")
                    settings["mask_sha256"] = mask["sha256"]
            except (OSError, ValueError) as exc:
                raise HTTPException(status_code=422, detail=str(exc) if isinstance(exc, ValueError) else "無法讀取 PNG mask。") from exc
        runtime_id = config["runtime_id"]
        if not probe_yolo_runtime(runtime_id)["installed"]:
            raise HTTPException(status_code=503, detail="無法啟動所選的固定版本 YOLO 執行環境。")
        payload = {"case_id": case_id, "item_id": item_id, "target_identity": detector_attribution.target_identity(item, source),
                   "checkpoint_sha256": asset["sha256"], "runtime_id": runtime_id, "settings": settings}
        if mask:
            # The mask is a content-addressed input, not a new case source.
            payload["mask"] = {key: mask[key] for key in ("asset", "sha256", "size")}
        compute_key = hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()
        manager = detector_manager()
        job = manager.submit(detector_attribution.TASK, payload, compute_key, context={"case_id": case_id, "item_id": item_id})
        return detector_job_view(manager.store, job)

    @app.get(detector_path + "/jobs/{job_id}")
    def get_detector_attribution_job(case_id: str, item_id: str, job_id: str) -> dict:
        store, job = load_detector_job(case_id, item_id, job_id)
        return detector_job_view(store, job)

    @app.post(detector_path + "/jobs/{job_id}/cancel")
    def cancel_detector_attribution(case_id: str, item_id: str, job_id: str) -> dict:
        store, _ = load_detector_job(case_id, item_id, job_id)
        return detector_job_view(store, detector_manager().cancel(job_id))

    @app.post(detector_path + "/jobs/{job_id}/retry", status_code=202)
    def retry_detector_attribution(case_id: str, item_id: str, job_id: str) -> dict:
        store, job = load_detector_job(case_id, item_id, job_id)
        with app.state.fp_case_lock:
            _, item, source, _, _ = case_detector_target(case_id, item_id)
            if detector_attribution.target_identity(item, source) != job["payload"]["target_identity"]:
                raise HTTPException(status_code=409, detail="區域已變更，請依目前所選框重新分析。")
        try:
            return detector_job_view(store, detector_manager().retry(job_id))
        except ValueError as exc:
            raise HTTPException(status_code=409, detail="這項工作目前無法重試。") from exc

    def read_detector_artifact(store, job, result, name):
        entry = dict(detector_attribution.artifact_entries(job, result)).get(name)
        if not entry:
            raise HTTPException(status_code=404, detail="找不到這項歸因資產。")
        root = store.artifact_dir(job["id"]).resolve()
        path = (root / entry["path"]).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise HTTPException(status_code=404, detail="歸因資產已不存在。")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise HTTPException(status_code=409, detail="歸因資產的內容指紋不符。")
        return data

    @app.get(detector_path + "/jobs/{job_id}/artifacts/{filename:path}")
    def get_detector_attribution_asset(case_id: str, item_id: str, job_id: str, filename: str,
                                       opacity: float | None = Query(default=None, ge=0, le=1)) -> Response:
        store, job = load_detector_job(case_id, item_id, job_id)
        result = detector_job_result(store, job)
        data = read_detector_artifact(store, job, result, filename)
        if filename == "overlay.png" and opacity is not None and opacity != .45:
            from yolo_attribution import render_overlay

            original = read_detector_artifact(store, job, result, "source.png")
            maps = read_detector_artifact(store, job, result, "maps.npz")
            with Image.open(BytesIO(original)) as image, np.load(BytesIO(maps), allow_pickle=False) as arrays:
                overlay = render_overlay(image.convert("RGB"), arrays["source"], method=result["method"], opacity=opacity)
                output = BytesIO()
                overlay.save(output, format="PNG")
                data = output.getvalue()
        media = {".png": "image/png", ".json": "application/json"}.get(Path(filename).suffix, "application/octet-stream")
        return Response(data, media_type=media, headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})

    @app.get(detector_path + "/jobs/{job_id}/evidence.zip")
    def download_detector_attribution_evidence(case_id: str, item_id: str, job_id: str) -> Response:
        store, job = load_detector_job(case_id, item_id, job_id)
        result = detector_job_result(store, job)
        fd, path = tempfile.mkstemp(prefix="lv-detector-", suffix=".zip")
        output = Path(path)
        try:
            with os.fdopen(fd, "wb") as stream, zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
                for name in result["asset_names"]:
                    archive.writestr(name, read_detector_artifact(store, job, result, name))
        except BaseException:
            output.unlink(missing_ok=True)
            raise
        return FileResponse(output, media_type="application/zip", filename=f"{job_id}-evidence.zip",
                            headers={"Cache-Control": "no-store"}, background=BackgroundTask(output.unlink, missing_ok=True))

    @app.post(detector_path + "/jobs/{job_id}/evidence")
    def publish_detector_attribution(case_id: str, item_id: str, job_id: str, request: SaveDetectorEvidenceRequest) -> dict:
        store, job = load_detector_job(case_id, item_id, job_id)
        result = detector_job_result(store, job, verify_all=True)
        overlay = read_detector_artifact(store, job, result, "overlay.png")
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            check_fp_revision(case, request.expected_revision)
            try:
                evidence_id, changed = detector_attribution.attach_case_evidence(case, {**result, "job_id": job_id},
                                                                               hashlib.sha256(overlay).hexdigest())
            except (KeyError, ValueError) as exc:
                raise HTTPException(status_code=409, detail="案件區域已變更；已完成熱圖仍保留於工作紀錄。") from exc
            saved = save_fp_case(case) if changed else public_case(case)
        store.mark_published(job_id, case_id=case_id, evidence_id=evidence_id)
        return {"case": saved, "evidence_id": evidence_id}

    def detector_assessment(case, result):
        question = case.get("explanation_question", {}).get("type", "class_score")
        if question not in QUESTION_TYPES:
            question = "class_score"
        saved = next((row for row in case.get("attributions", []) if row["id"] == result["id"]), None)
        response = {"case_revision": case["revision"], "question": question,
                    "questions": [{"value": value, "label": label, "needs": QUESTION_NEEDS.get(value)}
                                  for value, label in QUESTION_TYPES.items()],
                    "saved_evidence_id": saved.get("evidence_id") if saved else None,
                    "variant_sha256": variant_hashes(saved) if saved else [],
                    "review": preservation_review(case, saved) if saved else None,
                    "summary_text": None, "observations": []}
        if saved and saved.get("evidence_id"):
            summary = build_explanation_summary(case, [saved["evidence_id"]], attribution_id=saved["id"])
            response.update(summary_text=render_summary_text(summary), status=summary["status"],
                            observations=[row for row in summary["observations"] if row.get("kind") == "variant"])
        return response

    @app.get(detector_path + "/jobs/{job_id}/assessment")
    def get_detector_assessment(case_id: str, item_id: str, job_id: str) -> dict:
        store, job = load_detector_job(case_id, item_id, job_id)
        result = detector_job_result(store, job)
        with app.state.fp_case_lock:
            return detector_assessment(get_fp_case(case_id), result)

    @app.patch(detector_path + "/jobs/{job_id}/assessment/question")
    def set_detector_question(case_id: str, item_id: str, job_id: str, request: SetDetectorQuestionRequest) -> dict:
        store, job = load_detector_job(case_id, item_id, job_id)
        result = detector_job_result(store, job)
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            check_fp_revision(case, request.expected_revision)
            if case.get("explanation_question", {}).get("type", "class_score") != request.question:
                case["explanation_question"] = {"type": request.question}
                case = save_fp_case(case)
            return detector_assessment(case, result)

    @app.post(detector_path + "/jobs/{job_id}/assessment/preservation", status_code=201)
    def review_detector_perturbations(case_id: str, item_id: str, job_id: str,
                                      request: ReviewDetectorPerturbationsRequest) -> dict:
        if not request.checked:
            raise HTTPException(status_code=422, detail="請先核對全部修改圖再保存確認。")
        store, job = load_detector_job(case_id, item_id, job_id)
        result = detector_job_result(store, job)
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            check_fp_revision(case, request.expected_revision)
            saved = next((row for row in case.get("attributions", []) if row["id"] == result["id"]), None)
            if saved is None:
                raise HTTPException(status_code=422, detail="需要先保存分析為案件證據。")
            hashes = set(variant_hashes(saved))
            if not hashes or hashes != set(variant_hashes(result)) or saved.get("target_identity") != result.get("target_identity"):
                raise HTTPException(status_code=409, detail="保存的歸因結果缺少一致的修改圖指紋。")
            verified = set()
            for row in result["faithfulness"]["rows"]:
                if row.get("modified_image"):
                    data = read_detector_artifact(store, job, result, row["modified_image"])
                    sha = hashlib.sha256(data).hexdigest()
                    if sha != row.get("modified_sha256"):
                        raise HTTPException(status_code=409, detail="修改圖內容與原分析指紋不符。")
                    verified.add(sha)
            if verified != hashes:
                raise HTTPException(status_code=409, detail="部分修改圖資產缺失，請重新分析。")
            try:
                record_preservation_review(case, saved["id"], verdict=request.verdict,
                                           reviewer=request.reviewer, reason=request.reason)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            return detector_assessment(save_fp_case(case), result)

    def saved_attribution(case_id: str, attribution_id: str) -> tuple[dict, dict]:
        case = get_fp_case(case_id)
        saved = next((row for row in case.get("attributions", []) if row.get("id") == attribution_id), None)
        if not saved or not saved.get("evidence_id"):
            raise HTTPException(status_code=404, detail="找不到已保存的歸因證據。")
        return case, saved

    def legacy_attribution_variants(saved: dict) -> dict[str, Path]:
        root = app.state.fp_case_store.root.resolve()
        relative = saved.get("artifact_relative")
        if not isinstance(relative, str) or not relative:
            raise HTTPException(status_code=404, detail="舊版歸因未保存資產位置。")
        directory = (root / relative).resolve()
        if directory == root or not directory.is_relative_to(root):
            raise HTTPException(status_code=409, detail="舊版歸因資產位置無效。")
        variants = {}
        for row in saved.get("faithfulness", {}).get("rows", []):
            name, digest = row.get("modified_image"), row.get("modified_sha256")
            if not isinstance(name, str) or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                continue
            normalized = name.replace("\\", "/")
            filename = normalized.rsplit("/", 1)[-1]
            if not re.fullmatch(r"variant_\d{3,5}\.png", filename):
                continue
            path = (directory / "perturbations" / filename).resolve()
            if path.is_relative_to(directory):
                variants[digest] = path
        return variants

    @app.get("/api/v1/fp-cases/{case_id}/attributions/{attribution_id}/assessment")
    def get_saved_attribution_assessment(case_id: str, attribution_id: str) -> dict:
        with app.state.fp_case_lock:
            case, saved = saved_attribution(case_id, attribution_id)
            variants = legacy_attribution_variants(saved)
            return {**detector_assessment(case, saved), "available_variants": sorted(variants)}

    @app.get("/api/v1/fp-cases/{case_id}/attributions/{attribution_id}/variants/{digest}")
    def get_saved_attribution_variant(case_id: str, attribution_id: str, digest: str) -> Response:
        with app.state.fp_case_lock:
            _, saved = saved_attribution(case_id, attribution_id)
            path = legacy_attribution_variants(saved).get(digest)
            try:
                if path is None or hashlib.sha256(data := path.read_bytes()).hexdigest() != digest:
                    raise OSError("modified image identity mismatch")
            except OSError as exc:
                raise HTTPException(status_code=409, detail="修改圖遺失或內容已變更。") from exc
            return Response(data, media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.patch("/api/v1/fp-cases/{case_id}/attributions/{attribution_id}/assessment/question")
    def set_saved_attribution_question(case_id: str, attribution_id: str, request: SetDetectorQuestionRequest) -> dict:
        with app.state.fp_case_lock:
            case, saved = saved_attribution(case_id, attribution_id)
            check_fp_revision(case, request.expected_revision)
            if case.get("explanation_question", {}).get("type", "class_score") != request.question:
                case["explanation_question"] = {"type": request.question}
                case = save_fp_case(case)
            return detector_assessment(case, saved)

    @app.post("/api/v1/fp-cases/{case_id}/attributions/{attribution_id}/assessment/preservation", status_code=201)
    def review_saved_attribution(case_id: str, attribution_id: str, request: ReviewDetectorPerturbationsRequest) -> dict:
        if not request.checked:
            raise HTTPException(status_code=422, detail="請先核對全部修改圖再保存確認。")
        with app.state.fp_case_lock:
            case, saved = saved_attribution(case_id, attribution_id)
            check_fp_revision(case, request.expected_revision)
            hashes = set(variant_hashes(saved))
            paths = legacy_attribution_variants(saved)
            try:
                if not hashes or hashes != set(paths) or any(_sha256_file(paths[sha]) != sha for sha in hashes):
                    raise ValueError("修改圖不完整或內容已變更。")
                record_preservation_review(case, attribution_id, verdict=request.verdict,
                                           reviewer=request.reviewer, reason=request.reason)
            except (OSError, ValueError) as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            return detector_assessment(save_fp_case(case), saved)

    @app.post(detector_path + "/jobs/{job_id}/comparison-region")
    def prepare_detector_comparison_region(case_id: str, item_id: str, job_id: str,
                                           request: ChooseDetectorComparisonRegionRequest) -> dict:
        store, job = load_detector_job(case_id, item_id, job_id)
        result = detector_job_result(store, job, verify_all=True)
        overlay = read_detector_artifact(store, job, result, "overlay.png")
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            check_fp_revision(case, request.expected_revision)
            try:
                comparison, changed = detector_heatmap_region.prepare_heatmap_comparison(
                    app.state.fp_case_store, case, item_id, job_id, result,
                    hashlib.sha256(overlay).hexdigest(), request.roi,
                )
            except (KeyError, ValueError) as exc:
                raise HTTPException(status_code=409, detail=exc.args[0]) from exc
            saved = save_fp_case(case) if changed else public_case(case)
        store.mark_published(job_id, case_id=case_id, evidence_id=comparison["attribution_evidence_id"])
        return {"case": saved, **comparison}

    @app.patch(detector_path + "/cohort")
    def update_detector_cohort(case_id: str, item_id: str, request: SetDetectorCohortRequest) -> dict:
        with app.state.fp_case_lock:
            case, item, _, _, detection = case_detector_target(case_id, item_id)
            check_fp_revision(case, request.expected_revision)
            if detection is None:
                raise HTTPException(status_code=422, detail="請選擇實際的模型偵測框再核對群組。")
            metadata = {key: getattr(request, key).strip() for key in ("group_id", "reviewer", "reason")}
            if request.verified:
                review = verified_item_review(case, item)
                expected = "defect" if request.role == "true_defect" else "normal"
                if not review or review["details"]["verdict"] != expected:
                    raise HTTPException(status_code=422, detail="請先完成人工區域覆核，並確認樣本角色與正常／瑕疵判讀一致。")
                if not all(metadata.values()):
                    raise HTTPException(status_code=422, detail="核實資料需要群組、覆核者與依據。")
            item["cohort"] = snapshot_cohort(case, item, metadata={**metadata, "verified": request.verified, "role": request.role})
            saved = save_fp_case(case)
            return {"case_revision": saved["revision"], "cohort": item["cohort"]}

    batch_detector_path = "/api/v1/fp-cases/{case_id}/detector-attribution/batches"

    def detector_batch_view(case, store, job, *, verify_all=False):
        view = detector_batch.view(store, job, verify_all=verify_all)
        evidence = next((row for row in case["evidence"] if row["role"] == "cohort_summary"
                         and row.get("details", row).get("job_id") == job["id"]), None)
        if evidence:
            view["published_evidence_id"] = evidence["id"]
        return view

    def load_detector_batch(store, case_id, batch_id):
        try:
            return detector_batch.load_batch(store, case_id, batch_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="找不到此案件的批次歸因工作。") from exc

    @app.get(batch_detector_path)
    def list_detector_batches(case_id: str) -> dict:
        case = get_fp_case(case_id)
        store = detector_manager().store
        return {"case_revision": case["revision"], "targets": detector_batch.targets(case, app.state.external_model_registry),
                "batches": [detector_batch_view(case, store, job) for job in detector_batch.list_batches(store, case_id)]}

    @app.post(batch_detector_path, status_code=202)
    def start_detector_batch(case_id: str, request: CreateDetectorBatchRequest) -> dict:
        manager = detector_manager()
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            check_fp_revision(case, request.expected_revision)
            try:
                job = detector_batch.submit(manager, case, app.state.external_model_registry, request.item_ids, request.fractions)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
        return detector_batch_view(case, manager.store, job)

    @app.get(batch_detector_path + "/{batch_id}")
    def get_detector_batch(case_id: str, batch_id: str) -> dict:
        case = get_fp_case(case_id)
        store = detector_manager().store
        return detector_batch_view(case, store, load_detector_batch(store, case_id, batch_id))

    @app.post(batch_detector_path + "/{batch_id}/cancel")
    def cancel_detector_batch(case_id: str, batch_id: str) -> dict:
        case = get_fp_case(case_id)
        manager = detector_manager()
        job = load_detector_batch(manager.store, case_id, batch_id)
        try:
            job = detector_batch.cancel(manager, job)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return detector_batch_view(case, manager.store, job)

    @app.post(batch_detector_path + "/{batch_id}/retry", status_code=202)
    def retry_detector_batch(case_id: str, batch_id: str) -> dict:
        manager = detector_manager()
        job = load_detector_batch(manager.store, case_id, batch_id)
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            try:
                job = detector_batch.retry(manager, job, case, app.state.external_model_registry)
            except ValueError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
        return detector_batch_view(case, manager.store, job)

    @app.post(batch_detector_path + "/{batch_id}/evidence")
    def publish_detector_batch(case_id: str, batch_id: str, request: SaveDetectorEvidenceRequest) -> dict:
        store = detector_manager().store
        job = load_detector_batch(store, case_id, batch_id)
        if job["state"] != "succeeded":
            raise HTTPException(status_code=409, detail="尚未完成批次排程。")
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            check_fp_revision(case, request.expected_revision)
        view = detector_batch_view(case, store, job, verify_all=True)
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            check_fp_revision(case, request.expected_revision)
            before = len(case["evidence"])
            evidence_id = save_cohort_summary(case, batch_id, view["cohort_summary"])
            saved = save_fp_case(case) if len(case["evidence"]) != before else public_case(case)
        store.mark_published(batch_id, case_id=case_id, evidence_id=evidence_id)
        return {"case_revision": saved["revision"], "evidence_id": evidence_id, "case": saved}

    @app.put("/api/v1/fp-cases/{case_id}/evaluation-case-model")
    def save_fp_evaluation_case_model(case_id: str, request: SaveFalsePositiveCaseModel) -> dict:
        from fp_external_runtime import config_checked, _session

        if Path(request.filename).name != request.filename or Path(request.filename).suffix.lower() != ".onnx":
            raise HTTPException(status_code=422, detail="請填入所選資料夾中的 ONNX 模型檔名。")
        try:
            folder = Path(_resolve_nativeapp_folder_list([request.folder], [request.folder_grant_id])[0]).resolve(strict=True)
            source = folder / request.filename
            if source.is_symlink() or not source.is_file() or not 0 < source.stat().st_size <= MAX_MODEL_BYTES:
                raise ValueError("無法讀取此 ONNX 模型，或檔案超過支援大小。")
            if "model_path" in request.config:
                raise ValueError("模型設定請勿包含路徑，請使用模型資料夾與檔名欄位。")
            config = config_checked({**request.config, "model_path": str(source)})
            digest = case_evaluation._model_sha(source)
            _session(str(source), digest)
        except (OSError, ValueError, ImportError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            check_fp_revision(case, request.expected_revision)
            case.setdefault("runtime_profiles", {})[request.role] = config
            case.pop("evaluation_profile_defaults", None)
            return save_fp_case(case)

    @app.put("/api/v1/fp-cases/{case_id}/evaluation-defaults")
    def save_fp_evaluation_defaults(case_id: str, request: SaveFalsePositiveEvaluationDefaults) -> dict:
        registry = app.state.external_model_registry
        try:
            configs = {
                "baseline": registry.runtime_config(request.baseline_profile_id, request.baseline_profile_revision),
                "candidate": registry.runtime_config(request.candidate_profile_id, request.candidate_profile_revision),
            }
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            check_fp_revision(case, request.expected_revision)
            case.setdefault("runtime_profiles", {}).update(configs)
            case["evaluation_profile_defaults"] = {
                "baseline": {"id": request.baseline_profile_id, "revision": request.baseline_profile_revision},
                "candidate": {"id": request.candidate_profile_id, "revision": request.candidate_profile_revision},
            }
            return save_fp_case(case)

    @app.post("/api/v1/fp-cases/{case_id}/evaluations", status_code=201)
    def evaluate_fp_case_models(
        case_id: str, request: RunFalsePositiveEvaluationRequest, response: Response
    ) -> dict:
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            check_fp_revision(case, request.expected_revision)
            case_snapshot = copy.deepcopy(case)
        store = app.state.fp_case_store
        models = app.state.external_model_registry
        references = app.state.reference_dataset_registry
        try:
            payload = case_evaluation.prepare_case_evaluation(store, models, references, case_id, request)
            if request.background:
                manager = detector_manager()
                compute_key = hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()
                job = manager.submit(case_evaluation.TASK, payload, compute_key, context={"case_id": case_id})
                response.status_code = 202
                return {"job": evaluation_job_view(job)}
            result = case_evaluation.evaluate(store, models, references, case_snapshot, payload)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="找不到指定的資料集或模型設定版本。") from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("LV paired external-model evaluation failed (case=%s)", case_id)
            raise HTTPException(
                status_code=503,
                detail={
                    "code": "EXTERNAL_EVALUATION_FAILED",
                    "message": "固定資料集評估失敗；請確認模型、資料集與本機執行環境後重試。",
                    "request_id": uuid.uuid4().hex,
                },
            ) from exc
        with app.state.fp_case_lock:
            latest = get_fp_case(case_id)
            check_fp_revision(latest, request.expected_revision)
            evidence = next(row for row in case_snapshot["evidence"] if row["id"] == result["evidence_id"])
            try:
                case_evaluation.attach_result(store, latest, payload, {"evaluation": result, "evidence": evidence})
            except ValueError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            saved = save_fp_case(latest)
        saved_result = next(
            row for row in saved["evaluations"] if row["id"] == result["id"]
        )
        return {"case": saved, "evaluation": saved_result}

    evaluation_job_path = "/api/v1/fp-cases/{case_id}/evaluation-jobs"

    def evaluation_job_view(job):
        value = {key: job[key] for key in ("id", "state", "stage", "progress")}
        value["dataset_fingerprint"] = job["payload"]["dataset_fingerprint"]
        if job["publication"]["state"] == "published":
            value["evaluation_id"] = job["publication"]["evidence_id"]
        if job["state"] in {"failed", "interrupted"}:
            value["error"] = ("評估已中斷，可以重試。" if job["state"] == "interrupted"
                              else "評估未完成，請檢查模型執行環境、影像或清單後再重試。")
        return value

    def get_case_evaluation_job(case_id, job_id):
        store = detector_manager().store
        try:
            job = store.get(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="找不到這筆模型評估工作。") from exc
        if job["task"] != case_evaluation.TASK or job["context"].get("case_id") != case_id:
            raise HTTPException(status_code=404, detail="找不到這筆模型評估工作。")
        return store, job

    @app.get(evaluation_job_path)
    def list_case_evaluation_jobs(case_id: str) -> dict:
        get_fp_case(case_id)
        store = detector_manager().store
        return {"items": [evaluation_job_view(job) for job in store.list(case_id=case_id)
                          if job["task"] == case_evaluation.TASK]}

    @app.get(evaluation_job_path + "/{job_id}")
    def read_case_evaluation_job(case_id: str, job_id: str) -> dict:
        _, job = get_case_evaluation_job(case_id, job_id)
        return evaluation_job_view(job)

    @app.post(evaluation_job_path + "/{job_id}/cancel")
    def cancel_case_evaluation_job(case_id: str, job_id: str) -> dict:
        store, _ = get_case_evaluation_job(case_id, job_id)
        return evaluation_job_view(store.cancel(job_id))

    @app.post(evaluation_job_path + "/{job_id}/retry", status_code=202)
    def retry_case_evaluation_job(case_id: str, job_id: str) -> dict:
        store, job = get_case_evaluation_job(case_id, job_id)
        try:
            case_evaluation.check_evaluation_input(
                app.state.fp_case_store, app.state.reference_dataset_registry, job["payload"],
            )
            return evaluation_job_view(store.retry(job_id))
        except (KeyError, OSError, ValueError) as exc:
            raise HTTPException(status_code=409, detail="無法重新執行原評估，請重新核對固定資料集。") from exc

    @app.post(evaluation_job_path + "/{job_id}/result")
    def publish_case_evaluation_job(case_id: str, job_id: str) -> dict:
        store, job = get_case_evaluation_job(case_id, job_id)
        if job["state"] != "succeeded":
            raise HTTPException(status_code=409, detail="此模型評估尚未完成。")
        try:
            result = store.result(job_id)
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=409, detail="評估結果缺失，請重新評估。") from exc
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            try:
                changed = case_evaluation.attach_result(app.state.fp_case_store, case, job["payload"], result)
            except (KeyError, ValueError) as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            saved = save_fp_case(case) if changed else public_case(case)
        evaluation = next(row for row in saved["evaluations"] if row["id"] == result["evaluation"]["id"])
        store.mark_published(job_id, case_id=case_id, evidence_id=evaluation["id"])
        return {"case": saved, "evaluation": evaluation}

    @app.post("/api/v1/fp-cases/{case_id}/training-exports", status_code=201)
    def create_fp_training_export(
        case_id: str, request: ExportFalsePositiveTrainingRequest
    ) -> dict:
        if request.confirmed_complete is not True:
            raise HTTPException(
                status_code=422,
                detail="訓練交接需要明確確認整張影像與標註完整性",
            )
        if len(request.complete_images) != len(set(request.complete_images)):
            raise HTTPException(status_code=422, detail="完整影像清單不可重複")
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            check_fp_revision(case, request.expected_revision)
            case_snapshot = copy.deepcopy(case)
        try:
            record, payload = export_fp_training(
                case_snapshot,
                app.state.fp_case_store,
                complete_images=request.complete_images,
                class_assignments=request.class_assignments,
                class_names=request.class_names,
                reviewer=request.reviewer,
                reason=request.reason,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        training_root = (app.state.fp_case_store.root / "training").resolve()
        export_root = (training_root / case_id).resolve()
        if not export_root.is_relative_to(training_root):
            raise HTTPException(status_code=422, detail="案件訓練交接位置無效")
        export_root.mkdir(parents=True, exist_ok=True)
        archive_path = (export_root / record["zip_file"]).resolve()
        if not archive_path.is_relative_to(export_root):
            raise HTTPException(status_code=422, detail="訓練交接檔案名稱無效")
        staged_path = archive_path.with_name("." + archive_path.name + ".tmp")
        try:
            staged_path.write_bytes(payload)
            os.replace(staged_path, archive_path)
            with app.state.fp_case_lock:
                latest = get_fp_case(case_id)
                check_fp_revision(latest, request.expected_revision)
                saved = save_fp_case(case_snapshot)
        except HTTPException:
            archive_path.unlink(missing_ok=True)
            raise
        except Exception:
            archive_path.unlink(missing_ok=True)
            raise
        finally:
            staged_path.unlink(missing_ok=True)
        saved_record = next(
            row
            for row in saved["training_exports"]
            if row["id"] == record["id"]
        )
        return {"case": saved, "training_export": saved_record}

    @app.get(
        "/api/v1/fp-cases/{case_id}/training-exports/{export_id}/archive.zip"
    )
    def download_fp_training_export(case_id: str, export_id: str) -> Response:
        with app.state.fp_case_lock:
            case = get_fp_case(case_id)
            record = next(
                (
                    row
                    for row in case.get("training_exports", [])
                    if row.get("id") == export_id
                    and (row.get("zip_file") == export_id + ".zip"
                         or (isinstance(row.get("zip_path"), str)
                             and row["zip_path"].replace("\\", "/").rsplit("/", 1)[-1] == export_id + ".zip"))
                ),
                None,
            )
            if record is None:
                raise HTTPException(status_code=404, detail="找不到訓練交接 ZIP")
            training_root = (app.state.fp_case_store.root / "training").resolve()
            export_root = (training_root / case_id).resolve()
            if not export_root.is_relative_to(training_root):
                raise HTTPException(status_code=409, detail="案件訓練交接位置無效")
            # Legacy records stored an absolute path. Resolve the known filename
            # under the current case directory, including after workspace restore.
            archive_path = (export_root / (export_id + ".zip")).resolve()
            if not archive_path.is_relative_to(export_root) or not archive_path.is_file():
                raise HTTPException(status_code=404, detail="訓練交接 ZIP 不存在")
            payload = archive_path.read_bytes()
        return Response(
            payload,
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="{export_id}.zip"',
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
            },
        )

    def get_external_run(case_id: str, run_id: str) -> tuple[dict, dict, Path]:
        case = get_fp_case(case_id)
        run = next((row for row in case.get("external_runs", []) if row.get("id") == run_id), None)
        if run is None:
            raise HTTPException(status_code=404, detail="找不到外部推論紀錄")
        case_root = (app.state.fp_case_store.root / "external" / case_id).resolve()
        run_root = Path(str(run.get("artifact_dir", ""))).resolve()
        if not run_root.is_relative_to(case_root):
            try:
                run_root = model_trial.recorded_case_artifacts(app.state.fp_case_store, case, run)
                run = next(row for row in model_trial.case_with_legacy_runs(case)["external_runs"] if row["id"] == run_id)
            except (KeyError, OSError, ValueError) as exc:
                raise HTTPException(status_code=409, detail="推論證據位置無效") from exc
        return case, run, run_root

    @app.get("/api/v1/fp-cases/{case_id}/external-runs/{run_id}/input-preview.png")
    def get_external_model_input_preview(case_id: str, run_id: str) -> Response:
        with app.state.fp_case_lock:
            _case, _run, run_root = get_external_run(case_id, run_id)
            path = run_root / "model_input.png"
            try:
                content = path.read_bytes()
            except OSError as exc:
                raise HTTPException(status_code=404, detail="模型輸入預覽不存在") from exc
        return Response(content, media_type="image/png", headers={
            "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
        })

    @app.get("/api/v1/fp-cases/{case_id}/external-runs/{run_id}/evidence.json")
    def download_external_model_evidence_json(case_id: str, run_id: str) -> Response:
        with app.state.fp_case_lock:
            _case, run, _run_root = get_external_run(case_id, run_id)
            content = json.dumps(public_case(run), ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode("utf-8")
        return Response(content, media_type="application/json", headers={
            "Content-Disposition": f'attachment; filename="{run_id}.json"',
            "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
        })

    @app.get("/api/v1/fp-cases/{case_id}/external-runs/{run_id}/evidence.zip")
    def download_external_model_evidence_zip(case_id: str, run_id: str) -> Response:
        with app.state.fp_case_lock:
            _case, run, run_root = get_external_run(case_id, run_id)
            output = BytesIO()
            with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("evidence.json", json.dumps(public_case(run), ensure_ascii=False, indent=2, allow_nan=False))
                for name in ("model_input.png", "source.png", "tensors.npz"):
                    path = run_root / name
                    if path.is_file():
                        archive.write(path, name)
            content = output.getvalue()
        return Response(content, media_type="application/zip", headers={
            "Content-Disposition": f'attachment; filename="{run_id}.zip"',
            "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
        })

    @app.get("/api/v1/models")
    def models() -> dict:
        try:
            names = catalog()
        except Exception as exc:
            raise HTTPException(status_code=503, detail={
                "code": "MODEL_CATALOG_UNAVAILABLE",
                "message": "The local model catalog could not be read.",
                "request_id": uuid.uuid4().hex,
            }) from exc
        return {"items": [{"model_id": name, "name": name, "available": True} for name in names]}

    def fewshot_sample_bank_path(sample_bank_id: str) -> Path:
        if (len(sample_bank_id) != 36 or not sample_bank_id.startswith("fsb_")
                or any(char not in "0123456789abcdef" for char in sample_bank_id[4:])):
            raise HTTPException(status_code=404, detail="找不到此樣本集")
        root = (app.state.curation_store.path.parent / "fewshot_sample_banks").resolve()
        target = (root / sample_bank_id).resolve()
        if target.parent != root:
            raise HTTPException(status_code=404, detail="找不到此樣本集")
        return target

    def fewshot_sample_bank_view(sample_bank_id: str, bank: dict) -> dict:
        from collections import Counter
        from sample_bank import training_head_ready

        labels = [str(label) for label in np.asarray(bank["labels"]).tolist()]
        vectors = np.asarray(bank["vectors"])
        return {
            "sample_bank_id": sample_bank_id,
            "model_id": str(bank["model"]),
            "target_res": int(bank["target_res"]),
            "object_source": str(bank.get("object_source") or "yolo"),
            "sample_count": len(labels),
            "class_counts": dict(sorted(Counter(labels).items())),
            "feature_dimension": int(vectors.shape[1]) if vectors.ndim == 2 else 0,
            "training_head_ready": training_head_ready(labels)["ready"],
        }

    @app.post("/api/v1/fewshot/sample-banks/import", status_code=201)
    def import_fewshot_sample_bank(request: ImportLegacyBankRequest) -> dict:
        from sample_bank import load_sample_bank, save_sample_bank

        [path] = _resolve_nativeapp_folder_list([request.folder], [request.folder_grant_id])
        try:
            source = Path(path).expanduser().resolve(strict=True)
            if any((source / name).is_symlink() for name in ("meta.json", "emb.npz")):
                raise ValueError("sample bank asset is a symbolic link")
            bank = load_sample_bank(source)
            vectors, labels = bank["vectors"], bank["labels"]
            if (not bank["model"] or bank["target_res"] <= 0 or bank["object_source"] not in {"yolo", "whole_image"}
                    or vectors.ndim != 2 or not vectors.size or not np.isfinite(vectors).all()
                    or labels.ndim != 1 or len(vectors) != len(labels)):
                raise ValueError("invalid sample bank metadata")
            sample_bank_id = "fsb_" + uuid.uuid4().hex
            destination = fewshot_sample_bank_path(sample_bank_id)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix=".import-", dir=destination.parent) as temp:
                staging = Path(temp) / "bank"
                save_sample_bank(staging, bank)
                (staging / "legacy-source.sha256").write_text(hashlib.sha256(os.fsencode(source)).hexdigest(), encoding="ascii")
                os.replace(staging, destination)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise HTTPException(status_code=422, detail="舊版樣本集不完整、損毀或不相容") from exc
        return {"sample_bank": fewshot_sample_bank_view(sample_bank_id, bank)}

    def execute_fewshot_sample_bank_job(job: _FewshotSampleBankJob) -> None:
        try:
            with app.state.lock:
                job.state, job.phase = "running", "embedding"
                job.message = "正在讀取樣本影像並準備特徵器"
                job.total = 100

            embedder: Callable | None = None

            def embed_fn(crop):
                nonlocal embedder
                if embedder is None:
                    if has_custom_object_model_loader or not has_custom_model_loader:
                        embedder = object_loader(
                            job.request.model_id, keep_aspect=True, target_res=224, head="cls",
                        )
                    else:
                        embedder = loader(job.request.model_id)
                return embedder(crop)

            def update_progress(done: int, total: int) -> None:
                with app.state.lock:
                    job.phase = "embedding"
                    job.done = max(0, int(done))
                    job.total = max(1, int(total))
                    job.message = f"正在建立樣本特徵 {job.done}/{job.total}"

            import sample_bank
            bank = sample_bank.build_sample_bank(
                [Path(folder) for folder in job.request.sample_folders],
                model=job.request.model_id,
                target_res=224,
                class_names=job.request.class_names or None,
                object_source=job.request.object_source,
                embed_fn=embed_fn,
                progress=update_progress,
            )
            sample_bank_id = "fsb_" + uuid.uuid4().hex
            bank_dir = fewshot_sample_bank_path(sample_bank_id)
            with app.state.lock:
                job.phase, job.message = "saving", "正在保存樣本集至 LV_CACHE_DIR"
            sample_bank.save_sample_bank(bank_dir, bank)
            result = fewshot_sample_bank_view(sample_bank_id, bank)
            with app.state.lock:
                job.result = result
                job.done = job.total = 100
                job.state, job.phase, job.message = "completed", "completed", "樣本集已建立並保存"
        except FileNotFoundError:
            with app.state.lock:
                job.state, job.phase, job.message = "failed", "failed", "MODEL_UNAVAILABLE"
                job.error = {
                    "code": "MODEL_UNAVAILABLE",
                    "message": "所選本機特徵模型權重無法載入。",
                    "request_id": job.job_id,
                }
        except ValueError:
            with app.state.lock:
                job.state, job.phase, job.message = "failed", "failed", "INVALID_SAMPLE_DATA"
                job.error = {
                    "code": "INVALID_SAMPLE_DATA",
                    "message": "找不到可用樣本；請確認影像格式、YOLO labels，或改選整張影像模式。",
                    "request_id": job.job_id,
                }
        except Exception:
            logger.exception("LV few-shot sample bank build failed (job=%s)", job.job_id)
            with app.state.lock:
                job.state, job.phase, job.message = "failed", "failed", "SAMPLE_BANK_BUILD_FAILED"
                job.error = {
                    "code": "SAMPLE_BANK_BUILD_FAILED",
                    "message": "建立樣本集失敗。請檢查本機模型權重、資料格式與 worker 記錄。",
                    "request_id": job.job_id,
                }

    @app.post("/api/v1/fewshot/sample-banks/jobs", status_code=202)
    def create_fewshot_sample_bank_job(request: CreateFewshotSampleBankJobRequest) -> dict:
        try:
            available = set(catalog())
        except Exception as exc:
            raise HTTPException(status_code=503, detail="無法讀取本機模型清單") from exc
        if request.model_id not in available:
            raise HTTPException(status_code=422, detail="所選本機特徵模型不存在或尚未安裝")
        granted_folders = _resolve_nativeapp_folder_list(
            request.sample_folders, request.folder_grant_ids,
        )
        folders = []
        for value in granted_folders:
            try:
                folder = Path(value).expanduser().resolve(strict=True)
            except (OSError, RuntimeError) as exc:
                raise HTTPException(status_code=422, detail="樣本資料夾不存在或無法讀取") from exc
            if not folder.is_dir():
                raise HTTPException(status_code=422, detail="樣本資料夾不存在或無法讀取")
            folders.append(str(folder))
        normalized = request.model_copy(update={"sample_folders": folders, "folder_grant_ids": []})
        job_id = uuid.uuid4().hex
        job = _FewshotSampleBankJob(job_id=job_id, request=normalized)
        with app.state.lock:
            if has_active_job():
                raise HTTPException(status_code=409, detail={
                    "code": "JOB_ALREADY_RUNNING",
                    "message": "請等目前分析完成後再建立樣本集。",
                    "request_id": job_id,
                })
            app.state.fewshot_sample_bank_jobs[job_id] = job
        threading.Thread(
            target=execute_fewshot_sample_bank_job,
            args=(job,),
            daemon=True,
            name=f"lv-fewshot-{job_id[:8]}",
        ).start()
        return {"job_id": job_id, "state": job.state}

    @app.get("/api/v1/fewshot/jobs/{job_id}")
    def get_fewshot_sample_bank_job(job_id: str) -> dict:
        with app.state.lock:
            job = (app.state.fewshot_sample_bank_jobs.get(job_id)
                   or app.state.fewshot_scan_jobs.get(job_id)
                   or app.state.fewshot_monitor_scan_jobs.get(job_id))
            if job is None:
                raise HTTPException(status_code=404, detail="找不到以樣搜樣工作")
            return _fewshot_sample_bank_job_view(job)

    @app.get("/api/v1/fewshot/sample-banks/{sample_bank_id}")
    def get_fewshot_sample_bank(sample_bank_id: str) -> dict:
        bank_dir = fewshot_sample_bank_path(sample_bank_id)
        if not bank_dir.is_dir():
            raise HTTPException(status_code=404, detail="找不到此樣本集")
        try:
            import sample_bank
            bank = sample_bank.load_sample_bank(bank_dir)
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=422, detail="樣本集損毀或格式不相容") from exc
        return {"sample_bank": fewshot_sample_bank_view(sample_bank_id, bank)}

    def fewshot_scan_public_records(records: list[dict]) -> list[dict]:
        output = []
        for index, record in enumerate(records):
            output.append({
                "index": index,
                "item_id": str(record["item_id"]),
                "filename": Path(record["image_path"]).name,
                "bbox": [float(value) for value in record["bbox"]],
                "obj_index": int(record.get("obj_index") or 0),
                "label": str(record.get("label") or ""),
                "suggested_class": str(record.get("suggested_class") or ""),
                "similarity": float(record.get("similarity") or 0.0),
                "reason": str(record.get("reason") or ""),
            })
        return output

    def execute_fewshot_scan_job(
        job: _FewshotScanJob, bank: dict, roots: list[Path], image_paths: list[Path],
        class_names: list[str] | None,
    ) -> None:
        try:
            with app.state.lock:
                job.state, job.phase = "running", "scanning"
                job.total = len(image_paths)
                job.message = f"正在海掃 {job.total} 張影像"

            embedder: Callable | None = None

            def embed_fn(crop):
                nonlocal embedder
                if embedder is None:
                    if has_custom_object_model_loader or not has_custom_model_loader:
                        embedder = object_loader(
                            bank["model"], keep_aspect=True,
                            target_res=int(bank["target_res"]), head="cls",
                        )
                    else:
                        embedder = loader(bank["model"])
                return embedder(crop)

            def update_progress(data: dict) -> None:
                with app.state.lock:
                    job.phase = "scanning"
                    job.done = max(0, int(data.get("images_processed") or 0))
                    job.total = max(1, int(data.get("images_total") or len(image_paths)))
                    scored = int(data.get("objects_scored") or 0)
                    job.message = f"海掃 {job.done}/{job.total} 張影像 · 已評分 {scored} 個候選"

            from object_eval import dataset_cache_dir
            import al_batch

            confidence_key = round(float(job.request.min_proposal_conf) * 1000)
            checkpoint_dir = dataset_cache_dir(
                roots[0],
                f"fewshot_retrieve_{job.request.sample_bank_id}_k{job.request.k}_c{confidence_key}",
            )
            result = al_batch.run_batched(
                image_paths,
                model_dir=None,
                feature_extractor={"model": bank["model"], "target_res": bank["target_res"]},
                checkpoint_dir=checkpoint_dir,
                objective="retrieve",
                ref_vectors=bank["vectors"],
                ref_labels=[str(label) for label in bank["labels"]],
                k=int(job.request.k),
                object_source=str(bank.get("object_source") or "yolo"),
                class_names=class_names,
                dataset_dirs=roots,
                embed_fn=embed_fn,
                progress=update_progress,
                resume=True,
                on_identity_mismatch="restart",
                min_proposal_conf=float(job.request.min_proposal_conf),
                batch_size=20,
            )
            records_by_id = {}
            for record in result.get("topk_records") or []:
                records_by_id.setdefault(str(record.get("item_id") or ""), record)
            records = [record for item_id, record in records_by_id.items() if item_id]
            scan_id = "fss_" + uuid.uuid4().hex
            public_records = fewshot_scan_public_records(records)
            with app.state.fewshot_lock:
                app.state.fewshot_scans[scan_id] = {
                    "sample_bank_id": job.request.sample_bank_id,
                    "model_id": str(bank["model"]),
                    "target_res": int(bank["target_res"]),
                    "object_source": str(bank.get("object_source") or "yolo"),
                    "target_folders": [str(root) for root in roots],
                    "records": records,
                }
            with app.state.lock:
                job.result = {
                    "scan_id": scan_id,
                    "sample_bank_id": job.request.sample_bank_id,
                    "model_id": str(bank["model"]),
                    "target_res": int(bank["target_res"]),
                    "object_source": str(bank.get("object_source") or "yolo"),
                    "k": int(job.request.k),
                    "images_total": int(result.get("images_total") or len(image_paths)),
                    "images_processed": int(result.get("images_processed") or 0),
                    "objects_scored": int(result.get("objects_scored") or 0),
                    "candidate_count": len(public_records),
                    "done": bool(result.get("done")),
                    "candidates": public_records,
                }
                job.done = job.total = len(image_paths)
                job.state, job.phase, job.message = "completed", "completed", "海掃完成"
        except FileNotFoundError:
            with app.state.lock:
                job.state, job.phase, job.message = "failed", "failed", "MODEL_UNAVAILABLE"
                job.error = {
                    "code": "MODEL_UNAVAILABLE",
                    "message": "樣本集所綁定的本機特徵模型權重無法載入。",
                    "request_id": job.job_id,
                }
        except ValueError:
            with app.state.lock:
                job.state, job.phase, job.message = "failed", "failed", "SCAN_INPUT_INVALID"
                job.error = {
                    "code": "SCAN_INPUT_INVALID",
                    "message": "無法海掃此資料集；請確認樣本集、標註格式與特徵模型相容。",
                    "request_id": job.job_id,
                }
        except Exception:
            logger.exception("LV few-shot scan failed (job=%s)", job.job_id)
            with app.state.lock:
                job.state, job.phase, job.message = "failed", "failed", "SCAN_FAILED"
                job.error = {
                    "code": "SCAN_FAILED",
                    "message": "海掃失敗。請檢查資料集、模型權重與 worker 記錄。",
                    "request_id": job.job_id,
                }

    @app.post("/api/v1/fewshot/scans/jobs", status_code=202)
    def create_fewshot_scan_job(request: CreateFewshotScanJobRequest) -> dict:
        granted_folders = _resolve_nativeapp_folder_list(
            request.target_folders, request.folder_grant_ids,
        )
        request = request.model_copy(update={
            "target_folders": granted_folders,
            "folder_grant_ids": [],
        })
        bank_dir = fewshot_sample_bank_path(request.sample_bank_id)
        try:
            import sample_bank
            bank = sample_bank.load_sample_bank(bank_dir)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="找不到此樣本集") from exc
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=422, detail="樣本集損毀或格式不相容") from exc
        try:
            available = set(catalog())
        except Exception as exc:
            raise HTTPException(status_code=503, detail="無法讀取本機模型清單") from exc
        if str(bank["model"]) not in available:
            raise HTTPException(status_code=422, detail="樣本集所綁定的本機特徵模型尚未安裝")

        roots = []
        image_paths: list[Path] = []
        class_names = None
        for value in request.target_folders:
            try:
                root = Path(value).expanduser().resolve(strict=True)
            except (OSError, RuntimeError) as exc:
                raise HTTPException(status_code=422, detail="目標資料夾不存在或無法讀取") from exc
            if not root.is_dir():
                raise HTTPException(status_code=422, detail="目標資料夾不存在或無法讀取")
            roots.append(root)
        from object_eval import classes_for, list_images
        for root in roots:
            image_paths.extend(list_images(root))
            class_names = class_names or classes_for(root)
        image_paths = sorted(set(image_paths), key=lambda path: str(path))
        if not image_paths:
            raise HTTPException(status_code=422, detail="目標資料夾找不到支援的影像")

        normalized = request.model_copy(update={"target_folders": [str(root) for root in roots]})
        job_id = uuid.uuid4().hex
        job = _FewshotScanJob(job_id=job_id, request=normalized, total=len(image_paths))
        with app.state.lock:
            if has_active_job():
                raise HTTPException(status_code=409, detail={
                    "code": "JOB_ALREADY_RUNNING",
                    "message": "請等目前分析完成後再開始海掃。",
                    "request_id": job_id,
                })
            app.state.fewshot_scan_jobs[job_id] = job
        threading.Thread(
            target=execute_fewshot_scan_job,
            args=(job, bank, roots, image_paths, class_names),
            daemon=True,
            name=f"lv-fewshot-scan-{job_id[:8]}",
        ).start()
        return {"job_id": job_id, "state": job.state}

    @app.get("/api/v1/fewshot/scans/{scan_id}/records/{index}/preview.jpg")
    def get_fewshot_scan_candidate_preview(scan_id: str, index: int) -> Response:
        if (len(scan_id) != 36 or not scan_id.startswith("fss_")
                or any(char not in "0123456789abcdef" for char in scan_id[4:])):
            raise HTTPException(status_code=404, detail="找不到此海掃結果")
        with app.state.fewshot_lock:
            scan = app.state.fewshot_scans.get(scan_id)
            if scan is None or index < 0 or index >= len(scan["records"]):
                raise HTTPException(status_code=404, detail="找不到此海掃候選")
            record = scan["records"][index]
        try:
            image_path = Path(record["image_path"]).resolve(strict=True)
            if not image_path.is_file() or _sha256_file(image_path)[:16] != str(record["item_id"]).split(":", 1)[0]:
                raise OSError("source changed")
        except (KeyError, OSError, RuntimeError) as exc:
            raise HTTPException(status_code=409, detail="候選原始影像已變更或無法讀取，請重新海掃") from exc
        image = safe_open_image(image_path)
        if image is None:
            raise HTTPException(status_code=404, detail="候選原始影像無法解碼")
        crop = crop_bbox(image, *record["bbox"], pad=0.1)
        crop.thumbnail((768, 768))
        output = BytesIO()
        crop.convert("RGB").save(output, format="JPEG", quality=86, optimize=True)
        return Response(content=output.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/api/v1/fewshot/sample-banks/add-candidates")
    def add_fewshot_candidates_to_bank(request: AddFewshotCandidatesRequest) -> dict:
        bank_dir = fewshot_sample_bank_path(request.sample_bank_id)
        with app.state.fewshot_lock:
            scan = app.state.fewshot_scans.get(request.scan_id)
            if scan is None:
                raise HTTPException(status_code=404, detail="找不到此 worker 的海掃結果；請重新海掃")
            if scan["sample_bank_id"] != request.sample_bank_id:
                raise HTTPException(status_code=409, detail="海掃結果與所選樣本集不相符")
            try:
                import sample_bank
                bank = sample_bank.load_sample_bank(bank_dir)
            except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
                raise HTTPException(status_code=422, detail="樣本集損毀或格式不相容") from exc
            if (str(bank["model"]) != scan["model_id"]
                    or int(bank["target_res"]) != scan["target_res"]
                    or str(bank.get("object_source") or "yolo") != scan["object_source"]):
                raise HTTPException(status_code=409, detail="樣本集特徵身分已變更；請重新海掃")

            records_by_id = {str(record["item_id"]): record for record in scan["records"]}
            unique_ids = list(dict.fromkeys(request.item_ids))
            missing = [item_id for item_id in unique_ids if item_id not in records_by_id]
            if missing:
                raise HTTPException(status_code=422, detail="海掃候選清單已過期；請重新整理後再試")
            eligible = {
                item_id for item_id in unique_ids
                if float(records_by_id[item_id].get("similarity") or 0.0) >= request.theta
            }
            if len(eligible) != len(unique_ids):
                raise HTTPException(status_code=422, detail="只可採納達目前相似度門檻的候選")
            if set(request.class_overrides) - set(unique_ids):
                raise HTTPException(status_code=422, detail="類別修改清單包含未選取的候選")

            known_classes = {str(label) for label in np.asarray(bank["labels"]).tolist()}
            for label in request.class_overrides.values():
                if label not in known_classes:
                    raise HTTPException(status_code=422, detail="候選類別必須來自目前樣本集")
            existing_ids = {
                str(item["item_id"]) for item in bank.get("provenance") or [] if item.get("item_id")
            }
            additions = [item_id for item_id in unique_ids if item_id not in existing_ids]
            skipped = len(request.item_ids) - len(additions)
            if not additions:
                return {
                    "added": 0,
                    "skipped": skipped,
                    "sample_bank": fewshot_sample_bank_view(request.sample_bank_id, bank),
                }

            objmeta = []
            provenance = []
            for item_id in additions:
                record = records_by_id[item_id]
                label = request.class_overrides.get(item_id) or str(record.get("suggested_class") or "")
                if not label:
                    raise HTTPException(status_code=422, detail="候選沒有可採納的建議類別")
                try:
                    path = Path(record["image_path"]).resolve(strict=True)
                    if not path.is_file() or _sha256_file(path)[:16] != item_id.split(":", 1)[0]:
                        raise OSError("source changed")
                except (KeyError, OSError, RuntimeError) as exc:
                    raise HTTPException(status_code=409, detail="候選原始影像已變更或無法讀取，請重新海掃") from exc
                bbox = [float(value) for value in record["bbox"]]
                objmeta.append({
                    "image_path": str(path),
                    "bbox": bbox,
                    "label": label,
                    "obj_index": int(record.get("obj_index") or 0),
                })
                provenance.append({
                    "image_path": str(path),
                    "bbox": bbox,
                    "label": label,
                    "item_id": item_id,
                })

            embedder: Callable | None = None

            def embed_fn(crop):
                nonlocal embedder
                if embedder is None:
                    if has_custom_object_model_loader or not has_custom_model_loader:
                        embedder = object_loader(
                            bank["model"], keep_aspect=True,
                            target_res=int(bank["target_res"]), head="cls",
                        )
                    else:
                        embedder = loader(bank["model"])
                return embedder(crop)

            from anomaly_tool import _object_embeddings
            vectors = np.asarray(
                _object_embeddings(objmeta, bank["model"], embed_fn), dtype=np.float32,
            )
            merged = sample_bank.append_sample(
                bank_dir,
                vectors=vectors,
                labels=[item["label"] for item in objmeta],
                provenance=provenance,
            )
            return {
                "added": len(additions),
                "skipped": skipped,
                "sample_bank": fewshot_sample_bank_view(request.sample_bank_id, merged),
            }

    def dataset_output_destination(folder: str | None, grant_id: str | None, sources: list[str] | list[Path], kind: str) -> Path:
        if folder and folder.strip():
            [location] = _resolve_nativeapp_folder_list([folder], [grant_id])
            return Path(location).expanduser().resolve()
        if grant_id:
            raise HTTPException(status_code=422, detail="請選擇符合資料夾授權的輸出位置")
        if not sources:
            raise ValueError("no source dataset for the default output location")
        from object_eval import dataset_cache_dir
        from react_anomaly import cache_root

        destination = dataset_cache_dir(sources[0], kind)
        if destination.is_symlink() or destination.parent.is_symlink():
            raise ValueError("invalid default output location")
        destination = destination.resolve()
        if not destination.is_relative_to(cache_root()):
            raise ValueError("default output is outside application cache")
        for source in sources:
            source_path = Path(source).resolve()
            if destination.is_relative_to(source_path) or source_path.is_relative_to(destination):
                raise ValueError("default output overlaps a source dataset")
        return destination

    @app.post("/api/v1/fewshot/scans/exports")
    def export_fewshot_scan(request: ExportFewshotCandidatesRequest) -> dict:
        with app.state.fewshot_lock:
            scan = app.state.fewshot_scans.get(request.scan_id)
            if scan is None:
                raise HTTPException(status_code=404, detail="找不到此 worker 的海掃結果；請重新海掃")
            if scan["sample_bank_id"] != request.sample_bank_id:
                raise HTTPException(status_code=409, detail="海掃結果與所選樣本集不相符")
            try:
                import sample_bank
                bank_dir = fewshot_sample_bank_path(request.sample_bank_id)
                bank = sample_bank.load_sample_bank(bank_dir)
            except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
                raise HTTPException(status_code=422, detail="樣本集損毀或格式不相容") from exc
            if (str(bank["model"]) != scan["model_id"]
                    or int(bank["target_res"]) != scan["target_res"]
                    or str(bank.get("object_source") or "yolo") != scan["object_source"]):
                raise HTTPException(status_code=409, detail="樣本集特徵身分已變更；請重新海掃")

            records = scan["records"]
            records_by_id = {str(record["item_id"]): record for record in records}
            accepted_ids = set(request.accepted_item_ids)
            if accepted_ids - set(records_by_id):
                raise HTTPException(status_code=422, detail="海掃候選清單已過期；請重新海掃")
            eligible_ids = {
                item_id for item_id, record in records_by_id.items()
                if float(record.get("similarity") or 0.0) >= request.theta
            }
            if accepted_ids - eligible_ids:
                raise HTTPException(status_code=422, detail="只可匯出達目前相似度門檻的候選")
            if set(request.class_overrides) - accepted_ids:
                raise HTTPException(status_code=422, detail="類別修改清單包含未採納的候選")

            class_names = sorted({str(label) for label in np.asarray(bank["labels"]).tolist()})
            if any(label not in class_names for label in request.class_overrides.values()):
                raise HTTPException(status_code=422, detail="候選類別必須來自目前樣本集")
            decisions = []
            for index, record in enumerate(records):
                item_id = str(record["item_id"])
                similarity = float(record.get("similarity") or 0.0)
                if similarity < request.theta:
                    decision, final_class = "pending", None
                elif item_id not in accepted_ids:
                    decision, final_class = "skipped", None
                else:
                    suggested = str(record.get("suggested_class") or "")
                    final_class = request.class_overrides.get(item_id, suggested)
                    if not final_class:
                        raise HTTPException(status_code=422, detail="採納候選沒有可匯出的類別")
                    decision = "relabeled" if final_class != suggested else "accepted"
                    try:
                        source = Path(record["image_path"]).resolve(strict=True)
                        if not source.is_file() or _sha256_file(source)[:16] != item_id.split(":", 1)[0]:
                            raise OSError("source changed")
                    except (KeyError, OSError, RuntimeError) as exc:
                        raise HTTPException(status_code=409, detail="候選原始影像已變更或無法讀取，請重新海掃") from exc
                decisions.append({"item": index, "decision": decision, "final_class": final_class})

            try:
                import retrieval_export
                out_dir = dataset_output_destination(request.output_dir, request.output_folder_grant_id, scan["target_folders"], "fewshot_out")
                if any((out_dir / directory).is_symlink() for directory in ("labels", "images")):
                    raise ValueError("linked export directory")
                if request.copy_images and any(
                        (out_dir / "images" / Path(records_by_id[item_id]["image_path"]).name).is_symlink()
                        for item_id in accepted_ids):
                    raise ValueError("linked export image destination")
                result = retrieval_export.export_retrieval(
                    records,
                    decisions,
                    out_dir,
                    class_names=class_names,
                    source_dirs=scan["target_folders"],
                    copy_images=request.copy_images,
                )
            except ValueError as exc:
                # The helper checks C6 before writing. Keep local source/output paths out of API errors.
                raise HTTPException(status_code=422, detail="輸出資料夾不安全或無法匯出") from exc
            except (OSError, RuntimeError) as exc:
                raise HTTPException(status_code=500, detail="寫入匯出資料時失敗") from exc
            return result

    def fewshot_monitor_workspace(monitor_workspace_id: str) -> dict:
        if (len(monitor_workspace_id) != 36 or not monitor_workspace_id.startswith("fwm_")
                or any(char not in "0123456789abcdef" for char in monitor_workspace_id[4:])):
            raise HTTPException(status_code=404, detail="找不到此監看工作區")
        with app.state.fewshot_lock:
            workspace = app.state.fewshot_monitor_workspaces.get(monitor_workspace_id)
        if workspace is None:
            raise HTTPException(status_code=404, detail="找不到此 worker 的監看工作區；請重新初始化")
        try:
            assert_fewshot_monitor_artifacts(workspace["path"])
        except (OSError, RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail="監看工作區包含無法安全讀取的檔案") from exc
        return workspace

    def fewshot_monitor_status(workspace: dict) -> dict:
        import al_service
        import al_workspace

        status = al_service.status(workspace["path"])
        queue = al_workspace.read_queue(workspace["path"])
        labels_by_id = {str(item.get("id") or ""): item for item in al_workspace.read_labels(workspace["path"])}
        last = status.get("last_run") or {}
        last_run = ({key: last.get(key) for key in (
            "run_id", "at", "new", "changed", "deleted", "objects_scored",
            "queue_len", "model_version", "objective", "done",
        )} if last else None)
        items = []
        for index, item in enumerate(queue):
            human = labels_by_id.get(str(item.get("id") or ""), {})
            items.append({
                "index": index,
                "item_id": str(item.get("id") or ""),
                "filename": Path(str(item.get("image_path") or "candidate")).name,
                "bbox": [float(value) for value in item.get("bbox", [0.5, 0.5, 1.0, 1.0])],
                "obj_index": int(item.get("obj_index") or 0),
                "suggested_class": str(item.get("suggested_class") or ""),
                "similarity": float(item.get("similarity") or 0.0),
                "reason": str(item.get("reason") or ""),
                "run_id": str(item.get("run_id") or ""),
                "status": str(item.get("status") or "pending"),
                "human_decision": human.get("decision"),
                "human_label": str(human.get("label") or ""),
            })
        return {
            "monitor_workspace_id": workspace["id"],
            "k": workspace["k"],
            "last_run": last_run,
            "queue_len": len(queue),
            "locked": bool(status.get("locked")),
            "items": items,
        }

    def assert_fewshot_monitor_artifacts(path: Path) -> None:
        artifacts = ("profile.yaml", "state.json", "queue.jsonl", "labels.jsonl", "runs", "al_batch_ck", "lock")
        if path.resolve() != path or any((path / name).is_symlink() for name in artifacts):
            raise ValueError("linked monitor workspace artifact")
        if any(file.is_symlink() for file in (path / "runs").glob("*.json")):
            raise ValueError("linked monitor run summary")

    def resolve_fewshot_monitor_location(request: FewshotMonitorLocation) -> dict:
        import al_workspace
        import sample_bank

        try:
            bank_dir = fewshot_sample_bank_path(request.sample_bank_id)
            bank = sample_bank.load_sample_bank(bank_dir)
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=404, detail="找不到此樣本集或樣本集格式不相容") from exc
        target_folders = _resolve_nativeapp_folder_list(request.target_folders, request.folder_grant_ids)
        roots: list[Path] = []
        for value in target_folders:
            try:
                root = Path(value).expanduser().resolve(strict=True)
            except (OSError, RuntimeError) as exc:
                raise HTTPException(status_code=422, detail="目標資料夾不存在或無法讀取") from exc
            if not root.is_dir():
                raise HTTPException(status_code=422, detail="目標資料夾不存在或無法讀取")
            roots.append(root)
        workspace_path = dataset_output_destination(request.workspace_dir, request.workspace_folder_grant_id, roots, "fewshot_watch")
        if any(workspace_path.is_relative_to(source) or source.is_relative_to(workspace_path) for source in [bank_dir, *roots]):
            raise ValueError("monitor workspace overlaps a selected source")
        al_workspace.assert_safe_workspace(workspace_path, roots)
        assert_fewshot_monitor_artifacts(workspace_path)
        return {
            "path": workspace_path,
            "sample_bank_dir": bank_dir,
            "target_folders": roots,
            "classes": sorted({str(label) for label in np.asarray(bank["labels"]).tolist()}),
        }

    def load_scoped_fewshot_monitor_profile(workspace: dict) -> dict:
        import al_workspace

        assert_fewshot_monitor_artifacts(workspace["path"])
        profile = al_workspace.load_profile(workspace["path"])
        folders = profile["watch_folders"]
        if (not isinstance(folders, list) or any(not isinstance(folder, str) or not Path(folder).is_absolute() for folder in folders)
                or len(folders) != len(workspace["target_folders"])):
            raise ValueError("unsupported monitor folders")
        roots = [Path(folder).resolve() for folder in folders]
        if sorted(roots) != sorted(workspace["target_folders"]):
            raise ValueError("monitor profile folders differ from the selected targets")
        bank_ref = profile["sample_bank_dir"]
        if not isinstance(bank_ref, str) or not Path(bank_ref).is_absolute():
            raise ValueError("unsupported sample bank reference")
        profile_bank = Path(bank_ref).resolve()
        bank_dir = workspace["sample_bank_dir"]
        if profile_bank != bank_dir:
            receipt = bank_dir / "legacy-source.sha256"
            if (receipt.is_symlink() or not receipt.is_file()
                    or receipt.read_text(encoding="ascii") != hashlib.sha256(os.fsencode(profile_bank)).hexdigest()):
                raise ValueError("monitor profile sample bank differs from the selected sample bank")
        if profile["objective"] != "retrieve" or type(profile["k"]) is not int or not 10 <= profile["k"] <= 500:
            raise ValueError("unsupported few-shot monitor settings")
        return {**profile, "watch_folders": [str(root) for root in roots], "sample_bank_dir": str(bank_dir)}

    def register_fewshot_monitor(workspace: dict, k: int) -> dict:
        with app.state.fewshot_lock:
            workspace_id = next((key for key, active in app.state.fewshot_monitor_workspaces.items()
                                 if active["path"] == workspace["path"]), None)
            opened = {**workspace, "id": workspace_id or ("fwm_" + uuid.uuid4().hex), "k": k}
            status = fewshot_monitor_status(opened)
            app.state.fewshot_monitor_workspaces[opened["id"]] = opened
            return status

    @app.post("/api/v1/fewshot/monitors/workspaces/open")
    def open_fewshot_monitor_workspace(request: FewshotMonitorLocation) -> dict:
        import yaml

        try:
            workspace = resolve_fewshot_monitor_location(request)
            public_workspace = (request.workspace_dir or "") if os.environ.get("NATIVEAPP_APP_ID", "").strip() else str(workspace["path"])
            if not (workspace["path"] / "profile.yaml").exists():
                return {"monitor": None, "workspace_dir": public_workspace}
            profile = load_scoped_fewshot_monitor_profile(workspace)
            return {
                "monitor": register_fewshot_monitor(workspace, profile["k"]),
                "workspace_dir": public_workspace,
            }
        except (OSError, RuntimeError, ValueError, TypeError, KeyError, AttributeError, yaml.YAMLError) as exc:
            raise HTTPException(status_code=422, detail="無法讀回監看設定，請確認工作區、樣本集及目標資料夾相符") from exc

    @app.post("/api/v1/fewshot/monitors/workspaces", status_code=201)
    def create_fewshot_monitor_workspace(request: CreateFewshotMonitorWorkspaceRequest) -> dict:
        import al_service

        try:
            workspace = resolve_fewshot_monitor_location(request)
            workspace_path = workspace["path"]
            roots = workspace["target_folders"]
            with app.state.fewshot_lock:
                prior_ids = [key for key, prior in app.state.fewshot_monitor_workspaces.items()
                             if prior["path"] == workspace_path]
            with app.state.lock:
                if any(job.monitor_workspace_id in prior_ids
                       and job.state in {"queued", "running", "cancelling"}
                       for job in app.state.fewshot_monitor_scan_jobs.values()):
                    raise HTTPException(status_code=409, detail="監看掃描進行中，無法重新初始化工作區")
            al_service.init_workspace(
                workspace_path,
                name=roots[0].name or "以樣搜樣監看",
                watch_folders=[str(root) for root in roots],
                model_dir="",
                objective="retrieve",
                k=int(request.k),
                sample_bank_dir=str(workspace["sample_bank_dir"]),
            )
            return register_fewshot_monitor(workspace, request.k)
        except (OSError, RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail="監看工作區不安全或無法初始化") from exc

    def execute_fewshot_monitor_scan_job(job: _FewshotMonitorScanJob, workspace: dict) -> None:
        try:
            with app.state.lock:
                job.state, job.phase, job.message = "running", "scanning", "正在執行以樣搜樣監看掃描"
            import al_service

            embedder: Callable | None = None

            def embed_fn(crop):
                nonlocal embedder
                if embedder is None:
                    import sample_bank
                    bank = sample_bank.load_sample_bank(workspace["sample_bank_dir"])
                    if has_custom_object_model_loader or not has_custom_model_loader:
                        embedder = object_loader(
                            bank["model"], keep_aspect=True,
                            target_res=int(bank["target_res"]), head="cls",
                        )
                    else:
                        embedder = loader(bank["model"])
                return embedder(crop)

            def update_progress(data: dict) -> None:
                with app.state.lock:
                    job.phase = "scanning"
                    job.done = max(0, int(data.get("images_processed") or 0))
                    job.total = max(1, int(data.get("images_total") or 1))
                    job.message = f"監看掃描 {job.done}/{job.total} 張影像"

            profile = load_scoped_fewshot_monitor_profile(workspace)
            if profile["k"] != workspace["k"]:
                raise ValueError("monitor profile settings changed; reopen the workspace")
            result = al_service.run_once(workspace["path"], embed_fn=embed_fn, progress=update_progress, profile=profile)
            if result.get("status") != "ok":
                with app.state.lock:
                    job.state, job.phase, job.message = "failed", "failed", "監看掃描未完成"
                    job.error = {
                        "code": "MONITOR_SCAN_FAILED",
                        "message": "監看掃描未完成。請確認工作區、樣本集與目標資料夾。",
                        "request_id": job.job_id,
                    }
                return
            status = fewshot_monitor_status(workspace)
            summary = status.get("last_run") or {}
            with app.state.lock:
                job.result = {
                    "status": "ok",
                    "run_id": summary.get("run_id") or result.get("run_id"),
                    "new": int(summary.get("new") or 0),
                    "changed": int(summary.get("changed") or 0),
                    "deleted": int(summary.get("deleted") or 0),
                    "objects_scored": int(summary.get("objects_scored") or 0),
                    "queue_len": status["queue_len"],
                    "done": bool(summary.get("done")),
                }
                job.done = job.total = max(job.total, 1)
                job.state, job.phase, job.message = "completed", "completed", "監看掃描完成"
        except Exception:
            logger.exception("LV few-shot monitor scan failed (job=%s)", job.job_id)
            with app.state.lock:
                job.state, job.phase, job.message = "failed", "failed", "監看掃描失敗"
                job.error = {
                    "code": "MONITOR_SCAN_FAILED",
                    "message": "監看掃描失敗。請檢查資料夾、樣本集與 worker 記錄。",
                    "request_id": job.job_id,
                }

    @app.post("/api/v1/fewshot/monitors/scans/jobs", status_code=202)
    def create_fewshot_monitor_scan_job(request: CreateFewshotMonitorScanRequest) -> dict:
        workspace = fewshot_monitor_workspace(request.monitor_workspace_id)
        job_id = uuid.uuid4().hex
        job = _FewshotMonitorScanJob(job_id=job_id, monitor_workspace_id=request.monitor_workspace_id)
        with app.state.lock:
            if has_active_job():
                raise HTTPException(status_code=409, detail={
                    "code": "JOB_ALREADY_RUNNING",
                    "message": "請等目前分析完成後再開始監看掃描。",
                    "request_id": job_id,
                })
            app.state.fewshot_monitor_scan_jobs[job_id] = job
        threading.Thread(
            target=execute_fewshot_monitor_scan_job,
            args=(job, workspace),
            daemon=True,
            name=f"lv-fewshot-monitor-{job_id[:8]}",
        ).start()
        return {"job_id": job_id, "state": job.state}

    @app.get("/api/v1/fewshot/monitors/workspaces/{monitor_workspace_id}")
    def get_fewshot_monitor_workspace(monitor_workspace_id: str) -> dict:
        return fewshot_monitor_status(fewshot_monitor_workspace(monitor_workspace_id))

    @app.get("/api/v1/fewshot/monitors/workspaces/{monitor_workspace_id}/queue/{index}/preview.jpg")
    def get_fewshot_monitor_queue_preview(monitor_workspace_id: str, index: int) -> Response:
        workspace = fewshot_monitor_workspace(monitor_workspace_id)
        import al_workspace
        queue = al_workspace.read_queue(workspace["path"])
        if index < 0 or index >= len(queue):
            raise HTTPException(status_code=404, detail="找不到此監看候選")
        record = queue[index]
        try:
            image_path = Path(record["image_path"]).resolve(strict=True)
            item_id = str(record.get("id") or "")
            if (not any(image_path.is_relative_to(root) for root in workspace["target_folders"])
                    or not image_path.is_file() or _sha256_file(image_path)[:16] != item_id.split(":", 1)[0]):
                raise OSError("source changed")
        except (KeyError, OSError, RuntimeError) as exc:
            raise HTTPException(status_code=409, detail="候選原始影像已變更或無法讀取，請重新監看掃描") from exc
        image = safe_open_image(image_path)
        if image is None:
            raise HTTPException(status_code=404, detail="候選原始影像無法解碼")
        crop = crop_bbox(image, *record.get("bbox", [0.5, 0.5, 1.0, 1.0]), pad=0.1)
        crop.thumbnail((768, 768))
        output = BytesIO()
        crop.convert("RGB").save(output, format="JPEG", quality=86, optimize=True)
        return Response(content=output.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/api/v1/fewshot/monitors/workspaces/{monitor_workspace_id}/labels")
    def label_fewshot_monitor_item(
        monitor_workspace_id: str, request: LabelFewshotMonitorItemRequest,
    ) -> dict:
        workspace = fewshot_monitor_workspace(monitor_workspace_id)
        import al_workspace
        queue = al_workspace.read_queue(workspace["path"])
        if not any(str(item.get("id") or "") == request.item_id for item in queue):
            raise HTTPException(status_code=404, detail="找不到此監看候選")
        label = request.label.strip()
        if request.decision == "defect" and label not in workspace["classes"]:
            raise HTTPException(status_code=422, detail="採納類別必須來自目前樣本集")
        with app.state.lock:
            if any(job.monitor_workspace_id == monitor_workspace_id
                   and job.state in {"queued", "running", "cancelling"}
                   for job in app.state.fewshot_monitor_scan_jobs.values()):
                raise HTTPException(status_code=409, detail="監看掃描進行中，請完成後再標記佇列")
        import time
        al_workspace.append_label(workspace["path"], {
            "id": request.item_id,
            "decision": request.decision,
            "label": label,
            "decided_at": time.time(),
        })
        return {"decision": request.decision, "item_id": request.item_id}

    @app.get("/api/v1/fewshot/monitors/workspaces/{monitor_workspace_id}/profile.yaml")
    def export_fewshot_monitor_profile(monitor_workspace_id: str) -> Response:
        workspace = fewshot_monitor_workspace(monitor_workspace_id)
        profile = Path(workspace["path"]) / "profile.yaml"
        if not profile.is_file():
            raise HTTPException(status_code=404, detail="找不到監看設定；請重新初始化")
        return Response(
            content=profile.read_bytes(),
            media_type="application/yaml",
            headers={"Content-Disposition": f'attachment; filename="al_profile_{monitor_workspace_id}.yaml"'},
        )

    def execute(job: _Job) -> None:
        try:
            with app.state.lock:
                job.state, job.phase, job.message = "running", "discovery", "Scanning image folders"
            selected_models = job.request.model_ids or (
                [job.request.model_id] if job.request.model_id else []
            )
            selected_methods = job.request.methods or [job.request.method]
            available_models = set(catalog())
            if not selected_models or any(name not in available_models for name in selected_models):
                raise VisualizationInputError("MODEL_UNAVAILABLE", "A selected model is not installed.")

            def update_progress(done: int, total: int) -> None:
                with app.state.lock:
                    job.phase = "embedding"
                    job.done = done
                    job.total = total
                    job.message = f"Extracting embeddings ({done}/{total})"

            label_overrides = {}
            object_label_overrides: dict[str, str] = {}
            try:
                import readback_store as _readback_store
                if job.request.unit == "object":
                    for correction in _readback_store.load_changelog():
                        crop_name = str(correction.get("filename", ""))
                        if re.search(r"__obj\d+\.jpg$", crop_name):
                            object_label_overrides[correction["sha256"]] = correction["new_label"]
                else:
                    label_overrides = _readback_store.load_overlay()
            except OSError:
                logger.exception("LV read-back overlay could not be loaded")

            result = run_image_visualization(
                job.request.folders,
                model_names=selected_models,
                methods=selected_methods,
                mode=job.request.mode,
                unit=job.request.unit,
                class_names=job.request.class_names,
                prefer_class_names=job.request.prefer_class_names,
                label_overrides=label_overrides,
                object_label_overrides=object_label_overrides,
                snapshot_object_crops=True,
                object_policy=(
                    job.request.object_policy.model_dump()
                    if job.request.object_policy is not None else None
                ),
                umap_reference=job.request.umap_reference,
                umap_rebuild=job.request.umap_rebuild,
                include_raw_embeddings=True,
                model_loader=loader,
                object_model_loader=object_loader,
                progress=update_progress,
                cancelled=job.cancel_event.is_set,
            )
            if job.cancel_event.is_set():
                raise JobCancelled()

            run_id = uuid.uuid4().hex
            raw_embeddings = result.pop("_raw_embeddings", {})
            ranking_scores = result.pop("_ranking_scores", {})
            run = {key: value for key, value in result.items() if key != "image_paths"}
            run["image_paths"] = result["image_paths"]
            run["_cleanlab_grants"] = list(job.request.folder_grant_ids)
            run["_cleanlab_folders"] = list(job.request.folders)
            with app.state.lock:
                # Retain high-dimensional vectors only for the active visual run;
                # old run summaries stay readable without pinning model arrays.
                app.state.raw_embeddings.clear()
                app.state.ranking_scores.clear()
                app.state.cleanlab_scan = None
                app.state.label_quality_results.clear()
                app.state.label_quality_full_candidates.clear()
                app.state.cleanlab_model_rankings.clear()
                app.state.cleanlab_model_jobs.clear()
                app.state.visualize_health_radii.clear()
                app.state.block_cache.clear()
                app.state.diagnostic_heads.clear()
                with app.state.similar_index_lock:
                    app.state.similar_indexes.clear()
                app.state.runs[run_id] = run
                app.state.current_run_id = run_id
                app.state.raw_embeddings[run_id] = raw_embeddings
                app.state.ranking_scores[run_id] = ranking_scores
                job.run_id = run_id
                model_count = len(result["models"])
                expected = len(result["records"]) * model_count
                job.state, job.phase, job.done, job.total = "completed", "completed", expected, expected
                job.message = "Completed"
        except JobCancelled:
            with app.state.lock:
                job.state, job.phase, job.message = "cancelled", "cancelled", "Cancelled"
        except VisualizationInputError as exc:
            with app.state.lock:
                job.state, job.phase, job.message = "failed", "failed", exc.code
                job.error = {"code": exc.code, "message": str(exc), "request_id": job.job_id}
        except FileNotFoundError:
            with app.state.lock:
                job.state, job.phase, job.message = "failed", "failed", "MODEL_UNAVAILABLE"
                job.error = {
                    "code": "MODEL_UNAVAILABLE",
                    "message": "The selected model weights are unavailable.",
                    "request_id": job.job_id,
                }
        except Exception:
            # Never return local paths, model internals, or a Python traceback.
            logger.exception("LV web visualization failed (job=%s)", job.job_id)
            with app.state.lock:
                job.state, job.phase, job.message = "failed", "failed", "RUN_FAILED"
                job.error = {
                    "code": "RUN_FAILED",
                    "message": "The analysis failed. Check the local worker log and retry.",
                    "request_id": job.job_id,
                }

    def store_detection_evaluation(evaluated: dict, *, demo: bool = False) -> dict:
        evaluation_id = uuid.uuid4().hex
        escape_csv = StringIO()
        escape_writer = csv.writer(escape_csv)
        escape_writer.writerow(["filename", "cls", "cx", "cy", "w", "h"])
        for item in evaluated["escapes"]:
            box = item["box"]
            escape_writer.writerow([item["filename"], item["cls"], box["cx"], box["cy"], box["w"], box["h"]])
        preview_escapes = evaluated["escapes"][:40]
        preview_image_names = {item["filename"] for item in preview_escapes}
        with app.state.lock:
            app.state.evaluation_runs[evaluation_id] = {
                "escape_csv": escape_csv.getvalue(),
                "summary": evaluated["summary"],
                "parameters": evaluated.get("parameters", {}),
                "demo": demo,
                "image_by_name": {
                    name: evaluated["image_by_name"][name]
                    for name in preview_image_names
                    if name in evaluated["image_by_name"]
                },
                "escapes": preview_escapes,
            }
            while len(app.state.evaluation_runs) > 16:
                app.state.evaluation_runs.pop(next(iter(app.state.evaluation_runs)))
        response = {"evaluation_id": evaluation_id, **evaluated["summary"]}
        if demo:
            response["demo"] = True
        return response

    def detection_evaluation_error(exc: EvaluationInputError) -> HTTPException:
        return HTTPException(status_code=400, detail={
            "code": exc.code,
            "message": str(exc),
            "request_id": uuid.uuid4().hex,
        })

    @app.post("/api/v1/evaluations")
    def create_detection_evaluation(request: CreateDetectionEvaluationRequest) -> dict:
        folders = _resolve_request_folders(request)
        try:
            evaluated = run_detection_evaluation(
                folders,
                request.prediction_csv,
                request.consensus_csv,
                iou_thresh=request.iou_thresh,
                conf_thresh=request.conf_thresh,
                class_aware=request.class_aware,
            )
        except EvaluationInputError as exc:
            raise detection_evaluation_error(exc) from exc
        evaluated["parameters"] = {
            "iou_thresh": request.iou_thresh,
            "conf_thresh": request.conf_thresh,
            "class_aware": request.class_aware,
        }
        return store_detection_evaluation(evaluated)

    @app.post("/api/v1/evaluations/demo")
    def create_detection_evaluation_demo() -> dict:
        sample_root = Path(
            os.environ.get("LV_CACHE_DIR")
            or (Path(tempfile.gettempdir()) / "visuallatent")
        ) / "_samples"
        try:
            evaluated = run_detection_evaluation_demo(sample_root)
        except EvaluationInputError as exc:
            raise detection_evaluation_error(exc) from exc
        evaluated["parameters"] = {
            "iou_thresh": 0.5, "conf_thresh": 0.0, "class_aware": True,
        }
        return store_detection_evaluation(evaluated, demo=True)

    @app.get("/api/v1/evaluations/{evaluation_id}/escapes.csv")
    def detection_evaluation_escapes_csv(evaluation_id: str) -> Response:
        with app.state.lock:
            evaluated = app.state.evaluation_runs.get(evaluation_id)
        if evaluated is None:
            raise HTTPException(status_code=404, detail={
                "code": "EVALUATION_NOT_FOUND",
                "message": "This evaluation is no longer available. Run it again.",
                "request_id": uuid.uuid4().hex,
            })
        return Response(
            content=evaluated["escape_csv"],
            media_type="text/csv",
            headers={"Content-Disposition": 'attachment; filename="escapes.csv"'},
        )

    @app.get("/api/v1/evaluations/{evaluation_id}/escapes/{index}/thumbnail.jpg")
    def detection_evaluation_escape_thumbnail(evaluation_id: str, index: int) -> Response:
        with app.state.lock:
            evaluated = app.state.evaluation_runs.get(evaluation_id)
        if evaluated is None or index < 0 or index >= len(evaluated["escapes"]):
            raise HTTPException(status_code=404, detail={
                "code": "EVALUATION_IMAGE_NOT_FOUND",
                "message": "This escape image is no longer available.",
                "request_id": uuid.uuid4().hex,
            })
        item = evaluated["escapes"][index]
        image_path = evaluated["image_by_name"].get(item["filename"])
        image = safe_open_image(Path(image_path)) if image_path else None
        if image is None:
            raise HTTPException(status_code=404, detail={
                "code": "EVALUATION_IMAGE_NOT_FOUND",
                "message": "This escape image is no longer available.",
                "request_id": uuid.uuid4().hex,
            })
        box = item["box"]
        crop = crop_bbox(image, box["cx"], box["cy"], box["w"], box["h"], pad=0.4)
        crop.thumbnail((180, 180))
        buffer = BytesIO()
        crop.convert("RGB").save(buffer, format="JPEG", quality=88)
        return Response(content=buffer.getvalue(), media_type="image/jpeg")

    def queue_visualization(request: CreateVisualizationJob) -> dict:
        job_id = uuid.uuid4().hex
        job = _Job(job_id=job_id, request=request)
        with app.state.lock:
            if has_active_job():
                raise HTTPException(status_code=409, detail={
                    "code": "JOB_ALREADY_RUNNING",
                    "message": "Wait for the active analysis to finish before starting another.",
                    "request_id": job_id,
                })
            app.state.jobs[job_id] = job
        threading.Thread(target=execute, args=(job,), daemon=True, name=f"lv-web-{job_id[:8]}").start()
        return {"job_id": job_id, "state": job.state}

    @app.post("/api/v1/visualize/jobs", status_code=202)
    def create_visualization_job(request: CreateVisualizationJob) -> dict:
        return queue_visualization(request.model_copy(update={
            "folders": _resolve_request_folders(request),
        }))

    @app.post("/api/v1/visualize/demo", status_code=202)
    def create_visualization_demo() -> dict:
        from sample_data import ensure_detection_sample

        models = list(catalog())
        if not models:
            raise HTTPException(status_code=409, detail="請先安裝一個本機特徵模型。")
        model = "dinov2_vits14" if "dinov2_vits14" in models else models[0]
        coco_dir = Path(__file__).resolve().parent.parent / "demo" / "coco8"
        folders = [str(path) for path in (coco_dir / "train", coco_dir / "val") if path.is_dir()]
        if not folders:
            root = app.state.curation_store.path.parent / "_samples"
            folders = [str(ensure_detection_sample(root / "visualize-detector"))]
        return queue_visualization(CreateVisualizationJob(
            folders=folders, mode="detector", unit="image", model_ids=[model], methods=["pca"],
        ))

    def load_object_policy_profiles(oe) -> dict[str, dict]:
        profile_path = app.state.curation_store.path.parent / "object_policy_profiles.json"

        def usable_profiles(items: list[dict]) -> dict[str, dict]:
            normalized = {}
            for item in items:
                if not isinstance(item, dict) or not item.get("name"):
                    continue
                fingerprint = item.get("fingerprint")
                if not isinstance(fingerprint, dict):
                    continue
                size_q, ar_q = fingerprint.get("size_q"), fingerprint.get("ar_q")
                if not isinstance(size_q, list) or len(size_q) != 3:
                    continue
                if not isinstance(ar_q, list) or len(ar_q) != 3:
                    continue
                try:
                    size_q = [float(value) for value in size_q]
                    ar_q = [float(value) for value in ar_q]
                    if not all(math.isfinite(value) for value in size_q + ar_q):
                        continue
                    policy = ComparisonObjectPolicy.model_validate(item.get("policy")).model_dump()
                    name = str(item["name"]).strip()
                    if not name:
                        continue
                    normalized[name] = {
                        **item,
                        "name": name,
                        "fingerprint": {
                            "n_objects": int(fingerprint["n_objects"]),
                            "n_classes": int(fingerprint["n_classes"]),
                            "size_q": size_q,
                            "ar_q": ar_q,
                        },
                        "policy": policy,
                    }
                except (KeyError, TypeError, ValueError):
                    continue
            return normalized

        profiles_by_name = usable_profiles(oe.load_profiles(profile_path))
        legacy_profile_path = Path(oe.PROFILES_PATH)
        if legacy_profile_path.resolve() != profile_path.resolve():
            legacy_profiles = usable_profiles(oe.load_profiles(legacy_profile_path))
            profiles_by_name = legacy_profiles | profiles_by_name
        return profiles_by_name

    def match_object_policy_profile(oe, fingerprint: dict) -> dict | None:
        try:
            profile, similarity = oe.match_profile(
                fingerprint,
                list(load_object_policy_profiles(oe).values()),
            )
        except (KeyError, TypeError, ValueError):
            logger.info("Ignoring unreadable LV object policy profiles")
            return None
        if not profile or similarity < 0.6:
            return None
        return {
            "name": str(profile["name"]),
            "similarity": float(similarity),
            "policy": ComparisonObjectPolicy.model_validate(profile["policy"]).model_dump(),
        }

    def object_policy_images(folders: list[Path], object_eval) -> list[Path]:
        records, unrecognized = discover_detector_images(folders)
        images = [record["path"] for record in records]
        images.extend(image for folder in unrecognized for image in object_eval.list_images(folder))
        return list(dict.fromkeys(images))

    @app.post("/api/v1/object-policy/profile-match")
    def get_object_policy_profile_match(request: ObjectPolicyProfileMatchRequest) -> dict:
        import object_eval as oe

        folders = [Path(folder) for folder in _resolve_request_folders(request)]
        images = object_policy_images(folders, oe)
        if not images:
            raise HTTPException(
                status_code=422,
                detail="The selected folder contains no readable image files.",
            )
        explicit_names = request.class_names if request.prefer_class_names else []
        class_names = explicit_names or oe.classes_for(folders[0]) or request.class_names or None
        try:
            fingerprint = oe.dataset_fingerprint(images, class_names)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(
                status_code=422,
                detail="The selected folder's images or labels could not be read.",
            ) from exc
        return {
            "fingerprint": fingerprint,
            "similar_profile": match_object_policy_profile(oe, fingerprint),
        }

    def execute_object_policy_job(job: _ObjectPolicyAutotuneJob) -> None:
        try:
            import object_eval as oe

            folders = [Path(folder) for folder in job.request.folders]
            images = object_policy_images(folders, oe)
            if not images:
                with app.state.lock:
                    job.state, job.phase, job.message = "failed", "failed", "找不到可用的圖片"
                    job.error = {
                        "code": "OBJECT_POLICY_NO_IMAGES",
                        "message": "The selected folder contains no readable image files.",
                        "request_id": job.job_id,
                    }
                return
            explicit_names = job.request.class_names if job.request.prefer_class_names else []
            class_names = explicit_names or oe.classes_for(folders[0]) or job.request.class_names or None
            candidate_count = len(oe.DEFAULT_CANDIDATES)

            with app.state.lock:
                job.state, job.phase, job.message = "running", "fingerprint", "正在檢查物件標註"
                job.total = candidate_count

            def update_progress(ci: int, count: int, policy: dict, done: int, total: int) -> None:
                if job.cancel_event.is_set():
                    raise JobCancelled()
                with app.state.lock:
                    job.phase = "embedding"
                    job.total = max(1, int(count) * max(1, int(total)))
                    job.done = min(job.total, max(0, int(ci) * max(1, int(total)) + int(done)))
                    job.message = (
                        f"[{ci + 1}/{count}] {oe.policy_tag(policy)} · 物件 {done}/{total}"
                    )[:240]

            rows, best_policy, fingerprint = oe.run_autotune(
                images,
                class_names,
                model=job.request.model_id,
                cache_dir=oe.dataset_cache_dir(folders[0], "object_crops") / "_autotune",
                progress=update_progress,
                model_loader=object_loader,
            )
            if job.cancel_event.is_set():
                raise JobCancelled()
            if not rows or best_policy is None:
                with app.state.lock:
                    job.state, job.phase, job.message = "failed", "failed", "資料中沒有可評估的標註物件"
                    job.error = {
                        "code": "OBJECT_POLICY_NO_OBJECTS",
                        "message": "No labeled objects were found. Check the YOLO labels and class names.",
                        "request_id": job.job_id,
                    }
                return

            suggested_profile = match_object_policy_profile(oe, fingerprint)
            result = {
                "rows": rows,
                "best_policy": best_policy,
                "fingerprint": fingerprint,
                "similar_profile": suggested_profile,
            }
            with app.state.lock:
                job.result = result
                job.done = job.total
                job.state, job.phase, job.message = "completed", "completed", "自動設定搜尋完成"
        except JobCancelled:
            with app.state.lock:
                job.state, job.phase, job.message = "cancelled", "cancelled", "已取消自動設定搜尋"
        except (ValueError, FileNotFoundError):
            logger.info("LV object policy autotune input rejected (job=%s)", job.job_id)
            with app.state.lock:
                job.state, job.phase, job.message = "failed", "failed", "自動設定搜尋失敗"
                job.error = {
                    "code": "OBJECT_POLICY_INVALID_INPUT",
                    "message": "The image folder, labels, or class names could not be read.",
                    "request_id": job.job_id,
                }
        except Exception:
            logger.exception("LV object policy autotune failed (job=%s)", job.job_id)
            with app.state.lock:
                job.state, job.phase, job.message = "failed", "failed", "自動設定搜尋失敗"
                job.error = {
                    "code": "OBJECT_POLICY_AUTOTUNE_FAILED",
                    "message": "Object policy tuning failed. Check the local worker log and model installation.",
                    "request_id": job.job_id,
                }

    @app.post("/api/v1/object-policy/autotune/jobs", status_code=202)
    def create_object_policy_job(request: CreateObjectPolicyAutotuneJob) -> dict:
        if request.model_id not in set(catalog()):
            raise HTTPException(status_code=422, detail="選取的模型未安裝")
        resolved_folders = _resolve_request_folders(request)
        request = request.model_copy(update={
            "folders": resolved_folders,
            "folder_grant_ids": [],
        })
        job_id = uuid.uuid4().hex
        job = _ObjectPolicyAutotuneJob(job_id=job_id, request=request)
        with app.state.lock:
            if has_active_job():
                raise HTTPException(status_code=409, detail={
                    "code": "JOB_ALREADY_RUNNING",
                    "message": "Wait for the active analysis to finish before tuning object policy.",
                    "request_id": job_id,
                })
            app.state.object_policy_jobs[job_id] = job
        threading.Thread(
            target=execute_object_policy_job,
            args=(job,),
            daemon=True,
            name=f"lv-object-policy-{job_id[:8]}",
        ).start()
        return {"job_id": job_id, "state": job.state}

    @app.post("/api/v1/object-policy/autotune/jobs/{job_id}/profile")
    def save_object_policy_profile(job_id: str, request: SaveObjectPolicyProfileRequest) -> dict:
        with app.state.lock:
            job = app.state.object_policy_jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Object policy tuning result not found")
            if job.state != "completed" or not job.result:
                raise HTTPException(status_code=409, detail="Complete an object policy search before saving a profile")
            result = copy.deepcopy(job.result)
        name = request.name.strip()
        if not name:
            raise HTTPException(status_code=422, detail="Profile name cannot be empty")
        import object_eval as oe

        profile_path = app.state.curation_store.path.parent / "object_policy_profiles.json"
        try:
            profile_path.parent.mkdir(parents=True, exist_ok=True)
            oe.save_profile(
                name,
                result["fingerprint"],
                result["best_policy"],
                result["rows"][0],
                path=profile_path,
            )
        except Exception as exc:
            logger.exception("LV object policy profile could not be saved")
            raise HTTPException(
                status_code=500,
                detail="Could not save the object policy profile in the app cache",
            ) from exc
        return {"name": name, "policy": result["best_policy"]}

    def execute_anomaly_model_job(job: _AnomalyModelJob, confirmed_objects: dict | None) -> None:
        from react_anomaly import MissingYoloTrainingObjects

        try:
            with app.state.lock:
                job.state, job.phase, job.message = "running", "building", "Preparing anomaly model"
                job.total = 100

            def update_progress(done: int, total: int, message: str) -> None:
                with app.state.lock:
                    job.phase = "building"
                    job.done = max(0, min(int(done), int(total)))
                    job.total = max(1, int(total))
                    job.message = str(message)[:240]

            request_data = job.request.model_dump(exclude={"folder_grant_ids", "training_model_id"})
            if app.state.anomaly_model_builder is not None:
                bundle = app.state.anomaly_model_builder(request_data, progress=update_progress)
            else:
                from react_anomaly import build_model
                if confirmed_objects:
                    request_data["confirmed"] = {}
                bundle = build_model(request_data, progress=update_progress, confirmed_objects=confirmed_objects)
            if job.cancel_event.is_set():
                raise JobCancelled()
            model_id = "am_" + uuid.uuid4().hex[:16]
            bundle["_selected_folders"] = list(job.request.train_folders)
            from react_anomaly import _view
            result = _view(model_id, bundle, source="built")
            with app.state.lock:
                remember_anomaly_model(model_id, bundle)
                app.state.current_anomaly_model_id = model_id
                job.model_id = model_id
                job.result = result
                job.done = job.total = 100
                job.state, job.phase, job.message = "completed", "completed", "模型已建立"
        except JobCancelled:
            with app.state.lock:
                job.state, job.phase, job.message = "cancelled", "cancelled", "已取消"
        except (ValueError, FileNotFoundError) as exc:
            logger.info("LV anomaly model input rejected (job=%s): %s", job.job_id, exc)
            message = str(exc)
            for selected in job.request.train_folders:
                for candidate in {selected, os.path.abspath(os.path.expanduser(selected))}:
                    if candidate:
                        message = message.replace(candidate, "選取資料夾")
            if isinstance(exc, FileNotFoundError):
                message = "訓練資料夾不存在，請重新選擇。"
            with app.state.lock:
                job.state, job.phase, job.message = "failed", "failed", "模型建立失敗"
                job.error = {
                    "code": "ANOMALY_MISSING_YOLO" if isinstance(exc, MissingYoloTrainingObjects) else "ANOMALY_MODEL_INVALID",
                    "message": message[:500],
                    "request_id": job.job_id,
                }
        except Exception:
            logger.exception("LV anomaly model build failed (job=%s)", job.job_id)
            with app.state.lock:
                job.state, job.phase, job.message = "failed", "failed", "模型建立失敗"
                job.error = {
                    "code": "ANOMALY_MODEL_FAILED",
                    "message": "建立 Normal Bank 失敗；請檢查本機模型權重、資料集標註及 worker 記錄後重試。",
                    "request_id": job.job_id,
                }

    @app.post("/api/v1/anomaly/models/jobs", status_code=202)
    def create_anomaly_model_job(request: CreateAnomalyModelJobRequest) -> dict:
        resolved_folders = _resolve_nativeapp_folder_list(
            request.train_folders, request.folder_grant_ids,
        )
        request = request.model_copy(update={"train_folders": resolved_folders})
        if request.model_id not in set(catalog()):
            raise HTTPException(status_code=422, detail="選取的模型未安裝")
        job_id = uuid.uuid4().hex
        job = _AnomalyModelJob(job_id=job_id, request=request)
        confirmed_objects = None
        with app.state.lock:
            if has_active_job():
                raise HTTPException(status_code=409, detail={
                    "code": "JOB_ALREADY_RUNNING",
                    "message": "請等目前分析完成後再建立瑕疵偵測模型。",
                    "request_id": job_id,
                })
            if request.training_model_id:
                from anomaly_tool import anomaly_record_identity

                training = anomaly_training_run(request.training_model_id)
                records = training["records"]
                try:
                    confirmed_objects = {
                        anomaly_record_identity(records[int(index)]): verdict
                        for index, verdict in request.confirmed.items() if int(index) >= 0
                    }
                except (ValueError, IndexError) as exc:
                    raise HTTPException(status_code=422, detail="無效的訓練物件索引") from exc
                if len(confirmed_objects) != len(request.confirmed):
                    raise HTTPException(status_code=422, detail="無效或重複的訓練物件索引")
            elif any(not index.isascii() or not index.isdecimal() for index in request.confirmed):
                raise HTTPException(status_code=422, detail="無效的訓練物件索引")
            app.state.anomaly_jobs[job_id] = job
        threading.Thread(
            target=execute_anomaly_model_job,
            args=(job, confirmed_objects),
            daemon=True,
            name=f"lv-anomaly-{job_id[:8]}",
        ).start()
        return {"job_id": job_id, "state": job.state}

    @app.get("/api/v1/anomaly/jobs/{job_id}")
    def get_anomaly_model_job(job_id: str) -> dict:
        with app.state.lock:
            job = app.state.anomaly_jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="找不到瑕疵偵測建模工作")
            return _anomaly_job_view(job)

    def anomaly_record_identity(record: dict) -> tuple:
        bbox = record.get("bbox")
        return (str(record.get("image_path")), record.get("obj_index"), tuple(bbox) if bbox is not None else ())

    def execute_anomaly_score_job(job: _AnomalyScoreJob, bundle: dict) -> None:
        try:
            with app.state.lock:
                job.state, job.phase, job.message = "running", "scoring", "準備套用已載入模型"
                job.total = 100

            def update_progress(done: int, total: int, message: str) -> None:
                with app.state.lock:
                    job.phase = "scoring"
                    job.done = max(0, min(int(done), int(total)))
                    job.total = max(1, int(total))
                    job.message = str(message)[:240]

            scorer = app.state.anomaly_scorer
            if scorer is None:
                from react_anomaly import score_targets
                scorer = score_targets
            request_data = job.request.model_dump(exclude={"folder_grant_ids", "previous_run_id", "confirmed"})
            run = scorer(request_data, bundle, progress=update_progress)
            if not run.get("records"):
                raise ValueError("找不到符合模型物件來源的目標影像或標註")
            run_id = uuid.uuid4().hex
            run["run_id"] = run_id
            run["model_bundle_id"] = job.model_id
            run["target_folders"] = list(job.request.target_folders)
            run["labels"] = np.asarray(run["labels"], dtype=object)
            run["revision"] = 1
            from react_anomaly import anomaly_run_view, anomaly_score_projection, reclassify_anomaly_run
            with app.state.lock:
                previous = app.state.anomaly_runs.get(job.request.previous_run_id or "")
                target_key = tuple(sorted(run["target_folders"]))
                by_record = dict(app.state.anomaly_review_marks.get(target_key, {}))
                if previous and sorted(previous.get("target_folders", [])) == list(target_key):
                    marks = dict(previous.get("confirmed") or {})
                    for index, verdict in job.request.confirmed.items():
                        if verdict:
                            marks[index] = verdict
                        else:
                            marks.pop(index, None)
                    by_record = {anomaly_record_identity(record): marks[str(index)] for index, record in enumerate(previous["records"]) if str(index) in marks}
                mapped = {str(index): by_record[anomaly_record_identity(record)] for index, record in enumerate(run["records"]) if anomaly_record_identity(record) in by_record}
                if mapped:
                    reclassify_anomaly_run(run, expected_revision=1, confirmed=mapped, contamination=job.request.contamination)
                app.state.anomaly_review_marks[target_key] = by_record
            run["score_projection"] = anomaly_score_projection(run.get("obj_emb"), bundle.get("projection"))
            view = anomaly_run_view(run)
            with app.state.lock:
                app.state.anomaly_runs[run_id] = run
                app.state.current_anomaly_run_id = run_id
                while len(app.state.anomaly_runs) > 8:
                    oldest_id = next(iter(app.state.anomaly_runs))
                    app.state.anomaly_runs.pop(oldest_id, None)
                job.run_id = run_id
                job.result = view
                job.done = job.total = 100
                job.state, job.phase, job.message = "completed", "completed", "目標資料夾評分完成"
        except (ValueError, FileNotFoundError) as exc:
            logger.info("LV anomaly scoring input rejected (job=%s): %s", job.job_id, exc)
            message = str(exc)
            for selected in job.request.target_folders:
                for candidate in {selected, os.path.abspath(os.path.expanduser(selected))}:
                    if candidate:
                        message = message.replace(candidate, "選取資料夾")
            with app.state.lock:
                job.state, job.phase, job.message = "failed", "failed", "目標資料夾評分失敗"
                job.error = {
                    "code": "ANOMALY_SCORE_INVALID",
                    "message": message[:500],
                    "request_id": job.job_id,
                }
        except Exception:
            logger.exception("LV anomaly scoring failed (job=%s)", job.job_id)
            with app.state.lock:
                job.state, job.phase, job.message = "failed", "failed", "目標資料夾評分失敗"
                job.error = {
                    "code": "ANOMALY_SCORE_FAILED",
                    "message": "套用模型失敗；請檢查本機模型權重、資料集標註及 worker 記錄後重試。",
                    "request_id": job.job_id,
                }

    @app.post("/api/v1/anomaly/score-jobs", status_code=202)
    def create_anomaly_score_job(request: CreateAnomalyScoreJobRequest) -> dict:
        resolved_folders = _resolve_nativeapp_folder_list(
            request.target_folders, request.folder_grant_ids,
        )
        request = request.model_copy(update={"target_folders": resolved_folders})
        job_id = uuid.uuid4().hex
        with app.state.lock:
            model_id = request.model_id
            bundle = app.state.anomaly_models.get(model_id)
            if bundle is None:
                raise HTTPException(status_code=409, detail={
                    "code": "ANOMALY_MODEL_NOT_LOADED",
                    "message": "這個模型已從 worker 記憶體卸載（可能由另一個分頁切換模型）。請重新載入此模型後再套用。",
                    "request_id": job_id,
                })
            if has_active_job():
                raise HTTPException(status_code=409, detail={
                    "code": "JOB_ALREADY_RUNNING",
                    "message": "請等目前分析完成後再套用瑕疵偵測模型。",
                    "request_id": job_id,
                })
            job = _AnomalyScoreJob(job_id=job_id, model_id=model_id, request=request)
            app.state.anomaly_score_jobs[job_id] = job
        threading.Thread(
            target=execute_anomaly_score_job,
            args=(job, bundle),
            daemon=True,
            name=f"lv-anomaly-score-{job_id[:8]}",
        ).start()
        return {"job_id": job_id, "state": job.state}

    @app.get("/api/v1/anomaly/score-jobs/{job_id}")
    def get_anomaly_score_job(job_id: str) -> dict:
        with app.state.lock:
            job = app.state.anomaly_score_jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="找不到瑕疵偵測套用工作")
            return _anomaly_score_job_view(job)

    @app.get("/api/v1/anomaly/runs/{run_id}")
    def get_anomaly_run(run_id: str) -> dict:
        from react_anomaly import anomaly_run_view
        with app.state.lock:
            run = app.state.anomaly_runs.get(run_id)
            if run is None:
                raise HTTPException(status_code=404, detail="找不到目前 worker 的瑕疵偵測結果")
            return anomaly_run_view(run)

    def check_anomaly_score_bounds(score_min: float | None, score_max: float | None) -> None:
        if any(value is not None and not np.isfinite(value) for value in (score_min, score_max)):
            raise HTTPException(status_code=422, detail="分數範圍必須是有限數值")
        if score_min is not None and score_max is not None and score_min > score_max:
            raise HTTPException(status_code=422, detail="最低分數不可高於最高分數")

    @app.get("/api/v1/anomaly/runs/{run_id}/objects")
    def get_anomaly_run_objects(
        run_id: str,
        offset: int = 0,
        limit: int = 60,
        verdict: Literal["good", "bad"] | None = None,
        class_label: str | None = None,
        class_labels: list[str] = Query(default=[]),
        score_min: float | None = None,
        score_max: float | None = None,
    ) -> dict:
        from react_anomaly import anomaly_run_objects
        check_anomaly_score_bounds(score_min, score_max)
        with app.state.lock:
            run = app.state.anomaly_runs.get(run_id)
            if run is None:
                raise HTTPException(status_code=404, detail="找不到目前 worker 的瑕疵偵測結果")
            return anomaly_run_objects(
                run, offset=offset, limit=limit, verdict=verdict,
                class_label=class_label, class_labels=class_labels, score_min=score_min, score_max=score_max,
            )

    def anomaly_chart_run(run_id: str, expected_revision: int) -> dict:
        run = app.state.anomaly_runs.get(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="找不到目前 worker 的瑕疵偵測結果")
        if int(run["revision"]) != expected_revision:
            raise HTTPException(status_code=409, detail="偵測結果已更新，請重新整理圖表")
        return run

    def anomaly_training_run(model_id: str) -> dict:
        bundle = app.state.anomaly_models.get(model_id)
        training = (bundle or {}).get("_training")
        if not training:
            raise HTTPException(status_code=404, detail="找不到目前模型的訓練資料")
        return {**training, "run_id": model_id, "revision": 1, "model_meta": bundle["meta"]}

    @app.get("/api/v1/anomaly/models/{model_id}/training/projection")
    def get_anomaly_training_projection(model_id: str) -> dict:
        from react_anomaly import anomaly_projection_view

        with app.state.lock:
            training = anomaly_training_run(model_id)
            return anomaly_projection_view(training, verdict=None, class_label=None, score_min=None, score_max=None)

    @app.get("/api/v1/anomaly/runs/{run_id}/projection")
    def get_anomaly_run_projection(
        run_id: str, expected_revision: int, verdict: Literal["good", "bad"] | None = None,
        class_label: str | None = None, class_labels: list[str] = Query(default=[]),
        score_min: float | None = None, score_max: float | None = None,
    ) -> dict:
        from react_anomaly import anomaly_projection_view

        check_anomaly_score_bounds(score_min, score_max)
        with app.state.lock:
            run = anomaly_chart_run(run_id, expected_revision)
            return anomaly_projection_view(
                run, verdict=verdict, class_label=class_label, class_labels=class_labels,
                score_min=score_min, score_max=score_max,
            )

    @app.get("/api/v1/anomaly/runs/{run_id}/review-seeds")
    def get_anomaly_review_seeds(run_id: str, expected_revision: int) -> dict:
        with app.state.lock:
            run = anomaly_chart_run(run_id, expected_revision)
            return {"lowest": list(run["ranking"][-12:]), "confirmed": [int(index) for index in run["confirmed"]]}

    @app.get("/api/v1/anomaly/runs/{run_id}/cost-curve")
    def get_anomaly_run_cost_curve(run_id: str, expected_revision: int, cost_ratio: int = 50) -> dict:
        from react_anomaly import anomaly_cost_curve_view

        if not 1 <= cost_ratio <= 1000:
            raise HTTPException(status_code=422, detail="漏檢與誤報的相對成本比必須介於 1 到 1000")
        with app.state.lock:
            run = anomaly_chart_run(run_id, expected_revision)
            # Scores are fixed for a run; confirmation and threshold values can change on reapply.
            snapshot = {key: run[key] for key in ("run_id", "revision", "scores", "threshold")}
            snapshot["confirmed"] = dict(run.get("confirmed") or {})
        return anomaly_cost_curve_view(snapshot, cost_ratio)

    @app.post("/api/v1/anomaly/runs/{run_id}/cost-curve")
    def get_anomaly_draft_cost_curve(run_id: str, request: AnomalyCostDraftRequest) -> dict:
        from react_anomaly import anomaly_cost_curve_view
        with app.state.lock:
            run = anomaly_chart_run(run_id, request.expected_revision)
            marks = dict(run.get("confirmed") or {})
            for index, verdict in request.confirmed.items():
                if not index.isdecimal() or int(index) >= len(run["scores"]):
                    raise HTTPException(status_code=422, detail="人工標記的物件索引無效")
                if verdict:
                    marks[index] = verdict
                else:
                    marks.pop(index, None)
            snapshot = {key: run[key] for key in ("run_id", "revision", "scores", "threshold")}
            snapshot["confirmed"] = marks
        return anomaly_cost_curve_view(snapshot, request.cost_ratio)

    @app.put("/api/v1/anomaly/runs/{run_id}/review-draft")
    def preserve_anomaly_review_draft(run_id: str, request: AnomalyCostDraftRequest) -> dict:
        with app.state.lock:
            run = anomaly_chart_run(run_id, request.expected_revision)
            marks = dict(run.get("confirmed") or {})
            for index, verdict in request.confirmed.items():
                if not index.isdecimal() or int(index) >= len(run["records"]):
                    raise HTTPException(status_code=422, detail="人工標記的物件索引無效")
                if verdict:
                    marks[index] = verdict
                else:
                    marks.pop(index, None)
            app.state.anomaly_review_marks[tuple(sorted(run["target_folders"]))] = {
                anomaly_record_identity(record): marks[str(index)]
                for index, record in enumerate(run["records"]) if str(index) in marks
            }
        return {"saved": len(marks)}

    def anomaly_method_slots() -> dict:
        return {
            slot: {key: snapshot[key] for key in ("model_id", "score_mode", "threshold", "n_objects")}
            for slot, snapshot in app.state.anomaly_method_slots.items()
        }

    @app.get("/api/v1/anomaly/method-comparison")
    def get_anomaly_method_slots() -> dict:
        with app.state.lock:
            return {"slots": anomaly_method_slots()}

    @app.put("/api/v1/anomaly/method-comparison/{slot}")
    def pin_anomaly_method(slot: Literal["A", "B"], request: AnomalyMethodRunRequest) -> dict:
        from react_anomaly import anomaly_method_snapshot

        with app.state.lock:
            run = anomaly_chart_run(request.run_id, request.expected_revision)
            app.state.anomaly_method_slots[slot] = anomaly_method_snapshot(run)
            return {"slots": anomaly_method_slots()}

    @app.get("/api/v1/anomaly/runs/{run_id}/method-comparison/metadata")
    def get_anomaly_method_metadata(run_id: str, expected_revision: int) -> dict:
        with app.state.lock:
            run = anomaly_chart_run(run_id, expected_revision)
            metadata = app.state.anomaly_method_metadata
            return {"metadata": metadata["summary"] if metadata and metadata["targets"] == set(run["target_folders"]) else None}

    @app.post("/api/v1/anomaly/runs/{run_id}/method-comparison/metadata")
    def join_anomaly_method_metadata(run_id: str, request: AnomalyMethodMetadataRequest) -> dict:
        from meta_join import join_metadata, parse_metadata_csv

        with app.state.lock:
            run = anomaly_chart_run(run_id, request.expected_revision)
            paths = list(dict.fromkeys(row["image_path"] for row in run["records"]))
            targets = set(run["target_folders"])
        try:
            rows = parse_metadata_csv(StringIO(request.csv_text.lstrip("\ufeff")))
            sha_of = None
            if rows and {"sha", "sha256"}.intersection(field.lower() for field in rows[0]):
                sha_of = {}
                roots = [Path(target).resolve() for target in targets]
                for index, source in enumerate(paths):
                    path = Path(source).resolve(strict=True)
                    if not any(path.is_relative_to(root) for root in roots):
                        raise ValueError("來源影像已移出選取資料夾。")
                    sha_of[index] = _sha256_file(path)
            joined = join_metadata(rows, paths, sha_of=sha_of)
        except (OSError, csv.Error, ValueError) as exc:
            raise HTTPException(status_code=422, detail="無法套用 metadata CSV。需要 sha256 或影像檔名欄，以及至少一個分組欄。") from exc
        if not joined["fields"]:
            raise HTTPException(status_code=422, detail="metadata CSV 需要至少一個分組欄。")
        summary = {key: joined[key] for key in ("fields", "n_rows", "n_matched_images", "n_unmatched_images")}
        summary.update({"n_unmatched_rows": len(joined["unmatched_row_idx"]), "warnings": joined["warnings"][:20]})
        with app.state.lock:
            anomaly_chart_run(run_id, request.expected_revision)
            app.state.anomaly_method_metadata = {"targets": targets, "summary": summary,
                                                 "values": {str(paths[index]): values for index, values in joined["per_image"].items()}}
        return {"metadata": summary}

    @app.post("/api/v1/anomaly/method-comparison")
    def evaluate_anomaly_methods(request: AnomalyMethodRunRequest) -> dict:
        from react_anomaly import compare_anomaly_methods

        with app.state.lock:
            run = anomaly_chart_run(request.run_id, request.expected_revision)
            slots = app.state.anomaly_method_slots
            if "A" not in slots or "B" not in slots:
                raise HTTPException(status_code=409, detail="請先將兩次偵測結果存入 A 與 B。")
            a, b = slots["A"], slots["B"]
            # Keep the revision's verdicts and confirmations together without copying feature arrays.
            paired_input = {key: run[key] for key in ("model_id", "score_mode", "threshold", "records", "labels", "target_folders", "confirmed")}
            paired_input["confirmed"] = dict(run.get("confirmed") or {})
            for index, verdict in request.confirmed.items():
                if not index.isdecimal() or int(index) >= len(run["records"]):
                    raise HTTPException(status_code=422, detail="人工標記的物件索引無效")
                if verdict:
                    paired_input["confirmed"][index] = verdict
                else:
                    paired_input["confirmed"].pop(index, None)
            metadata = app.state.anomaly_method_metadata
            if request.metadata_field and (not metadata or metadata["targets"] != set(run["target_folders"])
                    or request.metadata_field not in metadata["summary"]["fields"]):
                raise HTTPException(status_code=422, detail="請匯入目前目標資料的 metadata CSV，再選擇分組欄。")
        try:
            return compare_anomaly_methods(a, b, paired_input, group_by_folder=request.group_by_folder,
                                           metadata=(metadata or {}).get("values"), metadata_field=request.metadata_field)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="A、B 和目前人工確認結果必須來自相同的目標資料夾。") from exc

    def anomaly_selection_targets(request: AnomalySelectionSources) -> list[Path]:
        folders = _resolve_nativeapp_folder_list(request.target_folders, request.folder_grant_ids)
        targets = list(dict.fromkeys(Path(folder).expanduser().resolve() for folder in folders))
        if any(not path.is_dir() for path in targets):
            raise HTTPException(status_code=422, detail="目標資料夾不存在或無法讀取。")
        return targets

    def anomaly_reference(request: AnomalyReferenceRequest, model_id: str) -> np.ndarray:
        if request.reference_model_id and request.reference_run_id:
            raise HTTPException(status_code=422, detail="請選擇一個參考來源。")
        if request.reference_model_id == model_id:
            run = anomaly_training_run(model_id)
        else:
            run = app.state.anomaly_runs.get(request.reference_run_id)
            if run and run.get("model_bundle_id") != model_id:
                run = None
        embeddings = run.get("obj_emb") if run else None
        index = request.reference_index
        if embeddings is None or index is None or index >= len(embeddings):
            raise HTTPException(status_code=422, detail="請先從目前模型的訓練或偵測結果挑選參考物件。")
        return np.asarray(embeddings[index], dtype=np.float32).copy()

    @app.get("/api/v1/anomaly/runs/{run_id}/sampling")
    def get_anomaly_sampling(run_id: str, expected_revision: int, k: int = 12, per_cluster: int = 2) -> dict:
        from react_anomaly import anomaly_sampling_options

        if not 1 <= k <= 48 or not 1 <= per_cluster <= 5:
            raise HTTPException(status_code=422, detail="請設定 1–48 個物件，每群上限 1–5 個。")
        with app.state.lock:
            run = dict(anomaly_chart_run(run_id, expected_revision))
            bundle = app.state.anomaly_models.get(run["model_bundle_id"]) or {}
        return {"revision": run["revision"], "options": anomaly_sampling_options(run, bundle.get("head"), k=k, per_cluster=per_cluster)}

    @app.post("/api/v1/anomaly/runs/{run_id}/similar")
    def get_anomaly_similar(run_id: str, request: AnomalySimilarRequest) -> dict:
        from react_anomaly import anomaly_sampling_item
        from similarity import similarity_priority

        with app.state.lock:
            run = dict(anomaly_chart_run(run_id, request.expected_revision))
            reference = anomaly_reference(request, run["model_bundle_id"])
        embeddings = run.get("obj_emb")
        if embeddings is None or len(embeddings) < 2:
            raise HTTPException(status_code=422, detail="請先對至少兩個物件評分。")
        try:
            priority = similarity_priority(embeddings, reference)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        exclude = request.reference_index if request.reference_run_id == run_id else None
        order = [int(index) for index in np.argsort(-priority) if int(index) != exclude][:request.k]
        return {"revision": run["revision"], "items": [anomaly_sampling_item(run, index, float(priority[index]), "") for index in order]}

    @app.get("/api/v1/anomaly/references/{source_id}")
    def get_anomaly_reference_options(source_id: str, offset: int = 0, query: str = "") -> dict:
        if offset < 0 or len(query) > 256:
            raise HTTPException(status_code=422, detail="無效的參考物件查詢。")
        with app.state.lock:
            run = anomaly_training_run(source_id) if source_id.startswith("am_") else app.state.anomaly_runs.get(source_id)
            if run is None or run.get("obj_emb") is None:
                return {"items": [], "total": 0}
            records = run["records"]
        items = []
        matching = 0
        query = query.strip().casefold()
        for index, record in enumerate(records):
            filename = Path(record["image_path"]).name
            label = str(record.get("label") or "")
            if query not in f"{filename} {label}".casefold():
                continue
            if offset <= matching < offset + 100:
                items.append({"index": index, "filename": filename, "label": label, "obj_index": int(record["obj_index"])})
            matching += 1
        return {"items": items, "total": matching}

    def anomaly_queue_sources(run_id: str, request: AnomalyQueueTransferRequest) -> list[dict]:
        run = anomaly_chart_run(run_id, request.expected_revision)
        records = run["records"]
        roots = [Path(root).resolve() for root in run["target_folders"]]
        items = []
        for index in dict.fromkeys(request.indices):
            if not 0 <= index < len(records):
                raise HTTPException(status_code=422, detail="取樣索引不屬於目前的評分結果。")
            record = records[index]
            try:
                path = Path(record["image_path"]).resolve(strict=True)
                if not path.is_file() or not any(path.is_relative_to(root) for root in roots):
                    raise ValueError("path outside target folders")
                digest = _sha256_file(path)
            except (OSError, RuntimeError, ValueError) as exc:
                raise HTTPException(status_code=409, detail="選樣原圖已無法讀取，請重新掃描。") from exc
            items.append({
                "index": index, "path": str(path), "image_path": str(path), "filename": path.name,
                "sha256": digest, "label": str(record.get("label") or ""), "split": str(record.get("split") or ""),
                "source": "anomaly", "score": float(run["scores"][index]),
                "reason": f"anomaly:{request.strategy}", "level": "object",
                "obj_index": int(record["obj_index"]), "bbox": list(record["bbox"]),
            })
        return items

    @app.post("/api/v1/anomaly/runs/{run_id}/sampling/curation", status_code=201)
    def add_anomaly_queue_to_curation(run_id: str, request: AnomalyQueueTransferRequest) -> dict:
        with app.state.lock:
            items = anomaly_queue_sources(run_id, request)
            try:
                added, skipped = app.state.curation_store.add(items)
                return {"added": added, "skipped": skipped, "total": len(app.state.curation_store.list_items())}
            except CurationStoreError as exc:
                raise curation_store_error() from exc

    @app.post("/api/v1/anomaly/runs/{run_id}/sampling/labeling", status_code=201)
    def send_anomaly_queue_to_labeling(run_id: str, request: AnomalyQueueTransferRequest) -> dict:
        import labeling_handoff
        import pool_registry
        import round_ledger

        with app.state.lock:
            items = anomaly_queue_sources(run_id, request)
            incoming = list(dict.fromkeys(item["sha256"] for item in items))
            new, handled = pool_registry.partition_new(incoming)
            included = set(incoming if request.include_handled else new)
            indices = [index for index, item in enumerate(items) if item["sha256"] in included]
            if not indices:
                raise HTTPException(status_code=422, detail="這批影像皆已送標；若需再次覆核，請勾選包含已處理影像。")
            labels = list(dict.fromkeys(item["label"] for item in items if item["label"])) or ["object"]
            manifest = {item["path"]: {"sha256": item["sha256"]} for item in items}
            try:
                destination = labeling_handoff.send_to_labeling(
                    items, indices, source="anomaly", task=labeling_handoff.TASK_VERIFY,
                    class_options=labels, manifest=manifest,
                )
                if destination is None:
                    raise ValueError("no source images materialized")
                spec = labeling_handoff.load_spec(destination)
                identifier = str(spec.get("handoff_id") or destination.name)
                sent = [item["sha256"] for item in spec.get("items", [])]
                if not sent:
                    raise ValueError("handoff contains no images")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                logger.exception("LV anomaly handoff could not be materialized")
                raise HTTPException(status_code=422, detail="無法建立標註批次；請確認來源影像仍可讀取。") from exc
            pool_registry.mark_sent(sent, identifier, tool="anomaly")
            rounds = round_ledger.load_rounds()
            round_id = (round_ledger.start_round(f"anomaly:{request.strategy}", {}, "anomaly")
                        if request.new_round or not rounds else rounds[-1]["round_id"])
            round_ledger.attach_batch(round_id, identifier, len(sent))
        return {"handoff_id": identifier, "sent": len(sent), "round_id": round_id,
                "skipped_handled": 0 if request.include_handled else len(handled)}

    def anomaly_selection_setup(request: AnomalySelectionRequest, targets: list[Path]) -> tuple[Path, np.ndarray | None]:
        from react_anomaly import save_bundle, saved_anomaly_model_dir

        model_id = request.model_id
        bundle = app.state.anomaly_models.get(model_id)
        if bundle is None:
            raise HTTPException(status_code=409, detail="請先建立或載入瑕疵偵測模型。")
        if request.objective in {"uncertain", "confusion"} and bundle.get("head") is None:
            raise HTTPException(status_code=422, detail="這個選樣目標需要含瑕疵分類頭的模型。")
        reference = anomaly_reference(request, model_id) if request.objective == "similar" else None
        model_dir = saved_anomaly_model_dir(model_id)
        try:
            if not model_dir.is_dir():
                save_bundle(model_id, bundle, [*bundle.get("_selected_folders", []), *targets])
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=422, detail="無法自動儲存模型，請確認本機快取可寫入。") from exc
        return model_dir, reference

    def public_anomaly_selection(records: list[dict]) -> list[dict]:
        return [{
            "index": index, "item_id": str(row.get("item_id") or row.get("id") or ""),
            "filename": Path(str(row.get("image_path") or "")).name,
            "label": str(row.get("label") or ""), "score": float(row.get("score") or 0.0),
            "reason": str(row.get("reason") or ""),
        } for index, row in enumerate(records)]

    def run_anomaly_selection_job(job: _AnomalySelectionJob, operation: Callable) -> None:
        def progress(data: dict) -> None:
            with app.state.lock:
                job.done = int(data.get("images_processed") or 0)
                job.total = int(data.get("images_total") or 0)
                job.message = f"已掃描 {job.done}/{job.total} 張影像"

        try:
            with app.state.lock:
                job.state, job.phase, job.message = "running", "scanning", "準備掃描影像"
            result = operation(progress)
            with app.state.lock:
                job.result = result
                job.done = job.total = max(job.total, 1)
                job.state, job.phase, job.message = "completed", "completed", "掃描完成"
        except Exception:
            logger.exception("LV anomaly selection failed (job=%s)", job.job_id)
            with app.state.lock:
                job.state, job.phase, job.message = "failed", "failed", "掃描失敗"
                job.error = {"code": "ANOMALY_SELECTION_FAILED", "message": "掃描未完成，請檢查模型、來源及本機工作區。", "request_id": job.job_id}

    def start_anomaly_selection(operation: Callable, job: _AnomalySelectionJob) -> dict:
        threading.Thread(target=run_anomaly_selection_job, args=(job, operation), daemon=True,
                         name=f"lv-anomaly-selection-{job.job_id[:8]}").start()
        return {"job_id": job.job_id, "state": job.state}

    def reserve_anomaly_selection() -> _AnomalySelectionJob:
        if has_active_job():
            raise HTTPException(status_code=409, detail="請先完成目前的分析工作。")
        job = _AnomalySelectionJob(job_id=uuid.uuid4().hex)
        app.state.anomaly_selection_jobs.clear()
        app.state.anomaly_selection_jobs[job.job_id] = job
        return job

    @app.post("/api/v1/anomaly/runs/{run_id}/patch-predictions/jobs", status_code=202)
    def create_anomaly_patch_predictions_job(run_id: str, request: AnomalyPatchPredictionsRequest) -> dict:
        from react_anomaly import write_anomaly_patch_predictions

        with app.state.lock:
            run = dict(anomaly_chart_run(run_id, request.expected_revision))
            if run.get("bank") is None or run["score_mode"] != "patch":
                raise HTTPException(status_code=422, detail="此結果需要 patch Normal Bank 才能產生預標。")
            job = reserve_anomaly_selection()

        def operation(progress: Callable) -> dict:
            return write_anomaly_patch_predictions(run, job.job_id, quantile=request.quantile,
                                                   min_area_frac=request.min_area_frac, progress=progress)

        threading.Thread(target=run_anomaly_selection_job, args=(job, operation), daemon=True,
                         name=f"lv-anomaly-predictions-{job.job_id[:8]}").start()
        return {"job_id": job.job_id}

    @app.get("/api/v1/anomaly/selection/jobs/{job_id}")
    def get_anomaly_selection_job(job_id: str) -> dict:
        with app.state.lock:
            job = app.state.anomaly_selection_jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="找不到此掃描工作。")
            return _fewshot_sample_bank_job_view(job)

    @app.post("/api/v1/anomaly/batch/jobs", status_code=202)
    def create_anomaly_batch_job(request: AnomalyBatchRequest) -> dict:
        from react_anomaly import scan_anomaly_candidates

        targets = anomaly_selection_targets(request)
        with app.state.lock:
            if has_active_job():
                raise HTTPException(status_code=409, detail="請先完成目前的分析工作。")
            model_dir, reference = anomaly_selection_setup(request, targets)
            job = reserve_anomaly_selection()

        def operation(progress: Callable) -> dict:
            result = scan_anomaly_candidates(model_dir, targets, request.objective, request.k, reference,
                                             resume=request.resume, progress=progress)
            records = result.get("topk_records") or []
            with app.state.lock:
                app.state.anomaly_batches.clear()
                app.state.anomaly_batches[job.job_id] = {"targets": targets, "records": records}
            return {
                "batch_id": job.job_id, "objective": result["objective"], "done": bool(result["done"]),
                "images_processed": result["images_processed"], "images_total": result["images_total"],
                "objects_scored": result["objects_scored"], "candidates": public_anomaly_selection(records),
                "diversity_applied": bool(result.get("diversity_applied")),
                "skipped_count": len(result.get("skipped") or []),
            }

        return start_anomaly_selection(operation, job)

    def anomaly_selection_source(record: dict, targets: list[Path]) -> tuple[Path, str]:
        try:
            path = Path(record["image_path"]).resolve(strict=True)
            if not path.is_file() or not any(path.is_relative_to(target) for target in targets):
                raise ValueError("source is outside the selected targets")
            sha256 = _sha256_file(path)
            if str(record.get("item_id") or record.get("id") or "").split(":", 1)[0] != sha256[:16]:
                raise ValueError("source has changed")
            return path, sha256
        except (OSError, ValueError, KeyError) as exc:
            raise HTTPException(status_code=409, detail="候選原始影像已變更或無法讀取，請重新掃描。") from exc

    def anomaly_selection_thumbnail(records: list[dict], targets: list[Path], index: int) -> Response:
        if index < 0 or index >= len(records):
            raise HTTPException(status_code=404, detail="找不到此候選。")
        row = records[index]
        path, _ = anomaly_selection_source(row, targets)
        image = safe_open_image(path)
        if image is None:
            raise HTTPException(status_code=404, detail="候選原始影像無法解碼。")
        crop = crop_bbox(image, *row["bbox"], pad=0.1)
        crop.thumbnail((768, 768))
        output = BytesIO()
        crop.convert("RGB").save(output, format="JPEG", quality=86, optimize=True)
        return Response(content=output.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    def anomaly_batch(batch_id: str) -> dict:
        batch = app.state.anomaly_batches.get(batch_id)
        if batch is None:
            raise HTTPException(status_code=404, detail="找不到目前的分批掃描結果。")
        return batch

    @app.get("/api/v1/anomaly/batch/{batch_id}/items/{index}/preview.jpg")
    def get_anomaly_batch_thumbnail(batch_id: str, index: int) -> Response:
        batch = anomaly_batch(batch_id)
        return anomaly_selection_thumbnail(batch["records"], batch["targets"], index)

    @app.post("/api/v1/anomaly/batch/{batch_id}/curation", status_code=201)
    def add_anomaly_batch_curation(batch_id: str, request: AnomalySelectionCurationRequest) -> dict:
        batch = anomaly_batch(batch_id)
        records = batch["records"]
        if any(index < 0 or index >= len(records) for index in request.indices):
            raise HTTPException(status_code=422, detail="候選索引不屬於目前的掃描結果。")
        items = []
        for index in dict.fromkeys(request.indices):
            row = records[index]
            path, digest = anomaly_selection_source(row, batch["targets"])
            items.append({
                "index": index, "filename": path.name, "path": str(path), "image_path": str(path),
                "sha256": digest, "source": "anomaly", "source_run_id": batch_id,
                "label": row.get("label") or "", "split": "", "score": float(row.get("score") or 0.0),
                "reason": str(row.get("reason") or "分批掃描候選，待人工覆核"), "level": "image",
            })
        try:
            added, skipped = app.state.curation_store.add(items)
            return {"added": added, "skipped": skipped, "total": len(app.state.curation_store.list_items())}
        except CurationStoreError as exc:
            raise curation_store_error() from exc

    def anomaly_monitor(workspace_id: str) -> dict:
        workspace = app.state.anomaly_monitor_workspaces.get(workspace_id)
        if workspace is None:
            raise HTTPException(status_code=404, detail="找不到已開啟的監看工作區。")
        return workspace

    def anomaly_monitor_path(request: AnomalyMonitorLocation, targets: list[Path]) -> Path:
        from object_eval import dataset_cache_dir
        from react_anomaly import cache_root

        folder = request.workspace_dir.strip()
        if folder:
            [location] = _resolve_nativeapp_folder_list([folder], [request.workspace_grant_id])
            return Path(location).expanduser().resolve()
        if request.workspace_grant_id:
            raise HTTPException(status_code=422, detail="請選擇符合授權的監看工作區。")
        destination = dataset_cache_dir(targets[0], "al_watch")
        if destination.is_symlink() or destination.parent.is_symlink() or not destination.resolve().is_relative_to(cache_root()):
            raise HTTPException(status_code=422, detail="本機快取的監看工作區位置無效。")
        return destination.resolve()

    def assert_anomaly_monitor_location(path: Path, targets: list[Path], model_dir: Path) -> None:
        import al_workspace

        sources = [*targets, model_dir.resolve()]
        if any(path.is_relative_to(source) or source.is_relative_to(path) for source in sources):
            raise ValueError("monitor workspace overlaps a selected source")
        al_workspace.assert_safe_workspace(path, sources)
        for filename in ("profile.yaml", "reference.npy", "queue.jsonl", "labels.jsonl", "state.json", "runs", "al_batch_ck", "lock"):
            if (path / filename).is_symlink():
                raise ValueError("monitor workspace artifacts cannot be symbolic links")

    def anomaly_monitor_profile(workspace: dict) -> dict:
        import al_workspace

        path = workspace["path"]
        targets = workspace["targets"]
        model_dir = workspace["model_dir"]
        assert_anomaly_monitor_location(path, targets, model_dir)
        profile_path = path / "profile.yaml"
        if not profile_path.is_file():
            raise FileNotFoundError("monitor profile does not exist")
        profile = al_workspace.load_profile(path)
        folders = profile["watch_folders"]
        if not isinstance(folders, list) or len(folders) != len(targets) or {Path(folder).resolve() for folder in folders} != set(targets):
            raise ValueError("monitor profile paths differ from the selected targets")
        profile_model_path = Path(profile["model_dir"]).resolve()
        profile_model_digest = hashlib.sha256(os.fsencode(profile_model_path)).hexdigest()
        if profile_model_path != model_dir.resolve() and profile_model_digest != workspace.get("legacy_model_path_sha256"):
            raise ValueError("monitor profile model differs from the selected model")
        objective = profile["objective"]
        if objective not in ("novelty", "uncertain", "confusion", "similar"):
            raise ValueError("unsupported anomaly monitor objective")
        if type(profile["k"]) is not int or not 1 <= profile["k"] <= 500:
            raise ValueError("unsupported anomaly monitor queue size")
        if objective == "similar" and (profile["reference_vector_file"] != "reference.npy" or not (path / "reference.npy").is_file()):
            raise ValueError("reference vector must be stored inside the selected workspace")
        return profile

    def anomaly_monitor_status(workspace: dict) -> dict:
        import al_service
        import al_workspace

        path = workspace["path"]
        records = al_workspace.read_queue(path)
        labels = {str(label.get("id")): label for label in al_workspace.read_labels(path)}
        items = [{**item, "human_decision": labels.get(item["item_id"], {}).get("decision")}
                 for item in public_anomaly_selection(records)]
        status = al_service.status(path)
        last_run = status["last_run"]
        return {
            "workspace_id": workspace["id"], "objective": workspace["objective"], "k": workspace["k"],
            "locked": status["locked"], "items": items,
            "last_run": {key: last_run.get(key) for key in ("run_id", "new", "changed", "deleted", "objects_scored", "queue_len")}
            if isinstance(last_run, dict) else None,
        }

    def register_anomaly_monitor(workspace: dict, profile: dict) -> dict:
        path = workspace["path"]
        workspace_id = next((key for key, item in app.state.anomaly_monitor_workspaces.items() if item["path"] == path), uuid.uuid4().hex)
        workspace.update(id=workspace_id, objective=profile["objective"], k=profile["k"])
        app.state.anomaly_monitor_workspaces[workspace_id] = workspace
        return anomaly_monitor_status(workspace)

    @app.post("/api/v1/anomaly/monitors/open")
    def open_anomaly_monitor(request: AnomalyMonitorLocation) -> dict:
        from react_anomaly import saved_anomaly_model_dir
        import yaml

        targets = anomaly_selection_targets(request)
        path = anomaly_monitor_path(request, targets)
        with app.state.lock:
            model_id = request.model_id
            bundle = app.state.anomaly_models.get(model_id)
            if not bundle:
                raise HTTPException(status_code=409, detail="這個瑕疵偵測模型已卸載，請重新載入後再開啟監看。")
            workspace = {
                "path": path, "targets": targets, "model_dir": saved_anomaly_model_dir(model_id),
                "legacy_model_path_sha256": bundle.get("_legacy_model_path_sha256"),
            }
            try:
                profile = anomaly_monitor_profile(workspace)
            except FileNotFoundError:
                return {"monitor": None}
            except (OSError, ValueError, KeyError, TypeError, AttributeError, yaml.YAMLError) as exc:
                raise HTTPException(status_code=422, detail="無法讀回監看設定，請確認資料夾與目前來源及模型相符。") from exc
            return {"monitor": register_anomaly_monitor(workspace, profile)}

    @app.post("/api/v1/anomaly/monitors", status_code=201)
    def initialize_anomaly_monitor(request: AnomalyMonitorRequest) -> dict:
        import al_service

        targets = anomaly_selection_targets(request)
        path = anomaly_monitor_path(request, targets)
        with app.state.lock:
            if has_active_job():
                raise HTTPException(status_code=409, detail="請先完成目前的分析工作。")
            model_dir, reference = anomaly_selection_setup(request, targets)
            try:
                assert_anomaly_monitor_location(path, targets, model_dir)
                profile = al_service.init_workspace(path, name=targets[0].name, watch_folders=targets, model_dir=model_dir,
                                                    objective=request.objective, k=request.k, reference_vector=reference)
            except (OSError, ValueError) as exc:
                raise HTTPException(status_code=422, detail="無法初始化監看工作區，請選擇來源以外的可寫入位置。") from exc
            return register_anomaly_monitor({"path": path, "targets": targets, "model_dir": model_dir}, profile)

    @app.get("/api/v1/anomaly/monitors/{workspace_id}")
    def get_anomaly_monitor(workspace_id: str) -> dict:
        return anomaly_monitor_status(anomaly_monitor(workspace_id))

    @app.post("/api/v1/anomaly/monitors/{workspace_id}/scan", status_code=202)
    def scan_anomaly_monitor(workspace_id: str) -> dict:
        import al_service
        workspace = anomaly_monitor(workspace_id)
        with app.state.lock:
            job = reserve_anomaly_selection()

        def operation(progress: Callable) -> dict:
            profile = anomaly_monitor_profile(workspace)
            if profile["objective"] != workspace["objective"] or profile["k"] != workspace["k"]:
                raise ValueError("monitor profile settings were updated; reopen the workspace")
            result = al_service.run_once(workspace["path"], progress=progress, profile={**profile, "model_dir": str(workspace["model_dir"])})
            if result.get("status") != "ok":
                raise ValueError("monitor scan did not complete")
            return anomaly_monitor_status(workspace)

        return start_anomaly_selection(operation, job)

    @app.get("/api/v1/anomaly/monitors/{workspace_id}/items/{index}/preview.jpg")
    def get_anomaly_monitor_thumbnail(workspace_id: str, index: int) -> Response:
        import al_workspace

        workspace = anomaly_monitor(workspace_id)
        return anomaly_selection_thumbnail(al_workspace.read_queue(workspace["path"]), workspace["targets"], index)

    @app.post("/api/v1/anomaly/monitors/{workspace_id}/labels")
    def label_anomaly_monitor_item(workspace_id: str, request: AnomalyMonitorLabelRequest) -> dict:
        import al_workspace

        workspace = anomaly_monitor(workspace_id)
        row = next((row for row in al_workspace.read_queue(workspace["path"]) if row.get("id") == request.item_id), None)
        if row is None:
            raise HTTPException(status_code=404, detail="找不到目前的待標候選。")
        anomaly_selection_source(row, workspace["targets"])
        al_workspace.append_label(workspace["path"], {"id": request.item_id, "label": row.get("label") or "",
                                                      "decision": request.decision, "decided_at": datetime.now(timezone.utc).timestamp()})
        return anomaly_monitor_status(workspace)

    @app.get("/api/v1/anomaly/monitors/{workspace_id}/profile.yaml")
    def download_anomaly_monitor_profile(workspace_id: str) -> Response:
        profile = anomaly_monitor(workspace_id)["path"] / "profile.yaml"
        if not profile.is_file() or profile.is_symlink():
            raise HTTPException(status_code=404, detail="找不到監看設定。")
        filename = urllib.parse.quote(f"al_profile_{profile.parent.name}.yaml", safe="")
        return Response(content=profile.read_bytes(), media_type="text/yaml", headers={
            "Content-Disposition": f"attachment; filename*=UTF-8''{filename}", "Cache-Control": "no-store",
        })

    def anomaly_prelabel_state(run_id: str, expected_revision: int) -> dict:
        with app.state.lock:
            run = app.state.anomaly_runs.get(run_id)
            if run is None:
                raise HTTPException(status_code=404, detail={
                    "code": "ANOMALY_RUN_NOT_FOUND",
                    "message": "找不到目前 worker 的瑕疵偵測結果，請重新套用模型。",
                    "request_id": uuid.uuid4().hex,
                })
            if int(run["revision"]) != expected_revision:
                raise HTTPException(status_code=409, detail={
                    "code": "ANOMALY_RUN_REVISION_CONFLICT",
                    "message": "偵測結果已更新，請重新預覽預標。",
                    "request_id": uuid.uuid4().hex,
                })
            bundle_id = str(run.get("model_bundle_id") or "")
            bundle = app.state.anomaly_models.get(bundle_id) if bundle_id else None
            if not bundle or run.get("model_bundle_id") != bundle_id:
                raise HTTPException(status_code=409, detail={
                    "code": "PRELABEL_MODEL_UNAVAILABLE",
                    "message": "目前載入的模型與這次偵測結果不一致，請重新套用模型。",
                    "request_id": uuid.uuid4().hex,
                })
            head = bundle.get("head")
            if not head:
                raise HTTPException(status_code=409, detail={
                    "code": "PRELABEL_HEAD_UNAVAILABLE",
                    "message": "此模型沒有瑕疵分類頭，無法預標。請使用瑕疵類別語義建立並載入分類頭模型。",
                    "request_id": uuid.uuid4().hex,
                })
            records = list(run.get("records") or [])
            raw_embeddings = run.get("obj_emb")
            raw_scores = run.get("scores")
            if raw_embeddings is None or raw_scores is None:
                raise HTTPException(status_code=409, detail={
                    "code": "PRELABEL_EMBEDDINGS_UNAVAILABLE",
                    "message": "這次結果沒有可用的物件 embedding，無法預標；請重新套用物件層級模型。",
                    "request_id": uuid.uuid4().hex,
                })
            embeddings = np.asarray(raw_embeddings, dtype=np.float32)
            scores = np.asarray(raw_scores, dtype=np.float64)
            if (
                embeddings.ndim != 2 or embeddings.shape[0] != len(records)
                or scores.ndim != 1 or len(scores) != len(records)
                or not np.isfinite(embeddings).all() or not np.isfinite(scores).all()
            ):
                raise HTTPException(status_code=409, detail={
                    "code": "PRELABEL_EMBEDDINGS_UNAVAILABLE",
                    "message": "物件 embedding 與偵測結果沒有對齊，請重新套用模型。",
                    "request_id": uuid.uuid4().hex,
                })
            return {
                "run": run,
                "records": records,
                "embeddings": embeddings,
                "scores": scores,
                "threshold": float(run["threshold"]),
                "head": head,
                "class_names": [str(value) for value in (head.get("classes") or [])],
                "source_dirs": list(run.get("target_folders") or []),
                "model_bundle_id": bundle_id,
                "revision": int(run["revision"]),
            }

    def anomaly_prelabel_decisions(state: dict, request: AnomalyPrelabelRequest) -> list[dict]:
        classes = set(state["class_names"])
        if request.target_classes is not None and not set(request.target_classes) <= classes:
            raise HTTPException(status_code=422, detail={
                "code": "PRELABEL_CLASS_SELECTION_INVALID",
                "message": "預標類別不在目前模型的分類頭中，請重新選擇。",
                "request_id": uuid.uuid4().hex,
            })
        try:
            import prelabel as _prelabel
            return _prelabel.prelabel_records(
                state["records"], state["embeddings"], state["scores"], state["head"],
                anomaly_threshold=state["threshold"], min_conf=request.min_conf,
                target_classes=request.target_classes,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail={
                "code": "PRELABEL_EVALUATION_INVALID",
                "message": f"無法計算預標：{exc}",
                "request_id": uuid.uuid4().hex,
            }) from exc

    @app.post("/api/v1/anomaly/runs/{run_id}/prelabel/preview")
    def preview_anomaly_prelabels(
        run_id: str, request: AnomalyPrelabelPreviewRequest,
    ) -> dict:
        state = anomaly_prelabel_state(run_id, request.expected_revision)
        decisions = anomaly_prelabel_decisions(state, request)
        start = min(request.offset, len(decisions))
        rows = []
        for decision in decisions[start:start + request.limit]:
            index = int(decision["item"])
            record = state["records"][index]
            rows.append({
                "index": index,
                "filename": Path(str(record.get("image_path") or "")).name,
                "label": str(record.get("label") or ""),
                "obj_index": int(record.get("obj_index") or 0),
                "bbox": [float(value) for value in record["bbox"]],
                "score": float(state["scores"][index]),
                "pred": str(decision["pred"]),
                "confidence": float(decision["conf"]),
                "accept": bool(decision["accept"]),
            })
        return {
            "run_id": run_id,
            "revision": state["revision"],
            "min_conf": request.min_conf,
            "target_classes": request.target_classes if request.target_classes is not None else state["class_names"],
            "class_names": state["class_names"],
            "total": len(decisions),
            "accepted": sum(1 for decision in decisions if decision["accept"]),
            "offset": start,
            "limit": request.limit,
            "items": rows,
        }

    @app.post("/api/v1/anomaly/runs/{run_id}/prelabel/export")
    def export_anomaly_prelabels(
        run_id: str, request: AnomalyPrelabelExportRequest,
    ) -> dict:
        state = anomaly_prelabel_state(run_id, request.expected_revision)
        decisions = anomaly_prelabel_decisions(state, request)
        try:
            import prelabel as _prelabel
            lines = _prelabel.to_yolo_lines(
                state["records"], decisions, class_names=state["class_names"],
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail={
                "code": "PRELABEL_EXPORT_INVALID",
                "message": f"無法準備 YOLO 預標：{exc}",
                "request_id": uuid.uuid4().hex,
            }) from exc
        with app.state.lock:
            current = app.state.anomaly_runs.get(run_id)
            if (
                current is None
                or int(current["revision"]) != state["revision"]
                or state["model_bundle_id"] not in app.state.anomaly_models
            ):
                raise HTTPException(status_code=409, detail={
                    "code": "ANOMALY_RUN_REVISION_CONFLICT",
                    "message": "偵測結果或模型已更新，請重新預覽預標後再匯出。",
                    "request_id": uuid.uuid4().hex,
                })
            try:
                output_dir = dataset_output_destination(
                    request.output_dir, request.output_folder_grant_id, state["source_dirs"], "prelabel_out",
                )
                result = _prelabel.export_prelabels(
                    lines, output_dir, class_names=state["class_names"],
                    source_dirs=state["source_dirs"],
                )
            except ValueError as exc:
                logger.info("LV prelabel export rejected (run=%s): %s", run_id, exc)
                raise HTTPException(status_code=422, detail={
                    "code": "PRELABEL_EXPORT_UNSAFE",
                    "message": "匯出安全檢查未通過：請選來源資料夾之外、且不含 images 子資料夾的輸出位置。",
                    "request_id": uuid.uuid4().hex,
                }) from exc
            except OSError:
                logger.exception("LV prelabel export failed (run=%s)", run_id)
                raise HTTPException(status_code=500, detail={
                    "code": "PRELABEL_EXPORT_FAILED",
                    "message": "無法寫入預標輸出位置。請確認資料夾可寫入後重試。",
                    "request_id": uuid.uuid4().hex,
                }) from None
        return {
            "run_id": run_id,
            "revision": state["revision"],
            "accepted": sum(1 for decision in decisions if decision["accept"]),
            "written": int(result["written"]),
            "objects": int(result["objects"]),
            "class_names": state["class_names"],
        }

    @app.post("/api/v1/anomaly/runs/{run_id}/reapply")
    def reapply_anomaly_run(run_id: str, request: ReapplyAnomalyRunRequest) -> dict:
        from react_anomaly import anomaly_run_view, reclassify_anomaly_run
        with app.state.lock:
            run = app.state.anomaly_runs.get(run_id)
            if run is None:
                raise HTTPException(status_code=404, detail="找不到目前 worker 的瑕疵偵測結果")
            try:
                reclassify_anomaly_run(
                    run,
                    expected_revision=request.expected_revision,
                    confirmed=request.confirmed,
                    contamination=request.contamination,
                )
                app.state.anomaly_review_marks[tuple(sorted(run["target_folders"]))] = {
                    anomaly_record_identity(record): run["confirmed"][str(index)]
                    for index, record in enumerate(run["records"]) if str(index) in run["confirmed"]
                }
            except ValueError as exc:
                status = 409 if "已更新" in str(exc) else 422
                raise HTTPException(status_code=status, detail=str(exc)) from exc
            return anomaly_run_view(run)

    @app.post("/api/v1/anomaly/models/{run_id}/training/curation/items", status_code=201)
    @app.post("/api/v1/anomaly/runs/{run_id}/curation/items", status_code=201)
    def add_anomaly_candidates_to_curation(
        run_id: str,
        request: AddAnomalyCurationRequest,
    ) -> dict:
        with app.state.lock:
            run = anomaly_training_run(run_id) if run_id.startswith("am_") else app.state.anomaly_runs.get(run_id)
            if run is None:
                raise HTTPException(status_code=404, detail="找不到目前 worker 的瑕疵偵測結果")
            if request.expected_revision != int(run["revision"]):
                raise HTTPException(status_code=409, detail={
                    "code": "ANOMALY_RUN_REVISION_CONFLICT",
                    "message": "偵測結果已更新，請重新載入後再加入策展清單。",
                    "request_id": uuid.uuid4().hex,
                })
            records = run["records"]
            labels = np.asarray(run["labels"], dtype=object)
            scores = np.asarray(run["scores"], dtype=float)
            indices = np.flatnonzero(labels == "bad").tolist() if request.indices == "all_bad" else request.indices
            if any(index < 0 or index >= len(records) or index >= len(labels) or index >= len(scores)
                   for index in indices):
                raise HTTPException(status_code=422, detail={
                    "code": "INVALID_ANOMALY_RECORD_INDEX",
                    "message": "選取的異常候選不屬於目前這次評分結果。",
                    "request_id": uuid.uuid4().hex,
                })
            entries = []
            for index in dict.fromkeys(indices):
                record = records[index]
                try:
                    path = Path(record["image_path"]).expanduser().resolve(strict=True)
                    if not path.is_file():
                        raise OSError("source is not a file")
                    digest = hashlib.sha256()
                    with path.open("rb") as handle:
                        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                            digest.update(chunk)
                except (KeyError, OSError) as exc:
                    raise HTTPException(status_code=404, detail={
                        "code": "CURATION_IMAGE_UNAVAILABLE",
                        "message": "選取的原始影像已無法讀取，沒有加入策展清單。",
                        "request_id": uuid.uuid4().hex,
                    }) from exc
                bbox = [float(value) for value in record.get("bbox", (0, 0, 1, 1))]
                if len(bbox) != 4 or not np.isfinite(bbox).all():
                    raise HTTPException(status_code=409, detail="異常候選的原始影像框資料無效")
                source = {
                    "index": index,
                    "filename": path.name,
                    "path": str(path),
                    "image_path": str(path),
                    "label": str(record.get("label") or ""),
                    "split": str(record.get("split") or ""),
                    "sha256": digest.hexdigest(),
                    "source": "anomaly",
                    "source_run_id": run_id,
                    "score": float(scores[index]),
                    "reason": "Anomaly score candidate; human review required.",
                    "level": "object",
                    "bbox": bbox,
                    "obj_index": int(record.get("obj_index") or 0),
                }
                entries.append(source)
            try:
                added, skipped = app.state.curation_store.add(entries)
                items = app.state.curation_store.list_items()
            except CurationStoreError as exc:
                raise curation_store_error() from exc
        return {
            "added": added,
            "skipped": skipped,
            "items": [public_curation_item(item) for item in items],
            "total": len(items),
            "anomaly_originals": len({item["path"] for item in items if item.get("source") == "anomaly"}),
        }

    def crop_anomaly_record(run: dict, index: int):
        if index < 0 or index >= len(run["records"]):
            raise HTTPException(status_code=404, detail="找不到指定物件")
        record = run["records"][index]
        image = safe_open_image(record["image_path"])
        if image is None:
            raise HTTPException(status_code=404, detail="目標影像已無法讀取")
        from object_eval import DEFAULT_POLICY, _adaptive_pad_px
        pad = float((run["model_meta"].get("embedding_recipe") or {}).get("pad", DEFAULT_POLICY["pad"]))
        bbox = tuple(float(value) for value in record["bbox"])
        return run, record, crop_bbox(image, *bbox, pad_px=_adaptive_pad_px(bbox, *image.size, pad))

    def anomaly_object_crop(run_id: str, index: int):
        with app.state.lock:
            run = app.state.anomaly_runs.get(run_id)
            if run is None:
                raise HTTPException(status_code=404, detail="找不到目前 worker 的瑕疵偵測結果")
        return crop_anomaly_record(run, index)

    def anomaly_crop_preview(crop) -> Response:
        crop.thumbnail((768, 768))
        output = BytesIO()
        crop.convert("RGB").save(output, format="JPEG", quality=86, optimize=True)
        return Response(content=output.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/v1/anomaly/models/{model_id}/training/objects/{index}/preview.jpg")
    def get_anomaly_training_preview(model_id: str, index: int) -> Response:
        with app.state.lock:
            training = anomaly_training_run(model_id)
        _run, _record, crop = crop_anomaly_record(training, index)
        return anomaly_crop_preview(crop)

    @app.get("/api/v1/anomaly/runs/{run_id}/objects/{index}/preview.jpg")
    def get_anomaly_object_preview(run_id: str, index: int) -> Response:
        _run, _record, crop = anomaly_object_crop(run_id, index)
        return anomaly_crop_preview(crop)

    @app.post("/api/v1/anomaly/runs/{run_id}/objects/{index}/explanation")
    def get_anomaly_object_explanation(run_id: str, index: int, request: ExplainAnomalyRecordRequest) -> Response:
        from react_anomaly import explain_anomaly_record

        with app.state.lock:
            run = anomaly_chart_run(run_id, request.expected_revision)
            if not 0 <= index < len(run["records"]):
                raise HTTPException(status_code=404, detail="找不到指定物件。")
            record = run["records"][index]
            meta = run["model_meta"]
            head = (app.state.anomaly_models.get(run["model_bundle_id"]) or {}).get("head")
        try:
            path = Path(record["image_path"]).resolve(strict=True)
            if not any(path.is_relative_to(Path(folder).resolve()) for folder in run["target_folders"]):
                raise OSError("source outside available targets")
            result = explain_anomaly_record({**record, "image_path": str(path)}, meta, head, request.model_dump())
        except ValueError as exc:
            message = str(exc)
            for folder in run["target_folders"]:
                message = message.replace(folder, "選取資料夾")
            raise HTTPException(status_code=422, detail=message[:500]) from exc
        except OSError as exc:
            raise HTTPException(status_code=422, detail="無法讀取選取物件或載入本機權重。") from exc
        with app.state.lock:
            anomaly_chart_run(run_id, request.expected_revision)
        return JSONResponse(result, headers={"Cache-Control": "no-store"})

    def anomaly_heatmap_evidence(run_id: str, index: int):
        run, record, crop = anomaly_object_crop(run_id, index)
        if run["score_mode"] != "patch" or run.get("bank") is None:
            raise HTTPException(status_code=409, detail="物件分數模式沒有 patch 熱圖")
        try:
            from anomaly_heatmap import render_heatmap
            from anomaly_score import score_object
            from patch_features import extract_patch_grid
            meta = run["model_meta"]
            patch = extract_patch_grid(crop, target_res=int(meta["target_res"]), model=str(meta["model"]))
            _score, patch_scores = score_object(patch["feats"], patch["grid"], run["bank"])
            heatmap = render_heatmap(patch_scores, crop)
        except Exception as exc:
            logger.exception("LV anomaly heatmap failed (run=%s, index=%s)", run_id, index)
            raise HTTPException(status_code=500, detail="無法產生物件熱圖；請檢查本機模型權重與 worker 記錄") from exc
        metadata = {"kind": "anomaly", "source_id": Path(record["image_path"]).name,
                    "model_id": str(meta["model"]), "grid": list(np.asarray(patch_scores).shape),
                    "raw_min": float(np.min(patch_scores)), "raw_max": float(np.max(patch_scores)),
                    "raw_sum": float(np.sum(patch_scores)), "warning": "相對 Normal Bank 的局部異常分數"}
        return heatmap, metadata

    @app.get("/api/v1/anomaly/runs/{run_id}/objects/{index}/heatmap.png")
    def get_anomaly_object_heatmap(run_id: str, index: int) -> Response:
        heatmap, _metadata = anomaly_heatmap_evidence(run_id, index)
        heatmap.thumbnail((768, 768))
        output = BytesIO()
        heatmap.save(output, format="PNG", optimize=True)
        return Response(content=output.getvalue(), media_type="image/png", headers={"Cache-Control": "no-store"})

    @app.get("/api/v1/anomaly/runs/{run_id}/objects/{index}/heatmap.json")
    def get_anomaly_object_heatmap_metadata(run_id: str, index: int) -> Response:
        _heatmap, metadata = anomaly_heatmap_evidence(run_id, index)
        return JSONResponse(metadata, headers={"Content-Disposition": "attachment; filename=anomaly_heatmap.json"})

    @app.get("/api/v1/anomaly/predictions/{artifact_id}/export.zip")
    def export_anomaly_patch_predictions(artifact_id: str) -> Response:
        from react_anomaly import anomaly_prediction_directory
        from zipfile import ZIP_DEFLATED, ZipFile
        try:
            folder = anomaly_prediction_directory(artifact_id)
            if not folder.is_dir():
                raise ValueError("missing")
            output = BytesIO()
            with ZipFile(output, "w", ZIP_DEFLATED) as archive:
                for path in sorted(folder.rglob("*.txt")):
                    if path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(folder.resolve()):
                        archive.write(path, path.relative_to(folder).as_posix())
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=404, detail="找不到預標資料夾") from exc
        return Response(content=output.getvalue(), media_type="application/zip", headers={"Content-Disposition": "attachment; filename=anomaly_yolo_predictions.zip"})

    @app.get("/api/v1/anomaly/models")
    def list_anomaly_models() -> dict:
        from react_anomaly import _view, list_saved
        items = list_saved()
        known = {row["model_id"] for row in items}
        with app.state.lock:
            current_id = app.state.current_anomaly_model_id
            current = app.state.anomaly_models.get(current_id) if current_id else None
            if current_id and current and current_id not in known:
                items.insert(0, _view(current_id, current, source="built"))
            elif current and current.get("_training"):
                items = [_view(current_id, current, source="saved", saved_at=row["saved_at"])
                         if row["model_id"] == current_id else row for row in items]
        for item in items:
            item["active"] = item["model_id"] == current_id
        return {"items": items}

    @app.post("/api/v1/anomaly/models/{model_id}/save")
    def save_anomaly_model(model_id: str) -> dict:
        from react_anomaly import save_bundle
        with app.state.lock:
            bundle = app.state.anomaly_models.get(model_id)
            if bundle is None:
                raise HTTPException(status_code=404, detail="目前 worker 沒有此模型；請重新載入已保存模型")
            selected_folders = bundle.get("_selected_folders", [])
            if selected_folders and not bundle.get("_legacy_model_path_sha256"):
                bundle["_default_training_folder"] = selected_folders[0]
        try:
            saved = save_bundle(model_id, bundle, selected_folders)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("LV anomaly model save failed (model=%s)", model_id)
            raise HTTPException(status_code=500, detail="模型保存失敗；請檢查 LV_CACHE_DIR 可用空間與權限") from exc
        return {"model": saved}

    @app.post("/api/v1/anomaly/models/{model_id}/export", status_code=201)
    def export_anomaly_model(model_id: str, request: ImportLegacyBankRequest) -> dict:
        from anomaly_bank_store import assert_safe_bank_dir
        from react_anomaly import save_bundle, saved_anomaly_model_dir

        [folder] = _resolve_nativeapp_folder_list([request.folder], [request.folder_grant_id])
        parent = Path(folder).expanduser().resolve()
        if not parent.is_dir():
            raise HTTPException(status_code=422, detail="請選擇存在且可寫入的模型輸出資料夾。")
        with app.state.lock:
            bundle = app.state.anomaly_models.get(model_id)
            if bundle is None:
                raise HTTPException(status_code=404, detail="找不到目前模型，請先建立或載入。")
            run = next((item for item in reversed(list(app.state.anomaly_runs.values()))
                        if item.get("model_bundle_id") == model_id), {})
            sources = [*bundle.get("_selected_folders", []), *run.get("target_folders", [])]
            destination = parent / saved_anomaly_model_dir(model_id).name
            if destination.exists() or destination.is_symlink():
                raise HTTPException(status_code=409, detail="此資料夾已有相同的模型套件；請選另一個輸出位置。")
            try:
                assert_safe_bank_dir(parent, sources)
                save_bundle(model_id, bundle, sources, destination=destination)
            except (OSError, ValueError) as exc:
                raise HTTPException(status_code=422, detail="無法匯出模型；請選擇來源資料集之外的可寫入位置。") from exc
        return {"folder_name": destination.name}

    @app.post("/api/v1/anomaly/models/load")
    def load_anomaly_model(request: LoadAnomalyModelRequest) -> dict:
        from react_anomaly import load_bundle, load_dataset_anomaly_model
        if bool(request.model_id) == bool(request.training_folder):
            raise HTTPException(status_code=422, detail="請選擇模型版本或訓練資料夾。")
        with app.state.lock:
            if has_active_job():
                raise HTTPException(status_code=409, detail="請等目前工作完成後再切換模型")
        try:
            if request.training_folder:
                [folder] = _resolve_nativeapp_folder_list([request.training_folder], [request.folder_grant_id])
                bundle, view, display = load_dataset_anomaly_model(folder)
                view["default_model_location"] = display
            else:
                bundle, view = load_bundle(request.model_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="找不到完整的已保存模型") from exc
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=422, detail="模型檔案不完整、損毀或不相容，請重新選擇有效模型") from exc
        with app.state.lock:
            if has_active_job():
                raise HTTPException(status_code=409, detail="請等目前工作完成後再切換模型")
            remember_anomaly_model(view["model_id"], bundle)
            app.state.current_anomaly_model_id = view["model_id"]
        return {"model": view}

    @app.post("/api/v1/anomaly/models/import", status_code=201)
    def import_anomaly_model(request: ImportLegacyBankRequest) -> dict:
        from react_anomaly import _view, load_legacy_bundle, save_bundle

        [path] = _resolve_nativeapp_folder_list([request.folder], [request.folder_grant_id])
        try:
            folder = Path(path).expanduser().resolve(strict=True)
            bundle = load_legacy_bundle(folder)
            bundle["_selected_folders"] = [str(folder)]
            bundle["_legacy_model_path_sha256"] = hashlib.sha256(os.fsencode(folder)).hexdigest()
            model_id = "am_" + uuid.uuid4().hex[:16]
            with app.state.lock:
                if has_active_job():
                    raise HTTPException(status_code=409, detail="請等目前工作完成後再切換模型")
                saved = save_bundle(model_id, bundle, [folder])
                remember_anomaly_model(model_id, bundle)
                app.state.current_anomaly_model_id = model_id
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise HTTPException(status_code=422, detail="舊版模型檔不完整、損毀或不相容") from exc
        return {"model": _view(model_id, bundle, source="loaded", saved_at=saved["saved_at"])}

    def coverage_points(records: list[dict], coordinates: np.ndarray) -> list[dict]:
        return [
            {
                **record,
                "index": int(record.get("index", index)),
                "x": float(coordinates[index, 0]),
                "y": float(coordinates[index, 1]),
                "z": float(coordinates[index, 2]) if coordinates.shape[1] > 2 else 0.0,
            }
            for index, record in enumerate(records)
        ]

    def public_coverage_run(run: dict) -> dict:
        return {
            key: value for key, value in run.items()
            if key not in {"image_paths", "explicit_class_names", "_object_crop_paths", "_source_sha256"}
        }

    def coverage_attribute_axes(
        run_id: str,
        axis_x: str,
        axis_y: str,
        bins: int,
    ) -> tuple[dict, np.ndarray, list[int], list[str], list[int], list[str]]:
        with app.state.lock:
            run = app.state.coverage_runs.get(run_id)
            vectors = app.state.coverage_embeddings.get(run_id)
            if run is None or vectors is None:
                raise HTTPException(status_code=404, detail="Coverage run not found")
            if run.get("unit") != "image":
                raise HTTPException(status_code=409, detail="Attribute completeness requires image-level coverage")
            records = run["records"]
            paths: list[Path] = run["image_paths"]
            stats = app.state.coverage_image_stats.get(run_id)
        if len(records) != len(paths) or len(records) != len(vectors):
            raise HTTPException(status_code=409, detail="Coverage run records are inconsistent")

        needs_stats = axis_x not in {"label", "split"} or axis_y not in {"label", "split"}
        if needs_stats and stats is None:
            computed = []
            for path in paths:
                try:
                    computed.append(image_stats(Path(path)))
                except (OSError, Image.DecompressionBombError):
                    computed.append({axis: 0.0 for axis in ("brightness", "contrast", "sharpness", "aspect")})
            with app.state.lock:
                if app.state.coverage_runs.get(run_id) is not run:
                    raise HTTPException(status_code=404, detail="Coverage run expired")
                stats = app.state.coverage_image_stats.setdefault(run_id, computed)

        def bucket_axis(axis: str) -> tuple[list[int], list[str]]:
            if axis in {"label", "split"}:
                return categorical_buckets([str(record.get(axis, "")) for record in records])
            assert stats is not None
            return bucketize(
                [float(row.get(axis, 0.0)) for row in stats],
                bins,
                method="quantile",
            )

        bucket_x, labels_x = bucket_axis(axis_x)
        bucket_y, labels_y = bucket_axis(axis_y)
        return run, vectors, bucket_x, labels_x, bucket_y, labels_y

    def execute_coverage(job: _CoverageJob) -> None:
        try:
            with app.state.lock:
                job.state, job.phase, job.message = "running", "discovery", "Scanning image folders"
            if job.request.model_id not in set(catalog()):
                raise VisualizationInputError("MODEL_UNAVAILABLE", "The selected model is not installed.")

            def update_progress(unit: str, done: int, total: int) -> None:
                with app.state.lock:
                    job.phase = "embedding"
                    job.done = done
                    job.total = total
                    job.message = f"Extracting {unit} embeddings ({done}/{total})"

            def embed_coverage(unit: str) -> dict:
                return run_image_visualization(
                    job.request.folders,
                    model_names=[job.request.model_id],
                    methods=["pca"],
                    mode="detector" if unit == "object" else "classifier",
                    unit=unit,
                    class_names=job.request.class_names,
                    prefer_class_names=bool(job.request.class_names),
                    coverage_discovery=True,
                    snapshot_object_crops=unit == "object",
                    object_policy=(job.request.object_policy.model_dump() if job.request.object_policy is not None else None),
                    model_loader=loader,
                    object_model_loader=object_loader,
                    include_raw_embeddings=True,
                    progress=lambda done, total: update_progress(unit, done, total),
                    cancelled=job.cancel_event.is_set,
                )

            has_detection_annotations = coverage_has_annotations(job.request.folders)
            object_unit_available = has_detection_annotations
            unit = job.request.unit
            fallback_warnings: list[str] = []
            if unit == "auto":
                unit = "object" if has_detection_annotations else "image"
            unit_results: dict[str, dict] = {}
            if unit == "object":
                # Streamlit always keeps the image-level embedding run in session state,
                # then lazily builds object embeddings when object coverage is shown.
                # Keep both successful units under this analysis so switching between
                # the attribute grid and object map does not repeat the image analysis.
                unit_results["image"] = embed_coverage("image")
                try:
                    unit_results["object"] = embed_coverage("object")
                except VisualizationInputError as exc:
                    if exc.code not in {"NO_OBJECTS", "INVALID_DETECTOR_DATASET"}:
                        raise
                    unit = "image"
                    object_unit_available = False
                    fallback_warnings.append("找不到可用的偵測框。已切回整張影像。")
            else:
                unit_results["image"] = embed_coverage("image")
            if job.cancel_event.is_set():
                raise JobCancelled()

            image_result = unit_results["image"]
            if has_detection_annotations:
                from collections import Counter
                from react_visualize import _detector_class_names

                roots = [Path(folder) for folder in job.request.folders]
                detector_records, _ = discover_detector_images(roots)
                class_sources: list[Path] = []
                try:
                    summary_class_names = list(job.request.class_names) or _detector_class_names(
                        roots, job.request.class_names, coverage_discovery=True, class_sources=class_sources,
                    )
                except VisualizationInputError:
                    summary_class_names = list(job.request.class_names)
                label_paths = {
                    Path(row["path"]).resolve(): row.get("label_path")
                    for row in detector_records
                }
                summary_objects = discover_yolo_objects(
                    [Path(path) for path in image_result["image_paths"]],
                    summary_class_names,
                    label_for=lambda path: label_paths.get(Path(path).resolve()),
                )
                object_counts = Counter(str(row.get("label") or "unknown") for row in summary_objects)
                summary_labels = list(summary_class_names) if summary_class_names else sorted(object_counts)
                summary_rows = [{"label": label, "count": int(object_counts.get(label, 0))} for label in summary_labels]
                observed = [row["count"] for row in summary_rows if row["count"] > 0]
                dataset_summary = {
                    "kind": "detection",
                    "image_count": len(image_result["records"]),
                    "object_count": len(summary_objects),
                    "class_count": len(summary_labels),
                    "class_source": ("手動指定" if job.request.class_names else
                                     "、".join(dict.fromkeys(f"{path.parent.name}/{path.name}" for path in class_sources))
                                     or "未找到 classes.txt 或 data.yaml"),
                    "classes": summary_rows,
                    "missing_classes": [row["label"] for row in summary_rows if row["count"] == 0],
                    "imbalance_ratio": (float(max(observed) / min(observed)) if observed else None),
                }
            else:
                from collections import Counter

                image_counts = Counter(str(record.get("label") or "未分類") for record in image_result["records"])
                dataset_summary = {
                    "kind": "classification",
                    "image_count": len(image_result["records"]),
                    "object_count": None,
                    "class_count": len(image_counts),
                    "classes": [{"label": label, "count": int(count)} for label, count in sorted(image_counts.items())],
                    "missing_classes": [],
                    "imbalance_ratio": None,
                }

            run_ids = {name: uuid.uuid4().hex for name in unit_results}
            available_units = ["image", "object"] if object_unit_available else ["image"]
            runs: dict[str, tuple[dict, np.ndarray]] = {}
            for run_unit, result in unit_results.items():
                vectors = result.pop("_raw_embeddings", {}).get(job.request.model_id)
                if vectors is None or len(vectors) != len(result["records"]):
                    raise VisualizationInputError("INVALID_EMBEDDINGS", "The coverage embeddings are unavailable.")
                records = result["records"]
                k = min(job.request.k, max(1, len(vectors) - 1))
                if run_unit == unit:
                    labels = [str(record.get("label", "")) for record in records]
                    coordinates, used_method, projection_warnings = coverage_projection(
                        vectors,
                        labels,
                        job.request.method,
                        job.request.dimension,
                    )
                    scores = coverage_sparsity(vectors, k)
                    threshold, sparse_count = sparse_threshold(scores)
                    points = coverage_points(records, coordinates)
                else:
                    # The alternate image run is kept for the attribute view. Its
                    # projection and sparsity are built only if the user switches back
                    # to the embedding map, as Streamlit does when that view is opened.
                    used_method = job.request.method
                    projection_warnings = []
                    scores = []
                    threshold, sparse_count = 0.0, 0
                    points = []
                warnings = (fallback_warnings if run_unit == unit else []) + list(result.get("warnings", [])) + projection_warnings
                runs[run_unit] = ({
                    "run_id": run_ids[run_unit],
                    "unit_run_ids": run_ids,
                    "model_id": job.request.model_id,
                    "unit": run_unit,
                    "available_units": available_units,
                    "object_policy": result.get("object_policy"),
                    "class_names": result.get("class_names", []),
                    "dataset_summary": dataset_summary,
                    "explicit_class_names": job.request.class_names,
                    "method": used_method,
                    "requested_method": job.request.method,
                    "dimension": job.request.dimension,
                    "records": records,
                    "image_paths": result["image_paths"],
                    "_object_crop_paths": result.get("_object_crop_paths"),
                    "_source_sha256": result.get("_source_sha256", []),
                    "points": points,
                    "embedding_shape": result["embedding_shape"],
                    "k": k,
                    "sparsity": np.asarray(scores, dtype=float).tolist(),
                    "sparse_threshold": threshold,
                    "sparse_count": sparse_count,
                    "sparse_percentile": COVERAGE_SPARSE_PERCENTILE,
                    "warnings": warnings,
                }, np.asarray(vectors, dtype=np.float32))
            with app.state.lock:
                while len(app.state.coverage_runs) + len(runs) > 4:
                    stale_run_id = next(iter(app.state.coverage_runs))
                    app.state.coverage_runs.pop(stale_run_id, None)
                    app.state.coverage_embeddings.pop(stale_run_id, None)
                    app.state.coverage_sparsity.pop(stale_run_id, None)
                    app.state.coverage_image_stats.pop(stale_run_id, None)
                    app.state.coverage_completeness_candidates.pop(stale_run_id, None)
                    app.state.coverage_candidates.pop(stale_run_id, None)
                for run_unit, (run, vectors) in runs.items():
                    run_id = run["run_id"]
                    app.state.coverage_runs[run_id] = run
                    app.state.coverage_embeddings[run_id] = vectors
                    if run["sparsity"] and len(run["sparsity"]) == len(run.get("records", [])):
                        app.state.coverage_sparsity[run_id] = {run["k"]: run["sparsity"]}
                    else:
                        app.state.coverage_sparsity[run_id] = {}
                job.run_id = run_ids[unit]
                job.state, job.phase = "completed", "completed"
                job.done = job.total = len(runs[unit][0]["records"])
                job.message = "Completed"
        except JobCancelled:
            with app.state.lock:
                job.state, job.phase, job.message = "cancelled", "cancelled", "Cancelled"
        except VisualizationInputError as exc:
            with app.state.lock:
                job.state, job.phase, job.message = "failed", "failed", exc.code
                job.error = {"code": exc.code, "message": str(exc), "request_id": job.job_id}
        except FileNotFoundError:
            with app.state.lock:
                job.state, job.phase, job.message = "failed", "failed", "MODEL_UNAVAILABLE"
                job.error = {
                    "code": "MODEL_UNAVAILABLE",
                    "message": "The selected model weights are unavailable.",
                    "request_id": job.job_id,
                }
        except Exception:
            logger.exception("LV web coverage analysis failed (job=%s)", job.job_id)
            with app.state.lock:
                job.state, job.phase, job.message = "failed", "failed", "RUN_FAILED"
                job.error = {
                    "code": "RUN_FAILED",
                    "message": "The coverage analysis failed. Check the local worker log and retry.",
                    "request_id": job.job_id,
                }

    @app.post("/api/v1/coverage/jobs", status_code=202)
    def create_coverage_job(request: CreateCoverageJob) -> dict:
        resolved_folders = _resolve_request_folders(request)
        request = request.model_copy(update={
            "folders": resolved_folders,
            "folder_grant_ids": [],
        })
        return start_coverage_job(request)

    @app.post("/api/v1/coverage/demo/jobs", status_code=202)
    def create_coverage_demo_job(request: CreateCoverageDemoJob) -> dict:
        from sample_data import ensure_classifier_sample

        sample_root = Path(os.environ.get("LV_CACHE_DIR") or (Path(tempfile.gettempdir()) / "visuallatent")) / "_samples"
        demo = Path(__file__).resolve().parent.parent / "demo" / "imagenette" / "train"
        with app.state.lock:
            if not demo.is_dir():
                demo = ensure_classifier_sample(sample_root / "classify")
        return start_coverage_job(CreateCoverageJob(folders=[str(demo)], **request.model_dump()))

    def start_coverage_job(request: CreateCoverageJob) -> dict:
        job_id = uuid.uuid4().hex
        job = _CoverageJob(job_id=job_id, request=request)
        with app.state.lock:
            if has_active_job():
                raise HTTPException(status_code=409, detail={
                    "code": "JOB_ALREADY_RUNNING",
                    "message": "Wait for the active analysis to finish before starting another.",
                    "request_id": job_id,
                })
            app.state.coverage_jobs[job_id] = job
        threading.Thread(
            target=execute_coverage,
            args=(job,),
            daemon=True,
            name=f"lv-coverage-{job_id[:8]}",
        ).start()
        return {"job_id": job_id, "state": job.state}

    @app.get("/api/v1/coverage/jobs/{job_id}")
    def get_coverage_job(job_id: str) -> dict:
        with app.state.lock:
            job = app.state.coverage_jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Coverage job not found")
            return _job_view(job)

    @app.delete("/api/v1/coverage/jobs/{job_id}", status_code=202)
    def cancel_coverage_job(job_id: str) -> dict:
        with app.state.lock:
            job = app.state.coverage_jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Coverage job not found")
            if job.state in {"queued", "running"}:
                job.state, job.phase, job.message = "cancelling", "cancelling", "Cancellation requested"
                job.cancel_event.set()
            return {"job_id": job.job_id, "state": job.state}

    def execute_coverage_candidate_job(job: _CoverageCandidateJob) -> None:
        try:
            with app.state.lock:
                run = app.state.coverage_runs.get(job.run_id)
            if run is None:
                raise VisualizationInputError("RUN_NOT_FOUND", "The coverage run is no longer available.")
            if run["model_id"] not in set(catalog()):
                raise VisualizationInputError("MODEL_UNAVAILABLE", "The coverage model is no longer installed.")

            records: list[dict] = []
            image_paths: list[Path] = []
            crop_paths: list[Path] = []
            embedding_batches: list[np.ndarray] = []
            class_names_by_index: list[list[str]] = []
            image_hashes: list[str] = []
            folder_indices: list[int] = []
            warnings: list[str] = []
            mode = "detector" if run["unit"] == "object" else "classifier"
            explicit_names = job.request.class_names or run.get("explicit_class_names", [])
            fallback_names = explicit_names or run.get("class_names", [])
            candidate_recursive = None
            if mode == "classifier":
                from visualize_embeddings import discover_images_classifier
                candidate_recursive = not bool(discover_images_classifier([Path(folder) for folder in job.request.folders]))
            seen_images: set[Path] = set()
            for folder_index, folder_value in enumerate(job.request.folders):
                if job.cancel_event.is_set():
                    raise JobCancelled()
                base_done = job.done

                def update_candidate_progress(done: int, total: int) -> None:
                    with app.state.lock:
                        job.phase = "embedding"
                        job.done = base_done + done
                        job.total = base_done + total
                        job.message = f"Embedding candidate folder ({job.done}/{job.total})"

                try:
                    result = run_image_visualization(
                        [folder_value],
                        model_names=[run["model_id"]],
                        methods=["pca"],
                        mode=mode,
                        unit=run["unit"],
                        class_names=fallback_names,
                        prefer_class_names=bool(explicit_names),
                        coverage_discovery=True,
                        coverage_candidate_discovery=True,
                        coverage_candidate_recursive=candidate_recursive,
                        snapshot_object_crops=run["unit"] == "object",
                        object_policy=run.get("object_policy"),
                        model_loader=loader,
                        object_model_loader=object_loader,
                        include_raw_embeddings=True,
                        progress=update_candidate_progress,
                        cancelled=job.cancel_event.is_set,
                    )
                except VisualizationInputError as exc:
                    if exc.code in {"NO_IMAGES", "NO_OBJECTS", "INVALID_DETECTOR_DATASET"}:
                        warnings.append(f"{Path(folder_value).name}: {exc}")
                        continue
                    raise
                vectors = result.pop("_raw_embeddings", {}).get(run["model_id"])
                if vectors is None or len(vectors) != len(result["records"]):
                    raise VisualizationInputError(
                        "INVALID_EMBEDDINGS", "Candidate embeddings could not be aligned to their records.",
                    )
                hashes = result["_source_sha256"]
                if len(hashes) != len(result["records"]):
                    raise VisualizationInputError("INVALID_EMBEDDINGS", "Candidate source identities could not be aligned.")
                if mode == "classifier":
                    keep = []
                    for index, path in enumerate(result["image_paths"]):
                        resolved = Path(path).resolve()
                        if resolved not in seen_images:
                            seen_images.add(resolved)
                            keep.append(index)
                    if not keep:
                        continue
                    result["records"] = [result["records"][index] for index in keep]
                    result["image_paths"] = [result["image_paths"][index] for index in keep]
                    hashes = [hashes[index] for index in keep]
                    vectors = np.asarray(vectors)[keep]
                offset = len(records)
                records.extend({**record, "index": offset + index}
                               for index, record in enumerate(result["records"])
                )
                image_paths.extend(Path(path) for path in result["image_paths"])
                crop_paths.extend(result.get("_object_crop_paths", []))
                class_names_by_index.extend([result.get("class_names", [])] * len(result["records"]))
                image_hashes.extend(hashes)
                folder_indices.extend([folder_index] * len(result["records"]))
                embedding_batches.append(np.asarray(vectors, dtype=np.float32))
                warnings.extend(result.get("warnings", []))

            if not records or not embedding_batches:
                detail = "No readable candidate images were found in the selected folders."
                if warnings:
                    detail = "No candidate records were found. " + " ".join(warnings)
                raise VisualizationInputError("NO_CANDIDATES", detail)
            vectors = np.vstack(embedding_batches).astype(np.float32, copy=False)
            if vectors.ndim != 2 or vectors.shape[0] != len(records) or not np.isfinite(vectors).all():
                raise VisualizationInputError("INVALID_EMBEDDINGS", "Candidate embeddings are invalid.")
            candidate_set = {
                "run_id": job.run_id,
                "unit": run["unit"],
                "model_id": run["model_id"],
                "records": records,
                "image_paths": image_paths,
                "_object_crop_paths": crop_paths if run["unit"] == "object" else None,
                "class_names_by_index": class_names_by_index,
                "image_hashes": image_hashes,
                "folder_indices": folder_indices,
                "folders": [str(Path(folder).expanduser().resolve()) for folder in job.request.folders],
                "folder_grant_ids": list(job.request.folder_grant_ids),
                "worklist_views": {},
                "embeddings": vectors,
                "embedding_shape": [int(vectors.shape[0]), int(vectors.shape[1])],
                "warnings": warnings,
            }
            with app.state.lock:
                if app.state.coverage_runs.get(job.run_id) is None:
                    raise VisualizationInputError("RUN_NOT_FOUND", "The coverage run is no longer available.")
                app.state.coverage_candidates[job.run_id] = candidate_set
                job.state, job.phase, job.message = "completed", "completed", "Completed"
                job.done = job.total = len(records)
        except JobCancelled:
            with app.state.lock:
                job.state, job.phase, job.message = "cancelled", "cancelled", "Cancelled"
        except VisualizationInputError as exc:
            with app.state.lock:
                job.state, job.phase, job.message = "failed", "failed", exc.code
                job.error = {"code": exc.code, "message": str(exc), "request_id": job.job_id}
        except FileNotFoundError:
            with app.state.lock:
                job.state, job.phase, job.message = "failed", "failed", "MODEL_UNAVAILABLE"
                job.error = {
                    "code": "MODEL_UNAVAILABLE",
                    "message": "The selected model weights are unavailable.",
                    "request_id": job.job_id,
                }
        except Exception:
            logger.exception("LV web coverage candidate analysis failed (job=%s)", job.job_id)
            with app.state.lock:
                job.state, job.phase, job.message = "failed", "failed", "RUN_FAILED"
                job.error = {
                    "code": "RUN_FAILED",
                    "message": "Candidate analysis failed. Check the local worker log and retry.",
                    "request_id": job.job_id,
                }

    @app.post("/api/v1/coverage/runs/{run_id}/candidates/jobs", status_code=202)
    def create_coverage_candidate_job(run_id: str, request: CreateCoverageCandidateJob) -> dict:
        resolved_folders = _resolve_request_folders(request)
        request = request.model_copy(update={"folders": resolved_folders})
        job_id = uuid.uuid4().hex
        with app.state.lock:
            if app.state.coverage_runs.get(run_id) is None:
                raise HTTPException(status_code=404, detail="Coverage run not found")
            if has_active_job():
                raise HTTPException(status_code=409, detail={
                    "code": "JOB_ALREADY_RUNNING",
                    "message": "Wait for the active analysis to finish before adding candidates.",
                    "request_id": job_id,
                })
            job = _CoverageCandidateJob(job_id=job_id, run_id=run_id, request=request)
            app.state.coverage_candidate_jobs[job_id] = job
        threading.Thread(
            target=execute_coverage_candidate_job,
            args=(job,),
            daemon=True,
            name=f"lv-coverage-candidates-{job_id[:8]}",
        ).start()
        return {"job_id": job_id, "state": job.state}

    @app.get("/api/v1/coverage/candidate-jobs/{job_id}")
    def get_coverage_candidate_job(job_id: str) -> dict:
        with app.state.lock:
            job = app.state.coverage_candidate_jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Coverage candidate job not found")
            result = _job_view(job)
            result["run_id"] = job.run_id
            return result

    @app.delete("/api/v1/coverage/candidate-jobs/{job_id}", status_code=202)
    def cancel_coverage_candidate_job(job_id: str) -> dict:
        with app.state.lock:
            job = app.state.coverage_candidate_jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Coverage candidate job not found")
            if job.state in {"queued", "running"}:
                job.state, job.phase, job.message = "cancelling", "cancelling", "Cancellation requested"
                job.cancel_event.set()
            return {"job_id": job.job_id, "state": job.state}

    @app.get("/api/v1/coverage/runs/{run_id}")
    def get_coverage_run(run_id: str) -> dict:
        with app.state.lock:
            run = app.state.coverage_runs.get(run_id)
            if run is None:
                raise HTTPException(status_code=404, detail="Coverage run not found")
            return public_coverage_run(run)

    @app.post("/api/v1/coverage/runs/{run_id}/projections")
    def update_coverage_projection(run_id: str, request: CoverageProjectionRequest) -> dict:
        with app.state.lock:
            run = app.state.coverage_runs.get(run_id)
            vectors = app.state.coverage_embeddings.get(run_id)
            if run is None or vectors is None:
                raise HTTPException(status_code=404, detail="Coverage run not found")
            labels = [str(record.get("label", "")) for record in run["records"]]
            records = run["records"]
        try:
            coordinates, used_method, warnings = coverage_projection(
                vectors, labels, request.method, request.dimension,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        with app.state.lock:
            current = app.state.coverage_runs.get(run_id)
            if current is None:
                raise HTTPException(status_code=404, detail="Coverage run not found")
            current["method"] = used_method
            current["requested_method"] = request.method
            current["dimension"] = request.dimension
            current["points"] = coverage_points(records, coordinates)
            current["warnings"] = warnings
            return {
                "method": used_method,
                "requested_method": request.method,
                "dimension": request.dimension,
                "points": current["points"],
                "warnings": warnings,
            }

    @app.post("/api/v1/coverage/runs/{run_id}/sparsity")
    def update_coverage_sparsity(run_id: str, request: CoverageSparsityRequest) -> dict:
        with app.state.lock:
            run = app.state.coverage_runs.get(run_id)
            vectors = app.state.coverage_embeddings.get(run_id)
            if run is None or vectors is None:
                raise HTTPException(status_code=404, detail="Coverage run not found")
            cache = app.state.coverage_sparsity.setdefault(run_id, {})
            k = min(request.k, max(1, len(vectors) - 1))
            scores = cache.get(k)
            if scores is not None and len(scores) != len(vectors):
                scores = None
        if scores is None:
            try:
                scores = coverage_sparsity(vectors, k)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            scores = np.asarray(scores, dtype=float).tolist()
            with app.state.lock:
                app.state.coverage_sparsity.setdefault(run_id, {})[k] = scores
        threshold, sparse_count = sparse_threshold(np.asarray(scores, dtype=float))
        with app.state.lock:
            current = app.state.coverage_runs.get(run_id)
            if current is None:
                raise HTTPException(status_code=404, detail="Coverage run not found")
            current.update({
                "k": k,
                "sparsity": scores,
                "sparse_threshold": threshold,
                "sparse_count": sparse_count,
            })
        return {
            "k": k,
            "scores": scores,
            "threshold": threshold,
            "sparse_count": sparse_count,
            "sparse_percentile": COVERAGE_SPARSE_PERCENTILE,
        }

    @app.post("/api/v1/coverage/runs/{run_id}/completeness")
    def get_coverage_completeness(run_id: str, request: CoverageCompletenessRequest) -> dict:
        run, vectors, bucket_x, labels_x, bucket_y, labels_y = coverage_attribute_axes(
            run_id, request.axis_x, request.axis_y, request.bins,
        )
        records = run["records"]

        freq_classes: dict[tuple[int, int], str] = {}
        for item in request.frequencies:
            key = (item.x, item.y)
            if item.x >= len(labels_x) or item.y >= len(labels_y):
                raise HTTPException(status_code=422, detail="A frequency prior refers to a cell outside this grid")
            if key in freq_classes:
                raise HTTPException(status_code=422, detail="A grid cell can have only one frequency prior")
            freq_classes[key] = item.frequency

        result = build_completeness(
            records,
            vectors,
            bucket_x,
            bucket_y,
            labels_x,
            labels_y,
            t_abs=request.t_abs,
            d_star=request.d_star,
            freq_classes=freq_classes or None,
        )

        def public_cell(cell: dict) -> dict:
            return {
                "x": int(cell["x"]),
                "y": int(cell["y"]),
                "x_label": str(cell["x_label"]),
                "y_label": str(cell["y_label"]),
                "n": int(cell["n"]),
                "d": float(cell["d"]),
                "t": float(cell["t"]),
                "state": str(cell["state"]),
                "sample_indices": [int(index) for index in cell["indices"][:30]],
            }

        public_cells = [public_cell(cell) for cell in result["cells"]]
        top_gaps = [
            {**public_cell(gap), "shortfall": float(gap["shortfall"])}
            for gap in result["health"]["top_gaps"]
        ]
        health = {**result["health"], "top_gaps": top_gaps}
        with app.state.lock:
            if app.state.coverage_runs.get(run_id) is not run:
                raise HTTPException(status_code=404, detail="Coverage run expired")
        return {
            "run_id": run_id,
            "axis_x": request.axis_x,
            "axis_y": request.axis_y,
            "labels_x": labels_x,
            "labels_y": labels_y,
            "bins": request.bins,
            "t_abs": request.t_abs,
            "d_star": request.d_star,
            "calibrated": result["calibrated"],
            "frequency_classes": [
                {"x": x, "y": y, "frequency": frequency}
                for (x, y), frequency in sorted(freq_classes.items())
            ],
            "cells": public_cells,
            "health": health,
        }

    @app.post("/api/v1/coverage/runs/{run_id}/completeness/candidates")
    def mine_coverage_completeness_candidates(
        run_id: str,
        request: CoverageCompletenessCandidateRequest,
    ) -> dict:
        resolved_folders = _resolve_request_folders(request)
        request = request.model_copy(update={
            "folders": resolved_folders,
            "folder_grant_ids": [],
        })
        run, vectors, bucket_x, labels_x, bucket_y, labels_y = coverage_attribute_axes(
            run_id, request.axis_x, request.axis_y, request.bins,
        )
        if request.x >= len(labels_x) or request.y >= len(labels_y):
            raise HTTPException(status_code=422, detail="The selected cell is outside this grid")
        completeness = build_completeness(
            run["records"], vectors, bucket_x, bucket_y, labels_x, labels_y,
            t_abs=1,
        )
        cell = next(
            cell for cell in completeness["cells"]
            if (cell["x"], cell["y"]) == (request.x, request.y)
        )
        query = cell_centroid(vectors, cell["indices"])
        if query is None:
            # For an empty cell, use the full X-axis marginal as its query seed.
            # With the default label axis this matches the legacy class fallback.
            if request.axis_x == "label":
                fallback_indices = [
                    index for index, record in enumerate(run["records"])
                    if str(record.get("label", "")) == cell["x_label"]
                ]
            else:
                fallback_indices = [
                    index for index, bucket in enumerate(bucket_x)
                    if bucket == request.x
                ]
            query = cell_centroid(vectors, fallback_indices)
        if query is None:
            raise HTTPException(status_code=422, detail="This cell has no sample or class-marginal query vector")
        try:
            candidate_run = run_image_visualization(
                request.folders,
                model_name=run["model_id"],
                methods=["pca"],
                mode="classifier",
                unit="image",
                coverage_candidate_discovery=True,
                model_loader=loader,
                include_raw_embeddings=True,
            )
        except VisualizationInputError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        candidate_vectors = candidate_run["_raw_embeddings"][run["model_id"]]
        candidate_indices, distances = mine_candidates(candidate_vectors, query, k=12)
        pool_indices = [int(index) for index in candidate_indices]
        items = [
            {
                "index": index,
                "filename": str(candidate_run["records"][index]["filename"]),
                "split": str(candidate_run["records"][index]["split"]),
                "label": str(candidate_run["records"][index]["label"]),
                "distance": float(distance),
            }
            for index, distance in zip(pool_indices, distances)
        ]
        with app.state.lock:
            if app.state.coverage_runs.get(run_id) is not run:
                raise HTTPException(status_code=404, detail="Coverage run expired")
            candidates_by_query = app.state.coverage_completeness_candidates.setdefault(run_id, {})
            candidates_by_query[request.query_id] = {
                "cell": (request.x, request.y),
                "items": items,
                "records": candidate_run["records"],
                "image_paths": candidate_run["image_paths"],
            }
            while len(candidates_by_query) > 16:
                candidates_by_query.pop(next(iter(candidates_by_query)))
        return {
            "run_id": run_id,
            "query_id": request.query_id,
            "cell": {"x": request.x, "y": request.y},
            "items": items,
            "total": len(items),
        }

    @app.get("/api/v1/coverage/runs/{run_id}/completeness/candidates/{query_id}/{index}/thumbnail")
    def get_coverage_completeness_candidate_thumbnail(run_id: str, query_id: str, index: int) -> Response:
        with app.state.lock:
            candidate_set = app.state.coverage_completeness_candidates.get(run_id, {}).get(query_id)
            if candidate_set is None:
                raise HTTPException(status_code=404, detail="Cell candidates not found")
            items = candidate_set["items"]
            if not any(int(item["index"]) == index for item in items):
                raise HTTPException(status_code=404, detail="Candidate image not found")
            path = candidate_set["image_paths"][index]
        thumbnail = safe_open_image(path)
        if thumbnail is None:
            raise HTTPException(status_code=404, detail="Candidate image is no longer available")
        thumbnail.thumbnail((256, 256))
        output = BytesIO()
        thumbnail.save(output, format="JPEG", quality=84, optimize=True)
        return Response(
            content=output.getvalue(),
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/v1/coverage/runs/{run_id}/completeness/candidates/{query_id}.csv")
    def export_coverage_completeness_candidates(run_id: str, query_id: str) -> Response:
        with app.state.lock:
            candidate_set = app.state.coverage_completeness_candidates.get(run_id, {}).get(query_id)
            if candidate_set is None:
                raise HTTPException(status_code=404, detail="Cell candidates not found")
            paths: list[Path] = candidate_set["image_paths"]
            rows = [
                [str(paths[int(item["index"])]), f"{float(item['distance']):.6f}"]
                for item in candidate_set["items"]
            ]
        buffer = StringIO(newline="")
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(["path", "distance"])
        writer.writerows(rows)
        return Response(
            content=buffer.getvalue().encode("utf-8-sig"),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="cell_candidates.csv"'},
        )

    def coverage_object_matches(record: dict, request: CoverageObjectViewRequest | CoverageCandidateViewRequest) -> bool:
        short_px = int(record.get("short_px", 0) or 0)
        score = record.get("score")
        return short_px >= request.min_short_px and (
            score is None or request.confidence_min <= float(score) <= request.confidence_max
        )

    @app.post("/api/v1/coverage/runs/{run_id}/root-causes")
    def get_coverage_root_causes(run_id: str, request: CoverageRootCauseRequest) -> dict:
        if request.confidence_min > request.confidence_max:
            raise HTTPException(status_code=422, detail="最低信心不得高於最高信心。")
        with app.state.lock:
            run = app.state.coverage_runs.get(run_id)
            vectors = app.state.coverage_embeddings.get(run_id)
            if run is None or vectors is None:
                raise HTTPException(status_code=404, detail="找不到覆蓋分析。請重新執行。")
        indices = [index for index, record in enumerate(run["records"])
                   if run["unit"] != "object" or (coverage_object_matches(record, request) and (
                       request.class_label is None or record.get("label") == request.class_label))]
        return coverage_root_causes(
            vectors[indices], [run["records"][index] for index in indices],
            [run["image_paths"][index] for index in indices], k=request.k, s1_consistency=request.s1_consistency,
        )

    @app.post("/api/v1/coverage/runs/{run_id}/object-view")
    def get_coverage_object_view(run_id: str, request: CoverageObjectViewRequest) -> dict:
        if request.confidence_min > request.confidence_max:
            raise HTTPException(status_code=422, detail="Minimum confidence must not exceed maximum confidence")
        with app.state.lock:
            run = app.state.coverage_runs.get(run_id)
            vectors = app.state.coverage_embeddings.get(run_id)
            if run is None or vectors is None:
                raise HTTPException(status_code=404, detail="Coverage run not found")
            if run.get("unit") != "object":
                raise HTTPException(status_code=409, detail="Object filters require object-level coverage")
            records = run["records"]
            vectors = np.asarray(vectors)

        kept = [index for index, record in enumerate(records) if coverage_object_matches(record, request)]

        labels_after_object_filters = [str(records[index].get("label", "")) for index in kept]
        class_summary = []
        for label in sorted(set(labels_after_object_filters)):
            class_indices = [index for index in kept if str(records[index].get("label", "")) == label]
            class_vectors = vectors[class_indices]
            if len(class_indices) >= 2:
                class_scores = coverage_sparsity(class_vectors, min(request.k, len(class_indices) - 1))
                _, sparse_count = sparse_threshold(class_scores)
                max_sparsity = float(np.max(class_scores))
            else:
                sparse_count = 0
                max_sparsity = 0.0
            class_summary.append({
                "label": label,
                "count": len(class_indices),
                "analyzable": len(class_indices) >= 4,
                "sparse_count": sparse_count,
                "max_sparsity": max_sparsity,
            })
        class_summary.sort(key=lambda row: (row["count"], -row["max_sparsity"], row["label"]))

        selected_indices = [
            index for index in kept
            if request.class_label is None
            or str(records[index].get("label", "")) == request.class_label
        ]
        selected_records = [records[index] for index in selected_indices]
        selected_vectors = vectors[selected_indices]
        selected_labels = [str(record.get("label", "")) for record in selected_records]
        warnings: list[str] = []
        if selected_records:
            try:
                coordinates, used_method, projection_warnings = coverage_projection(
                    selected_vectors,
                    selected_labels,
                    request.method,
                    request.dimension,
                )
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            warnings.extend(projection_warnings)
        else:
            coordinates = np.zeros((0, request.dimension), dtype=np.float64)
            used_method = request.method
            warnings.append("No objects match the current class and filters.")

        k = min(request.k, max(1, len(selected_vectors) - 1))
        scores = coverage_sparsity(selected_vectors, k)
        threshold, sparse_count = sparse_threshold(scores)
        block_summaries: list[dict] = []
        if request.class_label is not None and len(selected_vectors) >= 2:
            if len(selected_vectors) < 4:
                warnings.append(
                    f"{request.class_label} has only {len(selected_vectors)} objects; block coverage may be unstable."
                )
            points = coverage_points(selected_records, coordinates)
            labels_by_block = coverage_object_blocks(selected_vectors, request.block_k)
            for point, block_id in zip(points, labels_by_block):
                point["block_id"] = int(block_id)
            for block_id in sorted(set(labels_by_block.tolist())):
                members = np.flatnonzero(labels_by_block == block_id)
                block_summaries.append({
                    "block_id": int(block_id),
                    "count": int(len(members)),
                    "mean_sparsity": float(np.mean(np.asarray(scores)[members])),
                })
        else:
            points = coverage_points(selected_records, coordinates)
            if request.class_label is not None and len(selected_vectors) < 2:
                warnings.append(
                    f"{request.class_label} has fewer than two objects; block analysis is unavailable."
                )

        return {
            "class_label": request.class_label,
            "method": used_method,
            "requested_method": request.method,
            "dimension": request.dimension,
            "records": selected_records,
            "points": points,
            "k": k,
            "sparsity": np.asarray(scores, dtype=float).tolist(),
            "sparse_threshold": threshold,
            "sparse_count": sparse_count,
            "sparse_percentile": COVERAGE_SPARSE_PERCENTILE,
            "class_summary": class_summary,
            "block_k": min(request.block_k, len(selected_vectors)) if len(selected_vectors) >= 2 else 0,
            "blocks": block_summaries,
            "has_confidence": any(record.get("score") is not None for record in records),
            "warnings": warnings,
        }

    @app.post("/api/v1/coverage/runs/{run_id}/candidate-view")
    def get_coverage_candidate_view(run_id: str, request: CoverageCandidateViewRequest) -> dict:
        if request.confidence_min > request.confidence_max:
            raise HTTPException(status_code=422, detail="Minimum confidence must not exceed maximum confidence")
        with app.state.lock:
            run = app.state.coverage_runs.get(run_id)
            main_vectors = app.state.coverage_embeddings.get(run_id)
            candidate_set = app.state.coverage_candidates.get(run_id)
            if run is None or main_vectors is None:
                raise HTTPException(status_code=404, detail="Coverage run not found")
            if candidate_set is None:
                raise HTTPException(status_code=409, detail="Project candidate folders before requesting a candidate view")
            main_records = run["records"]
            candidate_records = candidate_set["records"]
            main_vectors = np.asarray(main_vectors)
            candidate_vectors = np.asarray(candidate_set["embeddings"])

        object_mode = run["unit"] == "object"
        blockwise = request.block_id is not None
        if blockwise and (not object_mode or request.role != "pool" or request.class_label is None):
            raise HTTPException(status_code=422, detail="區塊補洞需要物件級分析、類別與採礦池。")

        main_indices = [
            index for index, record in enumerate(main_records)
            if (not object_mode or coverage_object_matches(record, request))
            and (request.class_label is None or str(record.get("label", "")) == request.class_label)
        ]
        candidate_indices = [
            index for index, record in enumerate(candidate_records)
            if request.class_label is None or str(record.get("label", "")) == request.class_label
        ]
        selected_main_records = [main_records[index] for index in main_indices]
        selected_candidate_records = [candidate_records[index] for index in candidate_indices]
        selected_main_vectors = main_vectors[main_indices]
        selected_candidate_vectors = candidate_vectors[candidate_indices]
        main_labels = [str(record.get("label", "")) for record in selected_main_records]
        candidate_labels = [str(record.get("label", "")) for record in selected_candidate_records]
        warnings = list(candidate_set.get("warnings", []))
        if request.class_label is not None and not selected_candidate_records:
            warnings.append(
                f"No candidate objects match {request.class_label}. Check candidate class names or choose another class."
            )
        elif not selected_candidate_records:
            warnings.append("No candidates match the current confidence and source-size filters.")
        if not selected_main_records:
            warnings.append("No main records match the current class and object filters; coverage cannot be measured.")

        bounded_k = min(request.k, max(1, len(selected_main_vectors) - 1))
        main_sparsity = coverage_sparsity(selected_main_vectors, bounded_k)
        radius = coverage_radius(selected_main_vectors)
        block_labels = None
        block_centroid = None
        if blockwise:
            if len(selected_main_vectors) < 2:
                raise HTTPException(status_code=422, detail="所選類別的物件不足，無法分塊。")
            block_labels = coverage_object_blocks(selected_main_vectors, request.block_k)
            members = selected_main_vectors[block_labels == request.block_id]
            if not len(members):
                raise HTTPException(status_code=422, detail="所選區塊已不存在，請重新選擇。")
            block_centroid = members.mean(axis=0)

        provisional_labels = nearest_labels(
            selected_candidate_vectors, selected_main_vectors, main_labels,
        )
        candidate_scores_by_local: dict[int, float] = {}
        if not len(selected_main_vectors):
            ranked_local: list[int] = []
            work_local: list[int] = []
            recall = None
            warnings.append("Candidate ranking needs at least one main record.")
        elif not len(selected_candidate_vectors):
            ranked_local = []
            work_local = []
            recall = None
            if request.role == "reference":
                warnings.append("Reference coverage is unavailable because no candidate rows remain after filtering.")
        elif block_centroid is not None:
            ranked_local, ranked_scores = mine_candidates(
                selected_candidate_vectors, block_centroid, k=24,
                max_distance=radius * 1.5 if radius else None,
            )
            candidate_scores_by_local = dict(zip(ranked_local, ranked_scores))
            work_local = ranked_local
            recall = None
            if not ranked_local:
                warnings.append("候選池沒有與所選區塊足夠接近的物件。")
        elif request.role == "pool":
            ranked_local, ranked_scores = rank_gap_fillers(
                selected_candidate_vectors, selected_main_vectors, k=bounded_k,
            )
            candidate_scores_by_local = {
                index: float(score) for index, score in zip(ranked_local, ranked_scores)
            }
            work_local = ranked_local
            recall = None
        else:
            uncovered_local, recall, distances = reference_coverage(
                selected_main_vectors, selected_candidate_vectors, radius,
            )
            candidate_scores_by_local = {
                index: float(distances[index]) for index in range(len(distances))
            }
            work_local = uncovered_local
            ranked_local = uncovered_local

        combined_vectors = np.vstack([selected_main_vectors, selected_candidate_vectors])
        combined_labels = main_labels + provisional_labels
        if len(combined_vectors):
            try:
                if blockwise:
                    coordinates, used_method, projection_warnings = coverage_block_projection(
                        selected_main_vectors, selected_candidate_vectors, request.method, request.dimension,
                    )
                else:
                    coordinates, used_method, projection_warnings = coverage_projection(
                        combined_vectors, combined_labels, request.method, request.dimension,
                    )
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            warnings.extend(projection_warnings)
            main_coordinates = coordinates[:len(selected_main_vectors)]
            candidate_coordinates = coordinates[len(selected_main_vectors):]
        else:
            used_method = request.method
            main_coordinates = np.zeros((0, request.dimension), dtype=np.float64)
            candidate_coordinates = np.zeros((0, request.dimension), dtype=np.float64)
        main_points = coverage_points(selected_main_records, main_coordinates)
        if block_labels is not None:
            for point, label in zip(main_points, block_labels):
                point["block_id"] = int(label)
        candidate_points = []
        score_by_global_index: dict[int, float] = {}
        work_indices = []
        work_scores: dict[int, float] = {}
        for local_index in ranked_local:
            global_index = candidate_indices[local_index]
            score = candidate_scores_by_local.get(local_index, 0.0)
            score_by_global_index[global_index] = score
        for local_index in work_local:
            global_index = candidate_indices[local_index]
            work_indices.append(global_index)
            work_scores[global_index] = candidate_scores_by_local.get(local_index, 0.0)
        for local_index, record in enumerate(selected_candidate_records):
            candidate_points.append({
                **record,
                "index": int(record.get("index", candidate_indices[local_index])),
                "x": float(candidate_coordinates[local_index, 0]),
                "y": float(candidate_coordinates[local_index, 1]),
                "z": float(candidate_coordinates[local_index, 2])
                if candidate_coordinates.shape[1] > 2 else 0.0,
                "score": score_by_global_index.get(candidate_indices[local_index]),
                "provisional_label": provisional_labels[local_index],
                "role": request.role,
            })

        class_gaps = []
        if run["unit"] == "object" and request.role == "reference" and request.class_label is None:
            main_counts: dict[str, int] = {}
            candidate_counts: dict[str, int] = {}
            uncovered_counts: dict[str, int] = {}
            uncovered_set = set(work_indices)
            for record in selected_main_records:
                label = str(record.get("label", ""))
                main_counts[label] = main_counts.get(label, 0) + 1
            for record in selected_candidate_records:
                label = str(record.get("label", ""))
                candidate_counts[label] = candidate_counts.get(label, 0) + 1
                if int(record.get("index", -1)) in uncovered_set:
                    uncovered_counts[label] = uncovered_counts.get(label, 0) + 1
            for label in sorted(candidate_counts, key=lambda item: (
                main_counts.get(item, 0) != 0, -uncovered_counts.get(item, 0), item,
            )):
                count = candidate_counts[label]
                uncovered_count = uncovered_counts.get(label, 0)
                if main_counts.get(label, 0) == 0:
                    state = "missing"
                elif uncovered_count / max(count, 1) > 0.6:
                    state = "sparse"
                else:
                    state = "covered"
                class_gaps.append({
                    "label": label,
                    "main_count": main_counts.get(label, 0),
                    "candidate_count": count,
                    "uncovered_count": uncovered_count,
                    "state": state,
                })

        labels_by_index = {point["index"]: point["provisional_label"] for point in candidate_points}
        selected_work = [
            {
                **candidate_records[index],
                "score": work_scores.get(index, 0.0),
                "provisional_label": labels_by_index.get(index, ""),
            }
            for index in work_indices[:request.limit]
        ]
        worklist_view_id = None
        if work_indices:
            with app.state.lock:
                if app.state.coverage_candidates.get(run_id) is not candidate_set:
                    raise HTTPException(status_code=409, detail="候選資料已變更，請重新投影。")
                views = candidate_set["worklist_views"]
                if len(views) >= 4:
                    del views[next(iter(views))]
                worklist_view_id = uuid.uuid4().hex
                views[worklist_view_id] = {
                    "indices": work_indices,
                    "scores": work_scores,
                    "labels": {index: labels_by_index.get(index, "") for index in work_indices},
                    "source": "gap_filler" if request.role == "pool" else "reference",
                    "class_label": request.class_label,
                    "block_id": request.block_id,
                }
        main_threshold, main_sparse_count = sparse_threshold(main_sparsity)
        return {
            "role": request.role,
            "class_label": request.class_label,
            "method": used_method,
            "requested_method": request.method,
            "dimension": request.dimension,
            "main_count": len(selected_main_records),
            "candidate_count": len(selected_candidate_records),
            "main_points": main_points,
            "candidate_points": candidate_points,
            "main_sparsity": np.asarray(main_sparsity, dtype=float).tolist(),
            "main_sparse_threshold": main_threshold,
            "main_sparse_count": main_sparse_count,
            "main_sparse_percentile": COVERAGE_SPARSE_PERCENTILE,
            "block_id": request.block_id,
            "k": bounded_k,
            "radius": radius if len(selected_main_vectors) >= 2 else None,
            "recall": recall,
            "uncovered_count": len(work_indices) if request.role == "reference" else 0,
            "work_indices": work_indices,
            "work_scores": work_scores,
            "work_records": selected_work,
            "labeling_view_id": None if blockwise else worklist_view_id,
            "block_view_id": worklist_view_id if blockwise else None,
            "class_gaps": class_gaps,
            "warnings": warnings,
        }

    @app.get("/api/v1/coverage/runs/{run_id}/images/{index}/thumbnail")
    def get_coverage_thumbnail(run_id: str, index: int, full_context: bool = False) -> Response:
        with app.state.lock:
            run = app.state.coverage_runs.get(run_id)
            if run is None:
                raise HTTPException(status_code=404, detail="Coverage run not found")
            paths: list[Path] = run["image_paths"]
            if index < 0 or index >= len(paths):
                raise HTTPException(status_code=404, detail="Image not found")
            path = paths[index]
        return coverage_thumbnail(
            path, run["records"][index], run["unit"], full_context, run.get("class_names", []),
            run.get("_object_crop_paths"), run.get("_source_sha256"), index,
            run["records"], paths,
        )

    def coverage_scatter_worklist(run_id: str, request: CoverageRankedCandidatesRequest) -> tuple[dict, dict, dict, list[int]]:
        with app.state.lock:
            run = app.state.coverage_runs.get(run_id)
            candidates = app.state.coverage_candidates.get(run_id)
            view = candidates["worklist_views"].get(request.view_id) if candidates else None
            if run is None or candidates is None or view is None or view["block_id"] is not None:
                raise HTTPException(status_code=409, detail="這份候選清單已更新，請重新整理後再試。")
            if request.count > len(view["indices"]):
                raise HTTPException(status_code=422, detail="批次筆數超過目前的候選清單。")
            return run, candidates, view, view["indices"][:request.count]

    def coverage_ranked_folder_roots(candidates: dict, indices: list[int]) -> dict[int, Path]:
        folder_indices = list(dict.fromkeys(candidates["folder_indices"][index] for index in indices))
        saved_grants = candidates["folder_grant_ids"]
        folders = _resolve_nativeapp_folder_list(
            [candidates["folders"][index] for index in folder_indices],
            [saved_grants[index] for index in folder_indices] if saved_grants else [],
        )
        return {index: Path(folder).expanduser().resolve() for index, folder in zip(folder_indices, folders, strict=True)}

    def coverage_ranked_source_path(candidates: dict, index: int, roots: dict[int, Path]) -> Path:
        path = Path(candidates["image_paths"][index]).resolve(strict=False)
        if not path.is_relative_to(roots[candidates["folder_indices"][index]]):
            raise ValueError("source is outside its selected folder")
        if not candidates.get("_object_crop_paths") and not path.is_file():
            raise ValueError("source is unavailable")
        return path

    @app.post("/api/v1/coverage/runs/{run_id}/candidates/worklist.csv")
    def export_coverage_ranked_candidates(run_id: str, request: CoverageRankedCandidatesRequest) -> Response:
        _, candidates, view, indices = coverage_scatter_worklist(run_id, request)
        roots = coverage_ranked_folder_roots(candidates, indices)
        body = StringIO()
        rows = csv.writer(body)
        rows.writerow(["rank", "path", "score", "provisional_label"])
        try:
            for rank, index in enumerate(indices, start=1):
                path = coverage_ranked_source_path(candidates, index, roots)
                rows.writerow([rank, str(path), f"{view['scores'][index]:.6f}", view["labels"][index]])
        except (OSError, ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=409, detail="候選影像已變更或無法讀取，請重新投影後再匯出。") from exc
        with app.state.lock:
            if app.state.coverage_candidates.get(run_id) is not candidates:
                raise HTTPException(status_code=409, detail="候選資料已變更，請重新投影。")
        filename = "gap_fillers.csv" if view["source"] == "gap_filler" else "reference_gaps.csv"
        return Response(body.getvalue().encode("utf-8-sig"), media_type="text/csv; charset=utf-8", headers={
            "Content-Disposition": f'attachment; filename="{filename}"', "Cache-Control": "no-store",
        })

    @app.post("/api/v1/coverage/runs/{run_id}/candidates/labeling", status_code=201)
    def send_coverage_candidates_to_labeling(run_id: str, request: CoverageCandidateLabelingRequest) -> dict:
        import shutil
        import labeling_handoff
        import pool_registry
        import round_ledger

        run, candidates, view, ranked_indices = coverage_scatter_worklist(run_id, request)
        roots = coverage_ranked_folder_roots(candidates, ranked_indices)
        source = view["source"]
        pad = float((run.get("object_policy") or {}).get("pad", 0.12))

        with tempfile.TemporaryDirectory(prefix="lv-coverage-labeling-") as directory:
            records: list[dict] = [{}] * len(candidates["records"])
            hashes: dict[int, str] = {}
            manifest: dict[str, dict] = {}
            try:
                for index in ranked_indices:
                    record = candidates["records"][index]
                    path = coverage_ranked_source_path(candidates, index, roots)
                    staging = Path(directory) / str(index)
                    staging.mkdir()
                    crop_paths = candidates.get("_object_crop_paths")
                    if candidates["unit"] == "object" and crop_paths:
                        crop_path = Path(crop_paths[index])
                        crop = crop_path.read_bytes()
                        digest = hashlib.sha256(crop).hexdigest()
                        if digest != crop_path.stem:
                            raise ValueError("object crop changed")
                        staged_source = staging / legacy_object_crop_name(path, record["obj_index"])
                        staged_source.write_bytes(crop)
                    else:
                        staged_source = staging / path.name
                        shutil.copyfile(path, staged_source)
                        digest = _sha256_file(staged_source)
                        if digest != candidates["image_hashes"][index]:
                            raise ValueError("source content changed since candidate projection")
                        if candidates["unit"] == "object":
                            image = safe_open_image(staged_source)
                            crop = legacy_object_crop_jpeg(image, record["bbox"], pad) if image is not None else None
                            if crop is None:
                                raise ValueError("object crop could not be read")
                            crop_directory = staging / "crop"
                            crop_directory.mkdir()
                            staged_source = crop_directory / legacy_object_crop_name(path, record["obj_index"])
                            staged_source.write_bytes(crop)
                            digest = hashlib.sha256(crop).hexdigest()
                    records[index] = {"path": str(staged_source), "split": record.get("split", "")}
                    hashes[index] = digest
                    manifest[str(staged_source.resolve())] = {"sha256": digest}
            except (OSError, ValueError, TypeError, RuntimeError) as exc:
                raise HTTPException(status_code=409, detail="候選影像已變更或無法讀取，請重新投影後再送標。") from exc

            with app.state.lock:
                if app.state.coverage_candidates.get(run_id) is not candidates:
                    raise HTTPException(status_code=409, detail="候選資料已變更，請重新投影。")
                rounds = round_ledger.load_rounds()
                if not request.new_round and request.round_id and not any(row["round_id"] == request.round_id for row in rounds):
                    raise HTTPException(status_code=404, detail="找不到所選的主動學習回合。")
                new, handled = pool_registry.partition_new(list(dict.fromkeys(hashes.values())))
                eligible = set(hashes.values() if request.include_handled else new)
                indices = [index for index in ranked_indices if hashes[index] in eligible]
                if not indices:
                    raise HTTPException(status_code=422, detail="本批候選都已送標或標註。若要再次送標，請勾選包含已處理影像。")

                labels = list(dict.fromkeys(run["class_names"] or [record["label"] for record in run["records"] if record["label"]]))
                payload = {"kind": source, "scores": {str(index): view["scores"][index] for index in indices}}
                if view["class_label"]:
                    payload["class_label"] = view["class_label"]
                try:
                    destination = labeling_handoff.send_to_labeling(
                        records, indices, source=source, task=labeling_handoff.TASK_FRESH,
                        class_options=labels or ["object"], manifest=manifest,
                        original_labels={index: view["labels"][index] for index in indices}, payload=payload,
                    )
                    if destination is None:
                        raise ValueError("no candidate images materialized")
                    spec = labeling_handoff.load_spec(destination)
                    sent = [item["sha256"] for item in spec["items"]]
                    if not sent:
                        raise ValueError("handoff contains no candidate images")
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    logger.exception("LV Coverage handoff could not be materialized")
                    raise HTTPException(status_code=422, detail="無法建立 Coverage 標註批次。") from exc

                handoff_id = str(spec["handoff_id"])
                pool_registry.mark_sent(sent, handoff_id, tool=source)
                round_id = next((row["round_id"] for row in rounds
                                 if any(batch["batch_id"] == handoff_id for batch in row.get("batches", []))), None)
                if round_id is None:
                    round_id = (round_ledger.start_round(source, {}, source) if request.new_round or not rounds
                                else request.round_id or rounds[-1]["round_id"])
                    round_ledger.attach_batch(round_id, handoff_id, len(sent))
        return {"handoff_id": handoff_id, "task": labeling_handoff.TASK_FRESH, "source": source, "sent": len(sent),
                "round_id": round_id, "skipped_handled": 0 if request.include_handled else len(handled),
                "saved_to_local_inbox": True}

    @app.get("/api/v1/coverage/runs/{run_id}/candidates/{index}/thumbnail")
    def get_coverage_candidate_thumbnail(run_id: str, index: int, full_context: bool = False) -> Response:
        with app.state.lock:
            candidate_set = app.state.coverage_candidates.get(run_id)
            if candidate_set is None:
                raise HTTPException(status_code=404, detail="Coverage candidates not found")
            paths: list[Path] = candidate_set["image_paths"]
            if index < 0 or index >= len(paths):
                raise HTTPException(status_code=404, detail="Candidate image not found")
            path = paths[index]
            record = candidate_set["records"][index]
            unit = candidate_set["unit"]
            class_names = candidate_set["class_names_by_index"][index]
        return coverage_thumbnail(path, record, unit, full_context, class_names,
                                  candidate_set.get("_object_crop_paths"), candidate_set.get("image_hashes"), index,
                                  candidate_set["records"], paths)

    def coverage_thumbnail(
        path: Path, record: dict, unit: str, full_context: bool, class_names: list[str],
        crop_paths: list[Path] | None = None, source_hashes: list[str] | None = None, index: int = 0,
        records: list[dict] | None = None, image_paths: list[Path] | None = None,
    ) -> Response:
        original = unit == "object" and full_context
        if original and crop_paths is not None:
            try:
                if not source_hashes:
                    raise VisualizationInputError("SOURCE_CHANGED", "缺少影像來源紀錄。")
                thumbnail = _verified_source_image(path, source_hashes[index])
            except (VisualizationInputError, IndexError) as exc:
                raise HTTPException(status_code=409, detail="原始影像已變更或無法讀取，請重新分析。") from exc
            # Draw the annotations used by this analysis, not a subsequently
            # modified label file (or a same-named file in another folder).
            draw = ImageDraw.Draw(thumbnail)
            width, height = thumbnail.size
            for item, source_path in zip(records or [], image_paths or []):
                if Path(source_path) != Path(path) or not item.get("bbox"):
                    continue
                cx, cy, bw, bh = item["bbox"]
                x0, y0 = (cx - bw / 2) * width, (cy - bh / 2) * height
                x1, y1 = (cx + bw / 2) * width, (cy + bh / 2) * height
                draw.rectangle([x0, y0, x1, y1], outline="#e74c3c", width=2)
                draw.text((x0 + 2, max(0, y0 - 12)), str(item.get("label") or "?"), fill="#e74c3c")
        if unit == "object" and not original and crop_paths is not None:
            try:
                crop_path = Path(crop_paths[index])
                content = crop_path.read_bytes()
            except (OSError, IndexError) as exc:
                raise HTTPException(status_code=404, detail="分析時的物件裁圖已無法讀取。") from exc
            if hashlib.sha256(content).hexdigest() != crop_path.stem:
                raise HTTPException(status_code=409, detail="物件裁圖快取已損毀。")
            thumbnail = safe_open_image(BytesIO(content))
        elif not (original and crop_paths is not None):
            thumbnail = draw_yolo_boxes(path, yolo_label_path_for(path), class_names) if original else safe_open_image(path)
        if thumbnail is None:
            raise HTTPException(status_code=404, detail="找不到原始影像。")
        if unit == "object" and not original and crop_paths is None:
            bbox = record.get("bbox")
            if bbox is not None:
                width, height = thumbnail.size
                long_side = max(float(bbox[2]) * width, float(bbox[3]) * height)
                pad_px = int(min(64, max(8, round(0.12 * long_side))))
                thumbnail = crop_bbox(thumbnail, *bbox, pad_px=pad_px)
        thumbnail.thumbnail((256, 256))
        output = BytesIO()
        thumbnail.save(output, format="JPEG", quality=84, optimize=True)
        return Response(
            content=output.getvalue(),
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    def execute_comparison(job: _ComparisonJob) -> None:
        try:
            with app.state.lock:
                job.state, job.phase, job.message = "running", "discovery", "Scanning both image groups"
            if job.request.model_id not in set(catalog()):
                raise ComparisonInputError("MODEL_UNAVAILABLE", "The selected model is not installed.")

            def update_progress(phase: str, done: int, total: int, message: str) -> None:
                with app.state.lock:
                    job.phase = phase
                    job.done = done
                    job.total = total
                    job.message = message

            result = run_comparison(
                job.request.folders_a,
                job.request.folders_b,
                job.request.model_id,
                unit=job.request.unit,
                snapshot_object_crops=job.request.unit == "object" and not job.request.tune_only,
                class_names=job.request.class_names,
                tune_only=job.request.tune_only,
                object_policy=(
                    job.request.object_policy.model_dump()
                    if job.request.object_policy is not None else None
                ),
                model_loader=loader,
                object_model_loader=object_loader,
                tuning_cache=app.state.comparison_tuning_cache,
                tuning_lock=app.state.comparison_tuning_lock,
                progress=update_progress,
                cancelled=job.cancel_event.is_set,
            )
            if job.cancel_event.is_set():
                raise JobCancelled()

            with app.state.lock:
                if job.request.tune_only:
                    job.tuning_result = result
                else:
                    run_id = uuid.uuid4().hex
                    app.state.comparison_runs[run_id] = result
                    job.run_id = run_id
                    job.total = max(job.total, len(result["records_a"]) + len(result["records_b"]))
                job.state, job.phase = "completed", "completed"
                job.done = job.total
                job.message = "Completed"
        except JobCancelled:
            with app.state.lock:
                job.state, job.phase, job.message = "cancelled", "cancelled", "Cancelled"
        except ComparisonInputError as exc:
            with app.state.lock:
                job.state, job.phase, job.message = "failed", "failed", exc.code
                job.error = {"code": exc.code, "message": str(exc), "request_id": job.job_id, **exc.detail}
        except FileNotFoundError:
            with app.state.lock:
                job.state, job.phase, job.message = "failed", "failed", "MODEL_UNAVAILABLE"
                job.error = {
                    "code": "MODEL_UNAVAILABLE",
                    "message": "The selected model weights are unavailable.",
                    "request_id": job.job_id,
                }
        except Exception:
            logger.exception("LV web comparison failed (job=%s)", job.job_id)
            with app.state.lock:
                job.state, job.phase, job.message = "failed", "failed", "RUN_FAILED"
                job.error = {
                    "code": "RUN_FAILED",
                    "message": "The comparison failed. Check the local worker log and retry.",
                    "request_id": job.job_id,
                }

    @app.post("/api/v1/compare/jobs", status_code=202)
    def create_comparison_job(request: CreateComparisonJob) -> dict:
        if request.tune_only and (request.unit != "object" or request.object_policy is not None):
            raise HTTPException(status_code=422, detail="重新量測只適用於物件比較的自動調校。")
        folders_a, folders_b = _resolve_comparison_folders(request)
        request = request.model_copy(update={
            "folders_a": folders_a,
            "folder_grant_ids_a": [],
            "folders_b": folders_b,
            "folder_grant_ids_b": [],
        })
        job_id = uuid.uuid4().hex
        job = _ComparisonJob(job_id=job_id, request=request)
        with app.state.lock:
            if has_active_job():
                raise HTTPException(status_code=409, detail={
                    "code": "JOB_ALREADY_RUNNING",
                    "message": "Wait for the active analysis to finish before starting another.",
                    "request_id": job_id,
                })
            app.state.comparison_jobs[job_id] = job
        threading.Thread(
            target=execute_comparison, args=(job,), daemon=True,
            name=f"lv-compare-{job_id[:8]}",
        ).start()
        return {"job_id": job_id, "state": job.state}

    def groupdiff_result(run_id: str) -> dict:
        with app.state.lock:
            result = app.state.groupdiff_runs.get(run_id)
        if result is None:
            raise HTTPException(status_code=404, detail="差異分析結果不存在或已過期")
        return result

    def groupdiff_run_view(run_id: str, result: dict) -> dict:
        regions = []
        for region in result["regions"]:
            regions.append({
                key: region[key]
                for key in ("rank", "peak_z", "mean_z", "stability", "pct", "text", "bbox_px")
            } | {
                "good_count": len(region.get("good_paths", [])),
                "bad_count": len(region.get("bad_paths", [])),
            })
        return {
            "run_id": run_id,
            "grid": [int(value) for value in result["grid"]],
            "score_map": np.asarray(result["score_map"], dtype=float).tolist(),
            "z_map": np.asarray(result["z_map"], dtype=float).tolist(),
            "stability_map": np.asarray(result["stability_map"], dtype=float).tolist(),
            "verdict": bool(result["verdict"]),
            "p_global": float(result["p_global"]),
            "threshold_z": float(result["threshold_z"]),
            "regions": regions,
            "n_good": int(result["n_good"]),
            "n_bad": int(result["n_bad"]),
            "skipped": dict(result["skipped"]),
            "alignment_warning": bool(result["alignment_warning"]),
            "warn_msgs": list(result["warn_msgs"]),
            "meta": dict(result["meta"]),
            "bases_good": [Path(path).name for path in result["good_paths"]],
            "bases_bad": [Path(path).name for path in result["bad_paths"]],
            "base_good_index": result["good_paths"].index(result["base_good"]),
            "base_bad_index": result["bad_paths"].index(result["base_bad"]),
        }

    def safe_groupdiff_error(message: str, request: CreateGroupDiffJob) -> str:
        safe = message
        for folder in (*request.good_dirs, *request.bad_dirs):
            try:
                safe = safe.replace(str(Path(folder).expanduser().resolve()), "selected folder")
            except (OSError, RuntimeError):
                safe = safe.replace(folder, "selected folder")
        return safe

    def execute_groupdiff(job: _GroupDiffJob) -> None:
        try:
            with app.state.lock:
                job.state, job.phase, job.message = "running", "discovery", "正在掃描 Good／Bad 影像"
            from groupdiff_pipeline import run_groupdiff

            def update_progress(frac: float, message: str) -> None:
                with app.state.lock:
                    job.phase = "analysis"
                    job.done = max(job.done, min(100, int(float(frac) * 100)))
                    job.message = str(message)

            result = run_groupdiff(
                job.request.good_dirs,
                job.request.bad_dirs,
                model=job.request.model_id,
                n_perm=job.request.n_perm,
                alpha=job.request.alpha,
                top_k=job.request.top_k,
                seed=job.request.seed,
                extractor=groupdiff_extractor,
                progress=update_progress,
            )
            run_id = uuid.uuid4().hex
            with app.state.lock:
                app.state.groupdiff_runs[run_id] = result
                while len(app.state.groupdiff_runs) > 8:
                    app.state.groupdiff_runs.pop(next(iter(app.state.groupdiff_runs)))
                job.run_id = run_id
                job.state, job.phase = "completed", "completed"
                job.done = job.total = 100
                job.message = "分析完成"
        except FileNotFoundError:
            with app.state.lock:
                job.state, job.phase, job.message = "failed", "failed", "MODEL_UNAVAILABLE"
                job.error = {
                    "code": "MODEL_UNAVAILABLE",
                    "message": "所選 DINOv2 模型權重無法載入。",
                    "request_id": job.job_id,
                }
        except ValueError as exc:
            with app.state.lock:
                job.state, job.phase, job.message = "failed", "failed", "INVALID_GROUPDIFF_INPUT"
                job.error = {
                    "code": "INVALID_GROUPDIFF_INPUT",
                    "message": safe_groupdiff_error(str(exc), job.request),
                    "request_id": job.job_id,
                }
        except Exception:
            logger.exception("LV web group difference analysis failed (job=%s)", job.job_id)
            with app.state.lock:
                job.state, job.phase, job.message = "failed", "failed", "GROUPDIFF_FAILED"
                job.error = {
                    "code": "GROUPDIFF_FAILED",
                    "message": "群組差異分析失敗。請檢查本機模型權重、影像資料與 worker 記錄。",
                    "request_id": job.job_id,
                }

    @app.post("/api/v1/groupdiff/jobs", status_code=202)
    def create_groupdiff_job(request: CreateGroupDiffJob) -> dict:
        try:
            available = set(catalog())
        except Exception as exc:
            raise HTTPException(status_code=503, detail="無法讀取本機模型清單") from exc
        if request.model_id not in available:
            raise HTTPException(status_code=422, detail="所選 DINOv2 模型不存在或尚未安裝")
        if groupdiff_extractor is None and not request.model_id.startswith("dinov2_vit"):
            raise HTTPException(status_code=422, detail="群組 patch 差異分析目前只支援 DINOv2 模型")

        def normalize_folders(values: list[str]) -> list[str]:
            normalized: list[str] = []
            seen: set[str] = set()
            for value in values:
                try:
                    folder = Path(value).expanduser().resolve(strict=True)
                except (OSError, RuntimeError) as exc:
                    raise HTTPException(status_code=422, detail="Good／Bad 資料夾不存在或無法讀取") from exc
                if not folder.is_dir():
                    raise HTTPException(status_code=422, detail="Good／Bad 資料夾不存在或無法讀取")
                key = os.path.normcase(str(folder))
                if key not in seen:
                    seen.add(key)
                    normalized.append(str(folder))
            return normalized

        normalized = request.model_copy(update={
            "good_dirs": normalize_folders(_resolve_nativeapp_folder_list(request.good_dirs, request.good_folder_grant_ids)),
            "bad_dirs": normalize_folders(_resolve_nativeapp_folder_list(request.bad_dirs, request.bad_folder_grant_ids)),
        })
        job_id = uuid.uuid4().hex
        job = _GroupDiffJob(job_id=job_id, request=normalized)
        with app.state.lock:
            if has_active_job():
                raise HTTPException(status_code=409, detail={
                    "code": "JOB_ALREADY_RUNNING",
                    "message": "請等目前分析完成後再開始 Good／Bad 差異分析。",
                    "request_id": job_id,
                })
            app.state.groupdiff_jobs[job_id] = job
        threading.Thread(
            target=execute_groupdiff,
            args=(job,),
            daemon=True,
            name=f"lv-groupdiff-{job_id[:8]}",
        ).start()
        return {"job_id": job_id, "state": job.state}

    @app.get("/api/v1/groupdiff/jobs/{job_id}")
    def get_groupdiff_job(job_id: str) -> dict:
        with app.state.lock:
            job = app.state.groupdiff_jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="找不到差異分析工作")
            return _job_view(job)

    @app.get("/api/v1/groupdiff/runs/{run_id}")
    def get_groupdiff_run(run_id: str) -> dict:
        return groupdiff_run_view(run_id, groupdiff_result(run_id))

    @app.get("/api/v1/groupdiff/runs/{run_id}/bases/{side}/{index}")
    def get_groupdiff_base(run_id: str, side: str, index: int,
                           overlay: bool = False, alpha: float = 0.55) -> Response:
        result = groupdiff_result(run_id)
        if side not in {"good", "bad"} or not 0.0 <= alpha <= 1.0:
            raise HTTPException(status_code=422, detail="底圖選項無效")
        paths = result["good_paths"] if side == "good" else result["bad_paths"]
        if index < 0 or index >= len(paths):
            raise HTTPException(status_code=404, detail="找不到差異分析底圖")
        from safe_io import safe_open_image
        image = safe_open_image(paths[index])
        if image is None:
            raise HTTPException(status_code=404, detail="差異分析底圖已無法讀取")
        image = image.convert("RGB")
        if overlay:
            from anomaly_heatmap import render_heatmap
            vmax = float(max(float(np.max(result["z_map"])), result["threshold_z"], 1e-9))
            image = render_heatmap(result["z_map"], image, alpha=alpha, vmin=0.0, vmax=vmax)
        image.thumbnail((1400, 1400))
        output = BytesIO()
        image.save(output, format="PNG", optimize=True)
        return Response(output.getvalue(), media_type="image/png", headers={
            "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
        })

    @app.get("/api/v1/groupdiff/runs/{run_id}/regions/{rank}/images/{side}/{index}.jpg")
    def get_groupdiff_region_image(run_id: str, rank: int, side: str, index: int) -> Response:
        result = groupdiff_result(run_id)
        if side not in {"good", "bad"}:
            raise HTTPException(status_code=422, detail="群組選項無效")
        region = next((item for item in result["regions"] if item["rank"] == rank), None)
        if region is None or index < 0 or index >= len(region.get(f"{side}_paths", [])):
            raise HTTPException(status_code=404, detail="找不到此差異區域代表圖")
        from groupdiff_pipeline import region_compare_images
        selected_region = dict(region)
        selected_region["good_paths"] = [region["good_paths"][index]] if side == "good" else []
        selected_region["bad_paths"] = [region["bad_paths"][index]] if side == "bad" else []
        images = region_compare_images(result, selected_region, n_each=1)
        if not images[side]:
            raise HTTPException(status_code=404, detail="差異區域代表圖已無法讀取")
        image = images[side][0]
        image.thumbnail((900, 900))
        output = BytesIO()
        image.save(output, format="JPEG", quality=88, optimize=True)
        return Response(output.getvalue(), media_type="image/jpeg", headers={
            "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
        })

    @app.get("/api/v1/groupdiff/runs/{run_id}/pca")
    def get_groupdiff_pca(run_id: str) -> dict:
        result = groupdiff_result(run_id)
        from groupdiff_pipeline import pca2d
        try:
            projected = pca2d(result["gmean_good"], result["gmean_bad"])
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "xy_good": np.asarray(projected["xy_good"], dtype=float).tolist(),
            "xy_bad": np.asarray(projected["xy_bad"], dtype=float).tolist(),
            "evr": np.asarray(projected["evr"], dtype=float).tolist(),
        }

    @app.post("/api/v1/groupdiff/runs/{run_id}/exports")
    def export_groupdiff_run(run_id: str, request: GroupDiffExportRequest) -> dict:
        result = groupdiff_result(run_id)
        output_dir = request.output_dir.strip()
        if not output_dir:
            raise HTTPException(status_code=422, detail="請選擇差異分析報告的輸出資料夾")
        [output_dir] = _resolve_nativeapp_folder_list([output_dir], [request.output_folder_grant_id])
        try:
            from groupdiff_pipeline import export_report
            report = export_report(result, output_dir.strip())
        except (ValueError, OSError) as exc:
            raise HTTPException(
                status_code=422,
                detail="匯出失敗。請確認輸出資料夾位於 Good／Bad 來源之外且有寫入權限。",
            ) from exc
        return {"count": len(report["files"]), "files": [Path(path).name for path in report["files"]]}

    @app.get("/api/v1/compare/jobs/{job_id}")
    def get_comparison_job(job_id: str) -> dict:
        with app.state.lock:
            job = app.state.comparison_jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Job not found")
            response = _job_view(job)
            if job.tuning_result is not None:
                response["tuning_result"] = job.tuning_result
            return response

    @app.delete("/api/v1/compare/jobs/{job_id}", status_code=202)
    def cancel_comparison_job(job_id: str) -> dict:
        with app.state.lock:
            job = app.state.comparison_jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Job not found")
            if job.state not in {"queued", "running", "cancelling"}:
                raise HTTPException(status_code=409, detail="Job is already finished")
            job.cancel_event.set()
            job.state, job.message = "cancelling", "Cancellation requested"
            return {"job_id": job_id, "state": job.state}

    @app.get("/api/v1/comparisons/{run_id}")
    def get_comparison(run_id: str) -> dict:
        with app.state.lock:
            comparison = app.state.comparison_runs.get(run_id)
            if comparison is None:
                raise HTTPException(status_code=404, detail="Comparison not found")
            return {key: value for key, value in comparison.items() if not key.startswith("_")}

    @app.post("/api/v1/comparisons/{run_id}/curation/items", status_code=201)
    def add_comparison_records_to_curation(
        run_id: str,
        request: AddComparisonCurationRequest,
    ) -> dict:
        with app.state.lock:
            comparison = app.state.comparison_runs.get(run_id)
            if comparison is None:
                raise HTTPException(status_code=404, detail="Comparison not found")
            selections = list(dict.fromkeys(
                (selection.group, selection.index) for selection in request.selections
            ))
            for group, index in selections:
                side = group.lower()
                records = comparison[f"records_{side}"]
                paths = comparison[f"_record_paths_{side}"]
                if index >= len(records) or index >= len(paths):
                    raise HTTPException(status_code=422, detail={
                        "code": "INVALID_COMPARISON_RECORD_INDEX",
                        "message": "A selected comparison record is no longer available.",
                        "request_id": uuid.uuid4().hex,
                    })

            entries = []
            seen_paths: set[str] = set()
            for group, index in selections:
                side = group.lower()
                record = comparison[f"records_{side}"][index]
                try:
                    path = Path(comparison[f"_record_paths_{side}"][index]).expanduser().resolve(strict=True)
                    if not path.is_file():
                        raise OSError("source is not a file")
                    path_key = os.path.normcase(str(path))
                    if path_key in seen_paths:
                        continue
                    digest = hashlib.sha256()
                    with path.open("rb") as handle:
                        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                            digest.update(chunk)
                except OSError as exc:
                    raise HTTPException(status_code=404, detail={
                        "code": "CURATION_IMAGE_UNAVAILABLE",
                        "message": "A selected comparison image is no longer available.",
                        "request_id": uuid.uuid4().hex,
                    }) from exc
                seen_paths.add(path_key)
                entries.append({
                    "index": index,
                    "filename": str(record.get("filename", path.name)),
                    "path": str(path),
                    "label": str(record.get("label", "")),
                    "split": str(record.get("split", "")),
                    "sha256": digest.hexdigest(),
                    "source": "compare",
                    "score": record.get("score"),
                    "reason": request.reason.strip(),
                    # Streamlit Compare adds the selected source image to its image-level cart;
                    # several selected boxes from one file therefore produce one cart item.
                    "level": "image",
                })
            try:
                added, skipped = app.state.curation_store.add(entries)
                items = app.state.curation_store.list_items()
            except CurationStoreError as exc:
                raise curation_store_error() from exc
        return {
            "added": added,
            "skipped": skipped,
            "items": [public_curation_item(item) for item in items],
            "total": len(items),
        }

    def comparison_projection_key(run_id: str, request: ProjectComparisonRequest) -> tuple:
        return (run_id, request.label, request.method, request.dimension,
                request.min_confidence, request.max_confidence, request.min_short_px)

    @app.post("/api/v1/comparisons/{run_id}/projections")
    def get_comparison_projection(run_id: str, request: ProjectComparisonRequest) -> dict:
        with app.state.lock:
            comparison = app.state.comparison_runs.get(run_id)
            if comparison is None:
                raise HTTPException(status_code=404, detail="Comparison not found")
        key = comparison_projection_key(run_id, request)
        with app.state.lock:
            if key in app.state.comparison_projections:
                return app.state.comparison_projections[key]
        try:
            projected = project_comparison(
                comparison,
                label=request.label,
                method=request.method,
                dimension=request.dimension,
                min_confidence=request.min_confidence,
                max_confidence=request.max_confidence,
                min_short_px=request.min_short_px,
            )
        except ComparisonInputError as exc:
            raise HTTPException(status_code=422, detail={
                "code": exc.code,
                "message": str(exc),
                "request_id": uuid.uuid4().hex,
            }) from exc
        with app.state.lock:
            app.state.comparison_projections[key] = projected
        return projected

    @app.post("/api/v1/comparisons/{run_id}/blocks")
    def get_comparison_blocks(run_id: str, request: ProjectComparisonBlocksRequest) -> dict:
        projected = get_comparison_projection(run_id, request)
        points = projected["points"]
        key = (*comparison_projection_key(run_id, request), request.k)
        with app.state.lock:
            comparison = app.state.comparison_runs[run_id]
            layout = app.state.comparison_block_layouts.get(key)
        if layout is None:
            layout = fit_comparison_blocks(points, request.k)
            with app.state.lock:
                app.state.comparison_block_layouts[key] = layout
                if len(app.state.comparison_block_layouts) > 16:
                    app.state.comparison_block_layouts.pop(next(iter(app.state.comparison_block_layouts)))
        centers, assignments = layout
        drilldown_points: list[dict] = []
        if request.block_id is not None:
            members = [point for point, block_id in zip(points, assignments) if block_id == request.block_id]
            if not members:
                raise HTTPException(status_code=422, detail="This block is empty or outside the current comparison.")
            drilldown_points = project_comparison_block(comparison, members)
        return {"centers": centers, "drilldown_points": drilldown_points}

    @app.get("/api/v1/comparisons/{run_id}/images/{side}/{index}")
    def get_comparison_image(run_id: str, side: str, index: int, crop: bool = False) -> Response:
        if side not in {"a", "b"}:
            raise HTTPException(status_code=404, detail="Image not found")
        with app.state.lock:
            comparison = app.state.comparison_runs.get(run_id)
            if comparison is None:
                raise HTTPException(status_code=404, detail="Comparison not found")
            paths: list[Path] = comparison[f"_record_paths_{side}"]
            if index < 0 or index >= len(paths):
                raise HTTPException(status_code=404, detail="Image not found")
            path = paths[index]
            bbox = comparison[f"records_{side}"][index]["bbox"] if crop else None
            policy = comparison.get("policy")
            crop_paths = comparison.get(f"_object_crop_paths_{side}")
            source_hashes = comparison.get(f"_source_hashes_{side}")
        if crop:
            if bbox is None or policy is None:
                raise HTTPException(status_code=404, detail="Object crop not found")
            if crop_paths is not None:
                try:
                    crop_path = Path(crop_paths[index])
                    content = crop_path.read_bytes()
                except (OSError, IndexError) as exc:
                    raise HTTPException(status_code=404, detail="分析時的物件裁圖已無法讀取。") from exc
                if hashlib.sha256(content).hexdigest() != crop_path.stem:
                    raise HTTPException(status_code=409, detail="物件裁圖快取已損毀。")
            else:
                content = legacy_object_crop_jpeg(safe_open_image(path), bbox, policy["pad"])
            if content is None:
                raise HTTPException(status_code=404, detail="Object crop is no longer available")
            return Response(content=content, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
        try:
            content = path.read_bytes()
        except OSError as exc:
            raise HTTPException(status_code=404, detail="Image is no longer available") from exc
        if source_hashes and hashlib.sha256(content).hexdigest() != source_hashes[index]:
            raise HTTPException(status_code=409, detail="原始影像已變更，請重新分析。")
        media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        return Response(content=content, media_type=media_type, headers={"Cache-Control": "no-store"})

    @app.get("/api/v1/runs/{run_id}/images/{index}/thumbnail")
    def get_run_thumbnail(run_id: str, index: int) -> Response:
        with app.state.lock:
            run = app.state.runs.get(run_id)
            if run is None:
                raise HTTPException(status_code=404, detail="Run not found")
            paths: list[Path] = run["image_paths"]
            if index < 0 or index >= len(paths):
                raise HTTPException(status_code=404, detail="Image not found")
            path = paths[index]
        thumbnail = safe_open_image(path)
        if thumbnail is None:
            raise HTTPException(status_code=404, detail="Image is no longer available")
        thumbnail.thumbnail((256, 256))
        output = BytesIO()
        thumbnail.save(output, format="JPEG", quality=84, optimize=True)
        return Response(
            content=output.getvalue(),
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/v1/runs/{run_id}/images/{index}/overlay")
    def get_run_image_overlay(run_id: str, index: int) -> Response:
        with app.state.lock:
            run = app.state.runs.get(run_id)
            if run is None:
                raise HTTPException(status_code=404, detail="Run not found")
            if run.get("mode") != "detector":
                raise HTTPException(
                    status_code=409,
                    detail="Annotation overlay requires a detector run",
                )
            paths: list[Path] = run["image_paths"]
            if index < 0 or index >= len(paths):
                raise HTTPException(status_code=404, detail="Image not found")
            path = paths[index]
            class_names = run.get("class_names") or None
            label_paths = run.get("_yolo_label_paths")
            label_path = label_paths[index] if label_paths is not None else yolo_label_path_for(path)
            snapshot_object = run.get("_object_crop_paths") is not None
            source_hashes = run.get("_source_sha256") or []
            records = list(run.get("records") or [])
            image_paths = list(paths)
        if snapshot_object:
            try:
                image = _verified_source_image(path, source_hashes[index])
            except (VisualizationInputError, IndexError) as exc:
                raise HTTPException(status_code=409, detail="原始影像已變更或無法讀取，請重新分析。") from exc
            # Use the boxes belonging to this run, even if its source labels
            # were subsequently edited. The verified image is the same bytes
            # that were checked against the run's source digest.
            draw = ImageDraw.Draw(image)
            width, height = image.size
            for item, source_path in zip(records, image_paths):
                if Path(source_path) != Path(path) or not item.get("bbox"):
                    continue
                cx, cy, bw, bh = item["bbox"]
                x0, y0 = (cx - bw / 2) * width, (cy - bh / 2) * height
                x1, y1 = (cx + bw / 2) * width, (cy + bh / 2) * height
                draw.rectangle([x0, y0, x1, y1], outline="#e74c3c", width=2)
                draw.text((x0 + 2, max(0, y0 - 12)), str(item.get("label") or "?"), fill="#e74c3c")
        else:
            image = draw_yolo_boxes(path, label_path, class_names)
        if image is None:
            raise HTTPException(status_code=404, detail="Image is no longer available")
        output = BytesIO()
        image.save(output, format="PNG")
        return Response(
            content=output.getvalue(),
            media_type="image/png",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/v1/runs/{run_id}/images/{index}/crop")
    def get_run_object_crop(run_id: str, index: int) -> Response:
        with app.state.lock:
            run = app.state.runs.get(run_id)
            if run is None or run.get("unit") != "object" or not 0 <= index < len(run["records"]):
                raise HTTPException(status_code=404, detail="找不到指定的裁切物件")
            record = run["records"][index]
            path = run["image_paths"][index]
            crop_paths = run.get("_object_crop_paths")
            pad = float((run.get("object_policy") or {}).get("pad", 0.12))
        if crop_paths is not None:
            try:
                crop_path = Path(crop_paths[index])
                content = crop_path.read_bytes()
            except (IndexError, OSError) as exc:
                raise HTTPException(status_code=404, detail="分析時的物件裁圖已無法讀取，請重新分析。") from exc
            if hashlib.sha256(content).hexdigest() != crop_path.stem:
                raise HTTPException(status_code=409, detail="物件裁圖快取已損毀，請重新分析。")
        else:
            content = legacy_object_crop_jpeg(safe_open_image(path), record["bbox"], pad)
        if content is None:
            raise HTTPException(status_code=404, detail="原始影像已無法讀取")
        return Response(content=content, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/v1/jobs/{job_id}")
    def get_job(job_id: str) -> dict:
        with app.state.lock:
            job = app.state.jobs.get(job_id) or app.state.object_policy_jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Job not found")
            return _job_view(job)

    @app.delete("/api/v1/jobs/{job_id}", status_code=202)
    def cancel_job(job_id: str) -> dict:
        with app.state.lock:
            job = app.state.jobs.get(job_id) or app.state.object_policy_jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Job not found")
            if job.state not in {"queued", "running", "cancelling"}:
                raise HTTPException(status_code=409, detail="Job is already finished")
            job.cancel_event.set()
            job.state, job.message = "cancelling", "Cancellation requested"
            return {"job_id": job_id, "state": job.state}

    @app.get("/api/v1/runs/{run_id}")
    def get_run(run_id: str) -> dict:
        with app.state.lock:
            run = app.state.runs.get(run_id)
            if run is None:
                raise HTTPException(status_code=404, detail="Run not found")
            return {
                key: value for key, value in run.items()
                if key != "image_paths" and not key.startswith("_")
            }

    def class_similarity_job_view(job: _ClassSimilarityJob) -> dict:
        percent = int(job.done * 100 / job.total) if job.total else (100 if job.state == "completed" else 0)
        return {
            "job_id": job.job_id,
            "run_id": job.run_id,
            "state": job.state,
            "done": job.done,
            "total": job.total,
            "percent": max(0, min(100, percent)),
            "result": job.result,
            "error": job.error,
            "can_cancel": job.state in {"queued", "running"},
        }

    def execute_class_similarity_job(
        job: _ClassSimilarityJob,
        run: dict,
        raw_embeddings: np.ndarray,
    ) -> None:
        try:
            with app.state.lock:
                job.state = "running"
                job.total = max(1, len(run.get("records", [])))

            unit = str(run.get("unit") or "image")
            mode = str(run.get("mode") or "classifier")
            records = [dict(record) for record in run.get("records", [])]
            image_paths = [Path(path).resolve() for path in run.get("image_paths", [])]
            source_hashes = list(run.get("_source_sha256") or [])
            if len(records) != len(image_paths) or len(records) != len(source_hashes):
                raise ClassSimilarityError("The Visualize source identity is incomplete.")

            generation_hashes = {}
            for index, (record, path, expected_hash) in enumerate(zip(records, image_paths, source_hashes)):
                if not path.is_file() or _sha256_file(path) != expected_hash:
                    raise ClassSimilarityError("A source image changed after this Visualize run.")
                generation_hashes[canonical_class_similarity_path(path)] = str(expected_hash)
                if unit == "object":
                    record["image_path"] = str(path)
                else:
                    record["path"] = str(path)

            context = {
                "level": unit,
                "data_token": f"{job.run_id}:{job.request.model_id}",
                "viz_mode": "Object Detector" if mode == "detector" else "Image Classifier",
                "analysis_split": job.request.analysis_split,
                "k": job.request.k,
                "model": job.request.model_id,
                "model_weights_id": job.request.model_id,
                "embedding_recipe": {
                    "model_id": job.request.model_id,
                    "object_policy": run.get("object_policy"),
                },
                "generation": {
                    "source_hashes": generation_hashes,
                    "recipe": {"run_id": job.run_id, "model_id": job.request.model_id},
                },
            }
            prepared = prepare_class_similarity_records(records, raw_embeddings, context)
            if not prepared.source_verified:
                raise ClassSimilarityError("The Visualize source could not be verified.")

            def update_progress(done: int, total: int) -> None:
                if job.cancel_event.is_set():
                    raise JobCancelled()
                with app.state.lock:
                    job.done = max(0, min(int(done), int(total)))
                    job.total = max(1, int(total))

            analysis = analyze_class_similarity(
                prepared.embeddings,
                prepared.labels,
                prepared.record_ids,
                eligibility=prepared.eligibility,
                invalid_reasons=prepared.invalid_reasons,
                k=job.request.k,
                progress=update_progress,
            )
            if job.cancel_event.is_set():
                raise JobCancelled()

            def public_neighbor(neighbor) -> dict:
                index = int(neighbor.input_index)
                record = prepared.records[index]
                return {
                    "index": int(prepared.original_index[index]),
                    "filename": str(record.get("filename") or ""),
                    "label": record.get("label"),
                    "cosine": float(neighbor.cosine),
                }

            items = []
            for item in analysis.items:
                index = int(item.input_index)
                record = prepared.records[index]
                items.append({
                    "record_id": item.record_id,
                    "index": int(prepared.original_index[index]),
                    "filename": str(record.get("filename") or ""),
                    "label": item.label,
                    "split": str(record.get("split") or ""),
                    "bbox": record.get("bbox"),
                    "obj_index": record.get("obj_index"),
                    "same": item.same,
                    "other": item.other,
                    "margin": item.margin,
                    "rival_class": item.rival_class,
                    "same_k": item.same_k,
                    "rival_k": item.rival_k,
                    "status": item.status,
                    "reasons": item.reasons,
                    "same_neighbors": [public_neighbor(value) for value in item.same_neighbors],
                    "rival_neighbors": [public_neighbor(value) for value in item.rival_neighbors],
                    "tied_rival_count": item.tied_rival_count,
                    "tied_rival_classes": item.tied_rival_classes,
                })

            summaries = {
                metric: build_box_summary(analysis.items, metric)
                for metric in ("margin", "same", "other")
            }
            scatter_items = {
                metric: [{
                    "record_id": item.record_id,
                    "index": int(prepared.original_index[item.input_index]),
                    "label": item.label,
                    "value": float(getattr(item, metric)),
                    "jitter": class_similarity_jitter_x(prepared.analysis_key, item.record_id),
                } for item in sample_class_similarity_scatter_rows(
                    analysis.items, metric, prepared.analysis_key,
                )]
                for metric in ("margin", "same", "other")
            }
            result = {
                "analysis_key": prepared.analysis_key,
                "run_id": job.run_id,
                "model_id": job.request.model_id,
                "unit": unit,
                "k": job.request.k,
                "analysis_split": prepared.analysis_split,
                "source_status": prepared.source_status,
                "summary": {
                    "input_count": analysis.input_count,
                    "valid_count": analysis.valid_count,
                    "excluded_count": analysis.excluded_count,
                    "per_class_counts": analysis.per_class_counts,
                },
                "summaries": summaries,
                "scatter_items": scatter_items,
                "items": items,
            }
            with app.state.lock:
                if app.state.current_run_id != job.run_id:
                    raise ClassSimilarityError("The Visualize run changed during class-similarity analysis.")
                job.prepared = prepared
                job.analysis = analysis
                job.source_hashes = generation_hashes
                job.result = result
                job.done = job.total = len(items)
                job.state = "completed"
        except JobCancelled:
            with app.state.lock:
                job.state = "cancelled"
        except ClassSimilarityError:
            with app.state.lock:
                job.state = "failed"
                job.error = {
                    "code": "CLASS_SIMILARITY_INVALID",
                    "message": "The selected records or source snapshot are invalid. Create a new Visualize run and retry.",
                    "request_id": job.job_id,
                }
        except Exception:
            logger.exception("LV class-similarity analysis failed (job=%s)", job.job_id)
            with app.state.lock:
                job.state = "failed"
                job.error = {
                    "code": "CLASS_SIMILARITY_FAILED",
                    "message": "Class-similarity analysis failed. Check the local worker log and retry.",
                    "request_id": job.job_id,
                }

    @app.post("/api/v1/runs/{run_id}/class-similarity/jobs", status_code=202)
    def create_class_similarity_job(run_id: str, request: CreateClassSimilarityJob) -> dict:
        with app.state.lock:
            run = app.state.runs.get(run_id)
            raw_by_model = app.state.raw_embeddings.get(run_id, {})
            raw = raw_by_model.get(request.model_id)
            if run is None or app.state.current_run_id != run_id or raw is None:
                raise HTTPException(status_code=409, detail={
                    "code": "CLASS_SIMILARITY_RUN_UNAVAILABLE",
                    "message": "Create a current Visualize run with the selected model before calculating class similarity.",
                    "request_id": uuid.uuid4().hex,
                })
            if request.model_id not in set(run.get("models", [])):
                raise HTTPException(status_code=422, detail="The selected model is not part of this Visualize run.")
            if has_active_job():
                raise HTTPException(status_code=409, detail={
                    "code": "JOB_ALREADY_RUNNING",
                    "message": "Wait for the active local analysis to finish before calculating class similarity.",
                    "request_id": uuid.uuid4().hex,
                })
            run_snapshot = copy.deepcopy(run)
            raw_snapshot = np.array(raw, copy=True)
            job_id = uuid.uuid4().hex
            job = _ClassSimilarityJob(job_id=job_id, run_id=run_id, request=request)
            app.state.class_similarity_jobs[job_id] = job
        threading.Thread(
            target=execute_class_similarity_job,
            args=(job, run_snapshot, raw_snapshot),
            daemon=True,
            name=f"lv-class-similarity-{job_id[:8]}",
        ).start()
        return {"job_id": job_id, "state": job.state, "run_id": run_id}

    @app.get("/api/v1/class-similarity/jobs/{job_id}")
    def get_class_similarity_job(job_id: str) -> dict:
        with app.state.lock:
            job = app.state.class_similarity_jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Class-similarity job not found")
            return class_similarity_job_view(job)

    @app.delete("/api/v1/class-similarity/jobs/{job_id}", status_code=202)
    def cancel_class_similarity_job(job_id: str) -> dict:
        with app.state.lock:
            job = app.state.class_similarity_jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Class-similarity job not found")
            if job.state not in {"queued", "running"}:
                raise HTTPException(status_code=409, detail="Class-similarity job is already finished")
            job.cancel_event.set()
            job.state = "cancelling"
            return {"job_id": job_id, "state": job.state}

    def current_class_similarity_job(job_id: str, *, verify_sources: bool = False) -> _ClassSimilarityJob:
        with app.state.lock:
            job = app.state.class_similarity_jobs.get(job_id)
            if job is None:
                raise HTTPException(status_code=404, detail="Class-similarity job not found")
            if job.state != "completed" or job.prepared is None or job.analysis is None:
                raise HTTPException(status_code=409, detail="Class-similarity analysis is not ready")
            if app.state.current_run_id != job.run_id:
                raise HTTPException(status_code=409, detail="The Visualize run changed; recalculate class similarity.")
        if verify_sources:
            for source_path, expected_hash in job.source_hashes.items():
                path = Path(source_path)
                try:
                    if not path.is_file() or _sha256_file(path) != expected_hash:
                        raise HTTPException(status_code=409, detail="A Visualize source changed after analysis.")
                except OSError as exc:
                    raise HTTPException(status_code=409, detail="A Visualize source is no longer available.") from exc
        return job

    def class_similarity_evaluation_payload(job: _ClassSimilarityJob, policy: dict) -> dict:
        prepared = job.prepared
        analysis = job.analysis
        parsed = parse_class_similarity_policy(policy)
        mask = class_similarity_candidate_mask(analysis.items, parsed)
        summary = summarize_class_similarity_candidates(analysis.items, mask)
        evaluation = job.evaluation
        counts = evaluate_class_similarity_threshold(
            analysis.items, mask, evaluation, source_verified=prepared.source_verified,
        ) if evaluation else None
        precision_recall = []
        if evaluation and evaluation.get("purpose") != "heldout" and prepared.source_verified:
            for point in class_similarity_precision_recall_curve(
                analysis.items, evaluation, source_verified=prepared.source_verified,
            ):
                point_policy = point.get("policy") or {}
                precision_recall.append({
                    "threshold": point_policy.get("threshold")
                    if point_policy.get("mode") == "threshold" else None,
                    "precision": point["precision"],
                    "recall": point["recall"],
                    "tp": point["tp"], "fp": point["fp"], "fn": point["fn"],
                })
        return {
            "policy": {"mode": parsed.mode, "threshold": parsed.threshold,
                       "comparator": parsed.comparator, "score": parsed.score},
            "summary": {
                "eligible_n": summary.eligible_n,
                "candidate_n": summary.candidate_n,
                "unscorable_n": summary.unscorable_n,
                "ratio": summary.ratio,
                "per_class": summary.per_class,
                "input_count": summary.input_count,
            },
            "evaluation": ({
                "evaluation_id": evaluation.get("evaluation_id"),
                "evaluation_version": evaluation.get("evaluation_version"),
                "purpose": evaluation.get("purpose"),
                "truth_digest": evaluation.get("truth_digest"),
                "frozen_ids": evaluation.get("frozen_ids") or [],
                "pending_n": sum(1 for review in evaluation.get("reviews") or []
                                 if review.get("verdict") == "unreviewed"),
            } if evaluation else None),
            "frozen_policy": job.frozen_policy,
            "counts": ({
                "status": counts.status,
                "unavailable_reason": counts.unavailable_reason,
                "coverage": counts.coverage,
                "e0_n": counts.e0_n,
                "e_n": counts.e_n,
                "known_incorrect_n": counts.known_incorrect_n,
                "unknown_n": counts.unknown_n,
                "unscorable_in_e0": counts.unscorable_in_e0,
                "tp": counts.tp,
                "fp": counts.fp,
                "fn": counts.fn,
                "tn": counts.tn,
                "precision": counts.precision,
                "recall": counts.recall,
                "confusion_ids": counts.confusion_ids,
            } if counts else None),
            "workload_curve": class_similarity_workload_curve(analysis.items),
            "precision_recall_curve": precision_recall,
        }

    def class_similarity_protocol_key(job: _ClassSimilarityJob) -> str:
        prepared = job.prepared
        return class_similarity_score_protocol_key(
            method_version="class_topk_margin_v1", k=prepared.k,
            model=prepared.model, weights_id="unknown",
            recipe=prepared.embedding_recipe, analysis_split=prepared.analysis_split,
        )

    def class_similarity_policy_for_job(job: _ClassSimilarityJob, policy: dict):
        requested = parse_class_similarity_policy(policy)
        if job.evaluation and job.evaluation.get("purpose") == "heldout":
            if not job.frozen_policy:
                raise HTTPException(status_code=409, detail="Heldout policy is unavailable; restore a valid tuning point.")
            frozen = parse_class_similarity_policy(job.frozen_policy.get("policy"))
            if requested != frozen:
                raise HTTPException(status_code=409, detail="Heldout threshold is locked to the saved operating point.")
            return frozen
        return requested

    @app.post("/api/v1/class-similarity/jobs/{job_id}/evaluation/template")
    def download_class_similarity_evaluation_template(
        job_id: str, request: ClassSimilarityEvaluationTemplateRequest,
    ) -> Response:
        job = current_class_similarity_job(job_id, verify_sources=True)
        prepared = job.prepared
        if request.scope == "selected":
            selected = set(request.selected_ids)
            ids = [record_id for record_id in prepared.record_ids
                   if record_id in selected and not record_id.startswith("invalid:")]
            if len(ids) != len(selected):
                raise HTTPException(status_code=422, detail="Selection contains unavailable records.")
            method = "React panel selection (manual sample; not random or population-wide)"
        else:
            ids = [record_id for record_id, eligible in zip(prepared.record_ids, prepared.eligibility)
                   if eligible and not record_id.startswith("invalid:")]
            method = "Full eligible Visualize population"
        payload = class_similarity_evaluation_template(
            frozen_ids=ids, records=prepared.records, record_ids=prepared.record_ids,
            labels=prepared.effective_label, snapshot_key=prepared.source_snapshot_key,
            purpose=request.purpose, selection_method=method,
            evaluation_id=f"eval-{prepared.analysis_key[:8]}-{request.purpose}",
            level=str(job.result.get("unit") or "image"),
        )
        return Response(
            content=payload, media_type="application/json",
            headers={"Content-Disposition": 'attachment; filename="class_similarity_evaluation.json"'},
        )

    @app.put("/api/v1/class-similarity/jobs/{job_id}/evaluation")
    def import_class_similarity_evaluation(
        job_id: str, request: ClassSimilarityEvaluationRequest,
    ) -> dict:
        job = current_class_similarity_job(job_id, verify_sources=True)
        prepared = job.prepared
        snapshot = {
            "snapshot_key": prepared.source_snapshot_key,
            "original_labels": {record_id: label for record_id, label in
                                 zip(prepared.record_ids, prepared.effective_label)},
        }
        try:
            evaluation = validate_class_similarity_manifest(
                request.manifest, snapshot, job.analysis.items,
            )
            parse_class_similarity_policy(request.policy)
            level = str(job.result.get("unit") or "image")
            if evaluation.get("purpose") == "heldout":
                frozen = job.frozen_policy
                if not frozen:
                    raise ClassSimilarityError("Heldout review requires a saved operating point.")
                tuning = job.tuning_evaluation
                if not tuning or tuning.get("purpose") != "tuning":
                    raise ClassSimilarityError("Heldout review requires a validated tuning set.")
                frozen_policy = frozen.get("policy") or {}
                tuning_mask = class_similarity_candidate_mask(job.analysis.items, frozen_policy)
                tuning_counts = evaluate_class_similarity_threshold(
                    job.analysis.items, tuning_mask, tuning,
                    source_verified=prepared.source_verified,
                )
                record_by_id = {record_id: prepared.records[index]
                                for index, record_id in enumerate(prepared.record_ids)}
                heldout_ids = list(evaluation.get("frozen_ids") or [])
                heldout_groups = [class_similarity_source_group_id(record_by_id[record_id], level)
                                  for record_id in heldout_ids]
                validate_class_similarity_heldout(
                    frozen, analysis_key=prepared.analysis_key,
                    score_protocol_key=class_similarity_protocol_key(job),
                    heldout_ids=heldout_ids, heldout_groups=heldout_groups,
                    tuning_complete=(tuning_counts.status == "ready"),
                )
                if set(heldout_ids) & job.heldout_used_ids:
                    raise ClassSimilarityError("Heldout IDs were already evaluated in this session.")
                if set(heldout_groups) & job.heldout_used_groups:
                    raise ClassSimilarityError("Heldout source groups were already evaluated in this session.")
                effective_policy = frozen_policy
            else:
                effective_policy = request.policy
        except ClassSimilarityError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        with app.state.lock:
            job.evaluation = evaluation
            if evaluation.get("purpose") == "heldout":
                ids = list(evaluation.get("frozen_ids") or [])
                groups = [class_similarity_source_group_id(record_by_id[record_id], level)
                          for record_id in ids]
                job.heldout_used_ids.update(ids)
                job.heldout_used_groups.update(groups)
            else:
                job.tuning_evaluation = evaluation
                if job.frozen_policy and job.frozen_policy.get("tuning_evaluation_key") != evaluation.get("truth_digest"):
                    job.frozen_policy = None
                    job.heldout_used_ids.clear()
                    job.heldout_used_groups.clear()
        return class_similarity_evaluation_payload(job, effective_policy)

    @app.post("/api/v1/class-similarity/jobs/{job_id}/operating-point")
    def save_class_similarity_operating_point(
        job_id: str, request: ClassSimilarityOperatingPointRequest,
    ) -> dict:
        job = current_class_similarity_job(job_id, verify_sources=True)
        prepared = job.prepared
        evaluation = job.tuning_evaluation
        if not evaluation or evaluation.get("purpose") != "tuning":
            raise HTTPException(status_code=409, detail="Import a tuning review set before saving an operating point.")
        try:
            policy = parse_class_similarity_policy(request.policy)
            mask = class_similarity_candidate_mask(job.analysis.items, policy)
            counts = evaluate_class_similarity_threshold(
                job.analysis.items, mask, evaluation,
                source_verified=prepared.source_verified,
            )
            if counts.status != "ready":
                raise ClassSimilarityError("The tuning review set must have complete binary verdicts before saving.")
            record_by_id = {record_id: prepared.records[index]
                            for index, record_id in enumerate(prepared.record_ids)}
            tuning_ids = list(evaluation.get("frozen_ids") or [])
            level = str(job.result.get("unit") or "image")
            tuning_groups = [class_similarity_source_group_id(record_by_id[record_id], level)
                             for record_id in tuning_ids]
            preview = class_similarity_preview_key(
                prepared.analysis_key, policy, evaluation.get("truth_digest"),
            )
            frozen = make_class_similarity_operating_point(
                policy=policy, analysis_key=prepared.analysis_key,
                score_protocol_key=class_similarity_protocol_key(job),
                tuning_evaluation_key=evaluation.get("truth_digest"),
                tuning_ids=tuning_ids, tuning_group_ids=tuning_groups,
                policy_id=preview[:12], created_at=datetime.now(timezone.utc).isoformat(),
            )
        except ClassSimilarityError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        with app.state.lock:
            job.frozen_policy = frozen
            job.heldout_used_ids.clear()
            job.heldout_used_groups.clear()
        return {"frozen_policy": frozen, **class_similarity_evaluation_payload(job, policy.__dict__)}

    @app.post("/api/v1/class-similarity/jobs/{job_id}/evaluation/preview")
    def preview_class_similarity_evaluation(
        job_id: str, request: ClassSimilarityEvaluationPreviewRequest,
    ) -> dict:
        job = current_class_similarity_job(job_id)
        try:
            policy = class_similarity_policy_for_job(job, request.policy)
            return class_similarity_evaluation_payload(job, policy.__dict__)
        except HTTPException:
            raise
        except ClassSimilarityError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/v1/class-similarity/jobs/{job_id}/report")
    def download_class_similarity_report(job_id: str, request: ClassSimilarityReportRequest) -> Response:
        job = current_class_similarity_job(job_id, verify_sources=True)
        prepared = job.prepared
        analysis = job.analysis
        try:
            policy = class_similarity_policy_for_job(job, request.policy)
            mask = class_similarity_candidate_mask(analysis.items, policy)
            counts = evaluate_class_similarity_threshold(
                analysis.items, mask, job.evaluation,
                source_verified=prepared.source_verified,
            ) if job.evaluation else None
            preview = class_similarity_preview_key(
                prepared.analysis_key, policy,
                job.evaluation.get("evaluation_key") if job.evaluation else None,
            )
            csv_bytes, json_bytes = export_class_similarity_report(
                analysis, prepared.records, scope=request.scope,
                local_selected_ids=request.selected_ids,
                committed_preview=policy, evaluation=job.evaluation,
                evaluation_counts=counts, prepared=prepared,
                level=str(job.result.get("unit") or "image"),
                analysis_key=prepared.analysis_key, preview_key=preview,
                frozen_policy=job.frozen_policy, label_status=prepared.label_status,
            )
        except ClassSimilarityError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        content, media_type, filename = (
            (csv_bytes, "text/csv; charset=utf-8", "class_similarity.csv")
            if request.format == "csv" else
            (json_bytes, "application/json", "class_similarity.json")
        )
        return Response(content=content, media_type=media_type,
                        headers={"Content-Disposition": f'attachment; filename="{filename}"'})

    def public_diagnostic_reference(
        context: dict,
        *,
        current_run_id: str | None = None,
        check_run: bool = False,
    ) -> dict:
        status = "current"
        reason = "The selected record still matches its Visualize source."
        if check_run and current_run_id != context["run_id"]:
            status = "incompatible"
            reason = "Visualize produced a different run; this reference remains historical."
        else:
            source_path = Path(context["_source_path"])
            expected_hash = context.get("source_sha256")
            try:
                actual_hash = _sha256_file(source_path) if source_path.is_file() else None
            except OSError:
                actual_hash = None
            if not expected_hash or actual_hash != expected_hash:
                status = "stale"
                reason = (
                    "The source image is missing or its SHA-256 changed after the Visualize run."
                )
        return {
            key: context[key]
            for key in (
                "context_id", "run_id", "record_index", "filename", "label", "split",
                "unit", "model_id", "object_index", "bbox", "source_sha256",
            )
        } | {"status": status, "reason": reason}

    @app.post("/api/v1/diagnostic-references", status_code=201)
    def create_diagnostic_reference(request: CreateDiagnosticReferenceRequest) -> dict:
        with app.state.lock:
            run = app.state.runs.get(request.run_id)
            if run is None:
                raise HTTPException(status_code=404, detail="Run not found")
            if request.run_id != app.state.current_run_id:
                raise HTTPException(status_code=409, detail={
                    "code": "INCOMPATIBLE_DIAGNOSTIC_RUN",
                    "message": "The selected Visualize run is no longer current.",
                    "request_id": uuid.uuid4().hex,
                })
            records = run.get("records", [])
            paths = run.get("image_paths", [])
            source_hashes = run.get("_source_sha256", [])
            if request.record_index >= len(records) or request.record_index >= len(paths):
                raise HTTPException(status_code=422, detail={
                    "code": "INVALID_RECORD_INDEX",
                    "message": "The selected record is not part of this Visualize run.",
                    "request_id": uuid.uuid4().hex,
                })
            if request.model_id not in run.get("models", []):
                raise HTTPException(status_code=422, detail={
                    "code": "MODEL_NOT_IN_RUN",
                    "message": "The selected model is not part of this Visualize run.",
                    "request_id": uuid.uuid4().hex,
                })
            record = dict(records[request.record_index])
            source_path = Path(paths[request.record_index]).expanduser().resolve()
            source_hash = (
                str(source_hashes[request.record_index])
                if request.record_index < len(source_hashes) else None
            )
        context_id = uuid.uuid4().hex
        context = {
            "context_id": context_id,
            "run_id": request.run_id,
            "record_index": request.record_index,
            "filename": str(record.get("filename", source_path.name)),
            "label": str(record.get("label", "")),
            "split": str(record.get("split", "")),
            "unit": str(run.get("unit", "image")),
            "model_id": request.model_id,
            "object_index": record.get("obj_index"),
            "bbox": record.get("bbox"),
            "source_sha256": source_hash,
            "_source_path": str(source_path),
        }
        with app.state.lock:
            app.state.diagnostic_references[context_id] = context
        return public_diagnostic_reference(context)

    @app.get("/api/v1/diagnostic-references/{context_id}")
    def get_diagnostic_reference(
        context_id: str,
        current_run_id: str | None = None,
    ) -> dict:
        with app.state.lock:
            context = app.state.diagnostic_references.get(context_id)
            actual_run_id = app.state.current_run_id
            if context is None:
                raise HTTPException(status_code=404, detail="Diagnostic reference not found")
        if current_run_id is None:
            checked_run_id = actual_run_id
        elif current_run_id == actual_run_id:
            checked_run_id = actual_run_id
        else:
            checked_run_id = ""
        return public_diagnostic_reference(
            context,
            current_run_id=checked_run_id,
            check_run=True,
        )

    def diagnostic_run_sources_current(run: dict) -> bool:
        paths = run.get("image_paths", [])
        expected_hashes = run.get("_source_sha256", [])
        if not paths or len(paths) != len(expected_hashes):
            return False
        try:
            digests = {}
            for path, expected in zip(paths, expected_hashes, strict=True):
                resolved = Path(path).resolve(strict=True)
                if resolved not in digests:
                    digests[resolved] = _sha256_file(resolved)
                if digests[resolved] != expected:
                    return False
            return True
        except OSError:
            return False

    @app.post("/api/v1/runs/{run_id}/label-quality")
    def create_label_quality_result(run_id: str, request: CreateLabelQualityRequest) -> dict:
        return label_quality_result(run_id, request, validate_images=True)

    def label_quality_result(run_id: str, request: CreateLabelQualityRequest, *, validate_images: bool) -> dict:
        with app.state.lock:
            run = app.state.runs.get(run_id)
            if run is None:
                raise HTTPException(status_code=404, detail="Run not found")
            if app.state.current_run_id != run_id:
                raise HTTPException(status_code=409, detail={
                    "code": "STALE_LABEL_QUALITY_RUN",
                    "message": "This Visualize run is no longer current. Run Visualize again before label review.",
                    "request_id": uuid.uuid4().hex,
                })
            label_version = int(run.get("_cleanlab_label_version", 0))
            cache_key = (run_id, request.model_id, request.k, label_version)
            cached = app.state.label_quality_results.get(cache_key)
            raw_by_model = app.state.raw_embeddings.get(run_id, {})
            raw_embeddings = raw_by_model.get(request.model_id)
            records = [dict(record) for record in run.get("records", [])]
            run_snapshot = dict(run)
            unit = str(run.get("unit") or "image")
            model_id = request.model_id
        if len(records) != len(run_snapshot.get("image_paths", [])):
            raise HTTPException(status_code=409, detail={
                "code": "LABEL_QUALITY_SOURCE_IDENTITY_INCOMPLETE",
                "message": "The run's records and source images are no longer aligned.",
                "request_id": uuid.uuid4().hex,
            })
        if raw_embeddings is None:
            raise HTTPException(status_code=404, detail="Model embeddings are not available for this run")
        labels = np.asarray([str(record.get("label") or "") for record in records])
        if len(records) < 3 or len(set(labels.tolist())) < 2:
            raise HTTPException(status_code=422, detail={
                "code": "LABEL_QUALITY_DATA_INSUFFICIENT",
                "message": "At least three records from two classes are required for label-quality review.",
                "request_id": uuid.uuid4().hex,
            })
        embeddings = np.asarray(raw_embeddings, dtype=np.float32)
        if (
            embeddings.ndim != 2
            or embeddings.shape[0] != len(records)
            or not np.isfinite(embeddings).all()
        ):
            raise HTTPException(status_code=409, detail={
                "code": "LABEL_QUALITY_EMBEDDINGS_INVALID",
                "message": "The run's original high-dimensional features are incomplete or invalid.",
                "request_id": uuid.uuid4().hex,
            })
        if validate_images and not diagnostic_run_sources_current(run_snapshot):
            raise HTTPException(status_code=409, detail={
                "code": "STALE_LABEL_QUALITY_SOURCE",
                "message": "A source image changed after this Visualize run. Run Visualize again before label review.",
                "request_id": uuid.uuid4().hex,
            })
        if cached is not None:
            with app.state.lock:
                current = app.state.runs.get(run_id)
                still_current = (
                    app.state.current_run_id == run_id
                    and current is run
                    and int(current.get("_cleanlab_label_version", 0)) == label_version
                )
            if not still_current:
                raise HTTPException(status_code=409, detail={
                    "code": "STALE_LABEL_QUALITY_SOURCE",
                    "message": "Labels changed after this Visualize run. Run the analysis again before reviewing labels.",
                    "request_id": uuid.uuid4().hex,
                })
            return cached

        try:
            from object_eval import neighbor_confusion

            result = neighbor_confusion(embeddings, labels, k=request.k, include_neighbors=True)
        except Exception as exc:
            logger.exception("LV label-quality analysis failed")
            raise HTTPException(status_code=422, detail={
                "code": "LABEL_QUALITY_ANALYSIS_FAILED",
                "message": "The label-quality analysis could not be completed. Check the local worker log and retry.",
                "request_id": uuid.uuid4().hex,
            }) from exc

        with app.state.lock:
            still_current = app.state.current_run_id == run_id
        if not still_current or (validate_images and not diagnostic_run_sources_current(run_snapshot)):
            raise HTTPException(status_code=409, detail={
                "code": "STALE_LABEL_QUALITY_SOURCE",
                "message": "Visualize changed or a source image changed during label review. Run Visualize again.",
                "request_id": uuid.uuid4().hex,
            })

        candidates = sorted(
            (item for item in result["per_object"] if item["mismatch"]),
            key=lambda item: (-float(item["suggested_frac"]), int(item["idx"])),
        )
        full_candidates = []
        for item in candidates:
            index = int(item["idx"])
            record = records[index]
            full_candidates.append({
                "index": index,
                "filename": str(record.get("filename") or Path(run_snapshot["image_paths"][index]).name),
                "own": str(item["own"]),
                "suggested": str(item["suggested"]),
                "suggested_frac": float(item["suggested_frac"]),
                "own_frac": float(item["own_frac"]),
                "disagreement": float(item["disagreement"]),
                "bbox": record.get("bbox"),
                "obj_index": record.get("obj_index"),
                "_neighbor_indices": [int(value) for value in result["neighbor_indices"][index]],
            })
        public_candidates = [
            {key: value for key, value in item.items() if not key.startswith("_")}
            for item in full_candidates[:30]
        ]
        response = {
            "run_id": run_id,
            "model_id": model_id,
            "unit": unit,
            "k": int(request.k),
            "record_count": len(records),
            "classes": [str(value) for value in result["classes"]],
            "confusion": np.asarray(result["confusion"], dtype=np.float64).tolist(),
            "counts": np.asarray(result["counts"], dtype=np.int64).tolist(),
            "mismatch_count": len(candidates),
            "candidates": public_candidates,
        }
        with app.state.lock:
            current = app.state.runs.get(run_id)
            still_current = (
                app.state.current_run_id == run_id
                and current is run
                and int(current.get("_cleanlab_label_version", 0)) == label_version
            )
            if still_current:
                # Concurrent misses must publish one matching summary/ranking pair.
                if cache_key in app.state.label_quality_results:
                    return app.state.label_quality_results[cache_key]
                app.state.label_quality_results[cache_key] = response
                app.state.label_quality_full_candidates[cache_key] = full_candidates
        if not still_current:
            raise HTTPException(status_code=409, detail={
                "code": "STALE_LABEL_QUALITY_SOURCE",
                "message": "Visualize labels changed during label-quality analysis. Run Visualize again before reviewing labels.",
                "request_id": uuid.uuid4().hex,
            })
        return response

    def cleanlab_review_store() -> CleanLabReviewStore:
        with app.state.lock:
            store = app.state.cleanlab_review_store
            if store is None:
                store = CleanLabReviewStore(cleanlab_database_path())
                app.state.cleanlab_review_store = store
            return store

    register_exports(app, cleanlab_review_store, _resolve_nativeapp_folder_list)
    from cleanlab_unified import register_unified
    register_unified(app, cleanlab_review_store, _resolve_nativeapp_folder_list)
    register_model_jobs(app, has_active_job, cleanlab_review_store)

    def cleanlab_current_candidates(run_id: str, model_id: str, source: str, version: str | None):
        if source == "oof":
            with app.state.lock:
                ranking = verify_ranking(app.state, run_id, model_id, version)
                run_snapshot = copy.deepcopy(app.state.runs[run_id])
            identity = review_identity(run_snapshot)
            if not identity or identity["snapshot_id"] != ranking["snapshot_id"]:
                raise stale_source()
            identity["ranking_id"] = version
            identity["algorithm_version"] = ranking["algorithm_version"]
            records = run_snapshot["records"]
            quality = {"classes": sorted({row["label"] for row in records}), "k": 0}
            candidates = []
            for item in ranking["candidates"]:
                record = records[item["index"]]
                candidates.append({**item, "filename": record["filename"], "obj_index": record.get("obj_index"),
                                   "bbox": record.get("bbox"), "split": record["split"]})
            return quality, run_snapshot, candidates, identity

        multi = source in ("consensus", "consensus_adaptive")
        with app.state.lock:
            model_ids = sorted(app.state.raw_embeddings.get(run_id, {})) if multi else [model_id]
        if multi and len(model_ids) < 2:
            raise HTTPException(422, detail="Select at least two models and run analysis again.")
        if model_id not in model_ids:
            raise HTTPException(404, detail="Model embeddings are not available for this run")
        try:
            # Validate images and annotations once for the shared snapshot below.
            qualities = {
                model: label_quality_result(
                    run_id, CreateLabelQualityRequest(model_id=model, k=10), validate_images=False,
                )
                for model in model_ids
            }
            quality = qualities[model_id]
        except HTTPException as exc:
            detail = exc.detail if isinstance(exc.detail, dict) else {}
            if detail.get("code") == "STALE_LABEL_QUALITY_SOURCE":
                raise HTTPException(status_code=409, detail={
                    "code": "CLEANLAB_STALE_SOURCE",
                    "message": "An image changed after this Visualize run. Run the analysis again before reviewing labels.",
                    "request_id": uuid.uuid4().hex,
                }) from exc
            raise
        with app.state.lock:
            run = app.state.runs.get(run_id)
            if run is None or app.state.current_run_id != run_id:
                raise HTTPException(status_code=409, detail={
                    "code": "CLEANLAB_STALE_RUN",
                    "message": "Visualize changed. Run the analysis again before reviewing labels.",
                    "request_id": uuid.uuid4().hex,
                })
            run_snapshot = copy.deepcopy(run)
            label_version = int(run_snapshot.get("_cleanlab_label_version", 0))
            raw = app.state.raw_embeddings[run_id]
            if multi and sorted(raw) != model_ids:
                raise stale_source()
            rankings = {}
            features = {}
            for model in model_ids:
                key = (run_id, model, 10, label_version)
                if app.state.label_quality_results.get(key) is not qualities[model]:
                    raise HTTPException(status_code=409, detail="The label ranking changed. Reload the list.")
                features[model] = raw[model]
                rankings[model] = app.state.label_quality_full_candidates.get(key)
        if any(rows is None for rows in rankings.values()):
            raise HTTPException(status_code=409, detail={
                "code": "CLEANLAB_CANDIDATES_UNAVAILABLE",
                "message": "The full candidate ranking is unavailable. Re-run label-quality analysis.",
                "request_id": uuid.uuid4().hex,
            })
        identity = review_identity(run_snapshot)
        if identity is None:
            raise HTTPException(status_code=409, detail={
                "code": "CLEANLAB_STALE_SOURCE",
                "message": "An image, annotation, or class mapping changed after this Visualize run. Run the analysis again.",
                "request_id": uuid.uuid4().hex,
            })
        fingerprints = {
            model: hashlib.sha256(np.ascontiguousarray(values, dtype=np.float32)).hexdigest()
            for model, values in features.items()
        }
        full_candidates = rankings[model_id]
        if source != "knn":
            full_candidates, priority = prioritize(model_id, source, qualities, rankings)
            quality = {**quality, "priority": priority}
            identity["algorithm_version"] = PRIORITY_VERSION
        ranking = {
            "version": 1 if source == "knn" else PRIORITY_VERSION,
            "snapshot_id": identity["snapshot_id"], "model_id": model_id,
            "ranking_source": source, "k": quality["k"],
            "features": fingerprints[model_id] if source == "knn" else fingerprints,
            "candidates": full_candidates,
        }
        identity["ranking_id"] = hashlib.sha256(json.dumps(
            ranking, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
        ).encode()).hexdigest()
        return quality, run_snapshot, full_candidates, identity

    def cleanlab_valid_labels(run_snapshot: dict, quality: dict) -> list[str]:
        source_labels = [str(value) for value in run_snapshot.get("class_names", [])]
        if not source_labels:
            return [str(value) for value in quality.get("classes", [])]
        allowed = set(source_labels)
        if len(allowed) != len(source_labels) or any(not name.strip() for name in allowed):
            return []
        for record in run_snapshot.get("records", []):
            label = str(record.get("label") or "")
            if label not in allowed:
                return []
            class_id = record.get("class_id")
            if run_snapshot.get("unit") == "object" and class_id is not None:
                if (type(class_id) is not int or not 0 <= class_id < len(source_labels)
                        or source_labels[class_id] != label):
                    return []
        return source_labels

    @app.get("/api/v1/runs/{run_id}/cleanlab/candidates")
    def cleanlab_candidates(
        run_id: str,
        model_id: str = Query(min_length=1, max_length=128),
        offset: int = Query(default=0, ge=0),
        limit: int = Query(default=30, ge=1, le=30),
        status: str | None = None,
        own: str | None = Query(default=None, max_length=256),
        suggested: str | None = Query(default=None, max_length=256),
        q: str | None = Query(default=None, max_length=256),
        after_rank: int | None = Query(default=None, ge=0),
        anchor_rank: int | None = Query(default=None, ge=1),
        ranking_source: RankingSource = "knn",
        ranking_id: str | None = Query(default=None, min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$"),
    ) -> dict:
        quality, run_snapshot, full_candidates, identity = cleanlab_current_candidates(
            run_id, model_id, ranking_source, ranking_id)
        store = cleanlab_review_store()
        try:
            saved, revisions = store.snapshot_state(identity["snapshot_id"])
        except (sqlite3.Error, OSError) as exc:
            logger.exception("LV CleanLab review store could not be read")
            raise HTTPException(status_code=500, detail={
                "code": "CLEANLAB_STORE_UNAVAILABLE",
                "message": "The local review store could not be read. Retry the request.",
                "request_id": uuid.uuid4().hex,
            }) from exc
        valid_statuses = {"unreviewed", "accept_suggestion", "keep_original", "relabel", "defer", "exclude"}
        if status is not None and status not in valid_statuses:
            raise HTTPException(status_code=422, detail="Unknown CleanLab review status.")
        record_ids = {index: record_id for record_id, index in identity["record_ids"].items()}
        ranking_current = identity["ranking_id"]
        if ranking_id is not None and ranking_id != ranking_current:
            raise HTTPException(status_code=409, detail={
                "code": "CLEANLAB_STALE_RANKING", "message": "This CleanLab ranking has changed. Reload the candidate list.",
                "request_id": uuid.uuid4().hex,
            })
        labels = [str(record.get("label") or "") for record in run_snapshot["records"]]
        indexed_candidates = []
        counts = {key: 0 for key in ("unreviewed", "accept_suggestion", "keep_original", "relabel", "defer", "exclude")}
        for rank, item in enumerate(full_candidates, start=1):
            record_id = record_ids.get(int(item["index"]))
            if record_id is None:
                raise HTTPException(status_code=409, detail={
                    "code": "CLEANLAB_SOURCE_IDENTITY_INCOMPLETE",
                    "message": "A candidate does not have a stable source identity. Run Visualize again.",
                    "request_id": uuid.uuid4().hex,
                })
            review = saved.get(record_id)
            review_status = review["decision"] if review else "unreviewed"
            counts[review_status] += 1
            voters = item.get("_neighbor_indices", [])
            vote_counts: dict[str, int] = {}
            for voter_index in voters:
                label = labels[int(voter_index)]
                vote_counts[label] = vote_counts.get(label, 0) + 1
            highest = max(vote_counts.values(), default=0)
            top_labels = [label for label, vote_count in vote_counts.items() if vote_count == highest]
            consensus = "tie" if len(top_labels) > 1 else (
                "majority" if highest > len(voters) / 2 else "weak"
            )
            indexed_candidates.append({
                **{key: value for key, value in item.items() if not key.startswith("_")},
                "record_id": record_id,
                "review": review,
                "rank": rank,
                "record_revision": revisions.get(record_id, 0),
                **({"consensus": consensus} if ranking_source != "oof" else {}),
            })
        ranking_total = len(indexed_candidates)
        filtered = [item for item in indexed_candidates if (
            (status is None or (item["review"]["decision"] if item["review"] else "unreviewed") == status)
            and (own is None or item["own"] == own)
            and (suggested is None or item["suggested"] == suggested)
            and (q is None or q.casefold() in item["filename"].casefold())
        )]
        first_unreviewed = next((index for index, item in enumerate(filtered)
                                 if item["review"] is None), None)
        next_unreviewed = None
        if after_rank is not None:
            next_unreviewed = next((index for index, item in enumerate(filtered)
                                    if item["rank"] > after_rank and item["review"] is None), None)
            if next_unreviewed is None:
                next_unreviewed = next((index for index, item in enumerate(filtered)
                                        if item["review"] is None), None)
        valid_labels = cleanlab_valid_labels(run_snapshot, quality)
        candidates = filtered[offset:offset + limit]
        return {
            "snapshot_id": identity["snapshot_id"],
            "unit": run_snapshot.get("unit", "image"),
            "ranking_source": ranking_source,
            "ranking_id": ranking_current,
            **({"priority": quality["priority"]} if "priority" in quality else {}),
            "ranking_total": ranking_total,
            "counts": counts,
            "total": len(filtered),
            "offset": offset,
            "limit": limit,
            "first_unreviewed_offset": first_unreviewed,
            "next_unreviewed_offset": next_unreviewed,
            "anchor_offset": None if anchor_rank is None else sum(row["rank"] < anchor_rank for row in filtered),
            "classes": quality["classes"],
            "valid_labels": valid_labels,
            "candidates": candidates,
        }

    @app.get("/api/v1/runs/{run_id}/cleanlab/evidence/{record_id}")
    def cleanlab_evidence(
        run_id: str, record_id: str,
        model_id: str = Query(min_length=1, max_length=128),
        snapshot_id: str = Query(min_length=64, max_length=64),
        ranking_id: str = Query(min_length=64, max_length=64),
        ranking_source: RankingSource = "knn",
    ) -> dict:
        quality, run_snapshot, full_candidates, identity = cleanlab_current_candidates(
            run_id, model_id, ranking_source, ranking_id)
        if snapshot_id != identity["snapshot_id"]:
            raise HTTPException(status_code=409, detail={"code": "CLEANLAB_STALE_SOURCE", "message": "The source snapshot changed."})
        if identity["ranking_id"] != ranking_id:
            raise HTTPException(status_code=409, detail={"code": "CLEANLAB_STALE_RANKING", "message": "The CleanLab ranking changed."})
        index = identity["record_ids"].get(record_id)
        candidate = next((item for item in full_candidates if int(item["index"]) == index), None)
        if index is None or candidate is None:
            raise HTTPException(status_code=404, detail="CleanLab candidate not found")
        with app.state.lock:
            embeddings = app.state.raw_embeddings.get(run_id, {}).get(model_id)
        if embeddings is None:
            raise HTTPException(status_code=404, detail="Model embeddings are not available for this run")
        features = np.asarray(embeddings, dtype=np.float32)
        norms = np.linalg.norm(features, axis=1, keepdims=True)
        normalized = np.divide(features, np.maximum(norms, 1e-12), out=np.zeros_like(features), where=np.isfinite(norms))
        similarities = normalized @ normalized[index]
        if ranking_source == "oof":
            # The model may flag a record with no kNN mismatch. Retrieve its own
            # nearest examples without using the kNN candidate list as a filter.
            similarities[index] = -np.inf
            neighbors = np.argsort(-similarities)[:min(10, len(features) - 1)].tolist()
        else:
            neighbors = [int(value) for value in candidate.get("_neighbor_indices", [])]
        neighbor_set = set(neighbors)
        record_ids = identity["record_ids"]
        index_record_ids = {value: key for key, value in record_ids.items()}
        paths = [Path(value).resolve(strict=False) for value in run_snapshot["image_paths"]]
        labels = [str(record.get("label") or "") for record in run_snapshot["records"]]
        valid_labels = cleanlab_valid_labels(run_snapshot, quality)
        vote_counts = {label: 0 for label in valid_labels}
        for voter in neighbors:
            vote_counts[labels[voter]] = vote_counts.get(labels[voter], 0) + 1
        highest = max(vote_counts.values(), default=0)
        leaders = [label for label, count in vote_counts.items() if count == highest and count > 0]
        consensus = "tie" if len(leaders) > 1 else ("majority" if highest > len(neighbors) / 2 else "weak")

        def example(item_index: int, in_vote: bool) -> dict:
            record = run_snapshot["records"][item_index]
            return {
                "record_id": index_record_ids[item_index], "index": item_index,
                "filename": str(record.get("filename") or paths[item_index].name),
                "obj_index": record.get("obj_index"), "label": labels[item_index],
                "bbox": record.get("bbox") if run_snapshot.get("unit") == "object" else None,
                "cosine": float(similarities[item_index]), "in_vote": in_vote,
                "same_image": paths[item_index] == paths[index],
            }

        def closest(label: str) -> list[dict]:
            ordered = sorted(
                (item_index for item_index, item_label in enumerate(labels)
                 if item_label == label and item_index != index),
                key=lambda item_index: (-float(similarities[item_index]), item_index),
            )[:5]
            return [example(item_index, item_index in neighbor_set) for item_index in ordered]

        voters = [example(item_index, True) for item_index in neighbors]
        store = cleanlab_review_store()
        saved, revisions = store.snapshot_state(snapshot_id, record_id)
        return {
            "snapshot_id": snapshot_id, "ranking_id": ranking_id,
            "record_id": record_id, "record_revision": revisions.get(record_id, 0),
            "review": saved.get(record_id), "effective_k": len(neighbors), "vote_counts": vote_counts,
            "consensus": consensus, "voters": voters,
            "own_examples": closest(str(candidate["own"])),
            "suggested_examples": closest(str(candidate["suggested"])),
        }

    def cleanlab_evidence_blocker(run: dict, index: int) -> str | None:
        try:
            source = safe_open_image(Path(run["image_paths"][index]))
            if source is None:
                return "source_image_unavailable"
            source.close()
        except (OSError, ValueError):
            return "source_image_unavailable"
        if run.get("unit") == "object":
            try:
                x, y, w, h = map(float, run["records"][index]["bbox"])
                # Six-decimal YOLO: a rounded center plus half a rounded size
                # can move an edge by up to 0.5e-6 + 0.25e-6. Keep the source unchanged.
                edge_tolerance = 0.75e-6
                if not all(
                    0 <= center <= 1 and 0 < size <= 1
                    and center - size / 2 >= -edge_tolerance
                    and center + size / 2 <= 1 + edge_tolerance
                    for center, size in ((x, w), (y, h))
                ):
                    return "target_box_invalid"
            except (KeyError, ValueError, TypeError, OverflowError):
                return "target_box_invalid"
        return None

    @app.put("/api/v1/runs/{run_id}/cleanlab/reviews/{record_id}")
    def save_cleanlab_review(
        run_id: str,
        record_id: str,
        request: CleanLabReviewSaveRequest,
    ) -> dict:
        if not re.fullmatch(r"[0-9a-f]{64}", record_id):
            raise HTTPException(status_code=404, detail="CleanLab candidate not found")
        quality, run_snapshot, full_candidates, identity = cleanlab_current_candidates(
            run_id, request.model_id, request.ranking_source, request.ranking_id)
        if request.snapshot_id != identity["snapshot_id"]:
            raise HTTPException(status_code=409, detail={
                "code": "CLEANLAB_STALE_SNAPSHOT",
                "message": "The source snapshot changed. Run Visualize again before saving this review.",
                "request_id": uuid.uuid4().hex,
            })
        current_ranking_id = identity["ranking_id"]
        if (request.ranking_id is not None or request.ranking_source != "knn") and request.ranking_id != current_ranking_id:
            raise HTTPException(status_code=409, detail={
                "code": "CLEANLAB_STALE_RANKING", "message": "This CleanLab ranking has changed. Reload the candidate before saving.",
                "request_id": uuid.uuid4().hex,
            })
        index = identity["record_ids"].get(record_id)
        candidate = next((item for item in full_candidates if int(item["index"]) == index), None)
        if candidate is None or index is None:
            raise HTTPException(status_code=404, detail="CleanLab candidate not found")
        if cleanlab_evidence_blocker(run_snapshot, index):
            raise HTTPException(status_code=422, detail="Check the source image and target box before saving.")
        original_label = str(run_snapshot["records"][index].get("label") or "")
        if request.suggested_label != candidate["suggested"]:
            raise HTTPException(status_code=409, detail={
                "code": "CLEANLAB_SUGGESTION_CHANGED",
                "message": "The suggested class changed. Reload the candidate before saving.",
                "request_id": uuid.uuid4().hex,
            })
        has_label = "label" in request.model_fields_set
        if request.decision == "accept_suggestion":
            if has_label:
                raise HTTPException(status_code=422, detail="Only relabel may include a label.")
            votes = {str(run_snapshot["records"][int(voter)].get("label") or "")
                     for voter in candidate.get("_neighbor_indices", [])}
            vote_counts = {label: sum(
                1 for voter in candidate.get("_neighbor_indices", [])
                if str(run_snapshot["records"][int(voter)].get("label") or "") == label
            ) for label in votes}
            max_votes = max(vote_counts.values(), default=0)
            if request.ranking_source != "oof" and sum(1 for value in vote_counts.values() if value == max_votes) > 1:
                raise HTTPException(status_code=422, detail="A tied neighbor vote cannot be accepted directly.")
            resolved_label = str(candidate["suggested"])
        elif request.decision == "keep_original":
            if has_label:
                raise HTTPException(status_code=422, detail="Only relabel may include a label.")
            resolved_label = original_label
        elif request.decision == "defer":
            if has_label:
                raise HTTPException(status_code=422, detail="Only relabel may include a label.")
            resolved_label = None
        elif request.decision == "exclude":
            if has_label:
                raise HTTPException(status_code=422, detail="Only relabel may include a label.")
            resolved_label = None
        else:
            valid_labels = cleanlab_valid_labels(run_snapshot, quality)
            if not has_label or not request.label or request.label not in valid_labels:
                raise HTTPException(status_code=422, detail="Choose a valid class to relabel this candidate.")
            if request.label == original_label:
                raise HTTPException(status_code=422, detail="Relabel must use a class different from the current label.")
            resolved_label = request.label

        with app.state.lock:
            current_run = app.state.runs.get(run_id)
            if app.state.current_run_id != run_id or current_run is None:
                raise HTTPException(status_code=409, detail={
                    "code": "CLEANLAB_STALE_RUN",
                    "message": "Visualize changed before the decision could be saved. Run the analysis again.",
                    "request_id": uuid.uuid4().hex,
                })
            current_identity = review_identity(current_run)
            if current_identity is None or current_identity["snapshot_id"] != request.snapshot_id:
                raise HTTPException(status_code=409, detail={
                    "code": "CLEANLAB_STALE_SOURCE",
                    "message": "An image, annotation, or class mapping changed before the decision could be saved.",
                    "request_id": uuid.uuid4().hex,
                })
            try:
                if request.ranking_source == "oof":
                    verify_ranking(app.state, run_id, request.model_id, request.ranking_id, writing=True)
                saved = cleanlab_review_store().save(
                    snapshot_id=request.snapshot_id,
                    record_id=record_id,
                    expected_revision=request.expected_revision,
                    operation_id=request.operation_id,
                    decision=request.decision,
                    original_label=original_label,
                    suggested_label=request.suggested_label,
                    resolved_label=resolved_label,
                    model_id=request.model_id,
                    k=int(quality["k"]),
                    ranking_source=request.ranking_source,
                    ranking_id=request.ranking_id,
                    label_quality=candidate.get("label_quality"),
                    suggested_score=candidate.get("suggested_score"),
                    algorithm_version=identity.get("algorithm_version"),
                )
            except CleanLabStoreConflict as exc:
                raise HTTPException(status_code=409, detail={
                    "code": "CLEANLAB_REVIEW_CONFLICT",
                    "message": str(exc),
                    "current": exc.current,
                    "request_id": uuid.uuid4().hex,
                }) from exc
            except (sqlite3.Error, OSError) as exc:
                logger.exception("LV CleanLab review store could not be updated")
                raise HTTPException(status_code=500, detail={
                    "code": "CLEANLAB_STORE_UNAVAILABLE",
                    "message": "The local review store could not be updated. Your draft is still available to retry.",
                    "request_id": uuid.uuid4().hex,
                }) from exc
        return {"review": saved}

    @app.get("/api/v1/runs/{run_id}/cleanlab/reviews")
    def cleanlab_reviews(run_id: str, snapshot_id: str = Query(min_length=64, max_length=64),
                         offset: int = Query(default=0, ge=0), limit: int = Query(default=30, ge=1, le=100)) -> dict:
        with app.state.lock:
            current = app.state.runs.get(run_id)
            if current is None or app.state.current_run_id != run_id:
                raise HTTPException(status_code=409, detail={"code": "CLEANLAB_STALE_RUN", "message": "Run Visualize again."})
            run_snapshot = copy.deepcopy(current)
        identity = review_identity(run_snapshot)
        if identity is None or identity["snapshot_id"] != snapshot_id:
            raise HTTPException(status_code=409, detail={"code": "CLEANLAB_STALE_SOURCE", "message": "The source snapshot changed."})
        try:
            rows, total = cleanlab_review_store().list_changed(snapshot_id, offset, limit)
        except (sqlite3.Error, OSError) as exc:
            raise HTTPException(status_code=500, detail={"code": "CLEANLAB_STORE_UNAVAILABLE", "message": "The local review store could not be read."}) from exc
        index_by_id = identity["record_ids"]
        for row in rows:
            index = index_by_id.get(row["record_id"])
            if index is None:
                raise HTTPException(status_code=409, detail={"code": "CLEANLAB_SOURCE_IDENTITY_INCOMPLETE", "message": "A historical record is no longer in the source."})
            record = run_snapshot["records"][index]
            row.update({"filename": str(record.get("filename") or Path(run_snapshot["image_paths"][index]).name),
                        "index": index, "obj_index": record.get("obj_index")})
        return {"snapshot_id": snapshot_id, "offset": offset, "limit": limit, "total": total, "items": rows}

    @app.get("/api/v1/runs/{run_id}/cleanlab/reviews/{record_id}/history")
    def cleanlab_review_history(run_id: str, record_id: str, snapshot_id: str = Query(min_length=64, max_length=64)) -> dict:
        with app.state.lock:
            current = app.state.runs.get(run_id)
            if current is None or app.state.current_run_id != run_id:
                raise HTTPException(status_code=409, detail={"code": "CLEANLAB_STALE_RUN", "message": "Run Visualize again."})
            run_snapshot = copy.deepcopy(current)
        identity = review_identity(run_snapshot)
        if identity is None or identity["snapshot_id"] != snapshot_id:
            raise HTTPException(status_code=409, detail={"code": "CLEANLAB_STALE_SOURCE", "message": "The source snapshot changed."})
        index = identity["record_ids"].get(record_id)
        if index is None:
            raise HTTPException(status_code=404, detail="CleanLab record not found")
        store = cleanlab_review_store()
        try:
            history = store.history(snapshot_id, record_id)
            current_revision = history[0]["revision"] if history else 0
        except (sqlite3.Error, OSError) as exc:
            raise HTTPException(status_code=500, detail={"code": "CLEANLAB_STORE_UNAVAILABLE", "message": "The local review history could not be read."}) from exc
        for item in history:
            item["can_restore"] = item["revision"] < current_revision and item["restorable"]
        if history and history[-1]["revision"] == 1:
            history.append({"record_id": record_id, "revision": 0, "action": "initial_unreviewed", "decision": None,
                            "original_label": str(run_snapshot["records"][index].get("label") or ""),
                            "suggested_label": "", "resolved_label": None, "model_id": "", "k": 10,
                            "updated_at": None, "ranking_source": "knn", "batch_id": None,
                            "restorable": True, "can_restore": True})
            history.sort(key=lambda item: item["revision"], reverse=True)
        return {"snapshot_id": snapshot_id, "record_id": record_id,
                "record_revision": current_revision, "history": history}

    @app.post("/api/v1/runs/{run_id}/cleanlab/reviews/{record_id}/restore")
    def restore_cleanlab_review(run_id: str, record_id: str, request: CleanLabRestoreRequest) -> dict:
        if not re.fullmatch(r"[0-9a-f]{64}", record_id):
            raise HTTPException(status_code=404, detail="CleanLab record not found")
        with app.state.lock:
            current = app.state.runs.get(run_id)
            if current is None or app.state.current_run_id != run_id:
                raise HTTPException(status_code=409, detail={"code": "CLEANLAB_STALE_RUN", "message": "Run Visualize again."})
            run_snapshot = copy.deepcopy(current)
        identity = review_identity(run_snapshot)
        if identity is None or identity["snapshot_id"] != request.snapshot_id:
            raise HTTPException(status_code=409, detail={"code": "CLEANLAB_STALE_SOURCE", "message": "The source snapshot changed."})
        index = identity["record_ids"].get(record_id)
        if index is None:
            raise HTTPException(status_code=404, detail="CleanLab record not found")
        record = run_snapshot["records"][index]
        try:
            with app.state.lock:
                current = app.state.runs.get(run_id)
                verified = review_identity(current) if current and app.state.current_run_id == run_id else None
                if not verified or verified["snapshot_id"] != request.snapshot_id:
                    raise HTTPException(status_code=409, detail="The source snapshot changed before saving.")
                review, revision = cleanlab_review_store().restore(
                    snapshot_id=request.snapshot_id, record_id=record_id,
                    expected_revision=request.expected_revision, target_revision=request.target_revision,
                    operation_id=request.operation_id, original_label=str(record.get("label") or ""),
                )
        except CleanLabStoreConflict as exc:
            raise HTTPException(status_code=409, detail={"code": "CLEANLAB_REVIEW_CONFLICT", "message": str(exc),
                                                          "current": exc.current}) from exc
        except (sqlite3.Error, OSError) as exc:
            raise HTTPException(status_code=500, detail={"code": "CLEANLAB_STORE_UNAVAILABLE", "message": "The local review store could not be updated."}) from exc
        return {"review": review, "record_revision": revision}

    def cleanlab_batch_plan(run_id: str, request: CleanLabBatchPreviewRequest) -> tuple[dict, list[dict]]:
        if request.ranking_source == "oof" and request.decision == "accept_suggestion":
            raise HTTPException(status_code=422, detail="Accept model suggestions one at a time.")
        quality, run_snapshot, full_candidates, identity = cleanlab_current_candidates(
            run_id, request.model_id, request.ranking_source, request.ranking_id)
        if request.snapshot_id != identity["snapshot_id"]:
            raise HTTPException(status_code=409, detail={"code": "CLEANLAB_STALE_SOURCE", "message": "The source snapshot changed."})
        if identity["ranking_id"] != request.ranking_id:
            raise HTTPException(status_code=409, detail={"code": "CLEANLAB_STALE_RANKING", "message": "Reload the candidate list."})
        if request.decision == "relabel" and not request.label:
            raise HTTPException(status_code=422, detail="A shared target class is required for batch relabel.")
        if request.decision != "relabel" and "label" in request.model_fields_set:
            raise HTTPException(status_code=422, detail="Only batch relabel may include a target class.")
        valid_labels = cleanlab_valid_labels(run_snapshot, quality)
        if request.label is not None and request.label not in valid_labels:
            raise HTTPException(status_code=422, detail="Choose a valid class for batch relabel.")
        if len({item.record_id for item in request.items}) != len(request.items):
            raise HTTPException(status_code=422, detail="A batch cannot contain duplicate records.")
        identity_by_index = {index: record_id for record_id, index in identity["record_ids"].items()}
        candidate_by_id = {
            identity_by_index.get(int(candidate["index"])): candidate
            for candidate in full_candidates
        }
        store = cleanlab_review_store()
        plan_items = []
        commit_items = []
        reviews, revisions = store.snapshot_state(identity["snapshot_id"])
        for requested in request.items:
            candidate = candidate_by_id.get(requested.record_id)
            if candidate is None:
                blocker = "not_a_current_candidate"
                item_index = identity["record_ids"].get(requested.record_id)
            else:
                blocker = None
                item_index = int(candidate["index"])
            if item_index is None:
                raise HTTPException(status_code=404, detail="A batch record does not belong to the current source.")
            record = run_snapshot["records"][item_index]
            review = reviews.get(requested.record_id)
            revision = revisions.get(requested.record_id, 0)
            path = Path(run_snapshot["image_paths"][item_index])
            blocker = blocker or cleanlab_evidence_blocker(run_snapshot, item_index)
            if review is not None:
                blocker = blocker or "already_reviewed"
            if revision != requested.expected_revision:
                blocker = blocker or "revision_changed"
            if candidate is not None and requested.suggested_label != candidate["suggested"]:
                blocker = blocker or "suggestion_changed"
            if request.decision == "accept_suggestion" and candidate is not None:
                voters = candidate.get("_neighbor_indices", [])
                labels = [str(run_snapshot["records"][int(voter)].get("label") or "") for voter in voters]
                votes = max((labels.count(label) for label in set(labels)), default=0)
                if votes <= len(voters) / 2:
                    blocker = blocker or "neighbor_consensus_not_majority"
            original = str(record.get("label") or "")
            if request.decision == "relabel" and request.label == original:
                blocker = blocker or "target_matches_original"
            suggested = str(candidate["suggested"]) if candidate is not None else requested.suggested_label
            resolved = (
                suggested if request.decision == "accept_suggestion" else
                original if request.decision == "keep_original" else
                request.label if request.decision == "relabel" else None
            )
            plan_items.append({
                "record_id": requested.record_id, "index": item_index,
                "filename": str(record.get("filename") or path.name), "obj_index": record.get("obj_index"),
                "before_label": original, "suggested_label": suggested,
                "decision": request.decision, "resolved_label": resolved,
                "expected_revision": revision, "blocker": blocker,
            })
            if blocker is None:
                commit_items.append({
                    "record_id": requested.record_id, "expected_revision": revision,
                    "decision": request.decision, "original_label": original,
                    "suggested_label": suggested, "resolved_label": resolved,
                    "model_id": request.model_id, "k": int(quality["k"]),
                    "ranking_source": request.ranking_source,
                    "ranking_id": identity["ranking_id"],
                    "label_quality": candidate.get("label_quality"),
                    "suggested_score": candidate.get("suggested_score"),
                    "algorithm_version": identity.get("algorithm_version"),
                })
        body = request.model_dump(mode="json", exclude_none=True)
        canonical = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        request_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return ({
            "snapshot_id": request.snapshot_id, "model_id": request.model_id,
            "ranking_source": request.ranking_source, "ranking_id": identity["ranking_id"],
            "decision": request.decision, "unit": run_snapshot.get("unit", "image"),
            "items": plan_items,
            "blockers": [{"record_id": item["record_id"], "reason": item["blocker"]}
                         for item in plan_items if item["blocker"]],
            "can_commit": all(item["blocker"] is None for item in plan_items),
            "request_hash": request_hash,
        }, commit_items)

    @app.post("/api/v1/runs/{run_id}/cleanlab/batch/preview")
    def preview_cleanlab_batch(run_id: str, request: CleanLabBatchPreviewRequest) -> dict:
        plan, commit_items = cleanlab_batch_plan(run_id, request)
        preview_id = uuid.uuid4().hex
        plan["preview_id"] = preview_id
        with app.state.lock:
            app.state.cleanlab_batch_previews[preview_id] = {
                "run_id": run_id, "request": request.model_dump(mode="json", exclude_none=True),
                "plan": copy.deepcopy(plan), "commit_items": commit_items,
            }
        return {key: value for key, value in plan.items() if key != "request_hash"}

    @app.post("/api/v1/runs/{run_id}/cleanlab/batch/commit")
    def commit_cleanlab_batch(run_id: str, request: CleanLabBatchCommitRequest) -> dict:
        if request.ranking_source == "oof" and request.decision == "accept_suggestion":
            raise HTTPException(status_code=422, detail="Accept model suggestions one at a time.")
        with app.state.lock:
            preview = app.state.cleanlab_batch_previews.get(request.preview_id)
        if preview is None or preview["run_id"] != run_id:
            raise HTTPException(status_code=409, detail={"code": "CLEANLAB_BATCH_PREVIEW_EXPIRED", "message": "Create a new batch preview before committing."})
        if request.decision != "relabel" and "label" in request.model_fields_set:
            raise HTTPException(status_code=422, detail="Only relabel may include a label.")
        normalized = request.model_dump(mode="json", exclude={"preview_id", "operation_id"}, exclude_none=True)
        if normalized != preview["request"]:
            raise HTTPException(status_code=409, detail={"code": "CLEANLAB_BATCH_PREVIEW_CHANGED", "message": "The batch request differs from its preview."})
        try:
            replay = cleanlab_review_store().replay_batch(request.operation_id, preview["plan"]["request_hash"])
        except CleanLabStoreConflict as exc:
            raise HTTPException(status_code=409, detail={"code": "CLEANLAB_BATCH_CONFLICT", "message": str(exc)}) from exc
        except (sqlite3.Error, OSError) as exc:
            raise HTTPException(status_code=500, detail={"code": "CLEANLAB_STORE_UNAVAILABLE", "message": "The local review store could not be read."}) from exc
        if replay is not None:
            _, _, _, identity = cleanlab_current_candidates(
                run_id, request.model_id, request.ranking_source, request.ranking_id)
            if identity["snapshot_id"] != request.snapshot_id:
                raise HTTPException(status_code=409, detail={"code": "CLEANLAB_STALE_SOURCE", "message": "The source snapshot changed."})
            if identity["ranking_id"] != request.ranking_id:
                raise HTTPException(status_code=409, detail={"code": "CLEANLAB_STALE_RANKING", "message": "The ranking changed."})
            return replay
        if not preview["plan"]["can_commit"]:
            raise HTTPException(status_code=409, detail={"code": "CLEANLAB_BATCH_BLOCKED", "message": "Resolve every blocked record before committing."})
        rechecked, commit_items = cleanlab_batch_plan(run_id, CleanLabBatchPreviewRequest.model_validate(normalized))
        if not rechecked["can_commit"] or rechecked["request_hash"] != preview["plan"]["request_hash"]:
            raise HTTPException(status_code=409, detail={"code": "CLEANLAB_BATCH_STALE", "message": "A record or its source changed after preview."})
        batch_id = uuid.uuid4().hex
        try:
            with app.state.lock:
                current = app.state.runs.get(run_id)
                verified = review_identity(current) if current and app.state.current_run_id == run_id else None
                if not verified or verified["snapshot_id"] != request.snapshot_id:
                    raise HTTPException(status_code=409, detail="The source snapshot changed before saving.")
                if request.ranking_source == "oof":
                    verify_ranking(app.state, run_id, request.model_id, request.ranking_id, writing=True)
                result = cleanlab_review_store().save_batch(
                    snapshot_id=request.snapshot_id, batch_id=batch_id, operation_id=request.operation_id,
                    request_hash=preview["plan"]["request_hash"], items=commit_items,
                )
        except CleanLabStoreConflict as exc:
            raise HTTPException(status_code=409, detail={"code": "CLEANLAB_BATCH_CONFLICT", "message": str(exc)}) from exc
        except (sqlite3.Error, OSError) as exc:
            logger.exception("LV CleanLab batch write failed")
            raise HTTPException(status_code=500, detail={"code": "CLEANLAB_STORE_UNAVAILABLE", "message": "The batch was rolled back. Retry with the same operation ID."}) from exc
        return result

    def diagnostic_head_key(run_id: str, run: dict, model_id: str, resolution: int) -> str:
        policy = dict(run.get("object_policy") or {})
        payload = {
            "run_id": run_id,
            "source_sha256": run.get("_source_sha256", []),
            "model_id": model_id,
            "unit": run.get("unit", "image"),
            "resolution": resolution,
            "pooling": str(policy.get("head") or "cls"),
            "object_policy": policy if run.get("unit") == "object" else None,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()

    def diagnostic_head_summary(head_entry: dict, context: dict, *, reused: bool) -> dict:
        from dino_head import predict_head

        head = head_entry["head"]
        diagnostics = dict(head.get("explain_diagnostics") or {})
        index = int(context["record_index"])
        vectors = np.asarray(head_entry["embeddings"], dtype=np.float32)
        predicted, confidence, _ = predict_head(head, vectors[index:index + 1])
        source_id = f"{context.get('source_sha256')}:{context.get('object_index') if context.get('object_index') is not None else ''}"
        return {
            "status": "ready",
            "resolution": head_entry["resolution"],
            "model_id": head_entry["model_id"],
            "unit": head_entry["unit"],
            "pooling": head_entry["pooling"],
            "classes": [str(value) for value in (head_entry["head"].get("classes") or [])],
            "training_samples": int(head_entry["embeddings"].shape[0]),
            "embedding_dim": int(head_entry["embeddings"].shape[1]),
            "oof_available": bool(diagnostics.get("available")),
            "oof_balanced_accuracy": diagnostics.get("balanced_accuracy"),
            "oof_macro_f1": diagnostics.get("macro_f1"),
            "oof_samples": diagnostics.get("n_samples"),
            "oof_folds": diagnostics.get("n_splits"),
            "oof_reason": diagnostics.get("reason"),
            "oof_limitations": diagnostics.get("limitations"),
            "oof_per_class": diagnostics.get("per_class", {}),
            "sample_oof": diagnostics.get("samples", {}).get(source_id),
            "predicted_class": str(predicted[0]),
            "predicted_probability": float(confidence[0]),
            "actual_class": context.get("label", ""),
            "probability_calibrated": head.get("temperature") is not None,
            "reused": reused,
        }

    def diagnostic_head_state(
        context_id: str,
        current_run_id: str | None,
        resolution: int,
    ) -> dict:
        with app.state.lock:
            context = app.state.diagnostic_references.get(context_id)
            if context is None:
                raise HTTPException(status_code=404, detail="Diagnostic reference not found")
            run = app.state.runs.get(context["run_id"])
            if run is None:
                return {"status": "stale", "resolution": resolution, "reason": "The Visualize run is no longer available."}
            actual_run_id = app.state.current_run_id
            requested_run_id = actual_run_id if current_run_id is None else current_run_id
            if requested_run_id != actual_run_id or context["run_id"] != actual_run_id:
                return {"status": "incompatible", "resolution": resolution, "reason": "Visualize produced a different run."}
            ref_status = public_diagnostic_reference(context)
            if ref_status["status"] != "current":
                return {"status": "stale", "resolution": resolution, "reason": "The selected source image changed or is unavailable."}
            key = diagnostic_head_key(context["run_id"], run, context["model_id"], resolution)
            head_entry = app.state.diagnostic_heads.get(key)
        if head_entry is None:
            return {"status": "not_ready", "resolution": resolution, "reason": "No matching exact-resolution head has been prepared."}
        return diagnostic_head_summary(head_entry, context, reused=True)

    @app.get("/api/v1/diagnostic-references/{context_id}/heads/{resolution}")
    def get_diagnostic_head_status(
        context_id: str,
        resolution: str,
        current_run_id: str | None = None,
    ) -> dict:
        try:
            parsed_resolution = int(resolution)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="Unsupported classifier head resolution") from exc
        if parsed_resolution not in {168, 196, 224, 280, 336, 392, 448}:
            raise HTTPException(status_code=422, detail="Unsupported classifier head resolution")
        return diagnostic_head_state(context_id, current_run_id, parsed_resolution)

    @app.post("/api/v1/diagnostic-references/{context_id}/heads")
    def build_diagnostic_head(
        context_id: str,
        request: CreateDiagnosticHeadRequest,
    ) -> dict:
        with app.state.lock:
            context = app.state.diagnostic_references.get(context_id)
            if context is None:
                raise HTTPException(status_code=404, detail="Diagnostic reference not found")
            if request.current_run_id != context["run_id"] or app.state.current_run_id != context["run_id"]:
                raise HTTPException(status_code=409, detail={
                    "code": "INCOMPATIBLE_DIAGNOSTIC_RUN",
                    "message": "The diagnostics reference belongs to a different Visualize run.",
                    "request_id": uuid.uuid4().hex,
                })
            run = app.state.runs.get(context["run_id"])
            raw_by_model = app.state.raw_embeddings.get(context["run_id"], {})
            raw_embeddings = raw_by_model.get(context["model_id"])
            if run is None:
                raise HTTPException(status_code=409, detail={
                    "code": "STALE_DIAGNOSTIC_RUN",
                    "message": "The Visualize run is no longer available.",
                    "request_id": uuid.uuid4().hex,
                })
            run_snapshot = dict(run)
            records = [dict(record) for record in run.get("records", [])]
            paths = [Path(item) for item in run.get("image_paths", [])]
            run_id = context["run_id"]
            model_id = context["model_id"]
            resolution = request.resolution
            unit = str(run.get("unit", "image"))
            pooling = str((run.get("object_policy") or {}).get("head") or "cls")
            key = diagnostic_head_key(run_id, run, model_id, resolution)
            existing = app.state.diagnostic_heads.get(key)
        if not diagnostic_run_sources_current(run_snapshot):
            raise HTTPException(status_code=409, detail={
                "code": "STALE_DIAGNOSTIC_SOURCE",
                "message": "A source image changed or is unavailable; create a new Visualize run before preparing a head.",
                "request_id": uuid.uuid4().hex,
            })
        if existing is not None:
            return diagnostic_head_summary(existing, context, reused=True)
        if len(records) < 2 or len(paths) != len(records) or len({str(item.get("label") or "") for item in records}) < 2:
            raise HTTPException(status_code=422, detail={
                "code": "DIAGNOSTIC_HEAD_DATA_INSUFFICIENT",
                "message": "At least two readable records from two classes are required to prepare a classifier head.",
                "request_id": uuid.uuid4().hex,
            })

        try:
            from dino_head import evaluate_head_oof, train_head

            policy = dict(run_snapshot.get("object_policy") or {})
            keep_aspect = unit == "object"

            def exact_model_loader(selected_model: str, **_kwargs):
                if diagnostic_model_loader is not None:
                    return diagnostic_model_loader(selected_model, resolution, keep_aspect, pooling)
                if unit == "object" and object_model_loader is not None:
                    return object_model_loader(
                        selected_model,
                        keep_aspect=keep_aspect,
                        target_res=resolution,
                        head=pooling,
                    )
                if has_custom_model_loader:
                    if resolution != 224:
                        raise ValueError(
                            "The host has no resolution-aware diagnostics model loader."
                        )
                    return loader(selected_model)
                return load_model(
                    selected_model,
                    keep_aspect=keep_aspect,
                    target_res=resolution,
                    head=pooling,
                )

            if unit == "object":
                from object_eval import embed_objects

                object_records = [
                    {
                        "image_path": paths[index],
                        "bbox": record.get("bbox"),
                        "obj_index": record.get("obj_index", index),
                    }
                    for index, record in enumerate(records)
                ]
                exact_policy = {
                    **policy,
                    "target_res": resolution,
                    "head": pooling,
                }
                embeddings, _short_px = embed_objects(
                    object_records,
                    model_id,
                    exact_policy,
                    cache_path=None,
                    model_loader=exact_model_loader,
                )
            elif resolution == 224 and raw_embeddings is not None:
                embeddings = np.asarray(raw_embeddings, dtype=np.float32)
            else:
                embed_fn = exact_model_loader(
                    model_id,
                    keep_aspect=False,
                    target_res=resolution,
                    head=pooling,
                )
                embeddings = np.stack([
                    np.asarray(embed_fn(path), dtype=np.float32) for path in paths
                ])
            embeddings = np.asarray(embeddings, dtype=np.float32)
            labels = np.asarray([str(record.get("label") or "") for record in records])
            if embeddings.ndim != 2 or embeddings.shape[0] != len(labels) or not np.isfinite(embeddings).all():
                raise ValueError("The selected model returned invalid embeddings.")
            head = train_head(embeddings, labels)
            head["explain_diagnostics"] = evaluate_head_oof(
                embeddings,
                labels,
                source_ids=[
                    f"{run.get('_source_sha256', [])[index]}:{record.get('obj_index', '')}"
                    for index, record in enumerate(records)
                ],
            )
            head["provenance"] = {
                "run_id": run_id,
                "model_id": model_id,
                "unit": unit,
                "pooling": pooling,
                "target_res": resolution,
                "source_fingerprint": key,
                "exact_resolution": True,
                "resolution_mode": "exact_head",
            }
            checkpoint = None
            if model_loader is None and object_model_loader is None and diagnostic_model_loader is None:
                from dino_explain import _resolve_checkpoint

                try:
                    checkpoint = _resolve_checkpoint(model_id, None)
                except Exception:
                    # The head itself can still be retained from already computed
                    # Visualize features. Explanation preflight will refuse Grad-CAM
                    # until the model identity can be established.
                    checkpoint = None
            # An injected host/test embedder does not currently publish a weight
            # identity, so it must not be represented as the default DINO checkpoint.
            from dino_explain import checkpoint_identity
            head["explain_provenance"] = {
                "model_id": model_id,
                "checkpoint_id": checkpoint_identity(checkpoint),
                "embedding_dim": int(embeddings.shape[1]),
                "keep_aspect": keep_aspect,
                "target_res": resolution,
                "pooling": pooling,
                "l2norm": bool(head.get("l2norm", True)),
                "scope": "object_crop" if unit == "object" else "whole_image",
                "pad": float(policy.get("pad", 0.12)) if unit == "object" else None,
            }
            entry = {
                "head": head,
                "embeddings": embeddings,
                "resolution": resolution,
                "model_id": model_id,
                "unit": unit,
                "pooling": pooling,
            }
            if not diagnostic_run_sources_current(run_snapshot):
                raise RuntimeError("A source image changed while the classifier head was being prepared.")
        except Exception as exc:
            logger.exception("LV diagnostics classifier head preparation failed")
            raise HTTPException(status_code=422, detail={
                "code": "DIAGNOSTIC_HEAD_BUILD_FAILED",
                "message": "The exact-resolution classifier head could not be prepared. Check the local model and dataset, then retry.",
                "request_id": uuid.uuid4().hex,
            }) from exc
        with app.state.lock:
            if app.state.current_run_id != run_id:
                raise HTTPException(status_code=409, detail={
                    "code": "INCOMPATIBLE_DIAGNOSTIC_RUN",
                    "message": "Visualize changed while the classifier head was being prepared.",
                    "request_id": uuid.uuid4().hex,
                })
            stored = app.state.diagnostic_heads.setdefault(key, entry)
        return diagnostic_head_summary(stored, context, reused=stored is not entry)

    @app.post("/api/v1/diagnostic-references/{context_id}/explanations")
    def create_diagnostic_explanation(
        context_id: str,
        request: CreateDiagnosticExplanationRequest,
    ) -> dict:
        with app.state.lock:
            context = app.state.diagnostic_references.get(context_id)
            if context is None:
                raise HTTPException(status_code=404, detail="Diagnostic reference not found")
            run = app.state.runs.get(context["run_id"])
            if run is None:
                raise HTTPException(status_code=409, detail={
                    "code": "STALE_DIAGNOSTIC_RUN",
                    "message": "The Visualize run is no longer available.",
                    "request_id": uuid.uuid4().hex,
                })
            if request.current_run_id != context["run_id"] or app.state.current_run_id != context["run_id"]:
                raise HTTPException(status_code=409, detail={
                    "code": "INCOMPATIBLE_DIAGNOSTIC_RUN",
                    "message": "The diagnostics reference belongs to a different Visualize run.",
                    "request_id": uuid.uuid4().hex,
                })
            if public_diagnostic_reference(context)["status"] != "current":
                raise HTTPException(status_code=409, detail={
                    "code": "STALE_DIAGNOSTIC_SOURCE",
                    "message": "The selected source image changed or is unavailable.",
                    "request_id": uuid.uuid4().hex,
                })
            record_index = int(context["record_index"])
            records = run.get("records", [])
            paths = run.get("image_paths", [])
            if record_index >= len(records) or record_index >= len(paths):
                raise HTTPException(status_code=409, detail={
                    "code": "STALE_DIAGNOSTIC_RUN",
                    "message": "The selected record is no longer part of this Visualize run.",
                    "request_id": uuid.uuid4().hex,
                })
            model_id = str(context["model_id"])
            resolution = int(request.resolution)
            key = diagnostic_head_key(context["run_id"], run, model_id, resolution)
            head_entry = app.state.diagnostic_heads.get(key)
            record = dict(records[record_index])
            source_path = Path(paths[record_index])
            expected_hash = context.get("source_sha256")
            run_snapshot = dict(run)

        unit = str(context.get("unit") or "image")
        embedding_scope = "object_crop" if unit == "object" else "whole_image"
        scope = request.scope or embedding_scope
        if (scope == "object_crop" and unit != "object") or (request.method == "gradcam" and scope != embedding_scope):
            raise HTTPException(status_code=422, detail={
                "code": "INCOMPATIBLE_DIAGNOSTIC_SCOPE",
                "message": "This analysis scope does not match the selected record or classifier head.",
                "request_id": uuid.uuid4().hex,
            })
        if request.method == "gradcam" and head_entry is None:
            raise HTTPException(status_code=409, detail={
                "code": "DIAGNOSTIC_HEAD_NOT_READY",
                "message": "Prepare the exact-resolution classifier head before running an explanation.",
                "request_id": uuid.uuid4().hex,
            })
        try:
            image = safe_open_image(source_path)
            if image is None:
                raise ValueError("The selected source image cannot be read.")
            original_size = image.size
            policy = dict(run_snapshot.get("object_policy") or {})
            compatible_head = head_entry if scope == embedding_scope else None
            pooling = str(policy.get("head") or "cls") if scope == "object_crop" else "cls"
            if compatible_head is not None:
                pooling = str(compatible_head["pooling"])
            crop_bbox_px = None
            pad = None
            input_image = image
            keep_aspect = False
            if scope == "object_crop":
                bbox = context.get("bbox")
                if not isinstance(bbox, (tuple, list)) or len(bbox) != 4:
                    raise ValueError("The selected object has no valid bounding box.")
                from object_eval import _adaptive_pad_px
                from interaction import bbox_to_pixels, crop_bbox

                pad = float(policy.get("pad", 0.12))
                pad_px = _adaptive_pad_px(bbox, *image.size, pad)
                crop_bbox_px = bbox_to_pixels(*bbox, *image.size, pad_px=pad_px)
                input_image = crop_bbox(image, *bbox, pad_px=pad_px)
                keep_aspect = True

            from dino_explain import (
                ExplainRequest,
                _resolve_checkpoint,
                attention_map,
                get_explainer,
                checkpoint_identity,
            )

            checkpoint = _resolve_checkpoint(model_id, None)
            explainer, checkpoint = get_explainer(
                model_id, checkpoint, head=pooling,
            )
            checkpoint_id = checkpoint_identity(checkpoint)
            source_id = f"{expected_hash}:{record.get('obj_index', '')}"
            explain_request = ExplainRequest(
                image=input_image,
                source_id=source_id,
                scope=scope,
                model_id=model_id,
                checkpoint_path=checkpoint,
                keep_aspect=keep_aspect,
                target_res=resolution,
                pooling=pooling,
                method=request.attention_method,
                head_index=request.head_index,
                original_size=original_size,
                crop_bbox_px=crop_bbox_px,
                pad=pad,
            )
            payload = {
                "status": "ready",
                "run_id": context["run_id"],
                "context_id": context_id,
                "record_index": record_index,
                "resolution": resolution,
                "model_id": model_id,
                "unit": unit,
                "scope": scope,
                "embedding_scope": embedding_scope,
                "preprocessing": {
                    "original_size": list(original_size), "crop_bbox_px": crop_bbox_px,
                    "keep_aspect": keep_aspect, "pad": pad, "pooling": pooling,
                    "checkpoint_id": checkpoint_id,
                },
                "classes": [], "predicted_class": None, "predicted_probability": None,
                "class_probabilities": [],
                "warning": "Patch evidence is a coarse model explanation, not a defect mask or pixel-accurate localization.",
            }
            if compatible_head is not None:
                stored_head = compatible_head["head"]
                provenance = stored_head.get("explain_provenance") or {}
                if request.method == "gradcam" or provenance.get("checkpoint_id") == checkpoint_id:
                    from dino_head import predict_head

                    embeddings = np.asarray(compatible_head["embeddings"], dtype=np.float32)
                    if record_index >= len(embeddings):
                        raise ValueError("The prepared head does not contain the selected record.")
                    predicted, confidence, probabilities = predict_head(stored_head, embeddings[record_index:record_index + 1])
                    classes = [str(value) for value in stored_head.get("classes", [])]
                    payload.update({
                        "classes": classes, "predicted_class": str(predicted[0]),
                        "predicted_probability": float(confidence[0]),
                        "probability_calibrated": stored_head.get("temperature") is not None,
                        "class_probabilities": [
                            {"class_name": name, "probability": float(probabilities[0][index])}
                            for index, name in enumerate(classes)
                        ],
                    })
            if request.method == "attention":
                result = attention_map(
                    explain_request,
                    explainer=explainer,
                )
                display_scores = np.asarray(result.display_patch_scores, dtype=np.float32)
                score_mode = "positive"
                payload.update({
                    "method": "attention",
                    "attention_method": result.method,
                    "attribution_method": None,
                    "grid": list(result.grid),
                    "patch_size": int(result.patch_size),
                    "raw_scores": np.asarray(result.raw_patch_scores, dtype=np.float32).tolist(),
                    "warnings": list(result.warnings),
                })
            else:
                from gradcam_explain import target_positive_norm, token_gradcam_map

                result = token_gradcam_map(
                    explain_request,
                    compatible_head["head"],
                    target_class=request.target_class,
                    explainer=explainer,
                    attribution_method=request.attribution_method,
                )
                raw_scores = np.asarray(result.raw_patch_scores, dtype=np.float32)
                score_mode = request.display_mode
                gradcam_views = {
                    "signed": np.asarray(result.display_patch_scores, dtype=np.float32),
                    "positive": target_positive_norm(raw_scores),
                }
                display_scores = gradcam_views[score_mode]
                payload.update({
                    "method": "gradcam",
                    "attention_method": None,
                    "attribution_method": result.attribution_method,
                    "grid": list(result.grid),
                    "patch_size": int(result.patch_size),
                    "raw_scores": raw_scores.tolist(),
                    "target_class": result.target_class,
                    "target_score": float(result.target_score),
                    "reference_class": result.reference_class,
                    "predicted_class": result.predicted_class,
                    "predicted_probability": float(result.predicted_probability),
                    "runner_up_class": result.runner_up_class,
                    "runner_up_probability": float(result.runner_up_probability),
                    "probability_margin": float(result.probability_margin),
                    "target_probability": float(result.target_probability),
                    "reference_probability": float(result.reference_probability),
                    "is_predicted_target": bool(result.is_predicted_target),
                    "positive_mass": float(result.positive_mass),
                    "negative_mass": float(result.negative_mass),
                    "faithfulness": result.faithfulness,
                    "head_diagnostics": result.head_diagnostics,
                    "sample_oof": result.sample_oof,
                    "warnings": list(result.warnings),
                })
            from explanation_render import export_png_bytes, render_overlay

            cmap = "blue_white_red" if request.method == "gradcam" else "viridis"

            def render_view(mode: str, scores: np.ndarray) -> dict:
                def overlay_png(alpha: float) -> str:
                    overlay = render_overlay(result.input_image, scores, alpha=alpha, cmap=cmap, signed=mode == "signed")
                    return base64.b64encode(export_png_bytes(overlay)).decode("ascii")

                return {
                    "score_mode": mode,
                    "display_scores": scores.tolist(),
                    "overlay_png_base64": overlay_png(0.45),
                    "overlay_full_strength_png_base64": overlay_png(1.0),
                }

            payload.update(render_view(score_mode, display_scores))
            if request.method == "gradcam":
                alternate_mode = "positive" if score_mode == "signed" else "signed"
                payload["alternate_view"] = render_view(alternate_mode, gradcam_views[alternate_mode])
            payload.update({
                "source_sha256": expected_hash,
                "input_size": list(result.input_image.size),
                "timing_s": getattr(result, "timing_s", None),
                "cls_mass": getattr(result, "cls_mass", None),
                "model_input_png_base64": base64.b64encode(
                    export_png_bytes(result.input_image)
                ).decode("ascii"),
            })
            try:
                source_is_current = (
                    source_path.is_file()
                    and bool(expected_hash)
                    and _sha256_file(source_path) == expected_hash
                )
            except OSError:
                source_is_current = False
            if not source_is_current:
                raise HTTPException(status_code=409, detail={
                    "code": "STALE_DIAGNOSTIC_SOURCE",
                    "message": "The selected source image changed while the explanation was running.",
                    "request_id": uuid.uuid4().hex,
                })
            with app.state.lock:
                if app.state.current_run_id != context["run_id"]:
                    raise HTTPException(status_code=409, detail={
                        "code": "INCOMPATIBLE_DIAGNOSTIC_RUN",
                        "message": "Visualize changed while the explanation was running.",
                        "request_id": uuid.uuid4().hex,
                    })
            return payload
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("LV diagnostics explanation failed")
            code = "DIAGNOSTIC_EXPLANATION_FAILED"
            message = ("The explanation could not be generated. Check the exact-resolution head and local DINO model, then retry."
                       if request.method == "gradcam" else "Attention could not be generated. Check the installed local DINO model, then retry.")
            if isinstance(exc, ValueError) and str(exc) and not any(
                token in str(exc).lower() for token in ("path", "directory", "checkpoint")
            ):
                message = str(exc)
            raise HTTPException(status_code=422, detail={
                "code": code,
                "message": message,
                "request_id": uuid.uuid4().hex,
            }) from exc

    def curation_store_error() -> HTTPException:
        logger.exception("LV curation store operation failed")
        return HTTPException(status_code=500, detail={
            "code": "CURATION_STORE_ERROR",
            "message": "The local curation list could not be read or saved. Existing cache data was preserved.",
            "request_id": uuid.uuid4().hex,
        })

    def public_curation_item(item: dict) -> dict:
        return {key: value for key, value in item.items() if key not in {"path", "image_path", "crop_path"}}

    def curation_snapshot(source: str = "all", *, original_images: bool = False) -> list[dict]:
        try:
            items = app.state.curation_store.list_items()
        except CurationStoreError as exc:
            raise curation_store_error() from exc
        if source != "all":
            items = [item for item in items if (item.get("source") or "manual") == source]
        if original_images:
            by_path: dict[str, dict] = {}
            for item in items:
                path = item.get("image_path") or item["path"]
                by_path.setdefault(path, {**item, "path": path})
            return list(by_path.values())
        return items

    @app.get("/api/v1/curation/items")
    def get_curation_items(source: str = "all", original_images: bool = False, check_images: bool = False) -> dict:
        items = curation_snapshot(source, original_images=original_images)
        result = {"items": [public_curation_item(item) for item in items], "total": len(items)}
        if check_images:
            checked: dict[str, str | None] = {}
            def issue(path: str) -> str | None:
                if path not in checked:
                    checked[path] = "missing" if not Path(path).is_file() else None if is_readable_image(path) else "unreadable"
                return checked[path]
            result["image_issues"] = {
                item["id"]: {"thumbnail": issue(item["path"]), "original": issue(item.get("image_path") or item["path"])}
                for item in items
                if issue(item["path"]) or issue(item.get("image_path") or item["path"])
            }
        return result

    def run_curation_item_id(run: dict, index: int) -> str:
        record = run["records"][index]
        item = {
            "path": run["image_paths"][index],
            "level": run.get("unit", "image"),
            "obj_index": record.get("obj_index"),
        }
        crop_paths = run.get("_object_crop_paths") if item["level"] == "object" else None
        if crop_paths:
            hashes = run.get("_source_sha256") or run.get("image_hashes") or []
            item.update(crop_path=crop_paths[index], sha256=hashes[index],
                        bbox=record.get("bbox"), label=str(record.get("label", "")))
        return curation_item_id(item)

    @app.get("/api/v1/runs/{run_id}/images/{index}/details")
    def get_run_image_details(run_id: str, index: int) -> dict:
        with app.state.lock:
            run = app.state.runs.get(run_id)
            if run is None or not 0 <= index < len(run["records"]):
                raise HTTPException(status_code=404, detail="Image not found")
            curation_id = run_curation_item_id(run, index)
            entries = run.get("_record_manifests", [])
            entry = entries[index] if index < len(entries) else None
        items = curation_snapshot()
        return {
            "curation_id": curation_id,
            "in_curation": any(item["id"] == curation_id for item in items),
            "manifest": {key: entry.get(key) for key in ("sha256", "phash", "size", "captured_at", "embedding_refs")}
            if entry is not None else None,
        }

    @app.post("/api/v1/runs/{run_id}/curation/status")
    def get_run_curation_status(run_id: str, payload: RunCurationStatusRequest) -> dict:
        with app.state.lock:
            run = app.state.runs.get(run_id)
            if run is None:
                raise HTTPException(status_code=404, detail="Run not found")
            if any(not 0 <= index < len(run["records"]) for index in payload.indices):
                raise HTTPException(status_code=404, detail="Image not found")
            curation_ids = {
                index: run_curation_item_id(run, index)
                for index in payload.indices
            }
        existing_ids = {item["id"] for item in curation_snapshot()}
        return {"in_curation": [index for index, item_id in curation_ids.items() if item_id in existing_ids]}

    def current_journal_run(run_id: str) -> tuple[list[dict], list[str], list[Path]]:
        run = app.state.runs.get(run_id)
        if run is None or app.state.current_run_id != run_id:
            raise HTTPException(status_code=409, detail="請先在資料探索中載入要使用的資料集。")
        records = run.get("records", [])
        hashes = run.get("_source_sha256", [])
        paths = run.get("image_paths", [])
        if len(records) != len(hashes) or len(records) != len(paths):
            raise HTTPException(status_code=409, detail="本次分析缺少影像識別資訊，請重新分析。")
        return records, hashes, paths

    def object_journal_items(run_id: str, records: list[dict], paths: list[Path], indices: Iterable[int]) -> dict[int, dict]:
        run = app.state.runs[run_id]
        if run.get("unit") != "object":
            return {}
        from react_visualize_review import HandoffSourceError, handoff_media

        try:
            return {index: {**record, "sha256": digest}
                    for index, record, digest, _ in handoff_media(run, indices, use_crops=True)}
        except HandoffSourceError as exc:
            raise HTTPException(status_code=409, detail="物件裁圖已遺失或變更，請重新分析。") from exc

    @app.get("/api/v1/curation/journal")
    def get_curation_journal() -> dict:
        from curation_journal import list_entries

        with app.state.lock:
            entries = list_entries()
        return {"entries": entries[:30], "total": len(entries)}

    @app.get("/api/v1/curation/journal/export.csv")
    def export_curation_journal() -> Response:
        from curation_journal import list_entries
        from interaction import curation_log_csv

        with app.state.lock:
            entries = list_entries()
        return Response(curation_log_csv(entries), media_type="text/csv",
                        headers={"Content-Disposition": 'attachment; filename="curation_log.csv"'})

    @app.post("/api/v1/runs/{run_id}/curation/journal", status_code=201)
    def save_curation_journal(run_id: str, request: SaveCurationJournalRequest) -> dict:
        from curation_journal import append_entry

        if not request.reason.strip():
            raise HTTPException(status_code=422, detail="請填寫選取理由。")
        with app.state.lock:
            records, hashes, paths = current_journal_run(run_id)
            indices = list(dict.fromkeys(request.indices))
            if any(index < 0 or index >= len(records) for index in indices):
                raise HTTPException(status_code=422, detail="選取範圍包含不屬於本次分析的資料。")
            if app.state.runs[run_id].get("unit") != "object":
                for index in indices:
                    try:
                        if _sha256_file(Path(paths[index])) != hashes[index]:
                            raise HTTPException(status_code=409, detail="來源影像已更新，請重新分析後再記錄。")
                    except OSError as exc:
                        raise HTTPException(status_code=409, detail="找不到所選的來源影像。") from exc
            crops = object_journal_items(run_id, records, paths, indices)
            return append_entry([
                crops.get(index, {**records[index], "sha256": hashes[index]}) for index in indices
            ], request.reason)

    @app.get("/api/v1/runs/{run_id}/curation/journal/{entry_id}/selection")
    def get_curation_journal_selection(run_id: str, entry_id: str) -> dict:
        from curation_journal import list_entries, reselect_indices

        with app.state.lock:
            records, hashes, paths = current_journal_run(run_id)
            entry = next((row for row in list_entries() if row["id"] == entry_id), None)
            if entry is None:
                raise HTTPException(status_code=404, detail="找不到這筆策展紀錄。")
            crops = {}
            if {item["sha256"] for item in entry["items"]}.difference(hashes):
                crops = object_journal_items(run_id, records, paths, range(len(records)))
            indices = []
            for index in reselect_indices(entry, records, hashes, {i: item["sha256"] for i, item in crops.items()}):
                if index in crops:
                    indices.append(index)
                else:
                    try:
                        if _sha256_file(Path(paths[index])) == hashes[index]:
                            indices.append(index)
                    except OSError:
                        continue
            return {"indices": indices, "recorded": entry["n"]}

    def curation_handoff_plan(item_ids: list[str], include_handled: bool, staging: Path | None = None) -> dict:
        """Resolve the cart to its original images or legacy object crops and check the pool."""
        import pool_registry as _pool_registry

        selected = curation_snapshot()
        by_id = {str(item.get("id", "")): item for item in selected}
        requested_ids = list(dict.fromkeys(item_ids))
        missing_ids = [item_id for item_id in requested_ids if item_id not in by_id]
        if missing_ids:
            raise HTTPException(status_code=409, detail={
                "code": "CURATION_HANDOFF_ITEMS_CHANGED",
                "message": "The curation list changed. Reload it before sending to Labeling.",
                "request_id": uuid.uuid4().hex,
            })

        records: list[dict] = []
        source_paths: list[Path] = []
        manifest: dict[str, dict] = {}
        sha_by_index: dict[int, str] = {}
        unavailable = 0
        for item_id in requested_ids:
            item = by_id[item_id]
            raw_path = item.get("image_path") if item.get("level") == "object" else item.get("path")
            try:
                source = Path(raw_path or "").expanduser().resolve(strict=False)
                path = source
                if item.get("level") == "object" and item.get("crop_path"):
                    crop_path = Path(item["crop_path"]).resolve(strict=True)
                    cropped = crop_path.read_bytes()
                    digest = hashlib.sha256(cropped).hexdigest()
                    if digest != crop_path.stem:
                        raise ValueError("object crop changed")
                    path = crop_path
                    if staging is not None:
                        folder = staging / str(len(records))
                        folder.mkdir()
                        path = folder / legacy_object_crop_name(source, item["obj_index"])
                        path.write_bytes(cropped)
                else:
                    source = source.resolve(strict=True)
                    if not source.is_file():
                        raise OSError("source is not a file")
                    path = source
                    digest = _sha256_file(source)
                    if item.get("level") == "object" and item.get("bbox") and item.get("obj_index") is not None:
                        if item.get("sha256") and item["sha256"] != digest:
                            raise ValueError("source changed since curation")
                        cropped = legacy_object_crop_jpeg(safe_open_image(source), item["bbox"], float(item.get("crop_pad", 0.12)))
                        if cropped is None or _sha256_file(source) != digest:
                            raise ValueError("object crop is unavailable")
                        digest = hashlib.sha256(cropped).hexdigest()
                        if staging is not None:
                            folder = staging / str(len(records))
                            folder.mkdir()
                            path = folder / legacy_object_crop_name(source, item["obj_index"])
                            path.write_bytes(cropped)
            except (OSError, RuntimeError, ValueError, TypeError):
                unavailable += 1
                continue
            sha_by_index[len(records)] = digest
            source_paths.append(source)
            records.append({
                "path": str(path),
                "filename": str(item.get("filename") or path.name),
                "label": str(item.get("label") or ""),
                "split": str(item.get("split") or ""),
            })
            manifest[str(path)] = {"sha256": digest}

        unique_shas = list(dict.fromkeys(sha_by_index.values()))
        new_shas, handled = _pool_registry.partition_new(unique_shas)
        new_set = set(new_shas)
        send_indices = [
            index for index, sha in sha_by_index.items()
            if include_handled or sha in new_set
        ]
        send_shas = list(dict.fromkeys(sha_by_index[index] for index in send_indices))

        # Reuse dataset class order when the source contains classes.txt/data.yaml;
        # cart-only or non-classifier images fall back to their recorded labels.
        class_options: list[str] = []
        class_seen: set[str] = set()
        for image_path in dict.fromkeys(source_paths):
            for folder in list(image_path.parents)[:7]:
                names: list[str] = []
                class_file = folder / "classes.txt"
                if class_file.is_file():
                    try:
                        names = [
                            line.strip()
                            for line in class_file.read_text(encoding="utf-8-sig").splitlines()
                            if line.strip()
                        ]
                    except OSError:
                        names = []
                if not names:
                    names = yaml_class_names(folder / "data.yaml")
                if names:
                    for name in names:
                        if name not in class_seen:
                            class_options.append(name)
                            class_seen.add(name)
                    break
        for record in records:
            name = record["label"]
            if name and name not in class_seen:
                class_options.append(name)
                class_seen.add(name)
        if not class_options:
            class_options = ["object"]

        return {
            "records": records,
            "manifest": manifest,
            "sha_by_index": sha_by_index,
            "send_indices": send_indices,
            "send_shas": send_shas,
            "class_options": class_options,
            "selected": len(requested_ids),
            "available": len(records),
            "unavailable": unavailable,
            "unique_images": len(unique_shas),
            "deduplicated": max(0, len(records) - len(unique_shas)),
            "new_images": len(new_shas),
            "handled_images": len(handled),
            "sendable_images": len(send_shas),
            "skipped_handled": 0 if include_handled else len(handled),
        }

    @app.post("/api/v1/curation/labeling-handoff/preview")
    def preview_curation_handoff(request: CurationHandoffRequest) -> dict:
        plan = curation_handoff_plan(request.item_ids, request.include_handled)
        return {key: plan[key] for key in (
            "selected", "available", "unavailable", "unique_images", "deduplicated",
            "new_images", "handled_images", "sendable_images", "skipped_handled",
        )}

    @app.post("/api/v1/curation/labeling-handoff/send", status_code=201)
    def send_curation_handoff(request: SendCurationHandoffRequest) -> dict:
        import labeling_handoff as _labeling_handoff
        import pool_registry as _pool_registry
        import round_ledger as _round_ledger

        with app.state.lock, tempfile.TemporaryDirectory(prefix="lv-curation-handoff-") as staging:
            plan = curation_handoff_plan(request.item_ids, request.include_handled, Path(staging))
            rounds = _round_ledger.load_rounds()
            round_ids = {row["round_id"] for row in rounds}
            target_round = request.round_id
            if not request.new_round and target_round is not None and target_round not in round_ids:
                raise HTTPException(status_code=404, detail={
                    "code": "ROUND_NOT_FOUND",
                    "message": "The selected active-learning round no longer exists.",
                    "request_id": uuid.uuid4().hex,
                })
            if not plan["send_indices"]:
                raise HTTPException(status_code=422, detail={
                    "code": "CURATION_HANDOFF_EMPTY",
                    "message": "There are no available new images to send. Enable the explicit override to include previously handled samples.",
                    "request_id": uuid.uuid4().hex,
                })
            try:
                handoff_dir = _labeling_handoff.send_to_labeling(
                    plan["records"],
                    plan["send_indices"],
                    source="cart",
                    task=_labeling_handoff.TASK_RELABEL,
                    class_options=plan["class_options"],
                    manifest=plan["manifest"],
                    original_labels={
                        index: record["label"]
                        for index, record in enumerate(plan["records"])
                    },
                    payload={"curation_item_ids": list(dict.fromkeys(request.item_ids))},
                )
                if handoff_dir is None:
                    raise ValueError("no images were materialized")
                spec = _labeling_handoff.load_spec(handoff_dir)
                sent_shas = [item["sha256"] for item in spec.get("items", [])]
                batch_id = str(spec.get("handoff_id") or Path(handoff_dir).name)
                if not sent_shas:
                    raise ValueError("the handoff contains no readable images")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                logger.exception("LV curation handoff could not be materialized")
                raise HTTPException(status_code=422, detail={
                    "code": "CURATION_HANDOFF_FAILED",
                    "message": "The selected images could not be prepared for Labeling. Check that the source files are still readable.",
                    "request_id": uuid.uuid4().hex,
                }) from exc

            _pool_registry.mark_sent(sent_shas, batch_id, tool="cart")
            created_round = request.new_round or not rounds
            if created_round:
                round_id = _round_ledger.start_round("cart", {}, "cart")
            else:
                round_id = target_round or rounds[-1]["round_id"]
            _round_ledger.attach_batch(round_id, batch_id, len(sent_shas))
            return {
                "handoff_id": batch_id,
                "task": str(spec.get("task") or _labeling_handoff.TASK_RELABEL),
                "sent": len(sent_shas),
                "deduplicated": max(0, len(plan["send_indices"]) - len(sent_shas)),
                "skipped_handled": plan["skipped_handled"],
                "round_id": round_id,
                "created_round": created_round,
                "saved_to_local_inbox": True,
            }

    @app.get("/api/v1/rounds")
    def get_active_learning_rounds() -> dict:
        import round_ledger as _round_ledger

        return {
            "rounds": _round_ledger.load_rounds(),
            "orphan_events": _round_ledger.orphan_events(),
        }

    @app.post("/api/v1/rounds/{round_id}/metrics")
    def add_active_learning_metric(round_id: str, request: AttachRoundMetricRequest) -> dict:
        import round_ledger as _round_ledger

        with app.state.lock:
            rounds = _round_ledger.load_rounds()
            if not any(row["round_id"] == round_id for row in rounds):
                raise HTTPException(status_code=404, detail={
                    "code": "ROUND_NOT_FOUND",
                    "message": "The selected active-learning round no longer exists.",
                    "request_id": uuid.uuid4().hex,
                })
            _round_ledger.attach_metric(
                round_id,
                request.name.strip(),
                request.value,
                request.source,
                request.note,
            )
            return {"rounds": _round_ledger.load_rounds()}

    @app.post("/api/v1/rounds/{round_id}/evaluations")
    def attach_detection_evaluation_to_round(
        round_id: str, request: AttachEvaluationToRoundRequest,
    ) -> dict:
        import round_ledger as _round_ledger

        with app.state.lock:
            rounds = _round_ledger.load_rounds()
            target_round = next((row for row in rounds if row["round_id"] == round_id), None)
            if target_round is None:
                raise HTTPException(status_code=404, detail={
                    "code": "ROUND_NOT_FOUND",
                    "message": "The selected active-learning round no longer exists.",
                    "request_id": uuid.uuid4().hex,
                })
            evaluation = app.state.evaluation_runs.get(request.evaluation_id)
            if evaluation is None:
                raise HTTPException(status_code=404, detail={
                    "code": "EVALUATION_NOT_FOUND",
                    "message": "This evaluation is no longer available. Run it again.",
                    "request_id": uuid.uuid4().hex,
                })
            if evaluation.get("demo"):
                raise HTTPException(status_code=422, detail={
                    "code": "SAMPLE_EVALUATION_NOT_ATTACHABLE",
                    "message": "Sample evaluations cannot be added to an active-learning round.",
                    "request_id": uuid.uuid4().hex,
                })
            prior_round = next((
                row for row in rounds
                if any(saved.get("evaluation_id") == request.evaluation_id
                       for saved in row.get("evaluations", []))
            ), None)
            if prior_round is not None and prior_round["round_id"] != round_id:
                raise HTTPException(status_code=409, detail={
                    "code": "EVALUATION_ALREADY_ATTACHED",
                    "message": "This evaluation is already attached to another round.",
                    "request_id": uuid.uuid4().hex,
                })
            attached = prior_round is None
            if attached:
                summary = evaluation.get("summary", {})
                safe_summary = {
                    key: summary.get(key)
                    for key in (
                        "overall", "per_class", "escape_count", "confusion",
                        "gray_gt_count", "consensus_gt_count", "image_count",
                        "prediction_image_count", "used_consensus", "warnings",
                    )
                }
                _round_ledger.attach_evaluation(round_id, {
                    "evaluation_id": request.evaluation_id,
                    "parameters": evaluation.get("parameters", {}),
                    "summary": safe_summary,
                })
            return {
                "round_id": round_id,
                "attached": attached,
                "rounds": _round_ledger.load_rounds(),
            }

    @app.post("/api/v1/rounds/{round_id}/probe")
    def run_active_learning_probe(round_id: str, request: RunRoundProbeRequest) -> dict:
        import probe_eval as _probe_eval
        import round_ledger as _round_ledger

        with app.state.lock:
            if not any(row["round_id"] == round_id for row in _round_ledger.load_rounds()):
                raise HTTPException(status_code=404, detail={
                    "code": "ROUND_NOT_FOUND",
                    "message": "The selected active-learning round no longer exists.",
                    "request_id": uuid.uuid4().hex,
                })
            run = app.state.runs.get(request.run_id)
            if run is None or request.run_id != app.state.current_run_id:
                raise HTTPException(status_code=409, detail={
                    "code": "PROBE_RUN_NOT_CURRENT",
                    "message": "Load a current Visualize run before running a probe evaluation.",
                    "request_id": uuid.uuid4().hex,
                })
            model_id = str(run.get("model_id") or "")
            model_vectors = app.state.raw_embeddings.get(request.run_id, {}).get(model_id)
            records = run.get("records", [])
            if model_vectors is None or len(model_vectors) != len(records):
                raise HTTPException(status_code=409, detail={
                    "code": "PROBE_EMBEDDINGS_UNAVAILABLE",
                    "message": "Frozen embeddings for the current run are unavailable. Run Visualize again before evaluating.",
                    "request_id": uuid.uuid4().hex,
                })
            keep = [
                index for index, record in enumerate(records)
                if (str(record.get("label") or "").strip() not in ("", "unknown"))
            ]
            labels = [str(records[index]["label"]) for index in keep]
            try:
                result = _probe_eval.train_probe(np.asarray(model_vectors)[keep], labels)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail={
                    "code": "PROBE_INSUFFICIENT_SAMPLES",
                    "message": f"Probe unavailable: {exc}",
                    "request_id": uuid.uuid4().hex,
                }) from exc
            _round_ledger.attach_metric(round_id, "probe_acc", round(result["acc"], 4), "probe")
            _round_ledger.attach_metric(round_id, "probe_macro_f1", round(result["macro_f1"], 4), "probe")
            return {"round_id": round_id, "model_id": model_id, **result}

    @app.get("/api/v1/rounds/learning-curve/advice")
    def get_active_learning_curve_advice(metric_name: str) -> dict:
        import probe_eval as _probe_eval
        import round_ledger as _round_ledger

        name = metric_name.strip()
        if not name:
            raise HTTPException(status_code=422, detail="A metric name is required")
        xs, ys = _round_ledger.learning_curve(_round_ledger.load_rounds(), name)
        return {
            "metric_name": name,
            "xs": xs,
            "ys": ys,
            "advice": _probe_eval.plateau_advice(xs, ys),
        }

    def labeling_feedback_status(row: dict, rounds: list[dict]) -> str:
        import labeling_handoff as _labeling_handoff

        status = row.get("status") or _labeling_handoff.STATUS_SENT
        # Handoff delivery can come from an export receipt or the historical shared registry.
        # LV's timestamp, applied identities and legacy round entries record actual read-back.
        total = int(row.get("n_total") or 0)
        applied = row.get("applied_shas") or []
        if row.get("read_back_at") or (total > 0 and len(applied) >= total):
            return _labeling_handoff.STATUS_READ
        if "applied_shas" not in row and total > 0 and any(
            entry.get("batch_id") == row["handoff_id"] and int(entry.get("n_labeled") or 0) >= total
            for round_row in rounds for entry in round_row.get("readbacks", [])
        ):
            return _labeling_handoff.STATUS_READ
        if status != _labeling_handoff.STATUS_READ:
            return status
        # Keep archived batches readable for round recovery when their source has been removed.
        directory = row.get("dir")
        if directory and (Path(directory) / _labeling_handoff.HANDOFF_SPEC_NAME).is_file():
            return "exported"
        return status

    @app.get("/api/v1/labeling/handoffs")
    def get_labeling_handoffs() -> dict:
        import labeling_handoff as _labeling_handoff
        import round_ledger as _round_ledger

        with app.state.lock:
            rounds = _round_ledger.load_rounds()
            bucket = {batch["batch_id"] for round_row in rounds for batch in round_row["batches"]}
            items = []
            for row in _labeling_handoff.list_pending():
                if row.get("source") == "cleanlab":
                    continue  # Geometry returns have a separate, non-mutating reader.
                status = labeling_feedback_status(row, rounds)
                items.append({
                    **{key: row.get(key) for key in ("handoff_id", "source", "task", "created_at", "n_total", "n_annotated")},
                    "status": status,
                    "n_applied": len(row.get("applied_shas") or []),
                    "can_recover_round": row["handoff_id"] not in bucket and bool(
                        row.get("orphan_readback") or status == _labeling_handoff.STATUS_READ),
                })
        return {"items": items}

    @app.post("/api/v1/labeling/handoffs/{handoff_id}/recover-round")
    def recover_labeling_round(handoff_id: str) -> dict:
        from collections import Counter
        import labeling_handoff as _labeling_handoff
        import readback_store as _readback_store
        import round_ledger as _round_ledger

        with app.state.lock:
            rounds = _round_ledger.load_rounds()
            existing = next((row["round_id"] for row in rounds
                             if any(batch["batch_id"] == handoff_id for batch in row["batches"])), None)
            if existing is not None:
                return {"round_id": existing, "created": False}
            row = next((item for item in _labeling_handoff.list_pending() if item["handoff_id"] == handoff_id), None)
            if row is None:
                raise HTTPException(status_code=404, detail="找不到這個標註批次。")
            summary = row.get("orphan_readback")
            if not isinstance(summary, dict):
                if labeling_feedback_status(row, rounds) != _labeling_handoff.STATUS_READ:
                    raise HTTPException(status_code=409, detail="請先套用此批次的標註回饋。")
                changes = [event for event in _readback_store.load_changelog() if event.get("batch_id") == handoff_id]
                summary = {
                    "batch_id": handoff_id,
                    "n_labeled": int(row.get("n_annotated") or row.get("n_total") or 0),
                    "n_changed": len(changes),
                    "changed_by_class": dict(Counter(event.get("new_label", "") for event in changes)),
                }
            if not summary.get("n_labeled"):
                raise HTTPException(status_code=409, detail="此批次缺少可補掛的回饋計數。")
            round_id = _round_ledger.start_recovered_readback(summary, int(row.get("n_total") or summary["n_labeled"]))
            return {"round_id": round_id, "created": True}

    @app.post("/api/v1/labeling/handoffs/{handoff_id}/readback")
    def apply_labeling_readback(handoff_id: str, request: ApplyLabelingReadbackRequest) -> dict:
        if handoff_id.startswith("cleanlab_"):
            raise HTTPException(409, "請從 CleanLab 回讀物件框。")
        import labeling_handoff as _labeling_handoff
        import pool_registry as _pool_registry
        import readback_store as _readback_store
        import round_ledger as _round_ledger
        from collections import Counter

        with app.state.lock:
            run = app.state.runs.get(request.run_id)
            if run is None or request.run_id != app.state.current_run_id:
                raise HTTPException(status_code=409, detail={
                    "code": "READBACK_RUN_NOT_CURRENT",
                    "message": "Load the dataset in Visualize again before applying Labeling results.",
                    "request_id": uuid.uuid4().hex,
                })
            row = next((item for item in _labeling_handoff.list_pending()
                        if item.get("handoff_id") == handoff_id), None)
            if row is None:
                raise HTTPException(status_code=404, detail={
                    "code": "LABELING_HANDOFF_NOT_FOUND",
                    "message": "The selected Labeling handoff could not be found.",
                    "request_id": uuid.uuid4().hex,
                })
            rounds = _round_ledger.load_rounds()
            if labeling_feedback_status(row, rounds) == _labeling_handoff.STATUS_READ:
                raise HTTPException(status_code=409, detail={
                    "code": "LABELING_READBACK_ALREADY_APPLIED",
                    "message": "This Labeling handoff has already been fully applied.",
                    "request_id": uuid.uuid4().hex,
                })
            handoff_root = _labeling_handoff.handoff_root().resolve(strict=False)
            try:
                handoff_dir = Path(row["dir"]).resolve(strict=True)
            except (KeyError, OSError, RuntimeError) as exc:
                raise HTTPException(status_code=404, detail={
                    "code": "LABELING_HANDOFF_UNAVAILABLE",
                    "message": "The selected Labeling handoff folder is unavailable.",
                    "request_id": uuid.uuid4().hex,
                }) from exc
            if not handoff_dir.is_relative_to(handoff_root):
                raise HTTPException(status_code=404, detail={
                    "code": "LABELING_HANDOFF_NOT_FOUND",
                    "message": "The selected Labeling handoff could not be found.",
                    "request_id": uuid.uuid4().hex,
                })

            paths = run.get("image_paths", [])
            hashes = run.get("_source_sha256", [])
            public_records = run.get("records", [])
            if len(paths) != len(public_records) or len(hashes) != len(public_records):
                raise HTTPException(status_code=409, detail={
                    "code": "READBACK_RUN_IDENTITY_UNAVAILABLE",
                    "message": "The active run no longer has complete source-image identity data. Reload the dataset before applying read-back.",
                    "request_id": uuid.uuid4().hex,
                })

            try:
                results = _labeling_handoff.read_labeling_results(handoff_dir)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                logger.exception("LV could not read Labeling results for handoff %s", handoff_id)
                raise HTTPException(status_code=422, detail={
                    "code": "LABELING_READBACK_INVALID",
                    "message": "The handoff or its annotation sidecars could not be read. Check the Labeling export and try again.",
                    "request_id": uuid.uuid4().hex,
                }) from exc

            labeled_shas = [sha for sha, result in results.items() if result.get("label")]
            if not labeled_shas:
                raise HTTPException(status_code=409, detail={
                    "code": "LABELING_READBACK_NOT_READY",
                    "message": "No completed labels were found in this handoff yet.",
                    "request_id": uuid.uuid4().hex,
                })

            if run.get("unit") == "object":
                from react_visualize_review import HandoffSourceError, handoff_media

                readback_records = []
                crop_shas: set[str] = set()
                try:
                    for index, record, digest, _ in handoff_media(run, range(len(public_records)), use_crops=True):
                        source = Path(paths[index])
                        filename = legacy_object_crop_name(source, record["obj_index"])
                        crop_shas.add(digest)
                        readback_records.append({**record, "path": str(source.with_name(filename)), "sha256": digest})
                except HandoffSourceError as exc:
                    raise HTTPException(status_code=409, detail="物件裁圖已遺失或變更，請重新分析。") from exc
                run_shas = crop_shas
            else:
                readback_records = [
                    {**record, "path": str(paths[index]), "sha256": hashes[index]}
                    for index, record in enumerate(public_records)
                ]
                run_shas = set(hashes)
            previously_applied = set(row.get("applied_shas") or [])
            labeled_shas = [sha for sha in labeled_shas if sha in run_shas and sha not in previously_applied]
            if not labeled_shas:
                raise HTTPException(status_code=409, detail={
                    "code": "LABELING_CROPS_NOT_IN_RUN" if run.get("unit") == "object" else "LABELING_IMAGES_NOT_IN_RUN",
                    "message": "目前分析中找不到可套用的標註。請載入對應的資料集並確認使用整張影像或物件模式。",
                    "request_id": uuid.uuid4().hex,
                })
            matched_results = {sha: results[sha] for sha in labeled_shas}
            changes = _labeling_handoff.apply_readback(handoff_dir, readback_records, results=matched_results)
            _pool_registry.mark_labeled(labeled_shas, handoff_id)
            summary = {
                "batch_id": handoff_id,
                "n_labeled": len(labeled_shas),
                "n_changed": len(changes),
                "changed_by_class": dict(Counter(change["new_label"] for change in changes)),
            }
            matching_round = next((round_row["round_id"] for round_row in rounds
                                   if any(batch.get("batch_id") == handoff_id
                                          for batch in round_row.get("batches", []))), None)

            annotator = next((result.get("annotator") for result in matched_results.values()
                              if result.get("annotator")), "")
            persisted_changes = []
            for change in changes:
                index = change.get("lv_index")
                if isinstance(index, int) and 0 <= index < len(readback_records):
                    persisted_changes.append({**change, "sha256": readback_records[index]["sha256"]})
            _readback_store.record_corrections(
                persisted_changes,
                batch_id=handoff_id,
                round_id=matching_round or "",
                annotator=annotator,
            )
            if matching_round:
                _round_ledger.record_readback(matching_round, summary)

            changes_by_index = {change["lv_index"]: change for change in changes}
            for index, change in changes_by_index.items():
                public_records[index]["label"] = change["new_label"]
            if changes_by_index:
                run["_cleanlab_label_version"] = int(run.get("_cleanlab_label_version", 0)) + 1
                for cache in (app.state.label_quality_results, app.state.label_quality_full_candidates,
                              app.state.cleanlab_model_rankings):
                    for cache_key in [key for key in cache if key[0] == request.run_id]:
                        cache.pop(cache_key, None)
            for point in run.get("points", []):
                change = changes_by_index.get(point.get("index"))
                if change:
                    point["label"] = change["new_label"]
            for view in run.get("views", []):
                for point in view.get("points", []):
                    change = changes_by_index.get(point.get("index"))
                    if change:
                        point["label"] = change["new_label"]
            applied_shas = sorted(previously_applied.union(labeled_shas))
            complete = len(applied_shas) >= int(row.get("n_total") or 0)
            pending_update = {"applied_shas": applied_shas}
            if matching_round is None:
                previous = row.get("orphan_readback") or {}
                summary["n_labeled"] = len(applied_shas)
                summary["n_changed"] += int(previous.get("n_changed") or 0)
                totals = Counter(previous.get("changed_by_class") or {})
                totals.update(summary["changed_by_class"])
                summary["changed_by_class"] = dict(totals)
                pending_update["orphan_readback"] = summary
            if complete:
                pending_update.update(status=_labeling_handoff.STATUS_READ,
                                      read_back_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
            if pending_update:
                _labeling_handoff.update_pending(handoff_id, **pending_update)
            return {
                "handoff_id": handoff_id,
                "run_id": request.run_id,
                "round_id": matching_round,
                "n_labeled": len(labeled_shas),
                "n_changed": len(changes),
                "complete": complete,
                "annotator": annotator,
                "orphan_round": matching_round is None,
                "changes": [
                    {key: change.get(key) for key in ("filename", "old_label", "new_label")}
                    for change in changes
                ],
            }

    @app.get("/api/v1/readback/audit")
    def get_readback_audit() -> dict:
        import readback_store as _readback_store

        return {
            "summary": _readback_store.corrections_summary(),
            "events": [
                {
                    key: row.get(key, "")
                    for key in ("ts", "sha256", "filename", "old_label", "new_label", "batch_id", "round_id", "annotator")
                }
                for row in _readback_store.load_changelog()
            ],
        }

    @app.get("/api/v1/readback/audit.csv")
    def export_readback_audit() -> Response:
        import readback_store as _readback_store

        buffer = StringIO()
        fields = ["sha256", "filename", "old_label", "new_label", "annotator", "ts"]
        writer = csv.DictWriter(buffer, fieldnames=fields)
        writer.writeheader()
        for row in _readback_store.load_changelog():
            writer.writerow({key: row.get(key, "") for key in fields})
        return Response(
            content="\ufeff" + buffer.getvalue(),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="labeling_readback_corrections.csv"'},
        )

    @app.post("/api/v1/readback/versions")
    def create_readback_version() -> Response:
        import readback_store as _readback_store

        with app.state.lock:
            if not _readback_store.corrections_summary().get("n_events"):
                raise HTTPException(status_code=409, detail="目前沒有可建立版本的標註修正。")
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            version = _readback_store.export_version(
                _readback_store.changelog_path().parent / "readback_versions", f"{stamp}-{uuid.uuid4().hex[:8]}",
            )
            return Response(version.read_bytes(), media_type="text/csv; charset=utf-8",
                            headers={"Content-Disposition": f'attachment; filename="{version.name}"'})

    def build_curation_subset_plan(source: str) -> tuple[list, list[Path], dict, str]:
        """Translate the saved cart into the framework-free subset contract."""
        import export_subset as _export_subset

        selected = curation_snapshot(source)
        if not selected:
            raise HTTPException(status_code=422, detail={
                "code": "CURATION_SUBSET_EMPTY",
                "message": "There are no curation items in the selected source.",
                "request_id": uuid.uuid4().hex,
            })

        export_items = []
        fingerprints = []
        available_hashes: set[str] = set()
        missing_files: list[str] = []
        corrupt_files: list[str] = []
        label_files: set[str] = set()
        source_roots: set[str] = set()
        available = 0

        def source_root_for(image_path: Path, split: str) -> Path:
            ancestors = list(image_path.parents)
            for folder in ancestors:
                if folder.name.casefold() == "images":
                    return folder.parent
            if split:
                for folder in ancestors:
                    if folder.name.casefold() == split.casefold():
                        return folder.parent
            return image_path.parent

        def class_names_for(image_path: Path) -> list[str]:
            # Follow dataset ancestors instead of importing Streamlit's app.py
            # helper; classes.txt and all supported data.yaml names forms use
            # the shared framework-free parser.
            for folder in list(image_path.parents)[:7]:
                classes_file = folder / "classes.txt"
                if classes_file.is_file():
                    try:
                        names = [
                            line.strip()
                            for line in classes_file.read_text(
                                encoding="utf-8-sig",
                            ).splitlines()
                            if line.strip()
                        ]
                    except OSError:
                        names = []
                    if names:
                        return names
                names = yaml_class_names(folder / "data.yaml")
                if names:
                    return names
            return []

        for item in selected:
            is_object = item.get("level") == "object" and item.get("image_path")
            image_path = Path(
                item["image_path"] if is_object else item["path"],
            ).expanduser()
            image_path = image_path.resolve(strict=False)
            if is_object and item.get("crop_path") and item.get("sha256"):
                try:
                    if _sha256_file(image_path) != item["sha256"]:
                        raise HTTPException(status_code=409, detail="原始影像已變更，無法匯出與分析一致的 YOLO 子集。請重新分析。")
                except OSError as exc:
                    raise HTTPException(status_code=409, detail="原始影像已遺失，無法匯出 YOLO 子集。") from exc
            source_root = source_root_for(
                image_path, str(item.get("split") or ""),
            ).resolve(strict=False)
            source_roots.add(str(source_root))
            label_path = yolo_label_path_for(image_path)
            names = class_names_for(image_path)
            image_sha = None
            image_state = "missing"
            try:
                if image_path.is_file():
                    image_sha = _sha256_file(image_path)
                    if is_readable_image(image_path):
                        image_state = "available"
                        available += 1
                        available_hashes.add(image_sha)
                    else:
                        image_state = "corrupt"
                        corrupt_files.append(image_path.name)
                else:
                    missing_files.append(image_path.name)
            except OSError:
                image_state = "unreadable"
                missing_files.append(image_path.name)

            label_sha = None
            label_state = "missing"
            if label_path.is_file():
                try:
                    label_sha = _sha256_file(label_path)
                    label_state = "available"
                    label_files.add(str(label_path.resolve(strict=False)))
                except OSError:
                    label_state = "unreadable"

            object_index = item.get("obj_index") if is_object else None
            object_ids = (
                [int(object_index)]
                if isinstance(object_index, int) and object_index >= 0 else None
            )
            export_items.append(_export_subset.ExportItem(
                image_path=image_path,
                label_path=label_path if label_path.is_file() else None,
                class_names=names,
                split=(str(item.get("split") or "") or None),
                source_tool=str(item.get("source") or "manual"),
                source_tag=str(item.get("source") or "manual"),
                reason=str(item.get("reason") or ""),
                level="object" if is_object else "image",
                object_ids=object_ids,
                # Re-hash at export time so a stale cart digest cannot mask a
                # changed or missing source image.
                sha256=None,
            ))
            fingerprints.append({
                "id": item.get("id"),
                "path": str(image_path),
                "image_state": image_state,
                "image_sha256": image_sha,
                "label_path": str(label_path.resolve(strict=False)),
                "label_state": label_state,
                "label_sha256": label_sha,
                "class_names": names,
                "source": item.get("source", "manual"),
                "reason": item.get("reason", ""),
                "split": item.get("split", ""),
                "level": item.get("level", "image"),
                "obj_index": object_index,
            })

        summary = {
            "selected": len(selected),
            "available": available,
            "unique_images": len(available_hashes),
            "deduplicated": max(0, available - len(available_hashes)),
            "missing": len(missing_files),
            "missing_filenames": missing_files[:50],
            "corrupt": len(corrupt_files),
            "corrupt_filenames": corrupt_files[:50],
            "label_files": len(label_files),
            "object_items": sum(
                1 for item in selected if item.get("level") == "object"
            ),
        }
        fingerprint = json.dumps(
            fingerprints,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return (
            export_items,
            [Path(root) for root in sorted(source_roots)],
            summary,
            fingerprint,
        )

    def prepare_curation_subset(
        source: str, destination: str, destination_folder_grant_id: str | None,
        mode: str, on_exists: str,
    ):
        import export_subset as _export_subset

        destination = _resolve_nativeapp_folder_list(
            [destination], [destination_folder_grant_id],
        )[0]
        export_items, source_roots, summary, fingerprint = build_curation_subset_plan(
            source,
        )
        try:
            resolved_destination = _export_subset.validate_export_destination(
                export_items, Path(destination), source_roots=source_roots,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail={
                "code": "CURATION_SUBSET_DESTINATION_OVERLAP",
                "message": (
                    "The destination overlaps a source dataset. "
                    "Choose a separate output folder."
                ),
                "request_id": uuid.uuid4().hex,
            }) from exc
        token_input = json.dumps(
            {
                "fingerprint": fingerprint,
                "destination": str(resolved_destination),
                "mode": mode,
                "on_exists": on_exists,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        token = hashlib.sha256(token_input.encode("utf-8")).hexdigest()
        return export_items, source_roots, summary, token, resolved_destination

    def curation_subset_preview(
        source: str, destination: str, destination_folder_grant_id: str | None,
        mode: str, on_exists: str,
    ) -> dict:
        _items, _roots, summary, token, _destination = prepare_curation_subset(
            source, destination, destination_folder_grant_id, mode, on_exists,
        )
        return {**summary, "preview_token": token, "destination_safe": True}

    @app.post("/api/v1/curation/subset/preview")
    def preview_curation_subset(request: CurationSubsetPreviewRequest) -> dict:
        return curation_subset_preview(
            request.source, request.destination, request.destination_folder_grant_id,
            request.mode, request.on_exists,
        )

    @app.post("/api/v1/curation/subset/export")
    def export_curation_subset(request: CurationSubsetExportRequest) -> dict:
        import export_subset as _export_subset

        (
            export_items,
            source_roots,
            _summary,
            current_token,
            destination,
        ) = prepare_curation_subset(
            request.source,
            request.destination,
            request.destination_folder_grant_id,
            request.mode,
            request.on_exists,
        )
        if current_token != request.preview_token:
            raise HTTPException(status_code=409, detail={
                "code": "CURATION_SUBSET_PREVIEW_STALE",
                "message": (
                    "The curation items or source files changed after preview. "
                    "Preview again before exporting."
                ),
                "request_id": uuid.uuid4().hex,
            })
        try:
            report = _export_subset.export_subset(
                export_items,
                destination,
                mode=request.mode,
                layout="yolo",
                source_roots=source_roots,
                on_exists=request.on_exists,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail={
                "code": "CURATION_SUBSET_EXPORT_REJECTED",
                "message": (
                    "The export destination or options are no longer valid. "
                    "Preview again and choose a separate output folder."
                ),
                "request_id": uuid.uuid4().hex,
            }) from exc
        issues = []
        for severity, rows, limit, fallback in (
            ("error", report.errors, 10, "export-error"),
            ("warning", report.warnings, 50, "export-warning"),
            ("unresolved", report.unresolved, 50, "image-unreadable"),
            ("corrupt", report.corrupt, 50, "image-corrupt"),
            ("skipped", report.skipped, 50, "destination-exists"),
        ):
            for row in rows[:limit]:
                # Exporter exception text and annotation rows can contain local paths.
                # Only send machine-readable reasons and basenames to the browser.
                filename = row.get("filename") or row.get("src") or row.get("image_path") or row.get("target")
                issue = {"severity": severity, "code": row.get("code") or row.get("kind") or fallback}
                if filename:
                    issue["filename"] = Path(filename).name
                if isinstance(row.get("line"), int):
                    issue["line"] = row["line"]
                issues.append(issue)
        return {
            "exported": report.exported,
            "skipped": len(report.skipped),
            "deduplicated": report.deduped,
            "unresolved": len(report.unresolved),
            "corrupt": len(report.corrupt),
            "warnings": len(report.warnings),
            "errors": len(report.errors),
            "issues": issues,
            "annotations_preserved": report.annotations_preserved,
            "partial": bool(report.unresolved or report.corrupt or report.errors),
            "training_warning": "This is a deliberately skewed diagnostic subset; evaluate with an independent hold-out set.",
        }

    @app.post("/api/v1/coverage/runs/{run_id}/candidates/curation", status_code=201)
    def add_coverage_candidates_to_curation(
        run_id: str,
        request: AddCoverageCandidateCurationRequest,
    ) -> dict:
        from curation_journal import append_entry

        with app.state.lock:
            candidate_set = app.state.coverage_candidates.get(run_id)
            if candidate_set is None:
                raise HTTPException(status_code=404, detail="Coverage candidates not found")
            crop_pad = float(((app.state.coverage_runs.get(run_id) or {}).get("object_policy") or {}).get("pad", 0.12))
            records = candidate_set["records"]
            paths: list[Path] = candidate_set["image_paths"]
            indices = list(dict.fromkeys(request.indices))
            if any(index < 0 or index >= len(records) or index >= len(paths) for index in indices):
                raise HTTPException(status_code=422, detail={
                    "code": "INVALID_RECORD_INDEX",
                    "message": "A selected candidate is not part of this coverage run.",
                    "request_id": uuid.uuid4().hex,
                })
            reason = request.reason.strip()
            scores = request.scores
            block = None
            if request.source == "objcov_backfill":
                block = candidate_set["worklist_views"].get(request.block_view_id)
                if not block or block["block_id"] is None or indices != block["indices"][:len(indices)]:
                    raise HTTPException(status_code=409, detail="區塊候選清單已更新，請重新選取後再加入清單。")
                reason = f"backfill {block['class_label']} #block{block['block_id']}"
                scores = block["scores"]
            entries = []
            journal_items = []
            for index in indices:
                record = records[index]
                crop_paths = candidate_set.get("_object_crop_paths") or []
                try:
                    path = Path(paths[index]).expanduser().resolve(strict=False)
                    crop_path = None
                    if crop_paths:
                        crop_path = Path(crop_paths[index]).resolve(strict=True)
                        crop_digest = _sha256_file(crop_path)
                        if crop_digest != crop_path.stem:
                            raise OSError("object crop changed")
                        digest = candidate_set["image_hashes"][index]
                    else:
                        path = path.resolve(strict=True)
                        if not path.is_file():
                            raise OSError("source is not a file")
                        digest = _sha256_file(path)
                except (OSError, IndexError, TypeError) as exc:
                    raise HTTPException(status_code=404, detail={
                        "code": "CURATION_IMAGE_UNAVAILABLE",
                        "message": "A selected candidate image is no longer available.",
                        "request_id": uuid.uuid4().hex,
                    }) from exc
                entry = {
                    "index": index,
                    "filename": str(record.get("filename", path.name)),
                    "path": str(path),
                    "label": str(record.get("label", "")),
                    "split": str(record.get("split", "")),
                    "sha256": digest,
                    "source": request.source,
                    "score": scores.get(index),
                    "reason": reason,
                    "level": candidate_set["unit"],
                }
                if candidate_set["unit"] == "object":
                    entry.update({
                        "image_path": str(path),
                        "bbox": record.get("bbox"),
                        "obj_index": record.get("obj_index"),
                        "crop_pad": crop_pad,
                    })
                    if crop_path is not None:
                        entry["crop_path"] = str(crop_path)
                if block:
                    if crop_path is None:
                        if digest != candidate_set["image_hashes"][index]:
                            raise HTTPException(status_code=409, detail="候選影像已變更，請重新投影後再加入。")
                        crop = legacy_object_crop_jpeg(safe_open_image(path), record["bbox"], crop_pad)
                        if crop is None:
                            raise HTTPException(status_code=409, detail="無法讀取候選物件裁切影像。")
                        crop_digest = hashlib.sha256(crop).hexdigest()
                    journal_items.append({**entry, "sha256": crop_digest,
                                          "filename": legacy_object_crop_name(path, record["obj_index"])})
                entries.append(entry)
            try:
                added, skipped = app.state.curation_store.add(entries)
                items = app.state.curation_store.list_items()
            except CurationStoreError as exc:
                raise curation_store_error() from exc
            journal_recorded = None
            if journal_items:
                try:
                    append_entry(journal_items, reason)
                    journal_recorded = True
                except OSError:
                    logger.exception("LV Coverage block entries were added to curation but could not be journaled")
                    journal_recorded = False
        return {
            "added": added,
            "skipped": skipped,
            "items": [public_curation_item(item) for item in items],
            "total": len(items),
            "journal_recorded": journal_recorded,
        }

    def add_records_to_curation(
        runs: dict[str, dict], run_id: str, request: AddCurationRequest, *, whole_images: bool = False,
    ) -> dict:
        with app.state.lock:
            run = runs.get(run_id)
            if run is None:
                raise HTTPException(status_code=404, detail="Run not found")
            records = run.get("records", [])
            paths: list[Path] = run.get("image_paths", [])
            if any(index < 0 or index >= len(records) or index >= len(paths) for index in request.indices):
                raise HTTPException(status_code=422, detail={
                    "code": "INVALID_RECORD_INDEX",
                    "message": "A selected record is not part of this run.",
                    "request_id": uuid.uuid4().hex,
                })
            selected_indices = set(request.indices)
            if any(index not in selected_indices for index in request.scores):
                raise HTTPException(status_code=422, detail={
                    "code": "CURATION_SCORE_INDEX_NOT_SELECTED",
                    "message": "A curation score must refer to a selected record.",
                    "request_id": uuid.uuid4().hex,
                })
            if any(not math.isfinite(score) for score in request.scores.values()):
                raise HTTPException(status_code=422, detail={
                    "code": "CURATION_SCORE_NOT_FINITE",
                    "message": "Curation scores must be finite numbers.",
                    "request_id": uuid.uuid4().hex,
                })
            level = "image" if whole_images else run.get("unit", "image")
            entries = []
            for index in dict.fromkeys(request.indices):
                record = records[index]
                crop_paths = run.get("_object_crop_paths") if level == "object" else None
                path = Path(paths[index]).expanduser().resolve(strict=False)
                crop_path = None
                try:
                    if crop_paths:
                        crop_path = Path(crop_paths[index]).resolve(strict=True)
                        crop_digest = _sha256_file(crop_path)
                        if crop_digest != crop_path.stem:
                            raise OSError("object crop changed")
                        source_hashes = run.get("_source_sha256") or run.get("image_hashes") or []
                        digest_value = source_hashes[index]
                    else:
                        path = path.resolve(strict=True)
                        if not path.is_file():
                            raise OSError("source is not a file")
                        digest_value = _sha256_file(path)
                except (OSError, IndexError, TypeError) as exc:
                    raise HTTPException(status_code=404, detail={
                        "code": "CURATION_IMAGE_UNAVAILABLE",
                        "message": "A selected image is no longer available.",
                        "request_id": uuid.uuid4().hex,
                    }) from exc
                entry = {
                    "index": index,
                    "filename": path.name if whole_images else str(record.get("filename", path.name)),
                    "path": str(path),
                    "label": str(record.get("label", "")),
                    "split": str(record.get("split", "")),
                    "sha256": digest_value,
                    "source": request.source,
                    "score": request.scores.get(index),
                    "reason": request.reason.strip(),
                    "level": level,
                }
                if level == "object":
                    entry["image_path"] = str(path)
                    entry["bbox"] = record.get("bbox")
                    entry["obj_index"] = record.get("obj_index")
                    entry["crop_pad"] = float((run.get("object_policy") or {}).get("pad", 0.12))
                    if crop_path is not None:
                        entry["crop_path"] = str(crop_path)
                entries.append(entry)
            try:
                added, skipped = app.state.curation_store.add(entries)
                items = app.state.curation_store.list_items()
            except CurationStoreError as exc:
                raise curation_store_error() from exc
        return {
            "added": added,
            "skipped": skipped,
            "items": [public_curation_item(item) for item in items],
            "total": len(items),
        }

    @app.post("/api/v1/runs/{run_id}/curation/items", status_code=201)
    def add_run_records_to_curation(run_id: str, request: AddCurationRequest) -> dict:
        from react_visualize_review import PREDICTION_QUEUES

        # Each prediction queue index represents an original image even in an object run.
        whole_images = request.source in {f"pred_diff_{queue}" for queue in PREDICTION_QUEUES}
        return add_records_to_curation(app.state.runs, run_id, request, whole_images=whole_images)

    @app.post("/api/v1/coverage/runs/{run_id}/curation/items", status_code=201)
    def add_coverage_records_to_curation(run_id: str, request: AddCoverageMainCurationRequest) -> dict:
        return add_records_to_curation(app.state.coverage_runs, run_id, request)

    @app.patch("/api/v1/curation/items/reason")
    def set_curation_reason(request: SetCurationReasonRequest) -> dict:
        reason = request.reason.strip()
        if not reason:
            raise HTTPException(status_code=422, detail="A non-empty reason is required")
        try:
            updated = app.state.curation_store.set_reason(request.item_ids, reason)
            items = app.state.curation_store.list_items()
        except CurationStoreError as exc:
            raise curation_store_error() from exc
        return {"updated": updated, "items": [public_curation_item(item) for item in items], "total": len(items)}

    @app.delete("/api/v1/curation/items/{item_id}")
    def remove_curation_item(item_id: str) -> dict:
        if len(item_id) != 64:
            raise HTTPException(status_code=404, detail="Curation item not found")
        try:
            removed = app.state.curation_store.remove(item_id)
            items = app.state.curation_store.list_items()
        except CurationStoreError as exc:
            raise curation_store_error() from exc
        if not removed:
            raise HTTPException(status_code=404, detail="Curation item not found")
        return {"removed": True, "items": [public_curation_item(item) for item in items], "total": len(items)}

    @app.delete("/api/v1/curation/items")
    def clear_curation_items() -> dict:
        try:
            cleared = app.state.curation_store.clear()
        except CurationStoreError as exc:
            raise curation_store_error() from exc
        return {"cleared": cleared, "items": [], "total": 0}

    @app.post("/api/v1/curation/mode-snapshots")
    def snapshot_and_clear_curation_for_mode_switch() -> dict:
        now = datetime.now(timezone.utc).timestamp()
        with app.state.lock:
            snapshots = app.state.curation_mode_snapshots
            snapshot_id = uuid.uuid4().hex
            try:
                items = app.state.curation_store.snapshot_and_clear()
            except CurationStoreError as exc:
                raise curation_store_error() from exc
            snapshots[snapshot_id] = {"created_at": now, "items": items}
            while len(snapshots) > 8:
                oldest = min(snapshots, key=lambda key: snapshots[key]["created_at"])
                snapshots.pop(oldest, None)
        return {"snapshot_id": snapshot_id, "cleared": len(items), "total": 0}

    @app.post("/api/v1/curation/mode-snapshots/{snapshot_id}/restore")
    def restore_curation_after_mode_switch(snapshot_id: str) -> dict:
        with app.state.lock:
            snapshot = app.state.curation_mode_snapshots.get(snapshot_id)
            if snapshot is None:
                raise HTTPException(status_code=404, detail="Curation mode snapshot expired")
            try:
                restored, skipped = app.state.curation_store.restore_snapshot(snapshot["items"])
                items = app.state.curation_store.list_items()
            except CurationStoreError as exc:
                raise curation_store_error() from exc
            app.state.curation_mode_snapshots.pop(snapshot_id, None)
        return {
            "restored": restored,
            "skipped": skipped,
            "items": [public_curation_item(item) for item in items],
            "total": len(items),
        }

    @app.delete("/api/v1/curation/mode-snapshots/{snapshot_id}")
    def discard_curation_mode_snapshot(snapshot_id: str) -> dict:
        with app.state.lock:
            discarded = app.state.curation_mode_snapshots.pop(snapshot_id, None) is not None
        return {"discarded": discarded}

    @app.get("/api/v1/curation/items/{item_id}/thumbnail")
    def get_curation_thumbnail(item_id: str) -> Response:
        item = next((row for row in curation_snapshot() if row.get("id") == item_id), None)
        if item is None:
            raise HTTPException(status_code=404, detail="Curation item not found")
        path = Path(item["path"])
        try:
            path = Path(item.get("crop_path") or item["path"])
            content = path.read_bytes()
            if item.get("crop_path") and hashlib.sha256(content).hexdigest() != path.stem:
                raise OSError("cached object crop changed")
        except OSError as exc:
            raise HTTPException(status_code=404, detail="Image is no longer available") from exc
        media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        return Response(content=content, media_type=media_type, headers={"Cache-Control": "no-store"})

    @app.get("/api/v1/curation.csv")
    def export_curation_csv(source: str = "all") -> Response:
        items = curation_snapshot(source)
        snapshots = []
        for item in items:
            if item.get("crop_path"):
                source_path = Path(item.get("image_path") or item["path"])
                crop = Path(item["crop_path"])
                path = _named_object_crop(crop, source_path, item["obj_index"])
                snapshots.append({**item, "path": str(path), "sha256": crop.stem, "filename": path.name})
            else:
                snapshots.append(item)
        content = snapshots_to_csv(snapshots).encode("utf-8")
        return Response(content=content, media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": 'attachment; filename="curation_cart.csv"'})

    @app.get("/api/v1/curation.json")
    def export_curation_json(source: str = "all") -> Response:
        items = curation_snapshot(source)
        content = json.dumps(items, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
        return Response(content=content, media_type="application/json; charset=utf-8",
                        headers={"Content-Disposition": 'attachment; filename="curation_cart.json"'})

    @app.get("/api/v1/curation.zip")
    def export_curation_zip(source: str = "all", original_images: bool = False) -> Response:
        items = curation_snapshot(source, original_images=original_images)
        if not original_images:
            for item in items:
                if not item.get("crop_path"):
                    continue
                path = Path(item["crop_path"])
                try:
                    if _sha256_file(path) != path.stem:
                        raise OSError("object crop changed")
                except OSError as exc:
                    raise HTTPException(status_code=409, detail="物件裁圖已遺失或變更，請重新分析。") from exc
        records = []
        for item in items:
            crop_path = item.get("crop_path") if not original_images else None
            if crop_path:
                path = _named_object_crop(Path(crop_path), Path(item.get("image_path") or item["path"]), item["obj_index"])
            else:
                path = Path(item["path"])
            record = {"path": path, "label": item.get("label", ""), "split": item.get("split", "")}
            records.append(record)
        content = zip_selected_images(records, list(range(len(records))))
        filename = "anomaly_subset.zip" if source == "anomaly" and original_images else "curation_cart_images.zip"
        return Response(content=content, media_type="application/zip",
                        headers={"Content-Disposition": f'attachment; filename="{filename}"'})

    def live_ranking_data(run_id: str, model_id: str) -> tuple[dict, dict]:
        with app.state.lock:
            run = app.state.runs.get(run_id)
            by_model = app.state.ranking_scores.get(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
        if model_id not in run.get("models", []):
            raise HTTPException(status_code=404, detail="Model is not part of this run")
        scores_by_metric = (by_model or {}).get(model_id)
        if scores_by_metric is None:
            raise HTTPException(
                status_code=409,
                detail="Ranking signals require at least three records in this run",
            )
        return run, scores_by_metric

    def visualize_review_run(run_id: str, model_id: str | None = None):
        with app.state.lock:
            run = app.state.runs.get(run_id)
            raw = app.state.raw_embeddings.get(run_id, {}).get(model_id)
            scores = app.state.ranking_scores.get(run_id, {}).get(model_id, {})
        if run is None:
            raise HTTPException(status_code=404, detail="此分析結果已不存在。")
        if model_id is not None and (raw is None or len(raw) != len(run["records"])):
            raise HTTPException(status_code=409, detail="此模型的原始特徵已不存在，請重新分析。")
        return run, raw, scores

    def visualize_prediction_root(
        run: dict, request: VisualizePredictionFolder, *, image_paths: list[Path] | None = None,
    ) -> Path:
        from gt_pred_diff import pred_label_path_for
        from react_anomaly import ANOMALY_PREDICTION_PREFIX, anomaly_prediction_directory

        paths = run["image_paths"] if image_paths is None else image_paths
        if run["mode"] != "detector":
            raise HTTPException(status_code=422, detail="請先執行物件偵測分析。")
        if not request.prediction_folder or not request.prediction_folder.strip():
            raise HTTPException(status_code=422, detail="請選擇模型預測資料夾。")
        if request.prediction_folder.startswith(ANOMALY_PREDICTION_PREFIX):
            try:
                root = anomaly_prediction_directory(request.prediction_folder.removeprefix(ANOMALY_PREDICTION_PREFIX))
                manifest = root / "manifest.json"
                if manifest.is_symlink():
                    raise ValueError("invalid prediction manifest")
                saved = json.loads(manifest.read_text(encoding="utf-8"))
                roots = [Path(folder).resolve() for folder in saved["target_folders"]]
                if saved.get("schema_version") != 1 or not roots:
                    raise ValueError("invalid prediction manifest")
                if any(not any(Path(path).resolve().is_relative_to(folder) for folder in roots) for path in paths):
                    raise HTTPException(status_code=422, detail="請用產生此預標時的目標資料夾進行 Visualize 分析。")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise HTTPException(status_code=422, detail="異常熱圖預標不存在，請回瑕疵偵測重新產生。") from exc
        else:
            folder, = _resolve_nativeapp_folder_list(
                [request.prediction_folder], [request.prediction_folder_grant_id],
            )
            root = Path(folder).expanduser().resolve()
        if not root.is_dir():
            raise HTTPException(status_code=422, detail="模型預測資料夾不存在。")
        try:
            for path in set(paths):
                if not pred_label_path_for(path, root).resolve().is_relative_to(root):
                    raise HTTPException(status_code=403, detail="預測標註必須位於所選資料夾內。")
        except (OSError, RuntimeError) as exc:
            raise HTTPException(status_code=422, detail="無法讀取所選的預測資料夾。") from exc
        return root

    from cleanlab_audit_api import register_audit
    register_audit(app, cleanlab_review_store, _resolve_nativeapp_folder_list,
                   visualize_prediction_root, cleanlab_current_candidates)

    from cleanlab_active import register_active
    register_active(app, cleanlab_review_store, _resolve_nativeapp_folder_list, visualize_prediction_root,
                    object_loader, catalog)

    @app.post("/api/v1/runs/{run_id}/sampling")
    def sample_visualize_run(run_id: str, request: VisualizeSampling) -> dict:
        import pool_registry
        from react_visualize_review import HandoffSourceError, handoff_media, sampling, source_records

        run, raw, scores = visualize_review_run(run_id, request.model_id)
        records = source_records(run)
        is_object = run["unit"] == "object"
        seeds = []
        if request.seed_from_curation:
            if is_object:
                seed_keys = {
                    (Path(item.get("image_path") or item["path"]).resolve(), tuple(item.get("bbox") or ()))
                    for item in curation_snapshot() if item.get("level") == "object"
                }
                seeds = [index for index, record in enumerate(records)
                         if (record["path"], tuple(record["bbox"])) in seed_keys]
            else:
                seed_paths = {Path(item.get("image_path") or item["path"]).resolve()
                              for item in curation_snapshot()}
                seeds = [index for index, record in enumerate(records) if record["path"] in seed_paths]
        prediction_root = None
        if request.strategy == "hybrid" and request.uncertainty == "low_conf":
            prediction_root = visualize_prediction_root(run, request)
        exclude = set()
        try:
            if request.strategy == "hybrid" and request.skip_handled:
                if is_object:
                    handled = pool_registry.load_states()
                    if handled:
                        exclude = {index for index, _, sha, _ in handoff_media(run, range(len(records)), use_crops=True)
                                   if sha in handled}
                else:
                    shas = run["_source_sha256"]
                    _, handled = pool_registry.partition_new(list(dict.fromkeys(shas)))
                    exclude = {index for index, sha in enumerate(shas) if sha in handled}
            return sampling(
                records, raw, scores, count=request.count, strategy=request.strategy,
                uncertainty=request.uncertainty, seeds=seeds, exclude=exclude,
                prediction_root=prediction_root, oversample=request.oversample, weak_quota=request.weak_quota,
            )
        except HandoffSourceError as exc:
            raise HTTPException(status_code=409, detail="來源影像已變更或無法讀取，請重新分析。") from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/v1/runs/{run_id}/sampling.csv")
    def export_visualize_samples(run_id: str, request: VisualizeSampleExport) -> Response:
        from react_visualize_review import source_records

        run, _, _ = visualize_review_run(run_id)
        records = source_records(run)
        indices = list(dict.fromkeys(request.indices))
        if any(not 0 <= index < len(records) for index in indices):
            raise HTTPException(status_code=422, detail="抽樣索引不屬於此分析結果。")
        crop_paths = run.get("_object_crop_paths")
        if crop_paths:
            for index in indices:
                records[index]["path"] = _named_object_crop(Path(crop_paths[index]), Path(run["image_paths"][index]), records[index]["obj_index"])
        return Response(content=records_to_csv(records, indices), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": 'attachment; filename="active_learning_picks.csv"'})

    def visualize_card(run_id: str, model_id: str, index: int, consistency: float,
                       radius: float | None):
        from react_visualize_review import health_card, health_radius, source_records

        run, raw, _ = visualize_review_run(run_id, model_id)
        if not 0 <= index < len(raw):
            raise HTTPException(status_code=422, detail="所選影像不屬於此分析結果。")
        if len(raw) < 2:
            raise HTTPException(status_code=422, detail="至少需要兩筆原始特徵才能計算體檢卡。")
        if not 0 <= consistency <= 1 or (radius is not None and not 0 <= radius <= 2):
            raise HTTPException(status_code=422, detail="請輸入有效的人類一致性與相似半徑。")
        if radius is None:
            key = (run_id, model_id)
            with app.state.lock:
                radius = app.state.visualize_health_radii.get(key)
            if radius is None:
                radius = health_radius(raw)
                with app.state.lock:
                    if app.state.current_run_id == run_id:
                        app.state.visualize_health_radii[key] = radius
        records = source_records(run)
        return records, health_card(records, raw, index, consistency, radius)

    @app.get("/api/v1/runs/{run_id}/health-card/{index:int}")
    def get_visualize_card(run_id: str, index: int, model_id: str, consistency: float = 0.9,
                           radius: float | None = None) -> dict:
        return visualize_card(run_id, model_id, index, consistency, radius)[1]

    @app.get("/api/v1/runs/{run_id}/health-card/{index}.html")
    def download_visualize_card(run_id: str, index: int, model_id: str, consistency: float = 0.9,
                                radius: float | None = None) -> Response:
        from react_visualize_review import health_report

        records, card = visualize_card(run_id, model_id, index, consistency, radius)
        return Response(content=health_report(records, card), media_type="text/html; charset=utf-8",
                        headers={"Content-Disposition": 'attachment; filename="healthcard.html"'})

    @app.get("/api/v1/runs/{run_id}/bucket-one")
    def get_visualize_bucket_one(run_id: str) -> dict:
        from react_visualize_review import bucket_one, source_records

        run, _, _ = visualize_review_run(run_id)
        return bucket_one(source_records(run))

    @app.post("/api/v1/runs/{run_id}/bucket-one/calibration")
    def calibrate_visualize_bucket_one(run_id: str) -> dict:
        from react_visualize_review import calibrate_bucket_one, source_records

        run, _, _ = visualize_review_run(run_id)
        try:
            with app.state.visualize_calibration_lock:
                return calibrate_bucket_one(source_records(run))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except OSError as exc:
            raise HTTPException(status_code=422, detail="無法儲存本機桶①校準設定。") from exc

    @app.post("/api/v1/runs/{run_id}/prediction-mining")
    def get_visualize_prediction_mining(run_id: str, request: VisualizePredictionMining) -> dict:
        from react_visualize_review import prediction_mining, source_records

        run, _, _ = visualize_review_run(run_id)
        root = visualize_prediction_root(run, request)
        return prediction_mining(source_records(run), root, request.iou, request.low_conf)

    @app.post("/api/v1/runs/{run_id}/prediction-mining/{index}/overlay")
    def get_visualize_prediction_overlay(run_id: str, index: int,
                                         request: VisualizePredictionFolder) -> Response:
        from gt_pred_diff import _gt_boxes_for, pred_label_path_for
        from interaction import draw_two_sources, parse_yolo_boxes_conf

        run, _, _ = visualize_review_run(run_id)
        if not 0 <= index < len(run["records"]):
            raise HTTPException(status_code=404, detail="找不到原圖。")
        path = run["image_paths"][index]
        root = visualize_prediction_root(run, request, image_paths=[path])
        image = draw_two_sources(
            path, _gt_boxes_for(path), parse_yolo_boxes_conf(pred_label_path_for(path, root)),
            run.get("class_names"),
        )
        if image is None:
            raise HTTPException(status_code=404, detail="無法讀取原圖。")
        image.thumbnail((1024, 1024))
        content = BytesIO()
        image.convert("RGB").save(content, format="JPEG", quality=90)
        return Response(content=content.getvalue(), media_type="image/jpeg",
                        headers={"Cache-Control": "no-store"})

    @app.get("/api/v1/runs/{run_id}/views.html")
    def export_visualize_views(run_id: str) -> Response:
        from react_visualize_review import all_view_html

        run, _, _ = visualize_review_run(run_id)
        return Response(content=all_view_html(run), media_type="text/html; charset=utf-8",
                        headers={"Content-Disposition": 'attachment; filename="embedding_visualization.html"'})

    @app.post("/api/v1/runs/{run_id}/review-handoff/preview")
    def preview_visualize_review(run_id: str, request: VisualizeHandoffPreview) -> dict:
        import pool_registry
        from react_visualize_review import HandoffSourceError, handoff_media

        run, _, _ = visualize_review_run(run_id)
        indices = list(dict.fromkeys(request.indices))
        if app.state.current_run_id != run_id:
            raise HTTPException(status_code=409, detail="分析結果已變更，請重新挑選影像。")
        if any(not 0 <= index < len(run["records"]) for index in indices):
            raise HTTPException(status_code=422, detail="所選佇列沒有有效的影像。")
        try:
            hashes = list(dict.fromkeys(digest for _, _, digest, _ in handoff_media(
                run, indices, use_crops=run.get("unit") == "object")))
        except HandoffSourceError as exc:
            raise HTTPException(status_code=409, detail="影像或物件裁圖已變更或無法讀取，請重新分析。") from exc
        new, handled = pool_registry.partition_new(hashes)
        return {"selected": len(indices), "unique": len(hashes), "new": len(new),
                "handled": len(handled), "sendable": len(hashes) if request.include_handled else len(new)}

    @app.post("/api/v1/runs/{run_id}/review-handoff", status_code=201)
    def send_visualize_review(run_id: str, request: VisualizeReviewHandoff) -> dict:
        import labeling_handoff
        import pool_registry
        import round_ledger
        from react_visualize_review import HandoffSourceError, prediction_mining, prepare_handoff_records, source_records

        run, _, _ = visualize_review_run(run_id)
        records = source_records(run)
        pred_root, seed_source = None, "gt"
        indices = list(dict.fromkeys(request.indices))
        payload = {}
        if request.kind == "prediction":
            predictions = visualize_prediction_root(run, request)
            mining = prediction_mining(records, predictions, request.iou, request.low_conf)
            indices = [row["index"] for row in mining["rows"] if row[request.queue]]
            if indices != request.indices:
                raise HTTPException(status_code=409, detail="預測佇列已變更，請重新比對後再送標。")
            task, source = labeling_handoff.TASK_VERIFY, "pred_diff"
            strategy = f"pred_diff:{request.queue}"
            parameters = {"queue": request.queue, "iou_thr": request.iou, "low_conf": request.low_conf}
            seed_source = request.seed_source or "pred"
            pred_root = predictions if seed_source == "pred" else None
        elif request.kind == "sampling":
            if len(indices) > 200:
                raise HTTPException(status_code=422, detail="每批選樣最多可送出 200 筆。")
            task, source = labeling_handoff.TASK_FRESH, "diversity"
            strategy = f"hybrid:{request.uncertainty}" if request.sampling_strategy == "hybrid" else "fps"
            parameters = {"unc_source": request.uncertainty, "oversample": request.oversample, "k": request.count}
            if request.seed_source == "pred":
                seed_source = "pred"
                pred_root = visualize_prediction_root(run, request)
        else:
            task, source = request.selection_task, request.selection_source
            strategy, parameters = source, {"task": task}
            if source == "viewer" and len(indices) != 1:
                raise HTTPException(status_code=422, detail="檢視窗一次只能送出一張影像。")
            if request.seed_source == "pred":
                seed_source = "pred"
                pred_root = visualize_prediction_root(run, request)
        if not indices or any(not 0 <= index < len(records) for index in indices):
            raise HTTPException(status_code=422, detail="所選佇列沒有有效的影像。")
        use_crops = run["unit"] == "object" and request.kind != "prediction"
        with app.state.lock, tempfile.TemporaryDirectory(prefix="lv-visualize-review-") as directory:
            if app.state.current_run_id != run_id:
                raise HTTPException(status_code=409, detail="分析結果已變更，請重新挑選影像。")
            rounds = round_ledger.load_rounds()
            target_round = request.round_id if not request.new_round else None
            if target_round is not None and not any(row["round_id"] == target_round for row in rounds):
                raise HTTPException(status_code=404, detail="指定的標註回合不存在。")
            if not request.new_round and target_round is None and rounds:
                target_round = rounds[-1]["round_id"]
            if request.kind == "selection" and request.model_id:
                by_metric = app.state.ranking_scores.get(run_id, {}).get(request.model_id, {})
                payload["scores"] = {
                    str(index): {metric: round(float(by_metric[metric][index]), 4)
                                 for metric in ("disagreement", "outlier") if metric in by_metric}
                    for index in indices
                }
            try:
                prepared, shas = prepare_handoff_records(run, indices, Path(directory), use_crops=use_crops)
            except (HandoffSourceError, OSError) as exc:
                raise HTTPException(status_code=409, detail="來源影像已變更或無法讀取，請重新分析。") from exc
            manifest = {str(row["path"]): {"sha256": shas[index]} for index, row in prepared.items()}
            by_sha = {}
            for index in indices:
                by_sha.setdefault(shas[index], index)
                records[index] = prepared[index]
            new_shas, handled = pool_registry.partition_new(list(by_sha))
            send_indices = [by_sha[sha] for sha in (by_sha if request.include_handled else new_shas)]
            if not send_indices:
                raise HTTPException(status_code=422, detail="沒有尚未送標的影像。")
            if request.kind == "selection" and seed_source == "pred":
                from gt_pred_diff import pred_label_path_for
                for index in send_indices:
                    image_path = Path(records[index]["path"])
                    prediction = pred_label_path_for(image_path, pred_root).resolve()
                    if not prediction.is_relative_to(pred_root):
                        raise HTTPException(status_code=403, detail="預測標註必須位於所選資料夾內。")
            try:
                folder = labeling_handoff.send_to_labeling(
                    records, send_indices, source=source, task=task, manifest=manifest,
                    class_options=run.get("class_names") or sorted({row["label"] for row in records if row["label"]}),
                    original_labels={index: records[index]["label"] for index in send_indices},
                    payload={**payload, "strategy": strategy, "strategy_params": parameters},
                    seed_source=seed_source, pred_root=pred_root,
                )
                if folder is None:
                    raise ValueError("no readable sources")
                spec = labeling_handoff.load_spec(folder)
                handoff_id = str(spec["handoff_id"])
                sent = [item["sha256"] for item in spec["items"]]
            except (OSError, ValueError, KeyError) as exc:
                logger.exception("Visualize review could not be sent to local Labeling")
                raise HTTPException(status_code=422, detail="無法建立這批標註工作。") from exc
            existing_round = next(
                (row for row in rounds
                 if any(batch["batch_id"] == handoff_id for batch in row["batches"])),
                None,
            )
            if existing_round:
                round_id = existing_round["round_id"]
            else:
                round_id = target_round or round_ledger.start_round(strategy, parameters, source)
                round_ledger.attach_batch(round_id, handoff_id, len(sent))
            pool_registry.mark_sent(sent, handoff_id, tool=source)
            return {"handoff_id": handoff_id, "round_id": round_id, "sent": len(sent),
                    "skipped_handled": 0 if request.include_handled else len(handled)}

    def ranked_rows(
        run_id: str,
        model_id: str,
        metric: Literal["outlier", "disagreement"],
        label_filter: str | None = None,
        split_filter: str | None = None,
    ) -> tuple[dict, int, list[dict]]:
        run, scores_by_metric = live_ranking_data(run_id, model_id)
        scores = np.asarray(scores_by_metric.get(metric), dtype=np.float64)
        records = run.get("records", [])
        if scores.ndim != 1 or len(scores) != len(records) or not np.isfinite(scores).all():
            raise HTTPException(status_code=409, detail="Ranking signals do not match this run")
        order = sorted(range(len(records)), key=lambda index: (-float(scores[index]), index))
        if label_filter is not None:
            order = [index for index in order if records[index].get("label") == label_filter]
        if split_filter is not None:
            order = [index for index in order if records[index].get("split") == split_filter]
        rows = [
            {"rank": rank, "index": index, "score": float(scores[index])}
            for rank, index in enumerate(order, start=1)
        ]
        return run, int(scores_by_metric["k"]), rows

    @app.get("/api/v1/runs/{run_id}/label-disagreement")
    def get_label_disagreement_view(run_id: str, model_id: str) -> dict:
        run, ranked = live_ranking_data(run_id, model_id)
        scores = np.asarray(ranked.get("disagreement"), dtype=np.float64)
        if scores.ndim != 1 or len(scores) != len(run.get("records", [])) or not np.isfinite(scores).all():
            raise HTTPException(status_code=409, detail="Disagreement signals do not match this run")
        return {
            "model_id": model_id,
            "k": int(ranked["k"]),
            "scores": scores.tolist(),
            "pairs": ranked.get("cross_class_pairs", []),
        }

    @app.get("/api/v1/runs/{run_id}/rankings")
    def get_rankings(
        run_id: str,
        model_id: str,
        metric: Literal["outlier", "disagreement"] = "outlier",
        label_filter: str | None = None,
        split_filter: str | None = None,
    ) -> dict:
        _run, k, rows = ranked_rows(run_id, model_id, metric, label_filter, split_filter)
        descriptions = {
            "outlier": (
                f"Mean cosine distance to the {k} nearest records. Higher values are "
                "novelty clues for review, not a quality score or error verdict."
            ),
            "disagreement": (
                f"Fraction of the {k} nearest records with a different label. Higher "
                "values flag neighborhoods to review; they do not confirm a mislabel."
            ),
        }
        return {
            "model_id": model_id,
            "metric": metric,
            "k": k,
            "score_direction": "descending",
            "interpretation": descriptions[metric],
            "results": rows,
        }

    @app.get("/api/v1/runs/{run_id}/rankings.csv")
    def export_rankings(
        run_id: str,
        model_id: str,
        metric: Literal["outlier", "disagreement"] = "outlier",
        label_filter: str | None = None,
        split_filter: str | None = None,
    ) -> Response:
        run, _k, rows = ranked_rows(run_id, model_id, metric, label_filter, split_filter)
        output = StringIO()
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow([
            "rank", "score", "index", "filename", "split", "label",
            "class_id", "obj_index", "bbox",
        ])
        for row in rows:
            record = run["records"][row["index"]]
            writer.writerow([
                row["rank"], f"{row['score']:.12g}", row["index"],
                record.get("filename", ""), record.get("split", ""),
                record.get("label", ""), record.get("class_id", ""),
                record.get("obj_index", ""),
                "" if record.get("bbox") is None else json.dumps(record["bbox"], separators=(",", ":")),
            ])
        return Response(
            content=output.getvalue(),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="{metric}_ranking.csv"'},
        )

    def similar_result(
        run_id: str, request: SimilarSearchRequest,
    ) -> tuple[dict, list[int], list[float]]:
        with app.state.lock:
            run = app.state.runs.get(run_id)
            raw_by_model = app.state.raw_embeddings.get(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
        raw = (raw_by_model or {}).get(request.model_id)
        if raw is None:
            raise HTTPException(status_code=404, detail="Raw embeddings are unavailable for this model")
        vectors = np.asarray(raw, dtype=np.float32)
        if vectors.ndim != 2 or len(vectors) != len(run["records"]):
            raise HTTPException(
                status_code=409,
                detail="The selected model embeddings do not match this run",
            )
        if request.query_index >= len(vectors):
            raise HTTPException(status_code=422, detail="The query image is outside this run")

        with app.state.similar_index_lock:
            try:
                key = (run_id, request.model_id)
                index = app.state.similar_indexes.get(key)
                if index is None:
                    index = build_nn_index(vectors)
                    app.state.similar_indexes[key] = index
                    while len(app.state.similar_indexes) > 3:
                        app.state.similar_indexes.pop(next(iter(app.state.similar_indexes)))
                ranked_indices, ranked_distances = find_similar_indices(
                    vectors, request.query_index, request.k, nn_index=index,
                )
            except RuntimeError:
                # Preserve the working search path if an optional HNSW runtime
                # is unavailable in a packaged environment.
                query = vectors[request.query_index]
                norms = np.linalg.norm(vectors, axis=1)
                denominators = norms * norms[request.query_index]
                similarities = np.zeros(len(vectors), dtype=np.float32)
                np.divide(vectors @ query, denominators, out=similarities, where=denominators > 0)
                distances = np.maximum(0.0, 1.0 - np.clip(similarities, -1.0, 1.0))
                indices = np.asarray([index for index in range(len(vectors)) if index != request.query_index])
                order = np.lexsort((indices, distances[indices]))[:request.k]
                ranked_indices = indices[order].astype(int).tolist()
                ranked_distances = distances[ranked_indices].astype(float).tolist()
        return run, ranked_indices, ranked_distances

    @app.post("/api/v1/runs/{run_id}/similar")
    def find_similar_images(run_id: str, request: SimilarSearchRequest) -> dict:
        _run, indices, distances = similar_result(run_id, request)
        return {
            "query_index": request.query_index,
            "model_id": request.model_id,
            "results": [
                {"index": index, "distance": distance}
                for index, distance in zip(indices, distances)
            ],
        }

    @app.post("/api/v1/runs/{run_id}/similar.csv")
    def export_similar_images(run_id: str, request: SimilarSearchRequest) -> Response:
        run, indices, _distances = similar_result(run_id, request)
        paths: list[Path] = run["image_paths"]
        records = [{**record, "path": paths[index]} for index, record in enumerate(run["records"])]
        if crop_paths := run.get("_object_crop_paths"):
            for index in [request.query_index, *indices]:
                records[index]["path"] = _named_object_crop(Path(crop_paths[index]), Path(paths[index]), records[index]["obj_index"])
        csv_text = records_to_csv(records, [request.query_index, *indices])
        return Response(
            content=csv_text,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="similar_group.csv"'},
        )

    def text_search_result(run_id: str, request: TextSearchRequest) -> tuple[dict, list[int], list[float]]:
        query_text = request.query.strip()
        if not query_text:
            raise HTTPException(status_code=422, detail="The text query cannot be blank")
        with app.state.lock:
            run = app.state.runs.get(run_id)
            raw_by_model = app.state.raw_embeddings.get(run_id)
            text_encoder = app.state.text_encoders.get(request.model_id)
            cached_query = app.state.text_vectors.get(request.model_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
        if not supports_text_query(request.model_id):
            raise HTTPException(status_code=409, detail="Text search requires a Chinese-CLIP model")
        raw = (raw_by_model or {}).get(request.model_id)
        if raw is None:
            raise HTTPException(status_code=404, detail="Chinese-CLIP embeddings are unavailable for this run")
        if cached_query is not None and cached_query[0] == query_text:
            query = cached_query[1]
        else:
            if text_encoder is None:
                try:
                    text_encoder = text_loader(request.model_id)
                except Exception as exc:
                    raise HTTPException(
                        status_code=503,
                        detail="The local Chinese-CLIP text encoder could not be loaded",
                    ) from exc
                with app.state.lock:
                    text_encoder = app.state.text_encoders.setdefault(request.model_id, text_encoder)
            try:
                query = np.asarray(text_encoder(query_text), dtype=np.float32).reshape(-1)
            except Exception as exc:
                raise HTTPException(
                    status_code=422,
                    detail="The Chinese-CLIP text query could not be encoded",
                ) from exc
            with app.state.lock:
                app.state.text_vectors[request.model_id] = (query_text, query)
        vectors = np.asarray(raw, dtype=np.float32)
        if vectors.ndim != 2 or len(vectors) != len(run["records"]):
            raise HTTPException(status_code=409, detail="The selected model embeddings do not match this run")
        if (
            query.shape[0] != vectors.shape[1]
            or not np.isfinite(query).all()
            or not np.linalg.norm(query)
        ):
            raise HTTPException(status_code=422, detail="The text encoder returned an invalid embedding")
        with app.state.similar_index_lock:
            try:
                key = (run_id, request.model_id)
                index = app.state.similar_indexes.get(key)
                if index is None:
                    index = build_nn_index(vectors)
                    app.state.similar_indexes[key] = index
                    while len(app.state.similar_indexes) > 3:
                        app.state.similar_indexes.pop(next(iter(app.state.similar_indexes)))
                ranked_indices, ranked_distances = find_similar_to_vector(
                    vectors, query, request.k, nn_index=index,
                )
            except RuntimeError:
                norms = np.linalg.norm(vectors, axis=1)
                denominators = norms * np.linalg.norm(query)
                similarities = np.zeros(len(vectors), dtype=np.float32)
                np.divide(vectors @ query, denominators, out=similarities, where=denominators > 0)
                distances = np.maximum(0.0, 1.0 - np.clip(similarities, -1.0, 1.0))
                indices = np.arange(len(vectors), dtype=np.int64)
                order = np.lexsort((indices, distances))[:request.k]
                ranked_indices = indices[order].astype(int).tolist()
                ranked_distances = distances[ranked_indices].astype(float).tolist()
        return run, ranked_indices, ranked_distances

    @app.post("/api/v1/runs/{run_id}/text-search")
    def search_images_by_text(run_id: str, request: TextSearchRequest) -> dict:
        _run, indices, distances = text_search_result(run_id, request)
        return {
            "query": request.query.strip(),
            "model_id": request.model_id,
            "results": [
                {"index": index, "distance": distance}
                for index, distance in zip(indices, distances)
            ],
        }

    @app.post("/api/v1/runs/{run_id}/text-search.csv")
    def export_text_search(run_id: str, request: TextSearchRequest) -> Response:
        run, indices, _distances = text_search_result(run_id, request)
        paths: list[Path] = run["image_paths"]
        records = [{**record, "path": paths[index]} for index, record in enumerate(run["records"])]
        if crop_paths := run.get("_object_crop_paths"):
            for index in indices:
                records[index]["path"] = _named_object_crop(Path(crop_paths[index]), Path(paths[index]), records[index]["obj_index"])
        return Response(
            content=records_to_csv(records, indices),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="text_search.csv"'},
        )

    def duplicate_scan_result(run_id: str, request: DuplicateScanRequest) -> tuple[dict, list[tuple[int, int, int | float]]]:
        with app.state.lock:
            run = app.state.runs.get(run_id)
            raw_by_model = app.state.raw_embeddings.get(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
        splits = [str(record["split"]) for record in run["records"]]
        if request.method == "phash":
            phashes = run.get("_phashes")
            if not isinstance(phashes, list) or len(phashes) != len(splits):
                raise HTTPException(status_code=409, detail="Perceptual hashes are unavailable for this run")
            pairs = find_duplicate_pairs_phash(
                phashes,
                max_hamming=request.max_hamming,
                splits=splits,
                cross_split_only=request.cross_split_only,
                max_pairs=request.max_pairs,
            )
        else:
            if not request.model_id:
                raise HTTPException(status_code=422, detail="Choose a model for embedding duplicate review")
            raw = (raw_by_model or {}).get(request.model_id)
            if raw is None:
                raise HTTPException(status_code=404, detail="The selected model embeddings are unavailable for this run")
            pairs = find_duplicate_pairs_embedding(
                raw,
                max_distance=request.max_distance,
                splits=splits,
                cross_split_only=request.cross_split_only,
                max_pairs=request.max_pairs,
            )
        return run, pairs

    @app.post("/api/v1/runs/{run_id}/duplicates")
    def scan_duplicate_images(run_id: str, request: DuplicateScanRequest) -> dict:
        _run, pairs = duplicate_scan_result(run_id, request)
        return {
            "method": request.method,
            "model_id": request.model_id if request.method == "embedding" else None,
            "cross_split_only": request.cross_split_only,
            "results": [
                {"left_index": left, "right_index": right, "distance": distance}
                for left, right, distance in pairs
            ],
        }

    @app.post("/api/v1/runs/{run_id}/duplicates.csv")
    def export_duplicate_pairs(run_id: str, request: DuplicateScanRequest) -> Response:
        run, pairs = duplicate_scan_result(run_id, request)
        paths: list[Path] = run["image_paths"]
        output = StringIO(newline="")
        writer = csv.writer(output)
        writer.writerow([
            "left_index", "left_filename", "left_path", "left_split",
            "right_index", "right_filename", "right_path", "right_split", "distance",
        ])
        for left, right, distance in pairs:
            a, b = run["records"][left], run["records"][right]
            writer.writerow([
                left, a["filename"], str(paths[left]), a["split"],
                right, b["filename"], str(paths[right]), b["split"], distance,
            ])
        return Response(
            content=output.getvalue(),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="duplicate_pairs.csv"'},
        )

    @app.post("/api/v1/runs/{run_id}/duplicates/labeling-handoff", status_code=201)
    def send_duplicate_pairs_to_labeling(
        run_id: str, request: DuplicateLabelingHandoffRequest,
    ) -> dict:
        import labeling_handoff as _labeling_handoff
        import pool_registry as _pool_registry
        import round_ledger as _round_ledger
        from react_visualize_review import HandoffSourceError, prepare_handoff_records

        with app.state.lock, tempfile.TemporaryDirectory(prefix="lv-visualize-duplicates-") as directory:
            run, pairs = duplicate_scan_result(run_id, request)
            if not pairs:
                raise HTTPException(status_code=422, detail={
                    "code": "DUPLICATE_HANDOFF_EMPTY",
                    "message": "There are no duplicate pairs to send for review.",
                    "request_id": uuid.uuid4().hex,
                })

            run_indices = sorted({index for left, right, _ in pairs for index in (left, right)})
            use_crops = run["unit"] == "object"
            try:
                prepared, sha_by_run_index = prepare_handoff_records(run, run_indices, Path(directory), use_crops=use_crops)
            except HandoffSourceError as exc:
                if exc.changed:
                    raise HTTPException(status_code=409, detail={
                        "code": "DUPLICATE_SOURCE_CHANGED",
                        "message": "A duplicate-review image changed after the scan. Re-run the scan before sending it.",
                        "request_id": uuid.uuid4().hex,
                    }) from exc
                raise HTTPException(status_code=409, detail={
                    "code": "DUPLICATE_SOURCE_UNAVAILABLE",
                    "message": "A duplicate-review image is no longer available. Re-run the scan before sending it.",
                    "request_id": uuid.uuid4().hex,
                }) from exc
            except OSError as exc:
                raise HTTPException(status_code=422, detail={
                    "code": "DUPLICATE_HANDOFF_FAILED",
                    "message": "The duplicate-review crops could not be prepared for Labeling.",
                    "request_id": uuid.uuid4().hex,
                }) from exc
            records = [prepared[index] for index in run_indices]
            local_index_by_run_index = {index: position for position, index in enumerate(run_indices)}
            manifest = {str(record["path"]): {"sha256": sha_by_run_index[index]} for index, record in prepared.items()}

            unique_shas = list(dict.fromkeys(sha_by_run_index.values()))
            new_shas, handled_shas = _pool_registry.partition_new(unique_shas)
            new_set = set(new_shas)
            eligible_pairs = [
                (left, right, distance)
                for left, right, distance in pairs
                if request.include_handled
                or (sha_by_run_index[left] in new_set and sha_by_run_index[right] in new_set)
            ]
            if not eligible_pairs:
                raise HTTPException(status_code=422, detail={
                    "code": "DUPLICATE_HANDOFF_EMPTY",
                    "message": "All duplicate pairs contain previously sent images. Enable the explicit override to include them.",
                    "request_id": uuid.uuid4().hex,
                })

            participating_indices = {
                index
                for left, right, _ in eligible_pairs
                for index in (left, right)
            }
            send_indices = [
                local_index_by_run_index[index]
                for index in sorted(participating_indices)
            ]
            send_shas = {sha_by_run_index[index] for index in participating_indices}
            handoff_pairs = []
            for left, right, distance in eligible_pairs:
                left_record = prepared[left]
                right_record = prepared[right]
                handoff_pairs.append({
                    "left_sha256": sha_by_run_index[left],
                    "right_sha256": sha_by_run_index[right],
                    "left_filename": str(left_record.get("filename") or Path(run["image_paths"][left]).name),
                    "right_filename": str(right_record.get("filename") or Path(run["image_paths"][right]).name),
                    "left_split": str(left_record.get("split") or ""),
                    "right_split": str(right_record.get("split") or ""),
                    "distance": int(distance) if request.method == "phash" else float(distance),
                    **({
                        "left_source_filename": left_record["image_path"].name,
                        "right_source_filename": right_record["image_path"].name,
                        "left_object_index": left_record["obj_index"],
                        "right_object_index": right_record["obj_index"],
                    } if use_crops else {}),
                })

            rounds = _round_ledger.load_rounds()
            round_ids = {row["round_id"] for row in rounds}
            target_round = request.round_id
            if not request.new_round and target_round is None and rounds:
                target_round = rounds[-1]["round_id"]
            if not request.new_round and target_round is not None and target_round not in round_ids:
                raise HTTPException(status_code=404, detail={
                    "code": "ROUND_NOT_FOUND",
                    "message": "The selected active-learning round no longer exists.",
                    "request_id": uuid.uuid4().hex,
                })

            class_options = list(dict.fromkeys(
                records[local_index_by_run_index[index]]["label"]
                for index in sorted(participating_indices)
                if records[local_index_by_run_index[index]]["label"]
            )) or ["object"]
            payload = {
                "kind": "duplicate_pair_review",
                "method": request.method,
                "model_id": request.model_id if request.method == "embedding" else None,
                "cross_split_only": request.cross_split_only,
                "pairs": handoff_pairs,
            }
            try:
                handoff_dir = _labeling_handoff.send_to_labeling(
                    records,
                    send_indices,
                    source="duplicate",
                    task=_labeling_handoff.TASK_VERIFY,
                    class_options=class_options,
                    manifest=manifest,
                    original_labels={
                        index: record["label"]
                        for index, record in enumerate(records)
                    },
                    payload=payload,
                    instructions=(
                        "Review each supplied pair together as a possible duplicate or split leak. "
                        "Keep/drop decisions are human review only; do not delete source images automatically."
                    ),
                )
                if handoff_dir is None:
                    raise ValueError("no images were materialized")
                spec = _labeling_handoff.load_spec(handoff_dir)
                sent_shas = [item["sha256"] for item in spec.get("items", [])]
                batch_id = str(spec.get("handoff_id") or Path(handoff_dir).name)
                if not sent_shas or not send_shas.intersection(sent_shas):
                    raise ValueError("the handoff contains no selected duplicate-review images")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                logger.exception("LV duplicate-pair handoff could not be materialized")
                raise HTTPException(status_code=422, detail={
                    "code": "DUPLICATE_HANDOFF_FAILED",
                    "message": "The duplicate-review images could not be prepared for Labeling. Check that the source files are still readable.",
                    "request_id": uuid.uuid4().hex,
                }) from exc

            _pool_registry.mark_sent(sent_shas, batch_id, tool="duplicate")
            created_round = request.new_round or not rounds
            if created_round:
                round_id = _round_ledger.start_round(
                    "duplicate",
                    {
                        "method": request.method,
                        "model_id": request.model_id if request.method == "embedding" else None,
                        "cross_split_only": request.cross_split_only,
                        "max_hamming": request.max_hamming,
                        "max_distance": request.max_distance,
                    },
                    "duplicate",
                )
            else:
                round_id = target_round or rounds[-1]["round_id"]
            _round_ledger.attach_batch(round_id, batch_id, len(sent_shas))
            return {
                "handoff_id": batch_id,
                "task": str(spec.get("task") or _labeling_handoff.TASK_VERIFY),
                "sent": len(sent_shas),
                "pair_count": len(handoff_pairs),
                "skipped_handled": len(handled_shas) if not request.include_handled else 0,
                "skipped_pairs": len(pairs) - len(eligible_pairs),
                "round_id": round_id,
                "created_round": created_round,
                "saved_to_local_inbox": True,
            }

    @app.post("/api/v1/runs/{run_id}/blocks")
    def get_kmeans_blocks(run_id: str, request: KMeansBlocksRequest) -> dict:
        with app.state.lock:
            run = app.state.runs.get(run_id)
            raw_by_model = app.state.raw_embeddings.get(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
        if run.get("mode") not in {"classifier", "detector"} or run.get("unit") not in {"image", "object"}:
            raise HTTPException(status_code=409, detail="KMeans blocks require a supported visualization run")
        raw = (raw_by_model or {}).get(request.model_id)
        if raw is None:
            raise HTTPException(status_code=404, detail="Raw embeddings are unavailable for this model")
        view = next((item for item in run["views"]
                     if item["model_id"] == request.model_id and item["method"] == request.method), None)
        if view is None:
            raise HTTPException(status_code=404, detail="The requested projection is unavailable")
        if request.confidence_min > request.confidence_max:
            raise HTTPException(status_code=422, detail="信心區間下限不可高於上限。")

        view_points = [
            point for point in view["points"]
            if (request.label_filter is None or point["label"] == request.label_filter)
            and (request.split_filter is None or point["split"] == request.split_filter)
            and (point.get("short_px") is None or point["short_px"] >= request.min_short_px)
            and (point.get("score") is None or request.confidence_min <= point["score"] <= request.confidence_max)
        ]
        if not view_points:
            raise HTTPException(status_code=422, detail="No images match the current filters")

        cache_key = (
            run_id, request.model_id, request.method, request.k,
            request.label_filter, request.split_filter, request.min_short_px,
            request.confidence_min, request.confidence_max,
        )
        with app.state.lock:
            base = app.state.block_cache.get(cache_key)
        if base is None:
            indices = np.asarray([int(point["index"]) for point in view_points], dtype=np.int64)
            coordinates = np.asarray([
                [float(point["x"]), float(point["y"]), float(point["z"])]
                for point in view_points
            ], dtype=np.float64)
            kk = max(1, min(request.k, len(indices)))
            fitted = KMeans(n_clusters=kk, n_init=4, random_state=42).fit(coordinates)
            counts = np.bincount(fitted.labels_, minlength=kk)
            centers = [
                {
                    "block_id": block_id,
                    "x": float(center[0]),
                    "y": float(center[1]),
                    "z": float(center[2]),
                    "count": int(counts[block_id]),
                }
                for block_id, center in enumerate(fitted.cluster_centers_)
            ]
            base = {
                "k": kk,
                "centers": centers,
                "assignments": {
                    int(index): int(block_id)
                    for index, block_id in zip(indices, fitted.labels_)
                },
                "points_by_index": {int(point["index"]): point for point in view_points},
            }
            with app.state.lock:
                app.state.block_cache[cache_key] = base

        block_points = [
            {**base["points_by_index"][index], "block_id": block_id}
            for index, block_id in sorted(base["assignments"].items())
        ]
        drilldown_points: list[dict] = []
        if request.block_id is not None:
            if request.block_id >= base["k"]:
                raise HTTPException(status_code=422, detail="The selected block is outside the current KMeans result")
            members = [
                index for index, block_id in sorted(base["assignments"].items())
                if block_id == request.block_id
            ]
            member_points = [base["points_by_index"][index] for index in members]
            member_vectors = raw[members]
            if len(members) > 2 and float(np.var(member_vectors)) > 0.0:
                projected = PCA(n_components=2, random_state=42).fit_transform(member_vectors)
            else:
                projected = np.asarray([[point["x"], point["y"]] for point in member_points])
            drilldown_points = [
                {**point, "x": float(xy[0]), "y": float(xy[1]), "z": 0.0}
                for point, xy in zip(member_points, projected)
            ]

        return {
            "k": base["k"],
            "centers": base["centers"],
            "points": block_points,
            "block_id": request.block_id,
            "drilldown_points": drilldown_points,
        }

    @app.get("/api/v1/runs/{run_id}/images/{index}")
    def get_run_image(run_id: str, index: int) -> Response:
        with app.state.lock:
            run = app.state.runs.get(run_id)
            if run is None:
                raise HTTPException(status_code=404, detail="Run not found")
            paths: list[Path] = run["image_paths"]
            if index < 0 or index >= len(paths):
                raise HTTPException(status_code=404, detail="Image not found")
            path = paths[index]
            expected = (run.get("_source_sha256") or [])[index] if run.get("_object_crop_paths") is not None else None
        try:
            content = path.read_bytes()
        except OSError as exc:
            raise HTTPException(status_code=404, detail="Image is no longer available") from exc
        if expected and hashlib.sha256(content).hexdigest() != expected:
            raise HTTPException(status_code=409, detail="原始影像已變更，請重新分析。")
        media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        return Response(content=content, media_type=media_type, headers={"Cache-Control": "no-store"})

    from react_investigation_work_log import work_log_router
    app.include_router(work_log_router(app, detector_batch_view, get_fp_case))

    static_dir = Path(__file__).resolve().parent.parent / "web" / "dist"
    if static_dir.is_dir():
        # NativeApp can serve the same build through its host, while direct local
        # runs and browser E2E use this same-origin fallback.
        app.mount("/", StaticFiles(directory=static_dir, html=True), name="react-web")

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=_configured_api_port())
