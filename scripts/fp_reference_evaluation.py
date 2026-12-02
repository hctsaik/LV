"""Build fixed evaluation data from a saved reference dataset and human review."""
from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, StrictBool

from fp_case_store import checked_roi
from fp_external_evaluation import validate_evaluation_manifest
from fp_reference_datasets import DATASET_ID, MAX_FILES, PREFIX, ReferenceDatasetRegistry


class ReferenceEvaluationConfirmation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    include: StrictBool = True
    truth: Literal["normal", "defect"] | None = None
    verified: StrictBool = False
    reviewer: str = Field(default="", max_length=240)
    annotations_complete: StrictBool = False
    group_id: str = Field(default="", max_length=240)


class ReferenceEvaluationReview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    purpose: Literal["case_regression", "independent"] = "case_regression"
    independent_declared: StrictBool = False
    split_basis: str = Field(default="", max_length=2000)
    confirmations: dict[str, ReferenceEvaluationConfirmation] = Field(max_length=MAX_FILES)


class ReferenceEvaluationSelection(ReferenceEvaluationReview):
    dataset_id: Annotated[str, Field(pattern=f"^{DATASET_ID.pattern}$")]
    dataset_fingerprint: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


def _complete_boxes(annotation: dict) -> list[dict]:
    boxes = annotation.get("boxes")
    status = annotation.get("status")
    if (
        annotation.get("role") != "ground_truth"
        or status not in {"empty", "provided"}
        or not isinstance(boxes, list)
        or bool(boxes) != (status == "provided")
    ):
        raise ValueError("完整框評估需要有效人工標註；缺檔或模型預測不算真值")
    result = []
    for box in boxes:
        if not isinstance(box, dict) or not isinstance(box.get("class"), str) or not box["class"].strip():
            raise ValueError("評估框需要類別名稱")
        result.append({"class": box["class"], "box": checked_roi(box.get("box", []))})
    return result


def build_reference_evaluation_manifest(
    registry: ReferenceDatasetRegistry, dataset_id: str, review: ReferenceEvaluationReview
) -> tuple[dict, str]:
    """Return a server-only manifest and the hash of its path-free review data."""
    if review.purpose == "independent" and (
        not review.independent_declared or not review.split_basis.strip()
    ):
        raise ValueError("請確認獨立性與切分依據")
    dataset = registry.load(dataset_id)
    images = dataset["images"]
    if set(review.confirmations).difference(image["id"] for image in images):
        raise ValueError("覆核項目與目前資料集不符，請重新載入")
    rows = []
    for image in images:
        confirmation = review.confirmations.get(image["id"])
        if confirmation is None or not confirmation.include:
            continue
        if confirmation.verified is not True or confirmation.truth is None or not confirmation.reviewer.strip():
            raise ValueError("每張納入影像需要人工確認真值與覆核者")
        source = image.get("source")
        sha = image.get("sha256")
        if not isinstance(source, dict) or not sha or source.get("sha256") != sha:
            raise ValueError("資料集圖片指紋不符，請重新匯入")
        path = registry.store.image_path(source)
        if path.is_symlink() or path.resolve().parent != registry.store.assets.resolve():
            raise ValueError("資料集圖片位置不符，請重新匯入")

        row = {
            "id": image["id"],
            "path": str(path),
            "sha256": sha,
            "truth": confirmation.truth,
            "verified": True,
            "reviewer": confirmation.reviewer,
            "group_id": confirmation.group_id,
        }
        if confirmation.annotations_complete:
            row.update(boxes=_complete_boxes(image.get("annotation") or {}), annotations_complete=True)
        rows.append(row)
    return validate_evaluation_manifest(
        {
            "schema_version": 1,
            "purpose": review.purpose,
            "dataset_id": dataset_id,
            "items": rows,
            "independent_declared": review.independent_declared,
            "split_basis": review.split_basis,
        },
        registry.store,
    )


def resolve_reference_evaluation(
    registry: ReferenceDatasetRegistry, selection: ReferenceEvaluationSelection
) -> dict:
    manifest, fingerprint = build_reference_evaluation_manifest(registry, selection.dataset_id, selection)
    if fingerprint != selection.dataset_fingerprint:
        raise ValueError("評估覆核內容已變更，請重新驗證資料集")
    return manifest


def reference_evaluation_router(registry: ReferenceDatasetRegistry) -> APIRouter:
    router = APIRouter(prefix=PREFIX)

    @router.post("/{dataset_id}/evaluation-manifest")
    def validate_reference_evaluation(dataset_id: str, review: ReferenceEvaluationReview) -> dict:
        try:
            manifest, fingerprint = build_reference_evaluation_manifest(registry, dataset_id, review)
        except KeyError as exc:
            raise HTTPException(404, detail="找不到資料集") from exc
        except ValueError as exc:
            raise HTTPException(422, detail=str(exc)) from exc
        except OSError as exc:
            raise HTTPException(422, detail="無法讀取評估資料集，請重新匯入") from exc
        for row in manifest["items"]:
            row.pop("path")
        return {"dataset_fingerprint": fingerprint, "manifest": manifest}

    return router
