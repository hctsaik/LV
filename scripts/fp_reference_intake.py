"""Atomic case intake from an investigation dataset or confirmed upload."""
from __future__ import annotations

import copy
import json
import math
import sqlite3
import uuid
from pathlib import PurePosixPath
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from fp_case_store import checked_roi, digest, public_case, utc_now
from fp_reference_datasets import PREFIX, ReferenceDatasetRegistry, reference_dataset_summary


class DatasetIntakeRequest(BaseModel):
    operation_id: uuid.UUID
    title: str = Field(default="", max_length=240)
    source_kind: Literal["original", "screenshot"] = "original"
    mode: Literal["grouped", "split", "append"] = "grouped"
    case_id: str | None = None
    expected_revision: int | None = Field(default=None, gt=0)


class CaseIntakeConflict(ValueError):
    pass


def _source_kind(row, requested):
    source = row["source"]
    return "screenshot" if "screenshot" in (source.get("kind"), source.get("original_kind")) else requested


def _validate_rows(registry, rows):
    verified_assets = set()
    for row in rows:
        source = row["source"]
        if row["sha256"] != source["sha256"]:
            raise ValueError("資料集圖片指紋不符")
        key = (source["asset"], source["sha256"])
        if key not in verified_assets:
            registry.store.image_path(source)
            verified_assets.add(key)
        annotation = row["annotation"]
        if annotation["role"] not in {"prediction", "ground_truth"} or annotation["status"] not in {"provided", "empty", "error", "missing"}:
            raise ValueError("資料集紀錄的狀態或角色無效")
        if annotation["status"] != "provided" and annotation["boxes"]:
            raise ValueError("無有效配對的資料集紀錄不能包含標註框")
        for box in annotation["boxes"]:
            checked_roi(box["box"])
            if not isinstance(box["class"], str) or not box["class"].strip():
                raise ValueError("資料集標註框缺少類別")
            if annotation["role"] == "prediction":
                score = box.get("score")
                if not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
                    raise ValueError("資料集模型預測需要有效分數")


def _new_source(row, source_kind):
    source = row["source"]
    return {
        **{key: copy.deepcopy(source[key]) for key in ("sha256", "asset", "size")},
        "id": "s_" + uuid.uuid4().hex[:12],
        "name": PurePosixPath(row["name"]).name[:240],
        "kind": source_kind,
        "added_at": utc_now(),
    }


def _add_records(store, case, rows, dataset_id, requested_kind):
    imports = case.setdefault("material_imports", [])
    existing_imports = set(imports)
    sources = {(source["sha256"], source["kind"]): source for source in case["sources"]}
    existing_boxes = {(item["source_id"], tuple(item["roi"]), item["label"]) for item in case["items"]}
    for row in rows:
        kind = _source_kind(row, requested_kind)
        key = (row["sha256"], kind)
        source = sources.get(key)
        if source is None:
            source = _new_source(row, kind)
            store.add_source(case, source)
            sources[key] = source
        import_key = digest((dataset_id + row["id"] + source["id"]).encode())
        if import_key in existing_imports:
            continue
        annotation = row["annotation"]
        case["evidence"].append({
            "id": "e_" + uuid.uuid4().hex[:12], "role": "imported_record",
            "text": "匯入現場紀錄／標註（待人工覆核）", "at": utc_now(),
            "dataset_id": dataset_id, "dataset_image_id": row["id"], "source_id": source["id"],
            "annotation": annotation,
        })
        for box in annotation["boxes"]:
            label = box["class"][:256]
            roi = checked_roi(box["box"])
            key = (source["id"], tuple(roi), label)
            if key in existing_boxes:
                continue
            store.add_region(case, source["id"], roi, label,
                             box.get("score") if annotation["role"] == "prediction" else None,
                             origin="imported_" + annotation["role"])
            existing_boxes.add(key)
        imports.append(import_key)
        existing_imports.add(import_key)


def _summary(cases, operation_id):
    receipts = [case["material_intake_receipts"][operation_id] for case in cases]
    return {"cases": [public_case(case) for case in cases],
            "added_sources": sum(row["sources"] for row in receipts),
            "added_regions": sum(row["regions"] for row in receipts)}


def _check_intake_request(request: DatasetIntakeRequest) -> None:
    if request.mode == "append":
        if not request.case_id or request.expected_revision is None:
            raise ValueError("補入案件需要指定案件及其目前版本")
    elif request.case_id is not None or request.expected_revision is not None:
        raise ValueError("建立案件時請選擇合併或逐張建立")


def _new_case_id(operation_id: str, index: int) -> str:
    return "case_" + digest(f"{operation_id}/{index}".encode())[:16]


def intake_reference_dataset(registry: ReferenceDatasetRegistry, dataset_id: str, request: DatasetIntakeRequest):
    _check_intake_request(request)
    store = registry.store
    operation_id = request.operation_id.hex
    signature = digest(json.dumps([dataset_id, request.model_dump(mode="json")], sort_keys=True).encode())
    rows = registry.load(dataset_id)["images"]
    if not rows:
        raise ValueError("資料集沒有可匯入影像")
    groups = [[row] for row in rows] if request.mode == "split" else [rows]
    if request.mode == "append":
        case_ids = [request.case_id]
    else:
        case_ids = [_new_case_id(operation_id, index) for index in range(len(groups))]
    existing = []
    for case_id in case_ids:
        try:
            existing.append(store.load(case_id))
        except KeyError:
            existing.append(None)
    receipts = [(case or {}).get("material_intake_receipts", {}).get(operation_id) for case in existing]
    if any(receipt is not None for receipt in receipts):
        if not all(receipt and receipt["signature"] == signature for receipt in receipts):
            raise CaseIntakeConflict("此匯入已使用不同設定，請重新確認匯入")
        return _summary(existing, operation_id)
    if request.mode == "append":
        if existing[0] is None:
            raise KeyError("找不到案件")
        if existing[0]["revision"] != request.expected_revision:
            raise CaseIntakeConflict("案件已更新，請重新載入後再匯入")
    elif any(case is not None for case in existing):
        raise CaseIntakeConflict("此匯入已使用不同設定，請重新確認匯入")

    _validate_rows(registry, rows)
    staged = []
    for case_id, group, case in zip(case_ids, groups, existing):
        source_count = len(case["sources"]) if case is not None else 0
        region_count = len(case["items"]) if case is not None else 0
        if case is None:
            first = group[0]
            title = request.title.strip()
            if title and request.mode == "split":
                title = f"{title} · {first['name']}"
            source = _new_source(first, _source_kind(first, request.source_kind))
            case = store.new_case(source, title or first["name"])
            case["id"] = case_id
        _add_records(store, case, group, dataset_id, request.source_kind)
        case.setdefault("material_intake_receipts", {})[operation_id] = {
            "signature": signature, "sources": len(case["sources"]) - source_count,
            "regions": len(case["items"]) - region_count,
        }
        staged.append(case)
    try:
        return _summary(store.save_many(staged), operation_id)
    except (ValueError, sqlite3.IntegrityError) as exc:
        raise CaseIntakeConflict("案件已更新，請重新載入後再匯入") from exc


def intake_uploaded_dataset(registry: ReferenceDatasetRegistry, preview_id: str, request: DatasetIntakeRequest):
    _check_intake_request(request)
    dataset_id = registry.dataset_id_for_preview(preview_id)
    name = request.title.strip()
    try:
        dataset = registry.load(dataset_id)
    except KeyError:
        if request.mode == "append":
            case = registry.store.load(request.case_id)
            if case["revision"] != request.expected_revision:
                raise CaseIntakeConflict("案件已更新，請重新載入後再匯入")
            name = name or case["title"]
        else:
            try:
                registry.store.load(_new_case_id(request.operation_id.hex, 0))
            except KeyError:
                pass
            else:
                raise CaseIntakeConflict("此匯入已使用不同設定，請重新確認匯入")
        dataset = registry.save(preview_id, name or "報案圖片", case_intake=True, kind=request.source_kind)
    if not dataset.get("case_intake"):
        raise ValueError("匯入來源已變更，請重新預覽")
    return {**intake_reference_dataset(registry, dataset_id, request), "dataset": reference_dataset_summary(dataset)}


def reference_dataset_intake_router(registry: ReferenceDatasetRegistry, case_lock) -> APIRouter:
    router = APIRouter(prefix=PREFIX)

    def submit(operation, identity: str, body: DatasetIntakeRequest):
        with case_lock:
            try:
                return operation(registry, identity, body)
            except KeyError as exc:
                raise HTTPException(404, detail="找不到資料集、案件或其影像紀錄") from exc
            except CaseIntakeConflict as exc:
                raise HTTPException(409, detail=str(exc)) from exc
            except (ValueError, TypeError) as exc:
                raise HTTPException(422, detail=str(exc)) from exc
            except OSError as exc:
                raise HTTPException(422, detail="無法讀取資料集影像，請修復原始影像來源") from exc

    @router.post("/{dataset_id}/intake")
    def intake(dataset_id: str, body: DatasetIntakeRequest):
        return submit(intake_reference_dataset, dataset_id, body)

    @router.post("/previews/{preview_id}/intake")
    def intake_upload(preview_id: str, body: DatasetIntakeRequest):
        return submit(intake_uploaded_dataset, preview_id, body)

    return router
