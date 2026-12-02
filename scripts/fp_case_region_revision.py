"""Evidence-preserving corrections of case regions and review candidates."""
from __future__ import annotations

import copy
import uuid
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from fp_case_store import FalsePositiveCaseStore, checked_roi, public_case, utc_now


class RegionRevisionRequest(BaseModel):
    expected_revision: int = Field(gt=0)
    operation: Literal["revise", "withdraw", "restore"]
    reason: str = Field(min_length=1, max_length=4000)
    label: str | None = Field(default=None, max_length=256)
    roi: list[float] | None = Field(default=None, min_length=4, max_length=4)


def _source_id(row: dict):
    return row.get("source_id") or row.get("source", {}).get("id")


def _references_region(evidence: dict, item_id: str, attribution_ids: set[str]) -> bool:
    for entry in (evidence, evidence.get("details") or {}):
        if not isinstance(entry, dict):
            continue
        if any(entry.get(field) == item_id for field in ("item_id", "id", "query_item_id", "candidate_id", "original_item_id")):
            return True
        attribution_id = entry.get("attribution_evidence_id")
        if isinstance(attribution_id, str) and attribution_id in attribution_ids:
            return True
        ids = entry.get("candidate_ids")
        if isinstance(ids, (list, tuple)) and item_id in ids:
            return True
    return False


def revise_region(case: dict, item_id: str, request: RegionRevisionRequest, *, candidate: bool = False) -> dict:
    reason = request.reason.strip()
    if not reason:
        raise ValueError("請填寫修正／撤回／恢復原因")
    rows = case["candidates" if candidate else "items"]
    item = next((row for row in rows if row["id"] == item_id), None)
    if item is None:
        raise KeyError("找不到指定區域或候選")
    withdrawn = bool(item.get("withdrawn"))
    operation = request.operation
    if withdrawn and operation != "restore":
        raise ValueError("此項目已撤回，請先恢復")
    if not withdrawn and operation == "restore":
        raise ValueError("此項目目前有效，無須恢復")
    if operation != "revise" and (request.roi is not None or request.label is not None):
        raise ValueError("請先恢復項目，再單獨修正範圍或名稱")

    roi = checked_roi(request.roi) if request.roi is not None else item["roi"]
    label = request.label if request.label is not None else item.get("label", "")
    if candidate and roi != item["roi"]:
        raise ValueError("對照候選的範圍屬於原搜尋證據，請重新搜尋新的範圍")
    if operation != "withdraw" and any(
        row["id"] != item_id and not row.get("withdrawn") and _source_id(row) == _source_id(item)
        and row["roi"] == roi and row.get("label", "") == label for row in rows
    ):
        raise ValueError("相同區域與類別已存在")

    before = copy.deepcopy(item)
    at = utc_now()
    now_withdrawn = operation == "withdraw"
    changed = roi != item["roi"] or label != item.get("label", "") or withdrawn != now_withdrawn
    attribution_ids = set()
    if not candidate:
        attribution_ids = {row["evidence_id"] for row in case.get("attributions", [])
                           if row.get("item_id") == item_id and row.get("evidence_id")}
    case.setdefault("region_history", []).append({
        "item": before, "candidate": candidate, "at": at, "reason": reason, "operation": operation,
    })
    item.update(roi=list(roi), label=label, withdrawn=now_withdrawn)
    if changed:
        item["review"] = {"verdict": "pending", "reviewer": "", "reason": "", "at": at}
        item["region_version"] = int(item.get("region_version", 0)) + 1
        item.pop("external_target", None)
        if not candidate:
            for search in case.get("searches", []):
                if search.get("query_item_id") == item_id or search.get("attribution_evidence_id") in attribution_ids:
                    search["query_revision_stale"] = True
    affected = {evidence["id"] for evidence in case["evidence"] if _references_region(evidence, item_id, attribution_ids)}
    affected.update(entry["item"]["evidence_id"] for entry in case["region_history"]
                    if entry.get("candidate") == candidate and entry.get("item", {}).get("id") == item_id
                    and entry["item"].get("evidence_id"))
    for claim in case.get("claims", []):
        if affected.intersection(claim.get("refs", [])):
            claim.update(needs_review=True, review_reason="引用區域已修正／撤回，請重新核對")
    evidence_id = "e_" + uuid.uuid4().hex[:12]
    item["evidence_id"] = evidence_id
    case["evidence"].append({
        "id": evidence_id, "role": "region_revision", "text": "區域修正／撤回／恢復", "at": at,
        "item_id": item_id, "candidate": candidate, "operation": operation,
        "before": before, "after": copy.deepcopy(item), "reason": reason,
    })
    return item


def _conflict(message="案件已在另一個視窗更新，請重新載入後再儲存。") -> HTTPException:
    return HTTPException(409, detail={"code": "CASE_REVISION_CONFLICT", "message": message, "request_id": uuid.uuid4().hex})


def case_region_revision_router(store: FalsePositiveCaseStore, case_lock) -> APIRouter:
    router = APIRouter(prefix="/api/v1/fp-cases")

    def apply(case_id: str, item_id: str, body: RegionRevisionRequest, *, candidate: bool):
        with case_lock:
            try:
                case = store.load(case_id)
            except KeyError as exc:
                raise HTTPException(404, detail="找不到誤逮案件") from exc
            if case["revision"] != body.expected_revision:
                raise _conflict()
            try:
                revise_region(case, item_id, body, candidate=candidate)
            except KeyError as exc:
                raise HTTPException(404, detail=exc.args[0]) from exc
            except (TypeError, ValueError) as exc:
                raise HTTPException(422, detail=str(exc)) from exc
            try:
                saved = store.save(case)
            except ValueError as exc:
                raise _conflict(str(exc)) from exc
            return {"case": public_case(saved), "item_id": item_id}

    @router.patch("/{case_id}/regions/{item_id}/revision")
    def revise_case_region(case_id: str, item_id: str, body: RegionRevisionRequest):
        return apply(case_id, item_id, body, candidate=False)

    @router.patch("/{case_id}/candidates/{item_id}/revision")
    def revise_candidate(case_id: str, item_id: str, body: RegionRevisionRequest):
        return apply(case_id, item_id, body, candidate=True)

    return router
