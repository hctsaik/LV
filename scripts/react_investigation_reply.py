"""Human-authored case replies and their portable evidence exports."""
from __future__ import annotations

from typing import Literal
import hashlib
import html as html_lib
import json
import os
import re
import uuid

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from starlette.responses import Response

import investigation_reply
from fp_case_store import public_case


class ReplyInput(BaseModel):
    expected_revision: int = Field(ge=1)
    text: str = ""
    evidence_ids: list[str] = Field(default_factory=list)
    image_ids: list[str] = Field(default_factory=list)
    relations: dict[str, Literal["support", "opposition", "pending"]] = Field(default_factory=dict)
    status: Literal["draft", "replied"] = "draft"


def reply_router(app):
    router = APIRouter(prefix="/api/v1/fp-cases/{case_id}/reply")

    def load(case_id, expected_revision):
        try:
            case = app.state.fp_case_store.load(case_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="找不到案件") from exc
        if case["revision"] != expected_revision:
            raise HTTPException(status_code=409, detail="案件已更新，請重新載入後再保存回覆。")
        return case

    @router.post("/draft")
    def draft(case_id: str, request: ReplyInput):
        with app.state.fp_case_lock:
            case = load(case_id, request.expected_revision)
            try:
                return {"text": investigation_reply.factual_draft(case, request.evidence_ids),
                        "warnings": investigation_reply.reply_review_warnings(case, request.evidence_ids)}
            except (ValueError, KeyError) as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.post("/preview")
    def preview(case_id: str, request: ReplyInput):
        with app.state.fp_case_lock:
            case = load(case_id, request.expected_revision)
            try:
                html = investigation_reply.render_reply_html(case, app.state.fp_case_store, text=request.text,
                    evidence_ids=request.evidence_ids, image_ids=request.image_ids, relations=request.relations)
            except (ValueError, KeyError, OSError) as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
        return Response(html, media_type="text/html", headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})

    @router.post("/versions", status_code=201)
    def save(case_id: str, request: ReplyInput):
        with app.state.fp_case_lock:
            case = load(case_id, request.expected_revision)
            try:
                html = investigation_reply.render_reply_html(case, app.state.fp_case_store, text=request.text,
                    evidence_ids=request.evidence_ids, image_ids=request.image_ids, relations=request.relations)
                html_bytes = html.encode("utf-8")
                sha = hashlib.sha256(html_bytes).hexdigest()
                filename = "reply_" + sha + ".html"
                snapshot = app.state.fp_case_store.assets / filename
                if snapshot.is_symlink():
                    raise ValueError("回覆快照位置無效")
                if snapshot.exists():
                    if hashlib.sha256(snapshot.read_bytes()).hexdigest() != sha:
                        raise ValueError("回覆快照內容與紀錄不符")
                else:
                    temporary = snapshot.with_name("." + uuid.uuid4().hex + ".tmp")
                    try:
                        temporary.write_bytes(html_bytes)
                        os.replace(temporary, snapshot)
                    finally:
                        temporary.unlink(missing_ok=True)
                revision = investigation_reply.make_reply_revision(case, text=request.text, evidence_ids=request.evidence_ids,
                    image_ids=request.image_ids, relations=request.relations)
                revision["reply_snapshot"] = {"asset": filename, "sha256": sha}
                revision["attribution_images"] = [{key: value for key, value in image.items() if key != "data"}
                    for image in investigation_reply.reply_attribution_images(case, app.state.fp_case_store, request.evidence_ids)]
                revision["reply_status"] = request.status
                case.setdefault("reply_revisions", []).append(revision)
                case["reply_status"] = request.status
                return {"case": public_case(app.state.fp_case_store.save(case))}
            except (ValueError, KeyError, OSError) as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.get("/versions/{version_index}/snapshot")
    def version_snapshot(case_id: str, version_index: int):
        with app.state.fp_case_lock:
            try:
                case = app.state.fp_case_store.load(case_id)
                versions = case.get("reply_revisions", [])
                if version_index < 0 or version_index >= len(versions):
                    raise HTTPException(status_code=404, detail="找不到回覆版本")
                revision = versions[version_index]
                snapshot = revision.get("reply_snapshot")
                if snapshot:
                    sha = snapshot.get("sha256", "")
                    name = snapshot.get("asset", "")
                    if not re.fullmatch(r"[a-f0-9]{64}", sha) or name != "reply_" + sha + ".html":
                        raise ValueError("回覆快照紀錄無效")
                    path = app.state.fp_case_store.assets / name
                    if path.is_symlink():
                        raise ValueError("回覆快照位置無效")
                    data = path.read_bytes()
                    if hashlib.sha256(data).hexdigest() != sha:
                        raise ValueError("回覆快照完整性檢查失敗")
                else:
                    # Older versions retained IDs only. Rebuild against the saved
                    # case revision, never silently substitute today's case.
                    with app.state.fp_case_store._connect() as db:
                        row = db.execute("SELECT body FROM history WHERE id=? AND revision=?",
                                         (case_id, revision.get("case_revision"))).fetchone()
                    if row is None:
                        raise ValueError("舊回覆未保存完整快照，且找不到當時案件版本")
                    historic = json.loads(row[0])
                    rebuilt = investigation_reply.render_reply_html(historic, app.state.fp_case_store,
                        text=revision.get("text", ""), evidence_ids=revision.get("evidence_ids", []),
                        image_ids=revision.get("image_ids", []), relations=revision.get("relations", {}),
                        created_at=revision.get("created_at") or "未記錄")
                    original_time = html_lib.escape(str(revision.get("created_at") or "未記錄"), quote=True)
                    rebuilt = rebuilt.replace("<body>", "<body><p><strong>舊版回覆：依當時案件紀錄重建，非原始保存快照。</strong> 原保存時間：" + original_time + "</p>", 1)
                    data = rebuilt.encode("utf-8")
            except KeyError as exc:
                raise HTTPException(status_code=404, detail="找不到案件") from exc
            except (OSError, ValueError) as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
        return Response(data, media_type="text/html", headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})

    @router.get("/appendix.zip")
    def appendix(case_id: str):
        with app.state.fp_case_lock:
            try:
                case = app.state.fp_case_store.load(case_id)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail="找不到案件") from exc
            data = investigation_reply.engineering_appendix(case)
        return Response(data, media_type="application/zip", headers={"Content-Disposition": 'attachment; filename="case-evidence.zip"', "Cache-Control": "no-store"})

    return router
