"""CleanLab export HTTP boundary. Resolve run and grants only on the worker."""
from __future__ import annotations

import sqlite3
import tempfile
import uuid
import zipfile
from pathlib import Path
from typing import Literal

from fastapi import HTTPException, Query, Request
from pydantic import BaseModel, Field
from starlette.responses import StreamingResponse

import cleanlab_export as exports


class DownloadRequest(BaseModel, extra="forbid", strict=True):
    snapshot_id: str = Field(pattern="^[a-f0-9]{64}$")
    export_version: str = Field(pattern="^[a-f0-9]{64}$")
    format: Literal["csv", "json", "yolo_zip"]


class Attachment(StreamingResponse):
    """Close and remove the private temporary file even when sending fails."""
    def __init__(self, stream, mime, filename):
        self.stream = stream
        size = stream.tell()
        stream.seek(0)
        super().__init__(iter(lambda: stream.read(1024 * 1024), b""), media_type=mime,
                         headers={"Content-Disposition": f'attachment; filename="{filename}"',
                                  "Cache-Control": "no-store", "Content-Length": str(size)})

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.stream.close()


def error(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status_code=status, detail={
        "code": code, "message": message, "request_id": uuid.uuid4().hex,
    })


def register_exports(app, get_store, resolve_folders):
    base = "/api/v1/runs/{run_id}/cleanlab/exports"

    def current(run_id, version=None, snapshot=None):
        def stale():
            return error(409, "CLEANLAB_STALE_SOURCE", "The run or source changed. Run Visualize again.")

        with app.state.lock:
            run = app.state.runs.get(run_id)
            if run is None:
                raise error(404, "NOT_FOUND", "Run not found.")
            if app.state.current_run_id != run_id:
                raise stale()
            generation = run.get("_cleanlab_label_version", 0)
            view = {**run, "records": [dict(row) for row in run["records"]]}
        if view.get("_cleanlab_grants"):
            resolve_folders(view["_cleanlab_folders"], view["_cleanlab_grants"])
        try:
            plan = exports.build_plan(view, get_store())
        except exports.ExportConflict as exc:
            raise stale() from exc
        # Parsing every annotation can take time. Check the revision heads after
        # that work, under the same guard used by save/restore and run swaps.
        expected = {row["record_id"]: row["record_revision"] for row in plan.rows if row["record_revision"]}
        with app.state.lock:
            if (app.state.current_run_id != run_id or app.state.runs.get(run_id) is not run
                    or generation != run.get("_cleanlab_label_version", 0)):
                raise stale()
            if get_store().list_revisions(plan.snapshot_id) != expected:
                raise error(409, "CLEANLAB_EXPORT_CHANGED", "Saved reviews changed. Preview again.")
        if snapshot is not None and snapshot != plan.snapshot_id:
            raise stale()
        if version is not None and version != plan.version:
            raise error(409, "CLEANLAB_EXPORT_CHANGED", "Saved reviews changed. Preview again.")
        return plan

    @app.get(base + "/preview")
    def preview(run_id: str, request: Request, view: Literal["all", "changed"] = "all",
                offset: int = Query(0, ge=0), limit: int = Query(30, ge=1, le=100),
                export_version: str | None = Query(None, pattern="^[a-f0-9]{64}$")):
        if (set(request.query_params) - {"view", "offset", "limit", "export_version"}
                or (offset and not export_version)):
            raise error(422, "INVALID_REQUEST", "Use an export version for subsequent pages.")
        plan = current(run_id, export_version)
        rows = plan.rows if view == "all" else [r for r in plan.rows if r["action"] != "keep"]
        return dict(schema_version=exports.SCHEMA, snapshot_id=plan.snapshot_id, export_version=plan.version,
                    counts=plan.counts, zip_available=not plan.blockers, zip_blockers=plan.blockers,
                    view=view, total=len(rows), offset=offset, limit=limit, rows=rows[offset:offset + limit])

    @app.post(base + "/download")
    def download(run_id: str, request: DownloadRequest):
        stream = None
        try:
            plan = current(run_id, request.export_version, request.snapshot_id)
            fmt = request.format
            if fmt == "yolo_zip" and plan.blockers:
                raise error(422, "CLEANLAB_ZIP_BLOCKED", plan.blockers[0]["message"])
            temp_root = Path(tempfile.gettempdir()).resolve()
            if any(temp_root.is_relative_to(root) for root in plan.roots):
                raise OSError("No separate staging directory")
            stream = tempfile.TemporaryFile(mode="w+b", dir=temp_root)
            if fmt == "yolo_zip":
                exports.write_archive(plan, stream)
                fmt = "zip"
            else:
                exports.write_report(plan, fmt, stream)
            stream.flush()
            current(run_id, plan.version, plan.snapshot_id)
            mime = {"csv": "text/csv", "json": "application/json", "zip": "application/zip"}[fmt]
            response = Attachment(stream, mime, f"cleanlab-{plan.version[:12]}.{fmt}")
            stream = None  # response owns the open file
            return response
        except exports.ExportConflict as exc:
            raise error(409, "CLEANLAB_STALE_SOURCE", "The source changed. Run Visualize again.") from exc
        except (OSError, zipfile.BadZipFile, zipfile.LargeZipFile, sqlite3.Error) as exc:
            raise error(500, "CLEANLAB_EXPORT_FAILED", "Unable to create the export. Retry.") from exc
        finally:
            if stream is not None:
                stream.close()
