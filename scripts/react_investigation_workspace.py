"""Workspace-scoped case APIs and staged investigation backups."""
from __future__ import annotations

from collections.abc import Callable
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import tempfile
import threading
import time
from urllib.parse import parse_qs
import uuid
import zipfile

from fastapi import APIRouter, HTTPException, Request
from starlette.concurrency import run_in_threadpool
from starlette.responses import FileResponse, JSONResponse

from fp_case_store import FalsePositiveCaseStore
from investigation_backup import MAX_EXPANDED_BYTES


WORKSPACE_API = "/api/v1/investigation/workspace"
# ZIP headers, the manifest and deflate overhead make an archive slightly
# larger than its expanded contents. Keep room for those and reject any ZIP
# the server could not later accept before offering it for download.
MAX_UPLOAD_BYTES = MAX_EXPANDED_BYTES + 512 * 1024**2
BACKUP_FILENAME = "lv-investigation-workspace.zip"
_SCOPED_API = {
    "fp-cases", "fp-case-work-log", "fp-reference-datasets", "external-model-assets",
    "external-model-profiles", "external-model-runtimes", "investigation",
}
_MANAGED_SUFFIX = re.compile(r"[0-9a-f]{10}(?:_restored_[0-9a-f]{10})*")


class InvestigationWorkspaces:
    def __init__(self, default_root: Path):
        self.root = default_root.resolve()
        self.lock = threading.RLock()
        self.scoped_apps = {}
        self.backup_files = None
        self.downloads: dict[str, tuple[Path, float]] = {}
        self.inspections: dict[tuple[Path, str], float] = {}

    def resolve(self, workspace_id: str) -> Path:
        prefix = self.root.name + "_restored_"
        if not workspace_id.startswith(prefix) or not _MANAGED_SUFFIX.fullmatch(workspace_id[len(prefix):]):
            raise ValueError("還原工作區位置無效，請由模型庫開啟已還原工作區。")
        directory = self.root.with_name(workspace_id)
        receipt = directory / "restore_receipt.json"
        try:
            if not directory.is_symlink() and directory.is_dir() and not receipt.is_symlink() and receipt.is_file():
                with receipt.open("rb") as source:
                    if json.loads(source.read(1024 * 1024)).get("schema_version") == 1:
                        return directory
        except (OSError, ValueError, AttributeError):
            pass
        raise ValueError("還原工作區位置無效，請由模型庫開啟已還原工作區。")

    def application(self, workspace_id: str, factory: Callable):
        directory = self.resolve(workspace_id)
        with self.lock:
            if workspace_id not in self.scoped_apps:
                self.scoped_apps[workspace_id] = factory(directory)
            return self.scoped_apps[workspace_id]

    def prune(self):
        cutoff = time.monotonic() - 3600
        for key, (_, created) in list(self.downloads.items()):
            if created < cutoff:
                self.download_path(key).unlink(missing_ok=True)
                del self.downloads[key]
        for key, created in list(self.inspections.items()):
            if created < cutoff:
                del self.inspections[key]

    def download_path(self, backup_id: str) -> Path:
        return Path(self.backup_files.name) / (backup_id + ".zip")

    def close(self):
        for application in self.scoped_apps.values():
            manager = getattr(application.state, "detector_job_manager", None)
            if manager is not None:
                manager.close()
        if self.backup_files is not None:
            self.backup_files.cleanup()


class InvestigationWorkspaceDispatch:
    """Dispatch only case APIs to a separately bound restored case store."""

    def __init__(self, app, workspaces: InvestigationWorkspaces, factory: Callable):
        self.app = app
        self.workspaces = workspaces
        self.factory = factory

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "").removeprefix("/api/v1/")
        if scope["type"] != "http" or path.split("/", 1)[0] not in _SCOPED_API:
            await self.app(scope, receive, send)
            return
        workspace = parse_qs(scope.get("query_string", b"").decode("ascii", "replace")).get("inv_workspace")
        if not workspace:
            await self.app(scope, receive, send)
            return
        try:
            if len(workspace) != 1:
                raise ValueError("請選擇一個還原工作區。")
            application = await run_in_threadpool(self.workspaces.application, workspace[0], self.factory)
        except (ValueError, OSError, sqlite3.DatabaseError) as exc:
            message = str(exc) if isinstance(exc, ValueError) else "無法開啟還原工作區。"
            response = JSONResponse(status_code=404, content={
                "code": "WORKSPACE_NOT_FOUND", "message": message, "request_id": uuid.uuid4().hex,
            })
            await response(scope, receive, send)
            return
        await application(scope, receive, send)


async def _receive_zip(request: Request, target) -> str:
    size = 0
    digest = hashlib.sha256()
    async for chunk in request.stream():
        size += len(chunk)
        if size > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="工作區備份 ZIP 不可超過 8.5 GiB。")
        digest.update(chunk)
        target.write(chunk)
    if not size:
        raise HTTPException(status_code=422, detail="請上傳工作區備份 ZIP。")
    target.seek(0)
    return digest.hexdigest()


def investigation_workspace_router(workspaces: InvestigationWorkspaces, store, case_lock) -> APIRouter:
    router = APIRouter(prefix=WORKSPACE_API)
    workspace_id = None if store.root == workspaces.root else store.root.name

    @router.get("")
    def current_workspace():
        return {"workspace_id": workspace_id, "max_upload_bytes": MAX_UPLOAD_BYTES}

    @router.post("/backup", status_code=201)
    def prepare_backup(include_models: bool = False):
        from investigation_backup import write_backup

        backup_id = uuid.uuid4().hex
        with workspaces.lock:
            workspaces.prune()
            if workspaces.backup_files is None:
                workspaces.backup_files = tempfile.TemporaryDirectory(prefix="lv-investigation-backups-")
            path = workspaces.download_path(backup_id)
        try:
            with case_lock:
                write_backup(store.root, path, include_models=include_models)
            if path.stat().st_size > MAX_UPLOAD_BYTES:
                raise ValueError("備份 ZIP 超過可還原大小上限，請減少工作區檔案後重試。")
        except (ValueError, OSError, KeyError, sqlite3.DatabaseError, zipfile.BadZipFile) as exc:
            path.unlink(missing_ok=True)
            raise _backup_failure(exc) from exc
        with workspaces.lock:
            workspaces.downloads[backup_id] = (store.root, time.monotonic())
        return {"backup_id": backup_id, "includes_models": include_models}

    @router.get("/backup/{backup_id}")
    def download_backup(backup_id: str):
        with workspaces.lock:
            workspaces.prune()
            prepared = workspaces.downloads.get(backup_id)
            if prepared is None or prepared[0] != store.root:
                raise HTTPException(status_code=404, detail="這份備份已失效，請重新建立備份。")
            path = workspaces.download_path(backup_id)
        return FileResponse(path, media_type="application/zip", filename=BACKUP_FILENAME,
                            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})

    @router.post("/inspect")
    async def inspect_workspace_backup(request: Request):
        from investigation_backup import inspect_backup

        try:
            with tempfile.TemporaryFile() as source:
                sha = await _receive_zip(request, source)
                manifest = await run_in_threadpool(inspect_backup, source)
        except (ValueError, OSError, KeyError, sqlite3.DatabaseError, zipfile.BadZipFile) as exc:
            raise _backup_failure(exc) from exc
        with workspaces.lock:
            workspaces.prune()
            workspaces.inspections[(store.root, sha)] = time.monotonic()
        return {"sha256": sha, "created_at": manifest["created_at"], "file_count": len(manifest["files"]),
                "includes_models": manifest["includes_models"]}

    @router.post("/restore", status_code=201)
    async def restore_workspace_backup(request: Request, sha256: str):
        from investigation_backup import managed_restore_destination, restore_backup

        try:
            with tempfile.TemporaryFile() as source:
                sha = await _receive_zip(request, source)
                with workspaces.lock:
                    workspaces.prune()
                    checked = sha == sha256 and (store.root, sha) in workspaces.inspections
                if not checked:
                    raise HTTPException(status_code=409, detail="備份檔已變更或檢查已失效，請重新檢查同一份備份。")
                destination = managed_restore_destination(workspaces.root)
                result = await run_in_threadpool(restore_backup, source, destination)
            cases = await run_in_threadpool(FalsePositiveCaseStore(destination).list)
        except (ValueError, OSError, KeyError, sqlite3.DatabaseError, zipfile.BadZipFile) as exc:
            raise _backup_failure(exc) from exc
        return {"workspace_id": destination.name, "first_case_id": cases[0]["id"] if cases else None,
                "files": result["files"], "includes_models": result["includes_models"]}

    return router


def _backup_failure(error: Exception) -> HTTPException:
    detail = str(error) if isinstance(error, ValueError) and not isinstance(error, zipfile.BadZipFile) else "無法讀取或寫入工作區備份。"
    return HTTPException(status_code=422, detail=detail)
