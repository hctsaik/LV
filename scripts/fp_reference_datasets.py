"""Local uploaded investigation datasets, compatible with the Streamlit registry."""
from __future__ import annotations

import json
import mimetypes
import os
import re
import shutil
import time
import uuid
from pathlib import Path, PurePosixPath
from threading import Lock
from typing import Literal

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from fp_case_store import FalsePositiveCaseStore, digest, utc_now
from fp_reference_import import IMAGE_SUFFIXES, MAX_BYTES, MAX_FILES, prepare_import


PREFIX = "/api/v1/fp-reference-datasets"
MAX_UPLOAD_BYTES = MAX_BYTES + 8 * 1024 * 1024
PREVIEW_LIFETIME = 60 * 60
DATASET_ID = re.compile(r"dataset_[A-Za-z0-9]{1,64}")
PREVIEW_ID = re.compile(r"preview_[0-9a-f]{32}")
IMAGE_ID = re.compile(r"image_[0-9a-f]{16}")


class ImportOptions(BaseModel):
    case_intake: bool = False
    annotation_role: Literal["prediction", "ground_truth"] = "prediction"
    annotation_format: Literal["yolo", "csv", "json"] = "yolo"
    coordinates: Literal["normalized", "pixels"] = "normalized"
    box_format: Literal["cxcywh", "xyxy"] = "cxcywh"
    class_map: dict[str, str] = Field(default_factory=dict, max_length=MAX_FILES)
    field_map: dict[str, str] = Field(default_factory=dict, max_length=7)
    pairings: dict[str, str] = Field(default_factory=dict, max_length=MAX_FILES)
    annotation_roles: dict[str, Literal["prediction", "ground_truth"]] = Field(default_factory=dict, max_length=MAX_FILES)


class SaveDataset(BaseModel):
    name: str = Field(min_length=1, max_length=240)


def _write_json(path: Path, body: dict) -> None:
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temp.write_text(json.dumps(body, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _public_images(images):
    results = []
    for row in images:
        annotation = row["annotation"]
        results.append({
            **{key: row.get(key) for key in ("id", "name", "sha256", "size", "duplicate_of", "annotation_name")},
            "annotation": {
                "status": annotation["status"], "role": annotation["role"],
                "boxes": annotation["boxes"], "error": annotation.get("error"),
            },
        })
    return results


def reference_dataset_summary(dataset: dict) -> dict:
    return {**{key: dataset[key] for key in ("id", "name", "created_at")}, "image_count": len(dataset["images"])}


def _public_dataset(dataset: dict) -> dict:
    return {**reference_dataset_summary(dataset), "images": _public_images(dataset["images"]),
            "errors": dataset.get("errors", []), "unpaired": dataset.get("unpaired", [])}


class ReferenceDatasetRegistry:
    def __init__(self, store: FalsePositiveCaseStore):
        self.store = store
        self.root = store.root / "datasets"
        self.previews = store.root / ".dataset-previews"
        self.root.mkdir(exist_ok=True)
        self.previews.mkdir(exist_ok=True)
        self._lock = Lock()

    def list(self) -> list[dict]:
        result = []
        for path in self.root.glob("dataset_*.json"):
            try:
                result.append(reference_dataset_summary(self.load(path.stem)))
            except (ValueError, OSError, KeyError, TypeError):
                continue
        return sorted(result, key=lambda row: (row["created_at"], row["id"]), reverse=True)

    def load(self, dataset_id: str) -> dict:
        if not DATASET_ID.fullmatch(dataset_id):
            raise ValueError("無效資料集 ID")
        path = self.root / f"{dataset_id}.json"
        if path.is_symlink():
            raise ValueError("資料集位置無效")
        try:
            body = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise KeyError("找不到資料集") from exc
        if not isinstance(body, dict) or body.get("id") != dataset_id or not isinstance(body.get("images"), list):
            raise ValueError("資料集紀錄無效")
        return body

    def _preview_path(self, preview_id: str) -> Path:
        if not PREVIEW_ID.fullmatch(preview_id):
            raise ValueError("預覽 ID 無效")
        return self.previews / preview_id

    def _read_preview(self, directory: Path) -> dict:
        if directory.is_symlink():
            raise ValueError("預覽位置無效")
        try:
            manifest = directory / "preview.json"
            if time.time() - manifest.stat().st_mtime <= PREVIEW_LIFETIME:
                return json.loads(manifest.read_text(encoding="utf-8"))
        except FileNotFoundError:
            pass
        raise KeyError("找不到匯入預覽，請重新預覽")

    def make_preview(self, files: list[UploadFile], options: ImportOptions) -> dict:
        if options.case_intake:
            names = [upload.filename for upload in files]
            if len(set(names)) != len(names):
                raise ValueError("本批有重複檔名，請改名，或到資料庫上傳保留目錄結構的 ZIP")
            if options.annotation_format != "yolo" or any(
                "/" in name or "\\" in name or PurePosixPath(name).suffix.lower() not in IMAGE_SUFFIXES | {".txt"}
                for name in names
            ):
                raise ValueError("直接收案支援圖片與同名 YOLO TXT，有資料夾或其他格式請使用調查資料庫")
        preview = prepare_import(((upload.filename, upload.file.read()) for upload in files),
                                 **options.model_dump(exclude={"case_intake"}))
        preview_id = "preview_" + uuid.uuid4().hex
        directory = self._preview_path(preview_id)
        with self._lock:
            for old in self.previews.iterdir():
                if PREVIEW_ID.fullmatch(old.name) and not old.is_symlink() and old.is_dir():
                    if time.time() - old.stat().st_mtime > PREVIEW_LIFETIME:
                        shutil.rmtree(old, ignore_errors=True)
            directory.mkdir(mode=0o700)
            try:
                for row in preview["images"]:
                    (directory / row["id"]).write_bytes(row.pop("data"))
                _write_json(directory / "preview.json", {**preview, "case_intake": options.case_intake})
            except BaseException:
                shutil.rmtree(directory, ignore_errors=True)
                raise
        return {**preview, "preview_id": preview_id, "images": _public_images(preview["images"])}

    def dataset_id_for_preview(self, preview_id: str) -> str:
        self._preview_path(preview_id)
        return "dataset_" + preview_id.removeprefix("preview_")

    def save(self, preview_id: str, name: str, *, case_intake: bool = False, kind: str = "reference") -> dict:
        directory = self._preview_path(preview_id)
        if not name.strip():
            raise ValueError("請輸入資料集名稱")
        dataset_id = self.dataset_id_for_preview(preview_id)
        with self._lock:
            try:
                dataset = self.load(dataset_id)
            except KeyError:
                dataset = None
            if dataset is not None:
                if bool(dataset.get("case_intake")) != case_intake:
                    raise ValueError("匯入來源已變更，請重新預覽")
                return dataset
            preview = self._read_preview(directory)
            if bool(preview.get("case_intake")) != case_intake:
                raise ValueError("匯入來源已變更，請重新預覽")
            if not preview["images"]:
                raise ValueError("資料集至少需要一張有效圖片")
            for row in preview["images"]:
                data = self._preview_bytes(directory, row)
                row["source"] = self.store.ingest(data, row["name"], kind=kind)
            result = {**preview, "id": dataset_id, "name": name.strip(), "created_at": utc_now()}
            _write_json(self.root / (dataset_id + ".json"), result)
            shutil.rmtree(directory, ignore_errors=True)
            return result

    def discard_preview(self, preview_id: str) -> None:
        directory = self._preview_path(preview_id)
        with self._lock:
            if not directory.is_symlink():
                shutil.rmtree(directory, ignore_errors=True)

    @staticmethod
    def _preview_bytes(directory: Path, row: dict) -> bytes:
        path = directory / row["id"]
        if not IMAGE_ID.fullmatch(row["id"]) or path.is_symlink():
            raise ValueError("預覽圖片位置無效")
        data = path.read_bytes()
        if digest(data) != row["sha256"]:
            raise ValueError("預覽圖片指紋不符，請重新預覽")
        return data

    def image(self, identity: str, image_id: str, *, preview: bool = False) -> tuple[bytes, str]:
        if not IMAGE_ID.fullmatch(image_id):
            raise ValueError("圖片 ID 無效")
        directory = self._preview_path(identity) if preview else None
        with self._lock:
            body = self._read_preview(directory) if directory is not None else self.load(identity)
            row = next((row for row in body["images"] if row["id"] == image_id), None)
            if row is None:
                raise KeyError("找不到資料集圖片")
            if directory is not None:
                data = self._preview_bytes(directory, row)
                media_type = row.get("media_type")
            else:
                source = row["source"]
                if source.get("sha256") != row.get("sha256"):
                    raise ValueError("資料集圖片指紋不符")
                path = self.store.image_path(source)
                data = path.read_bytes()
                if digest(data) != row["sha256"]:
                    raise ValueError("資料集圖片指紋不符")
                media_type = mimetypes.guess_type(path.name)[0]
        return data, media_type or "application/octet-stream"


def reference_dataset_router(registry: ReferenceDatasetRegistry) -> APIRouter:
    router = APIRouter(prefix=PREFIX)

    def call(action, *args, **kwargs):
        try:
            return action(*args, **kwargs)
        except KeyError as exc:
            raise HTTPException(404, detail=str(exc.args[0])) from exc
        except ValueError as exc:
            raise HTTPException(400, detail=str(exc)) from exc
        except OSError as exc:
            raise HTTPException(400, detail="資料集或暫存影像無法讀取／保存") from exc

    @router.get("")
    def list_datasets():
        return {"items": registry.list()}

    @router.post("/previews")
    async def preview_dataset(request: Request):
        if not request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
            raise HTTPException(415, detail="請以檔案表單上傳資料")
        exceeded = False

        async def bounded_stream():
            nonlocal exceeded
            total = 0
            async for chunk in request.stream():
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    exceeded = True
                    raise MultiPartException("上傳超過大小限制")
                yield chunk

        try:
            # The multipart parser retains large parts in temporary files.
            form = await MultiPartParser(request.headers, bounded_stream(), max_files=MAX_FILES, max_fields=1).parse()
        except MultiPartException as exc:
            raise HTTPException(413 if exceeded else 400, detail=exc.message) from exc
        try:
            raw = form.get("options", "{}")
            files = form.getlist("files")
            if not isinstance(raw, str) or not files or any(not isinstance(upload, UploadFile) or not upload.filename for upload in files):
                raise HTTPException(400, detail="請選擇圖片、紀錄或 ZIP")
            if sum(upload.size or 0 for upload in files) > MAX_BYTES:
                raise HTTPException(413, detail="上傳超過大小限制")
            try:
                options = ImportOptions.model_validate_json(raw)
            except ValidationError as exc:
                raise HTTPException(400, detail="匯入參數格式無效") from exc
            return await run_in_threadpool(call, registry.make_preview, files, options)
        finally:
            await form.close()

    @router.post("/previews/{preview_id}")
    def save_dataset(preview_id: str, body: SaveDataset):
        return _public_dataset(call(registry.save, preview_id, body.name))

    @router.delete("/previews/{preview_id}", status_code=204)
    def discard_preview(preview_id: str):
        call(registry.discard_preview, preview_id)
        return Response(status_code=204)

    def image_response(identity: str, image_id: str, *, preview: bool = False):
        data, media_type = call(registry.image, identity, image_id, preview=preview)
        return Response(data, media_type=media_type,
                        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})

    @router.get("/previews/{preview_id}/images/{image_id}")
    def preview_image(preview_id: str, image_id: str):
        return image_response(preview_id, image_id, preview=True)

    @router.get("/{dataset_id}")
    def get_dataset(dataset_id: str):
        return _public_dataset(call(registry.load, dataset_id))

    @router.get("/{dataset_id}/images/{image_id}")
    def dataset_image(dataset_id: str, image_id: str):
        return image_response(dataset_id, image_id)

    return router
