"""Checksummed ZIP snapshots of the Streamlit and React investigation stores."""
from __future__ import annotations

from contextlib import ExitStack, closing
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sqlite3
import stat
import tempfile
from typing import BinaryIO
import uuid
import zipfile

MAX_EXPANDED_BYTES = 8 * 1024**3
MAX_FILES = 100000
MAX_MANIFEST_BYTES = 10 * 1024**2
CHUNK_SIZE = 1024 * 1024
DB_TABLES = {
    "cases.sqlite3": ("cases", "history"),
    "models/registry.sqlite": ("assets", "revisions"),
    "external_models/registry.sqlite3": ("assets", "revisions", "inspections"),
    "investigation_jobs/jobs.sqlite": ("jobs",),
}
MODEL_DATABASES = {
    "models": "models/registry.sqlite",
    "external_models": "external_models/registry.sqlite3",
}
INCLUDED_DIRS = {"assets", "datasets", "models", "external_models", "investigation_jobs", "external", "training"}
WEIGHT_PREFIXES = tuple(root + "/assets/" for root in MODEL_DATABASES)
RESERVED_NAMES = {"CON", "PRN", "AUX", "NUL"} | {f"COM{i}" for i in range(1, 10)} | {f"LPT{i}" for i in range(1, 10)}
SHA256 = re.compile(r"[0-9a-f]{64}")
BackupInput = bytes | str | Path | BinaryIO
BackupOutput = str | Path | BinaryIO


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _safe_name(name):
    if not isinstance(name, str) or not name or len(name) > 4096 or "\\" in name:
        raise ValueError("Backup contains an invalid archive path")
    path = PurePosixPath(name)
    if path.is_absolute() or str(path) != name or not path.parts or len(path.parts) > 64:
        raise ValueError("Backup contains a noncanonical archive path")
    for part in path.parts:
        if (part in {".", ".."} or ":" in part or part.endswith((".", " "))
                or part.split(".")[0].upper() in RESERVED_NAMES or any(ord(char) < 32 for char in part)):
            raise ValueError("Backup contains an unsafe archive path")
    if name != "manifest.json" and name not in DB_TABLES and path.parts[0] not in INCLUDED_DIRS:
        raise ValueError("Backup contains files outside the investigation workspace")
    return name


def _temporary_path(path):
    return any(part == "pending" or part.startswith((".pending-", ".upload-")) for part in path.parts) or path.name.endswith(
        (".tmp", "-wal", "-shm", "-journal")
    )


def _checked_path(root, name):
    relative = PurePosixPath(_safe_name(name))
    path = root / relative
    # A symlink to another file in this workspace can still change its identity.
    for parent in (path, *path.parents):
        if parent == root:
            break
        if parent.is_symlink():
            raise ValueError("Workspace symlinks are not supported by portable backup")
    if not path.resolve().is_relative_to(root):
        raise ValueError("Workspace path is outside the investigation directory")
    return path


def _copy_checked(source, target=None, *, max_bytes=MAX_EXPANDED_BYTES):
    sha = hashlib.sha256()
    size = 0
    while chunk := source.read(CHUNK_SIZE):
        size += len(chunk)
        if size > max_bytes:
            raise ValueError("Backup member exceeds its declared or configured size")
        sha.update(chunk)
        if target is not None:
            target.write(chunk)
    return size, sha.hexdigest()


def _read_sqlite(path):
    con = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=5)
    con.execute("PRAGMA trusted_schema=OFF")
    return con


def _locks_and_snapshots(root, temporary, stack):
    locks = {}
    for relative in DB_TABLES:
        source = _checked_path(root, relative)
        if source.is_file():
            lock = sqlite3.connect(source, timeout=5)
            stack.callback(lock.close)
            stack.enter_context(lock)
            lock.execute("PRAGMA trusted_schema=OFF")
            # Reserve the writer slot; use another connection for online backup.
            lock.execute("BEGIN IMMEDIATE")
            locks[relative] = lock
    jobs = locks.get("investigation_jobs/jobs.sqlite")
    if jobs and jobs.execute("SELECT COUNT(*) FROM jobs WHERE state IN ('queued','running')").fetchone()[0]:
        raise ValueError("Finish or cancel queued/running investigation jobs before backing up")
    snapshots = {}
    for relative in locks:
        destination = temporary / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        with closing(_read_sqlite(root / relative)) as source, closing(sqlite3.connect(destination)) as target:
            source.backup(target)
        snapshots[relative] = destination
    return snapshots


def _check_db_schema(con, relative):
    if con.execute("PRAGMA quick_check").fetchone()[0] != "ok":
        raise ValueError("Backup SQLite database is corrupt")
    tables = {row[0] for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    required = set(DB_TABLES[relative])
    # Older React registries can be opened before the inspection table is initialized.
    if relative == MODEL_DATABASES["external_models"]:
        required.remove("inspections")
    if relative in MODEL_DATABASES.values():
        required.add("profiles")
    if not required <= tables:
        raise ValueError("Backup is missing a required workspace table")
    if con.execute("SELECT 1 FROM sqlite_master WHERE type='trigger' LIMIT 1").fetchone():
        raise ValueError("Backup contains unsupported SQLite triggers")
    return [table for table in DB_TABLES[relative] if table in tables]


def _verify_referenced_assets(root, snapshots):
    verified = {}

    def verify(relative, sha=None):
        if sha is not None and (not isinstance(sha, str) or not SHA256.fullmatch(sha)):
            raise ValueError("Backup contains an invalid asset checksum")
        if relative not in verified:
            path = _checked_path(root, relative)
            if not path.is_file():
                raise ValueError("A referenced source or completed artifact is missing")
            with path.open("rb") as source:
                verified[relative] = _copy_checked(source)[1]
        if sha is not None and verified[relative] != sha:
            raise ValueError("A referenced source or completed artifact failed integrity verification")

    def visit(value):
        if isinstance(value, dict):
            if isinstance(value.get("asset"), str) and "sha256" in value:
                asset = value["asset"]
                if PurePosixPath(asset).name != asset or not value["sha256"]:
                    raise ValueError("Backup contains an invalid source asset")
                verify("assets/" + asset, value["sha256"])
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    for relative in ("cases.sqlite3", "investigation_jobs/jobs.sqlite"):
        if relative not in snapshots:
            continue
        with closing(_read_sqlite(snapshots[relative])) as con:
            for table in _check_db_schema(con, relative):
                for (body,) in con.execute(f"SELECT body FROM {table}"):
                    value = json.loads(body)
                    visit(value)
                    if table in {"cases", "history"}:
                        for record in value.get("training_exports", []):
                            if "zip_file" in record:
                                if (not re.fullmatch(r"case_[0-9a-f]{16}", value["id"])
                                        or record["zip_file"] != record["id"] + ".zip"
                                        or not re.fullmatch(r"training_[0-9a-f]{12}", record["id"])):
                                    raise ValueError("Backup contains an invalid training export")
                                verify(f"training/{value['id']}/{record['zip_file']}")
                    if table == "jobs" and value.get("state") == "succeeded":
                        for artifact in value.get("artifacts", []):
                            if not artifact["sha256"]:
                                raise ValueError("Backup is missing a job artifact checksum")
                            verify(f"investigation_jobs/{value['id']}/artifacts/{artifact['path']}", artifact["sha256"])
    for dataset in (root / "datasets").glob("*.json"):
        path = _checked_path(root, dataset.relative_to(root).as_posix())
        visit(json.loads(path.read_text(encoding="utf-8")))
    return verified


def _registered_weights(root, snapshots, include_models):
    inventory = []
    for model_root, relative in MODEL_DATABASES.items():
        if relative not in snapshots:
            continue
        with closing(_read_sqlite(snapshots[relative])) as con:
            _check_db_schema(con, relative)
            for (body,) in con.execute("SELECT body FROM assets"):
                asset = json.loads(body)
                sha, suffix, size = asset["sha256"], asset["format"], asset["size"]
                if (not isinstance(sha, str) or not SHA256.fullmatch(sha) or suffix not in {"onnx", "pt"}
                        or asset["relative_path"] != f"assets/{sha}.{suffix}" or type(size) is not int or size <= 0):
                    raise ValueError("Backup contains invalid model weight metadata")
                name = f"{model_root}/{asset['relative_path']}"
                if include_models:
                    path = _checked_path(root, name)
                    if not path.is_file() or path.stat().st_size != size:
                        raise ValueError("A model weight file is missing or corrupted; restore it or omit model weights")
                    with path.open("rb") as source:
                        if _copy_checked(source, max_bytes=size)[1] != sha:
                            raise ValueError("A model weight file failed integrity verification")
                inventory.append({"path": name, "sha256": sha, "size": size})
    return inventory


def _workspace_files(root, snapshots, registered_weights):
    files = dict(snapshots)
    for directory in INCLUDED_DIRS:
        base = _checked_path(root, directory)
        if not base.is_dir():
            continue
        for path in base.rglob("*"):
            relative = path.relative_to(root)
            name = relative.as_posix()
            if _temporary_path(relative) or name in DB_TABLES:
                continue
            if name.startswith(WEIGHT_PREFIXES) and name not in registered_weights:
                continue
            _checked_path(root, name)
            if path.is_file():
                files[name] = path
            elif not path.is_dir():
                raise ValueError("Workspace links and special files are not supported")
    if len({name.casefold() for name in files}) != len(files):
        raise ValueError("Workspace contains duplicate or case-colliding paths")
    return files


def write_backup(workspace_root, target: BackupOutput, *, include_models=False, max_bytes=MAX_EXPANDED_BYTES):
    """Write a bounded workspace ZIP to a path or writable binary stream."""
    root = Path(workspace_root).resolve()
    if not _checked_path(root, "cases.sqlite3").is_file():
        raise ValueError("Select an existing investigation workspace")
    with tempfile.TemporaryDirectory(prefix="lv-snapshot-") as temporary, ExitStack() as stack:
        snapshots = _locks_and_snapshots(root, Path(temporary), stack)
        references = _verify_referenced_assets(root, snapshots)
        weights = _registered_weights(root, snapshots, include_models)
        if include_models:
            references.update({row["path"]: row["sha256"] for row in weights})
        files = _workspace_files(root, snapshots, {row["path"] for row in weights} if include_models else set())
        if references.keys() - files.keys():
            raise ValueError("A referenced workspace file is missing from the snapshot")
        if len(files) > MAX_FILES or sum(path.stat().st_size for path in files.values()) > max_bytes:
            raise ValueError("Workspace backup exceeds configured file/size limits")
        entries = []
        total = 0
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
            for name, path in sorted(files.items()):
                with path.open("rb") as source, archive.open(name, "w", force_zip64=True) as member:
                    size, sha = _copy_checked(source, member, max_bytes=max_bytes - total)
                if name in references and references[name] != sha:
                    raise ValueError("A referenced workspace file changed during backup")
                entries.append({"path": name, "size": size, "sha256": sha})
                total += size
            manifest = _json({
                "schema_version": 1, "kind": "lv_investigation_workspace", "created_at": datetime.now(timezone.utc).isoformat(),
                "origin_workspace": str(root), "includes_models": bool(include_models),
                "omitted_model_weights": [] if include_models else weights,
                "files": entries, "excluded": ["recomputable embedding caches", "unfinished job staging files",
                    "SQLite journal/WAL sidecars", "files outside the workspace (original links remain provenance)"],
                "restore_policy": "fresh_workspace_only",
            }).encode()
            if len(manifest) > MAX_MANIFEST_BYTES:
                raise ValueError("Workspace backup manifest exceeds the configured size limit")
            archive.writestr("manifest.json", manifest)


def create_backup(workspace_root, *, include_models=False, max_bytes=MAX_EXPANDED_BYTES):
    buffer = io.BytesIO()
    write_backup(workspace_root, buffer, include_models=include_models, max_bytes=max_bytes)
    return buffer.getvalue()


def _inspect_archive(archive, max_bytes):
    infos = archive.infolist()
    if (len(infos) > MAX_FILES + 1
            or sum(info.file_size for info in infos if info.filename != "manifest.json") > max_bytes):
        raise ValueError("Backup exceeds expanded file/size limits")
    names = {}
    paths = {}
    for info in infos:
        name = _safe_name(info.filename)
        path = PurePosixPath(name)
        if info.is_dir() or name in INCLUDED_DIRS or stat.S_IFMT(info.external_attr >> 16) not in {0, stat.S_IFREG}:
            raise ValueError("Backup links and special files are not supported")
        if name in names:
            raise ValueError("Backup contains duplicate paths")
        names[name] = info
        for node in (path, *path.parents):
            value = node.as_posix()
            if value == ".":
                continue
            entry = (value, node == path)
            if paths.setdefault(value.casefold(), entry) != entry:
                raise ValueError("Backup contains case-colliding or conflicting paths")
    if "manifest.json" not in names or names["manifest.json"].file_size > MAX_MANIFEST_BYTES:
        raise ValueError("Backup manifest is missing or too large")
    manifest = json.loads(archive.read(names.pop("manifest.json")))
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1 or manifest.get("kind") != "lv_investigation_workspace":
        raise ValueError("Unsupported workspace backup schema")
    if (not isinstance(manifest.get("origin_workspace"), str) or not isinstance(manifest.get("includes_models"), bool)
            or not isinstance(manifest.get("created_at"), str)):
        raise ValueError("Invalid backup workspace metadata")
    entries = manifest.get("files", [])
    if not isinstance(entries, list) or len(entries) != len(names) or "cases.sqlite3" not in names:
        raise ValueError("Invalid backup manifest or missing cases database")
    omitted = manifest.get("omitted_model_weights", [])
    if not isinstance(omitted, list) or len(omitted) > MAX_FILES or (manifest["includes_models"] and omitted):
        raise ValueError("Invalid backup model weight inventory")
    omitted_names = set()
    for row in omitted:
        if not isinstance(row, dict):
            raise ValueError("Invalid omitted model weight")
        name, sha, size = _safe_name(row.get("path")), row.get("sha256"), row.get("size")
        if (not name.startswith(WEIGHT_PREFIXES) or name in omitted_names
                or not isinstance(sha, str) or not SHA256.fullmatch(sha) or type(size) is not int or size <= 0):
            raise ValueError("Invalid omitted model weight")
        omitted_names.add(name)
    if not manifest["includes_models"] and any(name.startswith(WEIGHT_PREFIXES) for name in names):
        raise ValueError("Backup contains model weights that are not declared")
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Invalid backup manifest entry")
        info = names.pop(_safe_name(entry.get("path")), None)
        size, sha = entry.get("size"), entry.get("sha256")
        if (info is None or type(size) is not int or size != info.file_size
                or not isinstance(sha, str) or not SHA256.fullmatch(sha)):
            raise ValueError("Backup inventory does not match its manifest")
        with archive.open(info) as stream:
            if _copy_checked(stream, max_bytes=size) != (size, sha):
                raise ValueError("Backup checksum verification failed")
    return manifest


def inspect_backup(data: BackupInput, *, max_bytes=MAX_EXPANDED_BYTES):
    """Check the archive envelope, inventory, expanded size, and every checksum."""
    with zipfile.ZipFile(io.BytesIO(data) if isinstance(data, (bytes, bytearray, memoryview)) else data) as archive:
        return _inspect_archive(archive, max_bytes)


def _relocate(value, origin, destination):
    if isinstance(value, dict):
        return {key: _relocate(item, origin, destination) for key, item in value.items()}
    if isinstance(value, list):
        return [_relocate(item, origin, destination) for item in value]
    if isinstance(value, str) and origin:
        normalized, base = value.replace("\\", "/"), origin.replace("\\", "/").rstrip("/")
        left, right = (normalized.casefold(), base.casefold()) if len(base) > 1 and base[1] == ":" else (normalized, base)
        if left == right:
            return str(destination)
        if left.startswith(right + "/"):
            suffix = normalized[len(base) + 1:]
            relative = PurePosixPath(suffix)
            if str(relative) != suffix or relative.is_absolute() or any(
                part in {".", ".."} or ":" in part or any(ord(char) < 32 for char in part) for part in relative.parts
            ):
                raise ValueError("Backup contains an unsafe owned path reference")
            return str(destination / relative)
    return value


def _restore_portability(staging, destination, manifest):
    origin = manifest["origin_workspace"]
    for path in staging.rglob("*.json"):
        value = json.loads(path.read_text(encoding="utf-8"))
        moved = _relocate(value, origin, destination)
        if moved != value:
            path.write_text(_json(moved), encoding="utf-8")
    for relative in DB_TABLES:
        path = staging / relative
        if not path.is_file():
            continue
        with closing(sqlite3.connect(path)) as con, con:
            con.execute("PRAGMA trusted_schema=OFF")
            for table in _check_db_schema(con, relative):
                for rowid, body in con.execute(f"SELECT rowid, body FROM {table}"):
                    value = json.loads(body)
                    moved = _relocate(value, origin, destination)
                    if table == "jobs":
                        if moved["state"] in {"queued", "running"}:
                            moved.update(state="interrupted", stage="interrupted",
                                         error="Restored unfinished job; retry in the restored workspace")
                        moved["owner_pid"] = moved["worker_pid"] = None
                        moved["request_hash"] = _sha(_json({
                            "task": moved["task"], "payload": moved["payload"], "context": moved.get("context", {}),
                        }).encode())
                        for artifact in moved.get("artifacts", []):
                            name = f"investigation_jobs/{moved['id']}/artifacts/{artifact['path']}"
                            artifact_path = _checked_path(staging, name)
                            if not artifact_path.is_file():
                                raise ValueError("Backup is missing a referenced completed job artifact")
                            with artifact_path.open("rb") as stream:
                                artifact["size"], artifact["sha256"] = _copy_checked(stream)
                        con.execute("UPDATE jobs SET state=?,body=? WHERE rowid=?", (moved["state"], _json(moved), rowid))
                    elif moved != value:
                        con.execute(f"UPDATE {table} SET body=? WHERE rowid=?", (_json(moved), rowid))


def restore_backup(data: BackupInput, destination, *, max_bytes=MAX_EXPANDED_BYTES):
    """Validate first, then publish only into a fresh directory."""
    desired = Path(destination).expanduser()
    if desired.is_symlink():
        raise ValueError("Restore destination cannot be a symlink")
    destination = desired.resolve()
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ValueError("Restore requires a fresh workspace; existing data will not be overwritten")
    with zipfile.ZipFile(io.BytesIO(data) if isinstance(data, (bytes, bytearray, memoryview)) else data) as archive:
        manifest = _inspect_archive(archive, max_bytes)
        entries = [entry for entry in manifest["files"] if not _temporary_path(PurePosixPath(entry["path"]))]
        destination.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".lv-restore-", dir=destination.parent)).resolve()
        try:
            for entry in entries:
                path = staging / entry["path"]
                path.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(entry["path"]) as source, path.open("xb") as target:
                    if _copy_checked(source, target, max_bytes=entry["size"]) != (entry["size"], entry["sha256"]):
                        raise ValueError("Backup checksum verification failed during restoration")
            snapshots = {relative: staging / relative for relative in DB_TABLES if (staging / relative).is_file()}
            _verify_referenced_assets(staging, snapshots)
            weights = _registered_weights(staging, snapshots, manifest["includes_models"])
            _restore_portability(staging, destination, manifest)
            omitted = [] if manifest["includes_models"] else weights
            receipt = {
                "schema_version": 1, "restored_at": datetime.now(timezone.utc).isoformat(),
                "original_manifest_sha256": _sha(_json(manifest).encode()), "includes_models": manifest["includes_models"],
                "omitted_model_weights": omitted, "paths_relocated": True,
            }
            (staging / "restore_receipt.json").write_text(_json(receipt), encoding="utf-8")
            if destination.exists():
                destination.rmdir()
            os.replace(staging, destination)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    return {"workspace_root": str(destination), "files": len(entries),
            "includes_models": manifest["includes_models"], "omitted_model_weights": omitted}


def managed_restore_destination(workspace_root):
    root = Path(workspace_root).resolve()
    return root.parent / (root.name + "_restored_" + uuid.uuid4().hex[:10])
