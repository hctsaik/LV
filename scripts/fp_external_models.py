"""Content-addressed ONNX and YOLO assets with immutable inference profiles."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import sqlite3
import tempfile
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from fp_external_runtime import DEFAULT_CONFIG, config_checked

MAX_MODEL_BYTES = 1024 * 1024 * 1024
YOLO_RUNTIME_RELEASES = {"legacy-8.3.203": "8.3.203", "modern-8.4.142": "8.4.142"}
YOLO_HEADS = {"one_to_many", "one_to_one"}
YOLO_CONFIG_FIELDS = {"family", "backend", "runtime_id", "runtime_release", "head_path", "nms", "output_contract"}
PORTABLE_CONFIG_FIELDS = (set(DEFAULT_CONFIG) | YOLO_CONFIG_FIELDS) - {"model_path"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _safe_filename(value: str) -> str:
    name = str(value or "").replace("\\", "/").split("/")[-1].strip()
    if not name or any(ord(char) < 32 for char in name):
        raise ValueError("模型檔名無效")
    suffix = Path(name).suffix.lower()
    if suffix not in {".onnx", ".pt"}:
        raise ValueError("外部模型僅接受單檔 ONNX（.onnx）或 YOLO checkpoint（.pt）")
    return name.removesuffix(Path(name).suffix)[:240-len(suffix)] + suffix


def _digest_file(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def _public_asset(asset: dict | None) -> dict | None:
    if asset is None:
        return None
    return {key: asset[key] for key in ("sha256", "name", "format", "size")}


def _yolo_identity(config: dict, *, legacy: bool = False) -> tuple[str, str]:
    runtime = config.get("runtime_id", "legacy-8.3.203" if legacy else None)
    head = config.get("head_path", "one_to_many" if legacy else None)
    if not isinstance(runtime, str) or runtime not in YOLO_RUNTIME_RELEASES:
        raise ValueError("請選擇受支援且已檢查的 YOLO 執行版本")
    if config.get("runtime_release", YOLO_RUNTIME_RELEASES[runtime]) != YOLO_RUNTIME_RELEASES[runtime]:
        raise ValueError("YOLO 執行版本與已檢查的套件版本不符")
    if not isinstance(head, str) or head not in YOLO_HEADS or (runtime.startswith("legacy-") and head != "one_to_many"):
        raise ValueError("請選擇此執行版本支援且已檢查的 YOLO head")
    return runtime, head


def _checked_inspection(sha: str, inspection: dict) -> dict:
    if not isinstance(inspection, dict) or inspection.get("model_sha256") != sha:
        raise ValueError("YOLO 檢查結果與已匯入模型指紋不符")
    runtime, head = _yolo_identity(inspection)
    family = inspection.get("family")
    if family not in ("yolov5", "yolov8", "yolo11", "yolo12", "yolo26"):
        raise ValueError("找不到可用的 YOLO 偵測模型檢查結果")
    defaults = inspection.get("default_config")
    if not isinstance(defaults, dict):
        raise ValueError("YOLO 檢查結果缺少模型設定")
    clean = {key: value for key, value in defaults.items() if key in PORTABLE_CONFIG_FIELDS}
    clean.update(runtime_id=runtime, runtime_release=YOLO_RUNTIME_RELEASES[runtime], head_path=head,
                 family=family, backend="pytorch_yolo", nms=head == "one_to_many")
    if "output_contract" in inspection:
        clean["output_contract"] = inspection["output_contract"]
    fields = {key: inspection[key] for key in ("class_names", "available_head_paths", "gradient_capabilities", "output_contract", "package_versions") if key in inspection}
    return {**fields, "model_sha256": sha, "runtime_id": runtime, "runtime_release": YOLO_RUNTIME_RELEASES[runtime],
            "head_path": head, "family": family, "default_config": clean}


class ExternalModelRegistry:
    """Store uploaded model bytes by SHA-256 and immutable profile revisions."""

    def __init__(self, workspace_root: str | Path):
        workspace = Path(workspace_root).resolve()
        self.root = workspace / "external_models"
        self.legacy_root = workspace / "models"
        self.assets = self.root / "assets"
        self.assets.mkdir(parents=True, exist_ok=True)
        self.db = self.root / "registry.sqlite3"
        with self._connect() as con:
            con.execute("CREATE TABLE IF NOT EXISTS assets (sha TEXT PRIMARY KEY, body TEXT NOT NULL)")
            con.execute("CREATE TABLE IF NOT EXISTS profiles (id TEXT PRIMARY KEY, revision INTEGER NOT NULL, created_at TEXT NOT NULL)")
            con.execute("CREATE TABLE IF NOT EXISTS profile_library (id TEXT PRIMARY KEY, name TEXT NOT NULL, archived INTEGER NOT NULL)")
            con.execute("CREATE TABLE IF NOT EXISTS revisions (id TEXT NOT NULL, revision INTEGER NOT NULL, body TEXT NOT NULL, PRIMARY KEY(id, revision))")
            con.execute("CREATE TABLE IF NOT EXISTS inspections (sha TEXT NOT NULL, runtime TEXT NOT NULL, head TEXT NOT NULL, body TEXT NOT NULL, PRIMARY KEY(sha, runtime, head))")

    @contextmanager
    def _connect(self):
        con = sqlite3.connect(self.db, timeout=30)
        con.row_factory = sqlite3.Row
        try:
            with con:
                yield con
        finally:
            con.close()

    def ingest_file(self, staged_path: str | Path, filename: str, *, max_bytes: int = MAX_MODEL_BYTES) -> dict:
        name = _safe_filename(filename)
        staged = Path(staged_path).resolve()
        if not staged.is_file():
            raise ValueError("模型上傳內容不存在")
        if staged.parent != self.assets.resolve():
            raise ValueError("模型暫存位置無效")
        size = staged.stat().st_size
        if size <= 0 or size > max_bytes:
            raise ValueError(f"模型檔案須介於 1 byte 與 {max_bytes} bytes")
        content_sha = _digest_file(staged)
        suffix = Path(name).suffix
        destination = self.assets / f"{content_sha}{suffix}"
        asset = {
            "sha256": content_sha,
            "name": name,
            "format": suffix[1:],
            "size": size,
            "relative_path": f"assets/{content_sha}{suffix}",
            "created_at": _now(),
        }
        with self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            previous = con.execute("SELECT body FROM assets WHERE sha=?", (content_sha,)).fetchone()
            if previous and json.loads(previous[0])["format"] != asset["format"]:
                raise ValueError("相同模型位元組已使用另一種檔案格式匯入")
            if destination.is_symlink():
                raise ValueError("已保存的模型檔案位置無效")
            if destination.exists():
                if _digest_file(destination) != content_sha:
                    raise ValueError("已保存的模型內容指紋不符")
                staged.unlink(missing_ok=True)
            else:
                # The temporary file and final asset share a directory.
                os.replace(staged, destination)
            con.execute("INSERT OR IGNORE INTO assets VALUES (?,?)", (content_sha, _json(asset)))
            row = con.execute("SELECT body FROM assets WHERE sha=?", (content_sha,)).fetchone()
        return json.loads(row[0])

    def ingest(self, data: bytes, filename: str, *, max_bytes: int = MAX_MODEL_BYTES) -> dict:
        """Convenience entry point for small fixtures and direct API tests."""
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise ValueError("模型上傳內容必須是位元組")
        name = _safe_filename(filename)
        if not data or len(data) > max_bytes:
            raise ValueError(f"模型檔案須介於 1 byte 與 {max_bytes} bytes")
        fd, temporary = tempfile.mkstemp(prefix=".upload-", suffix=".tmp", dir=self.assets)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
            return self.ingest_file(temporary, name, max_bytes=max_bytes)
        finally:
            Path(temporary).unlink(missing_ok=True)

    def asset(self, sha: str) -> dict:
        if len(str(sha)) != 64 or any(char not in "0123456789abcdef" for char in str(sha)):
            raise ValueError("模型內容指紋格式無效")
        with self._connect() as con:
            row = con.execute("SELECT body FROM assets WHERE sha=?", (sha,)).fetchone()
        if row is None:
            raise ValueError("找不到已匯入的模型內容")
        return json.loads(row[0])

    def asset_path(self, sha: str, *, verify: bool = True) -> Path:
        return self._asset_path(self.root, self.asset(sha), verify=verify)

    def attachment_status(self, profile_id: str, revision: int) -> list[dict]:
        profile = self.get(profile_id, revision)
        items = []
        for role, asset in (("deployment", profile["asset"]), ("gradient", profile.get("gradient_asset"))):
            if not asset:
                continue
            root = self._profile_asset_root(profile, role)
            try:
                self._asset_path(root, asset, verify=False)
                available = True
            except ValueError:
                available = False
            items.append({"role": role, "asset": asset, "available": available})
        return items

    def prepare_reattachment(self, profile_id: str, revision: int, role: str, expected_sha: str) -> tuple[dict, Path]:
        profile = self.get(profile_id, revision)
        asset = profile.get("gradient_asset") if role == "gradient" else profile["asset"]
        if not asset or asset["sha256"] != expected_sha:
            raise ValueError("模型權重與所選版本紀錄的 SHA-256 不符")
        if self._profile_asset_root(profile, role) == self.legacy_root:
            with self._legacy_connect() as con:
                row = con.execute("SELECT body FROM assets WHERE sha=?", (expected_sha,)).fetchone() if con else None
            if row is None:
                raise ValueError("找不到該版本的舊版權重紀錄")
            registered = json.loads(row[0])
            root = self.legacy_root
        else:
            registered = self.asset(expected_sha)
            root = self.root
        relative = f"assets/{expected_sha}.{asset['format']}"
        if (asset["format"] not in {"onnx", "pt"} or registered.get("relative_path") != relative
                or any(registered.get(key) != asset[key] for key in ("sha256", "format", "size"))):
            raise ValueError("權重紀錄與所選模型版本不符")
        destination = root / relative
        if destination.parent.resolve() != destination.parent or destination.is_symlink():
            raise ValueError("模型權重儲存位置無效")
        destination.parent.mkdir(exist_ok=True)
        return registered, destination

    def reattach_file(self, staged: Path, filename: str, asset: dict, destination: Path) -> None:
        if Path(_safe_filename(filename)).suffix != f".{asset['format']}":
            raise ValueError("請選擇與原始模型相同的檔案格式")
        if staged.stat().st_size != asset["size"] or _digest_file(staged) != asset["sha256"]:
            raise ValueError("檔案的 SHA-256 與此模型版本紀錄不符，請選擇原始權重")
        try:
            # Publish only if the original location is still vacant.
            os.link(staged, destination)
        except FileExistsError:
            if destination.is_symlink() or not destination.is_file() or _digest_file(destination) != asset["sha256"]:
                raise ValueError("原位置已有不同內容，已保留現有檔案") from None

    @staticmethod
    def _asset_path(root: Path, asset: dict, *, verify: bool = True) -> Path:
        relative = f"assets/{asset['sha256']}.{asset['format']}"
        source = root / relative
        path = source.resolve()
        if (asset.get("relative_path", relative) != relative or asset["format"] not in {"onnx", "pt"}
                or source.is_symlink() or path.parent != root.resolve() / "assets" or not path.is_file()):
            raise ValueError("模型檔案不存在，請重新匯入原始模型")
        if verify and _digest_file(path) != asset["sha256"]:
            raise ValueError("模型檔案完整性檢查失敗，請重新匯入原始模型")
        return path

    def _profile_asset_root(self, profile: dict, role: str) -> Path:
        key = "gradient_asset_storage" if role == "gradient" else "asset_storage"
        origin = profile.get(key, "legacy" if profile.get("legacy") else "external")
        return self.legacy_root if origin == "legacy" else self.root

    def record_inspection(self, sha: str, runtime_id: str, inspection: dict) -> dict:
        if self.asset(sha)["format"] != "pt":
            raise ValueError("YOLO checkpoint 檢查僅接受已匯入的 .pt 檔")
        checked = _checked_inspection(sha, inspection)
        if checked["runtime_id"] != runtime_id:
            raise ValueError("YOLO 檢查的執行版本與要求不符")
        with self._connect() as con:
            con.execute("INSERT OR REPLACE INTO inspections VALUES (?,?,?,?)",
                        (sha, runtime_id, checked["head_path"], _json(checked)))
        return checked

    def inspection(self, sha: str, runtime: str, head: str) -> dict | None:
        with self._connect() as con:
            row = con.execute("SELECT body FROM inspections WHERE sha=? AND runtime=? AND head=?",
                              (sha, runtime, head)).fetchone()
        return json.loads(row[0]) if row else None

    def _profile_config(self, config: dict, asset: dict) -> tuple[dict, dict | None]:
        if not isinstance(config, dict) or "model_path" in config:
            raise ValueError("模型設定不得指定本機路徑；請先匯入模型檔案")
        inspection = None
        supplied = copy.deepcopy(config)
        extra = {}
        if asset["format"] == "pt":
            runtime, head = _yolo_identity(supplied)
            inspection = self.inspection(asset["sha256"], runtime, head)
            if inspection is None:
                raise ValueError("請先確認信任來源並檢查這個 YOLO checkpoint、執行版本與 head")
            defaults = inspection["default_config"]
            if supplied.get("output_format", defaults.get("output_format")) != defaults.get("output_format"):
                raise ValueError("YOLO 輸出結構必須符合已檢查的 head")
            if supplied.get("class_names", defaults.get("class_names")) != defaults.get("class_names"):
                raise ValueError("YOLO 類別與順序必須符合已檢查的 checkpoint")
            for field in YOLO_CONFIG_FIELDS:
                if field in supplied and supplied.pop(field) != defaults.get(field):
                    raise ValueError(f"YOLO 設定 {field} 與已檢查的模型不符")
            extra = {key: defaults[key] for key in YOLO_CONFIG_FIELDS if key in defaults}
            supplied = {**{key: value for key, value in defaults.items() if key in DEFAULT_CONFIG}, **supplied}
        validated = config_checked({**supplied, "model_path": "internal-content-addressed"})
        validated.pop("model_path", None)
        return {**validated, **extra}, inspection

    def _gradient(self, sha: str | None, config: dict | None) -> dict:
        if sha is None:
            if config is not None:
                raise ValueError("請先匯入 Grad-CAM 的 YOLO checkpoint")
            return {}
        asset = self.asset(sha)
        if asset["format"] != "pt" or config is None:
            raise ValueError("Grad-CAM 需使用已檢查的 .pt 模型與對應設定")
        self.asset_path(sha)
        checked, inspection = self._profile_config(config, asset)
        return {"gradient_asset": _public_asset(asset), "gradient_config": checked, "gradient_inspection": inspection}

    @staticmethod
    def _field_metadata(metadata: dict | None) -> dict:
        if metadata is None:
            return {}
        if not isinstance(metadata, dict) or set(metadata) - {"station_name", "machine_rules", "based_on_revision"}:
            raise ValueError("現場資訊格式無效")
        station = metadata.get("station_name", "")
        rules = metadata.get("machine_rules", "")
        if not isinstance(station, str) or not isinstance(rules, str) or len(station) > 240 or len(rules) > 4000:
            raise ValueError("現場站點或機台規則格式無效")
        based_on = metadata.get("based_on_revision")
        if based_on is not None and (type(based_on) is not int or based_on < 1):
            raise ValueError("來源版本格式無效")
        return {"station_name": station.strip(), "machine_rules": rules.strip(),
                **({"based_on_revision": based_on} if based_on is not None else {}),
                "field_provenance": {"station_name": "user_reported" if station.strip() else "unknown",
                                     "machine_rules": "user_reported_unverified" if rules.strip() else "unknown"}}

    def create(self, name: str, asset_sha256: str, config: dict, *,
               gradient_asset_sha256: str | None = None, gradient_config: dict | None = None,
               metadata: dict | None = None) -> dict:
        label = str(name).strip()[:240]
        if not label:
            raise ValueError("請輸入模型設定名稱")
        asset = self.asset(asset_sha256)
        self.asset_path(asset_sha256)
        checked, inspection = self._profile_config(config, asset)
        profile_id = asset["format"] + "_" + uuid.uuid4().hex[:16]
        body = {
            "schema_version": 1,
            "id": profile_id,
            "revision": 1,
            "name": label,
            "created_at": _now(),
            "metadata": self._field_metadata(metadata),
            "asset": _public_asset(asset),
            "config": checked,
            **({"inspection": inspection} if inspection else {}),
            **self._gradient(gradient_asset_sha256, gradient_config),
        }
        with self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            con.execute("INSERT INTO profiles VALUES (?,?,?)", (profile_id, 1, body["created_at"]))
            con.execute("INSERT INTO revisions VALUES (?,?,?)", (profile_id, 1, _json(body)))
        return self.get(profile_id)

    def get(self, profile_id: str, revision: int | None = None) -> dict:
        with self._connect() as con:
            profile = con.execute("SELECT revision FROM profiles WHERE id=?", (profile_id,)).fetchone()
            if profile is None:
                return self._legacy_profile(profile_id, revision)
            selected = revision or int(profile[0])
            row = con.execute("SELECT body FROM revisions WHERE id=? AND revision=?", (profile_id, selected)).fetchone()
            library = con.execute("SELECT name, archived FROM profile_library WHERE id=?", (profile_id,)).fetchone()
        if row is None:
            raise ValueError("找不到外部模型設定版本")
        body = json.loads(row[0])
        body["latest_revision"] = int(profile[0])
        body["archived"] = bool(library and library["archived"])
        if revision is None and library:
            body["name"] = library["name"]
        return body

    def list(self, *, include_archived: bool = False) -> list[dict]:
        with self._connect() as con:
            ids = con.execute("SELECT id FROM profiles ORDER BY created_at DESC").fetchall()
        profiles = [self.get(row[0]) for row in ids]
        with self._legacy_connect() as con:
            if con is not None:
                for row in con.execute("SELECT id FROM profiles"):
                    try:
                        profiles.append(self._legacy_profile(row[0], None))
                    except ValueError:
                        continue
        return sorted((profile for profile in profiles if include_archived or not profile.get("archived")),
                      key=lambda profile: profile["created_at"], reverse=True)

    def update_library(self, profile_id: str, expected_revision: int, *, name: str, archived: bool) -> dict:
        name = name.strip()
        if not name:
            raise ValueError("請輸入模型顯示名稱")
        current = self.get(profile_id)
        with self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            row = con.execute("SELECT revision FROM profiles WHERE id=?", (profile_id,)).fetchone()
            overlay = con.execute("SELECT MAX(revision) AS revision FROM revisions WHERE id=?", (profile_id,)).fetchone()
            latest = row["revision"] if row else max(current["latest_revision"], overlay["revision"] or 0)
            if latest != expected_revision:
                raise ValueError("模型設定已在另一個視窗更新，請重新載入")
            con.execute("INSERT INTO profile_library VALUES (?,?,?) ON CONFLICT(id) DO UPDATE SET name=excluded.name, archived=excluded.archived",
                        (profile_id, name, int(archived)))
        return self.get(profile_id)

    @contextmanager
    def _legacy_connect(self):
        path = self.legacy_root / "registry.sqlite"
        if self.legacy_root.is_symlink() or path.is_symlink() or not path.is_file():
            yield None
            return
        con = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=5)
        con.row_factory = sqlite3.Row
        try:
            yield con
        finally:
            con.close()

    def _legacy_profile(self, profile_id: str, revision: int | None) -> dict:
        with self._legacy_connect() as con:
            profile = con.execute("SELECT * FROM profiles WHERE id=?", (profile_id,)).fetchone() if con is not None else None
            if profile is None:
                raise ValueError("找不到外部模型設定")
            legacy_revision = int(profile["revision"])
            with self._connect() as overlay_db:
                maximum = overlay_db.execute("SELECT MAX(revision) FROM revisions WHERE id=?", (profile_id,)).fetchone()[0]
                library = overlay_db.execute("SELECT name, archived FROM profile_library WHERE id=?", (profile_id,)).fetchone()
                latest = max(legacy_revision, maximum or 0)
                selected = revision or latest
                overlay = overlay_db.execute("SELECT body FROM revisions WHERE id=? AND revision=?", (profile_id, selected)).fetchone()
            if overlay:
                value = json.loads(overlay[0])
                value["latest_revision"] = latest
                value["archived"] = bool(library["archived"]) if library else bool(profile["archived"])
                if revision is None and library:
                    value["name"] = library["name"]
                return value
            row = con.execute("SELECT body FROM revisions WHERE id=? AND revision=?", (profile_id, selected)).fetchone()
            if row is None:
                raise ValueError("找不到外部模型設定版本")
            snapshot = json.loads(row[0])
        asset = snapshot.get("deployment_asset") or snapshot.get("gradient_asset")
        if not asset:
            raise ValueError("找不到舊版模型檔案資訊")
        gradient = snapshot.get("gradient_asset")
        metadata = snapshot.get("metadata") or {}
        config = {key: value for key, value in (snapshot.get("runtime_config") or {}).items() if key in PORTABLE_CONFIG_FIELDS}
        gradient_config = {key: value for key, value in (metadata.get("gradient_config") or config).items() if key in PORTABLE_CONFIG_FIELDS}

        def saved_inspection(selected: dict | None, selected_config: dict) -> dict | None:
            if not selected or selected["format"] != "pt" or metadata.get("settings_source") != "user_confirmed" or not metadata.get("inspection_job_id"):
                return None
            try:
                checked = _checked_inspection(selected["sha256"], metadata.get("inspection"))
                if _yolo_identity(checked) == _yolo_identity(selected_config, legacy=True):
                    return checked
            except ValueError:
                pass
            return None

        return {"schema_version": 1, "legacy": True, "id": profile_id,
                "name": library["name"] if revision is None and library else profile["name"],
                "archived": bool(library["archived"]) if library else bool(profile["archived"]),
                "revision": snapshot["revision"], "latest_revision": latest, "created_at": snapshot["created_at"],
                "metadata": {key: metadata[key] for key in ("station_name", "machine_rules", "field_provenance") if key in metadata},
                "asset": _public_asset(asset), "config": config, "inspection": saved_inspection(asset, config),
                "gradient_asset": _public_asset(gradient), "gradient_config": gradient_config if gradient else None,
                "gradient_inspection": saved_inspection(gradient, gradient_config)}

    def revise(
        self,
        profile_id: str,
        expected_revision: int,
        *,
        name: str | None = None,
        asset_sha256: str | None = None,
        config: dict | None = None,
        gradient_asset_sha256: str | None = None,
        gradient_config: dict | None = None,
        metadata: dict | None = None,
    ) -> dict:
        current = self.get(profile_id)
        if current.get("legacy"):
            if current.get("archived"):
                raise ValueError("請先恢復已封存的模型")
            if current["latest_revision"] != expected_revision:
                raise ValueError("模型設定已在另一個視窗更新，請重新載入")
            base_revision = metadata.get("based_on_revision") if isinstance(metadata, dict) else None
            base = self.get(profile_id, base_revision) if base_revision else current
            next_name = current["name"] if name is None else str(name).strip()[:240]
            if not next_name:
                raise ValueError("請輸入模型設定名稱")
            supplied = config if config is not None else base["config"]
            if not isinstance(supplied, dict) or set(supplied) - (set(DEFAULT_CONFIG) | set(YOLO_CONFIG_FIELDS)) or "model_path" in supplied:
                raise ValueError("模型設定不得指定本機路徑或包含未支援欄位")
            replacing_asset = bool(asset_sha256 and asset_sha256 != base["asset"]["sha256"])
            selected_asset = self.asset(asset_sha256) if replacing_asset else base["asset"]
            if replacing_asset:
                self.asset_path(asset_sha256)
            defaults = {}
            if replacing_asset:
                checked, inspection = self._profile_config(supplied, selected_asset)
            elif base["asset"]["format"] == "pt":
                inspection = base.get("inspection")
                if not inspection:
                    raise ValueError("此 checkpoint 未完成受信任的檢查；請重新匯入並檢查")
                defaults = _checked_inspection(base["asset"]["sha256"], inspection)["default_config"]
                for key in YOLO_CONFIG_FIELDS:
                    if key in supplied and supplied[key] != defaults.get(key):
                        raise ValueError("YOLO 設定與已檢查的 checkpoint 不符")
            if not replacing_asset:
                checked = config_checked({**{k: v for k, v in defaults.items() if k in DEFAULT_CONFIG},
                                      **{k: v for k, v in supplied.items() if k in DEFAULT_CONFIG},
                                      "model_path": "internal-content-addressed"})
                checked.pop("model_path", None)
            if defaults:
                if any(checked.get(key) != defaults.get(key) for key in ("output_format", "class_names")):
                    raise ValueError("YOLO 類別與輸出結構必須符合已檢查的 checkpoint")
                checked.update({key: value for key, value in defaults.items() if key in YOLO_CONFIG_FIELDS})
            body = {**base, "revision": expected_revision + 1, "name": next_name, "config": checked}
            if replacing_asset:
                body.update(asset=_public_asset(selected_asset), asset_storage="external", inspection=inspection)
            if gradient_asset_sha256 is not None or gradient_config is not None:
                gradient_sha = gradient_asset_sha256 or (current.get("gradient_asset") or {}).get("sha256")
                if gradient_sha:
                    body.update(self._gradient(gradient_sha, gradient_config if gradient_config is not None else current.get("gradient_config")))
                    body["gradient_asset_storage"] = "external"
            if metadata is not None:
                body["metadata"] = self._field_metadata(metadata)
            body.pop("latest_revision", None)
            body.pop("archived", None)
            with self._connect() as con:
                con.execute("BEGIN IMMEDIATE")
                maximum = con.execute("SELECT MAX(revision) FROM revisions WHERE id=?", (profile_id,)).fetchone()[0] or 0
                if maximum > expected_revision:
                    raise ValueError("模型設定已在另一個視窗更新，請重新載入")
                library = con.execute("SELECT archived FROM profile_library WHERE id=?", (profile_id,)).fetchone()
                if library and library["archived"]:
                    raise ValueError("請先恢復已封存的模型")
                con.execute("INSERT INTO revisions VALUES (?,?,?)", (profile_id, expected_revision + 1, _json(body)))
                con.execute("INSERT INTO profile_library VALUES (?,?,0) ON CONFLICT(id) DO UPDATE SET name=excluded.name", (profile_id, next_name))
            return self.get(profile_id)
        if current.get("archived"):
            raise ValueError("請先恢復已封存的模型")
        if current["revision"] != expected_revision:
            raise ValueError("模型設定已在另一個視窗更新，請重新載入")
        base_revision = metadata.get("based_on_revision") if isinstance(metadata, dict) else None
        base = self.get(profile_id, base_revision) if base_revision else current
        next_name = current["name"] if name is None else str(name).strip()[:240]
        if not next_name:
            raise ValueError("請輸入模型設定名稱")
        sha = asset_sha256 or base["asset"]["sha256"]
        asset = self.asset(sha)
        self.asset_path(sha)
        checked, inspection = self._profile_config(config if config is not None else base["config"], asset)
        body = {
            **base,
            "revision": expected_revision + 1,
            "name": next_name,
            "asset": _public_asset(asset),
            "config": checked,
        }
        if metadata is not None:
            body["metadata"] = self._field_metadata(metadata)
        body.pop("inspection", None)
        if inspection is not None:
            body["inspection"] = inspection
        if gradient_asset_sha256 is not None or gradient_config is not None:
            gradient_sha = gradient_asset_sha256 or (base.get("gradient_asset") or {}).get("sha256")
            body.update(self._gradient(gradient_sha, gradient_config if gradient_config is not None else base.get("gradient_config")))
        body.pop("latest_revision", None)
        body.pop("archived", None)
        with self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            row = con.execute("SELECT revision FROM profiles WHERE id=?", (profile_id,)).fetchone()
            if row is None or int(row[0]) != expected_revision:
                raise ValueError("模型設定已在另一個視窗更新，請重新載入")
            library = con.execute("SELECT archived FROM profile_library WHERE id=?", (profile_id,)).fetchone()
            if library and library["archived"]:
                raise ValueError("請先恢復已封存的模型")
            con.execute("INSERT INTO revisions VALUES (?,?,?)", (profile_id, expected_revision + 1, _json(body)))
            con.execute("UPDATE profiles SET revision=? WHERE id=?", (expected_revision + 1, profile_id))
            con.execute("UPDATE profile_library SET name=? WHERE id=?", (next_name, profile_id))
        return self.get(profile_id)

    def runtime_config(self, profile_id: str, revision: int | None = None, *, gradient: bool = False) -> dict:
        profile = self.get(profile_id, revision)
        separate = gradient and profile.get("gradient_asset") is not None
        asset = profile["gradient_asset" if separate else "asset"]
        config = profile["gradient_config" if separate else "config"]
        if gradient and asset["format"] != "pt":
            raise ValueError("此模型版本沒有已檢查的 Grad-CAM checkpoint")
        root = self._profile_asset_root(profile, "gradient" if separate else "deployment")
        if asset["format"] == "pt":
            inspection = profile.get("gradient_inspection" if separate else "inspection")
            if not inspection:
                raise ValueError("此 checkpoint 未完成受信任的檢查；請重新匯入並檢查")
            checked = _checked_inspection(asset["sha256"], inspection)
            if _yolo_identity(checked) != _yolo_identity(config, legacy=bool(profile.get("legacy"))):
                raise ValueError("YOLO checkpoint 的執行版本或 head 與已核對設定不符")
            config = {**checked["default_config"], **config}
        path = self._asset_path(root, asset)
        return {**config, "model_path": str(path)}
