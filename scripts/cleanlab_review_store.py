"""Durable, source-bound human decisions for the CleanLab review workspace."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
from functools import lru_cache
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


_REPO = Path(__file__).resolve().parents[1]


def cleanlab_database_path() -> Path:
    root = Path(os.environ.get("LV_CACHE_DIR") or (_REPO / ".lv_cache")).expanduser()
    return root.resolve() / "cleanlab_reviews.sqlite3"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _dependency_state(path: Path) -> dict:
    resolved = Path(path).expanduser().resolve(strict=False)
    if not resolved.exists():
        return {"path": str(resolved), "sha256": None}
    if not resolved.is_file():
        raise OSError("A review source dependency is not a file.")
    return {"path": str(resolved), "sha256": sha256_file(resolved)}


def _unique_states(paths) -> list[dict]:
    result: dict[str, dict] = {}
    for value in paths:
        state = _dependency_state(Path(value))
        previous = result.get(state["path"])
        if previous is not None and previous != state:
            raise OSError("A review source changed while its identity was being captured.")
        result[state["path"]] = state
    return [result[key] for key in sorted(result)]


def annotation_source_paths(image_path: Path, label_path: Path | None, *, object_mode: bool) -> list[Path]:
    """Return files that produced this image's actual annotation labels/boxes."""
    image_path = Path(image_path).expanduser().resolve(strict=False)
    paths: list[Path] = []
    yolo = Path(label_path).expanduser().resolve(strict=False) if label_path is not None else None
    yolo_rows = []
    if yolo is not None and yolo.is_file():
        paths.append(yolo)
        try:
            from interaction import parse_yolo_boxes_conf

            yolo_rows = parse_yolo_boxes_conf(yolo)
        except (OSError, ValueError):
            yolo_rows = []
    if yolo_rows or (not object_mode and yolo is not None):
        return paths

    # Object discovery falls through to the same COCO → VOC → LabelMe → NDJSON
    # resolver used by the analysis pipeline when YOLO has no valid boxes.
    from label_formats import (
        coco_file_for_root,
        ndjson_file_for_root,
        parse_labelme_boxes,
        voc_xml_for_image,
    )

    roots = (image_path.parent, image_path.parent.parent)
    coco = None
    for root in roots:
        coco = coco_file_for_root(root)
        if coco is not None:
            break
    if coco is not None:
        paths.append(coco)
        return list(dict.fromkeys(paths))
    voc = voc_xml_for_image(image_path)
    if voc is not None:
        paths.append(voc)
        return list(dict.fromkeys(paths))
    labelme = image_path.with_suffix(".json")
    if labelme.is_file() and parse_labelme_boxes(labelme) is not None:
        paths.append(labelme)
        return list(dict.fromkeys(paths))
    ndjson = None
    for root in roots:
        ndjson = ndjson_file_for_root(root)
        if ndjson is not None:
            break
    if ndjson is not None:
        paths.append(ndjson)
    return list(dict.fromkeys(paths))


def taxonomy_dependency_paths(folders, *, prefer_manual: bool = False, coverage_discovery: bool = False) -> list[Path]:
    if prefer_manual:
        return []
    paths: list[Path] = []
    for folder in (folders if coverage_discovery else list(folders)[:1]):
        root = Path(folder).expanduser().resolve(strict=False)
        for candidate_root in (root.parent, root, root.parent.parent):
            paths.extend((candidate_root / "classes.txt", candidate_root / "data.yaml"))
    return list(dict.fromkeys(paths))


def capture_review_dependencies(
    records: list[dict],
    *,
    mode: str,
    unit: str,
    folders=(),
    prefer_manual_classes: bool = False,
    coverage_discovery: bool = False,
) -> tuple[list[list[dict]], list[dict]]:
    per_record_paths: list[list[Path]] = []
    for record in records:
        image = Path(record["path"])
        label_path = record.get("label_path")
        paths = annotation_source_paths(
            image,
            label_path,
            object_mode=(unit == "object"),
        ) if mode == "detector" or unit == "object" else []
        if mode == "detector" and label_path is None:
            # Remember the expected mirrored YOLO location as absent too: a
            # label file created after this run makes the run stale.
            from interaction import yolo_label_path_for

            paths.append(yolo_label_path_for(image))
        per_record_paths.append(list(dict.fromkeys(paths)))

    taxonomy_paths = taxonomy_dependency_paths(
        folders,
        prefer_manual=prefer_manual_classes,
        coverage_discovery=coverage_discovery,
    ) if mode == "detector" else []
    per_record = [_unique_states(paths) for paths in per_record_paths]
    all_states = _unique_states([path for paths in per_record_paths for path in paths] + taxonomy_paths)
    return per_record, all_states


def dependencies_current(dependencies: list[dict], digests: dict[Path, str] | None = None) -> bool:
    if digests is None:
        digests = {}
    try:
        for dependency in dependencies:
            path = Path(str(dependency["path"])).expanduser().resolve(strict=False)
            expected = dependency.get("sha256")
            if expected is None:
                if path.exists():
                    return False
            else:
                if path not in digests:
                    digests[path] = sha256_file(path)
                if digests[path] != expected:
                    return False
        return True
    except (KeyError, OSError, TypeError, ValueError):
        return False


def review_identity(run: dict) -> dict | None:
    """Validate the live run and derive opaque snapshot/record IDs.

    Source paths stay in worker memory. Only SHA-256 IDs are sent to clients
    or written to the review database.
    """
    records = run.get("records")
    paths = run.get("image_paths")
    source_hashes = run.get("_source_sha256")
    if not isinstance(records, list) or not isinstance(paths, list) or not isinstance(source_hashes, list):
        return None
    if not records or len(records) != len(paths) or len(records) != len(source_hashes):
        return None
    record_dependencies = run.get("_cleanlab_record_dependencies", [[] for _ in records])
    source_dependencies = run.get("_cleanlab_source_dependencies", [])
    if not isinstance(record_dependencies, list) or len(record_dependencies) != len(records):
        return None
    if run.get("unit") == "object" and any(not dependencies for dependencies in record_dependencies):
        return None
    if run.get("mode") == "detector" and any(not dependencies for dependencies in record_dependencies):
        return None
    # Local to one validation. Every expected digest must still match, including
    # per-object entries that disagree about the same underlying file.
    @lru_cache(maxsize=None)
    def resolved(raw, strict):
        return Path(raw).expanduser().resolve(strict=strict)

    digests = {}
    if not dependencies_current(source_dependencies, digests):
        return None

    class_names = [str(value) for value in run.get("class_names", [])]
    unit = str(run.get("unit") or "image")
    record_ids: dict[str, int] = {}
    identities: list[dict] = []
    for index, (record, raw_path, expected_sha) in enumerate(zip(records, paths, source_hashes, strict=True)):
        try:
            path = resolved(raw_path, True)
            if path not in digests:
                digests[path] = sha256_file(path)
            if digests[path] != expected_sha:
                return None
            bbox = record.get("bbox")
            if unit == "object":
                if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                    return None
                bbox = [float(value) for value in bbox]
                if not all(map(lambda value: value == value and abs(value) != float("inf"), bbox)):
                    return None
            else:
                bbox = None
            per_dependencies = sorted(
                ({"path": str(resolved(entry["path"], False)), "sha256": entry.get("sha256")}
                 for entry in record_dependencies[index]),
                key=lambda entry: entry["path"],
            )
            for entry in per_dependencies:
                dependency = resolved(entry["path"], False)
                if dependency in digests:
                    if digests[dependency] != entry["sha256"]:
                        return None
                elif not dependencies_current([entry], digests):
                    return None
            identity = {
                "version": 1,
                "unit": unit,
                "path": str(path),
                "image_sha256": str(expected_sha),
                "label": str(record.get("label") or ""),
                "split": str(record.get("split") or ""),
                "class_id": record.get("class_id"),
                "object_index": record.get("obj_index") if unit == "object" else None,
                "bbox": bbox,
                "class_names": class_names,
                "annotations": per_dependencies,
            }
            record_id = hashlib.sha256(_json(identity).encode("utf-8")).hexdigest()
            if record_id in record_ids:
                return None
            record_ids[record_id] = index
            identities.append({"record_id": record_id, "identity": identity})
        except (OSError, TypeError, ValueError, KeyError):
            return None

    snapshot = {
        "version": 1,
        "unit": unit,
        "class_names": class_names,
        "sources": sorted(
            ({"path": str(Path(entry["path"]).expanduser().resolve(strict=False)), "sha256": entry.get("sha256")}
             for entry in source_dependencies),
            key=lambda entry: entry["path"],
        ),
        "records": sorted(identities, key=lambda entry: entry["record_id"]),
    }
    snapshot_id = hashlib.sha256(_json(snapshot).encode("utf-8")).hexdigest()
    return {"snapshot_id": snapshot_id, "record_ids": record_ids}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class CleanLabStoreConflict(RuntimeError):
    def __init__(self, message: str, current: dict | None = None):
        super().__init__(message)
        self.current = current


SCORE_FIELDS = ("label_quality", "suggested_score", "algorithm_version")


def _score_fields(row):
    return {**{key: row[key] for key in SCORE_FIELDS}, "k": None if row["ranking_source"] == "oof" else row["k"]}


class CleanLabReviewStore:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path or cleanlab_database_path()).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS reviews (
                    snapshot_id TEXT NOT NULL,
                    record_id TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    original_label TEXT NOT NULL,
                    suggested_label TEXT NOT NULL,
                    resolved_label TEXT,
                    model_id TEXT NOT NULL,
                    k INTEGER NOT NULL,
                    updated_at TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    ranking_source TEXT NOT NULL DEFAULT 'knn',
                    ranking_id TEXT,
                    PRIMARY KEY (snapshot_id, record_id)
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS operations (
                    operation_id TEXT PRIMARY KEY,
                    request_hash TEXT NOT NULL,
                    snapshot_id TEXT NOT NULL,
                    record_id TEXT NOT NULL,
                    result_revision INTEGER NOT NULL
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS review_heads (
                    snapshot_id TEXT NOT NULL,
                    record_id TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (snapshot_id, record_id)
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS review_history (
                    snapshot_id TEXT NOT NULL,
                    record_id TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    action TEXT NOT NULL,
                    decision TEXT,
                    original_label TEXT NOT NULL,
                    suggested_label TEXT NOT NULL,
                    resolved_label TEXT,
                    model_id TEXT NOT NULL,
                    k INTEGER NOT NULL,
                    updated_at TEXT NOT NULL,
                    ranking_source TEXT NOT NULL DEFAULT 'knn',
                    batch_id TEXT,
                    restorable INTEGER NOT NULL DEFAULT 1,
                    PRIMARY KEY (snapshot_id, record_id, revision)
                )
            """)
            connection.execute("""
                CREATE TABLE IF NOT EXISTS batch_operations (
                    operation_id TEXT PRIMARY KEY,
                    request_hash TEXT NOT NULL,
                    snapshot_id TEXT NOT NULL,
                    batch_id TEXT NOT NULL,
                    result_json TEXT NOT NULL
                )
            """)
            history_columns = {row[1] for row in connection.execute("PRAGMA table_info(review_history)")}
            if "ranking_id" not in history_columns:
                connection.execute("ALTER TABLE review_history ADD COLUMN ranking_id TEXT")
                if any(col[1] == "ranking_id" for col in connection.execute("PRAGMA table_info(reviews)")):
                    connection.execute("""UPDATE review_history AS h SET ranking_id=(
                        SELECT r.ranking_id FROM reviews r WHERE r.snapshot_id=h.snapshot_id
                        AND r.record_id=h.record_id AND r.revision=h.revision)""")
                connection.execute("UPDATE review_history SET restorable=1 WHERE action IN ('legacy','restore','restore_unreviewed')")
            columns = {row[1] for row in connection.execute("PRAGMA table_info(reviews)")}
            if "ranking_source" not in columns:
                connection.execute("ALTER TABLE reviews ADD COLUMN ranking_source TEXT NOT NULL DEFAULT 'knn'")
            if "ranking_id" not in columns:
                connection.execute("ALTER TABLE reviews ADD COLUMN ranking_id TEXT")
            connection.execute("""
                INSERT OR IGNORE INTO review_heads(snapshot_id, record_id, revision, updated_at)
                SELECT snapshot_id, record_id, revision, updated_at FROM reviews
            """)
            connection.execute("""
                INSERT OR IGNORE INTO review_history(
                    snapshot_id, record_id, revision, action, decision, original_label,
                    suggested_label, resolved_label, model_id, k, updated_at,
                    ranking_source, restorable
                )
                SELECT snapshot_id, record_id, revision, 'legacy', decision, original_label,
                    suggested_label, resolved_label, model_id, k, updated_at,
                    ranking_source, 1
                FROM reviews
            """)
            for table in ("reviews", "review_history"):
                existing = {col[1] for col in connection.execute(f"PRAGMA table_info({table})")}
                for name in SCORE_FIELDS:
                    if name not in existing:
                        kind = "TEXT" if name == "algorithm_version" else "REAL"
                        connection.execute(f"ALTER TABLE {table} ADD COLUMN {name} {kind}")
            connection.execute("PRAGMA user_version = 4")
            connection.execute("COMMIT")

    def _open(self):
        connection = sqlite3.connect(self.path, timeout=15, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 15000")
        return connection

    @contextmanager
    def _connect(self):
        connection = self._open()
        try:
            yield connection
        finally:
            connection.close()

    @staticmethod
    def _public(row) -> dict | None:
        if row is None:
            return None
        return {key: row[key] for key in (
            "snapshot_id", "record_id", "decision", "original_label", "suggested_label",
            "resolved_label", "model_id", "k", "updated_at", "revision",
            "ranking_source", "ranking_id",
        )} | _score_fields(row)

    def snapshot_state(self, snapshot_id: str, record_id: str | None = None) -> tuple[dict, dict]:
        """Read decisions and revision heads at the same SQLite snapshot, including withdrawals."""
        query = """SELECT h.record_id AS head_id, h.revision AS head_revision, r.*
                   FROM review_heads h LEFT JOIN reviews r USING(snapshot_id, record_id)
                   WHERE h.snapshot_id = ?"""
        params = [snapshot_id]
        if record_id is not None:
            query += " AND h.record_id = ?"
            params.append(record_id)
        with self._lock, self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return ({row["head_id"]: self._public(row) for row in rows if row["decision"] is not None},
                {row["head_id"]: int(row["head_revision"]) for row in rows})

    def list_snapshot(self, snapshot_id: str) -> dict[str, dict]:
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM reviews WHERE snapshot_id = ?", (snapshot_id,),
            ).fetchall()
        return {row["record_id"]: self._public(row) for row in rows}

    def list_revisions(self, snapshot_id: str) -> dict[str, int]:
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                "SELECT record_id, revision FROM review_heads WHERE snapshot_id = ?",
                (snapshot_id,),
            ).fetchall()
        return {row["record_id"]: int(row["revision"]) for row in rows}

    def get(self, snapshot_id: str, record_id: str) -> dict | None:
        with self._lock, self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM reviews WHERE snapshot_id = ? AND record_id = ?",
                (snapshot_id, record_id),
            ).fetchone()
        return self._public(row)

    def record_revision(self, snapshot_id: str, record_id: str) -> int:
        with self._lock, self._connect() as connection:
            row = connection.execute(
                "SELECT revision FROM review_heads WHERE snapshot_id = ? AND record_id = ?",
                (snapshot_id, record_id),
            ).fetchone()
        return int(row["revision"]) if row is not None else 0

    def history(self, snapshot_id: str, record_id: str) -> list[dict]:
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM review_history WHERE snapshot_id = ? AND record_id = ? "
                "ORDER BY revision DESC",
                (snapshot_id, record_id),
            ).fetchall()
        return [{
            "snapshot_id": row["snapshot_id"], "record_id": row["record_id"],
            "revision": int(row["revision"]), "action": row["action"],
            "decision": row["decision"], "original_label": row["original_label"],
            "suggested_label": row["suggested_label"], "resolved_label": row["resolved_label"],
            "model_id": row["model_id"], **_score_fields(row),
            "updated_at": row["updated_at"], "ranking_source": row["ranking_source"],
            "batch_id": row["batch_id"], "ranking_id": row["ranking_id"], "restorable": bool(row["restorable"]),
        } for row in rows]

    def list_changed(self, snapshot_id: str, offset: int = 0, limit: int = 30) -> tuple[list[dict], int]:
        with self._lock, self._connect() as connection:
            total = int(connection.execute(
                "SELECT COUNT(*) FROM review_heads WHERE snapshot_id = ?", (snapshot_id,),
            ).fetchone()[0])
            rows = connection.execute("""
                SELECT h.record_id, h.revision AS record_revision, h.updated_at,
                       r.snapshot_id, r.decision, r.original_label, r.suggested_label,
                       r.resolved_label, r.model_id, r.k, r.updated_at AS review_updated_at,
                       r.ranking_source, r.ranking_id, r.label_quality, r.suggested_score, r.algorithm_version
                FROM review_heads h
                LEFT JOIN reviews r USING(snapshot_id, record_id)
                WHERE h.snapshot_id = ?
                ORDER BY h.updated_at DESC, h.record_id ASC
                LIMIT ? OFFSET ?
            """, (snapshot_id, limit, offset)).fetchall()
        result = []
        for row in rows:
            review = None if row["decision"] is None else {
                "snapshot_id": row["snapshot_id"], "record_id": row["record_id"],
                "decision": row["decision"], "original_label": row["original_label"],
                "suggested_label": row["suggested_label"], "resolved_label": row["resolved_label"],
                "model_id": row["model_id"], **_score_fields(row),
                "updated_at": row["review_updated_at"], "revision": row["record_revision"],
                "ranking_source": row["ranking_source"], "ranking_id": row["ranking_id"],
            }
            result.append({
                "record_id": row["record_id"], "record_revision": int(row["record_revision"]),
                "updated_at": row["updated_at"], "review": review,
            })
        return result, total

    def restore(
        self, *, snapshot_id: str, record_id: str, expected_revision: int,
        target_revision: int, operation_id: str, original_label: str = "",
        suggested_label: str = "", model_id: str = "", k: int = 10, transaction=None,
    ) -> tuple[dict | None, int]:
        payload = {
            "action": "restore", "snapshot_id": snapshot_id, "record_id": record_id,
            "expected_revision": int(expected_revision), "target_revision": int(target_revision),
        }
        request_hash = hashlib.sha256(_json(payload).encode("utf-8")).hexdigest()
        with self._lock:
            connection = transaction if transaction is not None else self._open()
            try:
                if transaction is None:
                    connection.execute("BEGIN IMMEDIATE")
                operation = connection.execute(
                    "SELECT * FROM operations WHERE operation_id = ?", (operation_id,),
                ).fetchone()
                batch_operation = connection.execute(
                    "SELECT 1 FROM batch_operations WHERE operation_id = ?", (operation_id,),
                ).fetchone()
                if batch_operation is not None:
                    raise CleanLabStoreConflict("This operation ID was already used for a batch action.")
                head = connection.execute(
                    "SELECT revision FROM review_heads WHERE snapshot_id = ? AND record_id = ?",
                    (snapshot_id, record_id),
                ).fetchone()
                current_revision = int(head["revision"]) if head is not None else 0
                current = connection.execute(
                    "SELECT * FROM reviews WHERE snapshot_id = ? AND record_id = ?",
                    (snapshot_id, record_id),
                ).fetchone()
                if operation is not None:
                    if operation["request_hash"] != request_hash:
                        raise CleanLabStoreConflict("This operation ID was already used for a different action.", self._public(current))
                    if int(operation["result_revision"]) != current_revision:
                        raise CleanLabStoreConflict("A newer review exists; reload it before restoring.", self._public(current))
                    if transaction is None:
                        connection.execute("COMMIT")
                    return self._public(current), current_revision
                if current_revision != expected_revision:
                    raise CleanLabStoreConflict("The review changed in another window; reload it before restoring.", self._public(current))
                if target_revision < 0 or target_revision >= current_revision:
                    raise CleanLabStoreConflict("Choose an earlier known revision to restore.", self._public(current))
                target = None
                if target_revision == 0 and not connection.execute(
                    "SELECT 1 FROM review_history WHERE snapshot_id=? AND record_id=? AND revision=1",
                    (snapshot_id, record_id),
                ).fetchone():
                    raise CleanLabStoreConflict("The initial revision is not available.", self._public(current))
                if target_revision > 0:
                    target = connection.execute(
                        "SELECT * FROM review_history WHERE snapshot_id = ? AND record_id = ? AND revision = ?",
                        (snapshot_id, record_id, target_revision),
                    ).fetchone()
                    if target is None or not bool(target["restorable"]):
                        raise CleanLabStoreConflict("That historical revision is not available for restoration.", self._public(current))
                revision = current_revision + 1
                updated_at = _utc_now()
                if target is None:
                    decision = resolved_label = ranking_id = None
                    suggested = suggested_label or ""
                    origin = original_label or ""
                    saved_model = model_id or ""
                    saved_k = int(k)
                    ranking_source = "knn"
                else:
                    decision = target["decision"]
                    origin = target["original_label"]
                    suggested = target["suggested_label"]
                    resolved_label = target["resolved_label"]
                    saved_model = target["model_id"]
                    saved_k = int(target["k"])
                    ranking_source = target["ranking_source"]
                    ranking_id = target["ranking_id"]
                scores = tuple(target[key] for key in SCORE_FIELDS) if target else (None, None, None)
                if decision is None:
                    connection.execute(
                        "DELETE FROM reviews WHERE snapshot_id = ? AND record_id = ?",
                        (snapshot_id, record_id),
                    )
                    action = "restore_unreviewed"
                else:
                    connection.execute("""
                        INSERT INTO reviews(snapshot_id, record_id, decision, original_label, suggested_label,
                            resolved_label, model_id, k, updated_at, revision, ranking_source, ranking_id,
                            label_quality, suggested_score, algorithm_version)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(snapshot_id, record_id) DO UPDATE SET
                            decision=excluded.decision, original_label=excluded.original_label,
                            suggested_label=excluded.suggested_label, resolved_label=excluded.resolved_label,
                            model_id=excluded.model_id, k=excluded.k, updated_at=excluded.updated_at,
                            revision=excluded.revision, ranking_source=excluded.ranking_source, ranking_id=excluded.ranking_id,
                            label_quality=excluded.label_quality, suggested_score=excluded.suggested_score,
                            algorithm_version=excluded.algorithm_version
                    """, (
                        snapshot_id, record_id, decision, origin, suggested, resolved_label, saved_model,
                        saved_k, updated_at, revision, ranking_source, ranking_id, *scores,
                    ))
                    action = "restore"
                connection.execute(
                    "INSERT INTO review_heads(snapshot_id, record_id, revision, updated_at) VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(snapshot_id, record_id) DO UPDATE SET revision=excluded.revision, updated_at=excluded.updated_at",
                    (snapshot_id, record_id, revision, updated_at),
                )
                connection.execute("""
                    INSERT INTO review_history(
                        snapshot_id, record_id, revision, action, decision, original_label,
                        suggested_label, resolved_label, model_id, k, updated_at, ranking_source, ranking_id,
                        label_quality, suggested_score, algorithm_version, restorable
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                """, (
                    snapshot_id, record_id, revision, action, decision, origin, suggested,
                    resolved_label, saved_model, saved_k, updated_at, ranking_source, ranking_id, *scores,
                ))
                connection.execute(
                    "INSERT INTO operations VALUES (?, ?, ?, ?, ?)",
                    (operation_id, request_hash, snapshot_id, record_id, revision),
                )
                saved = connection.execute(
                    "SELECT * FROM reviews WHERE snapshot_id = ? AND record_id = ?",
                    (snapshot_id, record_id),
                ).fetchone()
                if transaction is None:
                    connection.execute("COMMIT")
                return self._public(saved), revision
            except Exception:
                if transaction is None and connection.in_transaction:
                    connection.execute("ROLLBACK")
                raise
            finally:
                if transaction is None:
                    connection.close()

    def save_batch(self, *, snapshot_id: str, batch_id: str, operation_id: str,
                   request_hash: str, items: list[dict]) -> dict:
        """Commit all validated records in one transaction."""
        with self._lock:
            connection = self._open()
            try:
                connection.execute("BEGIN IMMEDIATE")
                previous = connection.execute(
                    "SELECT * FROM batch_operations WHERE operation_id = ?", (operation_id,),
                ).fetchone()
                if previous is not None:
                    if previous["request_hash"] != request_hash:
                        raise CleanLabStoreConflict("This batch operation ID was already used for different content.")
                    result = json.loads(previous["result_json"])
                    for committed in result["items"]:
                        head = connection.execute(
                            "SELECT revision FROM review_heads WHERE snapshot_id=? AND record_id=?",
                            (snapshot_id, committed["record_id"]),
                        ).fetchone()
                        if head is None or int(head["revision"]) != int(committed["review"]["revision"]):
                            raise CleanLabStoreConflict("A newer review exists; reload before retrying this batch.")
                    connection.execute("COMMIT")
                    return result
                if connection.execute(
                    "SELECT 1 FROM operations WHERE operation_id = ?", (operation_id,),
                ).fetchone() is not None:
                    raise CleanLabStoreConflict("This operation ID was already used for a single-record action.")
                for item in items:
                    if connection.execute(
                        "SELECT 1 FROM reviews WHERE snapshot_id=? AND record_id=?",
                        (snapshot_id, item["record_id"]),
                    ).fetchone() is not None:
                        raise CleanLabStoreConflict("Batch operations only accept records that are still unreviewed.")
                    head = connection.execute(
                        "SELECT revision FROM review_heads WHERE snapshot_id=? AND record_id=?",
                        (snapshot_id, item["record_id"]),
                    ).fetchone()
                    actual = int(head["revision"]) if head else 0
                    if actual != int(item["expected_revision"]):
                        raise CleanLabStoreConflict("A record changed after the batch preview.")
                now = _utc_now()
                committed_items = []
                for item in items:
                    revision = int(item["expected_revision"]) + 1
                    scores = tuple(item.get(key) for key in SCORE_FIELDS)
                    connection.execute("""
                        INSERT INTO reviews(
                            snapshot_id, record_id, decision, original_label, suggested_label,
                            resolved_label, model_id, k, updated_at, revision, ranking_source, ranking_id,
                            label_quality, suggested_score, algorithm_version
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        snapshot_id, item["record_id"], item["decision"], item["original_label"],
                        item["suggested_label"], item.get("resolved_label"), item["model_id"],
                        int(item["k"]), now, revision, item["ranking_source"], item["ranking_id"], *scores,
                    ))
                    connection.execute(
                        "INSERT INTO review_heads(snapshot_id, record_id, revision, updated_at) VALUES (?, ?, ?, ?) "
                        "ON CONFLICT(snapshot_id, record_id) DO UPDATE SET revision=excluded.revision, updated_at=excluded.updated_at",
                        (snapshot_id, item["record_id"], revision, now),
                    )
                    connection.execute("""
                        INSERT INTO review_history(
                            snapshot_id, record_id, revision, action, decision, original_label,
                            suggested_label, resolved_label, model_id, k, updated_at,
                            ranking_source, ranking_id, batch_id, label_quality, suggested_score, algorithm_version, restorable
                        ) VALUES (?, ?, ?, 'batch_save', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                    """, (
                        snapshot_id, item["record_id"], revision, item["decision"],
                        item["original_label"], item["suggested_label"], item.get("resolved_label"),
                        item["model_id"], int(item["k"]), now, item["ranking_source"], item["ranking_id"], batch_id, *scores,
                    ))
                    row = connection.execute(
                        "SELECT * FROM reviews WHERE snapshot_id=? AND record_id=?",
                        (snapshot_id, item["record_id"]),
                    ).fetchone()
                    committed_items.append({"record_id": item["record_id"], "review": self._public(row)})
                result = {"batch_id": batch_id, "snapshot_id": snapshot_id, "items": committed_items}
                connection.execute(
                    "INSERT INTO batch_operations VALUES (?, ?, ?, ?, ?)",
                    (operation_id, request_hash, snapshot_id, batch_id, _json(result)),
                )
                connection.execute("COMMIT")
                return result
            except Exception:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                raise
            finally:
                connection.close()

    def replay_batch(self, operation_id: str, request_hash: str) -> dict | None:
        with self._lock, self._connect() as connection:
            previous = connection.execute(
                "SELECT * FROM batch_operations WHERE operation_id = ?", (operation_id,),
            ).fetchone()
            if previous is None:
                if connection.execute("SELECT 1 FROM operations WHERE operation_id = ?", (operation_id,)).fetchone():
                    raise CleanLabStoreConflict("This operation ID was already used for a single-record action.")
                return None
            if previous["request_hash"] != request_hash:
                raise CleanLabStoreConflict("This batch operation ID was already used for different content.")
            result = json.loads(previous["result_json"])
            for item in result["items"]:
                head = connection.execute(
                    "SELECT revision FROM review_heads WHERE snapshot_id=? AND record_id=?",
                    (previous["snapshot_id"], item["record_id"]),
                ).fetchone()
                if head is None or int(head["revision"]) != int(item["review"]["revision"]):
                    raise CleanLabStoreConflict("A newer review exists; reload before retrying this batch.")
            return result

    def save(
        self,
        *,
        snapshot_id: str,
        record_id: str,
        expected_revision: int,
        operation_id: str,
        decision: str,
        original_label: str,
        suggested_label: str,
        resolved_label: str | None,
        model_id: str,
        k: int,
        ranking_source: str = "knn",
        ranking_id: str | None = None,
        batch_id: str | None = None,
        label_quality: float | None = None,
        suggested_score: float | None = None,
        algorithm_version: str | None = None,
    ) -> dict:
        scores = (label_quality, suggested_score, algorithm_version)
        payload = {
            "snapshot_id": snapshot_id,
            "record_id": record_id,
            "expected_revision": expected_revision,
            "decision": decision,
            "original_label": original_label,
            "suggested_label": suggested_label,
            "resolved_label": resolved_label,
            "model_id": model_id,
            "k": int(k),
        }
        if ranking_source != "knn" or ranking_id is not None:
            payload["ranking_source"] = ranking_source
            payload["ranking_id"] = ranking_id
        if batch_id is not None:
            payload["batch_id"] = batch_id
        request_hash = hashlib.sha256(_json(payload).encode("utf-8")).hexdigest()
        with self._lock:
            connection = self._open()
            try:
                connection.execute("BEGIN IMMEDIATE")
                operation = connection.execute(
                    "SELECT * FROM operations WHERE operation_id = ?", (operation_id,),
                ).fetchone()
                batch_operation = connection.execute(
                    "SELECT 1 FROM batch_operations WHERE operation_id = ?", (operation_id,),
                ).fetchone()
                if batch_operation is not None:
                    raise CleanLabStoreConflict("This operation ID was already used for a batch action.")
                current = connection.execute(
                    "SELECT * FROM reviews WHERE snapshot_id = ? AND record_id = ?",
                    (snapshot_id, record_id),
                ).fetchone()
                current_public = self._public(current)
                head = connection.execute(
                    "SELECT revision FROM review_heads WHERE snapshot_id = ? AND record_id = ?",
                    (snapshot_id, record_id),
                ).fetchone()
                actual_revision = int(head["revision"]) if head is not None else (
                    int(current["revision"]) if current is not None else 0
                )
                if operation is not None:
                    if operation["request_hash"] != request_hash:
                        raise CleanLabStoreConflict("This operation ID was already used for a different decision.", current_public)
                    if actual_revision != int(operation["result_revision"]) or current is None:
                        raise CleanLabStoreConflict("A newer review exists; reload it before saving.", current_public)
                    connection.execute("COMMIT")
                    return current_public
                if actual_revision != expected_revision:
                    raise CleanLabStoreConflict("The review changed in another window; reload it before saving.", current_public)
                revision = actual_revision + 1
                updated_at = _utc_now()
                connection.execute("""
                    INSERT INTO reviews (
                        snapshot_id, record_id, decision, original_label, suggested_label,
                        resolved_label, model_id, k, updated_at, revision
                        , ranking_source, ranking_id, label_quality, suggested_score, algorithm_version
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(snapshot_id, record_id) DO UPDATE SET
                        decision = excluded.decision,
                        original_label = excluded.original_label,
                        suggested_label = excluded.suggested_label,
                        resolved_label = excluded.resolved_label,
                        model_id = excluded.model_id,
                        k = excluded.k,
                        updated_at = excluded.updated_at,
                        revision = excluded.revision,
                        ranking_source = excluded.ranking_source,
                        ranking_id = excluded.ranking_id,
                        label_quality = excluded.label_quality,
                        suggested_score = excluded.suggested_score,
                        algorithm_version = excluded.algorithm_version
                """, (
                    snapshot_id, record_id, decision, original_label, suggested_label,
                    resolved_label, model_id, int(k), updated_at, revision, ranking_source, ranking_id, *scores,
                ))
                connection.execute(
                    "INSERT INTO review_heads(snapshot_id, record_id, revision, updated_at) VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(snapshot_id, record_id) DO UPDATE SET revision=excluded.revision, updated_at=excluded.updated_at",
                    (snapshot_id, record_id, revision, updated_at),
                )
                connection.execute("""
                    INSERT INTO review_history(
                        snapshot_id, record_id, revision, action, decision, original_label,
                        suggested_label, resolved_label, model_id, k, updated_at,
                        ranking_source, ranking_id, batch_id, label_quality, suggested_score, algorithm_version, restorable
                    ) VALUES (?, ?, ?, 'save', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                """, (
                    snapshot_id, record_id, revision, decision, original_label, suggested_label,
                    resolved_label, model_id, int(k), updated_at, ranking_source, ranking_id, batch_id, *scores,
                ))
                connection.execute(
                    "INSERT INTO operations VALUES (?, ?, ?, ?, ?)",
                    (operation_id, request_hash, snapshot_id, record_id, revision),
                )
                saved = connection.execute(
                    "SELECT * FROM reviews WHERE snapshot_id = ? AND record_id = ?",
                    (snapshot_id, record_id),
                ).fetchone()
                connection.execute("COMMIT")
                return self._public(saved)
            except Exception:
                if connection.in_transaction:
                    connection.execute("ROLLBACK")
                raise
            finally:
                connection.close()
