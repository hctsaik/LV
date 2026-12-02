"""Persist Visualize selections using the Streamlit curation journal format."""
from __future__ import annotations

import hashlib
import json
import re
import uuid
from datetime import datetime
from pathlib import Path

from round_ledger import ledger_path


def _journal_path() -> Path:
    return ledger_path().with_name("curation_log.jsonl")


def _public_item(item: dict) -> dict:
    sha = str(item.get("sha256") or "").lower()
    public = {
        "sha256": sha if re.fullmatch(r"[a-f0-9]{64}", sha) else "",
        "filename": str(item.get("filename") or "").replace("\\", "/").rsplit("/", 1)[-1],
        "label": str(item.get("label") or ""),
        "split": str(item.get("split") or ""),
    }
    if type(item.get("obj_index")) is int and item["obj_index"] >= 0:
        public["obj_index"] = item["obj_index"]
    return public


def list_entries() -> list[dict]:
    path = _journal_path()
    if not path.exists():
        return []
    entries = []
    with path.open(encoding="utf-8") as handle:
        for position, line in enumerate(handle):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(row, dict) or not isinstance(row.get("items"), list):
                continue
            items = [_public_item(item) for item in row["items"] if isinstance(item, dict)]
            if not items:
                continue
            legacy_id = hashlib.sha256(f"{position}:{line}".encode()).hexdigest()[:24]
            entries.append({
                "id": row.get("id") or legacy_id,
                "ts": str(row.get("ts") or ""),
                "reason": str(row.get("reason") or ""),
                "n": len(items),
                "items": items,
            })
    return list(reversed(entries))


def append_entry(items: list[dict], reason: str) -> dict:
    records = [_public_item(item) for item in items]
    entry = {
        "id": uuid.uuid4().hex,
        "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "reason": reason.strip(),
        "n": len(records),
        "items": records,
    }
    path = _journal_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def reselect_indices(
    entry: dict, records: list[dict], hashes: list[str], crop_hashes: dict[int, str] | None = None,
) -> list[int]:
    # Streamlit keyed an object record by its crop. Some React entries also
    # carry the object index and the original image SHA.
    by_hash = {sha: index for index, sha in enumerate(hashes) if sha}
    by_object = {
        (sha, record.get("obj_index")): index
        for index, (record, sha) in enumerate(zip(records, hashes, strict=True)) if sha
    }
    for index, sha in (crop_hashes or {}).items():
        by_hash[sha] = index
        by_object[(sha, records[index].get("obj_index"))] = index
    matched: dict[int, None] = {}
    for item in entry["items"]:
        sha = item["sha256"]
        if not sha:
            continue
        if "obj_index" in item:
            index = by_object.get((sha, item["obj_index"]))
        else:
            index = by_hash.get(sha)
        if index is not None:
            matched[index] = None
    return list(matched)
