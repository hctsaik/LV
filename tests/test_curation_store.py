from __future__ import annotations

import json
from pathlib import Path

import pytest

from curation_store import CurationStore, CurationStoreError


def _entry(path: Path, *, source: str = "manual", level: str = "image", obj_index: int | None = None) -> dict:
    return {
        "index": 0,
        "filename": path.name,
        "path": str(path),
        "label": "scratch",
        "split": "train",
        "sha256": "a" * 64,
        "source": source,
        "score": None,
        "reason": "",
        "level": level,
        **({"obj_index": obj_index, "bbox": [0.5, 0.5, 0.25, 0.25]} if level == "object" else {}),
    }


def test_curation_store_preserves_first_path_keyed_entry_and_replays_events(tmp_path: Path):
    image = tmp_path / "image.png"
    image.write_bytes(b"fixture")
    log = tmp_path / "cache" / "curation_log.jsonl"
    store = CurationStore(log)

    added, skipped = store.add([_entry(image)])
    assert (added, skipped) == (1, 0)
    added, skipped = store.add([_entry(image, source="search")])
    assert (added, skipped) == (0, 1)

    item = store.list_items()[0]
    assert item["source"] == "manual"
    assert item["reason"] == ""
    assert len(item["sha256"]) == 64
    assert store.set_reason([item["id"], item["id"], "missing"], "review later") == 1

    restarted = CurationStore(log)
    assert restarted.list_items()[0]["reason"] == "review later"
    assert restarted.remove(item["id"]) is True
    assert CurationStore(log).list_items() == []


def test_curation_store_distinguishes_objects_from_the_same_image(tmp_path: Path):
    image = tmp_path / "image.png"
    image.write_bytes(b"fixture")
    store = CurationStore(tmp_path / "curation_log.jsonl")
    added, skipped = store.add([
        _entry(image, level="object", obj_index=0),
        _entry(image, level="object", obj_index=1),
    ])
    assert (added, skipped) == (2, 0)
    items = store.list_items()
    assert [item["obj_index"] for item in items] == [0, 1]
    assert items[0]["id"] != items[1]["id"]


def test_curation_keeps_distinct_snapshots_but_deduplicates_the_same_observation(tmp_path: Path):
    image = tmp_path / "image.png"
    store = CurationStore(tmp_path / "curation_log.jsonl")
    original = {**_entry(image, level="object", obj_index=0), "crop_path": str(tmp_path / ("1" * 64 + ".jpg"))}
    updated = {**original, "sha256": "b" * 64, "bbox": [0.7, 0.5, 0.25, 0.25],
               "crop_path": str(tmp_path / ("2" * 64 + ".jpg"))}
    assert store.add([original, {**original, "source": "search"}, updated]) == (2, 1)
    ids = [row["id"] for row in store.list_items()]
    assert len(set(ids)) == 2
    assert store.set_reason([ids[0]], "first observation") == 1
    assert store.list_items()[0]["reason"] == "first observation"
    assert store.remove(ids[1]) is True
    assert [row["id"] for row in CurationStore(store.path).list_items()] == ids[:1]
    assert store.add([{**original, "label": "corrected"}]) == (1, 0)


def test_historical_curation_id_survives_reload_and_mode_switch(tmp_path: Path):
    path = tmp_path / "curation_log.jsonl"
    legacy_id = "a" * 64
    legacy = {**_entry(tmp_path / "image.png", level="object", obj_index=0), "id": legacy_id}
    path.write_text(json.dumps({"event": "add", "id": legacy_id, "item": legacy}) + "\n", encoding="utf-8")
    store = CurationStore(path)
    assert store.list_items()[0]["id"] == legacy_id
    snapshot = store.snapshot_and_clear()
    assert store.restore_snapshot(snapshot) == (1, 0)
    assert CurationStore(path).set_reason([legacy_id], "historical") == 1
    assert CurationStore(path).list_items()[0]["reason"] == "historical"
    assert CurationStore(path).remove(legacy_id)


def test_curation_store_surfaces_corrupt_log_without_overwriting_it(tmp_path: Path):
    log = tmp_path / "curation_log.jsonl"
    original = '{"event":"add"}\nnot-json\n'
    log.write_text(original, encoding="utf-8")
    store = CurationStore(log)

    with pytest.raises(CurationStoreError, match="line 2"):
        store.list_items()
    with pytest.raises(CurationStoreError):
        store.clear()
    assert log.read_text(encoding="utf-8") == original


def test_curation_store_writes_one_json_event_per_line(tmp_path: Path):
    image = tmp_path / "image.png"
    image.write_bytes(b"fixture")
    log = tmp_path / "curation_log.jsonl"
    CurationStore(log).add([_entry(image)])

    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["event"] == "add"
    assert rows[0]["item"]["filename"] == "image.png"
