"""LV-owned detector exchange. This sidecar does not extend labeling_task v1."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Annotated, Literal

from cleanlab_export import digest
from cleanlab_model_jobs import stale_source
from fastapi import HTTPException
from pydantic import (
    BaseModel,
    Field,
    field_validator,
    model_serializer,
    model_validator,
)

Fingerprint = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Identifier = Annotated[str, Field(pattern=r"^[\w.-]{1,128}$")]


class Box(BaseModel, strict=True, extra="forbid", allow_inf_nan=False):
    class_id: int = Field(ge=0)
    xyxy: list[float] = Field(min_length=4, max_length=4)

    def normalize(self, item, classes):
        x1, y1, x2, y2 = self.xyxy
        w, h = item["width"], item["height"]
        if self.class_id >= len(classes) or not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            raise HTTPException(422, "Invalid class or rectangle · 類別或原圖框線越界")
        return [self.class_id, (x1 + x2) / (2*w), (y1 + y2) / (2*h), (x2-x1) / w, (y2-y1) / h]


class Prediction(Box):
    score: float = Field(ge=0, le=1)


class Decision(BaseModel, strict=True, extra="forbid"):
    item_id: Fingerprint
    sha256: Fingerprint
    target_id: Fingerprint | None
    addition_id: Identifier | None = None
    attempt_id: Identifier
    status: Literal["accepted", "pending", "cancelled", "rejected"]
    box: Box | None
    reviewer: Identifier
    reason: str = Field(min_length=1, max_length=500)
    predictions: list[Prediction] = Field(max_length=2000)
    decided_at: datetime | None = Field(default=None, strict=False)

    @model_serializer(mode="wrap")
    def serialize(self, handler):
        # Keep the original request digest for single-object v1 receipts.
        data = handler(self)
        if self.addition_id is None:
            data.pop("addition_id", None)
        return data

    def identity(self):
        # An attempt may change after cancellation. The assigned object may not.
        return self.item_id, self.target_id or "", self.addition_id or ""

    @field_validator("reason")
    @classmethod
    def portable_reason(cls, value):
        if not value.strip() or any(c in value for c in ("\x00", "/", "\\", "\n", "\r")):
            raise ValueError("Provide a short reason without paths")
        return value


class Batch(BaseModel, strict=True, extra="forbid"):
    format: Literal["lv.review.v1"]
    dataset_id: Fingerprint
    revision: Fingerprint
    task_id: Identifier
    items: list[Decision] = Field(min_length=1, max_length=500)

    @model_validator(mode="after")
    def unique_assignments(self):
        assigned = set()
        attempts = set()
        implicit = set()
        additions = set()
        for item in self.items:
            if item.target_id is not None and item.addition_id is not None:
                raise ValueError("Cannot both replace and append an object")
            if item.target_id is None:
                if item.addition_id is None:
                    implicit.add(item.item_id)
                else:
                    additions.add(item.item_id)
            attempt = item.item_id, item.attempt_id
            if item.identity() in assigned or attempt in attempts:
                raise ValueError("Duplicate object or transfer in a review batch")
            assigned.add(item.identity())
            attempts.add(attempt)
        if implicit & additions:
            raise ValueError("Multiple additions need stable individual IDs")
        return self


def item_key(row):
    return digest([row["relative"], row["sha"]])


def selection(run, body, number):
    """Never export worker-local keys, file handles, grants or absolute paths."""
    names = run["class_names"]
    dataset = digest([run["_cleanlab_inventory"]["files"], names])
    rows = sorted(body["rows"].values(), key=lambda row: row["relative"])
    held = {r["sha"] for r in rows if r["split"] != "train" or r["output_split"] != "train"}
    items = []
    for row in rows:
        if "size" not in row or "has_label" not in row:
            raise HTTPException(409, "Save a fresh checkpoint · 請先另存含來源資訊的新版本")
        key = item_key(row)
        w, h = row["size"]
        objects = []
        for i, (cid, x, y, bw, bh) in enumerate(row["after"]):
            xyxy = [max(0, x-bw/2)*w, max(0, y-bh/2)*h, min(1, x+bw/2)*w, min(1, y+bh/2)*h]
            objects.append(dict(object_id=digest([key, i, cid, xyxy]), class_id=cid, xyxy=xyxy))
        if row["excluded"]:
            route = "excluded"
        elif row["sha"] in held:
            route = "held"
        elif objects:
            route = "revise"
        elif row["has_label"] or row.get("use_return"):
            route = "background"
        else:
            route = "unlabelled"
        items.append(dict(
            item_id=key, relative=row["relative"], sha256=row["sha"], width=w, height=h,
            orientation=row["orientation"], split=row["output_split"], source_split=row["split"],
            route=route, objects=objects,
        ))
    data = dict(
        format="lv.selection.v1", dataset_id=dataset, classes=names, number=number,
        parent=body.get("parent"), restored_from=body.get("restored_from"),
        coordinates="original-pixel-xyxy-half-open", items=items,
        accepted_batch=body.get("accepted_batch"),
    )
    return dict(data, revision=digest(data))


def correspondence(before, after, batch):
    """Join accepted objects across revisions without exposing a local database ID."""
    old = {item["item_id"]: item for item in before["items"]}
    new = {item["item_id"]: item for item in after["items"]}
    result = []
    appended = {}
    for decision in batch.items:
        key = decision.item_id
        source = old[key]
        if decision.target_id is None:
            position = appended.get(key, len(source["objects"]))
            appended[key] = position + 1
        else:
            position = next(
                i for i, obj in enumerate(source["objects"]) if obj["object_id"] == decision.target_id
            )
        result.append(dict(
            item_id=key, attempt_id=decision.attempt_id,
            from_route=source["route"], to_route=new[key]["route"],
            from_object=decision.target_id, to_object=new[key]["objects"][position]["object_id"],
        ))
    return result


def init_log(db):
    db.execute("""CREATE TABLE IF NOT EXISTS cleanlab_selection_log(
        source TEXT NOT NULL, task TEXT NOT NULL, request TEXT NOT NULL,
        base INTEGER NOT NULL, result INTEGER NOT NULL, payload TEXT NOT NULL,
        receipt TEXT NOT NULL, created TEXT NOT NULL, PRIMARY KEY(source,request))""")
    db.execute("""CREATE INDEX IF NOT EXISTS cleanlab_selection_by_task
                  ON cleanlab_selection_log(source,task)""")
    db.execute("""CREATE TABLE IF NOT EXISTS cleanlab_selection_attempts(
        source TEXT NOT NULL, task TEXT NOT NULL, head TEXT NOT NULL, signatures TEXT NOT NULL,
        PRIMARY KEY(source,task))""")


def history(db, source, number):
    return [
        dict(**json.loads(payload), receipt=json.loads(receipt), received_at=created)
        for payload, receipt, created in db.execute(
            """SELECT payload,receipt,created FROM cleanlab_selection_log
               WHERE source=? AND (base=? OR result=?) ORDER BY rowid""",
            (source, number, number),
        )
    ]


def _head(db, source, task):
    return db.execute(
        """SELECT request,payload,receipt FROM cleanlab_selection_log
           WHERE source=? AND task=? ORDER BY rowid DESC LIMIT 1""", (source, task)
    ).fetchone()


def _signatures(payload):
    return {row["item_id"] + ":" + row["attempt_id"]: digest(row) for row in payload["items"]}


def _attempts(db, source, task, head):
    """Keep all used transfer IDs immutable without decoding every full checkpoint."""
    if head is None:
        return {}
    # Read-only previews can encounter a database written by an older LV.
    if db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='cleanlab_selection_attempts'"
    ).fetchone():
        cached = db.execute(
            "SELECT signatures FROM cleanlab_selection_attempts WHERE source=? AND task=? AND head=?",
            (source, task, head[0]),
        ).fetchone()
        if cached:
            return json.loads(cached[0])
    known = {}
    for (payload,) in db.execute(
        "SELECT payload FROM cleanlab_selection_log WHERE source=? AND task=?", (source, task)
    ):
        known.update(_signatures(json.loads(payload)))
    return known


def record(db, source, batch, base, receipt):
    payload = batch.model_dump(mode="json")
    request = digest(payload)
    known = _attempts(db, source, batch.task_id, _head(db, source, batch.task_id))
    known.update(_signatures(payload))
    db.execute(
        "INSERT OR REPLACE INTO cleanlab_selection_attempts VALUES(?,?,?,?)",
        (source, batch.task_id, request, json.dumps(known)),
    )
    db.execute(
        "INSERT INTO cleanlab_selection_log VALUES(?,?,?,?,?,?,?,?)",
        (source, batch.task_id, request, base, receipt["number"],
         json.dumps(payload, allow_nan=False), json.dumps(receipt),
         datetime.now(timezone.utc).isoformat()),
    )


def replay(db, source, batch):
    """The same attempt cannot be rewritten, and an accepted item remains locked."""
    # Preserve the v1 ordering by item ID, breaking ties only for new multi-object batches.
    batch.items.sort(key=Decision.identity)
    payload = batch.model_dump(mode="json")
    exact = db.execute(
        "SELECT receipt FROM cleanlab_selection_log WHERE source=? AND request=?",
        (source, digest(payload)),
    ).fetchone()
    if exact:
        return json.loads(exact[0])
    head = _head(db, source, batch.task_id)
    if not head:
        return None
    incoming = {item.identity(): item for item in batch.items}
    # Each checkpoint locks the previous acceptances and the full assignment
    # list, so the latest one includes every previous accepted decision.
    old = Batch.model_validate_json(head[1])
    if (json.loads(head[2])["applied"] or old.revision != batch.revision
            or {d.identity() for d in old.items} != incoming.keys()):
        raise stale_source()
    for prior in old.items:
        new = incoming[prior.identity()]
        if prior.predictions != new.predictions or (prior.status == "accepted" and prior != new):
            raise stale_source()
    known = _attempts(db, source, batch.task_id, head)
    for attempt, signature in _signatures(payload).items():
        if attempt in known and known[attempt] != signature:
            raise stale_source()
    return None


def stage(manifest, body, batch, edits):
    """Validate the complete batch before writing any image. Preserve unrelated objects."""
    if batch.dataset_id != manifest["dataset_id"] or batch.revision != manifest["revision"]:
        raise stale_source()
    entries = {i["item_id"]: i for i in manifest["items"]}
    rows = {item_key(row): row for row in body["rows"].values()}
    updates = {}
    complete = True
    for decision in sorted(batch.items, key=Decision.identity):
        item = entries.get(decision.item_id)
        if not item or decision.sha256 != item["sha256"]:
            raise stale_source()
        if item["route"] not in ("revise", "unlabelled"):
            raise HTTPException(422, "Not an eligible training item · 不可匯入保留集、背景或已排除項目")
        targets = {obj["object_id"]: i for i, obj in enumerate(item["objects"])}
        if decision.target_id is not None and decision.target_id not in targets:
            raise stale_source()
        if targets and decision.target_id is None and decision.addition_id is None:
            raise stale_source()
        for prediction in decision.predictions:
            prediction.normalize(item, manifest["classes"])
        box = decision.box.normalize(item, manifest["classes"]) if decision.box else None
        if decision.status != "accepted":
            complete = False
            continue
        if box is None:
            raise HTTPException(422, "Accepted item requires a rectangle · 採用時須提供實際修正框")
        row = rows[decision.item_id]
        key = row["id"]
        if key not in updates:
            previous = edits.get(key, {})
            if "returned" in previous and not previous.get("use_return"):
                raise HTTPException(409, "Resolve pending return first · 已有待處理的回傳框")
            updates[key] = dict(
                previous, returned=list(row["after"]), use_return=True,
                active_status="revised" if targets else "confirmed",
                handoff=batch.task_id, revision=previous.get("revision", 0)+1,
            )
        boxes = updates[key]["returned"]
        if decision.target_id is None:
            if box in boxes:
                raise HTTPException(422, "Duplicate new box · 新增框不得重複")
            boxes.append(box)
        else:
            boxes[targets[decision.target_id]] = box
    return updates if complete else {}
