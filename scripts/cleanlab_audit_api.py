"""NativeApp-bound source inventory, geometry handoff and non-destructive readback."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import re
import uuid
from typing import Literal

import cleanlab_audit as audit
import labeling_handoff as labeling
from cleanlab_model_jobs import stale_source
from cleanlab_review_store import review_identity, sha256_file
from fastapi import HTTPException, Response
from PIL import Image
from pydantic import BaseModel, Field
from safe_io import safe_open_image


class Triage(BaseModel, extra="forbid"):
    decision: Literal["pending", "keep", "fix", "skip_left", "skip_right"]
    revision: int = Field(ge=0)


class Scan(BaseModel, extra="forbid"):
    prediction_folder: str | None = Field(default=None, max_length=4096)
    prediction_folder_grant_id: str | None = Field(default=None, max_length=256)
    confidence: float = Field(default=0.7, ge=0.1, le=1)
    distance: int = Field(default=4, ge=0, le=12)


def send(src, names, issue, snapshot):
    if src.path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
        raise HTTPException(422, "Annotation 支援 JPG 和 PNG。")
    picture = safe_open_image(src.path)
    if picture is None:
        raise stale_source()
    w, h = picture.size
    shapes = []
    for i, (cid, x, y, bw, bh) in enumerate(src.boxes):
        shapes.append(
            dict(
                label=names[cid],
                shape_type="rectangle",
                flags={},
                group_id=None,
                description="CleanLab" if i == issue.get("target") else "",
                points=[
                    [max(0, x - bw / 2) * w, max(0, y - bh / 2) * h],
                    [min(1, x + bw / 2) * w, min(1, y + bh / 2) * h],
                ],
            )
        )
    if issue["kind"] == "missing":
        cid, x, y, bw, bh, score = issue["prediction"]
        shapes.append(
            dict(
                label=names[cid],
                shape_type="rectangle",
                flags={},
                group_id=None,
                description="CleanLab · unconfirmed prediction",
                score=score,
                points=[
                    [max(0, x - bw / 2) * w, max(0, y - bh / 2) * h],
                    [min(1, x + bw / 2) * w, min(1, y + bh / 2) * h],
                ],
            )
        )
    folder = labeling.send_to_labeling(
        [dict(path=str(src.path), split=src.split)],
        [0],
        source="cleanlab",
        task="verify",
        class_options=names,
        manifest={str(src.path): {"sha256": src.sha}},
        payload=dict(kind="cleanlab_geometry", snapshot=snapshot, issue=issue),
        instructions="核對現有框，僅在確認後修正。",
        rectangle_seed=dict(
            shapes=shapes, imageWidth=w, imageHeight=h, flags={}, imageData=None, version="2.4.0"
        ),
    )
    if not folder:
        raise HTTPException(422, "無法建立標註副本。")
    return folder.name


def _mask_box(shape, width, height):
    """Convert a LabelMe PNG patch to half-open detection bounds without modifying it."""
    points = shape["points"]
    if not isinstance(points, list) or len(points) != 2 or not all(
        isinstance(p, list) and len(p) == 2 and all(type(v) is int for v in p) for p in points
    ):
        raise ValueError("Invalid mask coordinates")
    (x, y), (right, bottom) = points
    if not (0 <= x <= right < width and 0 <= y <= bottom < height):
        raise ValueError("Mask outside source")
    size = (right - x + 1, bottom - y + 1)
    if size[0] * size[1] > 32_000_000 or not isinstance(shape["mask"], str):
        raise ValueError("Invalid mask patch")
    raw = base64.b64decode(shape["mask"], validate=True)
    try:
        with Image.open(io.BytesIO(raw), formats=("PNG",)) as mask:
            if mask.size != size or mask.mode != "L" or mask.is_animated:
                raise ValueError("Mask dimensions or format differ")
            values = {v for v, count in enumerate(mask.histogram()) if count}
            bounds = mask.getbbox()
            if not bounds or not (values <= {0, 255} or values <= {0, 1}):
                raise ValueError("Expected non-empty binary mask")
    except (Image.DecompressionBombError, OSError, SyntaxError) as exc:
        raise ValueError("Invalid mask image") from exc
    l, t, r, b = bounds
    return [[x + l, y + t], [x + r, y + b]]


def readback(hid, src, names, issue, snapshot):
    if not re.fullmatch(r"cleanlab_\d{8}_\d{6}_[a-f0-9]{6}", hid):
        raise stale_source()
    root = labeling.handoff_root().resolve()
    folder = root / hid
    spec_path = folder / "_handoff.json"
    sidecar = folder / "images" / (src.sha + ".json")
    staged = sidecar.with_suffix(src.path.suffix.lower())
    if any(p.resolve() != p or not p.is_file() for p in (spec_path, sidecar, staged)):
        raise stale_source()
    if spec_path.stat().st_size > 2_000_000 or sidecar.stat().st_size > 8_000_000:
        raise stale_source()
    spec = json.loads(spec_path.read_text())
    expected = dict(kind="cleanlab_geometry", snapshot=snapshot, issue=issue)
    if (
        spec["handoff_id"] != hid
        or spec["source"] != "cleanlab"
        or spec["payload"] != expected
        or spec["items"][0]["sha256"] != src.sha
        or sha256_file(staged) != src.sha
    ):
        raise stale_source()
    raw = sidecar.read_bytes()
    if hashlib.sha256(raw).hexdigest() == spec["items"][0]["seed_sha"]:
        raise HTTPException(409, "尚未收到變更，請先在 Annotation 儲存。")
    result = json.loads(raw)
    w, h = safe_open_image(src.path).size
    if (
        result["imagePath"] != staged.name
        or result["imageWidth"] != w
        or result["imageHeight"] != h
        or not isinstance(result["shapes"], list)
    ):
        raise stale_source()
    boxes = []
    for shape in result["shapes"]:
        points = shape["points"]
        if shape["shape_type"] == "mask":
            points = _mask_box(shape, w, h)
        elif shape["shape_type"] != "rectangle" or len(points) not in (2, 4):
            raise ValueError()
        coords = [(float(x), float(y)) for x, y in points]
        if not all(math.isfinite(x) and math.isfinite(y) for x, y in coords):
            raise ValueError()
        xs, ys = zip(*coords, strict=True)
        left, right, top, bottom = min(xs), max(xs), min(ys), max(ys)
        if not (0 <= left < right <= w and 0 <= top < bottom <= h):
            raise ValueError()
        if len(points) == 4 and set(coords) != {(left, top), (left, bottom), (right, top), (right, bottom)}:
            raise ValueError()
        boxes.append(
            [
                names.index(shape["label"]),
                (left + right) / (2 * w),
                (top + bottom) / (2 * h),
                (right - left) / w,
                (bottom - top) / h,
            ]
        )
    return dict(
        boxes=boxes,
        filename=src.path.stem + ".txt",
        yolo="".join(" ".join(map(str, box)) + "\n" for box in boxes),
    )


def register_audit(app, get_store, resolve, prediction_root, candidates):
    state = app.state
    base = "/api/v1/runs/{run_id}/cleanlab/audit"
    state.cleanlab_scan = None

    def current(run_id):
        with state.lock:
            run = state.runs.get(run_id)
            if not run or state.current_run_id != run_id:
                raise stale_source()
        if run.get("_cleanlab_grants"):
            resolve(run["_cleanlab_folders"], run["_cleanlab_grants"])
        return run

    @app.get(base + "/metrics")
    def dashboard(run_id: str):
        run = current(run_id)
        identity = review_identity(run)
        if not identity:
            raise stale_source()
        rankings = []
        if len(run["records"]) >= 3 and len({r["label"] for r in run["records"]}) >= 2:
            for model in list(state.raw_embeddings.get(run_id, {})):
                _, _, rows, _ = candidates(run_id, model, "knn", None)
                rankings.append((model, "knn", rows))
                ranking = state.cleanlab_model_rankings.get((run_id, model))
                if ranking and ranking["snapshot_id"] == identity["snapshot_id"]:
                    rankings.append((model, "oof", ranking["candidates"]))
        saved, _ = get_store().snapshot_state(identity["snapshot_id"])
        current(run_id)
        return audit.metrics(run, identity, saved, rankings)

    @app.post(base)
    def analyze(run_id: str, request: Scan):
        run = current(run_id)
        identity = review_identity(run)
        inventory = run.get("_cleanlab_inventory")
        if not identity or not inventory:
            raise stale_source()
        root = (
            prediction_root(run, request, image_paths=[row["path"] for row in inventory["images"]])
            if request.prediction_folder
            else None
        )
        try:
            sources, issues, counts = audit.scan(run, root, request.confidence, request.distance)
        except (OSError, UnicodeError, OverflowError, RuntimeError) as exc:
            raise HTTPException(422, "影像或標註無法讀取。") from exc
        except ValueError as exc:
            raise HTTPException(
                422, str(exc) if str(exc).endswith("。") else "請確認 YOLO 數值欄位。"
            ) from exc
        token = uuid.uuid4().hex
        with state.lock:
            if (
                state.current_run_id != run_id
                or state.runs.get(run_id) is not run
                or review_identity(run) != identity
            ):
                raise stale_source()
            state.cleanlab_scan = (
                run_id,
                token,
                identity["snapshot_id"],
                sources,
                {r["id"]: r for r in issues},
                request,
            )
        saved = audit.dispositions(identity["snapshot_id"])
        return dict(
            token=token,
            counts=counts,
            issues=issues,
            names=run["class_names"],
            decisions={row["id"]: saved[row["id"]] for row in issues if row["id"] in saved},
            images=[dict(filename=s.path.name, split=s.split, boxes=s.boxes) for s in sources],
        )

    def fetch(run_id, token, issue_id, peer=False):
        run = current(run_id)
        info = state.cleanlab_scan
        if not info or info[:2] != (run_id, token) or issue_id not in info[4]:
            raise stale_source()
        _, _, snapshot, sources, issues, request = info
        issue = issues[issue_id]
        if peer and "peer" not in issue:
            raise stale_source()
        src = sources[issue["peer" if peer else "image"]]
        if request.prediction_folder:
            prediction_root(run, request, image_paths=[src.path])
        try:
            if not src.current():
                raise stale_source()
        except (OSError, RuntimeError) as exc:
            raise stale_source() from exc
        return src, run["class_names"], issue, snapshot

    route = base + "/{token}/{issue_id}"

    @app.get(route + "/image")
    def image(run_id: str, token: str, issue_id: str, peer: bool = False):
        src = fetch(run_id, token, issue_id, peer)[0]
        picture = safe_open_image(src.path)
        if picture is None:
            raise stale_source()
        picture.thumbnail((1800, 1800))
        content = io.BytesIO()
        picture.convert("RGB").save(content, "JPEG", quality=92)
        return Response(content.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    def verified(run_id, token, issue_id):
        args = fetch(run_id, token, issue_id)
        identity = review_identity(current(run_id))
        if not identity or identity["snapshot_id"] != args[3]:
            raise stale_source()
        return args

    @app.put(route + "/decision")
    def decide(run_id: str, token: str, issue_id: str, request: Triage):
        with state.lock:
            _, _, issue, snapshot = verified(run_id, token, issue_id)
            if "peer" in issue:
                fetch(run_id, token, issue_id, True)
            elif request.decision.startswith("skip_"):
                raise HTTPException(422, "請選擇影像配對。")
            try:
                return audit.dispositions(snapshot, issue_id, request.decision, request.revision)
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from exc

    @app.post(route + "/send")
    def handoff(run_id: str, token: str, issue_id: str):
        with state.lock:
            try:
                return {"handoff_id": send(*verified(run_id, token, issue_id))}
            except (ValueError, OSError) as exc:
                raise HTTPException(409, "無法建立標註副本，請重新檢查來源。") from exc

    @app.post(route + "/return/{hid}")
    def receive(run_id: str, token: str, issue_id: str, hid: str):
        try:
            return readback(hid, *verified(run_id, token, issue_id))
        except (ValueError, TypeError, KeyError, IndexError, AttributeError, OSError, OverflowError) as exc:
            raise HTTPException(422, "請核對 Annotation 回傳的矩形、遮罩、影像和類別。") from exc
