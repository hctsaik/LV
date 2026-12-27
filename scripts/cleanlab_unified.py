"""Compose reviewed boxes, image decisions and split overrides without editing source files."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
import unicodedata
import zipfile
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from typing import Literal
from xml.etree import ElementTree as ET

import yaml
from fastapi import HTTPException, Response
from PIL import Image
from pydantic import BaseModel, Field

from cleanlab_audit import read_boxes
from cleanlab_export import (
    InvalidDataset,
    ExportConflict,
    build_plan,
    digest,
    inventory_files,
    validate_names,
)
from cleanlab_export_api import Attachment
from cleanlab_model_jobs import stale_source
from cleanlab_review_store import sha256_file
from gt_pred_diff import iou_cxcywh
from label_formats import annotation_boxes_for_image, coco_file_for_root, voc_xml_for_image
from yolo_layout import IMAGE_SUFFIXES


def merge_boxes(original, returned, edits):
    """Never apply an object index to a reordered annotation. Require reciprocal unique overlap."""
    boxes = [list(b) for b in (original if returned is None else returned)]
    removed = set()
    for index, label in edits.items():
        old = original[index]
        if returned is None:
            match = index
        else:
            matches = [i for i, b in enumerate(boxes) if iou_cxcywh(old[1:], b[1:]) >= 0.5]
            if not matches and label is None:
                continue
            if (
                len(matches) != 1
                or sum(iou_cxcywh(b[1:], boxes[matches[0]][1:]) >= 0.5 for b in original) != 1
            ):
                raise ValueError("Ambiguous or removed object · 物件無法唯一配對或已移除")
            match = matches[0]
            if boxes[match][0] not in (old[0], label):
                raise ValueError("Conflicting classes · 改標與回傳類別衝突")
        if label is None:
            removed.add(match)
        else:
            boxes[match][0] = label
    return [b for i, b in enumerate(boxes) if i not in removed]


def connect(store):
    db = sqlite3.connect(store.path, timeout=15)
    db.execute("""CREATE TABLE IF NOT EXISTS cleanset_edits (
        snapshot TEXT, image TEXT, payload TEXT NOT NULL, revision INTEGER NOT NULL,
        PRIMARY KEY(snapshot,image))""")
    return db


def file_id(path, sha):
    return digest([str(path), sha])


def overlays(store, snapshot):
    with closing(connect(store)) as db:
        return {
            key: dict(json.loads(raw), revision=rev)
            for key, raw, rev in db.execute(
                "SELECT image,payload,revision FROM cleanset_edits WHERE snapshot=?", (snapshot,)
            )
        }


def patch(store, snapshot, key, update, expected=None):
    with closing(connect(store)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        row = db.execute(
            "SELECT payload,revision FROM cleanset_edits WHERE snapshot=? AND image=?", (snapshot, key)
        ).fetchone()
        old, revision = (json.loads(row[0]), row[1]) if row else ({}, 0)
        if expected is not None and revision != expected:
            raise stale_source()
        new = {**old, **update}
        if old != new:
            db.execute(
                "INSERT OR REPLACE INTO cleanset_edits VALUES(?,?,?,?)",
                (snapshot, key, json.dumps(new, allow_nan=False), revision + 1),
            )


def propose(store, snapshot, src, result, hid):
    # A returned file is only a proposal. A new return never inherits approval.
    key = file_id(src.path, src.sha)
    old = overlays(store, snapshot).get(key, {})
    if old.get("returned") != result["boxes"] or old.get("handoff") != hid:
        patch(
            store,
            snapshot,
            key,
            {"returned": result["boxes"], "handoff": hid, "use_return": False},
            old.get("revision", 0),
        )


def source_boxes(path, label, names, inventory, documents, size):
    if label and label.is_file() and label.suffix.lower() == ".txt":
        if label not in inventory:
            raise ValueError("Annotation outside inventory · 標註不在來源清單")
        boxes = [list(b) for b in read_boxes(label, names)[0]]
        if boxes or not annotation_boxes_for_image(path):
            return boxes
        raise ValueError("Mixed annotations · 同圖含多種標註")
    coco = coco_file_for_root(path.parent) or coco_file_for_root(path.parent.parent)
    voc = voc_xml_for_image(path)
    lm = path.with_suffix(".json")
    lm = lm if lm.is_file() else None
    files = [p for p in (coco, voc, lm) if p]
    if not files:
        if annotation_boxes_for_image(path) is not None:
            raise ValueError("Unsupported annotation · 不支援的標註格式")
        return []
    if len(files) != 1 or files[0] not in inventory:
        raise ValueError("Ambiguous annotation · 標註來源不唯一")
    if coco:
        if coco not in documents:
            doc = json.loads(coco.read_bytes())
            images = {i["id"]: i for i in doc["images"]}
            dims = {Path(i["file_name"]).name: (i["width"], i["height"]) for i in images.values()}
            if len(dims) != len(doc["images"]):
                raise ValueError("COCO filenames must be unique · COCO 檔名重複")
            counts = defaultdict(int)
            for obj in doc["annotations"]:
                if obj.get("segmentation") or obj.get("iscrowd") or len(obj["bbox"]) != 4:
                    raise ValueError("Only detection boxes · 不支援遮罩或群組")
                counts[Path(images[obj["image_id"]]["file_name"]).name] += 1
            documents[coco] = dims, counts
        dims, counts = documents[coco]
        if dims.get(path.name) != size:
            raise ValueError("Mismatched COCO dimensions · COCO 尺寸不符")
        expected = counts[path.name]
    elif lm:
        doc = json.loads(lm.read_bytes())
        if (doc["imageWidth"], doc["imageHeight"]) != size or any(
            s.get("shape_type") != "rectangle" or len(s["points"]) != 2 for s in doc["shapes"]
        ):
            raise ValueError("Only LabelMe rectangles · 僅支援 LabelMe 矩形")
        expected = len(doc["shapes"])
    else:
        raw = voc.read_bytes()
        if b"<!DOCTYPE" in raw.upper():
            raise ValueError("Unsupported XML · 不支援此 XML")
        xml = ET.fromstring(raw)
        if xml.tag != "annotation" or xml.find(".//polygon") is not None:
            raise ValueError("Only VOC rectangles · 僅支援 VOC 矩形")
        expected = len(list(xml.iter("object")))
    entries = annotation_boxes_for_image(path)
    if entries is None or len(entries) != expected:
        raise ValueError("Incomplete rectangles · 矩形解析不完整")
    return [[names.index(b[6]), *b[1:5]] for b in entries]


def validated_files(run):
    inv = run.get("_cleanlab_inventory")
    if not inv or inv["files"] != [inventory_files(r, run["mode"] == "detector") for r in inv["roots"]]:
        raise stale_source()
    files = {}
    for root, mapping in zip(inv["roots"], inv["files"], strict=True):
        for key, sha in mapping.items():
            path = root / key
            if len(sha) != 64 or path.resolve() != path or not path.is_relative_to(root):
                raise stale_source()
            files[path] = sha
    return files


def build(run, store, *, staged_edits=None):
    if run["mode"] != "detector":
        raise HTTPException(422, "Use a detection dataset · 請選擇偵測資料集")
    try:
        plan = build_plan(run, store)
    except ExportConflict as exc:
        raise stale_source() from exc
    inv = run["_cleanlab_inventory"]
    files = validated_files(run)
    names = list(run.get("class_names") or sorted({r["label"] for r in run["records"]}))
    if (
        not names
        or len(set(names)) != len(names)
        or not all(n.strip() and not set("\r\n\0") & set(n) for n in names)
    ):
        raise HTTPException(422, "Invalid classes · 類別表不一致")
    edits = overlays(store, plan.snapshot_id) if staged_edits is None else staged_edits
    decisions = defaultdict(list)
    sources_by_key = {digest([plan.snapshot_id, str(path)]): Path(path) for path in run["image_paths"]}
    for row in plan.rows:
        decisions[sources_by_key[row["source_key"]]].append(row)
    images, blockers, paths, docs = [], [], {}, {}
    sources = {Path(s["path"]): s for s in inv["images"]}
    output_names = defaultdict(list)
    for path, sha in sorted(files.items()):
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        src = sources.get(path)
        root_id = next(i for i, r in enumerate(inv["roots"]) if path.is_relative_to(r))
        rel = path.relative_to(inv["roots"][root_id]).as_posix()
        if len(inv["roots"]) > 1:
            rel = f"{root_id + 1}/{rel}"
        key = file_id(path, sha)
        paths[key] = path
        extra = edits.get(key, {})
        reviews = decisions.pop(path, [])
        excluded = extra.get("excluded", False) or any(r["action"] == "exclude_image" for r in reviews)
        split = src["split"] if src else "unknown"
        output_split = extra.get("split") or split
        row = dict(
            id=key,
            relative=rel,
            sha=sha,
            split=split,
            output_split=output_split,
            excluded=excluded,
            before=[],
            after=[],
            revision=extra.get("revision", 0),
            reviews=[
                {k: r[k] for k in ("record_id", "record_revision", "obj_index", "decision", "output_label")}
                for r in reviews
                if r["decision"]
            ],
            **{
                k: v
                for k, v in extra.items()
                if k in ("returned", "use_return", "handoff", "flag", "quality_flag", "active_status")
            },
        )
        images.append(row)
        try:
            with Image.open(path) as image:
                row["size"] = list(image.size)
                row["orientation"] = image.getexif().get(274, 1)
            if src is None:
                raise ValueError("Unpaired image · 影像未進入原始盤點")
            boxes = source_boxes(path, src["label_path"], names, files, docs, tuple(row["size"]))
            row["before"] = boxes
            row["has_label"] = bool(boxes or (src["label_path"] and src["label_path"].is_file()))
            changes = {}
            for r in reviews:
                pos = r["obj_index"]
                if pos is not None:
                    if (
                        pos >= len(boxes)
                        or names[boxes[pos][0]] != r["original_label"]
                        or any(abs(x - y) > 1e-7 for x, y in zip(boxes[pos][1:], r["bbox"], strict=True))
                    ):
                        raise ValueError("Changed object identity · 原物件不一致")
                if r["action"] not in ("relabel", "exclude_object"):
                    continue
                if pos is None and len(boxes) != 1:
                    raise ValueError("Object review required · 多框請用物件覆核")
                changes[pos or 0] = names.index(r["output_label"]) if r["output_label"] is not None else None
            if excluded:
                continue
            if output_split not in ("train", "val", "test"):
                raise ValueError("Select train, val or test · 請選擇分割")
            result = merge_boxes(boxes, extra["returned"] if extra.get("use_return") else None, changes)
            for cid, x, y, w, h in result:
                if not (
                    0 <= cid < len(names)
                    and 0 < w <= 1
                    and 0 < h <= 1
                    and w / 2 - 7.5e-7 <= x <= 1 - w / 2 + 7.5e-7
                    and h / 2 - 7.5e-7 <= y <= 1 - h / 2 + 7.5e-7
                ):
                    raise ValueError("Invalid rectangle · 框線越界")
            row["after"] = result
            row["output"] = f"images/{output_split}/{path.name}"
            address = (output_split, unicodedata.normalize("NFC", path.stem).casefold())
            output_names[address].append(row)
        except (ValueError, KeyError, IndexError, TypeError, OSError, ET.ParseError) as exc:
            if not excluded:
                # Never leak an absolute filename from a decoder error.
                msg = (
                    str(exc)
                    if isinstance(exc, ValueError) and " · " in str(exc)
                    else "Check source and labels · 請檢查來源與類別"
                )
                blockers.append(dict(id=key, message=msg))
    if decisions or not images:
        raise stale_source()
    try:
        # Flat archives share a label stem even across different image suffixes.
        # Keep every source identity and rename only colliding exported copies.
        for group in output_names.values():
            if len(group) > 1:
                for item in group:
                    dest = Path(item["output"])
                    item["output"] = dest.with_stem("lv-" + digest(item["relative"])).as_posix()
        validate_names([r["output"] for r in images if "output" in r])
        validate_names([Path(r["output"]).with_suffix(".txt").as_posix() for r in images if "output" in r])
    except InvalidDataset:
        blockers.append(dict(id="", message="Unsafe output name · 匯出檔名不安全"))
    counts = dict(
        images=sum(not r["excluded"] for r in images),
        boxes=sum(len(r["after"]) for r in images),
        deferred=plan.counts["deferred"],
        unreviewed=plan.counts["unreviewed"],
        excluded=sum(r["excluded"] for r in images),
    )
    version = digest([1, plan.version, names, images, blockers])
    return dict(
        snapshot_id=plan.snapshot_id,
        version=version,
        names=names,
        images=images,
        blockers=blockers,
        counts=counts,
    ), paths


def write_zip(stream, view, paths, fmt):
    names = view["names"]
    categories = [dict(id=i, name=name) for i, name in enumerate(names)]
    coco = defaultdict(lambda: dict(images=[], annotations=[], categories=categories))
    splits = set()
    checks = {}
    with zipfile.ZipFile(stream, "w", allowZip64=True) as z:

        def put(name, value):
            if not isinstance(value, (str, bytes)):
                value = json.dumps(value, ensure_ascii=False, allow_nan=False)
            data = value.encode() if isinstance(value, str) else value
            checks[name] = hashlib.sha256(data).hexdigest()
            z.writestr(name, data, compress_type=zipfile.ZIP_DEFLATED)

        put("classes.txt", "\n".join(names) + "\n")
        for i, row in enumerate(view["images"], 1):
            if row["excluded"]:
                continue
            src = paths[row["id"]]
            if src.resolve() != src:
                raise stale_source()
            sha = hashlib.sha256()
            dest = row["output"]
            with src.open("rb") as source, z.open(dest, "w", force_zip64=True) as out:
                while chunk := source.read(1024 * 1024):
                    sha.update(chunk)
                    out.write(chunk)
            if sha.hexdigest() != row["sha"]:
                raise stale_source()
            checks[dest] = row["sha"]
            split = row["output_split"]
            splits.add(split)
            w, h = row["size"]
            boxes = row["after"]
            stem = dest.rsplit(".", 1)[0]
            if fmt == "yolo":
                put(f"labels/{split}/{Path(dest).stem}.txt", "".join(" ".join(map(str, b)) + "\n" for b in boxes))
                continue
            if fmt == "coco":
                doc = coco[split]
                doc["images"].append(dict(id=i, width=w, height=h, file_name=Path(dest).name))
            elif fmt == "voc":
                xml = ET.Element("annotation")
                ET.SubElement(xml, "filename").text = Path(dest).name
                size = ET.SubElement(xml, "size")
                ET.SubElement(size, "width").text = str(w)
                ET.SubElement(size, "height").text = str(h)
            else:
                shapes = []
            for cid, x, y, bw, bh in boxes:
                left, top = max(0, x - bw / 2) * w, max(0, y - bh / 2) * h
                right, bottom = min(1, x + bw / 2) * w, min(1, y + bh / 2) * h
                if fmt == "coco":
                    doc["annotations"].append(
                        dict(
                            id=len(doc["annotations"]) + 1,
                            image_id=i,
                            category_id=cid,
                            bbox=[left, top, right - left, bottom - top],
                            iscrowd=0,
                            area=(right - left) * (bottom - top),
                        )
                    )
                elif fmt == "voc":
                    obj = ET.SubElement(xml, "object")
                    ET.SubElement(obj, "name").text = names[cid]
                    bb = ET.SubElement(obj, "bndbox")
                    for k, v in zip(
                        ("xmin", "ymin", "xmax", "ymax"), (left, top, right, bottom), strict=True
                    ):
                        ET.SubElement(bb, k).text = str(v)
                else:
                    shapes.append(
                        dict(
                            label=names[cid],
                            points=[[left, top], [right, bottom]],
                            shape_type="rectangle",
                            group_id=None,
                            flags={},
                        )
                    )
            if fmt == "voc":
                put(stem + ".xml", ET.tostring(xml, encoding="utf-8", xml_declaration=True))
            elif fmt == "labelme":
                put(
                    stem + ".json",
                    dict(
                        version="5.0.0",
                        imagePath=Path(dest).name,
                        imageWidth=w,
                        imageHeight=h,
                        imageData=None,
                        shapes=shapes,
                        flags={},
                    ),
                )
        for split, doc in coco.items():
            put(f"images/{split}/_annotations.coco.json", doc)
        put(
            "data.yaml",
            yaml.safe_dump(
                {**{s: "images/" + s for s in sorted(splits)}, "names": names}, allow_unicode=True
            ),
        )
        put("cleanlab-manifest.json", {**view, "format": fmt, "files": checks.copy()})
    with zipfile.ZipFile(stream) as z:
        if z.testzip() is not None:
            raise HTTPException(500, "Incomplete ZIP")
    stream.seek(0, 2)


class Edit(BaseModel, extra="forbid", strict=True):
    version: str = Field(pattern="^[a-f0-9]{64}$")
    excluded: bool | None = None
    use_return: bool | None = None
    split: Literal["train", "val", "test", ""] | None = None


class Download(BaseModel, extra="forbid", strict=True):
    version: str = Field(pattern="^[a-f0-9]{64}$")
    format: Literal["yolo", "coco", "voc", "labelme"]


def register_unified(app, get_store, resolve):
    base = "/api/v1/runs/{run_id}/cleanlab/cleanset"
    state = app.state

    def current(run_id):
        with state.lock:
            run = state.runs.get(run_id)
            if not run or state.current_run_id != run_id:
                raise stale_source()
        if run.get("_cleanlab_grants"):
            resolve(run["_cleanlab_folders"], run["_cleanlab_grants"])
        return run

    def preview(run_id, version=None):
        run = current(run_id)
        view, paths = build(run, get_store())
        if current(run_id) is not run or (version and view["version"] != version):
            raise stale_source()
        return view, paths

    from cleanlab_versions import register_versions

    register_versions(app, current, get_store)

    @app.get(base)
    def unified_preview(run_id: str):
        return preview(run_id)[0]

    @app.get(base + "/{key}/image")
    def source_image(run_id: str, key: str):
        from safe_io import safe_open_image
        from io import BytesIO

        inv = current(run_id).get("_cleanlab_inventory")
        if inv:
            for root, mapping in zip(inv["roots"], inv["files"], strict=True):
                for name, sha in mapping.items():
                    path = root / name
                    if path.suffix.lower() not in IMAGE_SUFFIXES or file_id(path, sha) != key:
                        continue
                    if len(sha) != 64 or path.resolve() != path or sha256_file(path) != sha:
                        raise stale_source()
                    image = safe_open_image(path)
                    if image is None:
                        raise HTTPException(422, "Unreadable image")
                    with image, BytesIO() as buf:
                        image.thumbnail((1080, 1080))
                        image.save(buf, format="JPEG", quality=90)
                        return Response(
                            buf.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "no-store"}
                        )
        raise stale_source()

    @app.put(base + "/{key}")
    def unified_edit(run_id: str, key: str, edit: Edit):
        with state.lock:
            view, _ = preview(run_id, edit.version)
            row = next((r for r in view["images"] if r["id"] == key), None)
            changes = edit.model_dump(exclude_none=True, exclude={"version"})
            if not row or not changes or (edit.use_return and "returned" not in row):
                raise HTTPException(422, "Invalid image decision")
            patch(get_store(), view["snapshot_id"], key, changes, row["revision"])
        return preview(run_id)[0]

    @app.post(base + "/download")
    def unified_download(run_id: str, request: Download):
        view, paths = preview(run_id, request.version)
        if view["blockers"] or not view["counts"]["images"]:
            raise HTTPException(422, "Resolve conflicts before export · 請先處理衝突或空資料集")
        temp = Path(tempfile.gettempdir()).resolve()
        if any(temp.is_relative_to(r) for r in current(run_id)["_cleanlab_inventory"]["roots"]):
            raise HTTPException(422, "Choose a separate staging directory")
        stream = tempfile.TemporaryFile(mode="w+b", dir=temp)
        try:
            write_zip(stream, view, paths, request.format)
            preview(run_id, request.version)
            return Attachment(
                stream, "application/zip", f"cleanset-{request.format}-{request.version[:12]}.zip"
            )
        except BaseException:
            stream.close()
            raise
