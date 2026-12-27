"""Source-bound CleanLab exports. Private filesystem data never leaves this module."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import unicodedata
import zipfile
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import yaml

from cleanlab_review_store import review_identity, sha256_file
from yolo_layout import IMAGE_SUFFIXES


SCHEMA = 2


def inventory_files(root: Path, detector: bool, check_cancelled=None) -> dict[str, str]:
    """Include also files ignored by object expansion (empty, unmatched or unreadable)."""
    files = {}

    def unavailable(error):
        files["!scan"] = "unreadable"

    if root.is_symlink() or not root.is_dir():
        return {"!root": "unavailable"}
    for folder, directories, names in os.walk(root, onerror=unavailable, followlinks=False):
        current = Path(folder)
        if not detector and current != root:
            directories.clear()
        for name in list(directories):
            directory = current / name
            if directory.is_symlink():
                files[directory.relative_to(root).as_posix()] = "symlink"
                directories.remove(name)
        for name in names:
            path = current / name
            relative = path.relative_to(root).as_posix()
            if path.suffix.lower() not in IMAGE_SUFFIXES and not (detector and (
                relative in {"classes.txt", "data.yaml"} or
                path.suffix.lower() in {".xml", ".ndjson", ".jsonl", ".json"} and relative != "cleanlab-manifest.json" or
                path.suffix.lower() == ".txt" and relative.startswith(("labels/", "images/"))
            )):
                continue
            if check_cancelled:
                check_cancelled()
            try:
                if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root):
                    files[relative] = "symlink"
                else:
                    files[relative] = sha256_file(path)
            except (OSError, RuntimeError):
                files[relative] = "unreadable"
    return files


def capture_inventory(roots, records, detector, unreadable, check_cancelled):
    return {
        "roots": list(roots),
        "files": [inventory_files(root, detector, check_cancelled) for root in roots],
        "images": [{key: row.get(key) for key in ("path", "label_path", "split", "label")}
                   for row in records],
        "unreadable": bool(unreadable),
    }


class ExportConflict(Exception):
    """The current records, source files or stored decisions no longer agree."""


def digest(value) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


@dataclass
class ExportPlan:
    snapshot_id: str
    rows: list[dict]
    counts: dict
    version: str
    roots: list[Path] = field(default_factory=list)
    blockers: list[dict] = field(default_factory=list)
    pairs: list = field(default_factory=list)
    sidecars: dict = field(default_factory=dict)
    adjustments: list = field(default_factory=list)


def build_plan(run, store) -> ExportPlan:
    inventory = run.get("_cleanlab_inventory")
    if inventory and inventory["files"] != [
        inventory_files(root, run["mode"] == "detector") for root in inventory["roots"]
    ]:
        raise ExportConflict()
    identity = review_identity(run)
    if not identity:
        raise ExportConflict()
    snapshot = identity["snapshot_id"]
    ids = identity["record_ids"]
    decisions, heads = store.snapshot_state(snapshot)
    if not heads.keys() <= ids.keys():
        raise ExportConflict()
    counts = dict(records=len(ids), reviewed=0, unreviewed=0, deferred=0,
                  keep=0, relabel=0, exclude_object=0, exclude_image=0)
    rows = []
    for rid, index in sorted(ids.items()):
        record = run["records"][index]
        label = record["label"]
        review = decisions.get(rid, {})
        if review and (review["original_label"] != label or heads[rid] != review["revision"]):
            raise ExportConflict()
        decision = review.get("decision")
        resolved = review.get("resolved_label")
        action, output = "keep", label
        if decision == "exclude":
            action, output = "exclude_" + run["unit"], None
        elif decision in ("accept_suggestion", "relabel"):
            if not resolved or (decision == "accept_suggestion" and resolved != review["suggested_label"]):
                raise ExportConflict()
            action, output = "relabel", resolved
        elif decision not in (None, "keep_original", "defer") or (decision == "keep_original" and resolved != label):
            raise ExportConflict()
        counts[action] += 1
        counts["unreviewed" if decision is None else "deferred" if decision == "defer" else "reviewed"] += 1
        path = Path(run["image_paths"][index])
        rows.append(dict(schema_version=SCHEMA, snapshot_id=snapshot, record_id=rid,
            source_key=digest([snapshot, str(path)]), filename=path.name, split=record["split"],
            unit=run["unit"], obj_index=record.get("obj_index"), bbox=record.get("bbox"),
            original_label=label, decision=decision, suggested_label=review.get("suggested_label"),
            resolved_label=resolved, action=action, output_label=output, model_id=review.get("model_id"),
            k=review.get("k"), updated_at=review.get("updated_at"), record_revision=heads.get(rid, 0),
            ranking_source=review.get("ranking_source"), ranking_id=review.get("ranking_id"),
            label_quality=review.get("label_quality"), suggested_score=review.get("suggested_score"),
            algorithm_version=review.get("algorithm_version")))
    version = digest([SCHEMA, snapshot, rows, inventory["files"] if inventory else []])
    for row in rows:
        row["export_version"] = version
    plan = ExportPlan(snapshot, rows, counts, version, inventory["roots"] if inventory else [])
    try:
        validate_dataset(plan, run, ids)
    except InvalidDataset as exc:
        plan.blockers.append({"code": exc.code, "message": str(exc)})
    except (UnicodeError, yaml.YAMLError, ValueError, TypeError, OverflowError, RecursionError):
        plan.blockers.append({"code": "INVALID_FORMAT", "message": "Check annotation and class file formats."})
    except OSError as exc:
        raise ExportConflict() from exc
    return plan


COLUMNS = ("schema_version", "export_version", "snapshot_id", "record_id", "source_key", "filename",
           "split", "unit", "obj_index", "bbox", "original_label", "decision", "suggested_label",
           "resolved_label", "action", "output_label", "model_id", "k", "updated_at", "record_revision",
           "ranking_source", "ranking_id", "label_quality", "suggested_score", "algorithm_version")


def csv_cell(value):
    if isinstance(value, list):
        return json.dumps(value, separators=(",", ":"))
    if isinstance(value, str) and (value.lstrip().startswith(("=", "+", "-", "@"))
                                   or value.startswith(("\t", "\r", "\n"))):
        return "'" + value
    return value


def write_report(plan, fmt, stream):
    output = io.TextIOWrapper(stream, encoding="utf-8", newline="")
    try:
        if fmt == "json":
            json.dump(dict(schema_version=SCHEMA, export_version=plan.version, snapshot_id=plan.snapshot_id,
                           counts=plan.counts, rows=plan.rows), output, ensure_ascii=False, allow_nan=False)
        else:
            writer = csv.writer(output)
            writer.writerow(COLUMNS)
            for row in plan.rows:
                writer.writerow(csv_cell(row[key]) for key in COLUMNS)
    finally:
        output.detach()


class InvalidDataset(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def validate_names(names):
    seen = set()
    for name in names:
        key = unicodedata.normalize("NFC", name).casefold()
        if (key in seen or re.search(r"[\x00-\x1f:\\]", name)
                or any(part in ("", ".", "..") for part in name.split("/"))):
            raise InvalidDataset("UNSAFE_PATH", "Unsafe or colliding archive names.")
        seen.add(key)


def verified_bytes(root, relative, hashes):
    path = root / relative
    try:
        if path.resolve(strict=True) != path or not path.is_relative_to(root):
            raise ExportConflict()
        content = path.read_bytes()
    except (RuntimeError, OSError) as exc:
        raise ExportConflict() from exc
    if hashlib.sha256(content).hexdigest() != hashes[relative]:
        raise ExportConflict()
    return content


def read_classes(plan, names, files, splits):
    mismatch = InvalidDataset("CLASS_MAPPING", "Class names and IDs must agree across all class files.")
    if not names or len(names) != len(set(names)) or any(
        not n.strip() or re.search(r"[/\\\r\n]", n) for n in names
    ):
        raise mismatch
    root = plan.roots[0]
    if "classes.txt" in files:
        content = verified_bytes(root, "classes.txt", files)
        if [line.strip() for line in content.decode("utf-8-sig").splitlines() if line.strip()] != names:
            raise mismatch
        plan.sidecars["classes.txt"] = content
    else:
        plan.sidecars["classes.txt"] = ("\n".join(names) + "\n").encode()
        plan.adjustments.append("generated classes.txt")
    config = {split: f"images/{split}" for split in sorted(splits)}
    if "data.yaml" in files:
        content = verified_bytes(root, "data.yaml", files)
        text = content.decode("utf-8-sig")
        parsed = yaml.safe_load(text)
        if not isinstance(parsed, dict):
            raise mismatch
        labels = parsed.get("names", names)
        if isinstance(labels, dict):
            if len(labels) != len(names) or any(str(k) != str(int(k)) for k in labels):
                raise mismatch
            labels = [labels.get(i, labels.get(str(i))) for i in range(len(names))]
        if labels != names or parsed.get("nc", len(names)) != len(names):
            raise mismatch
        if (set(parsed) <= set(config) | {"names", "nc", "path"} and "names" in parsed
                and parsed.get("path", ".") in (".", "./", "")
                and all(parsed.get(k) in (v, "./" + v, v + "/") for k, v in config.items())
                and not re.search(r"(?:^|[\s#])(?:/|[A-Za-z]:|https?://|download\b)", text)):
            plan.sidecars["data.yaml"] = content
            return
    plan.sidecars["data.yaml"] = yaml.safe_dump({**config, "names": names}, allow_unicode=True,
                                               sort_keys=False).encode()
    plan.adjustments.append("rewrote data.yaml" if "data.yaml" in files else "generated data.yaml")


def parse_boxes(lines, names):
    boxes = []
    for number, line in enumerate(lines):
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 5 or not fields[0].isdigit():
            raise InvalidDataset("DETECTION_ONLY", "Only five-column YOLO detection rows are supported.")
        cid = int(fields[0])
        coords = list(map(float, fields[1:]))
        if cid >= len(names) or not all(0 <= v <= 1 for v in coords) or min(coords[2:]) <= 0:
            raise InvalidDataset("INVALID_BOX", "Check class IDs and normalized box coordinates.")
        boxes.append((number, cid, coords))
    return boxes


@dataclass
class Pair:
    image: str
    label: str
    sha: str
    lines: list[bytes]
    boxes: list
    edits: list


def validate_dataset(plan, run, ids):
    inventory = run.get("_cleanlab_inventory")
    if run["mode"] != "detector" or not inventory:
        raise InvalidDataset("YOLO_ONLY", "Select a YOLO detection dataset for ZIP export.")
    if len(plan.roots) != 1:
        raise InvalidDataset("MULTIPLE_ROOTS", "Analyze one YOLO dataset root at a time.")
    root = plan.roots[0]
    files = inventory["files"][0]
    validate_names(files)
    if inventory["unreadable"] or any(len(v) != 64 for v in files.values()):
        raise InvalidDataset("UNSAFE_SOURCE", "Remove links and repair unreadable files before analysis.")
    if any(Path(f).suffix.lower() in {".json", ".xml", ".ndjson", ".jsonl"} for f in files):
        raise InvalidDataset("MIXED_FORMAT", "Only YOLO TXT annotations are supported.")
    by_path = defaultdict(list)
    for row in plan.rows:
        index = ids[row["record_id"]]
        by_path[run["image_paths"][index]].append((row, run["records"][index]))
    names = run["class_names"]
    splits = {source["split"] for source in inventory["images"]}
    if not splits <= {"train", "val", "test"}:
        raise InvalidDataset("LAYOUT", "Use images/train, images/val or images/test with matching labels.")
    read_classes(plan, names, files, splits)
    seen = set()
    total_boxes = removed_boxes = 0
    mismatch = InvalidDataset("LABEL_MISMATCH", "Run labels or boxes differ from disk. Check label overrides.")
    for source in inventory["images"]:
        path, split = source["path"], source["split"]
        image = path.relative_to(root).as_posix()
        if not image.startswith(f"images/{split}/") or image not in files:
            raise InvalidDataset("LAYOUT", "Use matching images and labels split folders.")
        label = Path("labels", *Path(image).parts[1:]).with_suffix(".txt").as_posix()
        if image in seen or label in seen:
            raise InvalidDataset("AMBIGUOUS_PAIR", "Each image needs an exclusive annotation file.")
        if label not in files or source["label_path"] != root / label:
            raise InvalidDataset("MISSING_LABEL", "Provide a matching TXT, including empty TXT for negatives.")
        seen.update((image, label))
        lines = verified_bytes(root, label, files).splitlines(keepends=True)
        boxes = parse_boxes(lines, names)
        total_boxes += len(boxes)
        entries = by_path.pop(path, [])
        if len(entries) != (len(boxes) if run["unit"] == "object" else 1):
            raise mismatch
        edits = []
        for row, record in entries:
            obj = row["obj_index"]
            if row["split"] != split:
                raise mismatch
            if run["unit"] == "object":
                if not isinstance(obj, int) or not 0 <= obj < len(boxes):
                    raise mismatch
                _, cid, bbox = boxes[obj]
                if (row["bbox"] != bbox or record["class_id"] != cid or row["original_label"] != names[cid]):
                    raise mismatch
            elif row["original_label"] != source["label"]:
                raise mismatch
            if row["action"] == "keep":
                continue
            if row["action"] == "exclude_image":
                removed_boxes += len(boxes)
                edits.append((row, None, None))
                continue
            if obj is None:
                if len(boxes) != 1 or row["original_label"] != names[boxes[0][1]]:
                    raise InvalidDataset("OBJECT_REQUIRED", "Use object review to relabel a multi-box image.")
                obj = 0
            new_id = None
            if row["action"] == "relabel":
                if row["output_label"] not in names:
                    raise InvalidDataset("CLASS_MAPPING", "The chosen label has no unique class ID.")
                new_id = names.index(row["output_label"])
            else:
                removed_boxes += 1
            edits.append((row, obj, new_id))
        plan.pairs.append(Pair(image, label, files[image], lines, boxes, edits))
    if by_path or set(files) - seen - {"classes.txt", "data.yaml"}:
        raise InvalidDataset("UNPAIRED_SOURCE", "There are unpaired images or annotation files.")
    plan.counts.update(images_before=len(plan.pairs), images_after=len(plan.pairs) - plan.counts["exclude_image"],
                       boxes_before=total_boxes, boxes_after=total_boxes - removed_boxes)


def rewrite(pair: Pair) -> bytes | None:
    """Apply edits by original physical line, preserving whitespace and coordinate bytes."""
    lines = pair.lines.copy()
    remaining = len(pair.boxes)
    for row, obj, new_id in pair.edits:
        if row["action"] == "exclude_image":
            return None
        line_number = pair.boxes[obj][0]
        if new_id is None:
            lines[line_number] = b""
            remaining -= 1
        else:
            lines[line_number] = re.sub(rb"\d+", str(new_id).encode(), lines[line_number], count=1)
    return b"" if pair.boxes and not remaining else b"".join(lines)


def copy_image(archive, root, pair):
    path = root / pair.image
    if path.resolve(strict=True) != path or not path.is_relative_to(root):
        raise ExportConflict()
    sha = hashlib.sha256()
    with path.open("rb") as source, archive.open(pair.image, "w", force_zip64=True) as dest:
        while chunk := source.read(1024 * 1024):
            sha.update(chunk)
            dest.write(chunk)
    if sha.hexdigest() != pair.sha:
        raise ExportConflict()


def write_archive(plan, stream):
    files, changes = {}, []
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        def put(name, content):
            archive.writestr(name, content)
            files[name] = hashlib.sha256(content).hexdigest()

        for name, content in plan.sidecars.items():
            put(name, content)
        for pair in plan.pairs:
            for row, obj, new_id in pair.edits:
                changes.append(dict(record_id=row["record_id"], record_revision=row["record_revision"],
                    image=pair.image, annotation=pair.label, obj_index=obj, action=row["action"],
                    old_id=pair.boxes[obj][1] if obj is not None else None, new_id=new_id))
            content = rewrite(pair)
            if content is not None:
                copy_image(archive, plan.roots[0], pair)
                files[pair.image] = pair.sha
                put(pair.label, content)
        manifest = dict(schema_version=SCHEMA, snapshot_id=plan.snapshot_id, export_version=plan.version,
                        generated_at=datetime.now(timezone.utc).isoformat(), counts=plan.counts,
                        changes=changes, sidecar_adjustments=plan.adjustments, files=files)
        archive.writestr("cleanlab-manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    with zipfile.ZipFile(stream, "r") as check:
        if check.testzip() is not None:
            raise OSError("Incomplete archive")
    stream.seek(0, os.SEEK_END)
