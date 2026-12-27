"""Convert Viewer v1 accepted rectangles to a previewable LV review file.

Usage: python scripts/cleanlab_viewer_import.py accepted.zip detections.json s1.json review.json
Add --evidence selection.json to include cancelled, unlabelled Annotation attempts.
The caller retains the original ZIP as evidence. No image, grant or private note is copied.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

from cleanlab_export import digest
from cleanlab_selection import Batch


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _unique(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, "Duplicate identifier or JSON key")
        result[key] = value
    return result


def _read(data):
    return json.loads(data, object_pairs_hook=_unique)


def _numbers(values, size):
    _require(
        isinstance(values, list)
        and len(values) == size
        and all(type(v) in (float, int) and math.isfinite(v) for v in values),
        "Invalid coordinates or score",
    )
    return values


def _box(label, coords, item, classes):
    x, y, right, bottom = _numbers(coords, 4)
    _require(
        label in classes
        and 0 <= x < right <= item["width"]
        and 0 <= y < bottom <= item["height"],
        "Unknown class or invalid source rectangle",
    )
    return dict(class_id=classes.index(label), xyxy=coords)


def _normalized(shape, item, classes):
    _require(not shape.get("segmentation"), "Only rectangles are supported")
    x, y, w, h = _numbers(shape["bbox"], 4)
    width, height = item["width"], item["height"]
    return _box(
        shape["cls"],
        [x * width, y * height, (x + w) * width, (y + h) * height],
        item,
        classes,
    )


def _same(a, b):
    return a["class_id"] == b["class_id"] and all(
        abs(x - y) < 1e-5 for x, y in zip(a["xyxy"], b["xyxy"], strict=True)
    )


def _verify_revision(selection):
    _require(
        selection["format"] == "lv.selection.v1"
        and selection["number"] == 1
        and selection["coordinates"] == "original-pixel-xyxy-half-open"
        and selection["parent"] is None,
        "Expected original LV S1 selection",
    )
    content = {k: v for k, v in selection.items() if k not in ("revision", "batches")}
    if digest(content) != selection["revision"]:
        # A browser JSON download serializes 120.0 as 120. Reconstruct the
        # original LV floating point pixels before checking the fingerprint.
        content = json.loads(json.dumps(content))
        for item in content["items"]:
            for obj in item["objects"]:
                obj["xyxy"] = [
                    v if v == edge else float(v)
                    for v, edge in zip(
                        obj["xyxy"], [0, 0, item["width"], item["height"]], strict=True
                    )
                ]
        _require(digest(content) == selection["revision"], "LV revision mismatch")


def _predictions(task, original, item, classes):
    run = task["run"]
    _require(
        re.fullmatch("[0-9a-f]{64}", run["inference"]["model_sha256"]),
        "Invalid model fingerprint",
    )
    if original is not None:
        _require(
            original.get("status", "succeeded") == "succeeded"
            and original["source_sha256"] == item["sha256"]
            and (original["width"], original["height"])
            == (item["width"], item["height"])
            and run["detectionRunId"] == original["detection_run_id"]
            and run["sourceVersion"] == original["source_version"] == "S1"
            and run["inference"] == original["inference"],
            "Detection source, settings or revision mismatch",
        )
        rows = original["detections"]
    else:
        # Live Viewer evidence already carries the unfiltered predictions and
        # their source pixel ROI. No independent prediction file was supplied.
        rows = [
            {k: b[k] for k in ("label", "xyxy", "score")}
            for b in run["originalDetections"]
        ]
    predictions = []
    _require(
        isinstance(rows, list) and isinstance(run["originalDetections"], list),
        "Missing detection result",
    )
    for row, saved in zip(rows, run["originalDetections"], strict=True):
        box = _box(row["label"], row["xyxy"], item, classes)
        x, y, right, bottom = box["xyxy"]
        roi = [math.floor(x), math.floor(y), math.ceil(right), math.ceil(bottom)]
        _require(saved == dict(row, roi=roi), "Original detection changed")
        _numbers([row["score"]], 1)
        predictions.append(dict(box, score=row["score"]))
    return predictions


def _convert_item(z, task, original, item, classes):
    name, tid = task["sourceName"], task["taskId"]
    path = PurePosixPath(name)
    _require(
        name == str(path)
        and not path.is_absolute()
        and ".." not in path.parts
        and not any(c in name for c in ("\\", ":", "\x00"))
        and re.fullmatch("[a-f0-9]{32}", tid),
        "Invalid Viewer path or task ID",
    )
    _require(
        task["sourceSha256"] == item["sha256"]
        and task["source"] == "dataset"
        and (task["sourceWidth"], task["sourceHeight"])
        == (item["width"], item["height"])
        and item["orientation"] == 1
        and item["source_split"] == item["split"] == "train"
        and item["item_id"] == digest([item["relative"], item["sha256"]]),
        "Source mismatch or item is not eligible for training",
    )
    base, slot = task["base"], task["slot"]
    _require(
        len(base) == len(item["objects"])
        and (
            (not base and slot is None and item["route"] == "unlabelled")
            or (
                base
                and type(slot) is int
                and 0 <= slot < len(base)
                and item["route"] == "revise"
            )
        ),
        "Missing or invalid original object",
    )
    if task["status"] == "cancelled" and z is not None and base:
        raise ValueError("Archive cancellation requires an unlabelled item")
    if task["status"] == "cancelled" and not base:
        # A cancellation records a transport event only. It cannot supply a
        # candidate, a human approval, or an empty background label.
        attempts = task["attempts"]
        _require(
            base == []
            and task["sourceVersion"] is None
            and task["decisions"] == []
            and task.get("result") is None
            and task.get("derivedVersion") is None
            and attempts
            and attempts[0]["transferId"] == tid
            and all(
                a["status"] == "cancelled"
                and a["destination"] == "annotation"
                and a["portable"] is False
                and a.get("result") is None
                and re.fullmatch("[a-f0-9]{32}", a["transferId"])
                and 0 < a["width"] <= item["width"]
                and 0 < a["height"] <= item["height"]
                and type(a["started"]) is int
                and type(a["finished"]) is int
                and 0 < a["started"] <= a["finished"]
                for a in attempts
            ),
            "Invalid cancellation history",
        )
        last = attempts[-1]
        return dict(
            item_id=item["item_id"],
            sha256=item["sha256"],
            target_id=None,
            attempt_id=last["transferId"],
            status="cancelled",
            box=None,
            reviewer="viewer-event",
            decided_at=datetime.fromtimestamp(
                last["finished"] / 1000, tz=timezone.utc
            ).isoformat(),
            reason=f"Viewer cancelled task {tid} · transfers "
            + ", ".join(a["transferId"] for a in attempts),
            predictions=_predictions(task, original, item, classes),
        )
    # Viewer slots belong to the Viewer annotation, not to LV's row order.
    objects = list(item["objects"])
    target = None
    expected = []
    for index, source in enumerate(base):
        box = _normalized(source, item, classes)
        matches = [obj for obj in objects if _same(box, obj)]
        _require(len(matches) == 1, "Ambiguous or changed baseline object")
        objects.remove(matches[0])
        if index == slot:
            target = matches[0]["object_id"]
        else:
            expected.append(box)
    if z is None and task["status"] == "cancelled":
        last = task["attempts"][-1]
        _require(
            last["status"] == "cancelled"
            and last.get("portable") is False
            and not last.get("result")
            and not task.get("derivedVersion")
            and not any(d["status"] == "accepted" for d in task["decisions"])
            and re.fullmatch("[a-f0-9]{32}", last["transferId"]),
            "Invalid cancellation history",
        )
        return dict(
            item_id=item["item_id"],
            sha256=item["sha256"],
            target_id=target,
            attempt_id=last["transferId"],
            status="cancelled",
            box=None,
            reviewer="viewer-event",
            reason=f"Viewer cancelled task {tid}",
            predictions=_predictions(task, original, item, classes),
        )
    if z is None and task["status"] == "queued":
        _require(
            not task.get("derivedVersion")
            and not any(d["status"] == "accepted" for d in task["decisions"]),
            "Invalid queued task",
        )
        # The first real transfer may reuse taskId. Do not consume its ID.
        return dict(
            item_id=item["item_id"],
            sha256=item["sha256"],
            target_id=target,
            attempt_id="queued-" + digest([tid, task["attempts"]]),
            status="pending",
            box=None,
            reviewer="viewer-event",
            reason=f"Viewer queued task {tid}",
            predictions=_predictions(task, original, item, classes),
        )
    _require(
        len(task["result"]) == 1, "Exactly one accepted rectangle per task is required"
    )
    revised = _normalized(task["result"][0], item, classes)
    expected.append(revised)
    attempt, decision = task["attempts"][-1], task["decisions"][-1]
    transfers = [a["transferId"] for a in task["attempts"]]
    # A missing annotation has no per-image label revision in Viewer.
    previous = task["sourceVersion"] or task.get("labelSetId") or task["sourceSha256"]
    _require(
        all(re.fullmatch("[a-f0-9]{32}", t) for t in transfers)
        and len(set(transfers)) == len(transfers)
        and attempt["status"] == "returned"
        and decision["status"] == task["status"]
        and attempt["transferId"] == decision["transferId"]
        and attempt["result"] == task["result"]
        and decision["previousVersion"] == previous
        and decision["derivedVersion"] == task.get("derivedVersion")
        and (
            (task["status"] == "accepted" and task.get("derivedVersion"))
            or (
                z is None
                and task["status"] == "rejected"
                and not task.get("derivedVersion")
            )
        ),
        "Invalid acceptance history",
    )
    if z is not None:
        _verify_documents(
            z, task, name, path, tid, item, classes, base, slot, attempt, expected
        )
    return dict(
        item_id=item["item_id"],
        sha256=item["sha256"],
        target_id=target,
        attempt_id=attempt["transferId"],
        status=task["status"],
        box=revised if task["status"] == "accepted" else None,
        reviewer=decision["reviewer"],
        decided_at=datetime.fromtimestamp(
            decision["at"] / 1000, tz=timezone.utc
        ).isoformat(),
        reason=f"Viewer {task['status']} task {tid} · transfers "
        + ", ".join(transfers),
        predictions=_predictions(task, original, item, classes),
    )


def _verify_documents(
    z, task, name, path, tid, item, classes, base, slot, attempt, expected
):
    filepath = "results/" + str(path.with_suffix(".json"))
    side = _read(z.read(f"results/{tid}-handoff.json"))
    _require(
        side["kind"] == "cv_image_viewer_returned_annotation"
        and side["schema_version"] == 1
        and side["task_id"] == tid
        and side["destination"] == attempt["destination"] == "annotation"
        and side["source_image"] == name
        and side["source_sha256"] == item["sha256"]
        and side["annotation_file"] == filepath
        and side["original_index"] == slot
        and side["original"] == (base[slot] if base else None)
        and side["revised"] == task["result"],
        "Viewer handoff mismatch",
    )
    doc = _read(z.read(filepath))
    _require(
        doc["flags"]["cv_viewer_task_ids"] == [tid]
        and doc["imagePath"] == path.name
        and (doc["imageWidth"], doc["imageHeight"]) == (item["width"], item["height"])
        and len(doc["shapes"]) == len(expected),
        "LabelMe source or object count mismatch",
    )
    for shape in doc["shapes"]:
        _require(
            shape["shape_type"] == "rectangle" and len(shape["points"]) == 2,
            "Expected a LabelMe rectangle",
        )
        xyxy = [v for point in shape["points"] for v in _numbers(point, 2)]
        box = _box(shape["label"], xyxy, item, classes)
        match = next((b for b in expected if _same(b, box)), None)
        _require(match is not None, "Changed or unrelated LabelMe object")
        expected.remove(match)


def _verify_header(manifest):
    _require(
        manifest["kind"] == "cv_image_viewer_selection_evidence"
        and manifest["version"] == 1
        and manifest["coordinates"]["bbox"] == "normalized_xywh"
        and manifest["coordinates"]["xyxy"] == "source_pixels_half_open",
        "Unsupported Viewer evidence format",
    )


def _batch_id(tasks):
    ids = sorted(t["taskId"] for t in tasks.values())
    transfers = [a["transferId"] for t in tasks.values() for a in t["attempts"]]
    _require(
        len(set(ids)) == len(ids)
        and 1 <= len(ids) <= 500
        and len(set(transfers)) == len(transfers)
        and len({t["datasetKey"] for t in tasks.values()}) == 1,
        "Duplicate tasks, mixed datasets or empty batch",
    )
    return "viewer-" + digest(ids)


def live_tasks(evidence):
    """Bind the task set to source identities, independent of Viewer display order."""
    _verify_header(evidence)
    tasks = _unique((t["taskId"], t) for t in evidence["items"])
    task_id = _batch_id(tasks)
    frozen = (
        "datasetKey",
        "taskId",
        "sourceName",
        "sourceSha256",
        "sourceWidth",
        "sourceHeight",
        "source",
        "sourceVersion",
        "labelSetId",
        "slot",
        "base",
        "run",
    )
    identities = {}
    for t in tasks.values():
        run = t["run"]
        settings = run["inference"]
        _require(
            t["datasetKey"]
            and t["labelSetId"]
            and run["detectionRunId"]
            and settings["model_id"]
            and run.get("status", "succeeded") == "succeeded"
            and all(
                0 <= v <= 1
                for v in _numbers([settings["confidence"], settings["iou"]], 2)
            )
            and t["status"] in ("accepted", "queued", "cancelled", "rejected")
            and all(a["destination"] == "annotation" for a in t["attempts"][-1:]),
            "Invalid Viewer task or detection settings",
        )
        identities[t["taskId"]] = digest({k: t[k] for k in frozen})
    return task_id, tasks, identities


def live_batch(task_id, tasks, selection, original=None):
    """Validate each assignment, then emit one complete native change per image."""
    sources = _unique((r["relative"], r) for r in selection["items"])
    names = selection["classes"]
    first = {r["relative"]: r for r in original["items"]} if original else {}
    counts = Counter(t["sourceName"] for t in tasks.values())
    decisions, images = [], {}
    # Stable order preserves legacy single-object receipts and new addition IDs.
    for task in sorted(tasks.values(), key=lambda t: (t["sourceName"], t["taskId"])):
        name = task["sourceName"]
        path = "images/train/" + name
        item = sources[path]
        version = task["run"]["sourceVersion"]
        reference = item
        if version not in (f"S{selection['number']}", selection["revision"]):
            _require(
                original
                and version in ("S1", original["revision"])
                and original["dataset_id"] == selection["dataset_id"]
                and original["classes"] == names,
                "Viewer run is bound to a different source version",
            )
            reference = first[path]
        decision = _convert_item(None, task, None, reference, names)
        target = decision["target_id"]
        if reference is not item:
            # Editing a different object on a previously reviewed image is safe.
            # The exact target must still exist on the current head, including
            # its original slot, class and coordinates. Never reapply stale boxes.
            _require(
                reference["item_id"] == item["item_id"]
                and (
                    (target is None and item["route"] == "unlabelled")
                    or (
                        target is not None
                        and item["route"] == "revise"
                        and any(o["object_id"] == target for o in item["objects"])
                    )
                ),
                "Viewer target was already changed or is no longer eligible",
            )
        if target is None and counts[name] > 1:
            decision["addition_id"] = task["taskId"]
        decisions.append(decision)
        if decision["status"] != "accepted":
            continue
        if path not in images:
            before = [
                dict(label=names[obj["class_id"]], xyxy=obj["xyxy"])
                for obj in item["objects"]
            ]
            images[path] = dict(
                relative=path,
                sha256=item["sha256"],
                width=item["width"],
                height=item["height"],
                before=before,
                after=before.copy(),
            )
        after = images[path]["after"]
        box = decision["box"]
        change = dict(label=names[box["class_id"]], xyxy=box["xyxy"])
        if target is None:
            after.append(change)
        else:
            index = next(
                i for i, obj in enumerate(item["objects"]) if obj["object_id"] == target
            )
            after[index] = change
    batch = Batch(
        format="lv.review.v1",
        dataset_id=selection["dataset_id"],
        revision=selection["revision"],
        task_id=task_id,
        items=decisions,
    )
    return batch, list(images.values())


def _merge_evidence(manifest, accepted, evidence):
    if evidence is None:
        return accepted
    full = _read(evidence.read_bytes())
    _require(
        all(full[k] == manifest[k] for k in ("kind", "version", "coordinates")),
        "Incompatible Viewer evidence",
    )
    tasks = _unique((t["sourceName"], t) for t in full["items"])
    confirmed = {name: t for name, t in tasks.items() if t["status"] == "accepted"}
    _require(
        digest(confirmed) == digest(accepted)
        and all(t["status"] in ("accepted", "cancelled") for t in tasks.values())
        and len({t["labelSetId"] for t in tasks.values()}) == 1,
        "Viewer evidence differs from the accepted ZIP",
    )
    return tasks


def convert(
    archive: Path, detections: Path, selection: dict, *, evidence: Path | None = None
) -> dict:
    """Verify and convert a Viewer export without extracting the archive or applying edits."""
    try:
        _verify_revision(selection)
        originals = _unique((r["image"], r) for r in _read(detections.read_bytes()))
        sources = _unique((r["relative"], r) for r in selection["items"])
        classes = selection["classes"]
        _require(
            classes and len(set(classes)) == len(classes), "Invalid LV class table"
        )
        with ZipFile(archive) as z:
            _require(
                len(set(z.namelist())) == len(z.namelist())
                and sum(i.file_size for i in z.infolist()) <= 64 * 1024**2,
                "Duplicate or oversized ZIP contents",
            )
            manifest = _read(z.read("selection.json"))
            _verify_header(manifest)
            accepted = _unique((t["sourceName"], t) for t in manifest["items"])
            _require(
                accepted and all(t["status"] == "accepted" for t in accepted.values()),
                "Expected an accepted Viewer ZIP",
            )
            tasks = _merge_evidence(manifest, accepted, evidence)
            task_id = _batch_id(tasks)
            documents = {
                "results/" + str(PurePosixPath(n).with_suffix(".json"))
                for n in accepted
            }
            documents.update(
                f"results/{t['taskId']}-handoff.json" for t in accepted.values()
            )
            _require(
                documents
                == {
                    n
                    for n in z.namelist()
                    if n.endswith(".json") and n != "selection.json"
                },
                "Missing or unreferenced Viewer documents",
            )
            items = [
                _convert_item(
                    z,
                    tasks[name],
                    originals[name],
                    sources["images/train/" + name],
                    classes,
                )
                for name in sorted(tasks)
            ]
        data = dict(
            format="lv.review.v1",
            dataset_id=selection["dataset_id"],
            revision=selection["revision"],
            task_id=task_id,
            items=items,
        )
        Batch.model_validate(data)
        return data
    except (
        KeyError,
        IndexError,
        TypeError,
        OverflowError,
        BadZipFile,
        AttributeError,
    ) as exc:
        raise ValueError("Malformed or incomplete Viewer/LV evidence") from exc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("archive", "detections", "selection", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument(
        "--evidence", type=Path, help="Matching complete Viewer selection evidence"
    )
    args = parser.parse_args()
    try:
        review = convert(
            args.archive,
            args.detections,
            _read(args.selection.read_bytes()),
            evidence=args.evidence,
        )
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(review, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
