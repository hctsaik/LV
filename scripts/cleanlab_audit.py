"""Image-level checks. A detection without an annotation is a lead, never a correction."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from cleanlab_export import digest, inventory_files
from cleanlab_review_store import sha256_file
from gt_pred_diff import iou_cxcywh, match_boxes, pred_label_path_for
from interaction import find_duplicate_pairs_phash
from manifest import compute_phash


@dataclass
class Source:
    path: Path
    split: str
    sha: str
    label: Path | None
    label_sha: str | None
    boxes: list
    prediction: Path | None = None
    prediction_sha: str | None = None
    predictions: list | None = None

    def current(self):
        for path, expected in (
            (self.path, self.sha),
            (self.label, self.label_sha),
            (self.prediction, self.prediction_sha),
        ):
            if path is None:
                continue
            if (
                path.is_symlink()
                or path.resolve() != path
                or (sha256_file(path) if path.exists() else None) != expected
            ):
                return False
        return True


def read_boxes(path, names, prediction=False):
    """Refuse malformed files, especially missing scores and unknown class IDs."""
    if path is None:
        return [], None
    if path.is_symlink() or path.resolve() != path:
        raise ValueError("標註或預測路徑含連結。")
    if not path.exists():
        return [], None
    if not path.is_file() or path.stat().st_size > 8_000_000:
        raise ValueError("請確認標註與預測檔大小及格式。")
    boxes = []
    content = path.read_bytes()
    for line in content.decode("utf-8-sig").splitlines():
        fields = line.split()
        if not fields:
            continue
        if len(fields) != (6 if prediction else 5) or not fields[0].isdigit():
            raise ValueError("請使用五欄 YOLO 真值和含信心值的六欄預測。")
        cid = int(fields[0])
        coords = tuple(map(float, fields[1:]))
        if cid >= len(names) or not all(0 <= x <= 1 for x in coords) or min(coords[2:4]) <= 0:
            raise ValueError("類別、座標或信心值不符合 YOLO 格式。")
        boxes.append((cid, *coords))
    return boxes, hashlib.sha256(content).hexdigest()


def geometry(gt, predictions, confidence):
    """One-to-one, same-class matches. Suppress duplicate predictions and class conflicts."""
    for i, box in enumerate(gt):
        for j in range(i):
            overlap = iou_cxcywh(box[1:], gt[j][1:])
            if box[0] == gt[j][0] and overlap >= 0.9:
                yield dict(kind="duplicate_box", target=i, reference=j, iou=overlap)
    preds = []
    for p in sorted(predictions, key=lambda b: -b[5]):
        if p[5] >= confidence and not any(iou_cxcywh(p[1:], q[1:]) >= 0.9 for q in preds):
            preds.append(p)
    matches = match_boxes(gt, preds, 0.1)
    for j in matches["fp"]:
        p = preds[j]
        if all(iou_cxcywh(p[1:], box[1:]) < 0.1 for box in gt):
            yield dict(kind="missing", prediction=list(p))
    for i, j, overlap in matches["tp"]:
        p, box = preds[j], gt[i]
        ratio = box[3] * box[4] / (p[3] * p[4])
        kind = (
            "large"
            if ratio >= 1.8
            else "small"
            if ratio <= 1 / 1.8
            else "shift"
            if overlap < 0.65
            else None
        )
        if kind:
            yield dict(kind=kind, prediction=list(p), target=i, iou=overlap)


def scan(run, root, confidence, distance):
    inventory = run["_cleanlab_inventory"]
    detector = run["mode"] == "detector"
    if inventory["unreadable"] or inventory["files"] != [
        inventory_files(folder, detector) for folder in inventory["roots"]
    ]:
        raise ValueError("資料來源已變更或含無法讀取的影像，請重新分析。")
    names = run.get("class_names") or []
    if detector and (not names or any(not name.strip() for name in names) or len(set(names)) != len(names)):
        raise ValueError("請載入完整且不重複的類別表。")
    sources, issues, fingerprints = [], [], []
    counts = Counter()
    rows = inventory["images"]
    stems = Counter(Path(row["path"]).stem.casefold() for row in rows)
    for i, row in enumerate(rows):
        image = Path(row["path"])
        label = Path(row["label_path"]) if detector and row.get("label_path") else None
        if detector and label is None:
            from interaction import yolo_label_path_for

            label = yolo_label_path_for(image)
            if label.exists():
                raise ValueError("發現不在分析清單內的標註，請重新分析。")
        if detector and label.suffix.lower() != ".txt":
            raise ValueError("物件框檢查支援 YOLO 偵測標註。")
        if detector and (not label.exists() or not label.stat().st_size):
            from label_formats import annotation_boxes_for_image

            if annotation_boxes_for_image(image):
                raise ValueError("請使用 YOLO TXT 來源，避免其他格式的標註被當成空圖。")
        boxes, label_sha = read_boxes(label, names)
        if detector and not label_sha:
            counts["no_label_file"] += 1
        prediction = None
        if root:
            relative = next(
                (
                    image.relative_to(folder)
                    for folder in inventory["roots"]
                    if image.is_relative_to(folder)
                ),
                None,
            )
            nested = None
            if relative and relative.parts[0] == "images":
                nested = (root / "labels" / Path(*relative.parts[1:])).with_suffix(".txt")
            if nested and nested.is_file() and len(inventory["roots"]) == 1:
                prediction = nested
            elif stems[image.stem.casefold()] == 1:
                prediction = pred_label_path_for(image, root)
            else:
                counts["ambiguous"] += 1
            if prediction and not prediction.resolve().is_relative_to(root):
                raise ValueError("預測檔超出授權範圍。")
        pred, pred_sha = read_boxes(prediction, names, True)
        if root and not pred_sha:
            counts["missing_file"] += 1
        counts["low_confidence"] += sum(p[5] < confidence for p in pred)
        sha = sha256_file(image)
        sources.append(Source(image, row["split"], sha, label, label_sha, boxes, prediction, pred_sha, pred))
        fingerprints.append(compute_phash(image))
        for item in geometry(boxes, pred, confidence):
            issues.append(dict(image=i, **item))
    splits = [s.split for s in sources]
    # Reserve capacity for leakage even when duplicates within one split dominate.
    pairs = set()
    for cross in (False, True):
        found = find_duplicate_pairs_phash(fingerprints, distance, splits, cross, max_pairs=501)
        if len(found) > 500:
            counts["truncated"] = 1
        pairs.update(found[:500])
    for i, j, d in sorted(pairs, key=lambda p: (p[2], p[0], p[1])):
        issues.append(
            dict(
                image=i,
                peer=j,
                kind="exact" if sources[i].sha == sources[j].sha else "near",
                distance=d,
                leakage=splits[i] != splits[j],
            )
        )
    from cleanlab_model_assisted import declared_overlap
    shared_paths = declared_overlap(run)
    if shared_paths:
        counts["overlapping_paths"] = len(shared_paths)
    counts["unreadable_hashes"] = fingerprints.count(None)
    counts["images"] = len(rows)
    counts["leakage"] = sum(bool(r.get("leakage")) for r in issues)
    counts.update(r["kind"] for r in issues)
    for issue in issues:
        src = sources[issue["image"]]
        peer = sources[issue["peer"]] if "peer" in issue else None
        binding = [str(peer.path), peer.sha, peer.label_sha] if peer else src.prediction_sha
        issue["id"] = digest([str(src.path), src.sha, src.label_sha, binding, issue, names])
    return sources, issues, counts


def metrics(run, identity, saved, rankings):
    ids = {index: rid for rid, index in identity["record_ids"].items()}
    by_class = defaultdict(Counter)
    totals = Counter()
    for i, row in enumerate(run["records"]):
        choice = saved.get(ids[i], {}).get("decision")
        for group in (totals, by_class[row["label"]]):
            group["total"] += 1
            if choice in ("accept_suggestion", "relabel", "keep_original"):
                group["judged"] += 1
                group["changed"] += int(choice != "keep_original")
            else:
                group[choice or "pending"] += 1
    comparison = []
    for model, method, candidates in rankings:
        result = Counter()
        for candidate in candidates[:50]:
            decision = saved.get(ids[candidate["index"]], {})
            if decision.get("decision") in ("accept_suggestion", "relabel", "keep_original"):
                result["judged"] += 1
                result["changed"] += int(decision["decision"] != "keep_original")
                result["correct"] += int(decision["resolved_label"] == candidate["suggested"])
        comparison.append(dict(model=model, method=method, top=min(50, len(candidates)), **result))
    return dict(
        totals=totals,
        classes=[dict(label=k, **v) for k, v in sorted(by_class.items())],
        rankings=comparison,
    )


def dispositions(snapshot, issue_id=None, decision=None, expected=None):
    """Persist triage separately from class decisions. Nothing here edits a dataset."""
    import sqlite3
    from contextlib import closing

    from cleanlab_review_store import cleanlab_database_path

    database = cleanlab_database_path().with_name("cleanlab_audit.sqlite3")
    database.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database)) as connection, connection:
        connection.execute("""CREATE TABLE IF NOT EXISTS dispositions(
            snapshot TEXT, issue TEXT, decision TEXT NOT NULL, revision INTEGER NOT NULL,
            PRIMARY KEY(snapshot, issue))""")
        if issue_id:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT revision FROM dispositions WHERE snapshot=? AND issue=?", (snapshot, issue_id)
            ).fetchone()
            if (row[0] if row else 0) != expected:
                raise ValueError("請重新檢查以取得最新決定。")
            connection.execute(
                "INSERT OR REPLACE INTO dispositions VALUES(?,?,?,?)",
                (snapshot, issue_id, decision, expected + 1),
            )
            return {"decision": decision, "revision": expected + 1}
        return {
            key: {"decision": choice, "revision": revision}
            for key, choice, revision in connection.execute(
                "SELECT issue, decision, revision FROM dispositions WHERE snapshot=?", (snapshot,)
            )
        }
