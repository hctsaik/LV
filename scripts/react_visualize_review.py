"""Run-scoped adapters around the Visualize review engines."""
from __future__ import annotations

from collections import Counter
from html import escape
import hashlib
from io import BytesIO
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
from sklearn.neighbors import NearestNeighbors

import gt_pred_diff
import hybrid_sampler
import signal_strength
from react_visualize import legacy_object_crop_jpeg, legacy_object_crop_name
from safe_io import safe_open_image
from interaction import (
    bbox_to_pixels, diagnose_root_cause, farthest_point_sampling,
    load_scores_csv, neighbor_hit_density, neighbor_label_entropy,
    parse_yolo_boxes, parse_yolo_boxes_conf,
    yolo_label_path_for,
)

SIGNAL_LEVELS = (
    signal_strength.SIGNAL_NONE, signal_strength.SIGNAL_SUSPECT,
    signal_strength.SIGNAL_OBVIOUS, signal_strength.SIGNAL_UNKNOWN,
)
PREDICTION_QUEUES = ("fn", "fp", "confused", "low_conf")


def source_records(run: dict) -> list[dict]:
    return [
        {**record, "path": Path(path)}
        for record, path in zip(run["records"], run["image_paths"])
    ]


class HandoffSourceError(ValueError):
    def __init__(self, *, changed: bool = False):
        super().__init__("The source changed after analysis" if changed else "The source could not be read")
        self.changed = changed


def handoff_media(run: dict, indices: Iterable[int], *, use_crops: bool
                  ) -> Iterator[tuple[int, dict, str, bytes | None]]:
    """Read the original once per adjacent group and bind exported crops to the run's source SHA."""
    hashes = run.get("_source_sha256") or []
    crop_paths = run.get("_object_crop_paths") or []
    pad = float((run.get("object_policy") or {}).get("pad", 0.12))
    current_key = None
    image = None
    digest = ""
    try:
        for index in indices:
            row = run["records"][index]
            source = Path(run["image_paths"][index])
            expected = hashes[index] if index < len(hashes) else None
            if use_crops and crop_paths:
                try:
                    path = Path(crop_paths[index])
                    jpeg = path.read_bytes()
                    digest = hashlib.sha256(jpeg).hexdigest()
                    if path.stem != digest:
                        raise HandoffSourceError(changed=True)
                except (IndexError, OSError, TypeError) as exc:
                    raise HandoffSourceError() from exc
                object_index = row.get("obj_index")
                if object_index is None:
                    raise HandoffSourceError()
                name = legacy_object_crop_name(source, object_index)
                yield index, {**row, "image_path": source, "filename": name}, digest, jpeg
                continue
            key = (source, expected)
            if current_key != key:
                if image is not None:
                    image.close()
                    image = None
                try:
                    if use_crops:
                        content = source.read_bytes()
                        digest = hashlib.sha256(content).hexdigest()
                    else:
                        hasher = hashlib.sha256()
                        with source.open("rb") as stream:
                            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                                hasher.update(chunk)
                        digest = hasher.hexdigest()
                except (OSError, ValueError) as exc:
                    raise HandoffSourceError() from exc
                if expected and digest != expected:
                    raise HandoffSourceError(changed=True)
                if use_crops:
                    if not expected:
                        raise HandoffSourceError()
                    image = safe_open_image(BytesIO(content))
                    del content
                current_key = key
            if not use_crops:
                yield index, {**row, "path": source}, digest, None
                continue
            bbox, object_index = row.get("bbox"), row.get("obj_index")
            if bbox is None or object_index is None:
                raise HandoffSourceError()
            jpeg = legacy_object_crop_jpeg(image, bbox, pad)
            if jpeg is None:
                raise HandoffSourceError()
            name = legacy_object_crop_name(source, object_index)
            yield index, {**row, "image_path": source, "filename": name}, hashlib.sha256(jpeg).hexdigest(), jpeg
    finally:
        if image is not None:
            image.close()


def prepare_handoff_records(run: dict, indices: Iterable[int], directory: Path, *, use_crops: bool
                            ) -> tuple[dict[int, dict], dict[int, str]]:
    records, shas = {}, {}
    for index, record, digest, jpeg in handoff_media(run, indices, use_crops=use_crops):
        if jpeg is not None:
            parent = directory / str(index)
            parent.mkdir()
            path = parent / record["filename"]
            path.write_bytes(jpeg)
            record["path"] = path
        records[index], shas[index] = record, digest
    return records, shas


def sampling(
    records: list[dict], raw: np.ndarray, scores: dict, *, count: int,
    strategy: str, uncertainty: str, seeds: list[int], exclude: set[int],
    prediction_root: Path | None, oversample: int, weak_quota: bool,
) -> dict:
    by_path = {record["path"]: index for index, record in enumerate(records)}
    common = {"seeded": bool(seeds), "strategy": strategy}
    count = min(count, len(records))
    if strategy == "fps":
        return {**common, "indices": farthest_point_sampling(raw, count, seed_indices=seeds or None),
                "excluded": 0, "quota": None, "duplicates": None, "top_k_duplicates": None}
    if uncertainty == "low_conf":
        if prediction_root is None:
            raise ValueError("請先選擇偵測模型的預測資料夾。")
        confs_by_path = {}
        for path in by_path:
            boxes = parse_yolo_boxes_conf(gt_pred_diff.pred_label_path_for(path, prediction_root))
            confs_by_path[path] = 1.0 - max((box[5] for box in boxes if box[5] is not None), default=0.0)
        values = np.asarray([confs_by_path[row["path"]] for row in records])
    else:
        values = np.asarray(scores.get(uncertainty), dtype=float)
        if values.shape != (len(records),) or not np.isfinite(values).all():
            raise ValueError("目前結果沒有此不確定訊號，請選擇其他訊號或重新分析。")
    labels = [row["label"] for row in records]
    counts = Counter(label for label in labels if label)
    quota = None
    if weak_quota and counts:
        quota = {min(counts, key=counts.__getitem__): max(1, count // len(counts))}
    picks = hybrid_sampler.hybrid_select(
        raw, values, count, oversample=oversample, exclude=exclude,
        labels=labels, class_quota=quota, seed_idx=seeds or None,
    )
    top_k = np.argsort(-values, kind="stable")[:count].astype(int).tolist()
    return {**common, "indices": picks, "excluded": len(exclude), "quota": quota,
            "duplicates": hybrid_sampler.near_duplicate_pairs(raw, picks),
            "top_k_duplicates": hybrid_sampler.near_duplicate_pairs(raw, top_k)}


def image_type(record: dict, type_from: str | None) -> str | None:
    if type_from in ("class", "label"):
        return record["label"] or None
    if type_from == "parent":
        return record["path"].parent.name
    return None


def record_roi(record: dict) -> tuple[tuple[int, int, int, int] | None, str]:
    path = record["path"]
    bbox, source = record.get("bbox"), "YOLO 物件框"
    if bbox is None:
        boxes = parse_yolo_boxes(yolo_label_path_for(path))
        if len(boxes) != 1:
            return None, "無法定位單一缺陷框"
        bbox, source = boxes[0][1:], "YOLO 單一標註框"
    image = safe_open_image(path, mode=None)
    if image is None:
        return None, "無法讀取原圖"
    return bbox_to_pixels(*bbox, *image.size), source


def record_signal(record: dict, type_from: str | None) -> tuple[str, str, str | None]:
    roi, source = record_roi(record)
    group = image_type(record, type_from)
    return signal_strength.signal_level_for_image(record["path"], roi, image_type=group), source, group


def health_radius(raw: np.ndarray) -> float:
    model = NearestNeighbors(metric="cosine", n_neighbors=2).fit(raw)
    distances, _ = model.kneighbors(raw)
    return float(np.percentile(distances[:, 1], 75))


def health_card(records: list[dict], raw: np.ndarray, index: int, consistency: float,
                radius: float) -> dict:
    record = records[index]
    path = record["path"]
    density = neighbor_hit_density(raw, index, radius)
    entropy = neighbor_label_entropy(raw, [row["label"] for row in records], index, k=20)
    score = threshold = None
    for folder in list(path.parents)[:4]:
        csv_path = folder / "scores.csv"
        if csv_path.is_file():
            score, threshold = load_scores_csv(csv_path).get(path.name, (None, None))
            break
    if score is not None and not np.isfinite(score):
        score = None
    if threshold is not None and not np.isfinite(threshold):
        threshold = None
    if score is not None and threshold is not None:
        signal3 = max(0.0, 1.0 - min(abs(score - threshold) / (abs(threshold) + 1e-9), 1.0))
        signal3_source = "模型分數與閾值的距離"
    else:
        signal3, signal3_source = float(entropy), "鄰近標籤熵（代理指標，未提供有效的模型分數與閾值）"
    cfg = signal_strength.load_calibration() or {}
    signal, source, group = record_signal(record, cfg.get("type_from"))
    thresholds = signal_strength.effective_thresholds(image_type=group)
    model = NearestNeighbors(metric="cosine").fit(raw)
    distances, indices = model.kneighbors(raw[index:index + 1], n_neighbors=min(7, len(raw)))
    neighbors = [{"index": int(idx), "distance": float(distance)}
                 for idx, distance in zip(indices[0], distances[0]) if idx != index][:6]
    return {
        **diagnose_root_cause(consistency, density, signal3, signal_level=signal),
        "index": index, "signal_source": source, "image_type": group,
        "gate": {key: thresholds[key] for key in ("source", "snr_none", "snr_obvious", "calibrated", "n")},
        "consistency": consistency, "density": density, "radius": radius,
        "uncertainty": signal3, "uncertainty_source": signal3_source,
        "score": score, "score_threshold": threshold,
        "neighbors": neighbors,
    }


def health_report(records: list[dict], card: dict) -> str:
    record = records[card["index"]]
    name = escape(record["filename"])
    gate = card["gate"]
    if gate["source"] == "config:type" and card["image_type"] is not None:
        gate_scope = f"此類型「{escape(card['image_type'])}」"
    elif gate["source"] == "config:global":
        gate_scope = "全域"
    else:
        gate_scope = "預設"
    gate_state = "已校準" if gate["calibrated"] else "未校準"
    gate_count = f"，校準樣本 {escape(str(gate['n']))} 筆" if gate["n"] is not None else ""
    score_line = "未提供模型分數"
    if card["score"] is not None:
        score_line = f"模型分數 {card['score']:.3f}"
        score_line += f" · 閾值 {card['score_threshold']:.3f}" if card["score_threshold"] is not None else "（未提供閾值）"
    rows = []
    for neighbor in card["neighbors"]:
        row = records[neighbor["index"]]
        rows.append(
            f"<tr><td>{escape(row['filename'])}</td><td>{escape(row['label'])}</td>"
            f"<td>{escape(row['split'])}</td><td>{neighbor['distance']:.4f}</td></tr>"
        )
    return f"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
<title>體檢卡 · {name}</title><style>body{{font-family:system-ui;max-width:48rem;margin:2rem auto;padding:0 1rem}}
td,th{{padding:.4rem .8rem;border-bottom:1px solid #ddd;text-align:start}}</style>
<h1>體檢卡 · {name}</h1><p>{escape(record['label'])} · {escape(record['split'])} · #{card['index']}</p>
<h2>{escape(card['cause'])}</h2><p>{escape(card['add_data'])}。{escape(card['action'])}</p>
<p>{escape(card['caveat'])}</p><dl>
<dt>S0 訊號強度</dt><dd>{escape(card['signal_level'])} · {escape(card['signal_source'])}
<br>桶①閘門檻：{gate_state}（{gate_scope}，來源 {escape(gate['source'])}，確無 {gate['snr_none']}，明顯 {gate['snr_obvious']}{gate_count}）</dd>
<dt>S1 人類一致性</dt><dd>{card['consistency']:.0%}</dd>
<dt>S2 命中密度</dt><dd>{card['density']} · 半徑 {card['radius']:.4f}</dd>
<dt>S3 模型不確定度</dt><dd>{card['uncertainty']:.3f} · {escape(card['uncertainty_source'])}<br>{score_line}</dd>
</dl><h2>最近鄰</h2><table><thead><tr><th>檔名</th><th>類別</th><th>分割</th><th>Cosine 距離</th>
</tr></thead><tbody>{''.join(rows)}</tbody></table></html>"""


def bucket_one(records: list[dict]) -> dict:
    cfg = signal_strength.load_calibration() or {}
    groups: dict[str, dict] = {}
    for index, row in enumerate(records):
        level, _, group = record_signal(row, cfg.get("type_from"))
        counts = groups.setdefault(group or "未分型", {level: [] for level in SIGNAL_LEVELS})
        counts[level].append(index)
    result = []
    for group, counts in groups.items():
        measured = sum(len(counts[level]) for level in SIGNAL_LEVELS[:-1])
        result.append({"image_type": group, "measured": measured,
                       "proportion": len(counts[SIGNAL_LEVELS[0]]) / measured if measured else None,
                       "indices": counts})
    return {"calibrated": bool(cfg.get("calibrated", bool(cfg))),
            "rows": sorted(result, key=lambda row: -row["measured"])}


def calibrate_bucket_one(records: list[dict]) -> dict:
    type_from = (signal_strength.load_calibration() or {}).get("type_from") or "label"
    groups: dict[str, list[float]] = {}
    for row in records:
        roi, _ = record_roi(row)
        if roi is None:
            continue
        image = safe_open_image(row["path"], mode="L")
        if image is None:
            continue
        metrics = signal_strength.roi_background_metrics(np.asarray(image, dtype=np.float64) / 255.0, roi)
        if metrics:
            groups.setdefault(image_type(row, type_from) or "_global", []).append(metrics["snr"])
    overall = signal_strength.calibrate_thresholds(np.asarray([v for values in groups.values() for v in values]))
    if not overall["calibrated"]:
        raise ValueError(f"目前可量測框數 {overall['n']}，至少需要 10 個框才能校準。")
    per_type = {}
    for group, values in groups.items():
        fitted = signal_strength.calibrate_thresholds(np.asarray(values))
        if fitted["calibrated"]:
            per_type[group] = {key: fitted[key] for key in ("snr_none", "snr_obvious", "n")}
    signal_strength.save_calibration({**overall, "type_from": type_from, "per_type": per_type,
                                      "dataset": "Visualize"})
    return {**overall, "type_count": len(per_type)}


def prediction_mining(records: list[dict], root: Path, iou: float, low_conf: float) -> dict:
    unique = {}
    for index, row in enumerate(records):
        unique.setdefault(str(row["path"]), index)
    matches = gt_pred_diff.scan_dataset([records[index] for index in unique.values()], root,
                                        iou_thr=iou, low_conf=low_conf)
    rows = [
        {"index": unique[item["path"]], "score": item["report"]["score"],
         **{key: len(item["report"][key]) for key in PREDICTION_QUEUES}}
        for item in matches
    ]
    return {"scanned": len(unique), "compared": len(rows), "rows": rows,
            "totals": {key: sum(row[key] > 0 for row in rows) for key in PREDICTION_QUEUES}}


def all_view_html(run: dict) -> str:
    from visualize_embeddings import build_plotly_figure

    records = [
        {**row, "path": Path(escape(row["filename"])), "label": escape(row["label"]),
         "split": escape(row["split"])}
        for row in run["records"]
    ]
    projections = {}
    for view in run["views"]:
        projections.setdefault(view["model_id"], {})[view["method"]] = np.asarray(
            [[point["x"], point["y"]] for point in view["points"]]
        )
    figure = build_plotly_figure(records, projections)
    return figure.to_html(include_plotlyjs=True, config={"displaylogo": False, "responsive": True})
