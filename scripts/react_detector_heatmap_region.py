"""Bind an auxiliary comparison region to verified detector attribution evidence."""

from __future__ import annotations

import uuid

from fp_case_store import FalsePositiveCaseStore, checked_roi, utc_now
from react_detector_attribution import attach_case_evidence, resolve_target, target_identity


def _evidence_value(row: dict, key: str):
    # Protected Streamlit saved its evidence fields under details.
    return row[key] if key in row else (row.get("details") or {}).get(key)


def _region_link(case: dict, item: dict, attribution_evidence_id: str) -> dict | None:
    return next((row for row in reversed(case["evidence"])
                 if row["role"] == "attribution_region"
                 and _evidence_value(row, "item_id") == item["id"]
                 and _evidence_value(row, "roi") == item["roi"]
                 and (_evidence_value(row, "region_version") or 0) == item.get("region_version", 0)
                 and _evidence_value(row, "attribution_evidence_id") == attribution_evidence_id), None)


def _current_report_target(case: dict, item_id: str, report: dict) -> tuple[dict, dict]:
    original, source, run, detection = resolve_target(case, item_id)
    if (detection is None or report.get("case_id") != case["id"] or report.get("item_id") != item_id
            or report.get("source_id") != source["id"] or report.get("source_sha256") != source["sha256"]
            or report.get("run_id") != run["id"] or report.get("target_identity") != target_identity(original, source)):
        raise ValueError("原熱圖的模型框或來源影像已變更，請重新分析後再找對照。")
    return original, source


def prepare_heatmap_comparison(
    store: FalsePositiveCaseStore, case: dict, item_id: str, job_id: str,
    report: dict, overlay_sha256: str, roi: list[float] | None,
) -> tuple[dict, bool]:
    """Prepare one case revision from a route-verified, immutable overlay."""
    selected_roi = checked_roi(roi) if roi is not None else None
    original, source = _current_report_target(case, item_id, report)
    store.image_path(source)

    previous = next((row for row in case.get("attributions", []) if row["id"] == report["id"]), None)
    if previous is not None and previous.get("overlay_sha256") != overlay_sha256:
        raise ValueError("已保存的熱圖指紋不符，請重新分析後再找對照。")
    attribution_id, changed = attach_case_evidence(case, {**report, "job_id": job_id}, overlay_sha256)
    comparison_item = original
    region_evidence_id = None
    if selected_roi is not None:
        comparison_item = next((row for row in case["items"]
                                if row["source_id"] == source["id"] and row["roi"] == selected_roi
                                and row.get("origin") == "cam_region" and not row.get("withdrawn")), None)
        if comparison_item is None:
            taken_labels = {row["label"] for row in case["items"]
                            if row["source_id"] == source["id"] and row["roi"] == selected_roi}
            label = "熱圖待查區域"
            for suffix in range(2, len(taken_labels) + 2):
                if label not in taken_labels:
                    break
                label = f"熱圖待查區域（{suffix}）"
            comparison_item = store.add_region(case, source["id"], selected_roi, label, origin="cam_region")
            changed = True
        link = _region_link(case, comparison_item, attribution_id)
        if link is None:
            link = {
                "id": "e_" + uuid.uuid4().hex[:12], "role": "attribution_region", "at": utc_now(),
                "text": "人工由熱圖圈選的待查區域", "item_id": comparison_item["id"],
                "original_item_id": original["id"], "attribution_evidence_id": attribution_id,
                "attribution_id": report["id"], "overlay_sha256": overlay_sha256,
                "source_id": source["id"], "source_sha256": source["sha256"], "roi": selected_roi,
                "region_version": comparison_item.get("region_version", 0),
            }
            case["evidence"].append(link)
            changed = True
        region_evidence_id = link["id"]
        if comparison_item.get("evidence_id") != region_evidence_id:
            comparison_item["evidence_id"] = region_evidence_id
            changed = True
    return {
        "item_id": comparison_item["id"], "source_id": source["id"],
        "attribution_evidence_id": attribution_id, "region_evidence_id": region_evidence_id,
    }, changed


def validate_heatmap_search(
    store: FalsePositiveCaseStore, case: dict, item_id: str, attribution_evidence_id: str | None,
) -> dict | None:
    """Resolve the explicit reference from this case before embedding a selected region."""
    if attribution_evidence_id is None:
        return None
    evidence = next((row for row in case["evidence"] if row["id"] == attribution_evidence_id
                     and row["role"] == "model_attribution"), None)
    report = next((row for row in case.get("attributions", [])
                   if row.get("evidence_id") == attribution_evidence_id), None)
    if evidence is None or report is None or _evidence_value(evidence, "attribution_id") != report["id"]:
        raise ValueError("找不到此案件的熱圖證據，請從模型診斷重新選擇搜尋區域。")
    try:
        original, source = _current_report_target(case, report["item_id"], report)
        item, comparison_source, _, _ = resolve_target(case, item_id)
    except KeyError as exc:
        raise ValueError("原熱圖或搜尋區域已撤回，請重新選擇。") from exc
    link = None
    if item["id"] != original["id"]:
        link = _region_link(case, item, attribution_evidence_id)
        if (link is None or comparison_source["id"] != source["id"] or item.get("origin") != "cam_region"
                or _evidence_value(link, "source_sha256") not in (None, source["sha256"])
                or _evidence_value(link, "original_item_id") not in (None, original["id"])
                or _evidence_value(link, "attribution_id") not in (None, report["id"])
                or _evidence_value(link, "overlay_sha256") not in (None, report.get("overlay_sha256"))):
            raise ValueError("此搜尋區域與所選熱圖的關聯已變更，請重新選擇。")
    store.image_path(source)
    return {
        "attribution_evidence_id": attribution_evidence_id, "region_evidence_id": link["id"] if link else None,
        "query_item_id": item["id"], "query_sha256": source["sha256"], "query_roi": list(item["roi"]),
    }


def record_heatmap_search(case: dict, result: dict, association: dict | None) -> None:
    if association is None:
        return
    if any(result[key] != association[key] for key in ("query_item_id", "query_sha256", "query_roi")):
        raise ValueError("搜尋結果與所選熱圖區域不符，請重新搜尋。")
    provenance = {key: association[key] for key in ("attribution_evidence_id", "region_evidence_id")}
    result.update(provenance)
    for row in case["evidence"]:
        if row["role"] == "lv_auxiliary" and row.get("search_id") == result["id"]:
            row.update(provenance)
