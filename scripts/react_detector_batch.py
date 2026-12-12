"""Durable batches of exact detector targets and protected cohort accounting."""
from __future__ import annotations

import re

import react_detector_attribution as detector
from attribution_controls import PROTOCOL_VERSION, assess_faithfulness
from explanation_summary import snapshot_cohort
from explanation_validation import cohort_summary
from fp_case_store import FalsePositiveCaseStore, digest
from fp_external_runtime import canonical
from investigation_jobs import JobCancelled, JobStore
from yolo_attribution import summarize_faithfulness
from yolo_attribution_worker import probe_yolo_runtime


TASK = "react_detector_batch_gradcam"
_ACTIVE = {"queued", "running"}
_RETRYABLE = {"failed", "cancelled", "interrupted"}
_MATCHED = {"native_matched", "per_case_matched"}
_FRACTIONS = ([.1, .25, .5], [.02, .05, .1])


def _checkpoint(registry, run, profiles, readiness):
    key = (run["profile_id"], run["profile_revision"])
    if key not in profiles:
        _, asset, config = detector.checkpoint_profile(registry, run)
        runtime = config["runtime_id"]
        if runtime not in readiness:
            readiness[runtime] = probe_yolo_runtime(runtime)["installed"]
        if not readiness[runtime]:
            raise ValueError("所選框的固定版本 YOLO 執行環境尚未備妥。")
        profiles[key] = asset["sha256"], runtime
    return profiles[key]


def targets(case, registry):
    profiles, readiness = {}, {}
    rows = []
    for item in case["items"]:
        if item.get("withdrawn") or not item.get("external_target"):
            continue
        available, message = False, "請回案件重新執行推論並選擇實際偵測框。"
        source = {}
        try:
            _, source, run, detection = detector.resolve_target(case, item["id"])
            if detection:
                _checkpoint(registry, run, profiles, readiness)
                available, message = True, ""
        except (KeyError, ValueError) as exc:
            message = str(exc) if isinstance(exc, ValueError) else "找不到所選框的來源或模型設定版本。"
        rows.append({"item_id": item["id"], "source_id": source.get("id", item.get("source_id")),
                     "source_sha256": source.get("sha256"), "source_name": source.get("name"),
                     "label": item["label"], "roi": item["roi"], "cohort": snapshot_cohort(case, item),
                     "review_verdict": item.get("review", {}).get("verdict"),
                     "available": available, "message": message})
    return rows


def submit(manager, case, registry, item_ids, fractions, *, legacy_items=None):
    if not 1 <= len(item_ids) <= 200 or len(set(item_ids)) != len(item_ids):
        raise ValueError("每批需有 1–200 個不同的已選模型框。")
    if legacy_items is None and fractions not in _FRACTIONS:
        raise ValueError("批次請選擇標準或較小遮擋比例。")
    settings = {"method": "positive", "scalar": "confidence", "fractions": list(fractions),
                "controls": 3, "randomization": False}
    profiles, readiness = {}, {}
    items = []
    for item_id in sorted(item_ids):
        try:
            item, source, run, detection = detector.resolve_target(case, item_id)
            if detection is None:
                raise ValueError("所選區域須連結至實際模型偵測框。")
            sha, runtime = _checkpoint(registry, run, profiles, readiness)
        except KeyError as exc:
            raise ValueError("找不到此案件的有效模型框或模型設定。") from exc
        item_settings = settings
        mask = None
        if legacy_items is not None:
            previous = legacy_items[item_id]
            item_settings = detector.job_settings({"task": "gradcam", "payload": previous})
            if item_settings.get("protocol_version", 2) != 2 or item_settings.get("control_strategy", "translated_mask") != "translated_mask":
                raise ValueError("舊工作的歸因驗證協定無法由目前執行器還原。")
            if previous.get("mask_source"):
                old_mask = previous["mask_source"]
                FalsePositiveCaseStore(manager.store.workspace_root).image_path(old_mask)
                mask = {key: old_mask[key] for key in ("asset", "sha256", "size")}
                if mask["size"] != source["size"]:
                    raise ValueError("舊 mask 尺寸與原圖不符，無法還原。")
        entry = {"case_id": case["id"], "item_id": item_id, "source_id": source["id"],
                      "source_sha256": source["sha256"], "label": item["label"],
                      "target_identity": detector.target_identity(item, source), "checkpoint_sha256": sha,
                      "runtime_id": runtime, "settings": item_settings, "cohort": snapshot_cohort(case, item)}
        if mask:
            entry["mask"] = mask
        items.append(entry)
    settings = items[0]["settings"]
    mixed = any(item["settings"] != settings for item in items[1:])
    payload = {"case_id": case["id"], "settings": settings, "mixed_settings": mixed, "items": items}
    return manager.submit(TASK, payload, digest(canonical(payload).encode()), context={"case_id": case["id"]})


def runtime_for_task(task, payload, workspace_root):
    if task == TASK:
        return None
    if batch_id := payload.get("batch_id"):
        parent = JobStore(workspace_root).get(batch_id)
        if parent["task"] != TASK or parent["state"] in _RETRYABLE:
            raise ValueError("批次排程已停止。")
    return payload["runtime_id"]


def schedule(payload, context):
    """A lightweight parent schedules independent, fixed-runtime workers."""
    items = payload["items"]
    if not 1 <= len(items) <= 200:
        raise ValueError("每批需有 1–200 個目標。")
    children = []
    try:
        for index, item in enumerate(items, 1):
            context.check_cancelled()
            value = {**item, "batch_id": context.job_id}
            job = context.store.submit(detector.TASK, value, digest(canonical(value).encode()), context={
                "case_id": item["case_id"], "item_id": item["item_id"], "batch_id": context.job_id,
                "execution_runtime_id": item["runtime_id"],
            })
            children.append(job["id"])
            context.progress(index / len(items), f"排入模型框 {index}/{len(items)}")
    except JobCancelled:
        for child_id in children:
            context.store.cancel(child_id)
        raise
    return {"child_jobs": children, "scope": "已安排獨立目標工作；逐筆保存，取消或失敗不丟失其他已完成結果。"}


def list_batches(store, case_id):
    return [job for job in store.list(case_id=case_id)
            if job["task"] in {TASK, "batch_gradcam"}]


def load_batch(store, case_id, batch_id):
    job = store.get(batch_id)
    if job["context"].get("case_id") != case_id or job["task"] not in {TASK, "batch_gradcam"}:
        raise ValueError("找不到此案件的批次歸因工作。")
    return job


def _latest_children(store, batch):
    jobs = store.list(case_id=batch["context"]["case_id"])
    children = {}
    if batch["task"] == TASK:
        for job in jobs:
            if job["task"] == detector.TASK and job["context"].get("batch_id") == batch["id"]:
                children.setdefault(job["payload"]["item_id"], job)
        return children

    by_id = {job["id"]: job for job in jobs if job["task"] == "gradcam"}
    retries = {}
    for job in by_id.values():
        if old := job.get("retry_of"):
            retries.setdefault(old, job)
    if batch["state"] == "succeeded":
        child_ids = store.result(batch["id"], verify_all=False).get("child_jobs", [])
    else:
        # Old schedulers did not record the parent ID on each child. Recover
        # only exact immutable payload matches for the same case and target.
        child_ids = []
        for planned in batch["payload"].get("items", []):
            child = next((job for job in by_id.values() if job.get("payload") == planned), None)
            if child:
                child_ids.append(child["id"])
    for job_id in child_ids:
        if job_id not in by_id:
            continue
        child = by_id[job_id]
        while child["id"] in retries:
            child = retries[child["id"]]
        children[child["payload"]["item_id"]] = child
    return children


def _measured_faithfulness(report):
    faithfulness = report.get("faithfulness", {})
    if faithfulness.get("status") != "measured":
        return {"status": "unavailable"}
    if faithfulness.get("protocol_version") == PROTOCOL_VERSION and not assess_faithfulness(faithfulness)["comparisons"]:
        return {"status": "unavailable"}
    return faithfulness


def _cohort_record(child, report):
    target = report.get("target", {})
    execution = target.get("execution", report.get("execution", {}))
    layer = report.get("layer", {})
    stable_layer = {key: layer[key] for key in ("path", "level", "stride_xy", "shape") if key in layer}
    recipe = report.get("contract", report.get("config", {}))
    preprocessing = {key: recipe[key] for key in ("input_size", "resize", "interpolation", "color", "input_layout",
                     "scale", "mean", "std", "pad_value", "input_dtype") if key in recipe}
    faithfulness = _measured_faithfulness(report)
    v2 = faithfulness.get("protocol_version") == PROTOCOL_VERSION
    comparisons = assess_faithfulness(faithfulness)["comparisons"] if v2 else []
    return {**child["payload"].get("cohort", {}),
            "status": "measured" if report.get("status") == "ok" and comparisons else "unavailable",
            "source_sha256": report.get("source_sha256"), "evidence_id": report.get("id", child["id"]),
            "target_key": digest(canonical({"source_sha256": report.get("source_sha256"),
                "candidate": target.get("native_candidate_index", target.get("output_index")),
                "class_index": target.get("class_index"), "scalar": target.get("scalar"),
                "layer": layer, "method": report.get("method")}).encode()),
            "contrasts": comparisons if type(target.get("class_index")) is int and target.get("class_name") else [],
            "identity": {"model_sha256": target.get("model_sha256", report.get("model_sha256")),
                "runtime_id": execution.get("runtime_id"), "head_path": execution.get("head_path"),
                "method": report.get("method"), "scalar": target.get("scalar"), "layer": stable_layer,
                "class_index": target.get("class_index"), "class_name": target.get("class_name"),
                "preprocessing": preprocessing, "protocol": faithfulness.get("protocol")}}


def _localization_groups(reports):
    groups = {}
    for report in reports:
        target = report.get("target", {})
        if not (box := target.get("box")):
            continue
        area = (box[2] - box[0]) * (box[3] - box[1])
        bucket = "<1%" if area < .01 else "1–10%" if area < .1 else ">=10%"
        key = target["class_name"] + " / " + bucket
        group = groups.setdefault(key, {"targets": 0, "localized_targets": 0, "pointing_hits": 0,
                                        "positive_mass_values": []})
        group["targets"] += 1
        localization = report.get("localization", {})
        if localization.get("status") == "measured":
            group["localized_targets"] += 1
            group["pointing_hits"] += int(localization["pointing_hit"])
            group["positive_mass_values"].append(localization["positive_mass_in_mask"])
    return groups


def _effective_state(parent, rows):
    if parent != "succeeded":
        return parent
    states = {row["status"] for row in rows}
    if "running" in states:
        return "running"
    if "queued" in states:
        return "queued"
    if states == {"succeeded"}:
        return "succeeded"
    if states == {"cancelled"}:
        return "cancelled"
    if states == {"interrupted"}:
        return "interrupted"
    return "partial" if "succeeded" in states else "failed"


def view(store, batch, *, verify_all=False):
    children = _latest_children(store, batch)
    reports, cohorts, items = [], [], []
    planned = batch["payload"].get("items", [])
    if not 1 <= len(planned) <= 200:
        raise ValueError("找不到批次歸因的目標清單。")
    for item in planned:
        child = children.get(item["item_id"])
        status = child["state"] if child else (batch["state"] if batch["state"] != "succeeded" else "failed")
        error = child.get("error") if child else None
        report = {}
        if status == "succeeded" and child:
            try:
                report = detector.stored_report(store, child, verify_all=verify_all)
            except (KeyError, OSError, ValueError):
                status, error = "failed", "已保存的歸因報告無法讀取。"
        verified = report.get("correspondence", {}).get("status") in _MATCHED
        source_sha256 = report.get("source_sha256")
        if not verified or not isinstance(source_sha256, str) or not re.fullmatch(r"[a-f0-9]{64}", source_sha256):
            report = {}
        if child:
            cohorts.append(_cohort_record(child, report))
        else:
            cohorts.append({"status": "unavailable"})
        reports.append(report)
        items.append({"item_id": item["item_id"], "job_id": child["id"] if child else None, "status": status,
                      "published_evidence_id": child.get("publication", {}).get("evidence_id") if child else None,
                      "stage": child.get("stage") if child else None,
                      "error": str(error).replace(str(store.workspace_root), "本機案件資料")[:500] if error else None,
                      "source_id": report.get("source_id", item.get("source_id")),
                      "source_sha256": source_sha256 or item.get("source_sha256"),
                      "label": item.get("label") or report.get("target", {}).get("class_name"),
                      "matched": bool(report), "progress": child["progress"] if child and status in _ACTIVE else
                      0.0 if status in _ACTIVE else 1.0})
    measured = [report for report in reports if report]
    unique = len({report["source_sha256"] for report in measured})
    summary = summarize_faithfulness([_measured_faithfulness(report) for report in reports])
    summary.update(requested_targets=summary.pop("requested_images"), measured_targets=summary.pop("measured_images"),
                   unique_images=unique, limitation=summary["limitation"] + "；同圖多框不等於獨立影像。")
    cohort = cohort_summary(cohorts)
    cohort.update(job_id=batch["id"], child_job_ids=[row["job_id"] for row in items if row["job_id"]])
    state = _effective_state(batch["state"], items)
    return {"id": batch["id"], "case_id": batch["context"]["case_id"], "state": state,
            "stage": batch.get("stage"), "created_at": batch["created_at"], "updated_at": batch["updated_at"],
            "published_evidence_id": batch.get("publication", {}).get("evidence_id"),
            "progress": sum(row["progress"] for row in items) / len(items),
            "error": str(batch["error"]).replace(str(store.workspace_root), "本機案件資料")[:500] if batch.get("error") else None,
            "settings": batch["payload"].get("settings") or detector.job_settings({"task": "gradcam", "payload": planned[0]}),
            "mixed_settings": batch["payload"].get("mixed_settings", False),
            "support": len(items), "succeeded": sum(row["status"] == "succeeded" for row in items),
            "items": items, "summary": summary,
            "correspondence_support": {"requested_targets": len(items), "matched_targets": len(measured),
                                       "unique_images": unique,
                                       "scope": "僅涵蓋本批次成功驗證的影像與目標；失敗和未完成工作不算相符。"},
            "localization_groups": _localization_groups(measured), "cohort_summary": cohort}


def cancel(manager, batch):
    if batch["state"] in _ACTIVE:
        manager.cancel(batch["id"])
    for child in _latest_children(manager.store, batch).values():
        if child["state"] in _ACTIVE:
            manager.cancel(child["id"])
    return manager.store.get(batch["id"])


def retry(manager, batch, case, registry=None):
    if batch["task"] != TASK:
        if batch["state"] in _ACTIVE:
            raise ValueError("批次正在安排，請等候後再重試。")
        children = _latest_children(manager.store, batch)
        failed = [payload for payload in batch["payload"].get("items", [])
                  if payload["item_id"] not in children or children[payload["item_id"]]["state"] in _RETRYABLE]
        if not failed:
            raise ValueError("此批次沒有可重試的目標。")
        # Old workers are unavailable in the React runtime. Reconstruct a new
        # batch for only the failed targets from their current verified context.
        fractions = list(failed[0].get("fractions", [0.1, 0.25, 0.5]))
        for payload in failed:
            item, source, _, detection = detector.resolve_target(case, payload["item_id"])
            if detection is None or detector.target_identity(item, source) != payload.get("target_identity"):
                raise ValueError("舊批次的區域已變更，請重新核對模型框。")
            if payload.get("cohort") and snapshot_cohort(case, item) != payload["cohort"]:
                raise ValueError("舊批次的人工群組核對資料已改變，請重新核對。")
        return submit(manager, case, registry, [payload["item_id"] for payload in failed], fractions,
                      legacy_items={payload["item_id"]: payload for payload in failed})
    if batch["state"] in _ACTIVE:
        raise ValueError("正在安排批次，請等候後再重試。")
    candidates = [child for child in _latest_children(manager.store, batch).values() if child["state"] in _RETRYABLE]
    if not candidates and batch["state"] not in _RETRYABLE:
        raise ValueError("此批次沒有可重試的目標。")
    payloads = [child["payload"] for child in candidates] if batch["state"] == "succeeded" else batch["payload"]["items"]
    for payload in payloads:
        try:
            item, source, _, detection = detector.resolve_target(case, payload["item_id"])
        except KeyError as exc:
            raise ValueError("批次區域已變更，請依目前模型框重新批次分析。") from exc
        if detection is None or detector.target_identity(item, source) != payload["target_identity"]:
            raise ValueError("批次區域已變更，請依目前模型框重新批次分析。")
    if batch["state"] in _RETRYABLE:
        return manager.retry(batch["id"])
    for child in candidates:
        manager.retry(child["id"])
    return manager.store.get(batch["id"])
