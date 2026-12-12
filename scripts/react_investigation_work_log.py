"""Workspace-scoped investigation job readback and safe preview selection."""
from __future__ import annotations

import copy
import hashlib
import json
import re
from fastapi import Request

from fp_case_store import public_case
import react_case_comparison as comparison
import react_case_evaluation as evaluation
import react_case_experiment as experiment
import react_detector_attribution as attribution
import react_detector_batch as batch
import react_model_trial as trial


TASKS = {
    comparison.TASK: "comparison", evaluation.TASK: "evaluation", experiment.TASK: "experiment",
    batch.TASK: "batch", attribution.TASK: "attribution", trial.TASK: "trial",
}
LEGACY_TASKS = {
    "comparison": "comparison", "evaluate": "evaluation", "experiment": "experiment",
    "batch_gradcam": "batch", "gradcam": "attribution", "infer": "trial", "inspect": "inspection",
}
PREVIEW_LABELS = {
    "overlay.png": "歸因熱圖", "source.png": "原始影像", "model_input.png": "模型輸入",
    "original.png": "原始對照", "selected-model-input.png": "修改後的模型輸入",
    "selected.png": "修改後影像", "target.png": "所選目標", "mask.png": "定位遮罩",
    "localization_mask.png": "定位真值",
}
ACTIONS = {"comparison", "evaluation", "experiment", "batch", "attribution", "trial"}


def _safe_result(value):
    if isinstance(value, dict):
        return {
            key: "工作未完成，請核對原設定。" if key == "error" and item else _safe_result(item)
            for key, item in value.items()
            if not key.endswith(("_path", "_dir", "_grant_id")) and key not in {"traceback", "stderr"}
        }
    if isinstance(value, list):
        return [_safe_result(item) for item in value]
    if isinstance(value, str) and re.match(r"^(?:[/\\]|[a-z]:[/\\]|file://|@artifact/)", value, re.I):
        return None
    return value


def public_result(result):
    return _safe_result(public_case(result))


def summarize_job(job):
    worker_task, context = job.get("task"), job.get("context") or {}
    task = TASKS.get(worker_task) or LEGACY_TASKS.get(worker_task)
    if not task:
        return None
    payload, publication = job.get("payload") or {}, job.get("publication") or {}
    legacy = worker_task in LEGACY_TASKS
    profile_id = payload.get("profile_id") if task == "trial" else None
    if task == "trial" and (not isinstance(profile_id, str) or not trial.matches_profile(job, profile_id)):
        return None
    case_id = publication.get("case_id") or context.get("case_id") or payload.get("case_id")
    item_id = context.get("item_id") or payload.get("item_id")
    can_read_region = task == "attribution" and attribution.job_is_for_region(job, case_id, item_id)
    settings = payload.get("settings") or {}
    return {
        "id": job["id"], "case_id": case_id, "item_id": item_id, "task": task,
        "source_id": (payload.get("source") or {}).get("id") if task == "trial" else None,
        "profile_id": profile_id, "created_at": job["created_at"], "progress": job["progress"],
        "state": job["state"], "publication": publication.get("state", "not_published"),
        "legacy": legacy, "can_change": task in ACTIONS and (not legacy or task in {"trial", "batch", "comparison", "evaluation", "experiment", "attribution"} or can_read_region)
        and bool(profile_id if task == "trial" else case_id and (task != "attribution" or item_id)),
        "requires_folders": task == "comparison" and bool(settings.get("normal_folder") or settings.get("defect_folder") or payload.get("normal_folder") or payload.get("defect_folder")),
        "required_folder_kinds": [kind for kind in ("normal", "defect") if task == "comparison" and (settings.get(f"{kind}_folder") or payload.get(f"{kind}_folder"))],
        "error": "工作未完成。請核對原始影像、模型與設定後，再視需要重試。"
        if job["state"] in {"failed", "interrupted"} else None,
    }


def case_inferences(cases, known_jobs):
    for case in cases:
        result = trial.case_with_legacy_runs(case)
        for run in result.get("external_runs", []):
            relative = (run.get("artifact_relative") or "").split("/")
            job_id = run.get("trial_job_id") or (relative[1] if len(relative) == 4 and relative[0] == "investigation_jobs" else None)
            if job_id in known_jobs:
                continue
            item = {
                "id": run["id"], "case_id": case["id"], "item_id": None, "task": "inference",
                "source_id": run.get("source_id"), "profile_id": run.get("profile_id"), "progress": 1.0,
                "state": "succeeded", "created_at": run["at"], "publication": "published",
                "legacy": "profile_snapshot" in run, "can_change": False, "requires_folders": False, "error": None,
            }
            source = next((row for row in case["sources"] if row["id"] == run.get("source_id")), None)
            yield item, {"run": run, "source": source}


def result_view(store, job, item, batch_view=None):
    if item["task"] == "batch" and batch_view is not None:
        result = {"batch": batch_view}
    elif item["task"] == "trial":
        result = trial.trial_result(store, job)
    elif item["task"] == "attribution":
        result = {"attribution": attribution.stored_report(store, job)}
    else:
        result = store.result(job["id"], verify_all=False)
        if item["task"] == "batch" and item["legacy"] and "child_jobs" in result:
            result["items"] = legacy_batch_rows(store, result["child_jobs"], item["case_id"])
    artifacts = preview_entries(job, item)
    return {"item": item, "result": public_result(result),
            "artifacts": [{"id": name, "label": PREVIEW_LABELS[name]} for name in artifacts]}


def legacy_batch_rows(store, child_ids, case_id):
    jobs = store.list(case_id=case_id)
    by_id = {job["id"]: job for job in jobs if job["task"] == "gradcam"}
    retries = {}
    for job in jobs:
        if job["task"] == "gradcam" and job.get("retry_of"):
            retries.setdefault(job["retry_of"], job)
    rows = []
    for child_id in child_ids:
        child = by_id.get(child_id)
        visited = set()
        while child and child["id"] in retries and child["id"] not in visited:
            visited.add(child["id"])
            child = retries[child["id"]]
        if child and child.get("payload", {}).get("item_id"):
            rows.append({"item_id": child["payload"]["item_id"], "status": child["state"],
                         "published": child["publication"]["state"] == "published"})
    return rows


def preview_entries(job, item):
    choices = {}
    if item["task"] not in {"trial", "attribution", "experiment"}:
        return choices
    for artifact in job.get("artifacts", []):
        path = artifact.get("path", "")
        if re.fullmatch(r"(?:(?:run|cam)_[a-f0-9]+/)?[a-z][a-z0-9_-]{0,63}\.png", path):
            name = path.rsplit("/", 1)[-1]
            if name in PREVIEW_LABELS and name not in choices:
                choices[name] = artifact
    return choices


def preview_bytes(store, job, item, name):
    artifact = preview_entries(job, item).get(name)
    if not artifact or job["state"] != "succeeded":
        raise FileNotFoundError
    if item["task"] == "trial":
        return trial.read_preview(store, job, name)
    root = store.artifact_dir(job["id"])
    path = root / artifact["path"]
    if root.resolve() != root or path.resolve() != path or not path.is_relative_to(store.workspace_root):
        raise FileNotFoundError
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != artifact["sha256"]:
        raise ValueError("工作預覽內容已變更")
    return data


def work_log_router(app, detector_batch_view, get_fp_case):
    from fastapi import APIRouter, HTTPException, Response
    from investigation_jobs import JobStore

    router = APIRouter()

    @router.get("/api/v1/fp-case-work-log")
    def list_work_log():
        items = [item for job in JobStore(app.state.fp_case_store.root).list() if (item := summarize_job(job))]
        with app.state.fp_case_lock:
            cases = app.state.fp_case_store.list()
        items.extend(item for item, _ in case_inferences(cases, {row["id"] for row in items}))
        return {"items": sorted(items, key=lambda item: item["created_at"], reverse=True)}

    def find_job(job_id):
        store = JobStore(app.state.fp_case_store.root)
        try:
            job = store.get(job_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="找不到此工作紀錄。") from exc
        item = summarize_job(job)
        if item is None:
            raise HTTPException(status_code=404, detail="找不到此工作紀錄。")
        return store, job, item

    @router.get("/api/v1/fp-case-work-log/{job_id}")
    def get_work_log(job_id: str):
        if re.fullmatch(r"run_[a-f0-9]{16}", job_id):
            with app.state.fp_case_lock:
                cases = app.state.fp_case_store.list()
            for item, result in case_inferences(cases, set()):
                if item["id"] == job_id:
                    return {"item": item, "result": public_result(result), "artifacts": []}
            raise HTTPException(status_code=404, detail="找不到此推論紀錄。")
        store, job, item = find_job(job_id)
        try:
            view = (detector_batch_view(get_fp_case(item["case_id"]), store, job)
                    if item["task"] == "batch" and item["case_id"] else None)
            return result_view(store, job, item, batch_view=view)
        except (KeyError, OSError, ValueError) as exc:
            raise HTTPException(status_code=409, detail="工作結果尚未完成，或原始證據缺失。") from exc

    @router.get("/api/v1/fp-case-work-log/{job_id}/artifacts/{artifact_name}")
    def get_work_log_artifact(job_id: str, artifact_name: str):
        store, job, item = find_job(job_id)
        try:
            image = preview_bytes(store, job, item, artifact_name)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="找不到此工作影像。") from exc
        except (KeyError, OSError, ValueError) as exc:
            raise HTTPException(status_code=409, detail="工作影像缺失或內容已變更。") from exc
        return Response(image, media_type="image/png", headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})

    @router.post("/api/v1/fp-case-work-log/{job_id}/legacy-cancel")
    def cancel_legacy_job(job_id: str):
        store, job, item = find_job(job_id)
        if not item["legacy"] or item["task"] in {"batch", "trial"}:
            raise HTTPException(status_code=404, detail="此工作不能由此處取消。")
        return summarize_job(store.cancel(job_id))

    @router.post("/api/v1/fp-case-work-log/{job_id}/legacy-publish")
    def publish_legacy_job(job_id: str):
        from fp_case_search import record_search
        from fp_case_store import utc_now
        from uuid import uuid4

        store, job, item = find_job(job_id)
        case_id = item.get("case_id")
        if not item["legacy"] or item["task"] not in {"comparison", "evaluation", "experiment"} or not case_id or job["state"] != "succeeded":
            raise HTTPException(status_code=409, detail="此工作無法加入案件。")
        try:
            result = store.result(job_id, verify_all=True)
            if result.get("case_id") != case_id:
                raise ValueError("工作結果與案件不符。")
            with app.state.fp_case_lock:
                case = get_fp_case(case_id)
                source = result.get("source")
                if source and not any(s["id"] == source.get("id") and s["sha256"] == source.get("sha256") for s in case["sources"]):
                    raise ValueError("工作原始影像與案件不符。")
                kind = item["task"]
                row = copy.deepcopy(result[kind])
                target_id = row.get("query_item_id") if kind == "comparison" else row.get("item_id")
                if kind != "evaluation":
                    target = next((r for r in case["items"] if r["id"] == target_id and not r.get("withdrawn")), None)
                    source = next((s for s in case["sources"] if target and s["id"] == target["source_id"]), None)
                    expected = result.get("target_identity") or (job.get("payload") or {}).get("target_identity")
                    if not target or not source or not expected or attribution.target_identity(target, source) != expected:
                        raise ValueError("案件區域已變更，結果保留於工作紀錄。")
                collection = {"comparison": "searches", "evaluation": "evaluations", "experiment": "experiments"}[kind]
                existing = next((r for r in case.get(collection, []) if r["id"] == row["id"]), None)
                if existing:
                    evidence_id = existing.get("evidence_id")
                elif kind == "comparison":
                    record_search(case, row)
                    evidence_id = row.get("evidence_id")
                else:
                    evidence_id = "e_" + uuid4().hex[:12]
                    if kind == "experiment":
                        row["legacy_job_id"] = job_id
                    row["evidence_id"] = evidence_id
                    case.setdefault(collection, []).append(row)
                    case["evidence"].append({"id": evidence_id, "role": "external_" + kind,
                                             "text": "改善評估" if kind == "evaluation" else "外部模型對照實驗",
                                             "at": utc_now(), "details": {kind: copy.deepcopy(row)}})
                saved = case if existing else app.state.fp_case_store.save(case)
            store.mark_published(job_id, case_id=case_id, evidence_id=evidence_id)
            return {"case": public_case(saved), "id": job_id}
        except (KeyError, OSError, ValueError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @router.post("/api/v1/fp-case-work-log/{job_id}/legacy-retry")
    async def retry_legacy_job(job_id: str, request: Request):
        from yolo_attribution_worker import probe_yolo_runtime

        store, job, item = find_job(job_id)
        if not item["legacy"] or item["task"] not in {"experiment", "comparison", "evaluation", "attribution"} or job["state"] not in {"failed", "cancelled", "interrupted"}:
            raise HTTPException(status_code=409, detail="此舊工作無法直接重試。")
        try:
            payload = job["payload"]
            case = get_fp_case(item["case_id"])
            if item["task"] == "evaluation":
                profiles = payload.get("profiles") or []
                if profiles:
                    if len(profiles) != 2:
                        raise ValueError("舊工作缺少兩個完整模型版本。")
                    model_input = {"model_source": "library", "baseline_profile_id": profiles[0]["id"], "baseline_profile_revision": profiles[0]["revision"], "candidate_profile_id": profiles[1]["id"], "candidate_profile_revision": profiles[1]["revision"]}
                else:
                    configs = payload.get("configs") or []
                    saved = case.get("runtime_profiles") or {}
                    if len(configs) != 2 or [saved.get("baseline"), saved.get("candidate")] != configs:
                        raise ValueError("舊模型設定與案件目前設定不一致，請重新核對模型。")
                    model_input = {"model_source": "case"}
                body = {**model_input, "expected_revision": case["revision"], "manifest": payload["manifest"], "min_support": payload.get("min_support", 10), "max_miss_increase": payload.get("max_miss_increase", 0), "min_fp_reduction": payload.get("min_fp_reduction", 0)}
                prepared = app.state.legacy_prepare_evaluation(case["id"], body)
                task, context = evaluation.TASK, {"case_id": case["id"]}
            else:
                item_id = payload.get("target_item_id") if item["task"] == "experiment" else payload["item_id"]
                region, source, run, detection = attribution.resolve_target(case, item_id)
                if attribution.target_identity(region, source) != payload.get("target_identity"):
                    raise ValueError("工作目標已變更，請重新選擇。")
                if item["task"] == "experiment":
                    settings = experiment.ExperimentSettings.model_validate({"target_item_id": region["id"], **payload["kwargs"]})
                    prepared = experiment.prepare_experiment(case, app.state.external_model_registry, payload["baseline_id"], settings)
                    task, context = experiment.TASK, {"case_id": case["id"], "item_id": region["id"], "baseline_id": payload["baseline_id"]}
                elif item["task"] == "attribution":
                    if detection is None:
                        raise ValueError("舊模型框已變更，請重新選擇。")
                    _, asset, config = attribution.checkpoint_profile(app.state.external_model_registry, run)
                    if not probe_yolo_runtime(config["runtime_id"])["installed"]:
                        raise ValueError("此模型的固定版本執行環境尚未備妥。")
                    settings = attribution.job_settings(job)
                    if settings["scalar"] == "class" and config.get("family") != "yolov5":
                        raise ValueError("此模型不支援舊設定的純類別分數。")
                    prepared = {"case_id": case["id"], "item_id": region["id"], "target_identity": payload["target_identity"], "checkpoint_sha256": asset["sha256"], "runtime_id": config["runtime_id"], "settings": settings}
                    if mask := payload.get("mask_source"):
                        app.state.fp_case_store.image_path(mask)
                        prepared["mask"] = {key: mask[key] for key in ("asset", "sha256", "size")}
                    task, context = attribution.TASK, {"case_id": case["id"], "item_id": region["id"]}
                else:
                    body = await request.json()
                    folders = app.state.legacy_comparison_folders(payload, body)
                    ids = {kind: value for kind, value in (payload.get("datasets") or {}).items() if value}
                    comparison.load_datasets(app.state.reference_dataset_registry, ids)
                    evidence = payload.get("attribution_evidence_id")
                    target = comparison.comparison_target(app.state.fp_case_store, case, region["id"], evidence)
                    settings = {**folders, **{key: payload.get(key, default) for key, default in (("candidate_scope", "whole_image"), ("limit", 300), ("top_k", 6), ("include_history", True))}}
                    prepared = {"case_id": case["id"], "item_id": region["id"], "target": target, "case_revision": case["revision"], "attribution_evidence_id": evidence, "settings": settings, "datasets": ids}
                    task, context = comparison.TASK, {"case_id": case["id"]}
            key = hashlib.sha256(json.dumps({"payload": prepared, "case_revision": case["revision"]}, sort_keys=True, allow_nan=False).encode()).hexdigest()
            manager = app.state.detector_manager_factory()
            new = manager.submit(task, prepared, key, context=context)
            return {"id": new["id"]}
        except (KeyError, OSError, ValueError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    return router
