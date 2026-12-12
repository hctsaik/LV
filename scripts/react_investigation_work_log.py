"""Workspace-scoped investigation job readback and safe preview selection."""
from __future__ import annotations

import hashlib
import re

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
        "legacy": legacy, "can_change": task in ACTIONS and (not legacy or task == "trial" or can_read_region)
        and bool(profile_id if task == "trial" else case_id and (task != "attribution" or item_id)),
        "requires_folders": task == "comparison" and bool(settings.get("normal_folder") or settings.get("defect_folder")),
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
                    if item["task"] == "batch" and not item["legacy"] and item["case_id"] else None)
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

    return router
