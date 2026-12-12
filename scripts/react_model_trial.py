"""Run saved external model settings on one image before attaching case evidence."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import tempfile
import uuid
from pathlib import Path, PurePosixPath

from fp_case_store import FalsePositiveCaseStore, public_case
from fp_external_models import ExternalModelRegistry
from fp_external_runtime import Runtime, compare_reference

TASK = "react_model_trial"
LEGACY_TASK = "infer"
PREVIEWS = {"source.png", "model_input.png"}


def matches_profile(job, profile_id):
    payload = job.get("payload") or {}
    source = payload.get("source")
    return (job.get("task") in {TASK, LEGACY_TASK} and payload.get("profile_id") == profile_id
            and type(payload.get("profile_revision")) is int and isinstance(source, dict)
            and isinstance(source.get("id"), str) and isinstance(source.get("sha256"), str))


def normalize_legacy_run(run, source, case_id, profile=None):
    profile = profile or run.get("profile_snapshot") or {}
    asset = profile.get("deployment_asset") or profile.get("gradient_asset") or {}
    return {
        **run,
        "case_id": case_id,
        "source_kind": source.get("kind", "original"),
        "profile_name": run.get("profile_name") or profile.get("name") or run["profile_id"],
        "profile_asset_sha256": run.get("profile_asset_sha256") or asset.get("sha256", ""),
        "parity": run.get("parity") or compare_reference(run, None, source.get("kind", "original")),
    }


def case_with_legacy_runs(case):
    runs = case.get("external_runs", [])
    if not any("profile_snapshot" in run for run in runs):
        return case
    sources = {source["id"]: source for source in case["sources"]}
    return {**case, "external_runs": [
        normalize_legacy_run(run, sources.get(run.get("source_id"), {}), case["id"])
        if "profile_snapshot" in run else run
        for run in runs
    ]}


def trial_result(store, job, *, verify_all=False):
    value = store.result(job["id"], verify_all=verify_all)
    run, source, payload = value["run"], value["source"], job["payload"]
    original = payload.get("case_id")
    if job["task"] == LEGACY_TASK:
        run = normalize_legacy_run(run, source, original, profile=value.get("profile"))
    if (source["id"], source["sha256"], run["profile_id"], run["profile_revision"]) != (
        payload["source"]["id"], payload["source"]["sha256"], payload["profile_id"], payload["profile_revision"],
    ) or (run["source_id"], run["image_sha256"], run["case_id"]) != (source["id"], source["sha256"], original):
        raise ValueError("試跑結果與原模型或影像來源不符")
    return {"run": run, "source": source}


def artifact_directory(store, job, run):
    run_id = run["id"]
    if not re.fullmatch(r"run_[a-f0-9]+", run_id):
        raise ValueError("試跑結果的推論識別無效")
    root = store.artifact_dir(job["id"])
    directory = root / run_id
    recorded = run.get("artifact_dir")
    if (root.resolve() != root or directory.resolve() != directory
            or not directory.is_relative_to(store.workspace_root)):
        raise ValueError("試跑結果的位置無效")
    if recorded != f"@artifact/{run_id}" and recorded != str(directory.resolve()):
        raise ValueError("試跑結果的位置無效")
    return directory


def read_preview(store, job, name):
    if name not in PREVIEWS:
        raise FileNotFoundError
    run = trial_result(store, job)["run"]
    path = artifact_directory(store, job, run) / name
    relative = f"{run['id']}/{name}"
    artifact = next((row for row in job["artifacts"] if row["path"] == relative), None)
    if not artifact or path.is_symlink():
        raise FileNotFoundError
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != artifact["sha256"]:
        raise ValueError("試跑影像內容已變更")
    return data


def recorded_case_artifacts(case_store, case, run):
    from investigation_jobs import JobStore

    relative = PurePosixPath(run.get("artifact_relative") or "")
    if len(relative.parts) != 4:
        raise ValueError("推論證據位置無效")
    directory, job_id, artifacts, run_id = relative.parts
    if (directory != "investigation_jobs" or not re.fullmatch(r"job_[a-f0-9]{20}", job_id)
            or artifacts != "artifacts" or run_id != run["id"]):
        raise ValueError("推論證據位置無效")
    store = JobStore(case_store.root)
    job = store.get(job_id)
    if job["task"] != LEGACY_TASK or not matches_profile(job, run["profile_id"]):
        raise ValueError("推論證據工作與案件不符")
    if (job["payload"].get("case_id") not in {None, case["id"]}
            or job["publication"].get("case_id") not in {None, case["id"]}):
        raise ValueError("推論證據工作與案件不符")
    original = trial_result(store, job, verify_all=True)["run"]
    if not any((row["id"], row["sha256"]) == (original["source_id"], original["image_sha256"]) for row in case["sources"]):
        raise ValueError("推論證據影像與案件不符")
    if any(run.get(key) != original.get(key) for key in ("id", "source_id", "contract_id", "profile_revision", "input_sha256", "output_sha256")):
        raise ValueError("推論結果與案件不符")
    return artifact_directory(store, job, original)


def retry(store, job, case_store, registry):
    if job["task"] != LEGACY_TASK:
        return store.retry(job["id"])
    if job["state"] not in {"failed", "cancelled", "interrupted"}:
        raise ValueError("只能重試失敗、已取消或中斷的試跑。")
    payload = job["payload"]
    source, case_id = payload["source"], payload.get("case_id")
    profile_id, revision = payload["profile_id"], payload["profile_revision"]
    if registry.get(profile_id, revision).get("archived"):
        raise ValueError("請先恢復已封存的模型")
    registry.runtime_config(profile_id, revision)
    case_store.image_path(source)
    if case_id is not None:
        case = case_store.load(case_id)
        if not any((row["id"], row["sha256"]) == (source["id"], source["sha256"]) for row in case["sources"]):
            raise ValueError("試跑原圖已變更，請重新選擇。")
    current = {"profile_id": profile_id, "profile_revision": revision, "case_id": case_id, "source": source}
    if isinstance(payload.get("reference"), dict):
        current["reference"] = payload["reference"]
    key = hashlib.sha256(json.dumps(current, sort_keys=True).encode()).hexdigest()
    return store.submit(TASK, current, key, context={"case_id": case_id, "execution_runtime_id": None}, retry_of=job["id"])


def infer(registry, profile_id, revision, source, image, artifact_root, *,
          case_id=None, reference=None, score_atol=0.001, box_atol=0.001):
    profile = registry.get(profile_id, revision)
    config = registry.runtime_config(profile_id, revision)
    if profile["asset"]["format"] == "pt":
        from yolo_attribution_worker import run_yolo_worker

        checkpoint = config.pop("model_path")
        run = run_yolo_worker("infer", runtime_id=config["runtime_id"], checkpoint=checkpoint,
                              checkpoint_sha256=profile["asset"]["sha256"], trusted=True,
                              config=config, image=image, artifact_root=artifact_root)
    else:
        runtime = Runtime(config)
        run = runtime.infer(image, artifact_root)
        config = {key: value for key, value in runtime.config.items() if key != "model_path"}
    run.update({
        "case_id": case_id, "source_id": source["id"], "source_context_id": source["sha256"],
        "source_kind": source["kind"], "profile_id": profile["id"], "profile_revision": profile["revision"],
        "profile_name": profile["name"], "profile_asset_sha256": profile["asset"]["sha256"], "config": config,
        "parity": compare_reference(run, reference, source["kind"], score_atol=score_atol, box_atol=box_atol),
    })
    if reference is not None:
        run["historical_reference"] = copy.deepcopy(reference)
    return run


def work(payload, context):
    store = FalsePositiveCaseStore(context.workspace_root)
    source = payload["source"]
    context.progress(0.1, "讀取影像與模型設定")
    image = store.image_path(source).read_bytes()
    context.progress(0.3, "試跑外部模型")
    run = infer(ExternalModelRegistry(store.root), payload["profile_id"], payload["profile_revision"],
                source, image, context.artifact_dir, case_id=payload["case_id"], reference=payload.get("reference"))
    context.progress(0.95, "保存結果與模型輸入預覽")
    return {"run": run, "source": source}


def attach_evidence(case, run, *, trial=False):
    evidence_id = "e_" + uuid.uuid4().hex[:12]
    run["evidence_id"] = evidence_id
    case.setdefault("external_runs", []).append(run)
    case.setdefault("evidence", []).append({
        "id": evidence_id, "role": "external_inference",
        "text": "外部模型試跑推論" if trial else "外部模型本機推論與完整歷史輸出比對",
        "at": run["at"], "source_id": run["source_id"], "run_id": run["id"],
        "contract_id": run["contract_id"], "parity_status": run["parity"]["status"],
    })


def write_case_run(run, directory):
    (directory / "case_run.json").write_text(
        json.dumps(public_case(run), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8",
    )


def publish(case_store, job_store, job):
    result = trial_result(job_store, job, verify_all=True)
    run, source = result["run"], result["source"]
    original = job["payload"].get("case_id")
    case_id = original or "case_" + uuid.uuid5(uuid.NAMESPACE_URL, job["id"]).hex[:16]
    run_root = artifact_directory(job_store, job, run)
    case_store.image_path(source)
    try:
        case = case_store.load(case_id)
    except KeyError:
        if original:
            raise
        case = case_store.new_case(source, "模型試跑：" + run["profile_name"], "由模型試跑建立案件")
        case["id"] = case_id
    if not any((row["id"], row["sha256"]) == (source["id"], source["sha256"]) for row in case["sources"]):
        raise ValueError("原案件影像已變更；試跑結果仍保留在「我的模型」。")
    if any(row["id"] == run["id"] for row in case.get("external_runs", [])):
        return case
    case_root = case_store.root / "external" / case_id
    case_root.mkdir(parents=True, exist_ok=True)
    destination = case_root / run["id"]
    run.update(case_id=case_id, artifact_dir=str(destination), trial_job_id=job["id"])
    attach_evidence(case, run, trial=True)
    with tempfile.TemporaryDirectory(dir=case_root) as staging:
        copied = Path(staging) / run["id"]
        shutil.copytree(run_root, copied)
        write_case_run(run, copied)
        if not destination.exists():
            os.replace(copied, destination)
        else:
            # A previous attempt can finish copying before the case save. Replace
            # its evidence metadata after confirming the immutable file content.
            for file in run_root.iterdir():
                if (destination / file.name).read_bytes() != file.read_bytes():
                    raise ValueError("案件中已存在內容不同的試跑證據")
            os.replace(copied / "case_run.json", destination / "case_run.json")
    return case_store.save(case)
