"""Worker-local, cancellable scoring jobs. Never publish an incomplete ranking."""
from __future__ import annotations

import hashlib
import threading
import uuid
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from fastapi import HTTPException
from pydantic import BaseModel, Field

import cleanlab_model_assisted as model
from cleanlab_review_store import review_identity

ACTIVE = {"queued", "running", "cancelling"}


class CreateModelJob(BaseModel, extra="forbid"):
    model_id: str = Field(min_length=1, max_length=128)
    snapshot_id: str = Field(pattern="^[a-f0-9]{64}$")
    scope: Literal["train_only", "confirmed_unsplit"]
    use_reviews: bool = False


@dataclass
class ModelJob:
    run_id: str
    request: CreateModelJob
    job_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    cancel: threading.Event = field(default_factory=threading.Event)
    state: str = "queued"
    completed_folds: int = 0
    error: dict | None = None
    summary: dict = field(default_factory=dict)

    def public(self):
        return dict(job_id=self.job_id, run_id=self.run_id, model_id=self.request.model_id,
                    snapshot_id=self.request.snapshot_id, state=self.state, completed_folds=self.completed_folds,
                    total_folds=3, error=self.error, **self.summary)


class Cancelled(Exception):
    pass


def failure(code, message, status=409):
    return HTTPException(status_code=status, detail={"code": code, "message": message, "request_id": uuid.uuid4().hex})


def stale_source():
    return failure("CLEANLAB_STALE_SOURCE", "The source or analysis changed. Run Visualize again.")


def stale_ranking():
    return failure("CLEANLAB_STALE_RANKING", "This ranking is unavailable. Train again.")


def feature_digest(raw):
    return hashlib.sha256(np.ascontiguousarray(raw)).hexdigest()


def verify_ranking(state, run_id, model_id, ranking_id, *, writing=False):
    """Called under the worker lock, including directly before a write."""
    if not ranking_id:
        raise failure("MISSING_RANKING", "Model-assisted review requires a ranking version.", 422)
    key = run_id, model_id
    ranking = state.cleanlab_model_rankings.get(key)
    features = state.raw_embeddings.get(run_id, {}).get(model_id)
    if (state.current_run_id != run_id or not ranking or ranking["ranking_id"] != ranking_id
            or features is None or feature_digest(features) != ranking["feature_digest"]):
        raise stale_ranking()
    if writing and any(job.state in ACTIVE and (job.run_id, job.request.model_id) == key
                       for job in state.cleanlab_model_jobs.values()):
        raise failure("JOB_ALREADY_RUNNING", "Wait for the current scoring job before saving.")
    return ranking


def register_model_jobs(app, has_active_job, get_store):
    base = "/api/v1/runs/{run_id}/cleanlab/model-jobs"
    state = app.state
    state.cleanlab_model_jobs = {}
    state.cleanlab_model_rankings = {}

    def find(run_id, job_id):
        job = state.cleanlab_model_jobs.get(job_id)
        if not job or job.run_id != run_id:
            raise failure("NOT_FOUND", "Model job not found.", 404)
        return job

    def run_job(job, inputs, fingerprint, generation, decisions, revisions):
        def check():
            if job.cancel.is_set():
                raise Cancelled()

        def progress(folds):
            with state.lock:
                check()
                job.completed_folds = folds

        try:
            with state.lock:
                check()
                job.state = "running"
            request = job.request
            result = model.train(inputs, request.model_id, progress=progress, check_cancelled=check)
            check()
            with state.lock:
                current = state.runs.get(job.run_id)
                raw = state.raw_embeddings.get(job.run_id, {}).get(request.model_id)
                if (not current or state.current_run_id != job.run_id or raw is None
                        or current.get("_cleanlab_label_version", 0) != generation
                        or feature_digest(raw) != fingerprint):
                    raise stale_source()
                live = review_identity(current)
                if not live or live["snapshot_id"] != request.snapshot_id:
                    raise stale_source()
                check()
                raw_count = result["candidate_count"]
                if request.use_reviews:
                    from cleanlab_export import digest
                    if get_store().list_revisions(request.snapshot_id) != revisions:
                        raise stale_ranking()
                    previous = state.cleanlab_model_rankings.get((job.run_id, request.model_id))
                    if (previous and previous["scope"] == request.scope and
                            previous["snapshot_id"] == request.snapshot_id and previous["feature_digest"] == fingerprint):
                        job.summary["previous_count"] = previous["raw_count"]
                    result["ranking_id"] = digest(["reviewed-v1", result["ranking_id"], revisions])
                    result["algorithm_version"] += "-reviewed"
                    result["candidates"] = [item for item in result["candidates"]
                                            if decisions.get(item["record_id"], {}).get("decision") in (None, "defer")]
                    for rank, item in enumerate(result["candidates"], 1):
                        item["rank"] = rank
                    result["candidate_count"] = len(result["candidates"])
                job.summary.update({k: result[k] for k in ("ranking_id", "algorithm_version", "scope",
                                    "scored_count", "excluded_by_reason", "candidate_count")})
                if request.use_reviews:
                    job.summary["raw_count"] = raw_count
                    job.summary["corrected_count"] = sum(decisions.get(rid, {}).get("decision") in
                        ("accept_suggestion", "relabel") for rid in inputs.ids)
                state.cleanlab_model_rankings[job.run_id, request.model_id] = {
                    **job.summary, "snapshot_id": request.snapshot_id, "feature_digest": fingerprint,
                    "raw_count": raw_count, "candidates": result["candidates"],
                }
                job.state = "completed"
        except Exception as exc:
            with state.lock:
                if job.cancel.is_set() or isinstance(exc, Cancelled):
                    job.state = "cancelled"
                    return
                job.state = "failed"
                if isinstance(exc, HTTPException):
                    job.error = exc.detail
                elif isinstance(exc, model.ModelInputError):
                    job.error = failure(exc.code, str(exc)).detail
                else:
                    job.error = failure("MODEL_TRAINING_FAILED", "Training failed. Check the data and retry.").detail

    @app.post(base, status_code=202)
    def create(run_id: str, request: CreateModelJob):
        with state.lock:
            if has_active_job():
                raise failure("JOB_ALREADY_RUNNING", "Wait for the active local job.")
            run = state.runs.get(run_id)
            raw = state.raw_embeddings.get(run_id, {}).get(request.model_id)
            if run is None or run_id != state.current_run_id or raw is None:
                raise stale_source()
            identity = review_identity(run)
            if not identity or identity["snapshot_id"] != request.snapshot_id:
                raise stale_source()
            try:
                decisions, revisions = get_store().snapshot_state(request.snapshot_id) if request.use_reviews else ({}, {})
                inputs = model.prepare_inputs(run, raw, identity, scope=request.scope, reviews=decisions)
            except model.ModelInputError as exc:
                problem = failure(exc.code, str(exc), 422)
                if exc.count is not None:
                    problem.detail["count"] = exc.count
                raise problem from exc
            job = ModelJob(run_id, request)
            state.cleanlab_model_jobs[job.job_id] = job
            args = (job, inputs, feature_digest(raw), run.get("_cleanlab_label_version", 0), decisions, revisions)
        threading.Thread(target=run_job, args=args, daemon=True, name="lv-label-score-" + job.job_id[:8]).start()
        return {"run_id": run_id, "job_id": job.job_id, "state": job.state}

    @app.get(base + "/{job_id}")
    def status(run_id: str, job_id: str):
        with state.lock:
            return find(run_id, job_id).public()

    @app.delete(base + "/{job_id}", status_code=202)
    def cancel(run_id: str, job_id: str):
        with state.lock:
            job = find(run_id, job_id)
            if job.state not in ACTIVE:
                raise failure("JOB_FINISHED", "This model job has finished.")
            job.cancel.set()
            job.state = "cancelling"
            return job.public()
