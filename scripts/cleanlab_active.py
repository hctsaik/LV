"""Human-gated detection rounds. Only verified returns enter a new training set."""

from collections import Counter
from datetime import datetime, timezone
from typing import Literal
import uuid

from fastapi import HTTPException
import numpy as np
from pydantic import BaseModel, Field
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

import cleanlab_audit as audit
from cleanlab_audit_api import send, readback
from cleanlab_export import digest
from cleanlab_model_assisted import ModelInputError, declared_overlap, prepare_inputs, train
from cleanlab_model_jobs import stale_source
from cleanlab_review_store import review_identity
from cleanlab_unified import file_id, build, overlays, patch, validated_files
from hybrid_sampler import hybrid_select
from safe_io import safe_open_image


class Pick(BaseModel, extra="forbid", allow_inf_nan=False):
    model_id: str = Field(min_length=1, max_length=128)
    prediction_folder: str | None = Field(default=None, max_length=4096)
    prediction_folder_grant_id: str | None = Field(default=None, max_length=256)
    budget: int = Field(default=20, ge=1, le=500)
    strategy: Literal["uncertain", "rare", "diverse"] = "diverse"
    threshold: float = Field(default=0.8, ge=0, le=1)
    retrain: bool = False


def vector(src, embed, box=None):
    if not src.current():
        raise stale_source()
    picture = safe_open_image(src.path)
    if picture is None:
        raise stale_source()
    with picture:
        if not box:
            return np.asarray(embed(picture), dtype=float)
        w, h = picture.size
        _, x, y, bw, bh = box[:5]
        left, top = max(0, int((x - bw / 2) * w)), max(0, int((y - bh / 2) * h))
        with picture.crop(
            (
                left,
                top,
                min(w, max(left + 1, round((x + bw / 2) * w))),
                min(h, max(top + 1, round((y + bh / 2) * h))),
            )
        ) as crop:
            return np.asarray(embed(crop), dtype=float)


def learn(view, sources, held, embed, model):
    records, features, groups, ids, added = [], [], [], [], []
    for row in view["images"]:
        if row["excluded"] or row["split"] != "train" or row["output_split"] != "train" or row["sha"] in held:
            continue
        src = sources[row["id"]]
        for i, b in enumerate(row["after"]):
            records.append(dict(split="train", label=str(b[0])))
            ids.append(digest([row["id"], i, b]))
            features.append(vector(src, embed, b))
            groups.append(src.sha)
            added.append(row.get("active_status") == "confirmed" and row.get("use_return", False))

    def fit(which):
        fake = dict(
            records=[records[i] for i in which],
            mode="detector",
            unit="object",
            _source_sha256=[groups[i] for i in which],
        )
        identity = dict(snapshot_id=view["snapshot_id"], record_ids={ids[i]: j for j, i in enumerate(which)})
        inputs = prepare_inputs(fake, np.asarray([features[i] for i in which]), identity, scope="train_only")
        result = train(inputs, model)
        score = float(np.mean([s["label_quality"] for s in result["scores"].values()]))
        return inputs, score

    stats = dict(before=None, after=None, incorporated=sum(added), samples=len(records))
    try:
        if any(added):
            try:
                _, stats["before"] = fit([i for i, value in enumerate(added) if not value])
            except ModelInputError:
                pass
        inputs, stats["after"] = fit(range(len(records)))
        if not any(added):
            stats["before"] = stats["after"]
        return LogisticRegression(max_iter=1000, random_state=42).fit(inputs.features, inputs.labels), stats
    except ModelInputError as exc:
        return None, dict(stats, reason=str(exc), incorporated=0)


def choose(view, srcs, request, embed):
    sources = {file_id(s.path, s.sha): s for s in srcs}
    held = {r["sha"] for r in view["images"] if r["split"] != "train" or r["output_split"] != "train"}
    finished = {
        r["sha"] for r in view["images"] if r.get("use_return") or r["excluded"] or sources[r["id"]].label_sha
    }
    completed = sum(
        bool(r.get("use_return") and r.get("active_status") == "confirmed") for r in view["images"]
    )
    counts = Counter(
        b[0] for r in view["images"] if not r["excluded"] and r["sha"] not in held for b in r["after"]
    )
    classifier, training = (
        learn(view, sources, held, embed, request.model_id) if request.retrain else (None, None)
    )
    items, features, seen = [], [], set()
    for row in sorted(view["images"], key=lambda r: r["relative"]):
        key = row["id"]
        src = sources[key]
        if src.sha in held or src.sha in finished or src.sha in seen:
            continue
        seen.add(src.sha)
        predictions = sorted(src.predictions or [], key=lambda b: -b[5])
        seeds = [list(b) for b in predictions if b[5] >= request.threshold]
        sentence = "prediction" if predictions else "none"
        label, score = (predictions[0][0], predictions[0][5]) if predictions else (None, None)
        feature = vector(src, embed, predictions[0] if predictions else None)
        if classifier is not None:
            probabilities = classifier.predict_proba(normalize([feature]))[0]
            score = float(probabilities.max())
            label = int(classifier.classes_[probabilities.argmax()])
            sentence = "crop" if predictions else "image"
        features.append(feature)
        items.append(
            dict(
                id=key,
                filename=src.path.name,
                score=score,
                label=label,
                origin=sentence,
                seeds=seeds,
                count=counts[label] if label is not None else None,
                revision=row["revision"],
            )
        )
    uncertainty = [1 - r["score"] if r["score"] is not None else -1 for r in items]
    if request.strategy == "diverse":
        indices = hybrid_select(np.asarray(features), np.asarray(uncertainty), request.budget)
    elif request.strategy == "rare":
        indices = sorted(
            range(len(items)), key=lambda i: (items[i]["count"] is None, items[i]["count"], -uncertainty[i])
        )
    else:
        indices = sorted(range(len(items)), key=lambda i: -uncertainty[i])
    return dict(
        items=[items[int(i)] for i in indices[: request.budget]],
        available=len(items),
        completed=completed,
        training=training,
        names=view["names"],
    ), sources


def register_active(app, get_store, resolve, prediction_root, loader, catalog):
    state = app.state
    base = "/api/v1/runs/{run_id}/cleanlab/active"
    state.cleanlab_round = None

    def current(run_id):
        run = state.runs.get(run_id)
        if not run or state.current_run_id != run_id or run["mode"] != "detector":
            raise stale_source()
        if run.get("_cleanlab_grants"):
            resolve(run["_cleanlab_folders"], run["_cleanlab_grants"])
        return run

    @app.post(base)
    def start(run_id: str, request: Pick):
        run = current(run_id)
        if declared_overlap(run):
            raise HTTPException(422, "Overlapping train and held-out paths · 請先修正訓練與保留集重疊的分割")
        if request.model_id not in set(catalog()):
            raise HTTPException(422, "Install the selected model · 請先安裝模型")
        store = get_store()
        view, _ = build(run, store)
        if view["blockers"]:
            raise HTTPException(422, "Resolve export conflicts first · 請先處理匯出衝突")
        snapshot = view["snapshot_id"]
        old = overlays(store, snapshot).get("@learning", {})
        paths = [s["path"] for s in run["_cleanlab_inventory"]["images"]]
        root = prediction_root(run, request, image_paths=paths) if request.prediction_folder else None
        try:
            srcs, _, _ = audit.scan(run, root, request.threshold, 0)
            embed = loader(request.model_id, keep_aspect=True, target_res=224, head="cls")
            data, sources = choose(view, srcs, request, embed)
        except (ValueError, RuntimeError, OSError, KeyError) as exc:
            raise HTTPException(
                422, "Check model, YOLO labels and prediction files · 請檢查模型、YOLO 標註與預測檔"
            ) from exc
        with state.lock:
            if current(run_id) is not run or build(run, store)[0]["version"] != view["version"]:
                raise stale_source()
            token = uuid.uuid4().hex
            history = old.get("history", [])
            record = dict(
                number=len(history) + 1,
                created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                strategy=request.strategy,
                model=request.model_id,
                threshold=request.threshold,
                completed=data["completed"],
                selected=[r["id"] for r in data["items"]],
                training=data["training"],
            )
            patch(
                store,
                snapshot,
                "@learning",
                dict(history=[*history, record], token=token),
                old.get("revision", 0),
            )
            pending = {}
            # Eligibility is shared by content, while edits belong to individual
            # source IDs. A later acceptance on another copy invalidates this pick.
            revisions = {sources[item["id"]].sha: {} for item in data["items"]}
            for row in view["images"]:
                if row["sha"] in revisions:
                    revisions[row["sha"]][row["id"]] = row["revision"]
            for item in data["items"]:
                key = item["id"]
                issue = dict(kind="active", id=key, seeds=item["seeds"], round=token)
                source = sources[key]
                pending[key] = dict(src=source, issue=issue, revisions=revisions[source.sha])
            state.cleanlab_round = (run_id, token, snapshot, request, pending)
            return dict(data, token=token, history=[*history, record][-20:])

    @app.post(base + "/{token}/{key}/{action}")
    def act(run_id: str, token: str, key: str, action: Literal["send", "read", "confirm", "cancel"]):
        with state.lock:
            run = current(run_id)
            info = state.cleanlab_round
            if not info or info[:2] != (run_id, token) or key not in info[4]:
                raise stale_source()
            _, _, snapshot, request, pending = info
            item = pending[key]
            if action == "cancel":
                del pending[key]
                return {"cancelled": True}
            src = item["src"]
            if request.prediction_folder:
                prediction_root(run, request, image_paths=[src.path])
            validated_files(run)
            store = get_store()
            saved = overlays(store, snapshot)
            if (
                not src.current()
                or saved.get("@learning", {}).get("token") != token
                or any(
                    saved.get(source_id, {}).get("revision", 0) != expected
                    for source_id, expected in item["revisions"].items()
                )
                or (review_identity(run) or {}).get("snapshot_id") != snapshot
            ):
                raise stale_source()
            args = src, run["class_names"], item["issue"], snapshot
            try:
                if action == "send":
                    if "hid" not in item:
                        item["hid"] = send(*args)
                    return dict(handoff_id=item["hid"])
                if "hid" not in item:
                    raise stale_source()
                result = readback(item["hid"], *args)
                if action == "read":
                    item["preview"] = result
                    return result
                if item.get("preview") != result:
                    raise stale_source()
                patch(
                    store,
                    snapshot,
                    key,
                    dict(
                        returned=result["boxes"],
                        use_return=True,
                        handoff=item["hid"],
                        active_status="confirmed",
                        active_round=token,
                    ),
                    item["revisions"][key],
                )
                del pending[key]
                return dict(confirmed=True)
            except (
                OSError,
                ValueError,
                KeyError,
                IndexError,
                TypeError,
                OverflowError,
                AttributeError,
            ) as exc:
                raise HTTPException(422, "Check Annotation boxes and masks · 請檢查回傳的矩形、遮罩與類別") from exc
