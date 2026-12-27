"""Immutable review checkpoints and same-condition held-out evaluation."""

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import sqlite3
from pathlib import Path
import uuid

from fastapi import HTTPException
import numpy as np
from pydantic import BaseModel, Field
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

from cleanlab_export import build_plan, ExportConflict, digest
from cleanlab_model_jobs import feature_digest, stale_source
from cleanlab_review_store import review_identity, CleanLabStoreConflict, cleanlab_database_path
from cleanlab_unified import build, file_id, overlays, validated_files
import cleanlab_selection as exchange
import cleanlab_viewer_import as viewer
from gt_pred_diff import iou_cxcywh


def ap50(gt, predictions):
    """101-point interpolated AP at 0.50 IoU, averaged over classes with test ground truth."""
    scores = []
    for label in sorted({b[0] for items in gt.values() for b in items}):
        truth = {key: [b[1:5] for b in items if b[0] == label] for key, items in gt.items()}
        total = sum(map(len, truth.values()))
        ranked = sorted(
            [
                (-b[5], key, i, b[1:5])
                for key in truth
                for i, b in enumerate(predictions[key])
                if b[0] == label
            ]
        )
        hits = []
        for _, key, _, box in ranked:
            choices = truth[key]
            best = max(((iou_cxcywh(box, b), i) for i, b in enumerate(choices)), default=(0, -1))
            hits.append(best[0] >= 0.5)
            if hits[-1]:
                choices.pop(best[1])
        tp = np.cumsum(hits)
        precision = tp / np.arange(1, len(tp) + 1)
        scores.append(
            float(np.mean([np.max(precision[tp / total >= r], initial=0) for r in np.linspace(0, 1, 101)]))
        )
    return float(np.mean(scores)) if scores else None


def assess(rows, features, index):
    active = [r for r in rows if not r["excluded"]]
    out = dict(images=len(active), samples=sum(len(r["after"]) for r in active))
    if any(
        r.get("split") in ("test", "val", "validation", "valid", "testing") and r["output_split"] == "train"
        for r in active
    ):
        return dict(out, reason="Held-out image moved to training · 保留集被移入訓練集")
    train = {r["sha"] for r in active if r["output_split"] == "train"}
    if any(r["sha"] in train for r in active if r["output_split"] != "train"):
        return dict(out, reason="Cross-split duplicate · 跨分割重複")
    if features is None:
        return dict(out, reason="Features unavailable · 缺特徵")
    by_split = defaultdict(list)
    for r in active:
        if r["output_split"] not in ("train", "test"):
            continue
        for b in r["after"]:
            i = index.get((r["id"], tuple(b[1:])))
            if i is None:
                return dict(out, reason="Re-extract features for changed boxes · 變更框需重新擷取特徵")
            by_split[r["output_split"]].append((i, b[0], r["sha"]))
    train, test = by_split["train"], by_split["test"]
    out.update(train=len(train), test=len(test))
    if len(set(t[1] for t in train)) < 2:
        return dict(out, reason="Need two training classes · 訓練類別不足")
    x = normalize(np.asarray(features, dtype=float))
    ids, y, groups = map(np.asarray, zip(*train))
    tx = x[ids]
    # Nearest neighbor agreement, leaving out every copy of the query image.
    matches = []
    for start in range(0, len(tx), 128):
        sim = tx[start : start + 128] @ tx.T
        sim[groups[start : start + 128, None] == groups[None, :]] = -np.inf
        if not np.isfinite(sim.max(axis=1)).all():
            return dict(out, reason="Insufficient groups · 原圖群組不足")
        matches.extend((y[sim.argmax(axis=1)] == y[start : start + 128]).tolist())
    out.update(separation=float(np.mean(matches)), candidates=matches.count(False))
    if not test:
        return dict(out, reason="No independent test split · 缺獨立測試集")
    test_ids, test_y, _ = zip(*test)
    clf = LogisticRegression(max_iter=1000, random_state=0).fit(tx, y)
    predictions = clf.predict(x[list(test_ids)])
    return dict(out, accuracy=float(np.mean(predictions == np.array(test_y))))


def compare(a, b):
    changes = []
    for key in sorted(a["rows"].keys() | b["rows"].keys()):
        left, right = a["rows"].get(key), b["rows"].get(key)
        kinds = []
        if not left or not right or left["excluded"] != right["excluded"]:
            kinds.append("removed" if not right or right["excluded"] else "added")
        if left and right:
            if left["output_split"] != right["output_split"]:
                kinds.append("split")
            x, y = left["after"], right["after"]
            # A reordered annotation file must not produce a spurious label or geometry change.
            old, new = Counter(map(tuple, x)), Counter(map(tuple, y))
            common = old & new
            removed, added = list((old - common).elements()), list((new - common).elements())
            if not left["excluded"] and not right["excluded"]:
                if len(x) != len(y):
                    kinds.append("box_added" if len(x) < len(y) else "box_removed")
                if removed and added:
                    old_coords, new_coords = Counter(b[1:] for b in removed), Counter(b[1:] for b in added)
                    if old_coords & new_coords or Counter(b[0] for b in removed) != Counter(
                        b[0] for b in added
                    ):
                        kinds.append("label")
                    if old_coords != new_coords:
                        kinds.append("geometry")
        if kinds:
            changes.append(
                dict(
                    relative=(right or left)["relative"],
                    kinds=kinds,
                    before=left and [left["output_split"], left["after"]],
                    after=right and [right["output_split"], right["after"]],
                )
            )
    same = a["conditions"] == b["conditions"] and a["test"] == b["test"]
    metrics = [a["metrics"], b["metrics"]]
    comparable = same and all("accuracy" in m for m in metrics)
    return dict(
        changes=changes,
        metrics=metrics,
        conditions=[a["conditions"], b["conditions"]],
        comparable=comparable,
        reason=""
        if comparable
        else (
            "Different test set, features or settings · 測試集、特徵或設定不同"
            if not same
            else next((m["reason"] for m in metrics if "reason" in m), "Insufficient data")
        ),
        map_comparable=same
        and all(
            m.get("map50") is not None and not m.get("reason", "").startswith(("Cross-split", "Held-out"))
            for m in metrics
        ),
    )


class Guard(BaseModel, extra="forbid"):
    token: str = Field(pattern="^[0-9a-f]{64}$")


class Save(Guard):
    name: str = Field(min_length=1, max_length=80)
    model_id: str = Field(min_length=1, max_length=128)


class ViewerSync(BaseModel, strict=True, extra="forbid"):
    evidence: dict
    commit: bool
    expected_revision: exchange.Fingerprint | None = None


def _has_table(db, table):
    return db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)
    ).fetchone() is not None


def _bind_viewer_sources(db, source, batch_id, identities, commit):
    # The portable LV decision contains predictions but not the Viewer run
    # settings. Bind those, and the full membership, on first delivery.
    if commit:
        db.execute("""CREATE TABLE IF NOT EXISTS cleanlab_viewer_sources(
            source TEXT, task TEXT, batch TEXT, fingerprint TEXT,
            PRIMARY KEY(source, task))""")
    elif not _has_table(db, "cleanlab_viewer_sources"):
        return
    for task, fingerprint in identities.items():
        existing = db.execute(
            "SELECT batch,fingerprint FROM cleanlab_viewer_sources WHERE source=? AND task=?",
            (source, task),
        ).fetchone()
        if existing is not None:
            if tuple(existing) != (batch_id, fingerprint):
                raise stale_source()
        elif commit:
            db.execute(
                "INSERT INTO cleanlab_viewer_sources VALUES(?,?,?,?)",
                (source, task, batch_id, fingerprint),
            )


def register_versions(app, current, get_store):
    base = "/api/v1/runs/{run_id}/cleanlab/versions"
    state = app.state

    def scope(run):
        identity = review_identity(run)
        inv = run.get("_cleanlab_inventory")
        if not identity or not inv:
            raise stale_source()
        snap = identity["snapshot_id"]
        return snap, digest([snap, inv["files"], run.get("class_names"), list(map(str, inv["roots"]))])

    def attach(db):
        db.execute(
            "ATTACH DATABASE ? AS audit", (str(cleanlab_database_path().with_name("cleanlab_audit.sqlite3")),)
        )
        db.execute("""CREATE TABLE IF NOT EXISTS audit.dispositions(
            snapshot TEXT, issue TEXT, decision TEXT NOT NULL, revision INTEGER NOT NULL,
            PRIMARY KEY(snapshot, issue))""")

    def triage(db, snapshot):
        return {
            key: [decision, rev]
            for key, decision, rev in db.execute(
                "SELECT issue,decision,revision FROM audit.dispositions WHERE snapshot=?", (snapshot,)
            )
        }

    def timeline(db, source, snapshot):
        db.execute("""CREATE TABLE IF NOT EXISTS cleanlab_versions(
            source TEXT, id INTEGER, name TEXT, created TEXT, body TEXT, checksum TEXT,PRIMARY KEY(source,id))""")
        versions = [
            dict(r)
            for r in db.execute(
                "SELECT id,name,created FROM cleanlab_versions WHERE source=? ORDER BY id", (source,)
            )
        ]
        heads = dict(
            db.execute("SELECT record_id,revision FROM review_heads WHERE snapshot_id=?", (snapshot,))
        )
        extras = dict(db.execute("SELECT image,revision FROM cleanset_edits WHERE snapshot=?", (snapshot,)))
        return dict(
            versions=versions, token=digest([source, len(versions), heads, extras, triage(db, snapshot)])
        )

    def fetch(db, source, number):
        r = db.execute(
            "SELECT body,checksum FROM cleanlab_versions WHERE source=? AND id=?", (source, number)
        ).fetchone()
        if not r or digest([source, number, r[0]]) != r[1]:
            raise HTTPException(409, "Version unavailable · 版本不存在或損毀")
        return json.loads(r[0])

    def capture(run_id, run, store, snapshot, model_id, staged=None):
        reviews, heads = store.snapshot_state(snapshot)
        edits = overlays(store, snapshot) if staged is None else staged
        ids = review_identity(run)["record_ids"]
        if run["mode"] == "detector":
            view, _ = build(run, store, staged_edits=edits)
            if view["blockers"]:
                raise HTTPException(422, "Resolve export conflicts before saving · 請先處理匯出衝突")
            rows = view["images"]
        else:
            try:
                plan = build_plan(run, store)
            except ExportConflict as exc:
                raise stale_source() from exc
            rows = []
            for row in plan.rows:
                i = ids[row["record_id"]]
                rows.append(
                    dict(
                        id=row["record_id"],
                        relative=row["split"] + "/" + row["original_label"] + "/" + row["filename"],
                        sha=run["_source_sha256"][i],
                        excluded=row["action"] == "exclude_image",
                        output_split=row["split"],
                        after=[[row["output_label"]]] if row["output_label"] else [],
                    )
                )
        index = {}
        for rid, i in ids.items():
            key = (
                rid
                if run["mode"] == "classifier"
                else file_id(Path(run["image_paths"][i]), run["_source_sha256"][i])
            )
            address = (key, tuple(run["records"][i].get("bbox") or []))
            index[address] = i if address not in index else None
        features = state.raw_embeddings.get(run_id, {}).get(model_id)
        from cleanlab_model_assisted import declared_overlap

        shared_paths = declared_overlap(run)
        metrics = assess(rows, None if shared_paths else features, index)
        if shared_paths:
            metrics["reason"] = "Cross-split paths in data.yaml · 訓練與保留集路徑重疊"
        test = {r["id"]: r["after"] for r in rows if not r["excluded"] and r["output_split"] == "test"}
        held = {
            r["id"]: [r["output_split"], r["after"]]
            for r in rows
            if not r["excluded"] and r["output_split"] in ("val", "valid", "validation", "test", "testing")
        }
        audit = state.cleanlab_scan
        if test and run["mode"] == "detector" and audit and audit[0] == run_id and audit[2] == snapshot:
            preds = {file_id(s.path, s.sha): s.predictions for s in audit[3] if s.prediction_sha}
            if test.keys() <= preds.keys() and all(src.current() for src in audit[3]):
                metrics.update(map50=ap50(test, preds), prediction_id=digest({k: preds[k] for k in test}))
        conditions = dict(
            model=model_id,
            features=feature_digest(features) if features is not None else None,
            method="L2 + logistic C=1 · nearest other image · v1",
            sklearn=sklearn.__version__,
        )
        return dict(
            rows={r["id"]: r for r in rows},
            heads=heads,
            edits=edits,
            reviews=reviews,
            conditions=conditions,
            test=digest(held),
            metrics=metrics,
        )

    @app.get(base)
    def list_versions(run_id: str):
        run = current(run_id)
        snapshot, source = scope(run)
        store = get_store()
        overlays(store, snapshot)
        with store._connect() as db:
            attach(db)
            return dict(timeline(db, source, snapshot), detector=run["mode"] == "detector")

    def persist(db, source, number, name, run, body):
        manifest = None
        if run["mode"] == "detector" and all("has_label" in r for r in body["rows"].values()):
            manifest = exchange.selection(run, body, number)
            body["revision"] = manifest["revision"]
        raw = json.dumps(body, allow_nan=False)
        db.execute(
            "INSERT INTO cleanlab_versions VALUES(?,?,?,?,?,?)",
            (source, number, name, datetime.now(timezone.utc).isoformat(timespec="seconds"),
             raw, digest([source, number, raw])),
        )
        return manifest

    def invalidate(run_id):
        state.image_quality = None
        state.cleanlab_scan = None
        state.cleanlab_round = None
        for key in list(state.cleanlab_model_rankings):
            if key[0] == run_id:
                state.cleanlab_model_rankings.pop(key)

    def detector(run_id):
        run = current(run_id)
        if run["mode"] != "detector":
            raise HTTPException(422, "Detector version required · 請選擇偵測資料集版本")
        validated_files(run)
        return run

    @app.get(base + "/{number}/selection")
    def export_selection(run_id: str, number: int):
        run = detector(run_id)
        snapshot, source = scope(run)
        with get_store()._connect() as db:
            attach(db)
            overlays(get_store(), snapshot)
            timeline(db, source, snapshot)
            exchange.init_log(db)
            body = fetch(db, source, number)
            return dict(exchange.selection(run, body, number), batches=exchange.history(db, source, number))

    def apply_batch(db, run_id, run, store, batch=None, sync=None):
        from cleanlab_model_assisted import declared_overlap

        snapshot, source = scope(run)
        if sync is not None and not _has_table(db, "cleanlab_versions"):
            raise HTTPException(409, "Save a baseline first · 請先儲存基準版本")
        attach(db)
        overlays(store, snapshot)  # Initialize the shared overlay table before taking the write lock.
        preview = sync is not None and not sync.commit
        db.execute("BEGIN" if preview else "BEGIN IMMEDIATE")
        edits = overlays(store, snapshot)
        number = len(timeline(db, source, snapshot)["versions"])
        if not preview:
            exchange.init_log(db)
        has_log = _has_table(db, "cleanlab_selection_log")
        if sync is not None:
            if not number:
                raise HTTPException(409, "Save a baseline first · 請先儲存基準版本")
            try:
                task_id, tasks, identities = viewer.live_tasks(sync.evidence)
                _bind_viewer_sources(db, source, task_id, identities, sync.commit)
                # A replay after restart must use its original baseline, even
                # when the previous commit has already advanced the current head.
                old = db.execute(
                    "SELECT base FROM cleanlab_selection_log WHERE source=? AND task=? LIMIT 1",
                    (source, task_id),
                ).fetchone() if has_log else None
                base_number = old[0] if old else number
                body = fetch(db, source, base_number)
                manifest = exchange.selection(run, body, base_number)
                if not old and sync.expected_revision not in (None, manifest["revision"]):
                    raise stale_source()
                original = None
                if base_number > 1 and has_log and any(
                    t["run"]["sourceVersion"] not in (f"S{base_number}", manifest["revision"])
                    for t in tasks.values()
                ) and _has_table(db, "cleanlab_viewer_sources"):
                    # Rebase S1 evidence only across an unbroken chain of live
                    # Viewer commits. Manual snapshots and restores break it.
                    chain = db.execute(
                        """SELECT count(DISTINCT l.base) FROM cleanlab_selection_log l
                           WHERE l.source=? AND l.base>=1 AND l.base<? AND l.result=l.base+1
                           AND EXISTS (SELECT 1 FROM cleanlab_viewer_sources v
                                       WHERE v.source=l.source AND v.batch=l.task)""",
                        (source, base_number),
                    ).fetchone()[0]
                    if chain == base_number - 1:
                        original = exchange.selection(run, fetch(db, source, 1), 1)
                batch, images = viewer.live_batch(task_id, tasks, manifest, original)
            except (KeyError, IndexError, AttributeError, TypeError, ValueError, OverflowError, OSError) as exc:
                raise HTTPException(422, "Invalid Viewer evidence · 請核對來源、版本與人工決定") from exc

        def response(receipt, changed=False):
            if sync is None:
                return receipt, changed
            status = "applied" if receipt["applied"] else "pending"
            if preview and changed:
                status = "ready"
            return dict(status=status, number=receipt["number"], revision=receipt["revision"],
                        batch=batch.task_id, items=images), changed and not preview

        previous = exchange.replay(db, source, batch) if has_log else None
        if sync is not None and sync.expected_revision is not None:
            if sync.expected_revision not in (manifest["revision"], previous and previous["revision"]):
                raise stale_source()
        if previous is not None:
            return response(previous)
        if sync is not None and base_number != number:
            raise stale_source()
        if declared_overlap(run):
            raise HTTPException(422, "Overlapping splits · 訓練與保留集路徑重疊")
        if sync is None:
            body = fetch(db, source, number)
            manifest = exchange.selection(run, body, number)
        # A ranking request changes @learning, not the reviewed dataset.
        def image_edits(values):
            return {k: v for k, v in values.items() if k != "@learning"}

        if (image_edits(edits) != image_edits(body["edits"])
                or store.snapshot_state(snapshot)[1] != body["heads"]
                or triage(db, snapshot) != body["triage"]):
            raise stale_source()
        updates = exchange.stage(manifest, body, batch, edits)
        result = dict(applied=False, number=number, revision=manifest["revision"])
        if preview:
            return response(result, bool(updates))
        if updates:
            # Compute the complete next snapshot before publishing any edits.
            following = capture(run_id, run, store, snapshot, body["conditions"]["model"], edits | updates)
            following.update(parent=manifest["revision"], accepted_batch=digest(batch.model_dump(mode="json")),
                             triage=body["triage"])
            for key, update in updates.items():
                if following["rows"][key]["after"] != update["returned"]:
                    raise stale_source()
                extra = {k: v for k, v in update.items() if k != "revision"}
                db.execute("INSERT OR REPLACE INTO cleanset_edits VALUES(?,?,?,?)",
                           (snapshot, key, json.dumps(extra, allow_nan=False), update["revision"]))
            saved = persist(db, source, number + 1, f"Review V{number}", run, following)
            result = dict(
                applied=True, number=number + 1, revision=saved["revision"],
                mapping=exchange.correspondence(manifest, saved, batch),
            )
        if detector(run_id) is not run or scope(run) != (snapshot, source):
            raise stale_source()
        exchange.record(db, source, batch, number, result)
        return response(result, bool(updates))

    def transaction(run_id, *, batch=None, sync=None):
        store = get_store()
        with state.lock, store._lock:
            run = detector(run_id)
            try:
                with store._connect() as db, db:
                    result, changed = apply_batch(db, run_id, run, store, batch, sync)
            except sqlite3.Error as exc:
                raise HTTPException(503, "Could not save review · 儲存失敗，請保留原檔重試") from exc
            if changed:
                invalidate(run_id)
            return result

    @app.post(base + "/selection")
    def import_selection(run_id: str, batch: exchange.Batch):
        return transaction(run_id, batch=batch)

    @app.post(base + "/viewer-sync")
    def sync_viewer(run_id: str, request: ViewerSync):
        return transaction(run_id, sync=request)

    @app.get(base + "/{left}/{right}")
    def difference(run_id: str, left: int, right: int):
        snapshot, source = scope(current(run_id))
        with get_store()._connect() as db:
            attach(db)
            timeline(db, source, snapshot)
            return compare(fetch(db, source, left), fetch(db, source, right))

    def write(run_id, request, target=None):
        store = get_store()
        with state.lock, store._lock:
            run = current(run_id)
            snapshot, source = scope(run)
            overlays(store, snapshot)
            with store._connect() as db, db:
                attach(db)
                db.execute("BEGIN IMMEDIATE")
                old = overlays(store, snapshot)
                data = timeline(db, source, snapshot)
                if data["token"] != request.token:
                    raise stale_source()
                number = len(data["versions"]) + 1
                if target is None:
                    name = request.name.strip()
                    if not name:
                        raise HTTPException(422, "Enter a version name")
                    body = capture(run_id, run, store, snapshot, request.model_id)
                else:
                    validated_files(run)
                    body = fetch(db, source, target)
                    name = f"Restore V{target}"
                    live, heads = store.snapshot_state(snapshot)
                    for rid, rev in list(heads.items()):
                        if rev == body["heads"].get(rid, 0):
                            continue
                        try:
                            _, heads[rid] = store.restore(
                                snapshot_id=snapshot,
                                record_id=rid,
                                expected_revision=rev,
                                target_revision=body["heads"].get(rid, 0),
                                operation_id=uuid.uuid4().hex,
                                original_label=live.get(rid, {}).get("original_label", ""),
                                transaction=db,
                            )
                        except CleanLabStoreConflict as exc:
                            raise stale_source() from exc
                    body["heads"] = heads
                    previous = triage(db, snapshot)
                    for key in previous.keys() | body["triage"].keys():
                        decision = body["triage"].get(key, ["pending"])[0]
                        revision = previous.get(key, ["pending", 0])[1]
                        db.execute(
                            "INSERT OR REPLACE INTO audit.dispositions VALUES(?,?,?,?)",
                            (snapshot, key, decision, revision + 1),
                        )
                    for key in old.keys() | body["edits"].keys():
                        extra = {k: v for k, v in body["edits"].get(key, {}).items() if k != "revision"}
                        revision = old.get(key, {}).get("revision", 0) + 1
                        db.execute(
                            "INSERT OR REPLACE INTO cleanset_edits VALUES(?,?,?,?)",
                            (snapshot, key, json.dumps(extra), revision),
                        )
                        body["edits"][key] = dict(extra, revision=revision)
                body["triage"] = triage(db, snapshot)
                if run["mode"] == "detector":
                    body["restored_from"] = body.get("revision") if target is not None else None
                    if target is not None:
                        body.pop("accepted_batch", None)
                    body["parent"] = fetch(db, source, number - 1).get("revision") if number > 1 else None
                persist(db, source, number, name, run, body)
                result = dict(timeline(db, source, snapshot), detector=run["mode"] == "detector")
            if target is not None:
                invalidate(run_id)
            return result

    @app.post(base)
    def save(run_id: str, request: Save):
        return write(run_id, request)

    @app.post(base + "/{number}/restore")
    def restore(run_id: str, number: int, request: Guard):
        return write(run_id, request, number)
