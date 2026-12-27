from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from react_web_shell import create_app


def fixture_builder(request: dict, *, progress=None) -> dict:
    if progress:
        progress(100, 100, "Fixture Normal Bank ready")
    return {
        "meta": {
            "model": request["model_id"],
            "target_res": 224,
            "score_mode": "patch",
            "object_source": "yolo",
            "patch_dim": 3,
            "obj_dim": 2,
            "n_objects": 5,
            "label_semantic": "object",
            "embedding_recipe": {"model_id": request["model_id"], "checkpoint_id": "fixture-sha"},
        },
        "bank_vectors": np.asarray([[1, 0, 0], [0, 1, 0]], dtype=np.float32),
        "projection": {
            "mean": np.asarray([0, 0], dtype=np.float32),
            "components": np.asarray([[1, 0], [0, 1]], dtype=np.float32),
            "ref_coords": np.asarray([[0, 0], [1, 0], [0, 1]], dtype=np.float32),
            "good_obj_emb": np.asarray([[1, 0], [0, 1]], dtype=np.float32),
            "tau": 0.25,
            "l2norm": False,
        },
        "fewshot": [{"stem": "sample", "bbox": [0.1, 0.1, 0.8, 0.8], "label": "good", "verdict": "good"}],
        "head": None,
        "built_at": 1_798_000_000.0,
        "summary": {
            "n_images": 5,
            "n_objects": 5,
            "has_normal_bank": True,
            "has_head": False,
            "head_status": "只做異常偵測(不分種類)",
            "eligible_classes": [],
        },
    }


def wait_for_job(client: TestClient, job_id: str) -> dict:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        result = client.get(f"/api/v1/anomaly/jobs/{job_id}").json()
        if result["state"] not in {"queued", "running", "cancelling"}:
            return result
        time.sleep(0.02)
    raise AssertionError("anomaly model job did not finish")


def make_app(monkeypatch, tmp_path: Path, *, anomaly_scorer=None, anomaly_model_builder=fixture_builder) -> TestClient:
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("LV_CASES_DIR", str(tmp_path / "cases"))
    return TestClient(create_app(
        model_catalog=lambda: ["fixture-model"],
        model_loader=lambda _model: lambda _path: np.zeros(2, dtype=np.float32),
        anomaly_model_builder=anomaly_model_builder,
        anomaly_scorer=anomaly_scorer,
    ))


def wait_for_score_job(client: TestClient, job_id: str) -> dict:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        result = client.get(f"/api/v1/anomaly/score-jobs/{job_id}").json()
        if result["state"] not in {"queued", "running", "cancelling"}:
            return result
        time.sleep(0.02)
    raise AssertionError("anomaly scoring job did not finish")


def wait_for_selection_job(client: TestClient, response) -> dict:
    assert response.status_code == 202, response.text
    job_id = response.json()["job_id"]
    for _ in range(250):
        job = client.get(f"/api/v1/anomaly/selection/jobs/{job_id}").json()
        if job["state"] not in {"queued", "running"}:
            assert job["state"] == "completed", job
            return job["result"]
        time.sleep(0.02)
    raise AssertionError("selection job did not finish")


def test_anomaly_missing_yolo_has_retryable_source_error(monkeypatch, tmp_path: Path):
    from PIL import Image

    train = tmp_path / "training"
    train.mkdir()
    Image.new("RGB", (24, 24), "green").save(train / "unlabeled.png")
    with make_app(monkeypatch, tmp_path, anomaly_model_builder=None) as worker:
        created = worker.post("/api/v1/anomaly/models/jobs", json={
            "train_folders": [str(train)], "model_id": "fixture-model", "object_source": "yolo",
        })
        assert created.status_code == 202, created.text
        job = wait_for_job(worker, created.json()["job_id"])
        assert job["state"] == "failed"
        assert job["error"]["code"] == "ANOMALY_MISSING_YOLO"
        assert "改用整張影像" in job["error"]["message"]
        assert str(train) not in job["error"]["message"]


def test_anomaly_bank_build_save_and_fresh_worker_load(monkeypatch, tmp_path: Path):
    train = tmp_path / "training"
    train.mkdir()
    with make_app(monkeypatch, tmp_path) as first_worker:
        created = first_worker.post("/api/v1/anomaly/models/jobs", json={
            "train_folders": [str(train)],
            "model_id": "fixture-model",
            "score_mode": "patch",
            "target_res": 224,
            "sample_n": 64,
            "label_semantic": "object",
            "n_min": 8,
            "object_source": "yolo",
        })
        assert created.status_code == 202, created.text
        job = wait_for_job(first_worker, created.json()["job_id"])
        assert job["state"] == "completed", job
        built = job["result"]
        assert built["summary"]["has_normal_bank"] is True
        assert str(tmp_path) not in str(job)
        model_output = tmp_path / "exported_bank"
        model_output.mkdir()
        export_route = f"/api/v1/anomaly/models/{built['model_id']}/export"
        assert first_worker.post(export_route, json={"folder": str(train)}).status_code == 422
        exported = first_worker.post(export_route, json={"folder": str(model_output)})
        assert exported.status_code == 201, exported.text
        bank_folder = model_output / exported.json()["folder_name"]
        assert {path.name for path in bank_folder.iterdir()} == {"bank.npz", "projection.npz", "meta.json", "fewshot.json", "manifest.json"}
        assert first_worker.post(export_route, json={"folder": str(model_output)}).status_code == 409
        assert first_worker.get("/api/v1/anomaly/models").json()["items"][0]["saved"] is False
        model_id = built["model_id"]

        saved = first_worker.post(f"/api/v1/anomaly/models/{model_id}/save")
        assert saved.status_code == 200, saved.text
        assert saved.json()["model"]["saved"] is True
        assert saved.json()["model"]["default_model_location"].endswith("/anomaly_model")
        model_dir = tmp_path / "cache" / "react_anomaly_models" / model_id
        assert {"bank.npz", "projection.npz", "fewshot.json", "meta.json", "manifest.json"} <= {
            path.name for path in model_dir.iterdir()
        }

    # A new FastAPI worker has no in-memory model arrays; the saved package is enough to reopen it.
    with make_app(monkeypatch, tmp_path) as reopened_worker:
        listed = reopened_worker.get("/api/v1/anomaly/models").json()["items"]
        assert [item["model_id"] for item in listed] == [model_id]
        assert listed[0]["active"] is False
        loaded = reopened_worker.post("/api/v1/anomaly/models/load", json={"model_id": model_id})
        assert loaded.status_code == 200, loaded.text
        assert loaded.json()["model"]["source"] == "loaded"
        assert loaded.json()["model"]["meta"] == built["meta"]
        by_dataset = reopened_worker.post("/api/v1/anomaly/models/load", json={"training_folder": str(train)})
        assert by_dataset.status_code == 200, by_dataset.text
        assert by_dataset.json()["model"]["model_id"] == model_id
        assert str(train) not in by_dataset.text
        assert reopened_worker.get("/api/v1/anomaly/models").json()["items"][0]["active"] is True

    (model_dir / "bank.npz").unlink()
    with make_app(monkeypatch, tmp_path) as damaged_worker:
        rejected = damaged_worker.post("/api/v1/anomaly/models/load", json={"model_id": model_id})
        assert rejected.status_code == 422
        assert "不完整" in rejected.json()["message"]


def test_anomaly_model_rejects_unknown_model_without_creating_job(monkeypatch, tmp_path: Path):
    with make_app(monkeypatch, tmp_path) as client:
        response = client.post("/api/v1/anomaly/models/jobs", json={
            "train_folders": [str(tmp_path)],
            "model_id": "not-installed",
        })
        assert response.status_code == 422
        assert client.get("/api/v1/anomaly/models").json()["items"] == []


def test_anomaly_imports_existing_streamlit_bank_and_keeps_original(monkeypatch, tmp_path: Path):
    from anomaly_bank_store import save_bank

    legacy = tmp_path / "streamlit-bank"
    bundle = fixture_builder({"model_id": "fixture-model"})
    meta = {key: value for key, value in bundle["meta"].items() if key not in {"object_source", "label_semantic"}}
    save_bank(legacy, vectors=bundle["bank_vectors"], projection=bundle["projection"], meta=meta, fewshot=bundle["fewshot"])
    before = {file.name: file.read_bytes() for file in legacy.iterdir()}
    with make_app(monkeypatch, tmp_path) as client:
        response = client.post("/api/v1/anomaly/models/import", json={"folder": str(legacy)})
        assert response.status_code == 201, response.text
        loaded = response.json()["model"]
        assert loaded["saved"] and loaded["summary"]["has_normal_bank"]
        assert loaded["meta"]["object_source"] == "yolo"
        assert loaded["meta"]["label_semantic"] == "object"
        assert str(legacy) not in response.text
    with make_app(monkeypatch, tmp_path) as next_worker:
        response = next_worker.post("/api/v1/anomaly/models/load", json={"model_id": loaded["model_id"]})
        assert response.status_code == 200, response.text
    assert before == {file.name: file.read_bytes() for file in legacy.iterdir()}


def test_anomaly_build_accepts_legacy_one_stage_and_560_resolution(monkeypatch, tmp_path: Path):
    requests = []

    def builder(request, *, progress):
        requests.append(request)
        return fixture_builder(request, progress=progress)

    with make_app(monkeypatch, tmp_path, anomaly_model_builder=builder) as client:
        response = client.post("/api/v1/anomaly/models/jobs", json={
            "train_folders": [str(tmp_path)], "model_id": "fixture-model", "mode": "one_stage", "target_res": 560,
        })
        assert response.status_code == 202, response.text
        assert wait_for_job(client, response.json()["job_id"])["state"] == "completed"
    assert requests[0]["mode"] == "one_stage"
    assert requests[0]["target_res"] == 560


def test_training_selection_rebuilds_against_matching_objects(monkeypatch, tmp_path: Path):
    from PIL import Image
    import anomaly_tool
    import bootstrap_cluster
    import object_eval

    train = tmp_path / "training"
    train.mkdir()
    paths = [train / f"example_{index}.png" for index in range(3)]
    rows = np.asarray([[1, 0], [0, 1], [-1, 0]], dtype=np.float32)
    for path in paths:
        Image.new("RGB", (32, 24), "white").save(path)
    monkeypatch.setattr(object_eval, "list_images", lambda _root: list(paths))
    monkeypatch.setattr(anomaly_tool, "_object_embeddings", lambda meta, *_args, **_kwargs:
                        rows[[int(row["image_path"].stem.rsplit("_", 1)[1]) for row in meta]])
    monkeypatch.setattr(bootstrap_cluster, "cluster_objects", lambda matrix: {
        "candidate_mask": np.zeros(len(matrix), dtype=bool), "normal_mask": np.ones(len(matrix), dtype=bool),
    })
    args = {"train_folders": [str(train)], "model_id": "fixture-model", "score_mode": "object", "object_source": "whole_image"}
    with make_app(monkeypatch, tmp_path, anomaly_model_builder=None) as client:
        raised = client.post("/api/v1/anomaly/models/jobs", json=args)
        original = wait_for_job(client, raised.json()["job_id"])
        assert original["state"] == "completed", original
        model = original["result"]
        assert model["training_available"] and model["training_confirmed"] == {}
        model_id = model["model_id"]
        plot = client.get(f"/api/v1/anomaly/models/{model_id}/training/projection")
        assert plot.status_code == 200, plot.text
        assert plot.json()["total"] == 3 and str(train) not in plot.text
        preview = client.get(f"/api/v1/anomaly/models/{model_id}/training/objects/1/preview.jpg")
        assert preview.status_code == 200 and preview.headers["content-type"] == "image/jpeg"
        invalid = client.post("/api/v1/anomaly/models/jobs", json=args | {"training_model_id": model_id, "confirmed": {"99": "good"}})
        assert invalid.status_code == 422
        paths.reverse()
        rebuilt = client.post("/api/v1/anomaly/models/jobs", json=args | {"training_model_id": model_id, "confirmed": {"0": "good", "1": "bad"}})
        assert rebuilt.status_code == 202, rebuilt.text
        latest = wait_for_job(client, rebuilt.json()["job_id"])
        assert latest["state"] == "completed", latest
        assert latest["result"]["training_confirmed"] == {"2": "good", "1": "bad"}
        # Both model versions remain available for side-by-side review.
        assert latest["model_id"] != model_id
        original_plot = client.get(f"/api/v1/anomaly/models/{model_id}/training/projection")
        assert original_plot.status_code == 200
        assert original_plot.json() == plot.json()
        assert client.get("/api/v1/anomaly/models/am_0000000000000000/training/projection").status_code == 404
        bundle = client.app.state.anomaly_models[latest["model_id"]]
        np.testing.assert_array_equal(bundle["projection"]["good_obj_emb"], rows[[0]])


def test_anomaly_batch_resumes_checkpoints_and_monitor_preserves_reviews(monkeypatch, tmp_path: Path):
    from PIL import Image
    import al_batch

    targets = tmp_path / "targets"
    targets.mkdir()
    for index in range(21):
        Image.new("RGB", (32, 32), (index, 45, 110)).save(targets / f"{index:02d}.png")
    before = {path.name: path.read_bytes() for path in targets.iterdir()}
    score_calls = []

    def scorer(records, *_):
        score_calls.append(len(records))
        return np.array([int(Path(row["image_path"]).stem) / 25 for row in records]), None, {}

    def builder(request, *, progress):
        model = fixture_builder(request, progress=progress)
        model["meta"]["object_source"] = "whole_image"
        return model

    monkeypatch.setattr(al_batch, "_score_batch", scorer)
    with make_app(monkeypatch, tmp_path, anomaly_model_builder=builder) as client:
        created = client.post("/api/v1/anomaly/models/jobs", json={"train_folders": [str(targets)], "model_id": "fixture-model"})
        model_job = wait_for_job(client, created.json()["job_id"])
        assert model_job["state"] == "completed"
        request = {"model_id": model_job["model_id"], "target_folders": [str(targets)], "k": 10, "objective": "novelty"}
        batch = wait_for_selection_job(client, client.post("/api/v1/anomaly/batch/jobs", json={**request, "resume": False}))
        assert batch["done"] and batch["objects_scored"] == 21
        assert score_calls == [20, 1]
        resumed = wait_for_selection_job(client, client.post("/api/v1/anomaly/batch/jobs", json={**request, "resume": True}))
        assert score_calls == [20, 1]
        assert resumed["candidates"] == batch["candidates"]
        assert str(targets) not in str(resumed)
        batch_root = f"/api/v1/anomaly/batch/{resumed['batch_id']}"
        assert client.get(f"{batch_root}/items/0/preview.jpg").status_code == 200
        cart = client.post(f"{batch_root}/curation", json={"indices": [0]})
        assert cart.status_code == 201 and cart.json()["total"] == 1

        monitor = client.post("/api/v1/anomaly/monitors", json={**request, "workspace_dir": str(tmp_path / "monitor")})
        assert monitor.status_code == 201, monitor.text
        monitor_root = f"/api/v1/anomaly/monitors/{monitor.json()['workspace_id']}"
        queue = wait_for_selection_job(client, client.post(f"{monitor_root}/scan"))
        assert len(queue["items"]) == 10
        item = queue["items"][0]["item_id"]
        assert client.get(f"{monitor_root}/items/0/preview.jpg").status_code == 200
        labeled = client.post(f"{monitor_root}/labels", json={"item_id": item, "decision": "good"})
        assert labeled.status_code == 200, labeled.text
        assert labeled.json()["items"][0]["human_decision"] == "good"
        queue = wait_for_selection_job(client, client.post(f"{monitor_root}/scan"))
        assert item not in {row["item_id"] for row in queue["items"]}
        assert client.get(f"{monitor_root}/profile.yaml").status_code == 200
    assert before == {path.name: path.read_bytes() for path in targets.iterdir()}


def test_anomaly_reopens_legacy_monitor_with_grants_and_preserves_its_profile(monkeypatch, tmp_path: Path):
    from PIL import Image
    import al_batch
    import al_service
    import al_workspace
    import react_web_shell
    from anomaly_bank_store import save_bank
    from object_eval import dataset_cache_dir

    targets, legacy, watch = (tmp_path / name for name in ("targets", "legacy-bank", "legacy-watch"))
    targets.mkdir()
    for index in range(12):
        Image.new("RGB", (24, 24), (index, 45, 110)).save(targets / f"{index:02d}.png")
    original = {path.name: path.read_bytes() for path in targets.iterdir()}
    bundle = fixture_builder({"model_id": "fixture-model"})
    meta = {**bundle["meta"], "object_source": "whole_image"}
    save_bank(legacy, vectors=bundle["bank_vectors"], projection=bundle["projection"], meta=meta, fewshot=bundle["fewshot"])
    al_service.init_workspace(watch, name="Old monitor", watch_folders=[str(targets)], model_dir=legacy, k=10)
    profile = watch / "profile.yaml"
    original_profile = profile.read_bytes()
    monkeypatch.setenv("NATIVEAPP_APP_ID", "lv-monitor-test")
    grants = {"target": targets, "bank": legacy, "watch": watch}

    def resolve(grant_id, app_id):
        assert app_id == "lv-monitor-test"
        return grants[grant_id]

    monkeypatch.setattr(react_web_shell, "_resolve_nativeapp_folder_grant", resolve)
    monkeypatch.setattr(al_batch, "_score_batch", lambda rows, *_: (
        np.asarray([int(Path(row["image_path"]).stem) / 20 for row in rows]), None, {},
    ))
    selected = {"target_folders": ["@nativeapp-folder:target"], "folder_grant_ids": ["target"]}
    with make_app(monkeypatch, tmp_path) as client:
        imported = client.post("/api/v1/anomaly/models/import", json={
            "folder": "@nativeapp-folder:bank", "folder_grant_id": "bank",
        })
        assert imported.status_code == 201, imported.text
        model_id = imported.json()["model"]["model_id"]
        selected["model_id"] = model_id
        existing = {**selected, "workspace_dir": "@nativeapp-folder:watch", "workspace_grant_id": "watch"}
        ungranted = client.post("/api/v1/anomaly/monitors/open", json={**selected, "workspace_dir": str(watch)})
        assert ungranted.status_code == 403
        assert client.post("/api/v1/anomaly/monitors/open", json=selected).json() == {"monitor": None}
        default = client.post("/api/v1/anomaly/monitors", json={**selected, "k": 10})
        assert default.status_code == 201, default.text
        assert (dataset_cache_dir(targets, "al_watch") / "profile.yaml").is_file()
        overlapping = client.post("/api/v1/anomaly/monitors", json={
            **selected, "workspace_dir": "@nativeapp-folder:target", "workspace_grant_id": "target",
        })
        assert overlapping.status_code == 422

    with make_app(monkeypatch, tmp_path) as client:
        assert client.post("/api/v1/anomaly/models/load", json={"model_id": model_id}).status_code == 200
        wrong = al_workspace.load_profile(watch)
        al_workspace.save_profile(watch, {**wrong, "model_dir": str(tmp_path / "unselected-bank")})
        assert client.post("/api/v1/anomaly/monitors/open", json=existing).status_code == 422
        profile.write_bytes(original_profile)
        opened = client.post("/api/v1/anomaly/monitors/open", json=existing)
        assert opened.status_code == 200, opened.text
        assert str(targets) not in opened.text
        monitor = opened.json()["monitor"]
        assert monitor["k"] == 10 and monitor["last_run"] is None
        monitor_route = f"/api/v1/anomaly/monitors/{monitor['workspace_id']}"
        scanned = wait_for_selection_job(client, client.post(f"{monitor_route}/scan"))
        assert scanned["last_run"]["new"] == len(original)
        assert scanned["last_run"]["objects_scored"] == len(original)
        assert len(scanned["items"]) == 10
        profile_download = client.get(f"{monitor_route}/profile.yaml")
        assert profile_download.status_code == 200
        assert profile_download.content == original_profile
        assert "al_profile_legacy-watch.yaml" in profile_download.headers["Content-Disposition"]
    assert profile.read_bytes() == original_profile
    assert original == {path.name: path.read_bytes() for path in targets.iterdir()}


def test_anomaly_score_rank_confirm_reapply_and_heatmap(monkeypatch, tmp_path: Path):
    import base64
    import hashlib
    from io import BytesIO
    from types import SimpleNamespace
    from zipfile import ZipFile

    from PIL import Image

    target_dir = tmp_path / "target_images"
    target_dir.mkdir()
    image_path = target_dir / "target.png"
    Image.new("RGB", (96, 64), (120, 140, 160)).save(image_path)
    monkeypatch.setenv("LV_OUTPUT_DIR", str(tmp_path / "output"))
    monkeypatch.setenv("CIM_LOG_DIR", str(tmp_path / "cim_log"))

    def scorer(request, bundle, *, progress=None):
        if progress:
            progress(90, 100, "Fixture target scores ready")
        records = [
            {"image_path": str(image_path), "bbox": [0.1, 0.1, 0.8, 0.8], "label": "part", "split": "test", "obj_index": index}
            for index in range(2)
        ]
        return {
            "records": records,
            "obj_emb": np.asarray([[0.25, 1.0], [2.0, -0.5]], dtype=np.float32),
            "scores": np.asarray([0.9, 0.1], dtype=np.float64),
            "labels": np.asarray(["bad", "good"], dtype=object),
            "ranking": [0, 1],
            "threshold": 0.5,
            "n_bad": 1,
            "auroc": None,
            "score_mode": "patch",
            "model_id": bundle["meta"]["model"],
            "model_meta": {**bundle["meta"], "model": "dinov2_vits14"},
            "model_bank_sha256": "a" * 64,
            "object_source": "yolo",
            "bank": object(),
            "skipped_count": 0,
            "fewshot_aligned": {},
            "fewshot_unmatched": 0,
            "confirmed": {},
            "contamination": float(request["contamination"]),
            "created_at": 1_798_000_000.0,
        }

    import anomaly_score
    import dino_explain
    import patch_features

    monkeypatch.setattr(
        patch_features,
        "extract_patch_grid",
        lambda _crop, **_kwargs: {"feats": np.ones((2, 3), dtype=np.float32), "grid": (1, 2)},
    )
    monkeypatch.setattr(
        anomaly_score,
        "score_object",
        lambda _feats, _grid, _bank: (0.9, np.asarray([[0.1, 0.9]], dtype=np.float32)),
    )

    def attention_fixture(request):
        values = np.asarray([[0.2, 0.7]], dtype=np.float32)
        assert request.scope == "object_crop" and request.method == "single_head" and request.head_index == 1
        assert request.crop_bbox_px != (0, 0, 96, 64)
        return SimpleNamespace(input_image=request.image, grid=values.shape, display_patch_scores=values,
                               as_dict=lambda: {"method": request.method, "head_index": request.head_index})

    monkeypatch.setattr(dino_explain, "attention_map", attention_fixture)
    monkeypatch.setattr(patch_features, "embed_objects_patch", lambda records, **kwargs: [
        {"feats": np.ones((2, 3), dtype=np.float32), "grid": (1, 2)} for _ in records
    ])

    with make_app(monkeypatch, tmp_path, anomaly_scorer=scorer) as client:
        created = client.post("/api/v1/anomaly/models/jobs", json={
            "train_folders": [str(tmp_path)],
            "model_id": "fixture-model",
            "score_mode": "patch",
            "object_source": "yolo",
        })
        assert created.status_code == 202, created.text
        model_job = wait_for_job(client, created.json()["job_id"])
        assert model_job["state"] == "completed", model_job

        scored = client.post("/api/v1/anomaly/score-jobs", json={
            "model_id": model_job["model_id"],
            "target_folders": [str(target_dir)],
            "contamination": 0.05,
        })
        assert scored.status_code == 202, scored.text
        score_job = wait_for_score_job(client, scored.json()["job_id"])
        assert score_job["state"] == "completed", score_job
        run = score_job["result"]
        assert run["n_objects"] == 2
        assert run["n_bad"] == 1
        assert str(image_path) not in str(score_job)
        run_id = run["run_id"]

        page = client.get(f"/api/v1/anomaly/runs/{run_id}/objects?verdict=bad&limit=1")
        assert page.status_code == 200, page.text
        assert page.json()["total"] == 1
        assert page.json()["items"][0]["filename"] == "target.png"
        assert str(image_path) not in page.text
        projection = client.get(f"/api/v1/anomaly/runs/{run_id}/projection?expected_revision=1&verdict=bad")
        assert projection.status_code == 200, projection.text
        plot = projection.json()
        assert plot["method"] == "fixed_reference"
        assert plot["reference"] == [[0, 0], [1, 0], [0, 1]]
        assert plot["matching"] == 1
        assert [(point["index"], point["x"], point["y"], point["matches_filter"]) for point in plot["points"]] == [
            (0, 0.25, 1.0, True), (1, 2.0, -0.5, False),
        ]
        assert str(image_path) not in projection.text and "obj_emb" not in projection.text
        assert client.get(f"/api/v1/anomaly/runs/{run_id}/projection?expected_revision=0").status_code == 409
        estimate = client.get(f"/api/v1/anomaly/runs/{run_id}/cost-curve?expected_revision=1").json()
        assert (estimate["n_good"], estimate["n_bad"], estimate["curve"]) == (0, 0, None)
        assert client.get(f"/api/v1/anomaly/runs/{run_id}/cost-curve?expected_revision=1&cost_ratio=0").status_code == 422
        ab_endpoint = "/api/v1/anomaly/method-comparison"
        method_a = client.put(f"{ab_endpoint}/A", json={"expected_revision": 1, "run_id": run_id})
        assert method_a.json()["slots"]["A"]["n_objects"] == 2
        assert client.post(ab_endpoint, json={"expected_revision": 1, "run_id": run_id}).status_code == 409
        unavailable = client.post(f"/api/v1/anomaly/runs/{run_id}/prelabel/preview", json={
            "expected_revision": 1,
            "min_conf": 0.5,
            "target_classes": [],
        })
        assert unavailable.status_code == 409
        assert unavailable.json()["code"] == "PRELABEL_HEAD_UNAVAILABLE"
        assert "分類頭" in unavailable.json()["message"]
        preview = client.get(f"/api/v1/anomaly/runs/{run_id}/objects/0/preview.jpg")
        assert preview.status_code == 200
        assert preview.headers["content-type"] == "image/jpeg"
        heatmap = client.get(f"/api/v1/anomaly/runs/{run_id}/objects/0/heatmap.png")
        assert heatmap.status_code == 200
        assert heatmap.headers["content-type"] == "image/png"
        with Image.open(BytesIO(heatmap.content)) as heatmap_image:
            assert heatmap_image.size[0] > 0 and heatmap_image.size[1] > 0
        heatmap_metadata = client.get(f"/api/v1/anomaly/runs/{run_id}/objects/0/heatmap.json")
        assert heatmap_metadata.status_code == 200
        assert heatmap_metadata.json()["grid"] == [1, 2]
        assert heatmap_metadata.json()["model_id"] == "dinov2_vits14"
        explanation = client.post(f"/api/v1/anomaly/runs/{run_id}/objects/0/explanation", json={
            "expected_revision": 1, "method": "attention", "attention_method": "single_head", "head_index": 1, "grid": True,
        })
        assert explanation.status_code == 200, explanation.text
        evidence = explanation.json()
        assert evidence["metadata"] == {"method": "single_head", "head_index": 1}
        assert base64.b64decode(evidence["overlay"]).startswith(b"\x89PNG\r\n\x1a\n")
        locked = client.post(f"/api/v1/anomaly/runs/{run_id}/objects/0/explanation", json={"expected_revision": 1, "method": "gradcam"})
        assert locked.status_code == 422 and "分類頭" in locked.json()["message"]

        predicted = wait_for_selection_job(client, client.post(f"/api/v1/anomaly/runs/{run_id}/patch-predictions/jobs", json={"expected_revision": 1}))
        assert predicted["n_images"] == 1 and predicted["n_boxes"] == 2 and str(tmp_path) not in str(predicted)
        from react_anomaly import anomaly_prediction_directory
        output = anomaly_prediction_directory(predicted["prediction_folder"].split(":", 1)[1])
        assert (output / "classes.txt").read_text() == "defect\n"
        assert all(len(line.split()) == 6 for line in (output / "labels" / "target.txt").read_text().splitlines())
        prediction_id = predicted["prediction_folder"].split(":", 1)[1]
        prediction_zip = client.get(f"/api/v1/anomaly/predictions/{prediction_id}/export.zip")
        assert prediction_zip.status_code == 200
        with ZipFile(BytesIO(prediction_zip.content)) as archive:
            assert archive.read("classes.txt").decode() == "defect\n"
            assert archive.read("labels/target.txt") == (output / "labels" / "target.txt").read_bytes()
        visual_run = {"mode": "detector", "records": [{}], "image_paths": [str(image_path)]}
        client.app.state.runs["fixture-detector"] = visual_run
        mining = client.post("/api/v1/runs/fixture-detector/prediction-mining", json={"prediction_folder": predicted["prediction_folder"]})
        assert mining.status_code == 200, mining.text
        assert mining.json()["compared"] == 1 and mining.json()["totals"]["fp"] == 1
        client.app.state.runs["fixture-detector"] = visual_run | {"image_paths": [str(tmp_path / "outside.png")]}
        assert client.post("/api/v1/runs/fixture-detector/prediction-mining", json={"prediction_folder": predicted["prediction_folder"]}).status_code == 422

        original_sha256 = hashlib.sha256(image_path.read_bytes()).hexdigest()
        curated = client.post(f"/api/v1/anomaly/runs/{run_id}/curation/items", json={
            "expected_revision": 1,
            "indices": [0],
        })
        assert curated.status_code == 201, curated.text
        assert curated.json()["added"] == 1
        assert curated.json()["items"][0]["source"] == "anomaly"
        assert curated.json()["items"][0]["score"] == 0.9
        assert curated.json()["items"][0]["sha256"] == original_sha256
        assert str(image_path) not in curated.text
        curated_good = client.post(f"/api/v1/anomaly/runs/{run_id}/curation/items", json={
            "expected_revision": 1,
            "indices": [1],
        })
        assert curated_good.status_code == 201, curated_good.text
        assert (curated_good.json()["added"], curated_good.json()["total"]) == (1, 2)
        assert curated_good.json()["items"][1]["score"] == 0.1
        archive_response = client.get("/api/v1/curation.zip")
        assert archive_response.status_code == 200
        with ZipFile(BytesIO(archive_response.content)) as archive:
            exported_images = [name for name in archive.namelist() if name.lower().endswith(".png")]
            assert len(exported_images) == 2
            assert archive.read(exported_images[0]) == archive.read(exported_images[1])
            exported_bytes = archive.read(exported_images[0])
        assert hashlib.sha256(exported_bytes).hexdigest() == original_sha256
        with Image.open(BytesIO(exported_bytes)) as exported_image:
            assert exported_image.size == (96, 64)

        reapply = client.post(f"/api/v1/anomaly/runs/{run_id}/reapply", json={
            "expected_revision": 1,
            "contamination": 0.05,
            "confirmed": {"0": "good", "1": "bad"},
        })
        assert reapply.status_code == 200, reapply.text
        assert reapply.json()["revision"] == 2
        assert reapply.json()["confirmed_count"] == 2
        assert reapply.json()["n_bad"] == 2
        assert reapply.json()["auroc"] == 0.0
        assert reapply.json()["model_bank_sha256"] == run["model_bank_sha256"]
        updated_method = {"expected_revision": 2, "run_id": run_id, "group_by_folder": True}
        method_b = client.put(f"{ab_endpoint}/B", json=updated_method)
        assert method_b.status_code == 200, method_b.text
        paired = client.post(ab_endpoint, json=updated_method)
        assert paired.status_code == 200, paired.text
        assert paired.json()["stats"]["n"] == 2 and paired.json()["stats"]["n_units"] == 1
        assert str(tmp_path) not in paired.text
        review_url = f"/api/v1/anomaly/runs/{run_id}/review-seeds"
        assert client.get(review_url + "?expected_revision=1").status_code == 409
        assert client.get(review_url + "?expected_revision=2").json() == {"lowest": [0, 1], "confirmed": [0, 1]}
        metadata_endpoint = f"/api/v1/anomaly/runs/{run_id}/method-comparison/metadata"
        metadata = client.post(metadata_endpoint, json={"expected_revision": 2, "csv_text":
            f"sha256,batch\n{original_sha256},wafer-7\nmissing,wafer-9\n"})
        assert metadata.status_code == 200, metadata.text
        assert metadata.json()["metadata"] == {"fields": ["batch"], "n_rows": 2, "n_matched_images": 1,
                                                 "n_unmatched_images": 0, "n_unmatched_rows": 1, "warnings": []}
        assert client.get(metadata_endpoint + "?expected_revision=2").json() == metadata.json()
        blocked_pair = client.post(ab_endpoint, json=updated_method | {"group_by_folder": False, "metadata_field": "batch"})
        assert blocked_pair.status_code == 200 and blocked_pair.json()["stats"]["n_units"] == 1
        assert "wafer-7" not in blocked_pair.text
        sampling_api = f"/api/v1/anomaly/runs/{run_id}/sampling"
        strategy = client.get(f"{sampling_api}?expected_revision=2&k=2&per_cluster=1")
        assert strategy.status_code == 200, strategy.text
        options = strategy.json()["options"]
        assert all(options[key] is None for key in ("novelty", "confusion", "balanced"))
        assert [row["index"] for row in options["pure"]] == [0, 1]
        references = client.get(f"/api/v1/anomaly/references/{run_id}?query=target.png").json()
        assert references["total"] == 2 and references["items"][0]["filename"] == "target.png"
        near = client.post(f"/api/v1/anomaly/runs/{run_id}/similar", json={
            "expected_revision": 2, "k": 2, "reference_run_id": run_id, "reference_index": 0,
        })
        assert near.status_code == 200, near.text
        assert [row["index"] for row in near.json()["items"]] == [1]
        selection = {"expected_revision": 2, "indices": [0, 1], "strategy": "pure"}
        sample_cart = client.post(f"{sampling_api}/curation", json=selection)
        assert sample_cart.json() == {"added": 0, "skipped": 2, "total": 2}
        sent = client.post(f"{sampling_api}/labeling", json=selection)
        assert sent.status_code == 201, sent.text
        assert sent.json()["sent"] == 1 and str(tmp_path) not in sent.text
        assert client.post(f"{sampling_api}/labeling", json=selection).status_code == 422
        assert hashlib.sha256(image_path.read_bytes()).hexdigest() == original_sha256
        stale = client.post(f"/api/v1/anomaly/runs/{run_id}/reapply", json={
            "expected_revision": 1,
            "contamination": 0.05,
            "confirmed": {},
        })
        assert stale.status_code == 409
        stale_curation = client.post(f"/api/v1/anomaly/runs/{run_id}/curation/items", json={
            "expected_revision": 1,
            "indices": [1],
        })
        assert stale_curation.status_code == 409


def test_anomaly_prelabel_preview_safe_export_and_revision_guard(monkeypatch, tmp_path: Path):
    from PIL import Image

    source = tmp_path / "source"
    source.mkdir()
    image_path = source / "target.png"
    Image.new("RGB", (96, 64), (120, 140, 160)).save(image_path)
    training = tmp_path / "training"
    training.mkdir()
    output = tmp_path / "prelabel-output"
    records = [
        {"image_path": str(image_path), "bbox": [0.5, 0.5, 0.4, 0.6], "label": "part", "split": "test", "obj_index": i}
        for i in range(2)
    ]
    embeddings = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    scores = np.asarray([0.9, 0.95], dtype=np.float64)

    def builder(request: dict, *, progress=None) -> dict:
        bundle = fixture_builder(request, progress=progress)
        bundle["head"] = {"classes": ["scratch", "stain"], "dim": 2}
        bundle["summary"].update({
            "has_head": True,
            "head_status": "能分辨瑕疵種類",
            "eligible_classes": ["scratch", "stain"],
        })
        return bundle

    def scorer(request, bundle, *, progress=None) -> dict:
        return {
            "records": records,
            "obj_emb": embeddings,
            "scores": scores,
            "labels": np.asarray(["bad", "bad"], dtype=object),
            "ranking": [1, 0],
            "threshold": 0.5,
            "n_bad": 2,
            "auroc": None,
            "score_mode": "patch",
            "model_id": bundle["meta"]["model"],
            "model_meta": bundle["meta"],
            "model_bank_sha256": "b" * 64,
            "object_source": "yolo",
            "bank": None,
            "skipped_count": 0,
            "fewshot_aligned": {},
            "fewshot_unmatched": 0,
            "confirmed": {},
            "contamination": float(request["contamination"]),
            "created_at": 1_798_000_000.0,
        }

    import dino_head

    def predict_head(_head, embeddings):
        rows = np.asarray(embeddings)
        labels = np.where(rows[:, 0] > 0, "scratch", "stain")
        confidence = np.asarray([0.91, 0.83], dtype=np.float32)
        probabilities = np.asarray([[0.91, 0.09], [0.17, 0.83]], dtype=np.float32)
        return labels, confidence, probabilities

    def gated_predict(head, embeddings, scores, *, anomaly_threshold, min_conf=0.5):
        labels, confidence, _ = predict_head(head, embeddings)
        return [
            label if score >= anomaly_threshold and conf >= min_conf else "Unknown"
            for label, conf, score in zip(labels, confidence, scores)
        ]

    monkeypatch.setattr(dino_head, "predict_head", predict_head)
    monkeypatch.setattr(dino_head, "gated_predict", gated_predict)

    with make_app(monkeypatch, tmp_path, anomaly_scorer=scorer, anomaly_model_builder=builder) as client:
        created = client.post("/api/v1/anomaly/models/jobs", json={
            "train_folders": [str(training)], "model_id": "fixture-model", "label_semantic": "defect",
        })
        model_job = wait_for_job(client, created.json()["job_id"])
        assert model_job["state"] == "completed", model_job
        model_bundle_id = model_job["result"]["model_id"]
        scored = client.post("/api/v1/anomaly/score-jobs", json={
            "model_id": model_job["model_id"],
            "target_folders": [str(source)], "contamination": 0.05,
        })
        score_job = wait_for_score_job(client, scored.json()["job_id"])
        assert score_job["state"] == "completed", score_job
        assert score_job["result"]["model_bundle_id"] == model_bundle_id
        run_id = score_job["result"]["run_id"]

        # Streamlit's _anomaly_prelabel_section uses these same two legacy-core
        # functions. Calculate its expected decisions on the exact run inputs,
        # then compare the React API's complete visible rows and exported YOLO
        # lines against that result.
        import prelabel

        legacy_decisions = prelabel.prelabel_records(
            records, embeddings, scores, {"classes": ["scratch", "stain"], "dim": 2},
            anomaly_threshold=0.5, min_conf=0.5, target_classes=["scratch"],
        )
        assert [(row["pred"], row["accept"]) for row in legacy_decisions] == [
            ("scratch", True), ("stain", False),
        ]

        preview = client.post(f"/api/v1/anomaly/runs/{run_id}/prelabel/preview", json={
            "expected_revision": 1, "min_conf": 0.5, "target_classes": ["scratch"], "limit": 1,
        })
        assert preview.status_code == 200, preview.text
        assert preview.json()["accepted"] == 1
        assert preview.json()["total"] == 2
        assert preview.json()["items"][0]["pred"] == "scratch"
        assert preview.json()["items"][0]["accept"] is True
        assert str(image_path) not in preview.text
        assert "obj_emb" not in preview.text

        complete_preview = client.post(f"/api/v1/anomaly/runs/{run_id}/prelabel/preview", json={
            "expected_revision": 1, "min_conf": 0.5, "target_classes": ["scratch"], "limit": 10,
        })
        assert complete_preview.status_code == 200, complete_preview.text
        expected_rows = [
            {
                "index": index,
                "filename": image_path.name,
                "label": "part",
                "obj_index": index,
                "bbox": record["bbox"],
                "score": float(scores[index]),
                "pred": decision["pred"],
                "confidence": decision["conf"],
                "accept": decision["accept"],
            }
            for index, (record, decision) in enumerate(zip(records, legacy_decisions))
        ]
        assert complete_preview.json()["items"] == expected_rows

        exported = client.post(f"/api/v1/anomaly/runs/{run_id}/prelabel/export", json={
            "expected_revision": 1, "min_conf": 0.5, "target_classes": ["scratch"],
            "output_dir": str(output),
        })
        assert exported.status_code == 200, exported.text
        assert exported.json()["accepted"] == exported.json()["objects"] == 1
        assert exported.json()["written"] == 1
        assert str(output) not in exported.text
        expected_lines = prelabel.to_yolo_lines(
            records, legacy_decisions, class_names=["scratch", "stain"],
        )
        assert expected_lines == {str(image_path): ["0 0.500000 0.500000 0.400000 0.600000"]}
        assert (output / "labels" / "target.txt").read_text(encoding="utf-8") == (
            "\n".join(expected_lines[str(image_path)]) + "\n"
        )
        assert (output / "classes.txt").read_text(encoding="utf-8").splitlines() == ["scratch", "stain"]
        assert list(source.iterdir()) == [image_path]

        unsafe = client.post(f"/api/v1/anomaly/runs/{run_id}/prelabel/export", json={
            "expected_revision": 1, "min_conf": 0.5, "target_classes": ["scratch"],
            "output_dir": str(source),
        })
        assert unsafe.status_code == 422
        assert unsafe.json()["code"] == "PRELABEL_EXPORT_UNSAFE"
        assert list(source.iterdir()) == [image_path]

        conflict = client.post(f"/api/v1/anomaly/runs/{run_id}/prelabel/preview", json={
            "expected_revision": 2, "min_conf": 0.5, "target_classes": ["scratch"],
        })
        assert conflict.status_code == 409
        assert conflict.json()["code"] == "ANOMALY_RUN_REVISION_CONFLICT"


def test_yolo_target_without_labels_returns_friendly_error(monkeypatch, tmp_path: Path):
    from PIL import Image

    target = tmp_path / "target-without-labels"
    (target / "images").mkdir(parents=True)
    Image.new("RGB", (64, 48), (80, 110, 140)).save(target / "images" / "unlabelled.png")
    with make_app(monkeypatch, tmp_path) as client:
        train = tmp_path / "training"
        train.mkdir()
        created = client.post("/api/v1/anomaly/models/jobs", json={
            "train_folders": [str(train)],
            "model_id": "fixture-model",
            "score_mode": "patch",
            "object_source": "yolo",
        })
        assert created.status_code == 202, created.text
        model_job = wait_for_job(client, created.json()["job_id"])
        assert model_job["state"] == "completed", model_job

        scored = client.post("/api/v1/anomaly/score-jobs", json={
            "model_id": model_job["model_id"],
            "target_folders": [str(target)],
            "contamination": 0.05,
        })
        assert scored.status_code == 202, scored.text
        score_job = wait_for_score_job(client, scored.json()["job_id"])
        assert score_job["state"] == "failed"
        assert score_job["error"]["code"] == "ANOMALY_SCORE_INVALID"
        assert score_job["error"]["message"] == (
            "找不到 YOLO 標註：目標資料夾需含 images/ 與 labels/（YOLO .txt）。"
            "若沒有標註框，請改選「整張影像」模式。"
        )


def test_anomaly_cost_chart_uses_only_confirmed_examples_and_preserves_run():
    from cost_curve import cost_curve
    from react_anomaly import anomaly_cost_curve_view

    scores = np.asarray([0.1, 0.2, 0.3, 0.4, 0.5, 0.5, 0.6, 0.7, 0.8, 0.9, -4.0, 7.0])
    reviewed = {str(index): "good" if index < 5 else "bad" for index in range(10)}
    state = {"run_id": "score-run", "revision": 3, "scores": scores, "threshold": 0.55, "confirmed": reviewed.copy()}
    estimate = anomaly_cost_curve_view(state, 23)
    assert (estimate["n_good"], estimate["n_bad"]) == (5, 5)
    assert estimate["curve"] == cost_curve(scores[:10], [0] * 5 + [1] * 5, cost_miss=23, cost_fa=1, current_threshold=0.55)
    assert state["threshold"] == 0.55 and state["revision"] == 3 and state["confirmed"] == reviewed


def test_score_targets_uses_locked_object_model_contract(monkeypatch, tmp_path: Path):
    import anomaly_tool
    import object_eval
    from react_anomaly import score_targets

    target = tmp_path / "targets"
    target.mkdir()
    image_path = target / "sample.png"
    image_path.touch()
    captured = {}

    def run_pipeline(image_paths, class_names, **kwargs):
        captured.update(kwargs)
        assert image_paths == [image_path]
        assert class_names == ["part"]
        return {
            "records": [{
                "image_path": str(image_path), "bbox": (0.1, 0.2, 0.5, 0.6),
                "label": "part", "split": "", "obj_index": 0,
            }],
            "scores": np.asarray([0.25], dtype=np.float32),
            "ranking": [0], "threshold": 0.25, "n_bad": 0,
            "auroc": None, "bank": None, "skipped": [],
        }

    monkeypatch.setattr(object_eval, "list_images", lambda _root: [image_path])
    monkeypatch.setattr(object_eval, "classes_for", lambda _root: ["part"])
    monkeypatch.setattr(anomaly_tool, "run_pipeline", run_pipeline)
    ref = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    bundle = {
        "meta": {
            "model": "locked-model", "target_res": 448, "score_mode": "object",
            "object_source": "whole_image", "obj_dim": 2,
            "embedding_recipe": {"model_id": "locked-model", "pad": 0.12},
        },
        "bank_vectors": None,
        "projection": {"good_obj_emb": ref},
        "fewshot": [],
    }
    run = score_targets({"target_folders": [str(target)], "contamination": 0.1}, bundle)
    assert captured["score_mode"] == "object"
    assert captured["model"] == "locked-model"
    assert captured["target_res"] == 448
    assert captured["object_source"] == "whole_image"
    assert captured["external_bank"] is None
    np.testing.assert_array_equal(captured["external_ref"], ref)
    assert run["score_mode"] == "object"
    assert run["model_bank_sha256"]
    assert run["records"][0]["image_path"] == str(image_path)
