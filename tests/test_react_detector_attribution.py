"""Real HTTP journey with a generated, trusted checkpoint on the pinned legacy runtime."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from zipfile import ZipFile

import httpx
import numpy as np
import pytest
from PIL import Image

from yolo_attribution_worker import probe_yolo_runtime, yolo_worker_configuration


RUNTIME = "legacy-8.3.203"
ROOT = Path(__file__).resolve().parents[1]


def make_yolov8_checkpoint(directory: Path, *, seed: int = 34) -> Path:
    if not probe_yolo_runtime(RUNTIME)["installed"]:
        pytest.skip("the fixed YOLOv8 worker needs compatible Ultralytics 8.3.203 and Torch 2.6.0")
    directory.mkdir(parents=True, exist_ok=True)
    checkpoint = directory / "fixture-yolov8.pt"
    interpreter, env = yolo_worker_configuration(RUNTIME)
    env.update(YOLO_CONFIG_DIR=str(directory / "fixture-settings"), MPLCONFIGDIR=str(directory / "fixture-mpl"))
    create_model = """
import sys
import torch
from ultralytics.nn.tasks import DetectionModel
torch.set_num_threads(1)
torch.manual_seed(int(sys.argv[2]))
model = DetectionModel('yolov8n.yaml', ch=3, nc=2, verbose=False)
model.names = {0: 'scratch', 1: 'dent'}
torch.save({'model': model.eval()}, sys.argv[1])
"""
    subprocess.run([str(interpreter), "-Bs", "-c", create_model, str(checkpoint), str(seed)],
                   cwd=directory, env=env, check=True, capture_output=True, text=True, timeout=40)
    return checkpoint


def png_bytes(size=(96, 48), *, mask=False) -> bytes:
    image = Image.new("L", size, 255) if mask else Image.new("RGB", size, (40, 80, 100))
    if not mask:
        image.paste((190, 110, 30), (12, 12, 34, 35))
    data = io.BytesIO()
    image.save(data, format="PNG")
    return data.getvalue()


@contextmanager
def _live_api(tmp_path):
    env = {**os.environ, "LV_CACHE_DIR": str(tmp_path / "cache"), "LV_CASES_DIR": str(tmp_path / "cases"),
           "LV_OUTPUT_DIR": str(tmp_path / "output"), "CIM_LOG_DIR": str(tmp_path / "logs"),
           "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("NATIVEAPP_APP_ID", None)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "scripts"), env.get("PYTHONPATH")]))
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    log = tmp_path / "isolated-api.log"
    with log.open("ab") as output, httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=25, trust_env=False) as client:
        process = subprocess.Popen([sys.executable, "-m", "uvicorn", "react_web_shell:create_app", "--factory",
                                    "--host", "127.0.0.1", "--port", str(port), "--no-access-log"],
                                   cwd=tmp_path, env=env, stdout=output, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline and process.poll() is None:
                try:
                    if client.get("/api/v1/health", timeout=1).status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                time.sleep(.1)
            else:
                pytest.fail(log.read_text(encoding="utf-8", errors="replace"))
            yield client, process.pid
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


def _json(response, code=200):
    assert response.status_code == code, response.text
    return response.json()


def _encoded(image):
    return base64.b64encode(image).decode("ascii")


def _new_case(client, *, title):
    return _json(client.post("/api/v1/fp-cases", json={
        "title": title, "source_name": "fixture.png", "source_kind": "original",
        "source_base64": _encoded(png_bytes()),
    }), 201)


def _wait_job(client, path):
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        job = _json(client.get(path))
        if job["state"] not in {"queued", "running"}:
            assert job["state"] == "succeeded", job
            return job
        time.sleep(.15)
    pytest.fail(f"detector job did not finish: {path}")


def test_real_pinned_yolo_attribution_http_publication_and_restart(tmp_path, monkeypatch):
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    checkpoint = make_yolov8_checkpoint(tmp_path / "fixture")
    model_bytes = checkpoint.read_bytes()
    sha = hashlib.sha256(model_bytes).hexdigest()
    source_sha = hashlib.sha256(png_bytes()).hexdigest()
    with _live_api(tmp_path) as (client, worker_pid):
        runtime = next(row for row in _json(client.get("/api/v1/external-model-runtimes"))["items"] if row["id"] == RUNTIME)
        assert runtime["installed"] and runtime["package_versions"]["ultralytics"] == "8.3.203"
        uploaded = _json(client.post("/api/v1/external-model-assets", params={"filename": checkpoint.name},
                                     content=model_bytes, headers={"Content-Type": "application/octet-stream"}), 201)
        assert uploaded["sha256"] == sha and uploaded["format"] == "pt" and "relative_path" not in uploaded
        inspection_path = f"/api/v1/external-model-assets/{sha}/inspect"
        inspect = {"runtime_id": RUNTIME, "head_path": "one_to_many"}
        assert client.post(inspection_path, json={**inspect, "trusted": False}).status_code == 403
        profile_payload = {"name": "YOLO fixture", "asset_sha256": sha, "config": {"runtime_id": RUNTIME}}
        assert client.post("/api/v1/external-model-profiles", json=profile_payload).status_code == 422
        inspection = _json(client.post(inspection_path, json={**inspect, "trusted": True}))["inspection"]
        assert inspection["model_sha256"] == sha and inspection["family"] == "yolov8"
        assert inspection["gradient_capabilities"]["native_candidate_trace"] is True
        assert "model_path" not in json.dumps(inspection) and str(tmp_path) not in json.dumps(inspection)
        original_config = {**inspection["default_config"], "input_size": [64, 64], "threshold": 0.0, "max_detections": 10}
        profile = _json(client.post("/api/v1/external-model-profiles", json={**profile_payload, "config": original_config}), 201)
        profile_path = f"/api/v1/external-model-profiles/{profile['id']}"
        assert profile["revision"] == 1 and profile["config"]["input_size"] == [64, 64]
        changed = _json(client.patch(profile_path, json={"expected_revision": 1,
                   "config": {**profile["config"], "threshold": .9}}))
        assert changed["revision"] == 2 and changed["config"]["threshold"] == .9
        assert _json(client.get(profile_path, params={"revision": 1}))["config"]["threshold"] == 0.

        case = _new_case(client, title="完整原圖歸因")
        other_case = _new_case(client, title="另一案件")
        case_path = f"/api/v1/fp-cases/{case['id']}"
        other_path = f"/api/v1/fp-cases/{other_case['id']}"
        inference = _json(client.post(case_path + "/external-runs", json={
            "expected_revision": case["revision"], "source_id": case["sources"][0]["id"],
            "profile_id": profile["id"], "profile_revision": 1,
        }), 201)
        case, run = inference["case"], inference["run"]
        assert run["image_sha256"] == source_sha == run["source_context_id"]
        assert run["config"]["threshold"] == 0. and run["profile_revision"] == 1
        assert run["input_shape"] == [1, 3, 64, 64]
        assert run["geometry"]["source_size"] == [96, 48]
        detection = run["prediction"]["detections"][0]
        binding = {"expected_revision": case["revision"], "output_index": detection["output_index"],
                   "class_name": detection["class"]}
        target_route = f"/external-runs/{run['id']}/target"
        assert client.post(case_path + target_route, json={**binding, "class_name": "invented"}).status_code == 422
        assert client.post(other_path + target_route, json={**binding, "expected_revision": 1}).status_code == 404
        bound = _json(client.post(case_path + target_route, json=binding))
        case, item_id = bound["case"], bound["item_id"]
        assert len(case["items"]) == 1 and case["items"][0]["roi"] == detection["box"]
        context_path = f"{case_path}/regions/{item_id}/detector-attribution"
        context = _json(client.get(context_path))
        assert context["availability"] == "ready" and context["profile"]["revision"] == 1
        assert context["target"]["output_index"] == detection["output_index"]
        settings = {"expected_revision": case["revision"], "method": "signed", "fractions": [], "controls": 1}
        invalid_mask = client.post(context_path + "/jobs", json={**settings, "mask_base64": _encoded(png_bytes((12, 12), mask=True))})
        assert invalid_mask.status_code == 422 and "同尺寸" in invalid_mask.text
        mask_data = png_bytes(mask=True)
        queued = _json(client.post(context_path + "/jobs", json={**settings, "mask_base64": _encoded(mask_data)}), 202)
        job_path = f"{context_path}/jobs/{queued['id']}"
        job = _wait_job(client, job_path)
        evidence = job["result"]
        assert evidence["method"] == "signed" and evidence["forward_parity"]["status"] == "matched"
        assert evidence["correspondence"]["status"] == "native_matched"
        assert evidence["target"]["output_index"] == detection["output_index"]
        assert evidence["target"]["input_sha256"] == run["input_sha256"]
        assert evidence["target"]["model_sha256"] == sha
        assert evidence["score"] == pytest.approx(detection["score"], abs=1e-7)
        assert evidence["gradient_abs_max"] > 0
        assert evidence["localization_mask"]["source_sha256"] == hashlib.sha256(mask_data).hexdigest()
        assert str(tmp_path) not in json.dumps(job)
        assert _json(client.get(case_path)).get("attributions", []) == []

        overlay = client.get(job_path + "/artifacts/overlay.png")
        assert overlay.status_code == 200 and overlay.headers["content-type"] == "image/png"
        with Image.open(io.BytesIO(overlay.content)) as image:
            assert image.size == (96, 48)
        archive = client.get(job_path + "/evidence.zip")
        assert archive.status_code == 200
        with ZipFile(io.BytesIO(archive.content)) as files:
            assert {"attribution.json", "source.png", "model_input.png", "overlay.png", "localization_mask.png", "maps.npz", "tensors.npz"} <= set(files.namelist())
            assert files.read("overlay.png") == overlay.content
            saved_report = json.loads(files.read("attribution.json"))
            assert saved_report["target"] == evidence["target"] and str(tmp_path) not in json.dumps(saved_report)
            with np.load(io.BytesIO(files.read("maps.npz")), allow_pickle=False) as maps:
                assert maps["source"].shape == (48, 96) and np.isfinite(maps["source"]).all()
        crossed = job_path.replace(case_path, other_path)
        assert client.get(crossed).status_code == 404
        assert client.get(crossed + "/artifacts/overlay.png").status_code == 404
        assert client.get(crossed + "/evidence.zip").status_code == 404
        assert client.post(crossed + "/evidence", json={"expected_revision": 1}).status_code == 404
        revised = _json(client.patch(case_path + f"/regions/{item_id}/review", json={
            "expected_revision": case["revision"], "verdict": "defect", "reviewer": "fixture reviewer",
            "reason": "仍需人工確認",
        }))
        publication_path = job_path + "/evidence"
        assert client.post(publication_path, json={"expected_revision": case["revision"]}).status_code == 409
        published = _json(client.post(publication_path, json={"expected_revision": revised["revision"]}))
        evidence_id = published["evidence_id"]
        assert published["case"]["evidence"][-1]["role"] == "model_attribution"
        assert published["case"]["attributions"][0]["id"] == evidence["id"]
        assert published["case"]["attributions"][0]["overlay_sha256"] == hashlib.sha256(overlay.content).hexdigest()
        repeated = _json(client.post(publication_path, json={"expected_revision": published["case"]["revision"]}))
        assert repeated["evidence_id"] == evidence_id and len(repeated["case"]["attributions"]) == 1

    with _live_api(tmp_path) as (client, reopened_pid):
        assert reopened_pid != worker_pid
        assert _json(client.get(case_path))["attributions"][0]["evidence_id"] == evidence_id
        assert _json(client.get(job_path))["published_evidence_id"] == evidence_id
        assert client.get(job_path + "/artifacts/overlay.png").content == overlay.content
        assert _json(client.get(profile_path, params={"revision": 1}))["config"]["threshold"] == 0.
