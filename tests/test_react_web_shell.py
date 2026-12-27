"""React web API acceptance tests; case status is tracked in the feedback matrix."""

from __future__ import annotations

import csv
import base64
import hashlib
import json
from io import BytesIO, StringIO
import os
import subprocess
import sys
import time
import types
import urllib.request
from pathlib import Path
from threading import Event
from uuid import uuid4
from zipfile import ZipFile

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import react_web_shell
from react_web_shell import create_app
from interaction import compute_label_disagreement, compute_outlier_scores
from visualize_embeddings import discover_images_classifier


def test_react_web_shell_imports_without_streamlit():
    """The supported React API must not depend on the legacy UI package."""
    script = r"""
import importlib.abc
import sys

class BlockStreamlit(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "streamlit" or fullname.startswith("streamlit."):
            raise ModuleNotFoundError("Streamlit is blocked in this React runtime probe")
        return None

sys.meta_path.insert(0, BlockStreamlit())
import react_web_shell
assert not any(name == "streamlit" or name.startswith("streamlit.") for name in sys.modules)
"""
    repo_root = Path(__file__).resolve().parents[1]
    runtime_requirements = (repo_root / "requirements.txt").read_text(encoding="utf-8")
    reference_requirements = (
        repo_root / "requirements-streamlit-reference.txt"
    ).read_text(encoding="utf-8")
    assert not any(
        line.strip().lower().startswith("streamlit")
        for line in runtime_requirements.splitlines()
    )
    assert any(
        line.strip().lower().startswith("streamlit")
        for line in reference_requirements.splitlines()
    )
    env = os.environ.copy()
    scripts_dir = str(repo_root / "scripts")
    env["PYTHONPATH"] = os.pathsep.join(
        value for value in (scripts_dir, env.get("PYTHONPATH", "")) if value
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


class _DeterministicUMAP:
    """Small picklable reducer used to exercise the reference-frame contract."""

    fit_calls = 0
    transform_calls = 0

    def __init__(self, *, n_components: int, n_neighbors: int, random_state: int):
        self.n_components = n_components
        self.n_neighbors = n_neighbors
        self.random_state = random_state
        self.offset = 0.0

    def fit_transform(self, values: np.ndarray) -> np.ndarray:
        type(self).fit_calls += 1
        self.offset = float(type(self).fit_calls)
        return np.asarray(values[:, :self.n_components], dtype=np.float64) + self.offset

    def transform(self, values: np.ndarray) -> np.ndarray:
        type(self).transform_calls += 1
        return np.asarray(values[:, :self.n_components], dtype=np.float64) + self.offset + 10.0


@pytest.fixture
def classifier_fixture(tmp_path: Path) -> dict:
    """Four readable images plus one corrupt file in the legacy classifier layout."""
    specs = [
        ("train", "apple", "01.jpg", (220, 35, 45)),
        ("train", "apple", "02.jpg", (30, 190, 70)),
        ("train", "banana", "03.png", (35, 65, 215)),
        ("test", "banana", "04.jpeg", (210, 180, 25)),
    ]
    folders = {name: tmp_path / name for name in ("train", "test")}
    hashes = {}
    for split, label, filename, color in specs:
        image_path = folders[split] / label / filename
        image_path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 32), color).save(image_path)
        hashes[str(image_path)] = hashlib.sha256(image_path.read_bytes()).hexdigest()

    broken = folders["train"] / "apple" / "broken.jpg"
    broken.write_bytes(b"not an image")
    return {"folders": list(folders.values()), "hashes": hashes, "root": tmp_path}


def _fake_embedder(calls: list[str] | None = None):
    def embed(path: Path) -> np.ndarray:
        if calls is not None:
            calls.append(str(path))
        pixels = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
        vector = np.zeros(384, dtype=np.float32)
        vector[:3] = pixels.mean(axis=(0, 1)) / 255.0 + 0.01
        vector[3] = len(path.name) / 10.0
        return vector

    return embed


def _client(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    embedder=None,
    models=None,
    object_model_loader=None,
    diagnostic_model_loader=None,
    case_search_model_provider=None,
):
    cache_root = tmp_path.parent / f"{tmp_path.name}-lv-cache"
    monkeypatch.setenv("LV_CACHE_DIR", str(cache_root))
    monkeypatch.setenv("LV_CASES_DIR", str(tmp_path.parent / f"{tmp_path.name}-fp-cases"))
    return TestClient(create_app(
        model_catalog=lambda: models if models is not None else ["dinov2_vits14"],
        model_loader=lambda _model: embedder or _fake_embedder(),
        object_model_loader=object_model_loader,
        diagnostic_model_loader=diagnostic_model_loader,
        case_search_model_provider=case_search_model_provider,
    ))


def _png_bytes(color: tuple[int, int, int]) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (80, 60), color).save(buffer, format="PNG")
    return buffer.getvalue()


def test_health_reports_release_commit_when_configured(monkeypatch, tmp_path):
    monkeypatch.delenv("LV_RELEASE_COMMIT", raising=False)
    with _client(monkeypatch, tmp_path) as client:
        assert "release_commit" not in client.get("/api/v1/health").json()
        monkeypatch.setenv("LV_RELEASE_COMMIT", "0123456789abcdef" * 2 + "01234567")
        assert client.get("/api/v1/health").json()["release_commit"] == "0123456789abcdef" * 2 + "01234567"
        monkeypatch.setenv("LV_RELEASE_COMMIT", "invalid")
        assert "release_commit" not in client.get("/api/v1/health").json()


def test_nativeapp_dynamic_port_is_used_when_lv_port_is_unset(monkeypatch):
    monkeypatch.delenv("LV_WEB_API_PORT", raising=False)
    monkeypatch.setenv("PORT", "49127")
    assert react_web_shell._configured_api_port() == 49127


def test_explicit_lv_api_port_takes_precedence(monkeypatch):
    monkeypatch.setenv("LV_WEB_API_PORT", "49128")
    monkeypatch.setenv("PORT", "49127")
    assert react_web_shell._configured_api_port() == 49128


def test_case_lv_web_05_case_01_case_sources_yolo_regions_and_revision_conflict(
    monkeypatch, tmp_path
):
    """CASE-01 keeps source identity and region decisions separate across revisions."""
    screenshot_path = tmp_path / "reported screenshot.png"
    screenshot_bytes = _png_bytes((210, 80, 40))
    screenshot_path.write_bytes(screenshot_bytes)
    screenshot_hash_before = hashlib.sha256(screenshot_path.read_bytes()).hexdigest()
    original_bytes = _png_bytes((40, 110, 190))

    with _client(monkeypatch, tmp_path / "fp-case-journey") as client:
        created_response = client.post("/api/v1/fp-cases", json={
            "source_name": "reported screenshot.html",
            "source_kind": "screenshot",
            "source_base64": base64.b64encode(screenshot_bytes).decode("ascii"),
            "title": "Reflective surface report",
            "description": "The deployed model flagged a normal reflection.",
            "external_model_id": "detector-2026.10",
            "threshold": "0.82",
            "raw_output": "class=crack score=0.94",
        })
        assert created_response.status_code == 201, created_response.text
        created = created_response.json()
        assert created["revision"] == 1
        assert created["external"] == {
            "model_id": "detector-2026.10",
            "threshold": "0.82",
            "raw_output": "class=crack score=0.94",
            "replay_status": "not_replayed",
        }
        assert created["sources"][0]["kind"] == "screenshot"
        assert "asset" not in created["sources"][0]
        assert "source_path" not in created["sources"][0]
        assert str(tmp_path) not in created_response.text

        image_response = client.get(
            f"/api/v1/fp-cases/{created['id']}/sources/{created['sources'][0]['id']}/image"
        )
        assert image_response.status_code == 200
        assert image_response.content == screenshot_bytes
        assert image_response.headers["content-type"] == "image/png"
        assert image_response.headers["x-content-type-options"] == "nosniff"

        source_response = client.post(f"/api/v1/fp-cases/{created['id']}/sources", json={
            "expected_revision": 1,
            "source_name": "original.png",
            "source_kind": "original",
            "source_base64": base64.b64encode(original_bytes).decode("ascii"),
        })
        assert source_response.status_code == 201, source_response.text
        sourced = source_response.json()
        original = next(source for source in sourced["sources"] if source["kind"] == "original")
        assert sourced["revision"] == 2
        assert original["sha256"] == hashlib.sha256(original_bytes).hexdigest()
        assert len(sourced["sources"]) == 2

        invalid_import = client.post(f"/api/v1/fp-cases/{created['id']}/predictions/yolo", json={
            "expected_revision": 2,
            "source_id": original["id"],
            "filename": "predictions.txt",
            "content": "0 0.50 0.50 0.40 0.40 0.91\n1 0.2 0.2 0.1\n",
        })
        assert invalid_import.status_code == 422
        assert client.get(f"/api/v1/fp-cases/{created['id']}").json()["revision"] == 2
        assert client.get(f"/api/v1/fp-cases/{created['id']}").json()["items"] == []

        imported_response = client.post(f"/api/v1/fp-cases/{created['id']}/predictions/yolo", json={
            "expected_revision": 2,
            "source_id": original["id"],
            "filename": "predictions.txt",
            "content": "0 0.50 0.50 0.40 0.40 0.91\n1 0.30 0.40 0.20 0.30 0.76\n",
        })
        assert imported_response.status_code == 201, imported_response.text
        imported = imported_response.json()["case"]
        assert imported_response.json()["imported"] == 2
        assert imported["revision"] == 3
        assert [row["review"]["verdict"] for row in imported["items"]] == ["pending", "pending"]
        assert [row["label"] for row in imported["items"]] == ["0", "1"]
        assert imported["items"][0]["roi"] == [0.3, 0.3, 0.7, 0.7]
        assert imported["items"][0]["source_id"] == original["id"]
        assert imported["evidence"][-1]["filename"] == "predictions.txt"

        first, second = imported["items"]
        reviewed_response = client.patch(
            f"/api/v1/fp-cases/{created['id']}/regions/{first['id']}/review",
            json={
                "expected_revision": 3,
                "verdict": "normal",
                "reviewer": "Engineer A",
                "reason": "This is an allowed reflection under the product specification.",
            },
        )
        assert reviewed_response.status_code == 200, reviewed_response.text
        reviewed = reviewed_response.json()
        assert reviewed["revision"] == 4
        assert reviewed["items"][0]["review"]["verdict"] == "normal"
        assert reviewed["items"][1]["review"]["verdict"] == "pending"

        stale_response = client.patch(
            f"/api/v1/fp-cases/{created['id']}/regions/{second['id']}/review",
            json={
                "expected_revision": 3,
                "verdict": "defect",
                "reviewer": "Engineer B",
                "reason": "A second window's stale decision must not overwrite this case.",
            },
        )
        assert stale_response.status_code == 409
        assert stale_response.json()["code"] == "CASE_REVISION_CONFLICT"
        after_stale = client.get(f"/api/v1/fp-cases/{created['id']}").json()
        assert after_stale["items"][0]["review"]["verdict"] == "normal"
        assert after_stale["items"][1]["review"]["verdict"] == "pending"

        second_review = client.patch(
            f"/api/v1/fp-cases/{created['id']}/regions/{second['id']}/review",
            json={
                "expected_revision": 4,
                "verdict": "defect",
                "reviewer": "Engineer B",
                "reason": "Independent review found a material crack in this ROI.",
            },
        )
        assert second_review.status_code == 200, second_review.text
        final_case = second_review.json()
        assert [row["review"]["verdict"] for row in final_case["items"]] == ["normal", "defect"]
        assert "whole_image_label" not in final_case
        assert "label" not in final_case
        assert screenshot_path.read_bytes() == screenshot_bytes
        assert hashlib.sha256(screenshot_path.read_bytes()).hexdigest() == screenshot_hash_before


def test_case_lv_web_05_case_01_manual_roi_and_review_validation(monkeypatch, tmp_path):
    image_bytes = _png_bytes((30, 140, 90))
    encoded = base64.b64encode(image_bytes).decode("ascii")
    with _client(monkeypatch, tmp_path / "fp-case-manual") as client:
        created = client.post("/api/v1/fp-cases", json={
            "source_name": "report.png",
            "source_kind": "original",
            "source_base64": encoded,
        }).json()
        bad_roi = client.post(f"/api/v1/fp-cases/{created['id']}/regions", json={
            "expected_revision": 1,
            "source_id": created["sources"][0]["id"],
            "roi": [0.7, 0.2, 0.3, 0.8],
            "label": "scratch",
        })
        assert bad_roi.status_code == 422

        added = client.post(f"/api/v1/fp-cases/{created['id']}/regions", json={
            "expected_revision": 1,
            "source_id": created["sources"][0]["id"],
            "roi": [0.1, 0.2, 0.6, 0.8],
            "label": "scratch",
        })
        assert added.status_code == 201, added.text
        case = added.json()["case"]
        item = case["items"][0]
        assert item["roi"] == [0.1, 0.2, 0.6, 0.8]
        assert item["review"]["verdict"] == "pending"

        missing_reviewer = client.patch(
            f"/api/v1/fp-cases/{created['id']}/regions/{item['id']}/review",
            json={"expected_revision": 2, "verdict": "normal", "reviewer": "", "reason": "reason"},
        )
        assert missing_reviewer.status_code == 422
        assert client.get(f"/api/v1/fp-cases/{created['id']}").json()["items"][0]["review"]["verdict"] == "pending"

        disputed = client.patch(
            f"/api/v1/fp-cases/{created['id']}/regions/{item['id']}/review",
            json={"expected_revision": 2, "verdict": "disputed", "reviewer": "Reviewer", "reason": "Specification needs clarification."},
        )
        assert disputed.status_code == 200, disputed.text
        insufficient = client.patch(
            f"/api/v1/fp-cases/{created['id']}/regions/{item['id']}/review",
            json={"expected_revision": 3, "verdict": "insufficient", "reviewer": "Reviewer", "reason": "The available image does not show enough detail."},
        )
        assert insufficient.status_code == 200, insufficient.text
        reopened = client.get(f"/api/v1/fp-cases/{created['id']}").json()
        assert reopened["revision"] == 4
        assert reopened["items"][0]["review"]["verdict"] == "insufficient"
        with client.app.state.fp_case_store._connect() as connection:
            history_count = connection.execute(
                "SELECT COUNT(*) FROM history WHERE id = ?", (created["id"],)
            ).fetchone()[0]
        assert history_count == 4


def test_case_lv_web_05_retrieve_01_existing_cases_receive_empty_retrieval_defaults(
    monkeypatch, tmp_path
):
    """Cases saved before retrieval fields existed still open and can be edited."""
    with _client(monkeypatch, tmp_path / "fp-retrieve-legacy") as client:
        created = client.post("/api/v1/fp-cases", json={
            "source_name": "legacy.png",
            "source_kind": "original",
            "source_base64": base64.b64encode(_png_bytes((150, 70, 30))).decode("ascii"),
            "title": "Existing case",
        }).json()
        with client.app.state.fp_case_store._connect() as connection:
            connection.execute(
                "UPDATE cases SET body = json_remove(body, "
                "'$.candidates', '$.searches', '$.claims', '$.batches', "
                "'$.reply_status', '$.cause_status', '$.improvement_status', "
                "'$.effort_minutes', '$.effort_log') WHERE id = ?",
                (created["id"],),
            )

        reopened = client.get(f"/api/v1/fp-cases/{created['id']}")
        assert reopened.status_code == 200
        assert reopened.json()["candidates"] == []
        assert reopened.json()["searches"] == []
        listed = client.get("/api/v1/fp-cases").json()["items"][0]
        assert listed["claims"] == [] and listed["batches"] == []
        assert listed["reply_status"] == "draft"
        assert listed["cause_status"] == "unknown"

        added = client.post(f"/api/v1/fp-cases/{created['id']}/regions", json={
            "expected_revision": 1,
            "source_id": created["sources"][0]["id"],
            "roi": [0.1, 0.1, 0.8, 0.8],
            "label": "legacy-region",
        })
        assert added.status_code == 201, added.text
        assert added.json()["case"]["searches"] == []


def test_case_lv_web_05_retrieve_01_balanced_results_cache_evidence_and_candidate_copy(
    monkeypatch, tmp_path
):
    normal = tmp_path / "normal"
    defect = tmp_path / "defect"
    normal.mkdir()
    defect.mkdir()
    (normal / "normal.png").write_bytes(_png_bytes((210, 15, 10)))
    (normal / "normal-copy.png").write_bytes((normal / "normal.png").read_bytes())
    (defect / "defect.png").write_bytes(_png_bytes((10, 10, 230)))
    (defect / "label-conflict.png").write_bytes((normal / "normal.png").read_bytes())
    (normal / "broken.png").write_bytes(b"not an image")
    reference_files = [*normal.iterdir(), *defect.iterdir()]
    reference_before = {path: path.read_bytes() for path in reference_files}
    calls: list[tuple[int, int]] = []

    def embed(image):
        pixels = np.asarray(image.convert("RGB"), dtype=np.float32)
        calls.append((image.width, image.height))
        return pixels.mean(axis=(0, 1)) + 1.0

    recipe = {"model": "fixture-mean", "checkpoint_sha256": "a" * 64, "target_res": 224}
    with _client(
        monkeypatch,
        tmp_path / "fp-retrieve-balanced",
        case_search_model_provider=lambda: (recipe, embed),
    ) as client:
        query_bytes = _png_bytes((220, 10, 10))
        created = client.post("/api/v1/fp-cases", json={
            "source_name": "reported.png",
            "source_kind": "screenshot",
            "source_base64": base64.b64encode(query_bytes).decode("ascii"),
            "title": "Color comparison report",
            "external_model_id": "detector-2026.10",
        }).json()
        added = client.post(f"/api/v1/fp-cases/{created['id']}/regions", json={
            "expected_revision": 1,
            "source_id": created["sources"][0]["id"],
            "roi": [0.2, 0.2, 0.8, 0.8],
            "label": "crack",
            "score": 0.94,
        })
        assert added.status_code == 201, added.text
        item = added.json()["case"]["items"][0]

        first_response = client.post(f"/api/v1/fp-cases/{created['id']}/searches", json={
            "expected_revision": 2,
            "item_id": item["id"],
            "normal_folder": str(normal),
            "defect_folder": str(defect),
            "candidate_scope": "whole_image",
            "limit": 20,
            "top_k": 6,
            "include_history": False,
        })
        assert first_response.status_code == 201, first_response.text
        first_payload = first_response.json()
        first_case = first_payload["case"]
        search = first_case["searches"][-1]
        assert first_case["revision"] == 3
        assert len(search["groups"]["normal"]) == 1
        assert len(search["groups"]["defect"]) == 2
        assert search["groups"]["history"] == []
        assert search["groups"]["normal"][0]["label_conflict"] is True
        assert search["sources"]["normal"]["label_status"] == "supplied_folder_label"
        assert search["sources"]["normal"]["folder_sha256"]
        assert search["skipped_total"] == 1
        assert search["skipped"][0]["name"] == "broken.png"
        assert search["recipe"]["checkpoint_sha256"] == recipe["checkpoint_sha256"]
        assert str(tmp_path) not in first_response.text
        result_row = search["groups"]["normal"][0]
        assert "asset" not in result_row["source"] and "path" not in result_row
        image = client.get(
            f"/api/v1/fp-cases/{created['id']}/searches/{search['id']}/results/{result_row['id']}/image"
        )
        assert image.status_code == 200
        assert image.content == (normal / "normal.png").read_bytes()
        calls_after_first = len(calls)

        second_response = client.post(f"/api/v1/fp-cases/{created['id']}/searches", json={
            "expected_revision": 3,
            "item_id": item["id"],
            "normal_folder": str(normal),
            "defect_folder": str(defect),
            "candidate_scope": "whole_image",
            "limit": 20,
            "top_k": 6,
            "include_history": False,
        })
        assert second_response.status_code == 201, second_response.text
        second_case = second_response.json()["case"]
        assert len(second_case["searches"]) == 2
        assert len(calls) == calls_after_first, "recipe+content+ROI cache recomputed an unchanged search"

        second_search = second_case["searches"][-1]
        result = second_search["groups"]["normal"][0]
        candidate_response = client.post(
            f"/api/v1/fp-cases/{created['id']}/searches/{second_search['id']}/results/{result['id']}/candidate",
            json={"expected_revision": 4, "category": "normal"},
        )
        assert candidate_response.status_code == 201, candidate_response.text
        candidate_case = candidate_response.json()["case"]
        assert candidate_response.json()["added"] is True
        assert candidate_case["revision"] == 5
        assert candidate_case["candidates"][0]["id"] == result["id"]
        assert candidate_case["candidates"][0]["source"]["sha256"] == result["sha256"]
        assert candidate_case["candidates"][0]["review"]["verdict"] == "pending"

        duplicate_response = client.post(
            f"/api/v1/fp-cases/{created['id']}/searches/{second_search['id']}/results/{result['id']}/candidate",
            json={"expected_revision": 5, "category": "normal"},
        )
        assert duplicate_response.status_code == 201
        assert duplicate_response.json()["added"] is False
        assert duplicate_response.json()["case"]["revision"] == 5

    assert reference_before == {path: path.read_bytes() for path in reference_files}


def test_case_lv_web_05_retrieve_01_history_keeps_verdict_model_and_empty_categories(
    monkeypatch, tmp_path
):
    recipe = {"model": "fixture-mean", "checkpoint_sha256": "b" * 64, "target_res": 224}

    def embed(image):
        return np.asarray(image.convert("RGB"), dtype=np.float32).mean(axis=(0, 1)) + 1.0

    with _client(
        monkeypatch,
        tmp_path / "fp-retrieve-history",
        case_search_model_provider=lambda: (recipe, embed),
    ) as client:
        old_bytes = _png_bytes((180, 30, 40))
        old = client.post("/api/v1/fp-cases", json={
            "source_name": "old-screenshot.png",
            "source_kind": "screenshot",
            "source_base64": base64.b64encode(old_bytes).decode("ascii"),
            "title": "Earlier reviewed case",
            "external_model_id": "detector-v1",
        }).json()
        old_region = client.post(f"/api/v1/fp-cases/{old['id']}/regions", json={
            "expected_revision": 1,
            "source_id": old["sources"][0]["id"],
            "roi": [0.0, 0.0, 0.5, 0.5],
            "label": "scratch",
        }).json()["case"]["items"][0]
        old_review = client.patch(
            f"/api/v1/fp-cases/{old['id']}/regions/{old_region['id']}/review",
            json={"expected_revision": 2, "verdict": "normal", "reviewer": "Old reviewer", "reason": "Accepted reflection."},
        )
        assert old_review.status_code == 200

        current = client.post("/api/v1/fp-cases", json={
            "source_name": "new-report.png",
            "source_kind": "original",
            "source_base64": base64.b64encode(_png_bytes((190, 30, 40))).decode("ascii"),
            "title": "Current case",
            "external_model_id": "detector-v2",
        }).json()
        current_region = client.post(f"/api/v1/fp-cases/{current['id']}/regions", json={
            "expected_revision": 1,
            "source_id": current["sources"][0]["id"],
            "roi": [0.1, 0.1, 0.8, 0.8],
            "label": "crack",
        }).json()["case"]["items"][0]
        searched = client.post(f"/api/v1/fp-cases/{current['id']}/searches", json={
            "expected_revision": 2,
            "item_id": current_region["id"],
            "candidate_scope": "same_roi",
            "include_history": True,
            "limit": 20,
            "top_k": 6,
        })
        assert searched.status_code == 201, searched.text
        case = searched.json()["case"]
        result = case["searches"][-1]
        assert result["groups"]["normal"] == []
        assert result["groups"]["defect"] == []
        historical = result["groups"]["history"]
        assert len(historical) == 1
        assert historical[0]["external_model"] == "detector-v1"
        assert historical[0]["label_status"] == "reviewed_normal"
        assert historical[0]["review"]["reviewer"] == "Old reviewer"
        assert historical[0]["roi"] == [0.0, 0.0, 0.5, 0.5]
        assert case["external"]["model_id"] == "detector-v2"
        assert case["cause_status"] == "unknown"
        assert result["sources"]["normal"]["n_files"] == 0
        assert result["sources"]["defect"]["n_files"] == 0
        assert str(tmp_path) not in searched.text


def test_case_lv_web_05_retrieve_01_same_roi_and_truncated_source_are_explicit(
    monkeypatch, tmp_path
):
    folder = tmp_path / "references"
    folder.mkdir()
    for index, color in enumerate(((210, 20, 30), (200, 30, 40), (180, 50, 60))):
        (folder / f"candidate-{index}.png").write_bytes(_png_bytes(color))
    recipe = {"model": "fixture-mean", "checkpoint_sha256": "c" * 64, "target_res": 224}

    def embed(image):
        return np.asarray(image.convert("RGB"), dtype=np.float32).mean(axis=(0, 1)) + 1.0

    with _client(
        monkeypatch,
        tmp_path / "fp-retrieve-roi",
        case_search_model_provider=lambda: (recipe, embed),
    ) as client:
        created = client.post("/api/v1/fp-cases", json={
            "source_name": "query.png",
            "source_kind": "original",
            "source_base64": base64.b64encode(_png_bytes((205, 25, 35))).decode("ascii"),
        }).json()
        region = client.post(f"/api/v1/fp-cases/{created['id']}/regions", json={
            "expected_revision": 1,
            "source_id": created["sources"][0]["id"],
            "roi": [0.2, 0.1, 0.7, 0.9],
            "label": "scratch",
        }).json()["case"]["items"][0]
        response = client.post(f"/api/v1/fp-cases/{created['id']}/searches", json={
            "expected_revision": 2,
            "item_id": region["id"],
            "normal_folder": str(folder),
            "candidate_scope": "same_roi",
            "include_history": False,
            "limit": 1,
            "top_k": 1,
        })
        assert response.status_code == 201, response.text
        result = response.json()["case"]["searches"][-1]
        assert result["sources"]["normal"]["truncated"] is True
        assert result["sources"]["normal"]["n_files"] == 1
        assert result["groups"]["normal"][0]["roi"] == region["roi"]
        assert result["groups"]["defect"] == []


def test_case_lv_web_05_report_01_cited_claims_separate_reply_and_cause_with_exports(
    monkeypatch, tmp_path
):
    with _client(monkeypatch, tmp_path / "fp-report") as client:
        created = client.post("/api/v1/fp-cases", json={
            "source_name": "report.png",
            "source_kind": "screenshot",
            "source_base64": base64.b64encode(_png_bytes((150, 70, 30))).decode("ascii"),
            "title": "Cited report case",
            "description": "Reported output requires manual review.",
            "external_model_id": "detector-v4",
        }).json()
        evidence_id = created["evidence"][0]["id"]

        invalid_reference = client.put(f"/api/v1/fp-cases/{created['id']}/claims", json={
            "expected_revision": 1,
            "kind": "fact",
            "text": "Uncited claim must fail.",
            "evidence_ids": ["e_missing"],
        })
        assert invalid_reference.status_code == 422
        assert client.get(f"/api/v1/fp-cases/{created['id']}").json()["revision"] == 1

        hypothesis_response = client.put(f"/api/v1/fp-cases/{created['id']}/claims", json={
            "expected_revision": 1,
            "kind": "hypothesis",
            "text": "Reflection may be confused with a scratch; this remains unverified.",
            "evidence_ids": [evidence_id],
        })
        assert hypothesis_response.status_code == 200, hypothesis_response.text
        hypothesis_case = hypothesis_response.json()["case"]
        claim_id = hypothesis_response.json()["claim_id"]
        assert hypothesis_case["revision"] == 2
        assert hypothesis_case["cause_status"] == "hypothesis"
        assert hypothesis_case["claims"][0]["authorship"] == "engineer"
        first_claim_evidence = hypothesis_case["claims"][0]["evidence_id"]

        edited = client.put(f"/api/v1/fp-cases/{created['id']}/claims", json={
            "expected_revision": 2,
            "claim_id": claim_id,
            "kind": "fact",
            "text": "The model version and reported input are recorded; root cause is still unknown.",
            "evidence_ids": [evidence_id],
        })
        assert edited.status_code == 200, edited.text
        edited_case = edited.json()["case"]
        assert edited_case["cause_status"] == "unknown"
        assert len(edited_case["evidence"]) == 3
        assert next(row for row in edited_case["evidence"] if row["id"] == first_claim_evidence)["claim_text"].startswith("Reflection may")

        stale = client.patch(f"/api/v1/fp-cases/{created['id']}/reply-status", json={
            "expected_revision": 2,
            "status": "replied",
        })
        assert stale.status_code == 409
        reply = client.patch(f"/api/v1/fp-cases/{created['id']}/reply-status", json={
            "expected_revision": 3,
            "status": "replied",
        })
        assert reply.status_code == 200, reply.text
        assert reply.json()["case"]["reply_status"] == "replied"
        assert reply.json()["case"]["cause_status"] == "unknown"

        markdown = client.get(f"/api/v1/fp-cases/{created['id']}/report.md")
        assert markdown.status_code == 200
        assert "確認事實" in markdown.text
        assert "待驗證假設" in markdown.text
        assert claim_id in markdown.text and evidence_id in markdown.text
        assert "已回覆使用者" not in markdown.text  # status uses the persisted value, not a derived label
        snapshot = client.get(f"/api/v1/fp-cases/{created['id']}/report.json")
        assert snapshot.status_code == 200
        payload = json.loads(snapshot.content)
        assert payload["report_version"] == 1
        assert payload["reply_status"] == "replied"
        assert payload["cause_status"] == "unknown"
        assert payload["claims"][0]["refs"] == [evidence_id]
        assert payload["claims"][0]["text"].startswith("The model version")
        assert str(tmp_path) not in markdown.text + snapshot.text


def test_case_lv_web_05_al_01_review_batch_round_zip_partial_return_and_identity_guards(
    monkeypatch, tmp_path
):
    output_root = tmp_path / "round-ledger"
    monkeypatch.setenv("LV_OUTPUT_DIR", str(output_root))
    with _client(monkeypatch, tmp_path / "fp-al-review") as client:
        created = client.post("/api/v1/fp-cases", json={
            "source_name": "reported.png",
            "source_kind": "screenshot",
            "source_base64": base64.b64encode(_png_bytes((160, 60, 20))).decode("ascii"),
            "title": "Review handoff",
        }).json()
        store = client.app.state.fp_case_store
        reference = store.ingest(_png_bytes((20, 80, 170)), "normal.png", "reference")
        case = store.load(created["id"])
        for index, roi in enumerate(([0.1, 0.1, 0.4, 0.4], [0.55, 0.5, 0.9, 0.9])):
            case["candidates"].append({
                "id": f"cand_{index}",
                "source": reference,
                "roi": roi,
                "reason": "Retrieved visual neighbor",
                "reference_category": "normal",
                "evidence_id": case["evidence"][0]["id"],
                "similarity": 0.91 - index / 100,
                "label_status": "folder_label_unreviewed",
                "review": {"verdict": "pending", "reviewer": "", "reason": "", "at": ""},
            })
        case = store.save(case)

        prepared = client.post(f"/api/v1/fp-cases/{case['id']}/batches", json={
            "expected_revision": case["revision"],
        })
        assert prepared.status_code == 201, prepared.text
        saved = prepared.json()["case"]
        batch_id = prepared.json()["batch_id"]
        round_id = prepared.json()["round_id"]
        batch = saved["batches"][0]
        assert batch["candidate_ids"] == ["cand_0", "cand_1"]
        assert batch["unique_images"] == 1
        assert batch["training_export"] is False
        assert batch["round_id"] == round_id

        repeated = client.post(f"/api/v1/fp-cases/{case['id']}/batches", json={
            "expected_revision": saved["revision"],
        })
        assert repeated.status_code == 201, repeated.text
        assert repeated.json()["batch_id"] == batch_id
        assert repeated.json()["round_id"] == round_id
        saved = repeated.json()["case"]

        manifest_response = client.get(f"/api/v1/fp-cases/{case['id']}/batches/{batch_id}/manifest")
        manifest = manifest_response.json()
        assert manifest["purpose"] == "review_only"
        assert manifest["training_export"] is False
        assert manifest["counts"]["total_regions"] == 2
        assert manifest["counts"]["training_ready_images"] == 0
        assert "asset" not in manifest["items"][0]["source"]
        assert str(tmp_path) not in manifest_response.text

        archive_response = client.get(f"/api/v1/fp-cases/{case['id']}/batches/{batch_id}/archive.zip")
        assert archive_response.status_code == 200
        with ZipFile(BytesIO(archive_response.content)) as archive:
            archive_names = archive.namelist()
            assert len([name for name in archive_names if name.startswith("assets/")]) == 1
            assert "review_manifest.json" in archive_names and "README.txt" in archive_names
            portable = json.loads(archive.read("review_manifest.json"))
            assert portable["purpose"] == "review_only"
            assert all(row["review_image"].startswith("assets/") for row in portable["items"])

        partial = json.loads(json.dumps(manifest))
        partial["items"] = [partial["items"][0]]
        partial["items"][0]["review"] = {
            "verdict": "normal", "reviewer": "Reviewer A", "reason": "Matches the approved normal reference.",
        }
        returned = client.post(f"/api/v1/fp-cases/{case['id']}/batches/{batch_id}/return", json={
            "expected_revision": saved["revision"], "manifest": partial,
        })
        assert returned.status_code == 200, returned.text
        result = returned.json()
        assert result["applied"] == 1
        assert result["training_ready_images"] == 0
        assert result["counts"]["normal_regions"] == 1
        assert result["counts"]["pending_regions"] == 1
        reviews = {row["id"]: row["review"]["verdict"] for row in result["case"]["candidates"]}
        assert reviews == {"cand_0": "normal", "cand_1": "pending"}
        assert result["case"]["items"] == []
        assert result["case"]["improvement_status"] == "not_evaluated"

        stale = client.post(f"/api/v1/fp-cases/{case['id']}/batches/{batch_id}/return", json={
            "expected_revision": result["case"]["revision"], "manifest": partial,
        })
        assert stale.status_code == 422 and "過期" in stale.json()["message"]

        fresh_manifest = client.get(f"/api/v1/fp-cases/{case['id']}/batches/{batch_id}/manifest").json()
        forged_training = json.loads(json.dumps(fresh_manifest))
        forged_training["training_export"] = True
        training_flag_mismatch = client.post(f"/api/v1/fp-cases/{case['id']}/batches/{batch_id}/return", json={
            "expected_revision": result["case"]["revision"], "manifest": forged_training,
        })
        assert training_flag_mismatch.status_code == 422

        forged = json.loads(json.dumps(fresh_manifest))
        forged["items"][0]["source"]["sha256"] = "0" * 64
        identity_mismatch = client.post(f"/api/v1/fp-cases/{case['id']}/batches/{batch_id}/return", json={
            "expected_revision": result["case"]["revision"], "manifest": forged,
        })
        assert identity_mismatch.status_code == 422
        assert client.get(f"/api/v1/fp-cases/{case['id']}").json()["revision"] == result["case"]["revision"]

        other = client.post("/api/v1/fp-cases", json={
            "source_name": "other.png", "source_kind": "original",
            "source_base64": base64.b64encode(_png_bytes((5, 140, 90))).decode("ascii"),
        }).json()
        wrong_case = client.post(f"/api/v1/fp-cases/{other['id']}/batches/{batch_id}/return", json={
            "expected_revision": other["revision"], "manifest": forged,
        })
        assert wrong_case.status_code == 422

    events = [json.loads(line) for line in (output_root / "rounds.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [event["kind"] for event in events] == ["start", "batch"]
    assert events[0]["round_id"] == round_id
    assert events[0]["params"]["training_export"] is False
    assert events[1]["n_sent"] == 1  # unique image count, not region count


def _run(client: TestClient, folders: list[Path], *, model: str = "dinov2_vits14") -> dict:
    response = client.post("/api/v1/visualize/jobs", json={
        "folders": [str(folder) for folder in folders],
        "model_id": model,
        "method": "pca",
    })
    assert response.status_code == 202, response.text
    job_id = response.json()["job_id"]
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        status = client.get(f"/api/v1/jobs/{job_id}").json()
        if status["state"] in {"completed", "failed", "cancelled"}:
            return status
        time.sleep(0.02)
    pytest.fail("job did not reach a terminal state within 15 seconds")


def _run_coverage(
    client: TestClient,
    folders: list[Path],
    *,
    model: str = "dinov2_vits14",
    unit: str = "image",
    method: str = "pca",
    dimension: int = 2,
    k: int = 10,
    class_names: list[str] | None = None,
    folder_grant_ids: list[str] | None = None,
) -> dict:
    response = client.post("/api/v1/coverage/jobs", json={
        "folders": [str(folder) for folder in folders],
        "model_id": model,
        "unit": unit,
        "method": method,
        "dimension": dimension,
        "k": k,
        "class_names": class_names or [],
        "folder_grant_ids": folder_grant_ids or [],
    })
    assert response.status_code == 202, response.text
    return _wait_coverage_job(client, response.json()["job_id"])


def _wait_coverage_job(client: TestClient, job_id: str, *, candidate: bool = False) -> dict:
    deadline = time.monotonic() + 15
    job_endpoint = "candidate-jobs" if candidate else "jobs"
    while time.monotonic() < deadline:
        status = client.get(f"/api/v1/coverage/{job_endpoint}/{job_id}").json()
        if status["state"] in {"completed", "failed", "cancelled"}:
            return status
        time.sleep(0.02)
    pytest.fail("coverage job did not reach a terminal state within 15 seconds")


def test_case_lv_web_03_img_01_coverage_sparsity_projection_selection_inputs(
    classifier_fixture, monkeypatch, tmp_path,
):
    """Image coverage keeps high-dimensional sparsity separate from projection."""
    source_hashes = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for folder in classifier_fixture["folders"]
        for path in folder.rglob("*")
        if path.is_file()
    }
    with _client(monkeypatch, tmp_path) as client:
        job = _run_coverage(client, classifier_fixture["folders"], k=2)
        assert job["state"] == "completed", job
        run_id = job["run_id"]
        run_response = client.get(f"/api/v1/coverage/runs/{run_id}")
        assert run_response.status_code == 200
        run = run_response.json()
        vectors = client.app.state.coverage_embeddings[run_id]
        expected = compute_outlier_scores(
            vectors, vectors, k=2, candidates_in_reference=True,
        )
        assert np.allclose(run["sparsity"], expected)
        assert run["sparse_percentile"] == 80
        assert run["sparse_threshold"] == pytest.approx(np.percentile(expected, 80))
        assert run["sparse_count"] == int(np.sum(expected >= np.percentile(expected, 80)))
        assert len(run["points"]) == len(run["records"]) == 4
        assert "image_paths" not in run
        assert run["requested_method"] == "pca"
        assert all(np.isfinite([point["x"], point["y"], point["z"]]).all() for point in run["points"])

        switched = client.post(
            f"/api/v1/coverage/runs/{run_id}/projections",
            json={"method": "tsne", "dimension": 2},
        )
        assert switched.status_code == 200, switched.text
        projection = switched.json()
        assert projection["requested_method"] == "tsne"
        assert projection["method"] == "tsne"
        assert len(projection["points"]) == 4
        assert all(np.isfinite([point["x"], point["y"]]).all() for point in projection["points"])

        small_umap_3d = client.post(
            f"/api/v1/coverage/runs/{run_id}/projections",
            json={"method": "umap", "dimension": 3},
        )
        assert small_umap_3d.status_code == 200, small_umap_3d.text
        fallback_projection = small_umap_3d.json()
        assert fallback_projection["requested_method"] == "umap"
        assert fallback_projection["method"] == "pca"
        assert fallback_projection["dimension"] == 3
        assert any("at least 5 images for a 3d layout" in warning.lower()
                   for warning in fallback_projection["warnings"])
        assert len(fallback_projection["points"]) == 4
        assert all(np.isfinite([point["x"], point["y"], point["z"]]).all()
                   for point in fallback_projection["points"])

        changed_k = client.post(
            f"/api/v1/coverage/runs/{run_id}/sparsity",
            json={"k": 1},
        )
        assert changed_k.status_code == 200, changed_k.text
        sparsity = changed_k.json()
        expected_k1 = compute_outlier_scores(
            vectors, vectors, k=1, candidates_in_reference=True,
        )
        assert sparsity["k"] == 1
        assert np.allclose(sparsity["scores"], expected_k1)
        assert sparsity["sparse_percentile"] == 80

        diagnosis = client.post(f"/api/v1/coverage/runs/{run_id}/root-causes", json={}).json()
        assert diagnosis["sample_count"] == 4
        assert diagnosis["causes"] == []

        thumbnail = client.get(f"/api/v1/coverage/runs/{run_id}/images/0/thumbnail")
        assert thumbnail.status_code == 200
        assert thumbnail.headers["content-type"].startswith("image/jpeg")
        assert client.get(f"/api/v1/coverage/runs/{run_id}/images/999/thumbnail").status_code == 404
        assert client.get("/api/v1/coverage/runs/missing").status_code == 404

    assert source_hashes == {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source_hashes
    }


def test_case_lv_web_03_demo_and_root_causes_use_real_coverage_jobs(monkeypatch, tmp_path):
    with _client(monkeypatch, tmp_path) as client:
        demo = client.post("/api/v1/coverage/demo/jobs", json={"model_id": "dinov2_vits14", "method": "pca"})
        assert demo.status_code == 202, demo.text
        demo_job = _wait_coverage_job(client, demo.json()["job_id"])
        assert demo_job["state"] == "completed", demo_job
        demo_run = client.get(f"/api/v1/coverage/runs/{demo_job['run_id']}").json()
        assert len(demo_run["records"]) >= 3
        assert demo_run["unit"] == "image"

        folder = tmp_path / "diagnostics"
        folder.mkdir()
        for index, color in enumerate(np.random.default_rng(24).integers(0, 255, size=(30, 3))):
            Image.new("RGB", (16, 16), tuple(map(int, color))).save(folder / f"{index:02d}.png")
        job = _run_coverage(client, [folder], k=10)
        assert job["state"] == "completed", job
        result = client.post(f"/api/v1/coverage/runs/{job['run_id']}/root-causes", json={"s1_consistency": 0}).json()
        assert result == {"sample_count": 30, "sparse_count": 6, "causes": [{"cause": "H2 定義歧義", "count": 6}],
                          "add_data_count": 0, "physical_limit_count": 0}


@pytest.mark.parametrize("method", ["umap", "sumap", "lda"])
def test_case_lv_web_03_img_01_projection_3d_small_sample_falls_back_to_pca(method, monkeypatch):
    import sys
    import types

    from react_coverage import coverage_projection

    fake_umap = types.ModuleType("umap")

    def unexpected_umap_call(**_kwargs):
        raise AssertionError("UMAP must not run when the requested 3D layout is underdetermined.")

    fake_umap.UMAP = unexpected_umap_call
    monkeypatch.setitem(sys.modules, "umap", fake_umap)
    embeddings = np.asarray([
        [1.0, 0.0, 0.1, 0.0],
        [0.9, 0.2, 0.0, 0.1],
        [0.0, 1.0, 0.2, 0.0],
        [0.1, 0.9, 0.0, 0.2],
    ])

    coordinates, used_method, warnings = coverage_projection(
        embeddings, ["apple", "apple", "banana", "banana"], method, 3,
    )

    assert used_method == "pca"
    assert coordinates.shape == (4, 3)
    assert np.isfinite(coordinates).all()
    assert any("at least 5 images for a 3d layout" in warning.lower() for warning in warnings)


def test_case_lv_web_03_attr_01_attribute_grid_calibration_and_cell_candidate_readback(
    classifier_fixture, monkeypatch, tmp_path,
):
    """Attribute cells preserve legacy binning, priors, index-only assets, and mining export."""
    source_paths = [
        path for folder in classifier_fixture["folders"] for path in folder.rglob("*")
        if path.is_file()
    ]
    pool = tmp_path / "cell-pool"
    pool.mkdir()
    for index, color in enumerate(((220, 50, 30), (20, 180, 70), (30, 40, 220))):
        Image.new("RGB", (36, 28), color).save(pool / f"pool-{index}.png")
    source_hashes = {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in [*source_paths, *pool.iterdir()]
    }

    with _client(monkeypatch, tmp_path / "attribute-grid") as client:
        job = _run_coverage(client, classifier_fixture["folders"], k=2)
        assert job["state"] == "completed", job
        run_id = job["run_id"]
        base = f"/api/v1/coverage/runs/{run_id}/completeness"
        response = client.post(base, json={
            "axis_x": "label", "axis_y": "brightness", "bins": 3,
            "t_abs": 10, "d_star": 0.6,
        })
        assert response.status_code == 200, response.text
        default = response.json()
        assert default["labels_x"] == ["apple", "banana"]
        assert len(default["labels_y"]) == 3
        assert len(default["cells"]) == 6
        assert sum(cell["n"] for cell in default["cells"]) == 4
        assert all(cell["t"] == 10 for cell in default["cells"])
        assert default["calibrated"] is False
        assert all(len(cell["sample_indices"]) <= 30 for cell in default["cells"])
        assert "image_paths" not in default
        assert all("path" not in cell for cell in default["cells"])

        applied = client.post(base, json={
            "axis_x": "label", "axis_y": "brightness", "bins": 3,
            "t_abs": 10, "d_star": 0.6,
            "frequencies": [
                {"x": 0, "y": 0, "frequency": "低"},
                {"x": 1, "y": 0, "frequency": "不適用"},
                {"x": 0, "y": 1, "frequency": "高"},
            ],
        })
        assert applied.status_code == 200, applied.text
        calibrated = applied.json()
        assert calibrated["calibrated"] is True
        assert next(cell for cell in calibrated["cells"] if (cell["x"], cell["y"]) == (0, 0))["t"] == 4
        assert next(cell for cell in calibrated["cells"] if (cell["x"], cell["y"]) == (0, 1))["t"] == 20
        assert next(cell for cell in calibrated["cells"] if (cell["x"], cell["y"]) == (1, 0))["state"] == "不適用"
        assert calibrated["health"]["counts"]["不適用"] == 1
        invalid_cell = client.post(base, json={
            "axis_x": "label", "axis_y": "brightness", "bins": 3,
            "t_abs": 10, "d_star": 0.6,
            "frequencies": [{"x": 999, "y": 0, "frequency": "低"}],
        })
        assert invalid_cell.status_code == 422

        selected = next(cell for cell in default["cells"] if cell["n"] > 0)
        query_id = str(uuid4())
        mined = client.post(f"{base}/candidates", json={
            "query_id": query_id,
            "folders": [str(pool)], "axis_x": "label", "axis_y": "brightness",
            "bins": 3, "x": selected["x"], "y": selected["y"],
        })
        assert mined.status_code == 200, mined.text
        candidates = mined.json()
        assert candidates["query_id"] == query_id
        assert candidates["total"] == 3
        assert [item["distance"] for item in candidates["items"]] == sorted(
            item["distance"] for item in candidates["items"]
        )
        candidate_index = candidates["items"][0]["index"]
        assert client.get(f"{base}/candidates/{query_id}/{candidate_index}/thumbnail").status_code == 200
        csv_response = client.get(f"{base}/candidates/{query_id}.csv")
        assert csv_response.status_code == 200
        assert csv_response.text.lstrip("\ufeff").splitlines()[0] == "path,distance"
        assert str(pool) in csv_response.text

        empty = next(cell for cell in default["cells"] if cell["n"] == 0)
        other_id = str(uuid4())
        assert client.get(f"{base}/candidates/{other_id}.csv").status_code == 404
        empty_query = client.post(f"{base}/candidates", json={
            "query_id": other_id,
            "folders": [str(pool)], "axis_x": "label", "axis_y": "brightness",
            "bins": 3, "x": empty["x"], "y": empty["y"],
        })
        assert empty_query.status_code == 200, empty_query.text
        assert empty_query.json()["total"] == 3
        assert empty_query.json()["query_id"] == other_id
        assert client.get(f"{base}/candidates/{query_id}.csv").content == csv_response.content

    assert source_hashes == {
        path: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source_hashes
    }


def _object_coverage_fixture(root: Path) -> tuple[list[Path], dict[str, str]]:
    root.mkdir(parents=True, exist_ok=True)
    (root / "classes.txt").write_text("alpha\nbeta\n", encoding="utf-8")
    train, test = root / "train", root / "test"
    specs = [
        (train, "01.png", 0, 0.50, 0.50, 0.95),
        (train, "02.png", 0, 0.10, 0.10, 0.40),
        (train, "03.png", 0, 0.40, 0.40, 0.85),
        (train, "04.png", 0, 0.08, 0.08, 0.75),
        (train, "05.png", 0, 0.60, 0.60, 0.92),
        (train, "06.png", 0, 0.45, 0.45, 0.70),
        (test, "07.png", 0, 0.70, 0.70, 0.88),
        (test, "08.png", 1, 0.50, 0.50, 0.90),
    ]
    hashes: dict[str, str] = {}
    for index, (folder, filename, class_id, width, height, confidence) in enumerate(specs):
        image_dir, label_dir = folder / "images", folder / "labels"
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        image_path = image_dir / filename
        Image.new("RGB", (64, 64), (25 + index * 23, 55 + index * 17, 180 - index * 13)).save(image_path)
        label_path = label_dir / f"{Path(filename).stem}.txt"
        label_path.write_text(
            f"{class_id} 0.5 0.5 {width} {height} {confidence}\n",
            encoding="utf-8",
        )
        hashes[str(image_path)] = hashlib.sha256(image_path.read_bytes()).hexdigest()
        hashes[str(label_path)] = hashlib.sha256(label_path.read_bytes()).hexdigest()
    hashes[str(root / "classes.txt")] = hashlib.sha256((root / "classes.txt").read_bytes()).hexdigest()
    return [train, test], hashes


def _candidate_object_coverage_fixture(root: Path) -> tuple[list[Path], dict[str, str]]:
    root.mkdir(parents=True, exist_ok=True)
    (root / "classes.txt").write_text("beta\nalpha\ngamma\n", encoding="utf-8")
    train, test = root / "train", root / "test"
    specs = [
        (train, "11.png", 1, 0.55, 0.55, 0.92),
        (train, "12.png", 2, 0.45, 0.40, 0.90),
        (test, "13.png", 0, 0.50, 0.50, 0.95),
    ]
    hashes: dict[str, str] = {}
    colors = [(235, 35, 45), (25, 225, 65), (30, 55, 240)]
    for index, (folder, filename, class_id, width, height, confidence) in enumerate(specs):
        image_dir, label_dir = folder / "images", folder / "labels"
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        image_path = image_dir / filename
        Image.new("RGB", (64, 64), colors[index]).save(image_path)
        label_path = label_dir / f"{Path(filename).stem}.txt"
        label_path.write_text(
            f"{class_id} 0.5 0.5 {width} {height} {confidence}\n",
            encoding="utf-8",
        )
        hashes[str(image_path)] = hashlib.sha256(image_path.read_bytes()).hexdigest()
        hashes[str(label_path)] = hashlib.sha256(label_path.read_bytes()).hexdigest()
    hashes[str(root / "classes.txt")] = hashlib.sha256((root / "classes.txt").read_bytes()).hexdigest()
    return [train, test], hashes


def test_case_lv_web_03_obj_01_object_coverage_filters_keep_global_alignment(
    monkeypatch, tmp_path,
):
    """Object filters preserve global indices, supervised labels, class guards, and cropped readback."""
    folders, source_hashes = _object_coverage_fixture(tmp_path / "object-coverage")

    def object_loader(_model_id: str, **_kwargs):
        def embed(crop: Image.Image) -> np.ndarray:
            pixels = np.asarray(crop.convert("RGB"), dtype=np.float32)
            vector = np.zeros(384, dtype=np.float32)
            vector[:3] = pixels.mean(axis=(0, 1)) / 255.0 + 0.01
            vector[3] = crop.width / 100.0
            vector[4] = crop.height / 100.0
            return vector
        return embed

    original_projection = __import__("react_web_shell").coverage_projection
    projected_labels: list[list[str]] = []

    def capture_projection(embeddings, labels, method, dimension):
        assert len(embeddings) == len(labels)
        projected_labels.append(list(labels))
        return original_projection(embeddings, labels, method, dimension)

    monkeypatch.setattr("react_web_shell.coverage_projection", capture_projection)
    source_root = folders[0].parent
    with _client(
        monkeypatch,
        tmp_path / "object-coverage-run",
        object_model_loader=object_loader,
    ) as client:
        job = _run_coverage(client, folders, unit="object", method="pca", k=10)
        assert job["state"] == "completed", job
        run_response = client.get(f"/api/v1/coverage/runs/{job['run_id']}")
        assert run_response.status_code == 200
        run = run_response.json()
        assert run["unit"] == "object"
        assert run["object_policy"] == {"pad": 0.12, "target_res": 224, "head": "cls"}
        assert len(run["records"]) == len(run["points"]) == 8
        assert [record["index"] for record in run["records"]] == list(range(8))
        assert client.post(
            f"/api/v1/coverage/runs/{job['run_id']}/completeness", json={},
        ).status_code == 409
        assert [record["score"] for record in run["records"]] == pytest.approx(
            [0.95, 0.40, 0.85, 0.75, 0.92, 0.70, 0.88, 0.90]
        )
        assert [record["short_px"] for record in run["records"]] == [32, 6, 26, 5, 38, 29, 45, 32]

        filtered_response = client.post(
            f"/api/v1/coverage/runs/{job['run_id']}/object-view",
            json={
                "class_label": None,
                "min_short_px": 10,
                "confidence_min": 0.8,
                "confidence_max": 0.95,
                "method": "lda",
                "dimension": 2,
                "k": 10,
                "block_k": 8,
            },
        )
        assert filtered_response.status_code == 200, filtered_response.text
        filtered = filtered_response.json()
        assert [record["index"] for record in filtered["records"]] == [0, 2, 4, 6, 7]
        assert [point["index"] for point in filtered["points"]] == [0, 2, 4, 6, 7]
        assert [record["label"] for record in filtered["records"]] == [
            "alpha", "alpha", "alpha", "alpha", "beta",
        ]
        assert filtered["method"] == "lda"
        assert projected_labels[-1] == ["alpha", "alpha", "alpha", "alpha", "beta"]
        assert filtered["k"] == 4
        assert [row["label"] for row in filtered["class_summary"]] == ["beta", "alpha"]
        assert [(row["label"], row["count"], row["analyzable"]) for row in filtered["class_summary"]] == [
            ("beta", 1, False), ("alpha", 4, True),
        ]

        alpha_response = client.post(
            f"/api/v1/coverage/runs/{job['run_id']}/object-view",
            json={
                "class_label": "alpha",
                "min_short_px": 10,
                "confidence_min": 0.8,
                "confidence_max": 0.95,
                "method": "pca",
                "dimension": 2,
                "k": 10,
                "block_k": 8,
            },
        )
        alpha = alpha_response.json()
        assert [record["index"] for record in alpha["records"]] == [0, 2, 4, 6]
        assert alpha["block_k"] == 4
        assert len(alpha["blocks"]) == 4
        assert all(point.get("block_id") is not None for point in alpha["points"])

        preview = client.get(f"/api/v1/coverage/runs/{job['run_id']}/images/0/thumbnail?full_context=true")
        assert preview.status_code == 200, preview.text
        image = Image.open(BytesIO(preview.content))
        assert image.size == (64, 64)
        red = np.asarray(image).astype(int)
        assert (red[:, :, 0] - red[:, :, 1]).max() > 85
        # The full-image overlay must describe this run, even if its label
        # file is subsequently edited or removed.
        from interaction import yolo_label_path_for
        snapshot_source = client.app.state.coverage_runs[job["run_id"]]["image_paths"][0]
        snapshot_label = yolo_label_path_for(snapshot_source)
        label_bytes = snapshot_label.read_bytes()
        try:
            snapshot_label.write_text("0 0.1 0.1 0.1 0.1\n")
            assert client.get(f"/api/v1/coverage/runs/{job['run_id']}/images/0/thumbnail?full_context=true").content == preview.content
            snapshot_label.unlink()
            assert client.get(f"/api/v1/coverage/runs/{job['run_id']}/images/0/thumbnail?full_context=true").content == preview.content
        finally:
            snapshot_label.write_bytes(label_bytes)

        beta_response = client.post(
            f"/api/v1/coverage/runs/{job['run_id']}/object-view",
            json={
                "class_label": "beta",
                "min_short_px": 10,
                "confidence_min": 0.8,
                "confidence_max": 0.95,
                "method": "pca",
                "dimension": 2,
                "k": 10,
                "block_k": 8,
            },
        )
        beta = beta_response.json()
        assert [record["index"] for record in beta["records"]] == [7]
        assert beta["blocks"] == []
        assert any("fewer than two objects" in warning for warning in beta["warnings"])

        thumbnail = client.get(f"/api/v1/coverage/runs/{job['run_id']}/images/0/thumbnail")
        assert thumbnail.status_code == 200
        cropped = Image.open(BytesIO(thumbnail.content))
        assert cropped.size[0] < 64 and cropped.size[1] < 64
        invalid = client.post(
            f"/api/v1/coverage/runs/{job['run_id']}/object-view",
            json={"confidence_min": 0.9, "confidence_max": 0.1},
        )
        assert invalid.status_code == 422
        path = next(path for folder in folders for path in (folder / "images").glob(run["records"][0]["filename"]))
        original_content = path.read_bytes()
        try:
            Image.new("RGB", (64, 64), (0, 255, 0)).save(path)
            assert client.get(f"/api/v1/coverage/runs/{job['run_id']}/images/0/thumbnail").content == thumbnail.content
            assert client.get(f"/api/v1/coverage/runs/{job['run_id']}/images/0/thumbnail?full_context=true").status_code == 409
            path.unlink()
            assert client.get(f"/api/v1/coverage/runs/{job['run_id']}/images/0/thumbnail").content == thumbnail.content
        finally:
            path.write_bytes(original_content)

    assert source_hashes == {
        path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
        for path in source_hashes
    }


def test_case_lv_web_03_auto_coverage_uses_yolo_annotations_and_taxonomy_fallback(monkeypatch, tmp_path):
    folders, _ = _object_coverage_fixture(tmp_path / "auto-coverage")
    parent = folders[0].parent
    (parent / "classes.txt").unlink()
    yaml = parent / "data.yaml"
    yaml.write_text("names: [First class, Second class]\n", encoding="utf-8")

    def object_loader(_model_id, **_kwargs):
        return lambda crop: np.asarray(crop.convert("RGB"), dtype=np.float32).mean(axis=(0, 1))

    with _client(monkeypatch, tmp_path, object_model_loader=object_loader) as client:
        analyzed = _run_coverage(client, folders, unit="auto")
        assert analyzed["state"] == "completed", analyzed
        run = client.get(f"/api/v1/coverage/runs/{analyzed['run_id']}").json()
        assert run["unit"] == "object"
        assert {record["label"] for record in run["records"]} == {"First class", "Second class"}

        yaml.unlink()
        unnamed = _run_coverage(client, folders, unit="auto")
        assert unnamed["state"] == "completed", unnamed
        run = client.get(f"/api/v1/coverage/runs/{unnamed['run_id']}").json()
        assert {record["label"] for record in run["records"]} == {"class_0", "class_1"}


def test_case_lv_web_03_ref_01_candidate_pool_reference_and_class_name_alignment(
    monkeypatch, tmp_path,
):
    """Candidate mining and reference roles preserve taxonomy, indices, coverage and cart identity."""
    main_folders, main_hashes = _object_coverage_fixture(tmp_path / "reference-main")
    candidate_folders, candidate_hashes = _candidate_object_coverage_fixture(
        tmp_path / "reference-candidates",
    )

    def object_loader(_model_id: str, **_kwargs):
        def embed(crop: Image.Image) -> np.ndarray:
            pixels = np.asarray(crop.convert("RGB"), dtype=np.float32)
            vector = np.zeros(384, dtype=np.float32)
            vector[:3] = pixels.mean(axis=(0, 1)) / 255.0 + 0.01
            vector[3] = crop.width / 100.0
            vector[4] = crop.height / 100.0
            return vector
        return embed

    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "candidate-cache"))
    monkeypatch.setenv("CIM_LOG_DIR", str(tmp_path / "coverage-labeling"))
    monkeypatch.setenv("LV_OUTPUT_DIR", str(tmp_path / "coverage-output"))
    app = create_app(
        model_catalog=lambda: ["dinov2_vits14"],
        model_loader=lambda _model: _fake_embedder(),
        object_model_loader=object_loader,
    )
    with TestClient(app) as client:
        main_job = _run_coverage(client, main_folders, unit="object", method="pca", k=2)
        assert main_job["state"] == "completed", main_job
        run_id = main_job["run_id"]
        created = client.post(
            f"/api/v1/coverage/runs/{run_id}/candidates/jobs",
            json={"folders": [str(folder) for folder in candidate_folders]},
        )
        assert created.status_code == 202, created.text
        job_id = created.json()["job_id"]
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            candidate_job = client.get(f"/api/v1/coverage/candidate-jobs/{job_id}").json()
            if candidate_job["state"] in {"completed", "failed", "cancelled"}:
                break
            time.sleep(0.02)
        else:
            pytest.fail("coverage candidate job did not finish within 15 seconds")
        assert candidate_job["state"] == "completed", candidate_job
        assert candidate_job["run_id"] == run_id

        base_request = {
            "role": "pool",
            "class_label": None,
            "min_short_px": 10,
            "confidence_min": 0.8,
            "confidence_max": 1.0,
            "method": "lda",
            "dimension": 2,
            "k": 2,
            "limit": 12,
        }
        pool_response = client.post(
            f"/api/v1/coverage/runs/{run_id}/candidate-view",
            json=base_request,
        )
        assert pool_response.status_code == 200, pool_response.text
        pool = pool_response.json()
        assert pool["role"] == "pool"
        assert pool["method"] == "lda"
        assert pool["candidate_count"] == 3
        assert [point["label"] for point in pool["candidate_points"]] == [
            "alpha", "gamma", "beta",
        ]
        assert [point["index"] for point in pool["candidate_points"]] == [0, 1, 2]
        assert all(point["provisional_label"] in {"alpha", "beta"}
                   for point in pool["candidate_points"])
        assert pool["work_indices"]
        assert pool["work_scores"]
        assert all(np.isfinite([point["x"], point["y"], point["score"]]).all()
                   for point in pool["candidate_points"])

        from labeling_handoff import handoff_root, load_spec
        from react_visualize import legacy_object_crop_jpeg

        sent_pool = client.post(f"/api/v1/coverage/runs/{run_id}/candidates/labeling", json={
            "view_id": pool["labeling_view_id"], "count": 1,
        })
        assert sent_pool.status_code == 201, sent_pool.text
        handoff = sent_pool.json()
        assert handoff["task"] == "fresh" and handoff["source"] == "gap_filler" and handoff["sent"] == 1
        handoff_folder = handoff_root() / handoff["handoff_id"]
        spec = load_spec(handoff_folder)
        item = spec["items"][0]
        first_ranked = pool["work_indices"][0]
        assert item["lv_index"] == first_ranked
        point = next(point for point in pool["candidate_points"] if point["index"] == first_ranked)
        assert item["original_label"] == point["provisional_label"]
        assert spec["payload"] == {"kind": "gap_filler", "scores": {str(first_ranked): pool["work_scores"][str(first_ranked)]}}
        assert item["filename"] == f"{Path(point['filename']).stem}__obj0.jpg"
        original_path = app.state.coverage_candidates[run_id]["image_paths"][first_ranked]
        pool_csv = client.post(f"/api/v1/coverage/runs/{run_id}/candidates/worklist.csv", json={
            "view_id": pool["labeling_view_id"], "count": 1,
        })
        assert pool_csv.headers["content-disposition"] == 'attachment; filename="gap_fillers.csv"'
        assert list(csv.DictReader(StringIO(pool_csv.content.decode("utf-8-sig")))) == [{
            "rank": "1", "path": str(original_path), "score": f"{pool['work_scores'][str(first_ranked)]:.6f}",
            "provisional_label": point["provisional_label"],
        }]
        with Image.open(original_path) as original:
            expected_crop = legacy_object_crop_jpeg(original, point["bbox"], 0.12)
        assert (handoff_folder / item["image"]).read_bytes() == expected_crop
        assert not list((handoff_folder / "images").glob("*.txt"))
        rejected = client.post(f"/api/v1/coverage/runs/{run_id}/candidates/labeling", json={
            "view_id": pool["labeling_view_id"], "count": 1,
        })
        assert rejected.status_code == 422

        reference_response = client.post(
            f"/api/v1/coverage/runs/{run_id}/candidate-view",
            json={**base_request, "role": "reference"},
        )
        assert reference_response.status_code == 200, reference_response.text
        reference = reference_response.json()
        assert reference["recall"] is not None
        assert 0.0 <= reference["recall"] <= 1.0
        assert reference["uncovered_count"] == len(reference["work_indices"])
        sent_reference = client.post(f"/api/v1/coverage/runs/{run_id}/candidates/labeling", json={
            "view_id": reference["labeling_view_id"], "count": 1, "include_handled": True,
            "new_round": False, "round_id": handoff["round_id"],
        })
        assert sent_reference.status_code == 201, sent_reference.text
        assert sent_reference.json()["source"] == "reference"
        assert sent_reference.json()["round_id"] == handoff["round_id"]
        reference_csv = client.post(f"/api/v1/coverage/runs/{run_id}/candidates/worklist.csv", json={
            "view_id": reference["labeling_view_id"], "count": 1,
        })
        assert reference_csv.headers["content-disposition"] == 'attachment; filename="reference_gaps.csv"'
        rounds = client.get("/api/v1/rounds").json()["rounds"]
        assert len(rounds) == 1 and len(rounds[0]["batches"]) == 2
        gamma = next(row for row in reference["class_gaps"] if row["label"] == "gamma")
        assert gamma == {
            "label": "gamma",
            "main_count": 0,
            "candidate_count": 1,
            "uncovered_count": gamma["uncovered_count"],
            "state": "missing",
        }

        missing_class = client.post(
            f"/api/v1/coverage/runs/{run_id}/candidate-view",
            json={**base_request, "role": "reference", "class_label": "ghost"},
        )
        assert missing_class.status_code == 200, missing_class.text
        assert missing_class.json()["candidate_count"] == 0
        assert any("No candidate objects match ghost" in warning
                   for warning in missing_class.json()["warnings"])

        candidate_only_class = client.post(
            f"/api/v1/coverage/runs/{run_id}/candidate-view",
            json={**base_request, "role": "reference", "class_label": "gamma"},
        )
        assert candidate_only_class.status_code == 200, candidate_only_class.text
        candidate_only = candidate_only_class.json()
        assert candidate_only["main_count"] == 0
        assert candidate_only["candidate_count"] == 1
        assert candidate_only["recall"] is None
        assert candidate_only["candidate_points"][0]["provisional_label"] == ""
        assert any("coverage cannot be measured" in warning
                   for warning in candidate_only["warnings"])

        empty_reference = client.post(
            f"/api/v1/coverage/runs/{run_id}/candidate-view",
            json={**base_request, "role": "reference", "min_short_px": 1000},
        )
        assert empty_reference.status_code == 200, empty_reference.text
        empty_view = empty_reference.json()
        assert empty_view["main_count"] == 0
        assert empty_view["candidate_count"] == 3
        assert [point["index"] for point in empty_view["candidate_points"]] == [0, 1, 2]
        assert empty_view["recall"] is None
        assert empty_view["work_indices"] == []
        assert any("no main records match" in warning.lower() for warning in empty_view["warnings"])

        thumbnail = client.get(
            f"/api/v1/coverage/runs/{run_id}/candidates/0/thumbnail",
        )
        assert thumbnail.status_code == 200
        assert Image.open(BytesIO(thumbnail.content)).size[0] < 64
        added = client.post(
            f"/api/v1/coverage/runs/{run_id}/candidates/curation",
            json={"indices": [1], "source": "reference_class", "scores": {"1": 0.37}},
        )
        assert added.status_code == 201, added.text
        assert added.json()["added"] == 1
        item = added.json()["items"][0]
        assert item["label"] == "gamma"
        assert item["source"] == "reference_class"
        assert item["score"] == pytest.approx(0.37)
        assert item["level"] == "object"
        assert item["obj_index"] == 0

        # Plant a near-exact candidate for a particular legacy block and
        # request it under a method whose fixed reference needs PCA fallback.
        app.state.coverage_candidates[run_id]["embeddings"][0] = app.state.coverage_embeddings[run_id][0]
        block_input = {**base_request, "class_label": "alpha", "method": "tsne", "block_k": 8}
        object_view = client.post(f"/api/v1/coverage/runs/{run_id}/object-view", json=block_input).json()
        block_id = next(point["block_id"] for point in object_view["points"] if point["index"] == 0)
        blocked = client.post(f"/api/v1/coverage/runs/{run_id}/candidate-view", json={**block_input, "block_id": block_id})
        assert blocked.status_code == 200, blocked.text
        block = blocked.json()
        assert block["block_id"] == block_id
        assert block["labeling_view_id"] is None
        assert block["block_view_id"]
        assert block["main_sparse_percentile"] == 80
        assert block["method"] == "pca"
        assert block["work_indices"] == [0]
        assert block["work_scores"]["0"] == pytest.approx(0.0, abs=1e-6)
        assert next(point["block_id"] for point in block["main_points"] if point["index"] == 0) == block_id
        block_preview = client.get(f"/api/v1/coverage/runs/{run_id}/candidates/0/thumbnail?full_context=true")
        assert Image.open(BytesIO(block_preview.content)).size == (64, 64)
        from interaction import yolo_label_path_for
        candidate_label = yolo_label_path_for(app.state.coverage_candidates[run_id]["image_paths"][0])
        label_bytes = candidate_label.read_bytes()
        try:
            candidate_label.write_text("0 0.1 0.1 0.1 0.1\n")
            assert client.get(f"/api/v1/coverage/runs/{run_id}/candidates/0/thumbnail?full_context=true").content == block_preview.content
        finally:
            candidate_label.write_bytes(label_bytes)
        block_curation = client.post(f"/api/v1/coverage/runs/{run_id}/candidates/curation", json={
            "indices": [0], "source": "objcov_backfill", "block_view_id": block["block_view_id"],
            "scores": {"0": 100}, "reason": "An untrusted caller cannot alter block provenance",
        })
        assert block_curation.status_code == 201, block_curation.text
        backfill = next(item for item in block_curation.json()["items"] if item["source"] == "objcov_backfill")
        assert backfill["reason"] == f"backfill alpha #block{block_id}"
        assert backfill["score"] == pytest.approx(block["work_scores"]["0"])
        assert block_curation.json()["journal_recorded"] is True
        from curation_journal import list_entries

        journal = list_entries()
        assert len(journal) == 1
        assert journal[0]["reason"] == f"backfill alpha #block{block_id}"
        candidate_path = app.state.coverage_candidates[run_id]["image_paths"][0]
        assert journal[0]["items"][0]["filename"] == "11__obj0.jpg"
        with Image.open(candidate_path) as original:
            crop = legacy_object_crop_jpeg(original, block["work_records"][0]["bbox"], 0.12)
        assert journal[0]["items"][0]["sha256"] == hashlib.sha256(crop).hexdigest()

        candidate_source = Path(candidate_path)
        source_bytes = candidate_source.read_bytes()
        Image.new("RGB", (64, 64), (1, 2, 3)).save(candidate_source)
        assert client.get(f"/api/v1/coverage/runs/{run_id}/candidates/0/thumbnail").content == thumbnail.content
        assert client.get(f"/api/v1/coverage/runs/{run_id}/candidates/0/thumbnail?full_context=true").status_code == 409
        candidate_source.unlink()
        assert client.get(f"/api/v1/coverage/runs/{run_id}/candidates/0/thumbnail").content == thumbnail.content
        candidate_source.write_bytes(source_bytes)

    for path, digest in {**main_hashes, **candidate_hashes}.items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest

    with _client(monkeypatch, tmp_path / "coverage-taxonomy", object_model_loader=object_loader) as client:
        manual = _run_coverage(client, main_folders, unit="object", class_names=["Renamed alpha", "Renamed beta"])
        assert manual["state"] == "completed", manual
        records = client.get(f"/api/v1/coverage/runs/{manual['run_id']}").json()["records"]
        assert {record["label"] for record in records} == {"Renamed alpha", "Renamed beta"}


def test_case_lv_web_03_labeling_revalidates_candidate_grant_and_original_bytes(monkeypatch, tmp_path):
    from fastapi import HTTPException
    from labeling_handoff import handoff_root, list_pending, load_spec

    main, candidate = tmp_path / "main", tmp_path / "candidate"
    for folder, color in [(main, (220, 70, 45)), (candidate, (35, 210, 95))]:
        (folder / "sample").mkdir(parents=True)
        Image.new("RGB", (26, 24), color).save(folder / "sample" / "sample.png")
    source = candidate / "sample" / "sample.png"
    original = source.read_bytes()
    grants = {"main": main, "candidate": candidate}
    checks = []

    def resolve_grant(grant_id, _app_id):
        checks.append(grant_id)
        if grant_id not in grants:
            raise HTTPException(status_code=403, detail="revoked test grant")
        return grants[grant_id]

    monkeypatch.setenv("NATIVEAPP_APP_ID", "visuallatent")
    monkeypatch.setenv("CIM_LOG_DIR", str(tmp_path / "native-labeling"))
    monkeypatch.setenv("LV_OUTPUT_DIR", str(tmp_path / "native-output"))
    monkeypatch.setattr("react_web_shell._resolve_nativeapp_folder_grant", resolve_grant)
    with _client(monkeypatch, tmp_path) as client:
        completed = _run_coverage(client, [main], folder_grant_ids=["main"])
        assert completed["state"] == "completed", completed
        base = f"/api/v1/coverage/runs/{completed['run_id']}"
        candidate_job = client.post(base + "/candidates/jobs", json={"folders": [str(candidate)], "folder_grant_ids": ["candidate"]})
        assert candidate_job.status_code == 202, candidate_job.text
        ready = _wait_coverage_job(client, candidate_job.json()["job_id"], candidate=True)
        assert ready["state"] == "completed", ready
        view = client.post(base + "/candidate-view", json={}).json()
        request = {"view_id": view["labeling_view_id"], "count": 1}

        del grants["candidate"]
        assert client.post(base + "/candidates/labeling", json=request).status_code == 403
        forbidden_csv = client.post(base + "/candidates/worklist.csv", json=request)
        assert forbidden_csv.status_code == 403 and str(source) not in forbidden_csv.text
        assert not list_pending()
        grants["candidate"] = candidate
        source.write_bytes(b"changed after coverage analysis")
        try:
            assert client.post(base + "/candidates/labeling", json=request).status_code == 409
            assert not list_pending()
        finally:
            source.write_bytes(original)
        sent = client.post(base + "/candidates/labeling", json=request)
        assert sent.status_code == 201, sent.text
        folder = handoff_root() / sent.json()["handoff_id"]
        item = load_spec(folder)["items"][0]
        assert (folder / item["image"]).read_bytes() == original == source.read_bytes()
        assert checks.count("candidate") == 5


def test_case_lv_web_01_ic_01_discovery(classifier_fixture, monkeypatch, tmp_path):
    """AC1: React API preserves Streamlit classifier order, labels, and splits."""
    baseline = discover_images_classifier(classifier_fixture["folders"], allow_flat=True)
    baseline_readable = [
        record for record in baseline
        if Path(record["path"]).name != "broken.jpg"
    ]

    with _client(monkeypatch, tmp_path) as client:
        job = _run(client, classifier_fixture["folders"])
        assert job["state"] == "completed", job
        run = client.get(f"/api/v1/runs/{job['run_id']}").json()

    actual = [(r["filename"], r["split"], r["label"]) for r in run["records"]]
    expected = [(Path(r["path"]).name, r["split"], r["label"]) for r in baseline_readable]
    assert actual == expected
    assert run["embedding_shape"] == [4, 384]
    assert run["embedding_finite"] is True
    assert run["embedding_nonzero"] is True
    assert len(run["points"]) == 4
    assert all(np.isfinite([point["x"], point["y"]]).all() for point in run["points"])


def test_case_lv_web_01_ic_01_nativeapp_folder_grant_uses_public_loopback_api(
    monkeypatch, tmp_path
):
    granted = tmp_path / "approved image folder"
    granted.mkdir()
    monkeypatch.setenv("NATIVEAPP_API", "http://127.0.0.1:8765")
    calls = []

    class Response(BytesIO):
        pass

    def resolve(request, timeout):
        calls.append(request)
        assert request.full_url == "http://127.0.0.1:8765/host/grants/resolve"
        assert request.get_method() == "POST"
        assert request.get_header("Origin") is None
        assert timeout == 10
        assert json.loads(request.data) == {
            "app_id": "visuallatent", "grant_id": "hostgrant_fixture",
        }
        return Response(json.dumps({
            "app_id": "visuallatent",
            "grant_id": "hostgrant_fixture",
            "path": str(granted),
            "display_name": granted.name,
        }).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", resolve)
    assert react_web_shell._resolve_nativeapp_folder_grant(
        "hostgrant_fixture", "visuallatent",
    ) == granted.resolve()
    assert len(calls) == 1

    monkeypatch.setenv("NATIVEAPP_API", "https://example.com")
    with pytest.raises(react_web_shell.HTTPException) as rejected:
        react_web_shell._resolve_nativeapp_folder_grant("hostgrant_fixture", "visuallatent")
    assert rejected.value.status_code == 503
    assert len(calls) == 1


def test_case_lv_web_01_ic_01_nativeapp_grant_required_and_bound_to_selected_folder(
    classifier_fixture, monkeypatch, tmp_path
):
    granted = classifier_fixture["folders"][0].resolve()
    other = tmp_path / "different-folder"
    other.mkdir()
    calls = []
    monkeypatch.setenv("NATIVEAPP_APP_ID", "visuallatent")
    monkeypatch.setattr(
        react_web_shell,
        "_resolve_nativeapp_folder_grant",
        lambda grant_id, app_id: calls.append((grant_id, app_id)) or granted,
    )

    with _client(monkeypatch, tmp_path / "nativeapp-grant", embedder=_fake_embedder()) as client:
        missing = client.post("/api/v1/visualize/jobs", json={
            "folders": [str(granted)], "folder_grant_ids": [None],
            "model_id": "dinov2_vits14", "method": "pca",
        })
        assert missing.status_code == 403
        assert missing.json()["code"] == "FOLDER_GRANT_REQUIRED"

        mismatched = client.post("/api/v1/visualize/jobs", json={
            "folders": [str(other)], "folder_grant_ids": ["hostgrant_fixture"],
            "model_id": "dinov2_vits14", "method": "pca",
        })
        assert mismatched.status_code == 403
        assert mismatched.json()["code"] == "FOLDER_GRANT_MISMATCH"
        assert "hostgrant_fixture" not in mismatched.text
        assert str(granted) not in mismatched.text

        mismatched_token = client.post("/api/v1/visualize/jobs", json={
            "folders": ["@nativeapp-folder:other"], "folder_grant_ids": ["hostgrant_fixture"],
            "model_id": "dinov2_vits14", "method": "pca",
        })
        assert mismatched_token.status_code == 403
        assert mismatched_token.json()["code"] == "FOLDER_GRANT_MISMATCH"

        created = client.post("/api/v1/visualize/jobs", json={
            "folders": [str(granted)], "folder_grant_ids": ["hostgrant_fixture"],
            "model_id": "dinov2_vits14", "method": "pca",
        })
        assert created.status_code == 202, created.text
        assert str(granted) not in created.text
        job_id = created.json()["job_id"]
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            status = client.get(f"/api/v1/jobs/{job_id}").json()
            if status["state"] in {"completed", "failed", "cancelled"}:
                break
            time.sleep(0.02)
        assert status["state"] == "completed", status
        run = client.get(f"/api/v1/runs/{status['run_id']}")
        assert run.status_code == 200
        assert len(run.json()["records"]) == 3

    assert calls == [
        ("hostgrant_fixture", "visuallatent"),
        ("hostgrant_fixture", "visuallatent"),
    ]


def test_case_lv_web_01_ic_01_selected_image_is_run_bound(
    classifier_fixture, monkeypatch, tmp_path
):
    """AC3: a selected scatter point serves only its matching run record image."""
    with _client(monkeypatch, tmp_path) as client:
        job = _run(client, classifier_fixture["folders"])
        run = client.get(f"/api/v1/runs/{job['run_id']}").json()
        index = next(i for i, row in enumerate(run["records"]) if row["filename"] == "03.png")
        image = client.get(f"/api/v1/runs/{job['run_id']}/images/{index}")
        invalid = client.get(f"/api/v1/runs/{job['run_id']}/images/999")

    assert image.status_code == 200
    assert image.content == (classifier_fixture["root"] / "train" / "banana" / "03.png").read_bytes()
    assert invalid.status_code == 404
    assert set(invalid.json()) == {"code", "message", "request_id"}
    assert invalid.json()["code"] == "NOT_FOUND"


def test_case_lv_web_04_ctx_01_diagnostic_reference_tracks_source_and_run(
    classifier_fixture, monkeypatch, tmp_path
):
    calls: list[str] = []
    with _client(monkeypatch, tmp_path, embedder=_fake_embedder(calls)) as client:
        job = _run(client, classifier_fixture["folders"])
        assert job["state"] == "completed", job
        run_id = job["run_id"]
        run = client.get(f"/api/v1/runs/{run_id}").json()
        index = next(i for i, record in enumerate(run["records"]) if record["filename"] == "03.png")
        source = classifier_fixture["root"] / "train" / "banana" / "03.png"
        expected_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        inference_calls_after_run = len(calls)

        created = client.post("/api/v1/diagnostic-references", json={
            "run_id": run_id,
            "record_index": index,
            "model_id": "dinov2_vits14",
        })
        assert created.status_code == 201, created.text
        reference = created.json()
        assert reference["status"] == "current"
        assert reference["filename"] == "03.png"
        assert reference["label"] == "banana"
        assert reference["split"] == "train"
        assert reference["source_sha256"] == expected_hash
        assert "source_path" not in reference
        assert str(classifier_fixture["root"]) not in created.text

        current = client.get(
            f"/api/v1/diagnostic-references/{reference['context_id']}",
            params={"current_run_id": run_id},
        ).json()
        assert current["status"] == "current"

        source.write_bytes(source.read_bytes() + b"changed after the Visualize run")
        stale = client.get(
            f"/api/v1/diagnostic-references/{reference['context_id']}",
            params={"current_run_id": run_id},
        ).json()
        incompatible = client.get(
            f"/api/v1/diagnostic-references/{reference['context_id']}",
            params={"current_run_id": "new-visualize-run"},
        ).json()
        invalid_index = client.post("/api/v1/diagnostic-references", json={
            "run_id": run_id,
            "record_index": 999,
            "model_id": "dinov2_vits14",
        })
        public_run = client.get(f"/api/v1/runs/{run_id}").json()

    assert stale["status"] == "stale"
    assert "SHA-256 changed" in stale["reason"]
    assert incompatible["status"] == "incompatible"
    assert invalid_index.status_code == 422
    assert invalid_index.json()["code"] == "INVALID_RECORD_INDEX"
    assert "_source_sha256" not in public_run
    assert len(calls) == inference_calls_after_run


def test_case_lv_web_04_head_01_exact_resolution_head_build_and_reuse(
    classifier_fixture, monkeypatch, tmp_path
):
    diagnostic_calls: list[tuple[int, str, bool, str]] = []

    def diagnostic_loader(model_id: str, resolution: int, keep_aspect: bool, pooling: str):
        diagnostic_calls.append((resolution, model_id, keep_aspect, pooling))

        def embed(path: Path) -> np.ndarray:
            pixels = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
            vector = np.zeros(384, dtype=np.float32)
            vector[:3] = pixels.mean(axis=(0, 1)) / 255.0
            vector[3] = resolution / 448.0
            return vector

        return embed

    with _client(
        monkeypatch,
        tmp_path,
        diagnostic_model_loader=diagnostic_loader,
    ) as client:
        job = _run(client, classifier_fixture["folders"])
        assert job["state"] == "completed", job
        run_id = job["run_id"]
        run = client.get(f"/api/v1/runs/{run_id}").json()
        reference = client.post("/api/v1/diagnostic-references", json={
            "run_id": run_id,
            "record_index": 0,
            "model_id": "dinov2_vits14",
        }).json()
        context_id = reference["context_id"]

        before = client.get(
            f"/api/v1/diagnostic-references/{context_id}/heads/224",
            params={"current_run_id": run_id},
        ).json()
        head_224 = client.post(
            f"/api/v1/diagnostic-references/{context_id}/heads",
            json={"current_run_id": run_id, "resolution": 224},
        )
        reused_224 = client.post(
            f"/api/v1/diagnostic-references/{context_id}/heads",
            json={"current_run_id": run_id, "resolution": 224},
        ).json()
        head_336 = client.post(
            f"/api/v1/diagnostic-references/{context_id}/heads",
            json={"current_run_id": run_id, "resolution": 336},
        ).json()
        head_448 = client.post(
            f"/api/v1/diagnostic-references/{context_id}/heads",
            json={"current_run_id": run_id, "resolution": 448},
        ).json()
        ready_336 = client.get(
            f"/api/v1/diagnostic-references/{context_id}/heads/336",
            params={"current_run_id": run_id},
        ).json()
        incompatible = client.post(
            f"/api/v1/diagnostic-references/{context_id}/heads",
            json={"current_run_id": "different-run", "resolution": 224},
        )
        public_run = client.get(f"/api/v1/runs/{run_id}").json()
        replacement_run = _run(client, classifier_fixture["folders"])
        old_run_status = client.get(
            f"/api/v1/diagnostic-references/{context_id}/heads/224",
            params={"current_run_id": run_id},
        ).json()

    assert replacement_run["state"] == "completed", replacement_run
    assert old_run_status["status"] == "incompatible"
    assert before.get("status") == "not_ready", before
    assert head_224.status_code == 200, head_224.text
    assert head_224.json()["status"] == "ready"
    assert head_224.json()["resolution"] == 224
    assert head_224.json()["training_samples"] == len(run["records"])
    assert head_224.json()["predicted_class"] in {"apple", "banana"}
    assert head_224.json()["actual_class"] == run["records"][0]["label"]
    assert head_224.json()["oof_available"] is True
    assert head_224.json()["oof_folds"] == 2
    assert head_224.json()["sample_oof"]["actual"] == run["records"][0]["label"]
    assert "grouped holdout" in head_224.json()["oof_limitations"]
    assert set(head_224.json()["classes"]) == {"apple", "banana"}
    assert reused_224["reused"] is True
    assert head_336["resolution"] == 336
    assert head_448["resolution"] == 448
    assert ready_336["status"] == "ready"
    assert ready_336["reused"] is True
    assert diagnostic_calls.count((336, "dinov2_vits14", False, "cls")) == 1
    assert diagnostic_calls.count((448, "dinov2_vits14", False, "cls")) == 1
    assert all(call[0] in {336, 448} for call in diagnostic_calls)
    assert incompatible.status_code == 409
    assert incompatible.json()["code"] == "INCOMPATIBLE_DIAGNOSTIC_RUN"
    assert "_source_sha256" not in public_run


def test_case_lv_web_04_expl_01_explicit_attention_and_signed_gradcam_evidence(
    classifier_fixture, monkeypatch, tmp_path
):
    """Attention is head-free, while Grad-CAM requires an exact compatible head."""
    import dino_explain
    import gradcam_explain

    attention_calls = []
    gradcam_calls = []
    checkpoint = classifier_fixture["root"] / "fixture-checkpoint.pth"
    checkpoint.write_bytes(b"test checkpoint identity")

    class FakeExplainer:
        pass

    def fake_attention(request, *, explainer=None):
        attention_calls.append(request)
        return types.SimpleNamespace(
            raw_patch_scores=np.array([[0.2, 0.8], [0.1, 0.4]], dtype=np.float32),
            display_patch_scores=np.array([[0.25, 1.0], [0.125, 0.5]], dtype=np.float32),
            grid=(2, 2),
            patch_size=14,
            method=request.method,
            input_image=request.image,
            warnings=("Attention is not a defect mask.",),
        )

    def fake_gradcam(request, head, *, target_class, explainer=None, attribution_method="global_channel"):
        gradcam_calls.append((request, target_class, head, explainer))
        return types.SimpleNamespace(
            attribution_method=attribution_method,
            raw_patch_scores=np.array([[-1.0, 2.0], [0.5, -0.25]], dtype=np.float32),
            display_patch_scores=np.array([[-0.5, 1.0], [0.25, -0.125]], dtype=np.float32),
            grid=(2, 2),
            patch_size=14,
            input_image=request.image,
            target_class=target_class or "banana",
            target_score=0.75,
            reference_class="apple",
            predicted_class="banana",
            predicted_probability=0.7,
            runner_up_class="apple",
            runner_up_probability=0.3,
            probability_margin=0.4,
            target_probability=0.7,
            reference_probability=0.3,
            is_predicted_target=(target_class in (None, "banana")),
            positive_mass=2.5,
            negative_mass=1.25,
            faithfulness={"available": True, "status": "supported"},
            head_diagnostics={"available": False},
            sample_oof=None,
            warnings=("Signed evidence is not segmentation.",),
        )

    monkeypatch.setattr(dino_explain, "_resolve_checkpoint", lambda *_args, **_kwargs: checkpoint)
    monkeypatch.setattr(
        dino_explain,
        "get_explainer",
        lambda *_args, **_kwargs: (FakeExplainer(), checkpoint),
    )
    monkeypatch.setattr(dino_explain, "attention_map", fake_attention)
    monkeypatch.setattr(gradcam_explain, "token_gradcam_map", fake_gradcam)

    def diagnostic_loader(model_id: str, resolution: int, keep_aspect: bool, pooling: str):
        def embed(path: Path) -> np.ndarray:
            pixels = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
            vector = np.zeros(384, dtype=np.float32)
            vector[:3] = pixels.mean(axis=(0, 1)) / 255.0
            vector[3] = resolution / 448.0
            return vector
        return embed

    def object_loader(_model, **_policy):
        return lambda image: np.asarray(image).mean(axis=(0, 1)).astype(np.float32) / 255.0

    with _client(
        monkeypatch,
        tmp_path,
        diagnostic_model_loader=diagnostic_loader,
        object_model_loader=object_loader,
    ) as client:
        job = _run(client, classifier_fixture["folders"])
        run_id = job["run_id"]
        run = client.get(f"/api/v1/runs/{run_id}").json()
        reference = client.post("/api/v1/diagnostic-references", json={
            "run_id": run_id, "record_index": 0, "model_id": "dinov2_vits14",
        }).json()
        context_id = reference["context_id"]
        unavailable = client.post(
            f"/api/v1/diagnostic-references/{context_id}/explanations",
            json={
                "current_run_id": run_id, "resolution": 224,
                "method": "gradcam",
            },
        )
        headless = client.post(f"/api/v1/diagnostic-references/{context_id}/explanations", json={
            "current_run_id": run_id, "resolution": 224, "method": "attention",
        })
        assert headless.status_code == 200, headless.text
        assert headless.json()["predicted_class"] is None
        assert headless.json()["class_probabilities"] == []
        assert headless.json()["scope"] == "whole_image"
        head = client.post(
            f"/api/v1/diagnostic-references/{context_id}/heads",
            json={"current_run_id": run_id, "resolution": 224},
        )
        source_path = classifier_fixture["root"] / run["records"][0]["split"] / run["records"][0]["label"] / run["records"][0]["filename"]
        source_before = hashlib.sha256(source_path.read_bytes()).hexdigest()
        attention = client.post(
            f"/api/v1/diagnostic-references/{context_id}/explanations",
            json={
                "current_run_id": run_id,
                "resolution": 224,
                "method": "attention",
                "attention_method": "single_head",
                "head_index": 2,
            },
        )
        gradcam = client.post(
            f"/api/v1/diagnostic-references/{context_id}/explanations",
            json={
                "current_run_id": run_id,
                "resolution": 224,
                "method": "gradcam",
                "target_class": "apple",
                "display_mode": "positive",
            },
        )
        unsupported_attribution = client.post(
            f"/api/v1/diagnostic-references/{context_id}/explanations",
            json={
                "current_run_id": run_id, "resolution": 224,
                "method": "gradcam", "attribution_method": "unsupported",
            },
        )
        incompatible = client.post(
            f"/api/v1/diagnostic-references/{context_id}/explanations",
            json={
                "current_run_id": "different-run", "resolution": 224,
                "method": "attention",
            },
        )
        source_after = hashlib.sha256(source_path.read_bytes()).hexdigest()

        object_folder = tmp_path / "one-class-objects"
        (object_folder / "images").mkdir(parents=True)
        (object_folder / "labels").mkdir()
        source = object_folder / "images" / "part.png"
        Image.new("RGB", (80, 48), (40, 60, 80)).save(source)
        source_bytes = source.read_bytes()
        (object_folder / "labels" / "part.txt").write_text("0 0.3 0.5 0.25 0.5\n", encoding="utf-8")
        object_run = _run_custom(client, {
            "folders": [str(object_folder)], "mode": "detector", "unit": "object",
            "model_ids": ["dinov2_vits14"], "methods": ["pca"], "class_names": ["part"],
            "object_policy": {"pad": 0.2, "target_res": 280, "head": "meanpool"},
        })
        assert object_run["state"] == "completed", object_run
        object_run_id = object_run["run_id"]
        object_context = client.post("/api/v1/diagnostic-references", json={
            "run_id": object_run_id, "record_index": 0, "model_id": "dinov2_vits14",
        }).json()
        object_url = f"/api/v1/diagnostic-references/{object_context['context_id']}/explanations"
        request = {"current_run_id": object_run_id, "resolution": 280, "method": "attention"}
        crop = client.post(object_url, json=request)
        full = client.post(object_url, json={**request, "scope": "whole_image"})
        wrong_head = client.post(object_url, json={**request, "scope": "whole_image", "method": "gradcam"})
        assert crop.status_code == full.status_code == 200, (crop.text, full.text)
        assert crop.json()["scope"] == "object_crop"
        assert crop.json()["resolution"] == attention_calls[-2].target_res == 280
        assert crop.json()["preprocessing"]["crop_bbox_px"] == [6, 4, 42, 44]
        assert crop.json()["preprocessing"]["pooling"] == "meanpool"
        assert crop.json()["input_size"] == [36, 40]
        assert full.json()["scope"] == "whole_image"
        assert full.json()["embedding_scope"] == "object_crop"
        assert full.json()["preprocessing"]["crop_bbox_px"] is None
        assert full.json()["preprocessing"]["pooling"] == "cls"
        assert full.json()["input_size"] == [80, 48]
        assert full.json()["source_sha256"] == crop.json()["source_sha256"]
        assert crop.json()["predicted_class"] is None and full.json()["predicted_class"] is None
        assert wrong_head.status_code == 422
        assert wrong_head.json()["code"] == "INCOMPATIBLE_DIAGNOSTIC_SCOPE"
        assert source.read_bytes() == source_bytes

    assert unavailable.status_code == 409
    assert unavailable.json()["code"] == "DIAGNOSTIC_HEAD_NOT_READY"
    assert head.status_code == 200, head.text
    assert attention.status_code == 200, attention.text
    assert gradcam.status_code == 200, gradcam.text
    assert unsupported_attribution.status_code == 422
    assert incompatible.status_code == 409
    assert incompatible.json()["code"] == "INCOMPATIBLE_DIAGNOSTIC_RUN"
    assert attention.json()["method"] == "attention"
    assert attention.json()["attention_method"] == "single_head"
    assert attention.json()["grid"] == [2, 2]
    assert attention_calls[1].head_index == 2
    assert attention_calls[1].method == "single_head"
    assert "mask" in attention.json()["warning"]
    gradcam_payload = gradcam.json()
    assert gradcam_payload["attribution_method"] == "global_channel"
    assert gradcam_payload["alternate_view"]["score_mode"] == "signed"
    assert gradcam_payload["target_class"] == "apple"
    assert gradcam_payload["reference_class"] == "apple"
    assert gradcam_payload["score_mode"] == "positive"
    # Positive evidence is scaled by the 95th percentile of the raw positive
    # values [0.5, 2.0], then clipped to the display range.
    np.testing.assert_allclose(gradcam_payload["display_scores"], [[0.0, 1.0], [0.5 / 1.925, 0.0]], rtol=1e-6)
    assert gradcam_payload["faithfulness"]["status"] == "supported"
    assert gradcam_calls[0][1] == "apple"
    assert str(classifier_fixture["root"]) not in attention.text + gradcam.text
    assert "image_path" not in gradcam_payload and "source_path" not in gradcam_payload
    assert gradcam_payload["source_sha256"] == hashlib.sha256(source_path.read_bytes()).hexdigest()
    input_png = Image.open(BytesIO(base64.b64decode(gradcam_payload["model_input_png_base64"])))
    overlay_png = Image.open(BytesIO(base64.b64decode(gradcam_payload["overlay_png_base64"])))
    assert input_png.format == overlay_png.format == "PNG"
    assert input_png.size == overlay_png.size == (32, 32)
    assert source_before == source_after


def test_case_lv_web_01_rank_01_legacy_scores_stable_order_filters_and_csv(
    classifier_fixture, monkeypatch, tmp_path
):
    """Ranking values match LV's legacy helpers and exports the displayed order."""
    with _client(monkeypatch, tmp_path) as client:
        job = _run(client, classifier_fixture["folders"])
        run_id = job["run_id"]
        run_response = client.get(f"/api/v1/runs/{run_id}")
        run = run_response.json()
        vectors = client.app.state.raw_embeddings[run_id]["dinov2_vits14"]
        labels = [record["label"] for record in run["records"]]
        expected_scores = {
            "outlier": compute_outlier_scores(
                vectors, vectors, k=min(5, len(vectors) - 1), candidates_in_reference=True,
            ),
            "disagreement": compute_label_disagreement(
                vectors, labels, k=min(5, len(vectors) - 1),
            ),
        }

        for metric, expected in expected_scores.items():
            response = client.get(
                f"/api/v1/runs/{run_id}/rankings",
                params={"model_id": "dinov2_vits14", "metric": metric},
            )
            assert response.status_code == 200, response.text
            payload = response.json()
            assert payload["metric"] == metric
            assert payload["score_direction"] == "descending"
            assert "not a quality score" in payload["interpretation"] or "do not confirm a mislabel" in payload["interpretation"]
            expected_order = sorted(range(len(expected)), key=lambda index: (-float(expected[index]), index))
            assert [row["index"] for row in payload["results"]] == expected_order
            assert [row["rank"] for row in payload["results"]] == list(range(1, len(expected) + 1))
            np.testing.assert_allclose(
                [row["score"] for row in payload["results"]],
                [expected[index] for index in expected_order],
                rtol=0,
                atol=1e-12,
            )

            filtered = client.get(
                f"/api/v1/runs/{run_id}/rankings",
                params={
                    "model_id": "dinov2_vits14", "metric": metric,
                    "label_filter": "apple", "split_filter": "train",
                },
            ).json()
            expected_filtered = [index for index in expected_order if labels[index] == "apple" and run["records"][index]["split"] == "train"]
            assert [row["index"] for row in filtered["results"]] == expected_filtered
            assert [row["rank"] for row in filtered["results"]] == list(range(1, len(expected_filtered) + 1))

            exported = client.get(
                f"/api/v1/runs/{run_id}/rankings.csv",
                params={
                    "model_id": "dinov2_vits14", "metric": metric,
                    "label_filter": "apple", "split_filter": "train",
                },
            )
            rows = list(csv.DictReader(StringIO(exported.text)))
            assert [int(row["index"]) for row in rows] == expected_filtered
            assert [int(row["rank"]) for row in rows] == list(range(1, len(expected_filtered) + 1))
            assert str(classifier_fixture["root"]) not in exported.text

        assert "_ranking_scores" not in run
        assert "raw_embeddings" not in run_response.text
        disagreement = client.get(
            f"/api/v1/runs/{run_id}/label-disagreement",
            params={"model_id": "dinov2_vits14"},
        )
        assert disagreement.status_code == 200, disagreement.text
        view = disagreement.json()
        assert set(view) == {"model_id", "k", "scores", "pairs"}
        np.testing.assert_array_equal(view["scores"], expected_scores["disagreement"])
        normalized = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        similarities = normalized @ normalized.T
        np.fill_diagonal(similarities, -np.inf)
        expected_pairs = {
            tuple(sorted((i, int(j)))) for i, j in enumerate(np.argmax(similarities, axis=1))
            if labels[i] != labels[j]
        }
        assert {tuple(pair) for pair in view["pairs"]} == expected_pairs
        assert str(classifier_fixture["root"]) not in disagreement.text
        assert client.get(
            f"/api/v1/runs/{run_id}/rankings",
            params={"model_id": "missing-model", "metric": "outlier"},
        ).status_code == 404


def test_case_lv_web_01_search_01_cosine_ranking_model_switch_and_csv(
    classifier_fixture, monkeypatch, tmp_path
):
    """F3 API ranks by the active model, excludes the query, and exports ranked rows."""
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "similar-search-cache"))
    model_vectors = {
        "model-a": {
            "01.jpg": [1.0, 0.0], "02.jpg": [0.8, 0.6],
            "03.png": [0.0, 1.0], "04.jpeg": [-1.0, 0.0],
        },
        "model-b": {
            "01.jpg": [1.0, 0.0], "02.jpg": [-1.0, 0.0],
            "03.png": [0.8, 0.6], "04.jpeg": [0.0, 1.0],
        },
    }

    def loader(model_id: str):
        def embed(path: Path) -> np.ndarray:
            return np.asarray(model_vectors[model_id][path.name], dtype=np.float32)
        return embed

    with TestClient(create_app(
        model_catalog=lambda: list(model_vectors), model_loader=loader,
    )) as client:
        job = _run_custom(client, {
            "folders": [str(folder) for folder in classifier_fixture["folders"]],
            "model_ids": list(model_vectors),
            "methods": ["pca"],
        })
        assert job["state"] == "completed", job
        run_id = job["run_id"]
        run = client.get(f"/api/v1/runs/{run_id}").json()
        first_model = client.post(f"/api/v1/runs/{run_id}/similar", json={
            "model_id": "model-a", "query_index": 0, "k": 9,
        })
        second_model = client.post(f"/api/v1/runs/{run_id}/similar", json={
            "model_id": "model-b", "query_index": 0, "k": 9,
        })
        csv_response = client.post(f"/api/v1/runs/{run_id}/similar.csv", json={
            "model_id": "model-a", "query_index": 0, "k": 9,
        })
        missing_model = client.post(f"/api/v1/runs/{run_id}/similar", json={
            "model_id": "missing", "query_index": 0, "k": 9,
        })
        invalid_index = client.post(f"/api/v1/runs/{run_id}/similar", json={
            "model_id": "model-a", "query_index": 99, "k": 9,
        })

    ranked_a = first_model.json()["results"]
    ranked_b = second_model.json()["results"]
    assert [item["index"] for item in ranked_a] == [1, 2, 3]
    assert [item["distance"] for item in ranked_a] == sorted(item["distance"] for item in ranked_a)
    assert ranked_a[0]["distance"] == pytest.approx(0.2)
    assert ranked_a[-1]["distance"] == pytest.approx(2.0)
    assert [item["index"] for item in ranked_b] == [2, 3, 1]
    assert 0 not in [item["index"] for item in ranked_a]
    assert run["records"][0]["filename"] == "01.jpg"
    assert "raw_embeddings" not in run
    rows = list(csv.reader(csv_response.text.splitlines()))
    assert csv_response.status_code == 200
    assert rows[0] == ["index", "filename", "path", "label", "split"]
    assert [row[1] for row in rows[1:]] == ["01.jpg", "02.jpg", "03.png", "04.jpeg"]
    assert missing_model.status_code == 404
    assert invalid_index.status_code == 422


def test_case_lv_web_01_search_02_text_search_and_duplicate_leakage_review(
    classifier_fixture, monkeypatch, tmp_path
):
    """Chinese-CLIP text ranking and both duplicate methods preserve run order and split filters."""
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "search-02-cache"))
    model_vectors = {
        "01.jpg": [1.0, 0.0],
        "02.jpg": [0.0, 1.0],
        "03.png": [-1.0, 0.0],
        "04.jpeg": [0.998, 0.063],
    }
    encoded_queries: list[str] = []

    def model_loader(_model_id: str):
        def embed(path: Path) -> np.ndarray:
            return np.asarray(model_vectors[path.name], dtype=np.float32)
        return embed

    def text_model_loader(_model_id: str):
        def encode(query: str) -> np.ndarray:
            encoded_queries.append(query)
            return np.asarray([1.0, 0.0], dtype=np.float32)
        return encode

    with TestClient(create_app(
        model_catalog=lambda: ["chinese-clip-fixture"],
        model_loader=model_loader,
        text_model_loader=text_model_loader,
    )) as client:
        job = _run_custom(client, {
            "folders": [str(folder) for folder in classifier_fixture["folders"]],
            "model_ids": ["chinese-clip-fixture"],
            "methods": ["pca"],
        })
        assert job["state"] == "completed", job
        run_id = job["run_id"]
        run = client.get(f"/api/v1/runs/{run_id}").json()
        text_result = client.post(f"/api/v1/runs/{run_id}/text-search", json={
            "model_id": "chinese-clip-fixture", "query": "  紅色樣本  ", "k": 4,
        })
        text_csv = client.post(f"/api/v1/runs/{run_id}/text-search.csv", json={
            "model_id": "chinese-clip-fixture", "query": "紅色樣本", "k": 4,
        })
        phash_result = client.post(f"/api/v1/runs/{run_id}/duplicates", json={
            "method": "phash", "max_hamming": 0, "cross_split_only": True,
        })
        embedding_result = client.post(f"/api/v1/runs/{run_id}/duplicates", json={
            "method": "embedding", "model_id": "chinese-clip-fixture",
            "max_distance": 0.05, "cross_split_only": True,
        })
        duplicate_csv = client.post(f"/api/v1/runs/{run_id}/duplicates.csv", json={
            "method": "embedding", "model_id": "chinese-clip-fixture",
            "max_distance": 0.05, "cross_split_only": True,
        })
        unsupported_model = client.post(f"/api/v1/runs/{run_id}/text-search", json={
            "model_id": "dinov2_vits14", "query": "red", "k": 2,
        })
        blank_query = client.post(f"/api/v1/runs/{run_id}/text-search", json={
            "model_id": "chinese-clip-fixture", "query": "   ", "k": 2,
        })

    assert [item["index"] for item in text_result.json()["results"]] == [0, 3, 1, 2]
    distances = [item["distance"] for item in text_result.json()["results"]]
    assert distances == sorted(distances)
    assert text_result.json()["query"] == "紅色樣本"
    assert encoded_queries == ["紅色樣本"]
    assert "_phashes" not in run and "image_paths" not in run and "_raw_embeddings" not in run
    assert all("path" not in item for item in text_result.json()["results"])
    text_rows = list(csv.reader(text_csv.text.splitlines()))
    assert text_csv.status_code == 200
    assert [row[1] for row in text_rows[1:]] == [run["records"][i]["filename"] for i in [0, 3, 1, 2]]

    phash_pairs = phash_result.json()["results"]
    assert [(item["left_index"], item["right_index"]) for item in phash_pairs] == [(0, 3), (1, 3), (2, 3)]
    embedding_pairs = embedding_result.json()["results"]
    assert all("path" not in item for item in embedding_pairs)
    assert [(item["left_index"], item["right_index"]) for item in embedding_pairs] == [(0, 3)]
    assert embedding_pairs[0]["distance"] == pytest.approx(
        1 - 0.998 / np.sqrt(0.998**2 + 0.063**2), abs=5e-7,
    )
    duplicate_rows = list(csv.reader(duplicate_csv.text.splitlines()))
    assert duplicate_csv.status_code == 200
    assert duplicate_rows[0][:4] == ["left_index", "left_filename", "left_path", "left_split"]
    assert len(duplicate_rows) == 2
    assert unsupported_model.status_code == 409
    assert blank_query.status_code == 422
    for path, expected_hash in classifier_fixture["hashes"].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected_hash


def test_case_lv_web_01_ic_01_manifest_cache_and_source_immutability(
    classifier_fixture, monkeypatch, tmp_path
):
    """AC5: manifest SHA keys reuse embeddings without writing to source folders."""
    calls: list[str] = []
    with _client(monkeypatch, tmp_path, embedder=_fake_embedder(calls)) as client:
        first = _run(client, classifier_fixture["folders"])
        second = _run(client, classifier_fixture["folders"])

    assert first["state"] == second["state"] == "completed"
    assert len(calls) == 4
    for path, expected_hash in classifier_fixture["hashes"].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected_hash
    source_files = {p.resolve() for p in classifier_fixture["root"].rglob("*") if p.is_file()}
    assert source_files == {
        Path(path).resolve() for path in classifier_fixture["hashes"]
    } | {(classifier_fixture["root"] / "train" / "apple" / "broken.jpg").resolve()}
    assert not (classifier_fixture["root"] / "train" / "manifest.jsonl").exists()


def test_case_lv_web_01_ic_01_changed_content_invalidates_embedding(
    classifier_fixture, monkeypatch, tmp_path
):
    """AC5: a changed image with the same path cannot reuse its old embedding."""
    calls: list[str] = []
    image_path = classifier_fixture["root"] / "train" / "apple" / "01.jpg"
    with _client(monkeypatch, tmp_path, embedder=_fake_embedder(calls)) as client:
        first = _run(client, classifier_fixture["folders"])
        old_stat = image_path.stat()
        Image.new("RGB", (37, 35), (15, 230, 175)).save(image_path)
        os.utime(image_path, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns + 2_000_000_000))
        second = _run(client, classifier_fixture["folders"])

    assert first["state"] == second["state"] == "completed"
    assert len(calls) == 5


def test_case_lv_web_01_ic_01_empty_dataset_and_missing_model_are_explicit(
    monkeypatch, tmp_path
):
    empty = tmp_path / "empty"
    empty.mkdir()
    with _client(monkeypatch, tmp_path / "empty-run") as client:
        empty_job = _run(client, [empty])
    assert empty_job["state"] == "failed"
    assert empty_job["error"]["code"] == "NO_IMAGES"

    dataset = tmp_path / "data" / "apple"
    dataset.mkdir(parents=True)
    Image.new("RGB", (16, 16), (20, 40, 60)).save(dataset / "sample.png")
    with _client(monkeypatch, tmp_path / "missing-model", models=[]) as client:
        missing_job = _run(client, [dataset.parent])
    assert missing_job["state"] == "failed"
    assert missing_job["error"]["code"] == "MODEL_UNAVAILABLE"


def test_case_lv_web_01_ic_01_cancel_stops_after_current_image(
    classifier_fixture, monkeypatch, tmp_path
):
    """AC4: cancel is observable and prevents the worker from reporting success."""
    started, release = Event(), Event()

    def slow_embed(path: Path) -> np.ndarray:
        started.set()
        release.wait(timeout=5)
        return _fake_embedder()(path)

    with _client(monkeypatch, tmp_path, embedder=slow_embed) as client:
        created = client.post("/api/v1/visualize/jobs", json={
            "folders": [str(folder) for folder in classifier_fixture["folders"]],
            "model_id": "dinov2_vits14",
            "method": "pca",
        })
        assert created.status_code == 202
        job_id = created.json()["job_id"]
        assert started.wait(timeout=3)
        assert client.delete(f"/api/v1/jobs/{job_id}").status_code == 202
        release.set()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            status = client.get(f"/api/v1/jobs/{job_id}").json()
            if status["state"] in {"cancelled", "completed", "failed"}:
                break
            time.sleep(0.02)

    assert status["state"] == "cancelled"

def _run_custom(client: TestClient, payload: dict) -> dict:
    response = client.post("/api/v1/visualize/jobs", json=payload)
    assert response.status_code == 202, response.text
    return _wait_visualize_job(client, response.json()["job_id"])


def _wait_visualize_job(client: TestClient, job_id: str) -> dict:
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        status = client.get("/api/v1/jobs/" + job_id).json()
        if status["state"] in {"completed", "failed", "cancelled"}:
            return status
        time.sleep(0.02)
    pytest.fail("configured visualization job did not finish within 120 seconds")


def test_case_lv_web_01_ic_02_multi_model_projection_views(
    classifier_fixture, monkeypatch, tmp_path
):
    """Selected models and projections keep one stable record order and separate caches."""
    calls: list[str] = []
    selected_models = ["dinov2_vits14", "resnet50"]
    selected_methods = ["pca", "tsne", "umap", "lda", "sumap"]

    with _client(
        monkeypatch, tmp_path, embedder=_fake_embedder(calls), models=selected_models
    ) as client:
        job = _run_custom(client, {
            "folders": [str(folder) for folder in classifier_fixture["folders"]],
            "model_ids": selected_models,
            "methods": selected_methods,
        })
        assert job["state"] == "completed", job
        run = client.get("/api/v1/runs/" + job["run_id"]).json()

    assert run["models"] == selected_models
    assert run["embedding_shapes"] == {
        "dinov2_vits14": [4, 384],
        "resnet50": [4, 384],
    }
    assert len(calls) == 8
    view_keys = {(view["model_id"], view["method"]) for view in run["views"]}
    for model_id in selected_models:
        assert (model_id, "pca") in view_keys
        assert (model_id, "tsne") in view_keys
        assert (model_id, "lda") in view_keys
        for method in ("umap", "sumap"):
            if (model_id, method) not in view_keys:
                assert any(method in warning.lower() for warning in run["warnings"])
    for view in run["views"]:
        assert len(view["points"]) == len(run["records"]) == 4
        assert view["embedding_shape"] == [4, 384]
        assert view["embedding_finite"] is True
        assert view["embedding_nonzero"] is True
        assert all(np.isfinite([point["x"], point["y"], point["z"]]).all()
                   for point in view["points"])
        assert [point["index"] for point in view["points"]] == list(range(4))
    assert run["model_id"] == selected_models[0]
    assert run["method"] == "pca"


def test_case_lv_web_01_ic_02_small_sample_tsne_uses_single_thread_only_below_32(monkeypatch):
    from contextlib import contextmanager

    import sklearn.manifold
    import threadpoolctl

    from react_visualize import _project_embeddings

    observed_limits = []

    @contextmanager
    def record_limit(*, limits):
        observed_limits.append(limits)
        yield

    class FakeTSNE:
        def __init__(self, *, n_components, **_kwargs):
            self.n_components = n_components

        def fit_transform(self, values):
            return np.zeros((len(values), self.n_components), dtype=np.float64)

    monkeypatch.setattr(threadpoolctl, "threadpool_limits", record_limit)
    monkeypatch.setattr(sklearn.manifold, "TSNE", FakeTSNE)

    for count in (4, 32):
        embeddings = np.arange(count * 5, dtype=np.float32).reshape(count, 5)
        labels = ["apple", "banana"] * (count // 2)
        projections, warnings, _ = _project_embeddings(embeddings, labels, ["tsne"])
        assert "tsne" in projections
        assert not warnings

    assert observed_limits == [1]


def test_case_lv_web_01_ic_02_real_models_match_streamlit_projection_values(
    classifier_fixture, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Opt-in real-weight run compares every React projection with the legacy calculation."""
    model_dir_value = os.environ.get("LV_TEST_MODELS_DIR")
    if not model_dir_value:
        pytest.skip("set LV_TEST_MODELS_DIR to a local LV models/ directory for real-weight parity")

    model_dir = Path(model_dir_value).expanduser().resolve()
    models = ["dinov2_vits14", "dinov2_vitb14"]
    for model_id in models:
        weight = model_dir / model_id / f"{model_id}.pth"
        assert weight.is_file(), f"missing local real-model weight: {weight}"

    from _utils import load_model

    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "react-cache"))
    monkeypatch.setenv("LV_CASES_DIR", str(tmp_path / "case-cache"))
    methods = ["pca", "tsne", "umap", "lda", "sumap"]
    application = create_app(
        model_catalog=lambda: models,
        model_loader=lambda model_id: load_model(model_id, models_dir=model_dir),
    )
    with TestClient(application) as client:
        job = _run_custom(client, {
            "folders": [str(folder) for folder in classifier_fixture["folders"]],
            "model_ids": models,
            "methods": methods,
        })
        assert job["state"] == "completed", job
        run = client.get(f"/api/v1/runs/{job['run_id']}").json()
        raw_by_model = application.state.raw_embeddings[job["run_id"]]

    assert run["models"] == models
    assert run["embedding_shapes"] == {
        "dinov2_vits14": [4, 384],
        "dinov2_vitb14": [4, 768],
    }
    views = {(view["model_id"], view["method"]): view for view in run["views"]}
    assert set(views) == {(model_id, method) for model_id in models for method in methods}

    # UMAP's spectral initialization can depend on prior eigensolver calls
    # in the same process. Give the legacy calculation a fresh process.
    np.savez(tmp_path / "embeddings.npz", **raw_by_model)
    (tmp_path / "run.json").write_text(json.dumps(run), encoding="utf-8")
    subprocess.run(
        [sys.executable, "-c",
         "import sys; from test_react_web_shell import _check_legacy_projections; "
         "_check_legacy_projections(sys.argv[1])", str(tmp_path)],
        cwd=Path(__file__).resolve().parent,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        check=True,
    )

    for path, expected_hash in classifier_fixture["hashes"].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected_hash


def _check_legacy_projections(directory: str) -> None:
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    import app as streamlit_app

    root = Path(directory)
    with np.load(root / "embeddings.npz") as archive:
        raw_by_model = dict(archive)
    run = json.loads((root / "run.json").read_text(encoding="utf-8"))
    models = run["models"]
    views = {(view["model_id"], view["method"]): view for view in run["views"]}
    labels = [record["label"] for record in run["records"]]
    sample_count = len(run["records"])
    components = min(3, max(1, sample_count - 2))
    for model_id in models:
        embeddings = raw_by_model[model_id]
        expected = {
            "pca": PCA(n_components=components, random_state=42).fit_transform(embeddings),
            "tsne": TSNE(
                n_components=components,
                random_state=42,
                perplexity=min(30, max(1, sample_count - 1)),
            ).fit_transform(embeddings),
            "umap": streamlit_app._umap().UMAP(
                n_components=components,
                n_neighbors=min(15, max(2, sample_count - 1)),
                random_state=42,
            ).fit_transform(embeddings),
            "lda": streamlit_app._supervised_projection(
                embeddings, labels, "lda", components,
            ),
            "sumap": streamlit_app._supervised_projection(
                embeddings, labels, "sumap", components,
            ),
        }
        for method, coordinates in expected.items():
            view = views[(model_id, method)]
            actual = np.asarray([[point["x"], point["y"]] for point in view["points"]])
            if coordinates.shape[1] == 1:
                coordinates = np.hstack((coordinates, np.zeros((len(coordinates), 1))))
            np.testing.assert_allclose(actual, coordinates[:, :2], rtol=2e-4, atol=2e-4, err_msg=f"{model_id} {method}")


def test_case_lv_web_01_ic_03_fixed_umap_reference_frame(
    classifier_fixture, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Known images stay fixed; new images transform into the frame; rebuild refits."""
    fake_umap = types.ModuleType("umap")
    fake_umap.UMAP = _DeterministicUMAP
    monkeypatch.setitem(sys.modules, "umap", fake_umap)
    if "umap_ref" in sys.modules:
        monkeypatch.setattr(sys.modules["umap_ref"], "umap", fake_umap)
    _DeterministicUMAP.fit_calls = 0
    _DeterministicUMAP.transform_calls = 0

    payload = {
        "folders": [str(folder) for folder in classifier_fixture["folders"]],
        "model_ids": ["dinov2_vits14"],
        "methods": ["umap"],
        "umap_reference": True,
    }

    def run(client: TestClient, request: dict = payload) -> dict:
        job = _run_custom(client, request)
        assert job["state"] == "completed", job
        return client.get("/api/v1/runs/" + job["run_id"]).json()

    def umap_points(result: dict) -> dict[str, tuple[float, float, float]]:
        view = next(view for view in result["views"] if view["method"] == "umap")
        return {
            point["filename"]: (point["x"], point["y"], point["z"])
            for point in view["points"]
        }

    with _client(monkeypatch, tmp_path, embedder=_fake_embedder()) as client:
        first = run(client)
        assert first["umap_reference"] == {
            "enabled": True,
            "by_model": {"dinov2_vits14": {"refitted": True, "new_points": 0}},
        }
        first_points = umap_points(first)

        repeated = run(client)
        assert repeated["umap_reference"]["by_model"]["dinov2_vits14"] == {
            "refitted": False, "new_points": 0,
        }
        assert umap_points(repeated) == first_points

        new_image = classifier_fixture["folders"][0] / "apple" / "99.png"
        Image.new("RGB", (32, 32), (180, 90, 35)).save(new_image)
        extended = run(client)
        extension_status = extended["umap_reference"]["by_model"]["dinov2_vits14"]
        assert extension_status == {"refitted": False, "new_points": 1}
        extended_points = umap_points(extended)
        assert all(extended_points[name] == coords for name, coords in first_points.items())
        assert "99.png" in extended_points
        assert _DeterministicUMAP.transform_calls == 1

        new_image.unlink()
        reduced = run(client)
        assert reduced["umap_reference"]["by_model"]["dinov2_vits14"] == {
            "refitted": False, "new_points": 0,
        }
        assert umap_points(reduced) == first_points

        reference_files = list((tmp_path.parent / f"{tmp_path.name}-lv-cache").rglob("umap_ref.pkl"))
        assert len(reference_files) == 1
        assert not reference_files[0].is_relative_to(classifier_fixture["root"])

        rebuilt = run(client, {**payload, "umap_rebuild": True})
        assert rebuilt["umap_reference"]["by_model"]["dinov2_vits14"] == {
            "refitted": True, "new_points": 0,
        }
        assert _DeterministicUMAP.fit_calls == 2


def test_case_lv_web_01_ic_03_real_umap_reference_integration(
    classifier_fixture, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """The real reducer keeps its first coordinate dimensionality as data grows."""
    try:
        import umap  # noqa: F401
    except ImportError:
        pytest.skip("install the declared umap-learn dependency for real reducer validation")

    payload = {
        "folders": [str(folder) for folder in classifier_fixture["folders"]],
        "model_ids": ["dinov2_vits14"],
        "methods": ["umap"],
        "umap_reference": True,
    }

    def run(client: TestClient, request: dict = payload) -> dict:
        job = _run_custom(client, request)
        assert job["state"] == "completed", job
        return client.get("/api/v1/runs/" + job["run_id"]).json()

    def umap_points(result: dict) -> dict[str, np.ndarray]:
        view = next(view for view in result["views"] if view["method"] == "umap")
        return {
            point["filename"]: np.asarray([point["x"], point["y"], point["z"]])
            for point in view["points"]
        }

    with _client(monkeypatch, tmp_path, embedder=_fake_embedder()) as client:
        first = run(client)
        assert first["umap_reference"]["by_model"]["dinov2_vits14"]["refitted"] is True
        first_points = umap_points(first)
        assert all(np.isfinite(point).all() for point in first_points.values())

        new_image = classifier_fixture["folders"][0] / "apple" / "99.png"
        Image.new("RGB", (32, 32), (180, 90, 35)).save(new_image)
        extended = run(client)
        assert extended["umap_reference"]["by_model"]["dinov2_vits14"] == {
            "refitted": False, "new_points": 1,
        }
        extended_points = umap_points(extended)
        assert all(np.array_equal(extended_points[name], coords)
                   for name, coords in first_points.items())
        assert np.isfinite(extended_points["99.png"]).all()

        new_image.unlink()
        reduced = run(client)
        assert reduced["umap_reference"]["by_model"]["dinov2_vits14"] == {
            "refitted": False, "new_points": 0,
        }
        assert all(np.array_equal(umap_points(reduced)[name], coords)
                   for name, coords in first_points.items())

        rebuilt = run(client, {**payload, "umap_rebuild": True})
        assert rebuilt["umap_reference"]["by_model"]["dinov2_vits14"]["refitted"] is True


def test_case_lv_web_01_ic_04_kmeans_blocks_and_pca_drilldown(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """KMeans block IDs use the selected 3D view and drilldown projects private raw vectors."""
    folder = tmp_path / "classifier-blocks" / "train" / "apple"
    folder.mkdir(parents=True)
    for cluster in range(4):
        for replicate in range(3):
            Image.new("RGB", (24, 24), (30 + cluster * 45 + replicate, 40 + replicate * 20, 120)).save(
                folder / f"cluster-{cluster}-{replicate}.png"
            )

    def clustered_embedder(_path: Path) -> np.ndarray:
        name = _path.stem.split("-")
        cluster, replicate = int(name[1]), int(name[2])
        vector = np.zeros(384, dtype=np.float32)
        vector[cluster] = 10.0
        vector[4] = replicate * 0.1 + 0.01
        vector[5] = (cluster + 1) * (replicate + 1) * 0.01
        return vector

    with _client(
        monkeypatch, tmp_path / "block-api", embedder=clustered_embedder
    ) as client:
        job = _run(client, [folder.parent])
        assert job["state"] == "completed", job
        run = client.get(f"/api/v1/runs/{job['run_id']}").json()
        clustered = client.post(f"/api/v1/runs/{job['run_id']}/blocks", json={
            "model_id": "dinov2_vits14",
            "method": "pca",
            "k": 4,
            "label_filter": "apple",
            "split_filter": "train",
        })
        assert clustered.status_code == 200, clustered.text
        blocks = clustered.json()
        selected_block = max(blocks["centers"], key=lambda center: center["count"])["block_id"]
        drilldown = client.post(f"/api/v1/runs/{job['run_id']}/blocks", json={
            "model_id": "dinov2_vits14",
            "method": "pca",
            "k": 4,
            "label_filter": "apple",
            "split_filter": "train",
            "block_id": selected_block,
        })
        invalid_model = client.post(f"/api/v1/runs/{job['run_id']}/blocks", json={
            "model_id": "not-selected", "method": "pca", "k": 4,
        })

    assert "_raw_embeddings" not in run and "raw_embeddings" not in run
    assert blocks["k"] == 4
    assert len(blocks["centers"]) == 4
    assert len(blocks["points"]) == 12
    assert sum(center["count"] for center in blocks["centers"]) == 12
    assert all(np.isfinite([center["x"], center["y"], center["z"]]).all()
               for center in blocks["centers"])
    assert drilldown.status_code == 200, drilldown.text
    drilldown_points = drilldown.json()["drilldown_points"]
    expected_members = {
        point["index"] for point in blocks["points"]
        if point["block_id"] == selected_block
    }
    assert {point["index"] for point in drilldown_points} == expected_members
    assert len(drilldown_points) > 2
    assert all(np.isfinite([point["x"], point["y"]]).all() for point in drilldown_points)

    assert invalid_model.status_code == 404


def test_case_lv_web_01_ic_02_single_class_supervision_falls_back_to_pca(
    monkeypatch, tmp_path
):
    """Supervised-only selection with one class remains usable and labels the fallback."""
    folder = tmp_path / "flat-one-class"
    folder.mkdir()
    for index, color in enumerate(((200, 20, 30), (30, 200, 40), (40, 50, 210), (210, 190, 20))):
        Image.new("RGB", (24, 24), color).save(folder / ("image-" + str(index) + ".png"))

    with _client(monkeypatch, tmp_path, models=["dinov2_vits14"]) as client:
        job = _run_custom(client, {
            "folders": [str(folder)],
            "model_ids": ["dinov2_vits14"],
            "methods": ["lda", "sumap"],
        })
        assert job["state"] == "completed", job
        run = client.get("/api/v1/runs/" + job["run_id"]).json()

    assert run["methods"] == ["pca"]
    assert len(run["points"]) == 4
    assert any("lda skipped because at least two classes are required" in warning
               for warning in run["warnings"])
    assert any("sumap skipped because at least two classes are required" in warning
               for warning in run["warnings"])
    assert any("PCA was used" in warning for warning in run["warnings"])


def test_case_lv_web_01_edge_01_supervised_projection_skips_small_sample(
    monkeypatch, tmp_path
):
    """Legacy supervised projections need at least four images, even with two classes."""
    folder = tmp_path / "small-two-class"
    folder.mkdir()
    for index, (label, color) in enumerate((
        ("apple", (200, 20, 30)),
        ("apple", (30, 200, 40)),
        ("banana", (40, 50, 210)),
    )):
        class_folder = folder / label
        class_folder.mkdir(exist_ok=True)
        Image.new("RGB", (24, 24), color).save(class_folder / ("image-" + str(index) + ".png"))

    with _client(monkeypatch, tmp_path, models=["dinov2_vits14"]) as client:
        job = _run_custom(client, {
            "folders": [str(folder)],
            "model_ids": ["dinov2_vits14"],
            "methods": ["lda"],
        })
        assert job["state"] == "completed", job
        run = client.get("/api/v1/runs/" + job["run_id"]).json()

    assert run["methods"] == ["pca"]
    assert len(run["points"]) == 3
    assert any("lda skipped because at least four images are required" in warning
               for warning in run["warnings"])
    assert any("PCA was used" in warning for warning in run["warnings"])


def _detector_fixture(root: Path, *, with_classes: bool = True) -> list[Path]:
    root.mkdir(parents=True, exist_ok=True)
    if with_classes:
        (root / "classes.txt").write_text("scratch\nstain\n", encoding="utf-8")
    folders = [root / "train", root / "test"]
    images = [
        (folders[0], "01.png", "0 0.5 0.5 0.4 0.4\n"),
        (folders[0], "02.png", "0 0.5 0.5 0.4 0.4\n1 0.5 0.5 0.2 0.2\n"),
        (folders[1], "03.png", "1 0.5 0.5 0.3 0.3\n"),
        (folders[1], "04.png", "8 0.5 0.5 0.2 0.2\n"),
    ]
    for index, (folder, filename, label_text) in enumerate(images):
        (folder / "images").mkdir(parents=True, exist_ok=True)
        (folder / "labels").mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (32, 32), (30 + index * 30, 70, 160)).save(folder / "images" / filename)
        (folder / "labels" / (Path(filename).stem + ".txt")).write_text(label_text, encoding="utf-8")
    return folders


def test_text_search_ranks_yolo_object_crops(monkeypatch, tmp_path):
    """Text results, crop previews, and exports retain the same object identities."""
    folders = _detector_fixture(tmp_path / "detector-text-search")
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))

    def object_loader(_model_id, **_kwargs):
        def embed(crop):
            return np.asarray([np.asarray(crop).mean(), crop.width, 1.0], dtype=np.float32)
        return embed

    app = create_app(
        model_catalog=lambda: ["chinese-clip-fixture"],
        object_model_loader=object_loader,
        text_model_loader=lambda _model_id: lambda _query: np.asarray([0.0, 1.0, 0.0], dtype=np.float32),
    )
    with TestClient(app) as client:
        job = _run_custom(client, {
            "folders": [str(folder) for folder in folders],
            "mode": "detector", "unit": "object",
            "model_ids": ["chinese-clip-fixture"], "methods": ["pca"],
        })
        assert job["state"] == "completed", job
        run_id = job["run_id"]
        run = client.get(f"/api/v1/runs/{run_id}").json()
        request = {"model_id": "chinese-clip-fixture", "query": "瑕疵", "k": 5}
        response = client.post(f"/api/v1/runs/{run_id}/text-search", json=request)
        assert response.status_code == 200, response.text
        results = response.json()["results"]
        assert sorted(item["index"] for item in results) == list(range(5))
        assert [item["distance"] for item in results] == sorted(item["distance"] for item in results)
        # These two results come from the same original image but different boxes.
        indices = [i for i, row in enumerate(run["records"]) if row["filename"] == "02.png"]
        assert len(indices) == 2 and {run["records"][i]["obj_index"] for i in indices} == {0, 1}
        crops = [client.get(f"/api/v1/runs/{run_id}/images/{i}/crop") for i in indices]
        assert all(crop.status_code == 200 for crop in crops)
        assert Image.open(BytesIO(crops[0].content)).size != Image.open(BytesIO(crops[1].content)).size
        csv_response = client.post(f"/api/v1/runs/{run_id}/text-search.csv", json=request)
        assert csv_response.status_code == 200
        rows = list(csv.reader(csv_response.text.splitlines()))
        assert [int(row[0]) for row in rows[1:]] == [item["index"] for item in results]
        assert all(Path(row[2]).is_file() and Path(row[2]).suffix == ".jpg" for row in rows[1:])
        selected = results[0]
        added = client.post(f"/api/v1/runs/{run_id}/curation/items", json={
            "indices": [selected["index"]], "source": "search",
            "scores": {str(selected["index"]): selected["distance"]},
        })
        assert added.status_code == 201, added.text
        assert added.json()["items"][0]["index"] == selected["index"]
        # Both boxes remain tied to the original analysis after a label edit.
        overlay_url = f"/api/v1/runs/{run_id}/images/{indices[0]}/overlay"
        overlay = client.get(overlay_url)
        assert overlay.status_code == 200
        label_path = folders[0] / "labels" / "02.txt"
        labels_before = label_path.read_bytes()
        label_path.write_text("0 0.1 0.1 0.1 0.1\n", encoding="utf-8")
        try:
            assert client.get(overlay_url).content == overlay.content
            assert client.get(f"/api/v1/runs/{run_id}/images/{indices[1]}/overlay").content == overlay.content
        finally:
            label_path.write_bytes(labels_before)
        source = folders[0] / "images" / "02.png"
        Image.new("RGB", (32, 32), (255, 255, 0)).save(source)
        assert [client.get(f"/api/v1/runs/{run_id}/images/{i}/crop").content for i in indices] == [r.content for r in crops]
        assert client.get(f"/api/v1/runs/{run_id}/images/{indices[0]}").status_code == 409
        assert client.get(f"/api/v1/runs/{run_id}/images/{indices[0]}/overlay").status_code == 409
        next_job = _run_custom(client, {
            "folders": [str(folder) for folder in folders], "mode": "detector", "unit": "object",
            "model_ids": ["chinese-clip-fixture"], "methods": ["pca"],
        })
        assert next_job["state"] == "completed", next_job
        assert client.get(f"/api/v1/runs/{next_job['run_id']}/images/{indices[0]}/crop").content != crops[0].content
        assert client.get(f"/api/v1/runs/{run_id}/images/{indices[0]}/crop").content == crops[0].content
        source.unlink()
        assert [client.get(f"/api/v1/runs/{run_id}/images/{i}/crop").content for i in indices] == [r.content for r in crops]


def test_case_lv_web_01_od_01_whole_image_detector_taxonomy_and_models(
    monkeypatch, tmp_path
):
    """Detector whole-image points keep YOLO class IDs, class-file precedence, and model order."""
    folders = _detector_fixture(tmp_path / "detector")
    source_root = tmp_path / "detector"
    source_before = {
        path.relative_to(source_root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source_root.rglob("*") if path.is_file()
    }
    calls: list[str] = []
    selected_models = ["dinov2_vits14", "resnet50"]
    with _client(
        monkeypatch,
        tmp_path / "detector-run",
        embedder=_fake_embedder(calls),
        models=selected_models,
    ) as client:
        job = _run_custom(client, {
            "folders": [str(folder) for folder in folders],
            "mode": "detector",
            "class_names": ["manual-wrong-name"],
            "model_ids": selected_models,
            "methods": ["pca"],
        })
        assert job["state"] == "completed", job
        run = client.get("/api/v1/runs/" + job["run_id"]).json()
        run_response = client.get("/api/v1/runs/" + job["run_id"])
        thumbnail = client.get(f"/api/v1/runs/{job['run_id']}/images/0/thumbnail")
        overlay = client.get(f"/api/v1/runs/{job['run_id']}/images/0/overlay")
        original = client.get(f"/api/v1/runs/{job['run_id']}/images/0")

    assert run["mode"] == "detector"
    assert run["class_names"] == ["scratch", "stain"]
    assert run["models"] == selected_models
    assert str(source_root) not in run_response.text
    assert [(row["filename"], row["split"], row["label"]) for row in run["records"]] == [
        ("01.png", "train", "scratch"),
        ("02.png", "train", "mix"),
        ("03.png", "test", "stain"),
        ("04.png", "test", "class_8"),
    ]
    assert len(calls) == 8
    assert all(len(view["points"]) == 4 for view in run["views"])
    assert thumbnail.status_code == 200 and thumbnail.headers["content-type"] == "image/jpeg"
    assert Image.open(BytesIO(thumbnail.content)).size == (32, 32)
    assert overlay.status_code == 200 and overlay.headers["content-type"] == "image/png"
    assert not np.array_equal(
        np.asarray(Image.open(BytesIO(overlay.content)).convert("RGB")),
        np.asarray(Image.open(BytesIO(original.content)).convert("RGB")),
    )
    assert source_before == {
        path.relative_to(source_root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source_root.rglob("*") if path.is_file()
    }


def test_legacy_object_labeling_feedback_applies_to_exact_crop_and_survives_restart(monkeypatch, tmp_path):
    import labeling_handoff
    from interaction import crop_bbox

    dataset = tmp_path / "train"
    source = dataset / "images" / "example.png"
    source.parent.mkdir(parents=True)
    (dataset / "labels").mkdir()
    (dataset / "classes.txt").write_text("apple\nbanana\n", encoding="utf-8")
    (dataset / "labels" / "example.txt").write_text(
        "0 0.25 0.50 0.25 0.50\n0 0.75 0.50 0.25 0.50\n", encoding="utf-8",
    )
    image = Image.new("RGB", (80, 48), (180, 30, 10))
    image.paste((20, 75, 220), (40, 0, 80, 48))
    image.save(source)
    source_bytes = source.read_bytes()
    crop = tmp_path / "example__obj0.jpg"
    crop_bbox(image, 0.25, 0.50, 0.25, 0.50, pad_px=8).save(crop, quality=88)
    crop_digest = hashlib.sha256(crop.read_bytes()).hexdigest()
    monkeypatch.setenv("CIM_LOG_DIR", str(tmp_path / "labeling-root"))
    output = tmp_path / "output"
    output.mkdir()
    monkeypatch.setenv("LV_OUTPUT_DIR", str(output))
    (output / "curation_log.jsonl").write_text(json.dumps({
        "ts": "2026-11-28 12:00:00", "reason": "裁圖待覆核", "n": 1,
        "items": [{"filename": crop.name, "sha256": crop_digest, "label": "apple", "split": "train"}],
    }) + "\n", encoding="utf-8")

    def object_loader(_model, **_policy):
        return lambda pixels: np.asarray(pixels).mean(axis=(0, 1)).astype(np.float32) / 255.0

    def make_handoff(path, digest):
        folder = labeling_handoff.send_to_labeling(
            [{"path": path, "label": "apple"}], [0], source="legacy", task=labeling_handoff.TASK_FRESH,
            class_options=["apple", "banana"],
        )
        (folder / "answers.csv").write_text(f"sha256,label\n{digest},banana\n", encoding="utf-8")
        return labeling_handoff.load_spec(folder)["handoff_id"]

    image_handoff = make_handoff(source, hashlib.sha256(source_bytes).hexdigest())
    crop_handoff = make_handoff(crop, crop_digest)
    request = {"folders": [str(dataset)], "mode": "detector", "unit": "object",
               "model_ids": ["dinov2_vits14"], "methods": ["pca"]}
    with _client(monkeypatch, tmp_path, object_model_loader=object_loader) as client:
        job = _run_custom(client, request)
        assert job["state"] == "completed", job
        run_id = job["run_id"]
        rejected = client.post(f"/api/v1/labeling/handoffs/{image_handoff}/readback", json={"run_id": run_id})
        assert rejected.status_code == 409
        assert rejected.json()["code"] == "LABELING_CROPS_NOT_IN_RUN"
        readback = client.post(f"/api/v1/labeling/handoffs/{crop_handoff}/readback", json={"run_id": run_id})
        assert readback.status_code == 200, readback.text
        assert readback.json()["changes"] == [{"filename": crop.name, "old_label": "apple", "new_label": "banana"}]
        assert client.get("/api/v1/readback/audit").json()["events"][0]["sha256"] == crop_digest
        run = client.get(f"/api/v1/runs/{run_id}").json()
        assert {record["obj_index"]: record["label"] for record in run["records"]} == {0: "banana", 1: "apple"}
        entry = client.get("/api/v1/curation/journal").json()["entries"][0]
        replay = client.get(f"/api/v1/runs/{run_id}/curation/journal/{entry['id']}/selection")
        assert replay.json() == {"recorded": 1, "indices": [0]}
        saved = client.post(f"/api/v1/runs/{run_id}/curation/journal", json={"indices": [0], "reason": "另存同一裁圖"})
        assert saved.json()["items"][0]["sha256"] == crop_digest

        cart = client.post(f"/api/v1/runs/{run_id}/curation/items", json={"indices": [0, 1], "source": "manual"})
        assert cart.status_code == 201, cart.text
        item_ids = [item["id"] for item in cart.json()["items"]]
        preview = client.post("/api/v1/curation/labeling-handoff/preview", json={"item_ids": item_ids})
        assert preview.json()["unique_images"] == 2
        assert preview.json()["handled_images"] == 1
        sent = client.post("/api/v1/curation/labeling-handoff/send", json={"item_ids": item_ids, "include_handled": True})
        assert sent.status_code == 201, sent.text
        spec = labeling_handoff.load_spec(labeling_handoff.handoff_root() / sent.json()["handoff_id"])
        assert {item["filename"] for item in spec["items"]} == {"example__obj0.jpg", "example__obj1.jpg"}

    with _client(monkeypatch, tmp_path, object_model_loader=object_loader) as client:
        job = _run_custom(client, request)
        assert job["state"] == "completed", job
        run = client.get(f"/api/v1/runs/{job['run_id']}").json()
        assert {record["obj_index"]: record["label"] for record in run["records"]} == {0: "banana", 1: "apple"}
        assert source.read_bytes() == source_bytes


def test_visualize_detector_review_workflows_reuse_source_and_engines(monkeypatch, tmp_path):
    import pool_registry
    from interaction import farthest_point_sampling
    from sample_data import ensure_detection_sample

    def object_loader(_model, **_policy):
        def embed(image):
            pixels = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
            return np.concatenate((pixels.mean(axis=(0, 1)), pixels.std(axis=(0, 1))))
        return embed

    dataset = ensure_detection_sample(tmp_path / "train", n=12)
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    annotation = (dataset / "labels" / "img_00.txt").read_text().strip()
    (predictions / "img_00.txt").write_text(f"{annotation} 0.30\n", encoding="utf-8")
    annotation = (dataset / "labels" / "img_01.txt").read_text().strip().split()
    (predictions / "img_01.txt").write_text(f"0 {' '.join(annotation[1:])} 0.90\n", encoding="utf-8")
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest()
              for path in dataset.rglob("*") if path.is_file()}
    monkeypatch.setenv("LV_SIGNAL_GATE_CONFIG", str(tmp_path / "signal.json"))
    monkeypatch.setenv("LV_OUTPUT_DIR", str(tmp_path / "outputs"))
    monkeypatch.setenv("CIM_LOG_DIR", str(tmp_path / "labeling-root"))
    with _client(monkeypatch, tmp_path, object_model_loader=object_loader) as client:
        demo = client.post("/api/v1/visualize/demo")
        assert demo.status_code == 202, demo.text
        demo_job = _wait_visualize_job(client, demo.json()["job_id"])
        assert demo_job["state"] == "completed", demo_job
        demo_run = client.get(f"/api/v1/runs/{demo_job['run_id']}").json()
        assert demo_run["mode"] == "detector" and len(demo_run["records"]) >= 3

        job = _run_custom(client, {"folders": [str(dataset)], "mode": "detector",
                                  "model_ids": ["dinov2_vits14"], "methods": ["pca"]})
        assert job["state"] == "completed", job
        run_id = job["run_id"]
        run_url = f"/api/v1/runs/{run_id}"
        state = client.app.state
        raw = state.raw_embeddings[run_id]["dinov2_vits14"]
        options = {"model_id": "dinov2_vits14", "count": 4}
        fps = client.post(run_url + "/sampling", json=options)
        assert fps.status_code == 200, fps.text
        assert fps.json()["indices"] == farthest_point_sampling(raw, 4)
        source_sha = state.runs[run_id]["_source_sha256"][0]
        pool_registry.mark_sent([source_sha], "already-sent", tool="sampling")
        hybrid = client.post(run_url + "/sampling", json={
            **options, "strategy": "hybrid", "uncertainty": "low_conf", "weak_quota": True,
            "prediction_folder": str(predictions),
        })
        assert hybrid.status_code == 200, hybrid.text
        result = hybrid.json()
        assert result["excluded"] == 1 and 0 not in result["indices"] and result["quota"]
        csv = client.post(run_url + "/sampling.csv", json={"indices": fps.json()["indices"]})
        assert csv.status_code == 200 and len(csv.text.splitlines()) == 5
        assert client.post(run_url + "/sampling.csv", json={"indices": [-1]}).status_code == 422

        consistency = {"model_id": "dinov2_vits14", "consistency": 0.5}
        card = client.get(run_url + "/health-card/0", params=consistency)
        assert card.status_code == 200, card.text
        assert card.json()["cause"].startswith("H2")
        assert len(card.json()["neighbors"]) == 6
        assert card.json()["signal_level"] == "明顯"
        health_html = client.get(run_url + "/health-card/0.html", params=consistency)
        assert health_html.status_code == 200 and "H2" in health_html.text

        buckets = client.get(run_url + "/bucket-one")
        assert buckets.status_code == 200, buckets.text
        assert sum(row["measured"] for row in buckets.json()["rows"]) == 12
        calibration = client.post(run_url + "/bucket-one/calibration")
        assert calibration.status_code == 200, calibration.text
        assert calibration.json()["n"] == 12
        buckets = client.get(run_url + "/bucket-one").json()
        assert buckets["calibrated"] and {row["image_type"] for row in buckets["rows"]} == {"spot", "scratch"}

        mining = client.post(run_url + "/prediction-mining", json={"prediction_folder": str(predictions)})
        assert mining.status_code == 200, mining.text
        assert mining.json()["totals"] == {"fn": 10, "fp": 0, "confused": 1, "low_conf": 1}
        assert mining.json()["scanned"] == 12 and str(dataset) not in mining.text
        overlay = client.post(run_url + "/prediction-mining/0/overlay", json={"prediction_folder": str(predictions)})
        assert overlay.status_code == 200 and Image.open(BytesIO(overlay.content)).size == (96, 96)
        handoff = client.post(run_url + "/review-handoff", json={
            "kind": "prediction", "indices": [1], "queue": "confused", "prediction_folder": str(predictions),
        })
        assert handoff.status_code == 201 and handoff.json()["sent"] == 1, handoff.text
        batch_id = handoff.json()["handoff_id"]
        from labeling_handoff import handoff_root, load_spec
        spec = load_spec(handoff_root() / batch_id)
        assert spec["task"] == "verify" and spec["items"][0]["seed_sha"]
        annotation_path = (handoff_root() / batch_id / spec["items"][0]["image"]).with_suffix(".json")
        assert json.loads(annotation_path.read_text())["shapes"][0]["score"] == 0.9
        assert client.post(run_url + "/review-handoff", json={
            "kind": "prediction", "indices": [1], "queue": "confused", "prediction_folder": str(predictions),
        }).status_code == 422
        fresh = client.post(run_url + "/review-handoff", json={
            "kind": "sampling", "indices": [0, 2, 3], "sampling_strategy": "hybrid",
        })
        assert fresh.status_code == 201 and fresh.json()["sent"] == 2, fresh.text
        assert load_spec(handoff_root() / fresh.json()["handoff_id"])["task"] == "fresh"
        denied = predictions / "img_03.txt"
        denied.symlink_to(dataset / "labels" / "img_03.txt")
        assert client.post(run_url + "/prediction-mining", json={"prediction_folder": str(predictions)}).status_code == 403
        similar = client.post(run_url + "/similar", json={"model_id": "dinov2_vits14", "query_index": 0, "k": 3})
        assert similar.status_code == 200 and len(similar.json()["results"]) == 3
        for request in ({"method": "phash", "max_hamming": 16},
                        {"method": "embedding", "model_id": "dinov2_vits14", "max_distance": 0.5}):
            assert client.post(run_url + "/duplicates", json=request).status_code == 200
        html = client.get(run_url + "/views.html")
        assert html.status_code == 200 and "Plotly.newPlot" in html.text
        assert "Component 1" in html.text and "dinov2_vits14 · PCA" in html.text and str(dataset) not in html.text
        explicit = _run_custom(client, {
            "folders": [str(dataset)], "mode": "detector", "unit": "object",
            "model_ids": ["dinov2_vits14"], "methods": ["pca"],
            "class_names": ["spot override", "scratch override"], "prefer_class_names": True,
        })
        assert explicit["state"] == "completed", explicit
        scoped = f"/api/v1/runs/{explicit['run_id']}"
        assert client.get(scoped).json()["class_names"] == ["spot override", "scratch override"]
        assert client.post(scoped + "/similar", json={"model_id": "dinov2_vits14", "query_index": 0, "k": 3}).status_code == 200
        assert client.post(scoped + "/duplicates", json={"model_id": "dinov2_vits14", "method": "embedding"}).status_code == 200

    assert before == {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in before}


def test_case_lv_web_01_od_01_missing_classes_are_explicit(monkeypatch, tmp_path):
    folders = _detector_fixture(tmp_path / "detector", with_classes=False)
    with _client(monkeypatch, tmp_path / "detector-run") as client:
        missing = _run_custom(client, {
            "folders": [str(folder) for folder in folders],
            "mode": "detector",
            "model_ids": ["dinov2_vits14"],
            "methods": ["pca"],
        })
        fallback = _run_custom(client, {
            "folders": [str(folder) for folder in folders],
            "mode": "detector",
            "class_names": ["scratch", "stain"],
            "model_ids": ["dinov2_vits14"],
            "methods": ["pca"],
        })
        fallback_run = client.get("/api/v1/runs/" + fallback["run_id"]).json()

    assert missing["state"] == "failed"
    assert missing["error"]["code"] == "CLASS_NAMES_UNAVAILABLE"
    assert fallback["state"] == "completed", fallback
    assert fallback_run["class_names"] == ["scratch", "stain"]


def test_case_lv_web_01_od_02_object_detector_uses_crops_and_content_cache(
    monkeypatch, tmp_path
):
    """Object points preserve YOLO order/boxes and cache crops by content, box, model, and policy."""
    folders = _detector_fixture(tmp_path / "detector")
    source_root = tmp_path / "detector"
    source_before = {
        path.relative_to(source_root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source_root.rglob("*") if path.is_file()
    }
    crop_calls: list[tuple[int, int]] = []

    def object_loader(_model_id: str, **_kwargs):
        def embed(crop: Image.Image) -> np.ndarray:
            crop_calls.append(crop.size)
            pixels = np.asarray(crop.convert("RGB"), dtype=np.float32)
            vector = np.zeros(384, dtype=np.float32)
            vector[:3] = pixels.mean(axis=(0, 1)) / 255.0 + 0.01
            vector[3] = crop.width / 100.0
            return vector
        return embed

    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "app-cache"))
    app = create_app(
        model_catalog=lambda: ["dinov2_vits14"],
        model_loader=lambda _model_id: _fake_embedder(),
        object_model_loader=object_loader,
    )
    client = TestClient(app)
    policy = {"pad": 0.12, "target_res": 224, "head": "cls"}
    payload = {
        "folders": [str(folder) for folder in folders],
        "mode": "detector",
        "unit": "object",
        "class_names": ["wrong-fallback"],
        "model_ids": ["dinov2_vits14"],
        "methods": ["pca"],
        "object_policy": policy,
    }

    runs = []
    for _ in range(2):
        job = _run_custom(client, payload)
        assert job["state"] == "completed", job
        runs.append(client.get(f"/api/v1/runs/{job['run_id']}").json())

    run = runs[-1]
    assert run["unit"] == "object"
    assert run["object_policy"] == policy
    assert run["class_names"] == ["scratch", "stain"]
    assert run["embedding_shape"] == [5, 384]
    assert run["embedding_finite"] is True
    assert run["embedding_nonzero"] is True
    assert [
        (record["filename"], record["split"], record["label"], record["class_id"], record["obj_index"])
        for record in run["records"]
    ] == [
        ("01.png", "train", "scratch", 0, 0),
        ("02.png", "train", "scratch", 0, 0),
        ("02.png", "train", "stain", 1, 1),
        ("03.png", "test", "stain", 1, 0),
        ("04.png", "test", "class_8", 8, 0),
    ]
    assert run["records"][0]["bbox"] == [0.5, 0.5, 0.4, 0.4]
    assert len(crop_calls) == 5
    assert all(width < 32 and height < 32 for width, height in crop_calls)
    assert runs[0]["records"] == run["records"]
    assert source_before == {
        path.relative_to(source_root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source_root.rglob("*") if path.is_file()
    }

    # Moving one existing box changes only that object's cache key.
    label_path = source_root / "train" / "labels" / "01.txt"
    label_path.write_text("0 0.6 0.5 0.4 0.4\n", encoding="utf-8")
    job = _run_custom(client, payload)
    assert job["state"] == "completed", job
    changed_run = client.get(f"/api/v1/runs/{job['run_id']}").json()
    assert changed_run["records"][0]["bbox"] == [0.6, 0.5, 0.4, 0.4]
    object_rankings = client.get(
        f"/api/v1/runs/{job['run_id']}/rankings",
        params={"model_id": "dinov2_vits14", "metric": "disagreement"},
    )
    assert object_rankings.status_code == 200, object_rankings.text
    assert len(object_rankings.json()["results"]) == len(changed_run["records"]) == 5
    assert len(crop_calls) == 6
    assert all(
        hashlib.sha256(path.read_bytes()).hexdigest() == source_before[path.relative_to(source_root).as_posix()]
        for path in source_root.rglob("*.png")
    )


def test_case_lv_web_01_cart_01_curation_round_trip_and_worker_restart_clears(
    classifier_fixture, monkeypatch, tmp_path
):
    """The cart preserves identity/provenance in one worker and clears on restart."""
    paths_by_name = {Path(path).name: Path(path) for path in classifier_fixture["hashes"]}
    with _client(monkeypatch, tmp_path) as client:
        job = _run(client, classifier_fixture["folders"])
        run_id = job["run_id"]
        run = client.get(f"/api/v1/runs/{run_id}").json()
        indices = [
            next(index for index, record in enumerate(run["records"]) if record["filename"] == filename)
            for filename in ("01.jpg", "02.jpg")
        ]
        assert client.post(
            f"/api/v1/runs/{run_id}/curation/items", json={"indices": []},
        ).status_code == 422

        added = client.post(f"/api/v1/runs/{run_id}/curation/items", json={"indices": indices})
        assert added.status_code == 201, added.text
        assert (added.json()["added"], added.json()["skipped"], added.json()["total"]) == (2, 0, 2)
        first_items = added.json()["items"]
        assert all("path" not in item and "image_path" not in item for item in first_items)
        assert [item["source"] for item in first_items] == ["manual", "manual"]
        assert [item["sha256"] for item in first_items] == [
            classifier_fixture["hashes"][str(paths_by_name[filename])]
            for filename in ("01.jpg", "02.jpg")
        ]

        duplicate = client.post(
            f"/api/v1/runs/{run_id}/curation/items",
            json={"indices": indices, "source": "search", "reason": "do not replace first provenance"},
        )
        assert (duplicate.json()["added"], duplicate.json()["skipped"]) == (0, 2)
        assert [item["source"] for item in duplicate.json()["items"]] == ["manual", "manual"]
        assert [item["reason"] for item in duplicate.json()["items"]] == ["", ""]

        item_ids = [item["id"] for item in first_items]
        reason = client.patch("/api/v1/curation/items/reason", json={
            "item_ids": item_ids,
            "reason": "check the unusual edge cases",
        })
        assert reason.status_code == 200, reason.text
        assert reason.json()["updated"] == 2
        assert all(item["reason"] == "check the unusual edge cases" for item in reason.json()["items"])

        listing = client.get("/api/v1/curation/items").json()
        assert listing["total"] == 2
        assert [item["filename"] for item in listing["items"]] == ["01.jpg", "02.jpg"]
        image = client.get(f"/api/v1/curation/items/{item_ids[0]}/thumbnail")
        assert image.status_code == 200
        assert image.content == paths_by_name["01.jpg"].read_bytes()

        csv_response = client.get("/api/v1/curation.csv")
        assert csv_response.status_code == 200
        with StringIO(csv_response.text.lstrip("\ufeff")) as csv_file:
            rows = list(csv.DictReader(csv_file))
        assert csv_response.text.lstrip("\ufeff").splitlines()[0] == (
            "index,filename,path,label,split,sha256,source,score,reason"
        )
        assert len(rows) == 2
        assert [row["filename"] for row in rows] == ["01.jpg", "02.jpg"]
        assert all(len(row["sha256"]) == 64 and row["source"] == "manual" for row in rows)
        assert all(row["reason"] == "check the unusual edge cases" for row in rows)
        assert all(Path(row["path"]).is_file() for row in rows)

        json_items = client.get("/api/v1/curation.json").json()
        assert [item["filename"] for item in json_items] == ["01.jpg", "02.jpg"]
        assert all(Path(item["path"]).is_file() for item in json_items)
        assert all(item["reason"] == "check the unusual edge cases" for item in json_items)

        with ZipFile(BytesIO(client.get("/api/v1/curation.zip").content)) as archive:
            names = archive.namelist()
            assert "manifest.csv" in names
            image_names = [name for name in names if name.startswith("images/")]
            assert len(image_names) == 2
            assert {archive.read(name) for name in image_names} == {
                paths_by_name["01.jpg"].read_bytes(), paths_by_name["02.jpg"].read_bytes(),
            }

        for path, expected_hash in classifier_fixture["hashes"].items():
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected_hash

    # A new API worker starts with an empty cart, matching Streamlit session state.
    with TestClient(create_app(model_catalog=lambda: [], model_loader=lambda _model: None)) as restarted:
        readback = restarted.get("/api/v1/curation/items").json()
        assert readback == {"items": [], "total": 0}
        cleared = restarted.delete("/api/v1/curation/items")
        assert cleared.status_code == 200 and cleared.json()["cleared"] == 0
        assert restarted.get("/api/v1/curation/items").json() == {"items": [], "total": 0}


def test_case_lv_web_01_cart_01_scored_candidate_keeps_first_provenance(
    classifier_fixture, monkeypatch, tmp_path
):
    """Panel candidates retain finite review scores and do not overwrite first provenance."""
    with _client(monkeypatch, tmp_path) as client:
        job = _run(client, classifier_fixture["folders"])
        run_id = job["run_id"]
        scores = {"0": 0.125, "1": 0.875}
        added = client.post(
            f"/api/v1/runs/{run_id}/curation/items",
            json={"indices": [0, 1], "source": "search", "scores": scores},
        )
        assert added.status_code == 201, added.text
        first_items = added.json()["items"]
        assert [(item["source"], item["score"]) for item in first_items] == [
            ("search", 0.125), ("search", 0.875),
        ]

        unselected_score = client.post(
            f"/api/v1/runs/{run_id}/curation/items",
            json={"indices": [0], "source": "duplicate", "scores": {"1": 1.0}},
        )
        non_finite_score = client.post(
            f"/api/v1/runs/{run_id}/curation/items",
            content='{"indices":[0],"scores":{"0":Infinity}}',
            headers={"content-type": "application/json"},
        )
        assert unselected_score.status_code == 422
        assert unselected_score.json()["code"] == "CURATION_SCORE_INDEX_NOT_SELECTED"
        assert non_finite_score.status_code == 422
        assert non_finite_score.json()["code"] == "CURATION_SCORE_NOT_FINITE"

        duplicate = client.post(
            f"/api/v1/runs/{run_id}/curation/items",
            json={"indices": [0], "source": "similar", "scores": {"0": 9.0}},
        )
        assert (duplicate.json()["added"], duplicate.json()["skipped"]) == (0, 1)
        assert [(item["source"], item["score"]) for item in duplicate.json()["items"]] == [
            ("search", 0.125), ("search", 0.875),
        ]
        csv_response = client.get("/api/v1/curation.csv")
        rows = list(csv.DictReader(StringIO(csv_response.text.lstrip("\ufeff"))))
        assert [float(row["score"]) for row in rows] == [0.125, 0.875]


def test_case_lv_web_01_cart_01_object_records_keep_object_identity(
    monkeypatch, tmp_path
):
    """Selecting two boxes from one image retains both object IDs in the cart."""
    folders = _detector_fixture(tmp_path / "detector")
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "object-cart-cache"))
    object_loader = lambda _model_id, **_kwargs: (lambda _crop: np.ones(384, dtype=np.float32))
    with TestClient(create_app(
        model_catalog=lambda: ["fixture-model"],
        model_loader=lambda _model_id: _fake_embedder(),
        object_model_loader=object_loader,
    )) as client:
        job = _run_custom(client, {
            "folders": [str(folder) for folder in folders],
            "mode": "detector",
            "unit": "object",
            "model_id": "fixture-model",
            "method": "pca",
        })
        assert job["state"] == "completed", job
        run = client.get(f"/api/v1/runs/{job['run_id']}").json()
        indices = [
            index for index, record in enumerate(run["records"])
            if record["filename"] == "02.png"
        ]
        assert len(indices) == 2
        response = client.post(
            f"/api/v1/runs/{job['run_id']}/curation/items", json={"indices": indices},
        )
        assert response.status_code == 201, response.text
        items = response.json()["items"]
        assert [item["obj_index"] for item in items] == [0, 1]
        assert all(item["level"] == "object" for item in items)
        assert items[0]["id"] != items[1]["id"]
        assert all("image_path" not in item and "path" not in item for item in items)


def _make_detection_evaluation_fixture(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "classes.txt").write_text("dent\n", encoding="utf-8")
    for filename, color in (
        ("matched.png", (20, 110, 210)),
        ("missed.png", (210, 80, 40)),
        ("gray.png", (80, 180, 70)),
    ):
        (root / "images").mkdir(exist_ok=True)
        (root / "labels").mkdir(exist_ok=True)
        Image.new("RGB", (64, 48), color).save(root / "images" / filename)
        (root / "labels" / f"{Path(filename).stem}.txt").write_text(
            "0 0.5 0.5 0.25 0.25\n", encoding="utf-8",
        )
    return root


def test_case_lv_web_10_eval_01_api_reuses_legacy_core_and_exports_path_safe_escapes(
    monkeypatch, tmp_path
):
    import round_ledger

    root = _make_detection_evaluation_fixture(tmp_path / "detection-evaluation")
    source_hashes = {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*") if path.is_file()
    }
    prediction_csv = (
        "filename,class,cx,cy,w,h,score\n"
        "matched.png,dent,0.5,0.5,0.25,0.25,0.9\n"
    )
    consensus_csv = (
        "filename,consensus,cx,cy,w,h\n"
        "matched.png,true,0.5,0.5,0.25,0.25\n"
        "missed.png,true,0.5,0.5,0.25,0.25\n"
        "gray.png,false,0.5,0.5,0.25,0.25\n"
    )

    output_dir = tmp_path / "eval-output"
    monkeypatch.setenv("LV_OUTPUT_DIR", str(output_dir))
    with _client(monkeypatch, tmp_path / "eval-api") as client:
        response = client.post("/api/v1/evaluations", json={
            "folders": [str(root)],
            "prediction_csv": prediction_csv,
            "consensus_csv": consensus_csv,
            "iou_thresh": 0.5,
            "conf_thresh": 0.0,
            "class_aware": True,
        })
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["overall"] == {
            "tp": 1, "fp": 0, "fn": 1, "n_gt": 2,
            "precision": 1.0, "recall": 0.5,
        }
        assert result["per_class"] == [{
            "class_name": "dent", "tp": 1, "fp": 0, "fn": 1,
            "n_gt": 2, "precision": 1.0, "recall": 0.5,
        }]
        assert result["escape_count"] == 1
        assert result["escapes"][0]["filename"] == "missed.png"
        assert result["gray_gt_count"] == 1
        assert result["consensus_gt_count"] == 2
        assert "CONSENSUS_NOT_PROVIDED" not in result["warnings"]
        assert str(root) not in response.text

        evaluation_id = result["evaluation_id"]
        image = client.get(
            f"/api/v1/evaluations/{evaluation_id}/escapes/0/thumbnail.jpg",
        )
        assert image.status_code == 200
        assert image.headers["content-type"] == "image/jpeg"
        exported = client.get(f"/api/v1/evaluations/{evaluation_id}/escapes.csv")
        assert exported.status_code == 200
        rows = list(csv.DictReader(StringIO(exported.text)))
        assert rows == [{
            "filename": "missed.png", "cls": "dent", "cx": "0.5", "cy": "0.5",
            "w": "0.25", "h": "0.25",
        }]

        round_id = round_ledger.start_round("fixture", {}, "curation")
        attached = client.post(f"/api/v1/rounds/{round_id}/evaluations", json={
            "evaluation_id": evaluation_id,
        })
        assert attached.status_code == 200, attached.text
        attached_body = attached.json()
        assert attached_body["attached"] is True
        saved_round = next(row for row in attached_body["rounds"] if row["round_id"] == round_id)
        report = saved_round["evaluations"][0]
        assert report["evaluation_id"] == evaluation_id
        assert report["parameters"] == {
            "iou_thresh": 0.5, "conf_thresh": 0.0, "class_aware": True,
        }
        assert report["summary"]["overall"]["recall"] == 0.5
        assert report["summary"]["escape_count"] == 1
        assert "escapes" not in report["summary"]
        assert str(root) not in attached.text
        assert {metric["name"] for metric in saved_round["metrics"]} == {
            "detection_recall", "detection_precision", "detection_fn", "detection_fp",
        }
        duplicate_attach = client.post(f"/api/v1/rounds/{round_id}/evaluations", json={
            "evaluation_id": evaluation_id,
        })
        assert duplicate_attach.status_code == 200
        assert duplicate_attach.json()["attached"] is False

        other_round_id = round_ledger.start_round("other", {}, "curation")
        conflicting_attach = client.post(f"/api/v1/rounds/{other_round_id}/evaluations", json={
            "evaluation_id": evaluation_id,
        })
        assert conflicting_attach.status_code == 409
        assert conflicting_attach.json()["code"] == "EVALUATION_ALREADY_ATTACHED"

        duplicate_root = tmp_path / "duplicate-dataset"
        (duplicate_root / "images").mkdir(parents=True)
        (duplicate_root / "labels").mkdir()
        Image.new("RGB", (64, 48), (30, 40, 50)).save(duplicate_root / "images" / "matched.png")
        (duplicate_root / "labels" / "matched.txt").write_text(
            "0 0.5 0.5 0.25 0.25\n", encoding="utf-8",
        )
        duplicate = client.post("/api/v1/evaluations", json={
            "folders": [str(root), str(duplicate_root)],
            "prediction_csv": prediction_csv,
        })
        assert duplicate.status_code == 400
        assert duplicate.json()["code"] == "DUPLICATE_IMAGE_FILENAMES"
        assert "matched.png" in duplicate.json()["message"]

    with _client(monkeypatch, tmp_path / "eval-api-reopened") as reopened:
        persisted = reopened.get("/api/v1/rounds")
        assert persisted.status_code == 200
        saved_round = next(row for row in persisted.json()["rounds"] if row["round_id"] == round_id)
        assert len(saved_round["evaluations"]) == 1
        assert saved_round["evaluations"][0]["summary"]["overall"]["recall"] == 0.5
        assert len(saved_round["metrics"]) == 4

    assert source_hashes == {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in root.rglob("*") if path.is_file()
    }


def test_case_lv_web_10_eval_01_managed_app_requires_granted_dataset_folder(
    monkeypatch, tmp_path
):
    root = _make_detection_evaluation_fixture(tmp_path / "managed-evaluation")
    prediction_csv = "filename,class,cx,cy,w,h\nmatched.png,dent,0.5,0.5,0.25,0.25\n"
    monkeypatch.setenv("NATIVEAPP_APP_ID", "visuallatent")
    monkeypatch.setattr(
        react_web_shell,
        "_resolve_nativeapp_folder_grant",
        lambda grant_id, app_id: root.resolve(),
    )
    with _client(monkeypatch, tmp_path / "eval-managed") as client:
        payload = {"folders": [str(root)], "prediction_csv": prediction_csv}
        denied = client.post("/api/v1/evaluations", json=payload)
        assert denied.status_code == 403
        assert denied.json()["code"] == "FOLDER_GRANT_REQUIRED"

        allowed = client.post("/api/v1/evaluations", json={
            **payload, "folder_grant_ids": ["hostgrant_fixture"],
        })
        assert allowed.status_code == 200, allowed.text


def test_case_lv_web_10_eval_01_demo_is_explicit_sample_with_fn_and_gray_band(
    monkeypatch, tmp_path
):
    import round_ledger

    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "evaluation-demo-cache"))
    monkeypatch.setenv("LV_OUTPUT_DIR", str(tmp_path / "evaluation-demo-output"))
    with _client(monkeypatch, tmp_path / "eval-demo") as client:
        response = client.post("/api/v1/evaluations/demo")
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["demo"] is True
        assert result["used_consensus"] is True
        assert result["escape_count"] > 0
        assert result["gray_gt_count"] > 0
        assert result["consensus_gt_count"] > 0
        assert str(tmp_path) not in response.text
        round_id = round_ledger.start_round("fixture", {}, "curation")
        attach_demo = client.post(f"/api/v1/rounds/{round_id}/evaluations", json={
            "evaluation_id": result["evaluation_id"],
        })
        assert attach_demo.status_code == 422
        assert attach_demo.json()["code"] == "SAMPLE_EVALUATION_NOT_ATTACHABLE"
        assert client.get("/api/v1/rounds").json()["rounds"][0]["evaluations"] == []
        exported = client.get(f"/api/v1/evaluations/{result['evaluation_id']}/escapes.csv")
        assert exported.status_code == 200
        assert len(list(csv.DictReader(StringIO(exported.text)))) == result["escape_count"]


def test_named_object_crop_exports_are_verified_and_collision_free(tmp_path):
    from fastapi import HTTPException
    from react_web_shell import _named_object_crop

    source = tmp_path / "photo.png"
    content_a, content_b = b"first frozen crop", b"second frozen crop"
    crop_a = tmp_path / (hashlib.sha256(content_a).hexdigest() + ".jpg")
    crop_b = tmp_path / (hashlib.sha256(content_b).hexdigest() + ".jpg")
    crop_a.write_bytes(content_a)
    crop_b.write_bytes(content_b)
    first = _named_object_crop(crop_a, source, 0)
    second = _named_object_crop(crop_b, source, 0)
    assert first.name == second.name == "photo__obj0.jpg"
    assert first != second and first.read_bytes() == content_a and second.read_bytes() == content_b
    first.write_bytes(b"modified")
    assert _named_object_crop(crop_a, source, 0).read_bytes() == content_a
    crop_a.unlink()
    with pytest.raises(HTTPException) as failure:
        _named_object_crop(crop_a, source, 0)
    assert failure.value.status_code == 409
    crop_b.write_bytes(b"modified")
    with pytest.raises(HTTPException) as failure:
        _named_object_crop(crop_b, source, 0)
    assert failure.value.status_code == 409


def test_new_object_analysis_does_not_deduplicate_a_different_frozen_crop(monkeypatch, tmp_path):
    dataset = tmp_path / "dataset"
    image = dataset / "images" / "sample.png"
    image.parent.mkdir(parents=True)
    (dataset / "labels").mkdir()
    (dataset / "classes.txt").write_text("item\n", encoding="utf-8")
    label = dataset / "labels" / "sample.txt"
    label.write_text("0 0.25 0.5 0.25 0.5\n", encoding="utf-8")
    Image.new("RGB", (64, 64), (180, 30, 10)).save(image)

    def loader(_model, **_policy):
        return lambda pixels: np.asarray(pixels).mean(axis=(0, 1)).astype(np.float32) / 255.0

    with _client(monkeypatch, tmp_path, object_model_loader=loader) as client:
        payload = {"folders": [str(dataset)], "mode": "detector", "unit": "object",
                   "model_ids": ["dinov2_vits14"], "methods": ["pca"]}
        first = _run_custom(client, payload)
        assert first["state"] == "completed", first
        added = client.post(f"/api/v1/runs/{first['run_id']}/curation/items", json={"indices": [0], "source": "manual"})
        assert added.status_code == 201 and added.json()["added"] == 1
        first_item = added.json()["items"][0]["id"]
        details = client.get(f"/api/v1/runs/{first['run_id']}/images/0/details").json()
        assert details["in_curation"] and details["curation_id"] == first_item
        assert client.post(f"/api/v1/runs/{first['run_id']}/curation/status", json={"indices": [0]}).json()["in_curation"] == [0]
        first_image = client.get(f"/api/v1/curation/items/{first_item}/thumbnail").content

        Image.new("RGB", (64, 64), (10, 30, 210)).save(image)
        label.write_text("0 0.75 0.5 0.25 0.5\n", encoding="utf-8")
        second = _run_custom(client, payload)
        assert second["state"] == "completed", second
        assert not client.get(f"/api/v1/runs/{second['run_id']}/images/0/details").json()["in_curation"]
        assert client.post(f"/api/v1/runs/{second['run_id']}/curation/status", json={"indices": [0]}).json()["in_curation"] == []
        added = client.post(f"/api/v1/runs/{second['run_id']}/curation/items", json={"indices": [0], "source": "manual"})
        assert added.status_code == 201 and added.json()["added"] == 1
        second_item = next(item["id"] for item in added.json()["items"] if item["id"] != first_item)
        assert client.get(f"/api/v1/runs/{second['run_id']}/images/0/details").json()["curation_id"] == second_item
        assert client.post(f"/api/v1/runs/{second['run_id']}/curation/status", json={"indices": [0]}).json()["in_curation"] == [0]
        assert client.get(f"/api/v1/curation/items/{first_item}/thumbnail").content == first_image
        assert client.get(f"/api/v1/curation/items/{second_item}/thumbnail").content != first_image


def test_object_snapshot_survives_source_change_in_review_and_curation(monkeypatch, tmp_path):
    import csv
    import io
    import zipfile
    import labeling_handoff

    dataset = tmp_path / "train"
    source = dataset / "images" / "example.png"
    source.parent.mkdir(parents=True)
    (dataset / "labels").mkdir()
    (dataset / "classes.txt").write_text("apple\nbanana\n", encoding="utf-8")
    (dataset / "labels" / "example.txt").write_text(
        "0 0.25 0.50 0.25 0.50\n0 0.75 0.50 0.25 0.50\n", encoding="utf-8")
    image = Image.new("RGB", (80, 48), (180, 30, 10))
    image.paste((20, 75, 220), (40, 0, 80, 48))
    image.save(source)
    monkeypatch.setenv("CIM_LOG_DIR", str(tmp_path / "inbox"))
    monkeypatch.setenv("LV_OUTPUT_DIR", str(tmp_path / "output"))

    def object_loader(_model, **_policy):
        return lambda pixels: np.asarray(pixels).mean(axis=(0, 1)).astype(np.float32) / 255.0

    with _client(monkeypatch, tmp_path, object_model_loader=object_loader) as client:
        job = _run_custom(client, {"folders": [str(dataset)], "mode": "detector", "unit": "object",
                                   "model_ids": ["dinov2_vits14"], "methods": ["pca"]})
        assert job["state"] == "completed", job
        run_id = job["run_id"]
        base = f"/api/v1/runs/{run_id}"
        crops = [client.get(f"{base}/images/{i}/crop").content for i in range(2)]
        assert crops[0] != crops[1]
        Image.new("RGB", (80, 48), (0, 255, 0)).save(source)
        for route, body in (("/similar.csv", {"model_id": "dinov2_vits14", "query_index": 0}),
                            ("/sampling.csv", {"indices": [0, 1]})):
            response = client.post(base + route, json=body)
            assert response.status_code == 200, response.text
            rows = list(csv.DictReader(io.StringIO(response.text)))
            assert len({row["path"] for row in rows}) == 2
            assert {Path(row["path"]).read_bytes() for row in rows} == set(crops)
            assert all(row["filename"] == Path(row["path"]).name for row in rows)
            assert {row["filename"] for row in rows} == {"example__obj0.jpg", "example__obj1.jpg"}
        cart = client.post(base + "/curation/items", json={"indices": [0, 1], "source": "manual"})
        assert cart.status_code == 201, cart.text
        ids = [item["id"] for item in cart.json()["items"]]
        assert {client.get(f"/api/v1/curation/items/{item_id}/thumbnail").content for item_id in ids} == set(crops)
        csv_rows = list(csv.DictReader(io.StringIO(client.get("/api/v1/curation.csv").text)))
        assert {Path(row["path"]).read_bytes() for row in csv_rows} == set(crops)
        assert all(row["filename"] == Path(row["path"]).name for row in csv_rows)
        assert {row["filename"] for row in csv_rows} == {"example__obj0.jpg", "example__obj1.jpg"}
        assert {row["sha256"] for row in csv_rows} == {hashlib.sha256(crop).hexdigest() for crop in crops}
        archive = client.get("/api/v1/curation.zip")
        with zipfile.ZipFile(io.BytesIO(archive.content)) as data:
            assert {data.read(name) for name in data.namelist() if name.startswith("images/")} == set(crops)
            assert {Path(name).name for name in data.namelist() if name.startswith("images/")} == {"example__obj0.jpg", "example__obj1.jpg"}
        source.unlink()
        preview = client.post(base + "/review-handoff/preview", json={"indices": [0, 1]})
        assert preview.status_code == 200, preview.text
        assert preview.json() == {"selected": 2, "unique": 2, "new": 2, "handled": 0, "sendable": 2}
        direct = client.post(base + "/review-handoff", json={"kind": "selection", "indices": [0],
                             "selection_source": "viewer", "model_id": "dinov2_vits14", "include_handled": True})
        assert direct.status_code == 201, direct.text
        preview = client.post(base + "/review-handoff/preview", json={"indices": [0, 1]})
        assert preview.json() == {"selected": 2, "unique": 2, "new": 1, "handled": 1, "sendable": 1}
        preview = client.post(base + "/review-handoff/preview", json={"indices": [0], "include_handled": False})
        assert preview.json()["sendable"] == 0
        preview = client.post(base + "/review-handoff/preview", json={"indices": [0], "include_handled": True})
        assert preview.json()["sendable"] == 1
        journal = client.post(base + "/curation/journal", json={"indices": [0, 1], "reason": "檢查物件"})
        assert journal.status_code == 201, journal.text
        replay = client.get(base + "/curation/journal/" + journal.json()["id"] + "/selection")
        assert replay.json()["indices"] == [0, 1]
        sent = client.post("/api/v1/curation/labeling-handoff/send", json={"item_ids": ids, "include_handled": True})
        assert sent.status_code == 201, sent.text
        folder = labeling_handoff.handoff_root() / sent.json()["handoff_id"]
        spec = labeling_handoff.load_spec(folder)
        assert {item["sha256"] for item in spec["items"]} == {hashlib.sha256(crop).hexdigest() for crop in crops}
        digest = spec["items"][0]["sha256"]
        (folder / "answers.csv").write_text(f"sha256,label\n{digest},banana\n", encoding="utf-8")
        response = client.post(f"/api/v1/labeling/handoffs/{sent.json()['handoff_id']}/readback", json={"run_id": run_id})
        assert response.status_code == 200, response.text
        assert response.json()["n_changed"] == 1
