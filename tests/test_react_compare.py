"""Unit and local API acceptance for LV Compare Distributions."""
from __future__ import annotations

import hashlib
import time
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from react_web_shell import create_app


def _image(folder: Path, name: str, color: tuple[int, int, int]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    Image.new("RGB", (32, 28), color).save(path)
    return path


def test_compare_rejects_conflicting_taxonomies_within_group(tmp_path: Path):
    from react_compare import ComparisonInputError, _group_class_names

    images = []
    for split, label in (("train", "scratch"), ("val", "stain")):
        folder = tmp_path / split
        images.append(_image(folder / "images", "item.png", (60, 100, 180)))
        (folder / "classes.txt").write_text(f"{label}\n", encoding="utf-8")
    with pytest.raises(ComparisonInputError, match="incompatible class lists"):
        _group_class_names(images, [tmp_path], "A")


def _whole_embedder(path: Path) -> np.ndarray:
    pixels = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    result = np.zeros(384, dtype=np.float32)
    result[:3] = pixels.mean(axis=(0, 1)) / 255.0 + 0.01
    result[3] = len(path.name) / 10.0
    return result


def _object_embedder(image: Image.Image) -> np.ndarray:
    pixels = np.asarray(image.convert("RGB"), dtype=np.float32)
    result = np.zeros(384, dtype=np.float32)
    result[:3] = pixels.mean(axis=(0, 1)) / 255.0 + 0.01
    result[3] = image.width / max(image.height, 1)
    return result


def _completed_job(client: TestClient, payload: dict) -> dict:
    response = client.post("/api/v1/compare/jobs", json=payload)
    assert response.status_code == 202, response.text
    job_id = response.json()["job_id"]
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        job = client.get(f"/api/v1/compare/jobs/{job_id}").json()
        if job["state"] in {"completed", "failed", "cancelled"}:
            break
        time.sleep(0.02)
    else:
        pytest.fail("comparison job did not finish within 45 seconds")
    assert job["state"] == "completed", job
    return job


def _completed_run(client: TestClient, payload: dict) -> tuple[dict, dict]:
    job = _completed_job(client, payload)
    result = client.get(f"/api/v1/comparisons/{job['run_id']}")
    assert result.status_code == 200, result.text
    return job, result.json()


def test_automatic_tuning_reuses_matching_sources_and_invalidates_changes(tmp_path, monkeypatch):
    import react_compare

    roots = [tmp_path / "a", tmp_path / "b"]
    for root in roots:
        (root / "labels").mkdir(parents=True)
        (root / "classes.txt").write_text("widget\n", encoding="utf-8")
        _image(root / "images", "one.png", (80, 100, 150))
        (root / "labels" / "one.txt").write_text("0 0.5 0.5 0.6 0.6\n", encoding="utf-8")
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    weight = model_dir / "fixture-model.pth"
    weight.write_bytes(b"first model")
    monkeypatch.setattr(react_compare, "_DEFAULT_MODELS_DIR", model_dir)
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    calls = []

    def fake_tune(*args, **kwargs):
        calls.append(1)
        rows = [{"policy": dict(policy), "macro_purity": 0.5, "buckets": {}}
                for policy in react_compare.DEFAULT_CANDIDATES]
        return rows, dict(react_compare.DEFAULT_POLICY), {}

    monkeypatch.setattr(react_compare, "run_autotune", fake_tune)
    client = TestClient(create_app(model_catalog=lambda: ["fixture-model"],
        object_model_loader=lambda *_args, **_kwargs: _object_embedder))
    payload = {"folders_a": [str(roots[0])], "folders_b": [str(roots[1])],
               "model_id": "fixture-model", "unit": "object"}
    tuning = _completed_job(client, {**payload, "tune_only": True})["tuning_result"]
    _, result = _completed_run(client, payload)
    assert len(calls) == 1
    assert result["policy"] == tuning["policy"] and result["policy_source"] == "automatic"
    assert len(result["autotune_rows"]) == len(tuning["autotune_rows"]) == 6
    _completed_run(client, payload)
    assert len(calls) == 1
    _image(roots[0] / "images", "one.png", (81, 100, 150))
    _completed_run(client, payload)
    assert len(calls) == 2
    (roots[0] / "labels" / "one.txt").write_text("0 0.5 0.5 0.5 0.6\n", encoding="utf-8")
    _completed_run(client, payload)
    assert len(calls) == 3
    for root in roots:
        (root / "classes.txt").write_text("defect\n", encoding="utf-8")
    _completed_run(client, payload)
    assert len(calls) == 4
    weight.write_bytes(b"different model")
    _completed_run(client, payload)
    assert len(calls) == 5
    _completed_job(client, {**payload, "tune_only": True})
    _completed_run(client, payload)
    assert len(calls) == 6


@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("method", ["pca", "lda", "tsne", "umap", "sumap"])
def test_comparison_projection_matches_pinned_streamlit_fit(method, dimension):
    from sklearn.decomposition import PCA
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.manifold import TSNE
    from threadpoolctl import threadpool_limits

    from react_compare import project_comparison

    vectors = np.random.default_rng(42).normal(size=(12, 8)).astype(np.float32)
    vectors[6:, :2] += 2
    groups = [0] * 6 + [1] * 6
    records = [{"label": "widget", "filename": f"image-{i}.png"} for i in range(12)]
    actual = project_comparison({
        "records_a": records[:6], "records_b": records[6:],
        "_embeddings_a": vectors[:6], "_embeddings_b": vectors[6:],
    }, label="widget", method=method, dimension=dimension)

    # 7d714c5:scripts/app.py::_render_compare_by_class (6201–6228) fits at
    # the requested dimension and fills LDA's missing axes with PCA.
    if method == "pca":
        expected = PCA(n_components=dimension, random_state=42).fit_transform(vectors)
    elif method == "lda":
        lda = LinearDiscriminantAnalysis(n_components=1).fit_transform(vectors, groups)
        padding = PCA(n_components=dimension - 1, random_state=42).fit_transform(vectors)
        expected = np.hstack([lda, padding])
    elif method == "tsne":
        with threadpool_limits(limits=1):
            expected = TSNE(n_components=dimension, perplexity=11, random_state=42).fit_transform(vectors)
    else:
        umap = pytest.importorskip("umap")
        estimator = umap.UMAP(n_components=dimension, n_neighbors=11, random_state=42)
        expected = estimator.fit_transform(vectors, y=groups) if method == "sumap" else estimator.fit_transform(vectors)
    axes = ("x", "y", "z")[:dimension]
    assert actual["method"] == method
    assert actual["warnings"] == []
    np.testing.assert_allclose([[point[axis] for axis in axes] for point in actual["points"]], expected)


def test_case_lv_web_02_img_01_whole_image_drift_projection_and_path_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    a = [_image(tmp_path / "a", f"a-{i}.png", (230, 20 + i, 30)) for i in range(3)]
    b = [_image(tmp_path / "b", f"b-{i}.png", (20, 35, 225 - i)) for i in range(3)]
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in a + b}
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "app-cache"))
    client = TestClient(create_app(
        model_catalog=lambda: ["fixture-model"],
        model_loader=lambda _model_id: _whole_embedder,
    ))

    job, result = _completed_run(client, {
        "folders_a": [str(tmp_path / "a")],
        "folders_b": [str(tmp_path / "b")],
        "model_id": "fixture-model",
        "unit": "whole",
    })
    projection = client.post(f"/api/v1/comparisons/{job['run_id']}/projections", json={
        "label": "(全部影像)", "method": "pca", "dimension": 2,
    })

    assert projection.status_code == 200, projection.text
    view = projection.json()
    from sklearn.decomposition import PCA

    # Independently reproduce the legacy Streamlit means, normalization, and
    # 2D PCA on the same fixed fixture embeddings.
    embeddings_a = np.stack([_whole_embedder(path) for path in a])
    embeddings_b = np.stack([_whole_embedder(path) for path in b])
    mean_a = embeddings_a.mean(axis=0)
    mean_a = mean_a / (np.linalg.norm(mean_a) + 1e-9)
    mean_b = embeddings_b.mean(axis=0)
    mean_b = mean_b / (np.linalg.norm(mean_b) + 1e-9)
    expected_drift = round(max(0.0, 1.0 - float(mean_a @ mean_b)), 4)
    expected_projection = PCA(n_components=2, random_state=42).fit_transform(
        np.vstack([embeddings_a, embeddings_b])
    )

    assert len(result["records_a"]) == len(result["records_b"]) == 3
    assert result["rows"] == [{
        "label": "(全部影像)", "a_count": 3, "b_count": 3, "drift": result["rows"][0]["drift"],
    }]
    assert result["rows"][0]["drift"] == expected_drift
    assert len(view["points"]) == 6
    assert {point["group"] for point in view["points"]} == {"A", "B"}
    assert np.allclose(
        [[point["x"], point["y"]] for point in view["points"]],
        expected_projection,
        rtol=1e-5,
        atol=1e-5,
    )
    assert all(np.isfinite([point["x"], point["y"]]).all() for point in view["points"])
    assert "_paths_a" not in result and "image_paths" not in result
    image = client.get(f"/api/v1/comparisons/{job['run_id']}/images/a/0")
    invalid = client.get(f"/api/v1/comparisons/{job['run_id']}/images/a/99")
    assert image.status_code == 200 and image.content == a[0].read_bytes()
    assert invalid.status_code == 404
    assert {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in a + b} == before
    assert list((tmp_path / "app-cache").rglob("*.npz"))


def test_standalone_compare_retune_measures_only_smaller_group(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    roots = [tmp_path / "a", tmp_path / "b"]
    colors = ((220, 30, 40), (25, 60, 220))
    for root, size, color in zip(roots, (3, 2), colors):
        (root / "labels").mkdir(parents=True)
        for index in range(size):
            _image(root / "images", f"image-{index}.png", color)
            (root / "labels" / f"image-{index}.txt").write_text("0 0.5 0.5 0.6 0.6\n", encoding="utf-8")
    observed = set()

    def embed(image: Image.Image) -> np.ndarray:
        observed.add(image.getpixel((0, 0)))
        return _object_embedder(image)

    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "app-cache"))
    application = create_app(model_catalog=lambda: ["fixture-model"], object_model_loader=lambda *args, **kwargs: embed)
    client = TestClient(application)
    payload = {
        "folders_a": [str(roots[0])], "folders_b": [str(roots[1])],
        "model_id": "fixture-model", "unit": "object", "class_names": ["widget"],
    }
    measured = _completed_job(client, {**payload, "tune_only": True})
    tuning = measured["tuning_result"]
    assert measured["run_id"] is None and application.state.comparison_runs == {}
    assert tuning["group"] == "B" and len(tuning["autotune_rows"]) == 6
    assert observed == {colors[1]}

    _, result = _completed_run(client, payload)
    assert set(colors).issubset(observed)
    assert result["policy"] == tuning["policy"]
    assert result["policy_source"] == "automatic"
    assert result["rows"][0]["a_count"] == 3 and result["rows"][0]["b_count"] == 2
    assert client.post("/api/v1/compare/jobs", json={**payload, "unit": "whole", "tune_only": True}).status_code == 422


def test_case_lv_web_02_obj_01_compares_shared_classes_and_keeps_boxes_private(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    roots = [tmp_path / "det-a", tmp_path / "det-b"]
    colors = [(210, 40, 35), (35, 50, 210)]
    for root, color in zip(roots, colors):
        (root / "labels").mkdir(parents=True)
        (root / "classes.txt").write_text("widget\n", encoding="utf-8")
        _image(root / "images", "same-name.png", color)
        (root / "labels" / "same-name.txt").write_text("0 0.5 0.5 0.7 0.6\n", encoding="utf-8")
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "app-cache"))
    client = TestClient(create_app(
        model_catalog=lambda: ["fixture-model"],
        model_loader=lambda _model_id: _whole_embedder,
        object_model_loader=lambda _model_id, **_kwargs: _object_embedder,
    ))

    job, result = _completed_run(client, {
        "folders_a": [str(roots[0])],
        "folders_b": [str(roots[1])],
        "model_id": "fixture-model",
        "unit": "object",
        "object_policy": {"pad": 0.2, "target_res": 280, "head": "meanpool"},
    })
    projection = client.post(f"/api/v1/comparisons/{job['run_id']}/projections", json={
        "label": "widget", "method": "pca", "dimension": 2,
        "min_confidence": 0.0, "max_confidence": 1.0, "min_short_px": 0,
    })

    assert projection.status_code == 200, projection.text
    assert result["rows"][0]["label"] == "widget"
    assert result["rows"][0]["a_count"] == result["rows"][0]["b_count"] == 1
    assert result["policy"] == {"pad": 0.2, "target_res": 280, "head": "meanpool"}
    assert result["policy_source"] == "manual"
    assert result["autotune_rows"] == []
    assert result["records_a"][0]["bbox"] == [0.5, 0.5, 0.7, 0.6]
    assert "path" not in result["records_a"][0]
    from interaction import crop_bbox, discover_yolo_objects

    def legacy_fixture_crop(image_path: Path) -> Image.Image:
        meta = discover_yolo_objects([image_path], ["widget"])[0]
        with Image.open(image_path) as source:
            original = source.convert("RGB")
        cx, cy, width, height = meta["bbox"]
        pad_px = int(min(64, max(8, round(result["policy"]["pad"] * max(
            width * original.width, height * original.height,
        )))))
        return crop_bbox(original, cx, cy, width, height, pad_px=pad_px)

    path_a = roots[0] / "images" / "same-name.png"
    crop_a = legacy_fixture_crop(path_a)
    legacy_mean_a = _object_embedder(crop_a)
    legacy_mean_b = _object_embedder(legacy_fixture_crop(roots[1] / "images" / "same-name.png"))
    legacy_mean_a /= np.linalg.norm(legacy_mean_a) + 1e-9
    legacy_mean_b /= np.linalg.norm(legacy_mean_b) + 1e-9
    legacy_drift = round(max(0.0, 1.0 - float(legacy_mean_a @ legacy_mean_b)), 4)
    assert result["rows"][0]["drift"] == legacy_drift
    assert len(projection.json()["points"]) == 2
    assert np.allclose(
        [[point["x"], point["y"]] for point in projection.json()["points"]],
        np.zeros((2, 2)),
    )
    projection_3d = client.post(f"/api/v1/comparisons/{job['run_id']}/projections", json={
        "label": "widget", "method": "pca", "dimension": 3,
        "min_confidence": 0.0, "max_confidence": 1.0, "min_short_px": 0,
    })
    assert projection_3d.status_code == 200, projection_3d.text
    assert np.allclose(
        [[point["x"], point["y"], point["z"]] for point in projection_3d.json()["points"]],
        np.zeros((2, 3)),
    )
    url = f"/api/v1/comparisons/{job['run_id']}/images/a/0"
    assert client.get(url).content == path_a.read_bytes()
    with BytesIO() as jpeg:
        crop_a.save(jpeg, format="JPEG", quality=88)
        response = client.get(url, params={"crop": True})
        assert response.headers["content-type"] == "image/jpeg"
        assert response.content == jpeg.getvalue()
    original_crop = response.content
    Image.new("RGB", (64, 64), (0, 255, 0)).save(path_a)
    assert client.get(url, params={"crop": True}).content == original_crop
    assert client.get(url).status_code == 409
    path_a.unlink()
    assert client.get(url, params={"crop": True}).content == original_crop


def test_case_lv_web_02_state_01_compare_selection_adds_unique_original_images_to_curation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    roots = [tmp_path / "det-a", tmp_path / "det-b"]
    (roots[0] / "images").mkdir(parents=True)
    (roots[0] / "labels").mkdir()
    (roots[1] / "images").mkdir(parents=True)
    (roots[1] / "labels").mkdir()
    before = []
    for index, root in enumerate(roots):
        image_path = root / "images" / f"group-{index}.png"
        Image.new("RGB", (64, 56), (70 + index * 90, 60, 150)).save(image_path)
        (root / "classes.txt").write_text("widget\n", encoding="utf-8")
        label_rows = (
            ["0 0.3 0.4 0.4 0.5 0.40", "0 0.7 0.6 0.3 0.4 0.45"]
            if index == 0 else
            ["0 0.3 0.4 0.4 0.5 0.40", "0 0.7 0.6 0.3 0.4 0.90"]
        )
        (root / "labels" / f"group-{index}.txt").write_text("\n".join(label_rows) + "\n", encoding="utf-8")
        before.extend([image_path, root / "classes.txt", root / "labels" / f"group-{index}.txt"])
    hashes_before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in before}
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "app-cache"))
    client = TestClient(create_app(
        model_catalog=lambda: ["fixture-model"],
        model_loader=lambda _model_id: _whole_embedder,
        object_model_loader=lambda _model_id, **_kwargs: _object_embedder,
    ))

    job, result = _completed_run(client, {
        "folders_a": [str(roots[0])],
        "folders_b": [str(roots[1])],
        "model_id": "fixture-model",
        "unit": "object",
    })
    assert [record["score"] for record in result["records_a"]] == [0.4, 0.45]
    assert [record["score"] for record in result["records_b"]] == [0.4, 0.9]
    response = client.post(
        f"/api/v1/comparisons/{job['run_id']}/curation/items",
        json={"selections": [
            {"group": "A", "index": 0}, {"group": "A", "index": 1},
            {"group": "B", "index": 0},
        ]},
    )
    assert response.status_code == 201, response.text
    payload = response.json()
    assert (payload["added"], payload["skipped"], payload["total"]) == (2, 0, 2)
    assert [
        (item["filename"], item["label"], item["source"], item["score"], item["level"])
        for item in payload["items"]
    ] == [
        ("group-0.png", "widget", "compare", 0.4, "image"),
        ("group-1.png", "widget", "compare", 0.4, "image"),
    ]
    assert all(not {"path", "image_path", "bbox", "obj_index"} & item.keys() for item in payload["items"])

    invalid = client.post(
        f"/api/v1/comparisons/{job['run_id']}/curation/items",
        json={"selections": [{"group": "A", "index": 0}, {"group": "B", "index": 9}]},
    )
    assert invalid.status_code == 422
    assert client.get("/api/v1/curation/items").json()["total"] == 2
    assert {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in before} == hashes_before


def test_case_lv_web_02_rejects_missing_groups_and_invalid_projection(tmp_path, monkeypatch):
    empty_a, empty_b = tmp_path / "empty-a", tmp_path / "empty-b"
    empty_a.mkdir()
    empty_b.mkdir()
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "app-cache"))
    client = TestClient(create_app(
        model_catalog=lambda: ["fixture-model"],
        model_loader=lambda _model_id: _whole_embedder,
    ))
    invalid_policy = client.post("/api/v1/compare/jobs", json={
        "folders_a": [str(empty_a)], "folders_b": [str(empty_b)],
        "model_id": "fixture-model", "unit": "object",
        "object_policy": {"pad": 0.7, "target_res": 280, "head": "meanpool"},
    })
    assert invalid_policy.status_code == 422
    job_response = client.post("/api/v1/compare/jobs", json={
        "folders_a": [str(empty_a)], "folders_b": [str(empty_b)],
        "model_id": "fixture-model", "unit": "whole",
    })
    job_id = job_response.json()["job_id"]
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        job = client.get(f"/api/v1/compare/jobs/{job_id}").json()
        if job["state"] in {"failed", "completed"}:
            break
        time.sleep(0.02)
    assert job["state"] == "failed"
    assert job["error"]["code"] == "NO_IMAGES_A"
    assert "C:\\" not in job["error"]["message"]


def test_case_lv_web_02_img_01_managed_comparison_requires_and_binds_both_folder_grants(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    import react_web_shell

    folder_a = tmp_path / "group-a"
    folder_b = tmp_path / "group-b"
    _image(folder_a, "a.png", (220, 30, 40))
    _image(folder_b, "b.png", (30, 50, 220))
    monkeypatch.setenv("NATIVEAPP_APP_ID", "visuallatent")
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "cache"))
    grants = {"grant-a": folder_a.resolve(), "grant-b": folder_b.resolve()}
    resolved: list[tuple[str, str]] = []

    def resolve(grant_id: str, app_id: str) -> Path:
        resolved.append((grant_id, app_id))
        return grants[grant_id]

    monkeypatch.setattr(react_web_shell, "_resolve_nativeapp_folder_grant", resolve)
    client = TestClient(create_app(
        model_catalog=lambda: ["fixture-model"],
        model_loader=lambda _model_id: _whole_embedder,
    ))
    payload = {
        "folders_a": [str(folder_a)],
        "folder_grant_ids_a": [None],
        "folders_b": [str(folder_b)],
        "folder_grant_ids_b": ["grant-b"],
        "model_id": "fixture-model",
        "unit": "whole",
    }

    missing = client.post("/api/v1/compare/jobs", json=payload)
    assert missing.status_code == 403
    assert missing.json()["code"] == "FOLDER_GRANT_REQUIRED"
    assert resolved == []

    missing_b = client.post("/api/v1/compare/jobs", json={
        **payload,
        "folder_grant_ids_a": ["grant-a"],
        "folder_grant_ids_b": [None],
    })
    assert missing_b.status_code == 403
    assert missing_b.json()["code"] == "FOLDER_GRANT_REQUIRED"

    mismatch = client.post("/api/v1/compare/jobs", json={
        **payload,
        "folder_grant_ids_a": ["grant-a"],
        "folder_grant_ids_b": ["grant-a"],
    })
    assert mismatch.status_code == 403
    assert mismatch.json()["code"] == "FOLDER_GRANT_MISMATCH"
    assert str(tmp_path) not in mismatch.text
    assert "grant-a" not in mismatch.text

    result = client.post("/api/v1/compare/jobs", json={
        **payload,
        "folder_grant_ids_a": ["grant-a"],
    })
    assert result.status_code == 202, result.text
    assert str(tmp_path) not in result.text
    job_id = result.json()["job_id"]
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        job = client.get(f"/api/v1/compare/jobs/{job_id}").json()
        if job["state"] in {"failed", "completed", "cancelled"}:
            break
        time.sleep(0.02)
    assert job["state"] == "completed", job
    summary = client.get(f"/api/v1/comparisons/{job['run_id']}")
    assert summary.status_code == 200, summary.text
    assert str(tmp_path) not in summary.text
    assert "grant-a" not in summary.text and "grant-b" not in summary.text
    assert resolved == [
        ("grant-a", "visuallatent"),
        ("grant-a", "visuallatent"),
        ("grant-a", "visuallatent"), ("grant-a", "visuallatent"),
        ("grant-b", "visuallatent"),
    ]


@pytest.mark.parametrize("split", ["", "train"])
def test_case_lv_web_02_obj_01_no_shared_classes_is_explicit_and_path_safe(tmp_path, monkeypatch, split):
    roots = [tmp_path / "det-a", tmp_path / "det-b"]
    for root, label in zip(roots, ("alpha", "beta")):
        dataset = root / split
        (dataset / "images").mkdir(parents=True)
        (dataset / "labels").mkdir()
        (dataset / "classes.txt").write_text(f"{label}\n", encoding="utf-8")
        _image(dataset / "images", "item.png", (60, 100, 180))
        (dataset / "labels" / "item.txt").write_text("0 0.5 0.5 0.7 0.6\n", encoding="utf-8")
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "app-cache"))
    client = TestClient(create_app(
        model_catalog=lambda: ["fixture-model"],
        model_loader=lambda _model_id: _whole_embedder,
        object_model_loader=lambda _model_id, **_kwargs: _object_embedder,
    ))

    response = client.post("/api/v1/compare/jobs", json={
        "folders_a": [str(roots[0])], "folders_b": [str(roots[1])],
        "model_id": "fixture-model", "unit": "object",
    })
    assert response.status_code == 202, response.text
    job_id = response.json()["job_id"]
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        job = client.get(f"/api/v1/compare/jobs/{job_id}").json()
        if job["state"] in {"failed", "completed", "cancelled"}:
            break
        time.sleep(0.02)
    else:
        pytest.fail("comparison job did not report the missing shared classes")

    assert job["state"] == "failed"
    assert job["error"]["code"] == "NO_COMMON_CLASSES"
    assert job["error"]["only_in_a"] == ["alpha"]
    assert job["error"]["only_in_b"] == ["beta"]
    assert "no shared detection classes" in job["error"]["message"].lower()
    assert str(tmp_path) not in job["error"]["message"]
