import json
import sqlite3
from pathlib import Path

import pytest

from fp_external_models import ExternalModelRegistry


LEGACY = "legacy-8.3.203"
MODERN = "modern-8.4.142"


def inspection(asset, runtime=MODERN, head="one_to_many"):
    return {
        "model_sha256": asset["sha256"],
        "runtime_id": runtime,
        "runtime_release": runtime.split("-")[1],
        "head_path": head,
        "family": "yolov8",
        "default_config": {
            "model_path": "/local/path/never-returned.pt",
            "class_names": ["spot", "scratch"],
            "output_format": "xyxy" if head == "one_to_one" else "yolo_v8",
        },
    }


def test_pt_upload_is_inert_and_profile_binds_exact_inspected_checkpoint_runtime_and_head(tmp_path):
    registry = ExternalModelRegistry(tmp_path)
    asset = registry.ingest(b"fixture without executable weights", "detector.PT")
    sha = asset["sha256"]
    config = {"runtime_id": MODERN, "head_path": "one_to_many", "threshold": 0.5}
    assert asset["format"] == "pt"
    assert registry.list() == []
    with pytest.raises(ValueError, match="先確認信任來源"):
        registry.create("YOLO", sha, config)

    artifact = registry.record_inspection(sha, MODERN, inspection(asset))
    assert "model_path" not in json.dumps(artifact)
    with pytest.raises(ValueError, match="先確認信任來源"):
        registry.create("YOLO", sha, {**config, "head_path": "one_to_one"})
    with pytest.raises(ValueError, match="已檢查的 head"):
        registry.create("YOLO", sha, {**config, "output_format": "xyxy"})
    with pytest.raises(ValueError, match="另一種檔案格式"):
        registry.ingest(b"fixture without executable weights", "detector.onnx")

    profile = registry.create("YOLO", sha, config)
    reopened = ExternalModelRegistry(tmp_path)
    assert reopened.get(profile["id"], 1)["inspection"] == artifact
    assert profile["config"]["runtime_release"] == "8.4.142"
    assert reopened.runtime_config(profile["id"], 1, gradient=True)["head_path"] == "one_to_many"
    assert "model_path" not in json.dumps(profile)
    registry.asset_path(sha).write_bytes(b"changed after the trusted inspection")
    with pytest.raises(ValueError, match="完整性檢查失敗"):
        reopened.runtime_config(profile["id"], 1)


def test_onnx_deployment_can_pair_distinct_gradient_checkpoint_without_changing_previous_revision(tmp_path):
    registry = ExternalModelRegistry(tmp_path)
    deployment = registry.ingest(b"deployment fixture", "detector.onnx")
    gradient = registry.ingest(b"gradient fixture", "matching.pt")
    profile = registry.create("Deployment", deployment["sha256"], {"class_names": ["spot", "scratch"]})
    registry.record_inspection(gradient["sha256"], LEGACY, inspection(gradient, runtime=LEGACY))
    revised = registry.revise(profile["id"], 1, gradient_asset_sha256=gradient["sha256"],
                              gradient_config={"runtime_id": LEGACY, "head_path": "one_to_many"})
    assert revised["asset"] == profile["asset"]
    assert revised["config"] == profile["config"]
    assert revised["gradient_asset"]["sha256"] == gradient["sha256"]
    assert registry.runtime_config(profile["id"], 2)["model_path"].endswith(".onnx")
    assert registry.runtime_config(profile["id"], 2, gradient=True)["model_path"].endswith(".pt")
    with pytest.raises(ValueError, match="沒有已檢查"):
        registry.runtime_config(profile["id"], 1, gradient=True)


def test_legacy_model_registry_keeps_old_database_and_versions_while_allowing_updates(tmp_path):
    registry = ExternalModelRegistry(tmp_path)
    asset = registry.ingest(b"legacy checkpoint fixture", "detector.pt")
    legacy = tmp_path / "models"
    legacy_assets = legacy / "assets"
    legacy_assets.mkdir(parents=True)
    (legacy / asset["relative_path"]).write_bytes(b"legacy checkpoint fixture")
    path = legacy / "registry.sqlite"
    with sqlite3.connect(path) as database:
        database.execute("CREATE TABLE profiles (id TEXT, name TEXT, archived INTEGER, revision INTEGER, created_at TEXT)")
        database.execute("CREATE TABLE revisions (id TEXT, revision INTEGER, body TEXT)")
        database.execute("INSERT INTO profiles VALUES (?, ?, ?, ?, ?)", ("model_legacy", "Legacy", 0, 2, "2026-11-01"))
        snapshot = {"id": "model_legacy", "created_at": "2026-11-01", "deployment_asset": asset,
                    "gradient_asset": asset, "runtime_config": {"runtime_id": LEGACY, "head_path": "one_to_many"}}
        database.execute("INSERT INTO revisions VALUES (?, ?, ?)", ("model_legacy", 1, json.dumps({**snapshot, "revision": 1})))
        metadata = {"settings_source": "user_confirmed", "inspection_job_id": "i1", "inspection": inspection(asset, runtime=LEGACY)}
        database.execute("INSERT INTO revisions VALUES (?, ?, ?)", ("model_legacy", 2, json.dumps({**snapshot, "revision": 2, "metadata": metadata})))
    before = path.read_bytes()

    profile = registry.get("model_legacy", 2)
    assert profile["legacy"] and profile["asset"]["sha256"] == asset["sha256"]
    assert "model_path" not in json.dumps(profile)
    assert registry.runtime_config("model_legacy", 2)["model_path"].startswith(str(legacy_assets))
    with pytest.raises(ValueError, match="未完成受信任的檢查"):
        registry.runtime_config("model_legacy", 1)
    revised = registry.revise("model_legacy", 2)
    assert revised["revision"] == 3 and revised["legacy"]
    assert registry.get("model_legacy", 2)["revision"] == 2
    registry.update_library("model_legacy", 3, name="已更名", archived=True)
    assert not registry.list()
    restored = registry.update_library("model_legacy", 3, name="已更名", archived=False)
    assert restored["name"] == "已更名" and not restored["archived"]
    assert path.read_bytes() == before


def test_legacy_model_revises_new_weights_and_can_restore_old_revision_as_base(tmp_path):
    registry = ExternalModelRegistry(tmp_path)
    old = registry.ingest(b"original onnx", "old.onnx")
    legacy = tmp_path / "models"
    (legacy / "assets").mkdir(parents=True)
    (legacy / old["relative_path"]).write_bytes(b"original onnx")
    with sqlite3.connect(legacy / "registry.sqlite") as db:
        db.execute("CREATE TABLE profiles (id TEXT, name TEXT, archived INTEGER, revision INTEGER, created_at TEXT)")
        db.execute("CREATE TABLE revisions (id TEXT, revision INTEGER, body TEXT)")
        db.execute("INSERT INTO profiles VALUES (?, ?, ?, ?, ?)", ("model_legacy", "Legacy", 0, 1, "2026-11-01"))
        snapshot = {"id": "model_legacy", "revision": 1, "created_at": "2026-11-01",
                    "deployment_asset": old, "gradient_asset": None, "runtime_config": {"class_names": ["defect"]}}
        db.execute("INSERT INTO revisions VALUES (?, ?, ?)", ("model_legacy", 1, json.dumps(snapshot)))
    new = registry.ingest(b"updated onnx", "new.onnx")
    second = registry.revise("model_legacy", 1, asset_sha256=new["sha256"], config={"class_names": ["defect"]})
    assert second["asset"]["sha256"] == new["sha256"]
    assert Path(registry.runtime_config("model_legacy", 2)["model_path"]).read_bytes() == b"updated onnx"
    third = registry.revise("model_legacy", 2, config={"class_names": ["defect"]},
                            metadata={"station_name": "", "machine_rules": "", "based_on_revision": 1})
    assert third["metadata"]["based_on_revision"] == 1
    assert Path(registry.runtime_config("model_legacy", 3)["model_path"]).read_bytes() == b"original onnx"
    assert Path(registry.runtime_config("model_legacy", 2)["model_path"]).read_bytes() == b"updated onnx"
