from fastapi import HTTPException
from fastapi.testclient import TestClient

import react_web_shell


ENDPOINT = "/api/v1/visualize/setup"


def setup_with(folders, prediction_folder=None):
    return {
        "mode": "detector",
        "unit": "object",
        "models": ["dinov2_vits14"],
        "methods": ["pca", "lda", "sumap"],
        "object_policy": {"pad": 0.19, "target_res": 336, "head": "meanpool"},
        "umap_reference": True,
        "folders": folders,
        "folder_draft": "",
        "class_names": "蘋果, 香蕉",
        "class_file": {"name": "classes.txt", "names": ["蘋果", "香蕉"]},
        "prediction_folder": prediction_folder,
    }


def worker():
    return TestClient(react_web_shell.create_app(model_catalog=lambda: ["dinov2_vits14"]))


def test_standalone_visualize_setup_restores_controls_and_paths_after_restart(tmp_path, monkeypatch):
    monkeypatch.delenv("NATIVEAPP_APP_ID", raising=False)
    monkeypatch.delenv("LV_UI_STATE", raising=False)
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path))
    setup = setup_with(
        [{"name": "影像", "selection": str(tmp_path / "影像"), "grant_id": None}],
        {"name": "predict", "selection": str(tmp_path / "predict"), "grant_id": None},
    )
    setup["folder_draft"] = str(tmp_path / "draft")
    with worker() as client:
        assert client.get(ENDPOINT).json() == {"managed": False, "setup": None}
        assert client.put(ENDPOINT, json=setup).json() == {"saved": True}
    with worker() as client:
        assert client.get(ENDPOINT).json() == {"managed": False, "setup": setup}


def test_native_visualize_setup_requires_current_grants_and_keeps_only_labels_on_disk(tmp_path, monkeypatch):
    monkeypatch.setenv("NATIVEAPP_APP_ID", "visuallatent")
    legacy = tmp_path / "ui_state.json"
    legacy.write_text('{"legacy": true}')
    monkeypatch.setenv("LV_UI_STATE", str(legacy))
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "first-worker"))
    authorized, revoked = "hostgrant_test_active", "hostgrant_test_revoked"
    selected = tmp_path / "private" / "dataset"
    prediction_path = tmp_path / "private" / "predictions"
    setup = setup_with(
        [{"name": "資料集（別名）", "selection": str(selected), "grant_id": authorized}],
        {"name": str(prediction_path), "selection": str(prediction_path), "grant_id": revoked},
    )
    setup["folder_draft"] = str(tmp_path / "private" / "draft")
    calls = []

    def resolve(grant_id, app_id):
        calls.append((grant_id, app_id))
        if grant_id == revoked:
            raise HTTPException(status_code=403, detail="expired")
        assert grant_id == authorized
        return selected

    monkeypatch.setattr(react_web_shell, "_resolve_nativeapp_folder_grant", resolve)
    with worker() as client:
        assert client.put(ENDPOINT, json=setup).json() == {"saved": True}
        redacted = legacy.with_suffix(".react.json").read_text()
        assert "hostgrant" not in redacted
        assert str(selected.parent) not in redacted
        assert legacy.read_text() == '{"legacy": true}'
        assert calls == []

        same_session = client.get(ENDPOINT).json()
        assert same_session["managed"]
        assert same_session["setup"]["folders"] == [
            {"name": "資料集（別名）", "selection": f"@nativeapp-folder:{authorized}", "grant_id": authorized},
        ]
        assert same_session["setup"]["prediction_folder"] == {"name": "predictions", "selection": None, "grant_id": None}
        assert calls == [(authorized, "visuallatent"), (revoked, "visuallatent")]

    calls.clear()
    monkeypatch.setenv("LV_CACHE_DIR", str(tmp_path / "new-worker"))
    with worker() as client:
        restored = client.get(ENDPOINT).json()
        assert restored == {"managed": True, "setup": {
            **setup,
            "folders": [{"name": "資料集（別名）", "selection": None, "grant_id": None}],
            "prediction_folder": {"name": "predictions", "selection": None, "grant_id": None},
            "folder_draft": "",
        }}
        assert calls == []
