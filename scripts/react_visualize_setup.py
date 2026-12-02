"""Persist LV's Visualize controls without persisting NativeApp credentials."""
from __future__ import annotations

import json
import os
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path, PureWindowsPath
from typing import Annotated, Literal

from fastapi import HTTPException
from pydantic import BaseModel, Field, ValidationError


ShortText = Annotated[str, Field(max_length=256)]
LocalText = Annotated[str, Field(max_length=4096)]


class SetupFolder(BaseModel):
    name: ShortText
    selection: LocalText | None = None
    grant_id: ShortText | None = None


class SetupClassFile(BaseModel):
    name: ShortText
    names: list[ShortText] = Field(max_length=256)


class SetupObjectPolicy(BaseModel):
    pad: float = Field(ge=0, le=0.5)
    target_res: Literal[168, 196, 224, 280, 336, 392, 448]
    head: Literal["cls", "meanpool"]


class VisualizeSetup(BaseModel):
    mode: Literal["classifier", "detector"]
    unit: Literal["image", "object"]
    models: list[ShortText] = Field(max_length=64)
    methods: list[Literal["pca", "tsne", "umap", "lda", "sumap"]] = Field(max_length=5)
    object_policy: SetupObjectPolicy
    umap_reference: bool
    folders: list[SetupFolder] = Field(max_length=128)
    folder_draft: LocalText = ""
    class_names: LocalText = ""
    class_file: SetupClassFile | None = None
    prediction_folder: SetupFolder | None = None


def _display_name(value: str) -> str:
    return PureWindowsPath(value.strip().replace("/", "\\")).name or "Folder"


def _redact_folder(folder: SetupFolder | None) -> SetupFolder | None:
    return SetupFolder(name=_display_name(folder.name)) if folder is not None else None


class VisualizeSetupStore:
    def __init__(self) -> None:
        legacy = os.environ.get("LV_UI_STATE")
        cache = Path(os.environ.get("LV_CACHE_DIR") or Path(__file__).resolve().parents[1] / ".lv_cache")
        self.path = Path(legacy).with_suffix(".react.json") if legacy else cache / "visualize-setup.react.json"
        self._session: VisualizeSetup | None = None
        self._lock = threading.Lock()

    def read(self, app_id: str, resolve: Callable[[str, str], Path]) -> VisualizeSetup | None:
        with self._lock:
            setup = self._session
            if setup is None:
                try:
                    with self.path.open("rb") as state:
                        setup = VisualizeSetup.model_validate_json(state.read(512 * 1024))
                except (OSError, ValidationError, ValueError):
                    return None
            in_session = self._session is not None
        if not app_id:
            return setup

        def authorized(folder: SetupFolder | None) -> SetupFolder | None:
            if folder is None or not in_session or not folder.grant_id:
                return _redact_folder(folder)
            try:
                resolve(folder.grant_id, app_id)
            except HTTPException:
                return _redact_folder(folder)
            return SetupFolder(name=_display_name(folder.name), selection=f"@nativeapp-folder:{folder.grant_id}", grant_id=folder.grant_id)

        return setup.model_copy(update={
            "folders": [authorized(folder) for folder in setup.folders],
            "prediction_folder": authorized(setup.prediction_folder),
            "folder_draft": "",
        })

    def write(self, setup: VisualizeSetup, *, managed: bool) -> None:
        class_file = setup.class_file
        if class_file is not None:
            class_file = class_file.model_copy(update={"name": _display_name(class_file.name)})
        setup = setup.model_copy(update={"class_file": class_file})
        if managed:
            # The worker may recheck these credentials on a page reload. Nothing on disk can grant access.
            stored = setup.model_copy(update={
                "folders": [_redact_folder(folder) for folder in setup.folders],
                "prediction_folder": _redact_folder(setup.prediction_folder),
                "folder_draft": "",
            })
        else:
            # Standalone path selections cannot carry NativeApp grants.
            def standalone(folder: SetupFolder | None) -> SetupFolder | None:
                if folder and (folder.grant_id or (folder.selection or "").startswith("@nativeapp-folder:")):
                    return _redact_folder(folder)
                return folder

            stored = setup.model_copy(update={
                "folders": [standalone(folder) for folder in setup.folders],
                "prediction_folder": standalone(setup.prediction_folder),
            })
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False) as temporary:
                scratch = Path(temporary.name)
                try:
                    temporary.write(stored.model_dump_json().encode("utf-8"))
                    temporary.flush()
                    temporary.close()
                    scratch.replace(self.path)
                finally:
                    scratch.unlink(missing_ok=True)
            self._session = setup if managed else stored
