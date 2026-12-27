"""Prepare a fresh dev catalog via the installed NativeApp SDK, never the live store."""

import json
import os
import shutil
from pathlib import Path

from nativeapp_platform.store import Store

os.umask(0o077)
p, n, a, v, app = (Path(os.environ[k]) for k in ["P", "N", "A", "V", "APP"])
lv = Path.cwd()
d = p / "qa"
d.mkdir()
(d / ".f15-isolated").write_text("LV F15")


def read(f):
    return json.loads(f.read_text())


def dump(f, b):
    f.write_text(json.dumps(b, ensure_ascii=False, indent=2))


(d / "downloads").mkdir()
shutil.copytree(v / "tests/fixtures/vision-platform", d / "viewer")
ds = d / "dataset"
for k in ("images", "labels"):
    shutil.copytree(d / "viewer" / k, ds / k / "train")
(ds / "data.yaml").write_text("train: images/train\nnames: [defect, reference]\n")
(ds / "classes.txt").write_text("defect\nreference\n")
shutil.copytree(ds, d / "center")
s = Store(d / "store")
base = read(n / "state/registry.json")["apps"]
apps = {}
for key in ["visuallatent", "annotation-standalone", "yolo-provider"]:
    e = base[key].copy()
    s.register_environment(
        read(n / "environments" / e["environment_id"] / "environment.json")
    )
    if e["model_set_id"]:
        m = n / "models/sets" / e["model_set_id"]
        q = d / "store/models/sets" / m.name
        q.parent.mkdir(exist_ok=True, parents=True)
        q.symlink_to(m, target_is_directory=True)
    if key != "yolo-provider":
        dest = d / "work" / key
        shutil.copytree(
            e["source_root"],
            dest,
            ignore=shutil.ignore_patterns("__pycache__", ".DS_Store"),
        )
        paths = (
            ["annotation_web", "annotation_runtime", "domain", "modules", "web/dist"]
            if key.startswith("annotation")
            else ["scripts", "web/dist"]
        )
        for part in paths:
            src = (a if key.startswith("annotation") else lv) / part
            if key == "visuallatent" and part == "web/dist" and os.getenv("LV_QA_DIST"):
                src = Path(os.environ["LV_QA_DIST"]).resolve()
            shutil.copytree(
                src,
                dest / part,
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns(
                    "__pycache__", ".DS_Store", "*.pyc", "node_modules"
                ),
            )
        e.update(source_root=str(dest), development=True)
    apps[key] = e
    params = e.copy()
    params.pop("development")
    params["app_root"] = Path(params.pop("source_root"))
    params["integration_root"] = Path(params["integration_root"])
    s.activate_app(**params)
dump(d / "store/state/registry.json", {"apps": apps})
(d / "profile").mkdir()
origin = "https://nativeapp-cv-image-viewer.leafy-seed-3581.chatgpt.site"
dump(
    d / "profile/trusted-websites.json",
    dict(
        schema_version=1,
        websites=[
            dict(
                title="CV Image Viewer",
                site_origin=origin,
                caller_app_id="cv-image-viewer",
                folder_access=True,
                preview_access=True,
                capability_grants=[
                    dict(
                        capability_id="vision.objects.detect",
                        provider_app_id="yolo-provider",
                        contract_range=">=1.0.0,<2.0.0",
                        permission_scope=["asset.read", "model.select"],
                    )
                ],
            )
        ],
    ),
)
print(d)
