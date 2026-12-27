"""Run from the LV checkout with prebuilt LV + Annotation and the installed macOS SDK."""

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

here = Path(__file__).resolve().parent
lv = here.parents[1]
home = Path.home()


def read(file):
    return json.loads(file.read_bytes())


def unused_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return str(sock.getsockname()[1])


def run():
    if not __debug__:
        raise RuntimeError("Assertions are required")
    os.umask(0o077)
    root = lv / "output/vision-f15"
    root.mkdir(exist_ok=True, parents=True)
    work = Path(tempfile.mkdtemp(prefix="journey-", dir=root))
    print(work, flush=True)
    qa = work / "qa"
    app = Path(
        os.getenv("APP", home / "Applications/NativeApp Evaluation.app")
    ).resolve()
    resources = app / "Contents/Resources"
    store = Path(
        os.getenv("N", home / "Library/Application Support/NativeApp")
    ).resolve()
    annotation = Path(os.getenv("A", lv.parent)).resolve()
    viewer = Path(os.getenv("V", annotation.parent / "YOLO_Image_Viewer")).resolve()
    env = {
        **os.environ,
        "A": str(annotation),
        "V": str(viewer),
        "N": str(store),
        "APP": str(app),
        "D": str(qa),
        "P": str(work),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": os.pathsep.join(map(str, [lv / "scripts", lv / "verify", lv])),
    }
    registry = read(store / "state/registry.json")["apps"]
    py = read(
        store
        / "environments"
        / registry["visuallatent"]["environment_id"]
        / "environment.json"
    )["python"]["executable"]
    subprocess.run(
        [py, here / "stage.py"],
        cwd=lv,
        env={
            **env,
            "PYTHONPATH": str(resources / "python"),
            "NATIVEAPP_PROTOCOL": str(resources / "protocol"),
        },
        check=True,
    )
    subprocess.run(
        [
            "node",
            "node_modules/vite/bin/vite.js",
            "build",
            "--mode",
            "trusted-web",
            "--outDir",
            work / "viewer-build",
        ],
        cwd=viewer / "web",
        env=env,
        check=True,
    )
    phases = [
        "center run base open prepare evidence0 sendA rejectA sendA acceptA evidenceA sendB cancelB evidenceCancel acceptedA partial closeViewer cancelExit pending",
        "run pending open recover sendB acceptB evidenceFinal accepted closeViewer convert protect preview confirm check publishCopy diff",
        "run check diff restore hostRestore relink final",
        "run final",
    ]
    auto = "--auto-sync" in sys.argv
    if auto:
        env["F15_AUTO"] = "1"
        phases = [
            "run base autoInit open prepare sendA rejectA noSync sendA acceptA autoA sendB cancelB autoCancel closeViewer cancelExit pending",
            "run pending autoPanel open autoRecover sendB outageB autoB closeViewer nativePanel check diff",
            "run check diff restore hostRestore final",
            "run final",
        ]
    for n, steps in enumerate(phases, 1):
        for mark in ["ready", "close"]:
            (qa / mark).unlink(missing_ok=True)
        port = unused_port()
        with (work / f"host-{n}.log").open("w") as log:
            host = subprocess.Popen(
                ["node", here / "host.cjs"],
                env={**env, "PORT": port},
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            try:
                for _ in range(240):
                    if host.poll() is not None:
                        raise RuntimeError("NativeApp failed to start")
                    if (qa / "ready").exists() and (
                        qa / "profile/DevToolsActivePort"
                    ).exists():
                        break
                    time.sleep(0.25)
                else:
                    raise TimeoutError("NativeApp did not become ready")
                subprocess.run(
                    [sys.executable, here / "journey.py", *steps.split()],
                    cwd=lv,
                    env=env,
                    check=True,
                    timeout=360,
                )
            finally:
                (qa / "close").touch()
                host.wait(timeout=60)
        assert (
            host.returncode == 0 and not read(qa / "store/state/leases.json")["leases"]
        )
        with socket.socket() as sock:
            assert sock.connect_ex(("127.0.0.1", int(port))) != 0
        print(f"PASS phase {n} and shutdown", flush=True)
    from evidence import reconcile

    if auto:
        assert not list((qa / "downloads").iterdir())
        print("PASS automatic handoff without file downloads")
    else:
        reconcile(qa / "evidence")
    print(qa / "evidence")


if __name__ == "__main__":
    run()
