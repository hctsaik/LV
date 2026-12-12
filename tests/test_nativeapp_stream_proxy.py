"""The Native web host streams backups while keeping its picker bridge."""
from __future__ import annotations

import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading

import pytest

pytest.importorskip("nativeapp_sdk.local_web_host")
from nativeapp_sdk.local_web_host import LocalWebState

from nativeapp_stream_proxy import serve_local_web


def test_backup_streams_both_directions_and_preserves_host_bridge(tmp_path):
    upload_started = threading.Event()
    continue_download = threading.Event()
    chunk = b"a" * (1024 * 1024)
    backup_id = "a" * 32

    class Sidecar(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            assert self.headers.get("X-LV-Auth") == "trusted"
            remaining = int(self.headers["Content-Length"])
            digest = hashlib.sha256()
            while remaining:
                piece = self.rfile.read(min(65536, remaining))
                if not piece:
                    break
                digest.update(piece)
                remaining -= len(piece)
                upload_started.set()
            body = json.dumps({"sha256": digest.hexdigest()}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            assert self.headers.get("X-LV-Auth") == "trusted"
            self.send_response(200)
            self.send_header("Content-Length", str(2 * len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)
            self.wfile.flush()
            assert continue_download.wait(5)
            self.wfile.write(chunk)

    sidecar = ThreadingHTTPServer(("127.0.0.1", 0), Sidecar)
    sidecar_thread = threading.Thread(target=sidecar.serve_forever, daemon=True)
    sidecar_thread.start()
    (tmp_path / "index.html").write_text("<head></head>", encoding="utf-8")
    state = LocalWebState(
        dist=tmp_path,
        sidecar_url=f"http://127.0.0.1:{sidecar.server_port}",
        proxy_headers={"X-LV-Auth": "trusted"},
        folder_grant_picker=lambda: {"grant_id": "grant-1", "display_name": "dataset"},
    )
    host = serve_local_web(state, host="127.0.0.1", port=0)
    host_thread = threading.Thread(target=host.serve_forever, daemon=True)
    host_thread.start()
    try:
        client = http.client.HTTPConnection("127.0.0.1", host.server_port, timeout=8)
        client.putrequest("POST", "/api/v1/investigation/workspace/inspect?inv_workspace=restored")
        client.putheader("Content-Length", str(2 * len(chunk)))
        client.putheader("X-LV-Auth", "untrusted")
        client.endheaders()
        client.send(chunk)
        assert upload_started.wait(5), "host buffered the upload instead of forwarding it"
        client.send(chunk)
        response = client.getresponse()
        assert response.status == 200
        assert json.loads(response.read())["sha256"] == hashlib.sha256(chunk + chunk).hexdigest()

        client.request("GET", f"/api/v1/investigation/workspace/backup/{backup_id}")
        response = client.getresponse()
        assert response.status == 200
        assert response.read(len(chunk)) == chunk
        continue_download.set()
        assert response.read() == chunk

        client.request("POST", "/__nativeapp/host/pick-folder", body="{}", headers={"Content-Type": "application/json"})
        response = client.getresponse()
        assert response.status == 200
        assert json.loads(response.read())["grant_id"] == "grant-1"
        client.close()
    finally:
        continue_download.set()
        host.shutdown()
        host.server_close()
        sidecar.shutdown()
        sidecar.server_close()
