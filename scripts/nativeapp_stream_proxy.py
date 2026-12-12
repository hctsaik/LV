"""Stream investigation backups through NativeApp's existing local web host.

The SDK handler remains responsible for the folder-picker bridge, assets, and
all other API routes.  Backup files can be several GiB, so these three routes
must not be buffered in the host process before forwarding them to LV.
"""
from __future__ import annotations

import http.client
import re
from urllib.parse import unquote, urlparse

from nativeapp_sdk.local_web_host import (
    LocalWebError, LocalWebServer, LocalWebState, make_handler, split_sidecar,
)

from react_investigation_workspace import MAX_UPLOAD_BYTES


_BACKUP_PATH = re.compile(r"^/api/v1/investigation/workspace/backup/[a-f0-9]{32}$")
_UPLOAD_PATHS = frozenset({
    "/api/v1/investigation/workspace/inspect",
    "/api/v1/investigation/workspace/restore",
})
_CHUNK_SIZE = 1024 * 1024


def _stream_handler():
    base = make_handler()

    class Handler(base):
        def _proxy(self):
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            upload = self.command == "POST" and path in _UPLOAD_PATHS
            download = self.command in {"GET", "HEAD"} and bool(_BACKUP_PATH.fullmatch(path))
            if not upload and not download:
                return super()._proxy()

            lengths = self.headers.get_all("Content-Length", [])
            if self.headers.get("Transfer-Encoding") or len(lengths) > 1:
                self.close_connection = True
                return self._json(400, {"code": "INVALID_INPUT", "message": "無法處理這個傳輸格式。"})
            try:
                length = int(lengths[0]) if lengths else 0
                if length < 0 or (upload and not lengths):
                    raise ValueError
            except ValueError:
                self.close_connection = True
                return self._json(411, {"code": "INVALID_INPUT", "message": "需要有效的檔案大小。"})
            if upload and length > MAX_UPLOAD_BYTES:
                self.close_connection = True
                return self._json(413, {"code": "INVALID_INPUT", "message": "工作區備份 ZIP 不可超過 8.5 GiB。"})

            state = self.state
            host, port = split_sidecar(state.sidecar_url)
            target = parsed.path + ("?" + parsed.query if parsed.query else "")
            connection = http.client.HTTPConnection(host, port, timeout=600)
            sent_response = False
            try:
                connection.putrequest(self.command, target, skip_accept_encoding=True)
                configured = {key.lower() for key in state.proxy_headers}
                for key, value in self.headers.items():
                    if key.lower() in {"host", "content-length", "connection", "transfer-encoding"} | configured:
                        continue
                    connection.putheader(key, value)
                for key, value in state.proxy_headers.items():
                    connection.putheader(key, value)
                if lengths:
                    connection.putheader("Content-Length", str(length))
                connection.endheaders()
                remaining = length
                while remaining:
                    chunk = self.rfile.read(min(_CHUNK_SIZE, remaining))
                    if not chunk:
                        raise ConnectionError("上傳提前結束。")
                    connection.send(chunk)
                    remaining -= len(chunk)

                response = connection.getresponse()
                self.send_response(response.status)
                response_length = response.getheader("Content-Length")
                for key, value in response.getheaders():
                    if key.lower() not in {"connection", "transfer-encoding", "content-length"}:
                        self.send_header(key, value)
                if response_length is not None:
                    self.send_header("Content-Length", response_length)
                else:
                    self.send_header("Connection", "close")
                    self.close_connection = True
                self.end_headers()
                sent_response = True
                if self.command != "HEAD":
                    while chunk := response.read(_CHUNK_SIZE):
                        self.wfile.write(chunk)
            except (OSError, http.client.HTTPException):
                self.close_connection = True
                if not sent_response:
                    self._json(502, {"code": "WORKER_INTERRUPTED", "message": "工作區備份傳輸中斷，請重試。"})
            finally:
                connection.close()

    return Handler


def serve_local_web(state: LocalWebState, *, host: str, port: int) -> LocalWebServer:
    """Create the SDK's local host with streaming backup routes."""
    if host != "127.0.0.1":
        raise LocalWebError("INVALID_INPUT", "local web host must bind 127.0.0.1")
    if not (state.dist / "index.html").is_file():
        raise LocalWebError("WORKER_START_FAILED", f"React dist missing: {state.dist}")
    return LocalWebServer((host, port), _stream_handler(), state)
