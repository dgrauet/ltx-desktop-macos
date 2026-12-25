"""Stand-in for huggingface.co: the real library downloads made-up files from this Mac.

Serves files over plain HTTP, or through the Xet protocol, so that the real ``hf_xet`` runs too.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SHA = "a" * 40
_XET_CHUNK = 65536


class FakeHub:
    """A Hub on a free port of this Mac.

    Args:
        repos: Repo ID -> file name -> size in bytes.
        xet: Serve the ``.safetensors`` files through Xet, as the real Hub does.
        port: Port to listen on, any free one by default.
    """

    def __init__(
        self, repos: dict[str, dict[str, int]], *, xet: bool = False, port: int = 0
    ) -> None:
        self.repos = repos
        self.xet = xet
        # Called before each block of a file with (name, bytes already sent). It can wait, or
        # raise ConnectionError to cut the connection.
        self.before_block: Callable[[str, int], None] = lambda name, sent: None
        self.block = 100_000
        self.ignore_range = False
        self.requests: list[str] = []
        self.release = threading.Event()  # for a before_block that waits
        hub = self

        class Handler(_Handler):
            fake = hub

        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def start(self) -> None:
        """Serve from a background thread."""
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def stop(self) -> None:
        """Stop listening."""
        self.server.shutdown()
        self.server.server_close()

    def digest(self, repo: str, name: str) -> str:
        """Hash that stands for the content of a file."""
        return hashlib.sha256(f"{repo}/{name}".encode()).hexdigest()

    def find(self, digest: str) -> tuple[str, int]:
        """Name and size of a file, from its digest."""
        return next(
            (name, size) for repo, files in self.repos.items() for name, size in files.items()
            if self.digest(repo, name) == digest
        )


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    fake: FakeHub

    def log_message(self, *args: object) -> None:
        self.fake.requests.append(f"{self.command} {self.path}")

    def _send(self, body: bytes, headers: dict[str, str] | None = None, code: int = 200) -> None:
        self.send_response(code)
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_file(self, name: str, size: int, headers: dict[str, str]) -> None:
        """Send zeros, block by block."""
        start = 0
        wanted = self.headers.get("Range")
        if wanted and not self.fake.ignore_range:
            start = int(wanted.removeprefix("bytes=").split("-")[0])
        self.send_response(206 if start else 200)
        for key, value in headers.items():
            self.send_header(key, value)
        if start:
            self.send_header("Content-Range", f"bytes {start}-{size - 1}/{size}")
        self.send_header("Content-Length", str(size - start))
        self.end_headers()
        if self.command == "HEAD":
            return
        self._drip(name, start, size, lambda a, b: bytes(b - a))

    def _drip(self, name: str, start: int, size: int, data: Callable[[int, int], bytes]) -> None:
        for at in range(start, size, self.fake.block):
            try:
                self.fake.before_block(name, at)
                self.wfile.write(data(at, min(at + self.fake.block, size)))
            except OSError:
                self.close_connection = True
                return

    def do_GET(self) -> None:
        path = self.path.split("?")[0]
        if "/xet-read-token" in path:
            return self._send(b"{}", {
                "X-Xet-Cas-Url": self.fake.url, "X-Xet-Access-Token": "fake",
                "X-Xet-Token-Expiration": str(int(time.time()) + 3600),
            })
        if path.startswith("/v1/reconstructions/"):
            return self._reconstruction(path.split("/")[-1])
        if path.startswith("/xorb/"):
            return self._xorb(path.split("/")[-1])
        for repo, files in self.fake.repos.items():
            if path.startswith(f"/api/models/{repo}"):
                return self._send(self._listing(repo, files, tree="/tree/" in path))
            if path.startswith(f"/{repo}/resolve/"):
                name = path.split("/")[-1]
                token = f"{self.fake.url}/api/models/{repo}/xet-read-token/{SHA}"
                headers = {"ETag": f'"{self.fake.digest(repo, name)}"', "X-Repo-Commit": SHA,
                           "Accept-Ranges": "bytes"}
                if self.fake.xet and name.endswith(".safetensors"):
                    headers["X-Xet-Hash"] = self.fake.digest(repo, name)
                    headers["Link"] = f'<{token}>; rel="xet-auth"'
                return self._send_file(name, files[name], headers)
        return self._send(b"{}", code=404)

    do_HEAD = do_GET  # noqa: N815

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self._send(b"{}")

    def _listing(self, repo: str, files: dict[str, int], *, tree: bool) -> bytes:
        if tree:
            return json.dumps([
                {"type": "file", "path": name, "size": size,
                 "oid": self.fake.digest(repo, name)[:40],
                 "lfs": {"oid": self.fake.digest(repo, name), "size": size, "pointerSize": 134}}
                | ({"xetHash": self.fake.digest(repo, name)} if self.fake.xet else {})
                for name, size in files.items()
            ]).encode()
        return json.dumps({
            "id": repo, "sha": SHA, "private": False, "tags": [], "downloads": 0, "likes": 0,
            "siblings": [{"rfilename": name} for name in files],
        }).encode()

    # Xet: a file is made of ranges of "xorbs", which hold chunks of at most 64 KB behind an 8-byte
    # header. Here each file has one xorb per 1.6 MB.
    _XORB_CHUNKS = 25

    def _xorbs(self, size: int) -> list[int]:
        full = self._XORB_CHUNKS * _XET_CHUNK
        return [min(full, size - at) for at in range(0, size, full)]

    def _reconstruction(self, digest: str) -> None:
        _, size = self.fake.find(digest)
        terms, urls = [], {}
        for i, length in enumerate(self._xorbs(size)):
            xorb = hashlib.sha256(f"{digest}{i}".encode()).hexdigest()
            chunks = {"start": 0, "end": -(-length // _XET_CHUNK)}
            terms.append({"hash": xorb, "unpacked_length": length, "range": chunks})
            urls[xorb] = [{
                "range": chunks, "url": f"{self.fake.url}/xorb/{digest}-{i}",
                "url_range": {"start": 0, "end": length + 8 * chunks["end"] - 1},
            }]
        self._send(json.dumps(
            {"offset_into_first_range": 0, "terms": terms, "fetch_info": urls}
        ).encode())

    def _xorb(self, ref: str) -> None:
        digest, index = ref.split("-")
        name, size = self.fake.find(digest)
        length = self._xorbs(size)[int(index)]
        body = b"".join(
            b"\0" + n.to_bytes(3, "little") + b"\0" + n.to_bytes(3, "little") + bytes(n)
            for n in (min(_XET_CHUNK, length - at) for at in range(0, length, _XET_CHUNK))
        )
        self.send_response(206)
        self.send_header("Content-Range", f"bytes 0-{len(body) - 1}/{len(body)}")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        before = int(index) * self._XORB_CHUNKS * _XET_CHUNK
        self._drip(name, before, before + len(body), lambda a, b: body[a - before:b - before])
