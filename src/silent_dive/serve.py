"""What the two local pages (web.py and record.py) share: one style, and a server that only this Mac can reach."""

import io
import json
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import av
import numpy as np

HERE = Path(__file__).parent
MAX_BYTES = 50_000_000


def decode(video: bytes):
    """RGB frames and their times. ValueError carries a message for the user."""
    try:
        with av.open(io.BytesIO(video)) as f:
            frames = [(x.time, x.to_ndarray(format="rgb24")) for x in f.decode(video=0)]
        t = np.array([x for x, _ in frames])
        return np.stack([x for _, x in frames]), t - t[0]
    except (av.error.FFmpegError, ValueError, IndexError):
        raise ValueError("The recording was empty. Hold the key a little longer.")


class LocalHandler(BaseHTTPRequestHandler):
    def reply(self, status: int, body: bytes, kind: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def reply_json(self, status: int, out: dict) -> None:
        self.reply(status, json.dumps(out).encode(), "application/json")

    def reply_page(self, name: str, data: dict) -> None:
        page = (HERE / name).read_text().replace("/*CSS*/", (HERE / "web.css").read_text())
        self.reply(200, page.replace("/*DATA*/null", json.dumps(data)).encode(), "text/html; charset=utf-8")

    def ours(self) -> bool:
        """Refuse other websites that try to reach this server through the user's browser."""
        hosts = {f"{h}:{self.server.server_port}" for h in ("localhost", "127.0.0.1")}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and (origin is None or origin.removeprefix("http://") in hosts)

    def body(self) -> bytes | None:
        """What the page sent, or None if it must be refused."""
        size = int(self.headers.get("Content-Length") or 0)
        if not self.ours() or not 0 <= size <= MAX_BYTES:
            self.close_connection = True
            return None
        return self.rfile.read(size)

    def log_message(self, *_):
        pass
