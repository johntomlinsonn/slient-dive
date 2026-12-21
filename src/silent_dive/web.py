"""Web demo: hold a key, mouth a phrase, read it on the page. Runs on this Mac only and saves nothing.

    uv run python -m silent_dive.web [--participant p1]     then open http://localhost:8766

The browser sends only what it filmed while the key was held, without sound, to this process.
"""

import argparse
import io
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import av
import numpy as np

from .clip import crop_mouth
from .import_samples import load, track_all
from .phrases import COMMANDS, DISTRACTORS
from .rank import load_ranker, score_commands

PAGE = Path(__file__).with_name("web.html")
MAX_BYTES = 50_000_000
# For the untuned model, a hint only: on 200 public clips of people speaking it doubted 5% of right answers and
# caught 64% of phrases that were not on the list. Tuning replaces it with a personal limit.
UNTUNED_THRESHOLD = -21.8


def read_video(ranker, video: bytes) -> dict:
    """What the lips said, and the closest commands. ValueError carries a message for the user."""
    start = time.perf_counter()
    try:
        frames, times = load(io.BytesIO(video))
    except (av.error.FFmpegError, ValueError, IndexError):
        raise ValueError("The recording was empty. Hold the key a little longer.")
    if len(times) < 2 or times[-1] < 0.5:
        raise ValueError("Too short. Hold the key for the whole phrase.")
    points = track_all(frames, times)
    if np.isfinite(points[:, 0, 0]).mean() < 0.5:
        raise ValueError("I could not see your face. Face the camera, in good light.")
    crops = crop_mouth(frames, times, points)
    ranked, free = score_commands(ranker.model, crops, ranker.commands)
    return {"text": ranker.model.read(crops), "top": [p for p, _ in ranked[:3]],
            "sure": ranked[0][1] - free >= ranker.threshold, "seconds": round(time.perf_counter() - start, 1)}


def make_server(ranker, port: int) -> ThreadingHTTPServer:
    lock = threading.Lock()  # one reading at a time: the model is shared

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status: int, body: bytes, kind: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def ours(self) -> bool:
            """Refuse other websites that try to reach this server through the user's browser."""
            hosts = {f"{h}:{self.server.server_port}" for h in ("localhost", "127.0.0.1")}
            origin = self.headers.get("Origin")
            return self.headers.get("Host") in hosts and (origin is None or origin.removeprefix("http://") in hosts)

        def do_GET(self):
            if not self.ours() or self.path != "/":
                return self.reply(404, b"not found", "text/plain")
            lists = json.dumps({"recorded": COMMANDS, "extra": DISTRACTORS})
            self.reply(200, PAGE.read_text().replace("/*COMMANDS*/null", lists).encode(), "text/html; charset=utf-8")

        def do_POST(self):
            size = int(self.headers.get("Content-Length") or 0)
            if not self.ours() or self.path != "/read" or not 0 < size <= MAX_BYTES:
                self.close_connection = True
                return self.reply(400, b'{"error": "Bad request."}', "application/json")
            video = self.rfile.read(size)
            try:
                with lock:
                    status, out = 200, read_video(ranker, video)
            except ValueError as e:
                status, out = 422, {"error": str(e)}
            self.reply(status, json.dumps(out).encode(), "application/json")

        def log_message(self, *_):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--participant", default="nobody", help="use this person's tuned model, if tune.py has made one")
    ap.add_argument("--port", type=int, default=8766)
    a = ap.parse_args()
    ranker = load_ranker(a.participant)
    ranker.model.to("cpu")  # free reading is fastest there
    if ranker.threshold == float("-inf"):
        ranker.threshold = UNTUNED_THRESHOLD
    print(f"Ready: http://localhost:{a.port}", flush=True)
    make_server(ranker, a.port).serve_forever()


if __name__ == "__main__":
    main()
