"""Web demo: hold a key, mouth a phrase, read it on the page. Runs on this Mac only and saves nothing.

    uv run python -m silent_dive.web [--participant p1]     then open http://localhost:8766

The browser sends only what it filmed while the key was held, without sound, to this process.
"""

import argparse
import threading
import time
from http.server import ThreadingHTTPServer

import numpy as np

from .clip import crop_mouth
from .import_samples import track_all
from .phrases import COMMANDS, DISTRACTORS
from .rank import load_ranker, score_commands
from .serve import LocalHandler, decode

# For the untuned model, a hint only: on 200 public clips of people speaking it doubted 5% of right answers and
# caught 64% of phrases that were not on the list. Tuning replaces it with a personal limit.
UNTUNED_THRESHOLD = -21.8


def read_video(ranker, video: bytes) -> dict:
    """What the lips said, and the closest commands. ValueError carries a message for the user."""
    start = time.perf_counter()
    frames, times = decode(video)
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

    class Handler(LocalHandler):
        def do_GET(self):
            if not self.ours() or self.path != "/":
                return self.reply(404, b"not found", "text/plain")
            self.reply_page("web.html", {"recorded": COMMANDS, "extra": DISTRACTORS})

        def do_POST(self):
            video = self.body()
            if self.path != "/read" or not video:
                return self.reply_json(400, {"error": "Bad request."})
            try:
                with lock:
                    status, out = 200, read_video(ranker, video)
            except ValueError as e:
                status, out = 422, {"error": str(e)}
            self.reply_json(status, out)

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
