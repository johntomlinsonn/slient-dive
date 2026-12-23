"""Web demo: hold a key, mouth a phrase, read it on the page. Runs on this Mac only and saves nothing.

    uv run python -m silent_dive.web [--participant p1]     then open http://localhost:8766

With a participant that tune.py has tuned, two models read together (pair.py). Without, the untuned main model.

The browser sends only what it filmed while the key was held, without sound, to this process.
"""

import argparse
import threading
import time
from difflib import SequenceMatcher
from http.server import ThreadingHTTPServer

import numpy as np

from . import RUNS
from .clip import crop_mouth
from .pair import rank_together, read_together, start_helper
from .phrases import COMMANDS, DISTRACTORS
from .rank import in_use, load_ranker, score_commands
from .serve import LocalHandler, decode
from .track import track_all

# For the untuned model, a hint only: on 200 public clips of people speaking it doubted 5% of right answers and
# caught 64% of phrases that were not on the list. Tuning replaces it with a personal limit.
UNTUNED_THRESHOLD = -21.8
# Set on p1's 50 mouthed takes, each read by a model that never saw its phrase: 3 wrong commands trusted instead of 7,
# 37 right ones instead of 39, and 9 instead of 21 when the phrase was not on the list.
LIKE = 0.6


def read_video(ranker, video: bytes, helper=None) -> dict:
    """What the lips said, and the closest commands. ValueError carries a message for the user."""
    start = time.perf_counter()
    out = read_frames(ranker, *decode(video), helper)
    return {**out, "seconds": round(time.perf_counter() - start, 1)}


def mouth(frames, times, points=None) -> np.ndarray:
    """The mouth crops to read. times are in seconds, from 0. points: the face points, if already tracked."""
    if len(times) < 2 or times[-1] < 0.5:
        raise ValueError("Too short. Hold the key for the whole phrase.")
    points = track_all(frames, times) if points is None else points
    if np.isfinite(points[:, 0, 0]).mean() < 0.5:
        raise ValueError("I could not see your face. Face the camera, in good light.")
    return crop_mouth(frames, times, points)


def closest(ranker, crops, helper=None, commands=None, meaning=lambda c: c) -> tuple[list[str], bool]:
    """(commands best first, one for each meaning; whether the first is sure). commands: ranker.commands if not given."""
    commands = commands or ranker.commands
    ranked, free = (rank_together(ranker, helper, crops, commands) if helper
                    else score_commands(ranker.model, crops, commands))
    if free == float("inf"):  # the full search would make something up, such as "thanks for watching"
        raise ValueError("I saw no words. Hold the key and mouth the phrase.")
    # "Sure" stays with the main model: its limit was set on held-out takes, and the helper made that no better.
    # It speaks for that model's first command only, so the two must agree on it.
    best, score = max(ranked, key=lambda x: x[1])
    sure = meaning(best) == meaning(ranked[0][0]) and score - free >= ranker.threshold
    # A short command such as "go back" can score well on any long mumble, but its letters are not in the rough reading.
    if sure:
        rough = ranker.model.greedy(ranker.model.encoded(crops))
        sure = SequenceMatcher(None, rough, best).ratio() >= LIKE
    first = {}
    for command, _ in ranked:
        first.setdefault(meaning(command), command)
    return list(first.values()), sure


def readings(ranker, crops, helper=None) -> list[str]:
    """Free text, best first. This takes most of the reading time."""
    return read_together(ranker, helper, crops) if helper else [ranker.model.read(crops)]


def read_frames(ranker, frames, times, helper=None) -> dict:
    """read_video for frames already decoded."""
    start = time.perf_counter()
    crops = mouth(frames, times)
    commands, sure = closest(ranker, crops, helper)
    return {"text": next(iter(readings(ranker, crops, helper)), ""), "top": commands[:3], "sure": sure,
            "seconds": round(time.perf_counter() - start, 1)}


def load_reader(participant: str):
    """(ranker, helper or None), loaded and warmed up."""
    ranker = load_ranker(participant)
    ranker.model.to("cpu")  # free reading is fastest there
    if ranker.threshold == float("-inf"):
        ranker.threshold = UNTUNED_THRESHOLD
    weights, helper = RUNS / f"tuned-{participant}-helper.pth", None
    if weights.exists():
        helper = start_helper(weights)
        blank = np.zeros((50, 96, 96), np.uint8)  # load it now, not on the first phrase
        rank_together(ranker, helper, blank, ranker.commands)
        read_together(ranker, helper, blank)
    return ranker, helper


def make_server(ranker, port: int, helper=None) -> ThreadingHTTPServer:
    lock = threading.Lock()  # one reading at a time: the model is shared

    class Handler(LocalHandler):
        def do_GET(self):
            if not self.ours() or self.path != "/":
                return self.reply(404, b"not found", "text/plain")
            self.reply_page("web.html", {"recorded": COMMANDS, "extra": DISTRACTORS, "tuned": helper is not None})

        def do_POST(self):
            video = self.body()
            if self.path != "/read" or not video:
                return self.reply_json(400, {"error": "Bad request."})
            try:
                with lock:
                    status, out = 200, read_video(ranker, video, helper)
            except ValueError as e:
                status, out = 422, {"error": str(e)}
            self.reply_json(status, out)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--participant", default="nobody", help="use this person's tuned model, if tune.py has made one")
    ap.add_argument("--port", type=int, default=8766)
    a = ap.parse_args()
    ranker, helper = load_reader(in_use(a.participant))
    print(f"Reading with {'two tuned models' if helper else 'one model'}. Ready: http://localhost:{a.port}", flush=True)
    make_server(ranker, a.port, helper).serve_forever()


if __name__ == "__main__":
    main()
