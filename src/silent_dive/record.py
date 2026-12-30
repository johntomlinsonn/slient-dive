"""Step 1 recorder, a web page: hold Space to record one phrase, aloud then mouthed. Then tune to those takes.

    uv run python -m silent_dive.record --participant p1     then open http://localhost:8767

The browser films and listens only while Space is held, and sends that to this process, which checks and saves it.
Small preview pictures also go to this process, to show whether the face is tracked. They are not saved.
"""

import argparse
import io
import random
import subprocess
import sys
import threading
import time
from datetime import datetime
from http.server import ThreadingHTTPServer

import av
import numpy as np

from . import RECORDINGS, RUNS
from .clip import NAME, list_clips, save_clip
from .onboard import UNIVERSAL_ONBOARDING_20
from .phrases import CLASSIFIER, FOLDS, IDLE_CLIPS, OFF_LIST
from .requests import REQUESTS
from .serve import LocalHandler, decode
from .track import track_all
from .train_requests import TRAIN_REQUESTS

SEED = 0
MARGIN_DB = 12.0
CLASSIFIER_TAKES = 5
RATE = 48000
PHRASES = {"request": REQUESTS, "trainreq": TRAIN_REQUESTS}  # longer requests, to test on and to tune on: never part of "all"
PARTS = {"request": 2, "trainreq": 3}  # sittings of 50
ACTIONS = ("noise", "take", "skip", "redo", "tune")


def build_queue(kind: str = "all", part: int | None = None) -> list[tuple[str, str, str, int]]:
    """(kind, mode, phrase, take) in recording order. Same order on every run. part: that sitting of the requests."""
    if kind == "onboard":
        return [("onboard", "mouthed", p, 1) for p in UNIVERSAL_ONBOARDING_20]
    rng = random.Random(SEED)
    if kind in PHRASES:
        queue = [(kind, "mouthed", p, 1) for p in rng.sample(PHRASES[kind], len(PHRASES[kind]))]
        size = -(-len(queue) // PARTS[kind])
        return queue[(part - 1) * size : part * size] if part else queue
    queue = []
    # One phrase from each fold in turn, so look-alikes (same fold) are never next to each other.
    folds = [rng.sample(f, len(f)) for f in FOLDS]
    for phrase in (p for row in zip(*folds) for p in row):
        queue += [("command", "aloud", phrase, 1), ("command", "mouthed", phrase, 1)]
    queue += [("offlist", "mouthed", p, 1) for p in rng.sample(OFF_LIST, len(OFF_LIST))]
    queue += [("idle", "idle", "", i + 1) for i in range(IDLE_CLIPS)]
    for take in range(1, CLASSIFIER_TAKES + 1):
        queue += [("classifier", "mouthed", p, take) for p in rng.sample(CLASSIFIER, len(CLASSIFIER))]
    return [q for q in queue if kind in ("all", q[0])]


def pending(queue, clips, session: str) -> list:
    """Drop what this participant already saved. Classifier takes count within one session only."""
    done = {(m["kind"], m["mode"], m["phrase"], m["take"]) for m in (c.meta for c in clips)
            if m["kind"] != "classifier" or m["session"] == session}
    return [q for q in queue if q not in done]


def loudness(audio: np.ndarray, rate: int, percentile: float = 95) -> float:
    """Percentile of the 20 ms RMS levels, in dB."""
    n = rate // 50
    if len(audio) < n:
        return -np.inf
    frames = np.asarray(audio[: len(audio) // n * n], np.float64).reshape(-1, n)
    rms = np.sqrt((frames**2).mean(1))
    return float(20 * np.log10(max(np.percentile(rms, percentile), 1e-10)))


def check(mode: str, duration: float, tracked: float, audio_db: float, noise_db: float) -> str | None:
    """Why a take must be repeated, or None to keep it."""
    silent = audio_db < noise_db + MARGIN_DB
    if duration < 0.5:
        return "Too short. Hold Space for the whole phrase."
    if tracked < 0.9:
        return f"Face tracked in only {tracked:.0%} of frames. Face the camera, in good light."
    if not np.isfinite(audio_db):
        return "No sound arrived from the microphone."
    if mode == "mouthed" and not silent:
        return "Not silent. Mouth the words without any voice or whisper."
    if mode == "aloud" and silent:
        return "Heard nothing. Say it out loud."
    return None


def sound(media: bytes) -> np.ndarray:
    """Mono sound at RATE, empty if there is none."""
    mono, chunks = av.AudioResampler(format="flt", layout="mono", rate=RATE), []
    try:
        with av.open(io.BytesIO(media)) as f:
            for x in f.decode(audio=0) if f.streams.audio else ():
                chunks += [y.to_ndarray()[0] for y in mono.resample(x)]
    except av.error.FFmpegError:
        raise ValueError("The recording was empty. Hold the key a little longer.")
    return np.concatenate(chunks) if chunks else np.zeros(0, np.float32)


class Recorder:
    """One sitting. The page shows whatever state() says, and every action answers with the new state."""

    no_tuning = False  # request sittings: tuning would replace the models the baseline measures

    def __init__(self, queue, participant: str, session: str, root=RECORDINGS):
        self.queue, self.participant, self.session, self.root = queue, participant, session, root
        self.at, self.done, self.last = 0, set(), None  # last: (index, clip) of the last take, for redo
        self.noise_db = self.tuning = None
        self.log = RUNS / f"tune-{participant}.log"

    @property
    def is_tuning(self) -> bool:
        return self.tuning is not None and self.tuning.poll() is None

    def state(self, message: str = "") -> dict:
        kind, mode, phrase, take = self.queue[self.at] if self.at < len(self.queue) else (None,) * 4
        return {
            "at": self.at, "total": len(self.queue), "left": len(self.queue) - len(self.done), "kind": kind, "mode": mode,
            "phrase": phrase, "take": take, "redo": self.last is not None, "ready": self.noise_db is not None,
            "can_tune": not self.no_tuning,
            "message": message, "tuning": self.is_tuning, "tuned": self.tuning is not None and self.tuning.poll() == 0,
            "log": self.log.read_text(errors="replace")[-3000:] if self.tuning else "",
        }

    def act(self, action: str, at: int, body: bytes = b"") -> dict:
        """at: the item the page was showing, so a late or doubled request never lands on another phrase."""
        try:
            if action != "noise" and self.is_tuning:
                raise ValueError("Tuning is running. Wait until it ends.")
            if at != self.at:
                raise ValueError("The page was out of date. Look at the phrase and try again.")
            return self.state(getattr(self, action)(body))
        except ValueError as e:
            return self.state(str(e))

    def noise(self, body: bytes) -> str:
        self.noise_db = None
        audio = sound(body)
        # macOS hands a blocked app pure zeros, which would pass every take as silent. Compression can leave a trace.
        if np.abs(audio).max(initial=0) < 1e-6:
            raise ValueError("The microphone gives no signal. Allow it for your browser in System Settings > "
                             "Privacy & Security > Microphone, then restart the browser.")
        self.noise_db = loudness(audio, RATE, 50)  # median, so one cough does not raise the floor
        return "Ready. Hold Space, do what it says, then let go."

    def take(self, body: bytes) -> str:
        if self.at >= len(self.queue) or self.noise_db is None:
            raise ValueError("Turn the camera on first.")
        frames, times = decode(body)
        points, audio = track_all(frames, times), sound(body)
        tracked, audio_db = float(np.isfinite(points[:, 0, 0]).mean()), loudness(audio, RATE)
        kind, mode, phrase, number = self.queue[self.at]
        if why := check(mode, float(times[-1]), tracked, audio_db, self.noise_db):
            raise ValueError(f"Not saved. {why}")
        clip = save_clip(frames, times, points, {
            "participant": self.participant, "session": self.session,
            "camera": {"source": "browser", "width": frames.shape[2], "height": frames.shape[1],
                       "fps": round((len(times) - 1) / float(times[-1]), 1)},
            "phrase": phrase, "mode": mode, "kind": kind, "take": number,
            "created": datetime.now().astimezone().isoformat(timespec="seconds"),
            "tracked": round(tracked, 3), "audio_db": round(audio_db, 1), "noise_db": round(self.noise_db, 1),
            "silent": bool(audio_db < self.noise_db + MARGIN_DB),
        }, audio, RATE, self.root)
        self.last = self.at, clip
        self.done.add(self.at)
        self.at += 1
        return "Saved."

    def skip(self, _) -> str:
        self.at = min(self.at + 1, len(self.queue))
        return "Skipped."

    def redo(self, _) -> str:
        if not self.last:
            raise ValueError("There is no take to redo.")
        (self.at, clip), self.last = self.last, None
        clip.delete()
        self.done.remove(self.at)
        return "Previous take deleted. Record it again."

    def tune(self, _) -> str:
        if self.no_tuning:
            raise ValueError("Tuning is off in a request sitting: it would replace the models the baseline measures.")
        self.log.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-u", "-m", "silent_dive.tune", "--participant", self.participant, "--root", str(self.root)]
        if self.queue and all(q[0] == "onboard" for q in self.queue):
            cmd.append("--fast")
        with self.log.open("w") as out:
            self.tuning = subprocess.Popen(cmd, stdout=out, stderr=out)
        return "Tuning started."


def make_server(recorder: Recorder, tracker, port: int) -> ThreadingHTTPServer:
    from mediapipe.tasks.python import vision

    lips = sorted({c.start for c in vision.FaceLandmarksConnections.FACE_LANDMARKS_LIPS})
    lock, tracking = threading.Lock(), threading.Lock()  # apart, so the preview keeps moving while a take is saved

    class Handler(LocalHandler):
        def do_GET(self):
            if self.ours() and self.path == "/":
                return self.reply_page("record.html", {"participant": recorder.participant})
            if self.ours() and self.path == "/state":
                with lock:
                    return self.reply_json(200, recorder.state())
            self.reply(404, b"not found", "text/plain")

        def do_POST(self):
            body, (action, _, at) = self.body(), self.path[1:].partition("?")
            if body is not None and action == "track":
                try:
                    with tracking:
                        points = tracker(decode(body)[0][0], time.monotonic())[lips]
                except ValueError:
                    return self.reply_json(400, {"message": "Bad picture."})
                return self.reply_json(200, {"lips": points.tolist() if np.isfinite(points).all() else []})
            if body is None or action not in ACTIONS or not at.isdecimal():
                return self.reply_json(400, {"message": "Bad request."})
            with lock:
                out = recorder.act(action, int(at), body)
            self.reply_json(200, out)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main(argv=None):
    def name(value):
        if not NAME.fullmatch(value):
            raise argparse.ArgumentTypeError("use 1-20 of a-z, 0-9 and '-' (a pseudonym, never a real name)")
        return value

    p = argparse.ArgumentParser(description="Record the Step 1 phrases in the browser, then tune to them.")
    p.add_argument("--participant", required=True, type=name)
    p.add_argument("--kind", choices=("command", "offlist", "idle", "classifier", "request", "trainreq", "onboard", "all"), default="all",
                   help="all leaves out onboard and the longer requests: request (the test set) and trainreq (to tune on)")
    p.add_argument("--part", type=int, choices=(1, 2, 3), help="one sitting of 50: 1 or 2 with --kind request, 1 to 3 with --kind trainreq")
    p.add_argument("--session", type=name, default=datetime.now().strftime("%Y%m%d-%H%M"), help="reuse one to resume it")
    p.add_argument("--port", type=int, default=8767)
    a = p.parse_args(argv)
    if a.part and a.part > PARTS.get(a.kind, 0):
        p.error("--part goes with --kind request (1 or 2) or --kind trainreq (1 to 3)")

    from .track import Tracker

    recorder = Recorder(pending(build_queue(a.kind, a.part), list_clips(participant=a.participant), a.session), a.participant, a.session)
    recorder.no_tuning = a.kind in PARTS
    with Tracker() as tracker:
        server = make_server(recorder, tracker, a.port)
        print(f"Ready: http://localhost:{a.port}   (Ctrl-C stops it)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            left = recorder.state()["left"]
            print(f"\n{left} left. Resume with: --participant {a.participant} --session {a.session} --kind {a.kind}"
                  + (f" --part {a.part}" if a.part else ""))


if __name__ == "__main__":
    main()
