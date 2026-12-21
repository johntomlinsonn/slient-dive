"""Step 1 recorder: hold SPACE to record one phrase, aloud then mouthed.

    uv run python -m silent_dive.record --participant p1

The preview needs the camera open, but frames and sound are kept only while SPACE is held.
"""

import argparse
import random
import re
import sys
import time
from datetime import datetime

import numpy as np
import pygame

from . import RECORDINGS
from .clip import list_clips, save_clip
from .phrases import CLASSIFIER, FOLDS, IDLE_CLIPS, OFF_LIST

NAME = re.compile(r"[a-z0-9-]{1,20}")
SEED = 0
MARGIN_DB = 12.0
CLASSIFIER_TAKES = 5
SIZE = (1280, 720)
PERMISSION = "Allow it for your terminal in System Settings > Privacy & Security > {}, then restart the terminal."


def build_queue(kind: str = "all") -> list[tuple[str, str, str, int]]:
    """(kind, mode, phrase, take) in recording order. Same order on every run."""
    rng = random.Random(SEED)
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
        return "Too short. Hold SPACE for the whole phrase."
    if tracked < 0.9:
        return f"Face tracked in only {tracked:.0%} of frames. Face the camera, in good light."
    if not np.isfinite(audio_db):
        return "No sound arrived from the microphone."
    if mode == "mouthed" and not silent:
        return "Not silent. Mouth the words without any voice or whisper."
    if mode == "aloud" and silent:
        return "Heard nothing. Say it out loud."
    return None


class Mic:
    def __init__(self):
        import sounddevice as sd

        self.chunks = None
        try:
            self.rate = int(sd.query_devices(kind="input")["default_samplerate"])
            self.stream = sd.InputStream(samplerate=self.rate, channels=1, dtype="float32", callback=self._callback)
            self.stream.start()
        except Exception as e:
            sys.exit(f"Cannot open the microphone ({e}). " + PERMISSION.format("Microphone"))

    def _callback(self, data, *_):
        if self.chunks is not None:
            self.chunks.append(data[:, 0].copy())

    def start(self):
        self.chunks = []

    def stop(self) -> np.ndarray:
        chunks, self.chunks = self.chunks, None
        return np.concatenate(chunks) if chunks else np.zeros(0, np.float32)

    def close(self):
        self.stream.close()


def draw(screen, lines, rgb=None, points=None, recording=False):
    """Mirrored preview with lip points, and boxed text. lines: (text, size, color, x, y); x None centres."""
    screen.fill((0, 0, 0))
    if rgb is not None:
        surface = pygame.image.frombuffer(np.ascontiguousarray(rgb[:, ::-1]), rgb.shape[1::-1], "RGB")
        screen.blit(pygame.transform.scale(surface, SIZE), (0, 0))
    if points is not None and np.isfinite(points[0, 0]):
        from mediapipe.tasks.python import vision

        for c in vision.FaceLandmarksConnections.FACE_LANDMARKS_LIPS:
            x, y = points[c.start]
            pygame.draw.circle(screen, (0, 255, 0), (int((1 - x) * SIZE[0]), int(y * SIZE[1])), 2)
    for text, size, color, x, y in (line for line in lines if line[0]):
        image = pygame.font.Font(None, size).render(text, True, color)
        box = image.get_rect(topleft=(x or 0, y))
        if x is None:
            box.centerx = SIZE[0] // 2
        pygame.draw.rect(screen, (0, 0, 0), box.inflate(16, 8))
        screen.blit(image, box)
    if recording:  # a drawn dot and border: the default font has no bullet glyph
        pygame.draw.rect(screen, (255, 50, 50), screen.get_rect(), 10)
        pygame.draw.circle(screen, (255, 50, 50), (SIZE[0] // 2 - 140, 88), 18)
    pygame.display.flip()


def measure_noise(screen, mic, settle: float = 1.5, seconds: float = 1.0) -> float:
    for message, wait, record in (("Please be quiet...", settle, False), ("Measuring room noise. Stay quiet.", seconds, True)):
        draw(screen, [(message, 64, (255, 255, 255), None, 320)])
        if record:
            mic.start()
        end = time.monotonic() + wait
        while time.monotonic() < end:
            if any(e.type == pygame.QUIT for e in pygame.event.get()):
                sys.exit("Quit.")
            time.sleep(0.01)
    audio = mic.stop()
    # macOS hands a blocked app pure zeros, which would pass every take as silent.
    if not audio.any():
        sys.exit("The microphone gives no signal. " + PERMISSION.format("Microphone"))
    return loudness(audio, mic.rate, 50)  # median, so one cough does not raise the floor


def run(screen, camera, mic, tracker, queue, noise_db: float, meta: dict, root=RECORDINGS) -> int:
    """The capture loop. Returns how many items are still unrecorded."""
    i, saved, skipped, failures = 0, [], 0, 0  # saved: (index, clip) of the last take, for R
    take = None  # (frames, times, points) only while SPACE is held
    had_face, message = False, ""
    white, red, green, yellow = (255, 255, 255), (255, 50, 50), (60, 255, 60), (255, 220, 0)
    while True:
        ok, bgr = camera.read()
        now = time.monotonic()
        if not ok:
            failures += 1
            if failures > 30:
                mic.stop()
                sys.exit("The camera stopped giving frames. " + PERMISSION.format("Camera"))
            time.sleep(0.03)
            continue
        failures = 0
        rgb = np.ascontiguousarray(bgr[:, :, ::-1])
        points = tracker(rgb, now)
        face = bool(np.isfinite(points[0, 0]))
        had_face |= face
        if take:
            for store, value in zip(take, (rgb, now, points)):
                store.append(value)

        for e in pygame.event.get():
            key = e.key if e.type in (pygame.KEYDOWN, pygame.KEYUP) else None
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and key in (pygame.K_q, pygame.K_ESCAPE)):
                mic.stop()
                return len(queue) - i + skipped
            if take and e.type == pygame.WINDOWFOCUSLOST:  # the key release would never arrive
                take, message = None, "Window lost focus, take thrown away."
                mic.stop()
            elif e.type == pygame.KEYDOWN and take is None:
                if key == pygame.K_SPACE and i < len(queue):
                    take, message = ([], [], []), ""
                    mic.start()
                elif key == pygame.K_s and i < len(queue):
                    i, skipped, message = i + 1, skipped + 1, "Skipped."
                elif key == pygame.K_r and saved:
                    i, clip = saved.pop()
                    clip.delete()
                    message = "Previous take deleted. Record it again."
            elif e.type == pygame.KEYUP and key == pygame.K_SPACE and take:
                frames, times, pts = take
                take, audio = None, mic.stop()
                kind, mode, phrase, number = queue[i]
                times = np.array(times) - times[0] if times else np.zeros(0)
                tracked = float(np.mean([np.isfinite(p[0, 0]) for p in pts])) if pts else 0.0
                audio_db = loudness(audio, mic.rate)
                why = check(mode, float(times[-1]) if len(times) else 0.0, tracked, audio_db, noise_db)
                if why:
                    message = f"NOT SAVED. {why}"
                    continue
                draw(screen, [("Saving...", 64, white, None, 320)])
                clip = save_clip(frames, times, pts, {
                    **meta, "phrase": phrase, "mode": mode, "kind": kind, "take": number,
                    "created": datetime.now().astimezone().isoformat(timespec="seconds"),
                    "tracked": round(tracked, 3), "audio_db": round(audio_db, 1), "noise_db": round(noise_db, 1),
                    "silent": bool(audio_db < noise_db + MARGIN_DB),
                }, audio, mic.rate, root)
                saved = [(i, clip)]
                i, message = i + 1, "Saved."

        lines = [("CAMERA ON", 36, yellow, 20, 20)]
        status, color = ("TRACKING", green) if face else ("LOST", red) if had_face else ("NO FACE", red)
        lines.append((status, 36, color, 1100, 20))
        if take:
            lines.append((f"REC  {now - take[1][0] if take[1] else 0:.1f} s", 56, red, None, 70))
        if i < len(queue):
            kind, mode, phrase, number = queue[i]
            how = {"aloud": "SAY IT ALOUD", "mouthed": "MOUTH IT SILENTLY", "idle": "DO NOTHING"}[mode]
            lines.append((how, 72, {"aloud": yellow, "mouthed": green, "idle": white}[mode], None, 500))
            lines.append((phrase or "Hold the key, do nothing, 3 seconds", 88 if phrase else 56, white, None, 570))
            count = f"{i + 1} / {len(queue)}" + (f"   take {number}" if kind == "classifier" else "")
            lines.append((count, 32, white, None, 20))
        else:
            lines.append(("All done. Press Q to quit.", 72, green, None, 540))
        lines.append((message, 36, white, None, 645))
        lines.append(("Hold SPACE: record    R: redo previous    S: skip    Q: quit", 28, white, None, 685))
        draw(screen, lines, rgb, points, recording=take is not None)


def main(argv=None):
    def name(value):
        if not NAME.fullmatch(value):
            raise argparse.ArgumentTypeError("use 1-20 of a-z, 0-9 and '-' (a pseudonym, never a real name)")
        return value

    p = argparse.ArgumentParser(description="Record the Step 1 phrases.")
    p.add_argument("--participant", required=True, type=name)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--kind", choices=("command", "offlist", "idle", "classifier", "all"), default="all")
    p.add_argument("--session", type=name, default=datetime.now().strftime("%Y%m%d-%H%M"), help="reuse one to resume it")
    a = p.parse_args(argv)

    queue = pending(build_queue(a.kind), list_clips(participant=a.participant), a.session)
    if not queue:
        print("Nothing left to record. A second classifier sitting needs a new --session.")
        return

    import cv2

    from .track import Tracker

    camera = cv2.VideoCapture(a.camera)
    mic = None
    try:
        for prop, value in ((cv2.CAP_PROP_FRAME_WIDTH, SIZE[0]), (cv2.CAP_PROP_FRAME_HEIGHT, SIZE[1]), (cv2.CAP_PROP_FPS, 30)):
            camera.set(prop, value)
        for _ in range(30):
            ok, frame = camera.read()
            if ok:
                break
            time.sleep(0.1)
        else:
            sys.exit(f"Cannot open camera {a.camera}. " + PERMISSION.format("Camera"))
        mic = Mic()
        pygame.init()
        screen = pygame.display.set_mode(SIZE)
        pygame.display.set_caption("Silent Dive recorder - camera on")
        with Tracker() as tracker:
            noise_db = measure_noise(screen, mic)
            left = run(screen, camera, mic, tracker, queue, noise_db, {
                "participant": a.participant, "session": a.session,
                "camera": {"index": a.camera, "width": frame.shape[1], "height": frame.shape[0],
                           "fps": camera.get(cv2.CAP_PROP_FPS) or 30},
            })
        print(f"{left} left. Resume with: --participant {a.participant} --session {a.session} --kind {a.kind}")
    finally:
        camera.release()
        if mic:
            mic.close()
        pygame.quit()


if __name__ == "__main__":
    main()
