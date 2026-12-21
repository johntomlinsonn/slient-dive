"""End-to-end demo in dry run: hold SPACE, mouth a command, pick from the top 3.

    uv run python -m silent_dive.demo --participant p1 [--fake]
"""

import argparse
import json
import re
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import pygame

from . import RECORDINGS, RUNS, phrases
from .clip import save_clip
from .freefall import Brain, describe
from .ranker import NOT_SURE, FakeRanker

ATTEMPTS = 20
SIZE = (960, 720)
PICK = {pygame.K_1: 0, pygame.K_2: 1, pygame.K_3: 2, pygame.K_x: None}


def draw(screen, font, lines, frame=None, camera_on=False):
    screen.fill((20, 20, 20))
    if frame is not None:
        mirrored = np.ascontiguousarray(frame[:, ::-1])  # preview only; the saved clip is not mirrored
        surface = pygame.image.frombuffer(mirrored.tobytes(), (mirrored.shape[1], mirrored.shape[0]), "RGB")
        k = min(SIZE[0] / surface.get_width(), SIZE[1] / surface.get_height())
        surface = pygame.transform.smoothscale_by(surface, k)
        screen.blit(surface, surface.get_rect(center=(SIZE[0] // 2, SIZE[1] // 2)))
    label = "CAMERA ON" if camera_on else "camera off"
    for i, text in enumerate([label, *lines]):
        color = (255, 60, 60) if camera_on and i == 0 else (255, 255, 255)
        screen.blit(font.render(text, True, color, (0, 0, 0)), (16, 16 + 36 * i))
    pygame.display.flip()


def run(participant, ranker, brain, tracker, open_camera, events=pygame.event.get,
        recordings=RECORDINGS, runs=RUNS, attempts=ATTEMPTS) -> list[dict]:
    """The window loop. Returns the logged attempts."""
    instant = [p for p in phrases.CLASSIFIER if brain.plan(p) is not None]
    if not instant:
        raise RuntimeError("Freefall runs none of the phrases instantly")
    session = time.strftime("demo-%Y%m%d-%H%M%S")
    log = Path(runs) / f"demo-{participant}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    done, camera, pending, status = [], None, None, ""
    frames, times, points, go, pressed = [], [], [], None, 0.0

    def finish(chosen, planned):
        pending.update(chosen=chosen, planned=planned)
        with log.open("a") as f:
            f.write(json.dumps(pending) + "\n")
        done.append(pending)

    pygame.init()
    try:
        screen = pygame.display.set_mode(SIZE)
        pygame.display.set_caption("Silent Dive demo (dry run)")
        font = pygame.font.Font(None, 36)
        clock = pygame.time.Clock()
        while True:
            intended = instant[len(done) % len(instant)]
            for e in events():
                if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                    return done
                key_down = e.type == pygame.KEYDOWN
                if key_down and e.key == pygame.K_SPACE and not camera and not pending and len(done) < attempts:
                    pressed, go, frames, times, points, status = time.monotonic(), None, [], [], [], ""
                    draw(screen, font, [f"Command: {intended}", "Opening camera, wait for GO"], camera_on=True)
                    camera = open_camera()
                elif e.type == pygame.KEYUP and e.key == pygame.K_SPACE and camera:
                    released = time.monotonic()
                    camera.release()
                    camera = None
                    if go is None:
                        status = "No face seen before release. Try again."
                        continue
                    draw(screen, font, ["Ranking..."])
                    meta = {"participant": participant, "session": session, "phrase": intended, "mode": "mouthed",
                            "kind": "demo", "take": len(done) + 1, "camera": 0}
                    try:
                        clip = save_clip(frames, times, points, meta, root=recordings)
                        result = ranker.rank(clip)
                    except ValueError as err:  # too short to crop, for example
                        status = f"Try again: {err}"
                        continue
                    top3 = [] if result == NOT_SURE else [[p, float(s)] for p, s in result[:3]]
                    pending = {
                        "intended": intended, "top3": top3,
                        "correct_first": bool(top3) and top3[0][0] == intended,
                        "correct_top3": any(p == intended for p, _ in top3),
                        "seconds": time.monotonic() - released, "camera_open_s": go - pressed, "clip": clip.id,
                    }
                elif key_down and e.key in PICK and pending:
                    i = PICK[e.key]
                    if i is not None and i >= len(pending["top3"]):
                        continue
                    chosen = None if i is None else pending["top3"][i][0]
                    try:
                        planned = None if chosen is None else describe(brain.plan(chosen))
                    except (OSError, RuntimeError) as err:  # keep the attempt even if the brain fails
                        planned = f"error: {err}"
                    finish(chosen, planned)
                    pending = None
                    status = f"Planned (dry run): {planned}" if chosen else "Nothing sent."

            frame = None
            if camera:
                ok, bgr = camera.read()
                if ok:
                    frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    t = time.monotonic()
                    p = tracker(frame, t)
                    if go is None and np.isfinite(p).all():
                        go = t
                        print(f"camera opening delay: {go - pressed:.2f} s")
                    if go is not None:
                        frames.append(frame)
                        times.append(t)
                        points.append(p)
                head = "GO - mouth it, then release" if go else "Wait for GO"
                text = [f"Command: {intended}", head]
            elif pending:
                text = [f"Command: {pending['intended']}"]
                text += [f"{i}. {p}  ({s:.2f})" for i, (p, s) in enumerate(pending["top3"], 1)] or [NOT_SURE]
                text += ["1/2/3 pick, X none of these"]
            elif len(done) < attempts:
                text = [f"Attempt {len(done) + 1}/{attempts}: {intended}",
                        "Hold SPACE, mouth it after GO, release. Esc quits.", status]
            else:
                text = ["All attempts done. Esc quits.", status]
            draw(screen, font, text, frame, camera_on=camera is not None)
            clock.tick(60)
    finally:
        if camera:
            camera.release()
        if pending:  # quit before picking: the attempt still counts
            finish(None, None)
        pygame.quit()


def summary(done: list[dict]) -> str:
    if not done:
        return "attempts: 0"
    return (f"attempts: {len(done)}, first choice right: {sum(a['correct_first'] for a in done)}, "
            f"top-3 right: {sum(a['correct_top3'] for a in done)}, "
            f"median seconds: {statistics.median(a['seconds'] for a in done):.2f}")


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--participant", required=True)
    args.add_argument("--fake", action="store_true", help="use the stand-in ranker")
    args = args.parse_args()
    if not re.fullmatch(r"[\w-]+", args.participant):  # it names folders and files
        raise SystemExit("participant: letters, digits, - and _ only")
    if args.fake:
        ranker = FakeRanker()
    else:
        from silent_dive.rank import load_ranker

        ranker = load_ranker(args.participant)
    from .track import Tracker

    with Brain() as brain, Tracker() as tracker:
        print(summary(run(args.participant, ranker, brain, tracker, lambda: cv2.VideoCapture(0))))


if __name__ == "__main__":
    main()
