"""List, replay and delete saved clips.

    uv run python -m silent_dive.browse [--participant p1] [--session s] [--mode mouthed]
    uv run python -m silent_dive.browse play <id>
    uv run python -m silent_dive.browse delete <id>
    uv run python -m silent_dive.browse delete-session <participant> <session>
"""

import argparse
import shutil
import sys
import time
import wave
from pathlib import Path

import numpy as np

from . import RECORDINGS
from .clip import Clip, list_clips
from .record import NAME


def table(clips: list[Clip]) -> str:
    rows = [("#", "id", "participant", "session", "kind", "mode", "tracked", "silent", "phrase")]
    for n, c in enumerate(clips, 1):
        m = c.meta
        tracked = m["tracked"] if "tracked" in m else c.tracked
        silent = {True: "yes", False: "no"}.get(m.get("silent"), "-")
        rows.append((str(n), c.id, m["participant"], m["session"], m["kind"], m["mode"], f"{tracked:.0%}", silent, m["phrase"]))
    widths = [max(map(len, col)) for col in zip(*rows)]
    return "\n".join("  ".join(v.ljust(w) for v, w in zip(r, widths)).rstrip() for r in rows)


def find(clip_id: str, root: Path) -> Clip:
    for c in list_clips(root):
        if c.id == clip_id:
            return c
    sys.exit(f"No clip with id {clip_id}.")


def play(clip: Clip) -> None:
    """Picture and sound at the recorded timing. Q, Escape or closing the window stops."""
    import pygame
    import sounddevice as sd

    frames, times = clip.frames(), clip.times
    pygame.init()
    screen = pygame.display.set_mode(frames.shape[2:0:-1])
    pygame.display.set_caption(f"{clip.meta['mode']}: {clip.meta['phrase']}")
    wav = clip.path / "audio.wav"
    if wav.exists():
        with wave.open(str(wav), "rb") as f:
            sd.play(np.frombuffer(f.readframes(f.getnframes()), "<i2"), f.getframerate())
    start = time.monotonic()
    try:
        for frame, t in zip(frames, times):
            while time.monotonic() - start < t - times[0]:
                time.sleep(0.002)
            if any(e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key in (pygame.K_q, pygame.K_ESCAPE))
                   for e in pygame.event.get()):
                sd.stop()
                return
            screen.blit(pygame.image.frombuffer(np.ascontiguousarray(frame), frame.shape[1::-1], "RGB"), (0, 0))
            pygame.display.flip()
        if wav.exists():
            sd.wait()
    finally:
        pygame.quit()


def confirm(what: str) -> bool:
    return input(f"Delete {what}? This cannot be undone. [y/N] ").strip().lower() == "y"


def main(argv=None, root: Path = RECORDINGS) -> None:
    p = argparse.ArgumentParser(description="Browse recorded clips.")
    for flag in ("--participant", "--session", "--mode"):
        p.add_argument(flag)
    sub = p.add_subparsers(dest="command")
    for command in ("play", "delete"):
        sub.add_parser(command).add_argument("id")
    s = sub.add_parser("delete-session")
    s.add_argument("who")
    s.add_argument("sitting")
    a = p.parse_args(argv)

    if a.command == "play":
        play(find(a.id, root))
    elif a.command == "delete":
        clip = find(a.id, root)
        m = clip.meta
        if confirm(f"clip {clip.id} ({m['participant']}, {m['session']}, {m['mode']}, '{m['phrase']}')"):
            clip.delete()
            print("Deleted.")
        else:
            print("Kept.")
    elif a.command == "delete-session":
        folder = Path(root) / a.who / a.sitting
        if not (NAME.fullmatch(a.who) and NAME.fullmatch(a.sitting) and folder.is_dir()):
            sys.exit(f"No session {a.sitting} for {a.who}.")
        count = len(list_clips(root, participant=a.who, session=a.sitting))
        if confirm(f"session {a.sitting} of {a.who}: {count} clips and everything else in {folder}"):
            shutil.rmtree(folder)  # also removes any half-written clip
            print("Deleted.")
        else:
            print("Kept.")
    else:
        where = {k: v for k, v in vars(a).items() if k in ("participant", "session", "mode") and v}
        print(table(list_clips(root, **where)))


if __name__ == "__main__":
    main()
