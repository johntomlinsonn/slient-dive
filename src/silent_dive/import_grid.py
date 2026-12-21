"""Turn GRID corpus speakers (CC BY 4.0, zenodo.org/records/3625687) into clips, to test the pipeline without us.

These people SPEAK. Scores on them say the code works, not how well silent mouthing is read.

    uv run python -m silent_dive.import_grid s1 s4 --count 50
"""

import argparse
import random
import re
import tempfile
import zipfile
from pathlib import Path

import av
import numpy as np

from . import ROOT
from .clip import save_clip
from .track import Tracker

SAMPLES = ROOT / "samples"
WORDS = [
    dict(b="bin", l="lay", p="place", s="set"), dict(b="blue", g="green", r="red", w="white"),
    dict(a="at", b="by", i="in", w="with"), {c: c for c in "abcdefghijklmnopqrstuvwxyz"},
    dict(zip("z123456789", "zero one two three four five six seven eight nine".split())),
    dict(a="again", n="now", p="please", s="soon"),
]


def phrase(code: str) -> str:
    """bbaf2n -> bin blue at f two now"""
    return " ".join(w[c] for w, c in zip(WORDS, code, strict=True))


def load(path: str):
    with av.open(path) as f:
        frames = [(x.time, x.to_ndarray(format="rgb24")) for x in f.decode(video=0)]
    t = np.array([x for x, _ in frames])
    return np.stack([x for _, x in frames]), t - t[0]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("speakers", nargs="+")
    ap.add_argument("--count", type=int, default=50)
    a = ap.parse_args()
    for speaker in a.speakers:
        with zipfile.ZipFile(SAMPLES / "grid" / f"{speaker}.zip") as z, tempfile.TemporaryDirectory() as tmp:
            codes = {m[1]: n for n in z.namelist() if (m := re.search(r"/([a-z]{4}[z1-9][a-z])\.mpg$", n))}
            kept = 0
            for code in random.Random(0).sample(sorted(codes), len(codes)):
                if kept == a.count:
                    break
                video = Path(tmp) / "v.mpg"  # our own name: never trust paths inside an archive
                video.write_bytes(z.read(codes[code]))
                try:
                    frames, t = load(str(video))
                except av.error.FFmpegError:
                    continue
                with Tracker() as track:
                    points = np.stack([track(f, s) for f, s in zip(frames, t)])
                if np.isfinite(points[:, 0, 0]).mean() < 0.9:
                    continue
                save_clip(frames, t, points, dict(phrase=phrase(code), mode="aloud", kind="sample",
                          participant=speaker, session="grid", take=1), root=SAMPLES / "clips")
                kept += 1
            print(speaker, kept, "clips")
