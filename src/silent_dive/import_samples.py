"""Turn public videos into clips, to test the pipeline without us.

    uv run python -m silent_dive.import_samples grid samples/grid/s1.zip
    uv run python -m silent_dive.import_samples captions samples/address/2016-03-05.webm samples/address/2016-04-09.webm --person address

grid: GRID corpus speakers (CC BY 4.0, zenodo.org/records/3625687), fixed odd phrases such as "bin blue at f two now".
captions: any video of one person facing the camera, with an .srt beside it. We used US presidential weekly
addresses from Wikimedia Commons (public domain): ordinary sentences, so held-out phrases contain unseen words.

These people SPEAK. Scores on them say the code works, not how well silent mouthing is read.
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


def track_all(frames, times) -> np.ndarray:
    with Tracker() as track:
        return np.stack([track(f, t) for f, t in zip(frames, times)])


def keep(frames, times, text: str, person: str, session: str) -> bool:
    points = track_all(frames, times)
    if np.isfinite(points[:, 0, 0]).mean() < 0.9:
        return False
    save_clip(frames, times, points, dict(phrase=text, mode="aloud", kind="sample", participant=person,
              session=session, take=1), root=SAMPLES / "clips")
    return True


def grid(archive: Path, count: int) -> int:
    kept = 0
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory() as tmp:
        codes = {m[1]: n for n in z.namelist() if (m := re.search(r"/([a-z]{4}[z1-9][a-z])\.mpg$", n))}
        for code in random.Random(0).sample(sorted(codes), len(codes)):
            if kept == count:
                break
            video = Path(tmp) / "v.mpg"  # our own name: never trust paths inside an archive
            video.write_bytes(z.read(codes[code]))
            try:
                frames, t = load(str(video))
            except av.error.FFmpegError:
                continue
            kept += keep(frames, t, phrase(code), archive.stem, "grid")
    return kept


def captions(video: Path, person: str, count: int) -> int:
    """One clip per caption of 3 or more words. Caption times are rough, so edge words can be cut off."""
    seconds = lambda s: sum(float(x) * k for x, k in zip(s.replace(",", ".").split(":"), (3600, 60, 1)))
    cues = []
    for block in video.with_suffix(".srt").read_text().replace("\r", "").strip().split("\n\n"):
        _, when, *text = block.split("\n")
        start, end = (seconds(x) for x in when.split(" --> "))
        text = re.sub(r"[^a-z' ]", " ", " ".join(text).lower().replace("the president:", "").replace("-", " "))
        if len(text.split()) >= 3 and not re.search(r"\d", " ".join(block.split("\n")[2:])):
            cues.append((start, end, " ".join(text.split())))
    kept, frames = 0, []
    with av.open(str(video)) as f:
        for x in f.decode(video=0):
            if not cues or kept == count:
                break
            start, end, text = cues[0]
            if start <= x.time <= end:
                frames.append((x.time, x.to_ndarray(format="rgb24")))
            elif x.time > end:
                if frames:
                    t = np.array([a for a, _ in frames])
                    kept += keep(np.stack([b for _, b in frames]), t - t[0], text, person, video.stem)
                cues, frames = cues[1:], []
    return kept


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", choices=("grid", "captions"))
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--person", default="sample")
    ap.add_argument("--count", type=int, default=50, help="clips per file")
    a = ap.parse_args()
    for file in a.files:
        print(file.name, grid(file, a.count) if a.source == "grid" else captions(file, a.person, a.count), "clips")
