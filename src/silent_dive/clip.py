"""Contract 1: one folder per clip. The recorder writes it, everything else reads it.

    video.mp4       every camera frame, in order (nominal fps, see landmarks.npz for real times)
    audio.wav       mono 16-bit (missing if the source had no sound)
    landmarks.npz   t: seconds per frame [T]; points: x,y in 0..1 [T, 478, 2], NaN where no face
    meta.json       phrase, mode, kind, participant, session, take, camera, ...
"""

import json
import re
import shutil
import sys
import uuid
import wave
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import av
import numpy as np

from . import RECORDINGS, VENDOR

NAME = re.compile(r"[a-z0-9-]{1,20}")  # participants and sessions: they name folders
MODES = ("aloud", "mouthed", "idle", "live")
KINDS = ("command", "offlist", "idle", "classifier", "demo", "sample", "live", "request", "trainreq", "onboard")
MODEL_FPS = 25


@dataclass(frozen=True)
class Clip:
    path: Path

    @cached_property
    def meta(self) -> dict:
        return json.loads((self.path / "meta.json").read_text())

    @property
    def id(self) -> str:
        return self.path.name

    @cached_property
    def _landmarks(self):
        with np.load(self.path / "landmarks.npz") as z:
            return z["t"], z["points"]

    @property
    def times(self) -> np.ndarray:
        return self._landmarks[0]

    @property
    def points(self) -> np.ndarray:
        return self._landmarks[1]

    @property
    def tracked(self) -> float:
        """Share of frames with a face."""
        return float(np.isfinite(self.points[:, 0, 0]).mean()) if len(self.points) else 0.0

    def frames(self) -> np.ndarray:
        """RGB uint8 [T, H, W, 3]."""
        with av.open(str(self.path / "video.mp4")) as f:
            return np.stack([x.to_ndarray(format="rgb24") for x in f.decode(video=0)])

    def mouth(self) -> np.ndarray:
        """Gray uint8 mouth crops [T, 96, 96] at 25 fps, as every lip-reading model expects. Cached."""
        cache = self.path / "mouth.npy"
        if cache.exists():
            return np.load(cache)
        if self.tracked == 0:
            raise ValueError(f"no face in {self.path}")
        crops = crop_mouth(self.frames(), self.times, self.points)
        np.save(cache, crops)
        return crops

    def delete(self) -> None:
        shutil.rmtree(self.path)


def crop_mouth(frames: np.ndarray, times: np.ndarray, points: np.ndarray) -> np.ndarray:
    # USR 2.0's face alignment (Apache 2.0): the same mean face as Chaplin and Auto-AVSR use.
    sys.path.insert(0, str(VENDOR / "usr2" / "preprocessing"))
    try:
        from landmarks_detector import _MediaPipeDetector
        from video_preprocess import VideoProcess
    finally:
        sys.path.pop(0)
    n = min(len(frames), len(times))
    grid = np.arange(times[0], times[n - 1] + 1e-6, 1 / MODEL_FPS)
    idx = np.abs(times[:n, None] - grid[None]).argmin(0)  # nearest real frame, robust to camera jitter
    h, w = frames.shape[1:3]
    pts = points[:, _MediaPipeDetector._MP_TO_68] * np.array([w, h], np.float32)
    lm = [pts[i].copy() if np.isfinite(pts[i]).all() else None for i in idx]
    out = VideoProcess(convert_gray=True)(frames[idx], lm)
    if out is None:
        raise ValueError("clip too short or no face")
    return out


def save_clip(frames, times, points, meta: dict, audio=None, rate: int = 0, root: Path = RECORDINGS) -> Clip:
    """Write a clip. frames: RGB uint8; audio: float mono in -1..1 or None. Returns the saved clip."""
    if meta.get("mode") not in MODES or meta.get("kind") not in KINDS:
        raise ValueError(f"bad mode or kind: {meta.get('mode')}, {meta.get('kind')}")
    if not len(frames) == len(times) == len(points) or not len(frames):
        raise ValueError("frames, times and points must have the same non-zero length")
    session = Path(root) / meta["participant"] / meta["session"]
    # Written under a hidden name first, so a crash never leaves a half clip that looks complete.
    clip_id = f"{meta['kind']}-{meta['mode']}-{uuid.uuid4().hex[:8]}"
    tmp = session / f".{clip_id}"
    tmp.mkdir(parents=True)
    h, w = (x - x % 2 for x in frames[0].shape[:2])  # H.264 needs even sizes
    span = float(times[-1] - times[0])
    fps = round((len(times) - 1) / span) if span > 0 else MODEL_FPS
    with av.open(str(tmp / "video.mp4"), "w") as f:
        s = f.add_stream("libx264", rate=max(1, fps), options={"crf": "16", "preset": "veryfast"})
        s.codec_context.width, s.codec_context.height, s.codec_context.pix_fmt = w, h, "yuv420p"
        for x in frames:
            f.mux(s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(x[:h, :w]), format="rgb24")))
        f.mux(s.encode())
    if audio is not None and len(audio):
        with wave.open(str(tmp / "audio.wav"), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(rate)
            f.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    np.savez_compressed(tmp / "landmarks.npz", t=np.asarray(times, np.float64), points=np.asarray(points, np.float32))
    (tmp / "meta.json").write_text(json.dumps(meta, indent=2))
    tmp.rename(session / clip_id)
    return Clip(session / clip_id)


def list_clips(root: Path = RECORDINGS, **where) -> list[Clip]:
    """Saved clips in a stable order. Filter on meta fields: list_clips(mode="mouthed", participant="p1")."""
    clips = [Clip(m.parent) for m in sorted(Path(root).glob("*/*/[!.]*/meta.json"))]
    return [c for c in clips if all(c.meta.get(k) == v for k, v in where.items())]
