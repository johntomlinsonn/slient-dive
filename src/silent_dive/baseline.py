"""Step 4b: a small GRU over mouth landmarks picking among the 10 CLASSIFIER commands.

    uv run python -m silent_dive.baseline --participant p1

Each sitting is held out in turn and the model trained on the others.
"""

import argparse
import json
import sys
import time

import av
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from . import RECORDINGS, RUNS
from .clip import MODEL_FPS, Clip, list_clips
from .phrases import CLASSIFIER

# MediaPipe face mesh indices.
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409,  # outer
        78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 191, 80, 81, 82, 13, 312, 311, 310, 415]  # inner
JAW = [152, 148, 377, 172, 397, 18, 200]
EYES = [33, 263]  # outer eye corners
SEED, EPOCHS = 0, 60


def features(points: np.ndarray, times: np.ndarray, aspect: float = 1.0) -> np.ndarray | None:
    """[T at 25 fps, D] positions and velocities, or None without a face. aspect: frame width / height."""
    p = points[:, EYES + LIPS + JAW] * np.array([aspect, 1.0])  # square units, so roll is a true rotation
    ok = np.isfinite(p).all((1, 2))
    if not ok.any():
        return None
    p, t = p[ok], times[ok]
    z = p[..., 0] + 1j * p[..., 1]
    # Eye midpoint to 0, eye line to (1, 0): removes position, scale and in-plane roll.
    z = (z[:, 2:] - (z[:, :1] + z[:, 1:2]) / 2) / (z[:, 1:2] - z[:, :1])
    xy = np.concatenate([z.real, z.imag], 1)
    grid = np.arange(times[0], times[-1] + 1e-6, 1 / MODEL_FPS)
    xy = np.stack([np.interp(grid, t, c) for c in xy.T], 1)  # fills NaN gaps and resamples at once
    return np.concatenate([xy, np.diff(xy, axis=0, prepend=xy[:1])], 1).astype(np.float32)


def clip_features(clip: Clip) -> np.ndarray | None:
    with av.open(str(clip.path / "video.mp4")) as f:  # header only, no decoding
        c = f.streams.video[0].codec_context
        aspect = c.width / c.height
    return features(clip.points, clip.times, aspect)


class Net(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gru = nn.GRU(dim, 64, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, len(CLASSIFIER)))

    def forward(self, seqs: list[torch.Tensor]) -> torch.Tensor:
        lengths = torch.tensor([len(s) for s in seqs])
        x = nn.utils.rnn.pad_sequence(seqs, batch_first=True)
        out, _ = self.gru(pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False))
        out, _ = pad_packed_sequence(out, batch_first=True)  # zeros past each end
        return self.head(out.sum(1) / lengths[:, None])


def augment(x: np.ndarray, rng) -> np.ndarray:
    """Time stretch and a little noise, on standardised features."""
    n = max(2, round(len(x) * rng.uniform(0.85, 1.15)))
    at = np.linspace(0, len(x) - 1, n)
    x = np.stack([np.interp(at, np.arange(len(x)), c) for c in x.T], 1)
    return (x + rng.normal(0, 0.05, x.shape)).astype(np.float32)


def train(xs: list[np.ndarray], ys: list[int]):
    """Returns predict(x) -> probability per CLASSIFIER phrase."""
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    cat = np.concatenate(xs)
    mean, std = cat.mean(0), cat.std(0) + 1e-3
    xs = [(x - mean) / std for x in xs]
    net = Net(xs[0].shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=5e-3, weight_decay=1e-4)
    for _ in range(EPOCHS):
        order = rng.permutation(len(xs))
        for i in range(0, len(order), 16):
            batch = order[i:i + 16]
            logits = net([torch.from_numpy(augment(xs[j], rng)) for j in batch])
            opt.zero_grad()
            nn.functional.cross_entropy(logits, torch.tensor([ys[j] for j in batch])).backward()
            opt.step()
    net.eval()

    @torch.no_grad()
    def predict(x: np.ndarray) -> np.ndarray:
        return net([torch.from_numpy((x - mean) / std)]).softmax(1)[0].numpy()

    return predict


def pick_threshold(data: list[tuple[Clip, np.ndarray, int]]) -> float:
    """Max-softmax threshold losing at most 5% of the right answers on an inner held-out part of `data`."""
    sittings = sorted({c.meta["session"] for c, _, _ in data})
    if len(sittings) > 1:
        held = [d for d in data if d[0].meta["session"] == sittings[-1]]
    else:  # one training sitting: hold out a quarter of each phrase's takes
        held = []
        for k in range(len(CLASSIFIER)):
            takes = [d for d in data if d[2] == k]
            if len(takes) > 1:
                held += takes[-max(1, len(takes) // 4):]
    rest = [d for d in data if d not in held] if held else []
    right = []
    if rest:
        predict = train([x for _, x, _ in rest], [y for _, _, y in rest])
        for _, x, y in held:
            p = predict(x)
            if p.argmax() == y:
                right.append(float(p.max()))
    if not right:
        print("warning: no right inner answers to set the threshold from; nothing will be refused", file=sys.stderr)
        return 0.0
    return sorted(right)[int(0.05 * len(right))]


def wilson(n: int, total: int) -> dict:
    """Count, rate and Wilson 95% interval."""
    if not total:
        return {"n": 0, "N": 0, "rate": None, "ci95": None}
    z, p = 1.96, n / total
    d = 1 + z * z / total
    mid = (p + z * z / (2 * total)) / d
    half = z * ((p * (1 - p) + z * z / (4 * total)) / total) ** 0.5 / d
    return {"n": n, "N": total, "rate": p, "ci95": [max(0.0, mid - half), min(1.0, mid + half)]}


def evaluate(participant: str, root=RECORDINGS) -> dict:
    clips = list_clips(root, participant=participant)
    data = []
    real = [c for c in clips if c.meta["mode"] == "mouthed" and c.meta["kind"] in ("classifier", "command")
            and c.meta["phrase"] in CLASSIFIER]
    sittings = sorted({c.meta["session"] for c in real})
    if len(sittings) < 2:
        sys.exit(f"Need mouthed takes of the classifier commands from at least 2 sittings; "
                 f"{participant} has {len(sittings)} ({len(real)} clips).")
    for c in real:
        x = clip_features(c)
        if x is not None:
            data.append((c, x, CLASSIFIER.index(c.meta["phrase"])))
    offlist = [c for c in clips if c.meta["kind"] == "offlist" and c.meta["mode"] == "mouthed"]
    idle = [c for c in clips if c.meta["mode"] == "idle"]

    counts = dict.fromkeys(["top1", "top3", "refused", "offlist", "idle"], 0)
    folds, seconds = [], []
    for i, sitting in enumerate(sittings):
        fit = [d for d in data if d[0].meta["session"] != sitting]
        if not fit:
            sys.exit(f"No usable training clips (no face tracked) when holding out sitting {sitting}.")
        threshold = pick_threshold(fit)
        predict = train([x for _, x, _ in fit], [y for _, _, y in fit])

        def score(clip):
            start = time.perf_counter()
            x = clip_features(clip)
            p = None if x is None else predict(x)
            seconds.append(time.perf_counter() - start)
            return p

        test = [c for c in real if c.meta["session"] == sitting]
        for c in test:
            p, y = score(c), CLASSIFIER.index(c.meta["phrase"])
            if p is None:  # no face: wrong and refused
                counts["refused"] += 1
                continue
            counts["top1"] += int(p.argmax() == y)
            counts["top3"] += int(y in p.argsort()[-3:])
            counts["refused"] += int(p.max() < threshold)
        # Negatives are never trained on. Those from a sitting with no commands go with the first fold.
        for name, group in (("offlist", offlist), ("idle", idle)):
            for c in group:
                s = c.meta["session"]
                if s == sitting or (i == 0 and s not in sittings):
                    p = score(c)
                    counts[name] += int(p is not None and p.max() >= threshold)
        folds.append({"held_out": sitting, "threshold": threshold,
                      "train_ids": [c.id for c, _, _ in fit], "test_ids": [c.id for c in test]})

    return {
        "participant": participant,
        "top1": wilson(counts["top1"], len(real)),
        "top3": wilson(counts["top3"], len(real)),
        "false_accept_offlist": wilson(counts["offlist"], len(offlist)),
        "false_accept_idle": wilson(counts["idle"], len(idle)),
        "wrongly_refused": wilson(counts["refused"], len(real)),
        "seconds_per_clip": float(np.mean(seconds)),
        "folds": folds,
    }


def main(argv=None, root=RECORDINGS, runs=RUNS) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--participant", required=True)
    participant = ap.parse_args(argv).participant
    result = evaluate(participant, root)
    runs.mkdir(parents=True, exist_ok=True)
    out = runs / f"baseline-{participant}.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"{'held-out sitting':22} {'n/N':>9} {'rate':>6}  Wilson 95%")
    for key in ("top1", "top3", "false_accept_offlist", "false_accept_idle", "wrongly_refused"):
        r = result[key]
        count = f"{r['n']}/{r['N']}"
        rest = f"{r['rate']:6.1%}  {r['ci95'][0]:.1%} to {r['ci95'][1]:.1%}" if r["N"] else "   no clips"
        print(f"{key:22} {count:>9} {rest}")
    print(f"{'seconds per clip':22} {result['seconds_per_clip']:.3f}\nsaved {out}")


if __name__ == "__main__":
    main()
