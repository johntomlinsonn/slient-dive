"""Two tuned lip readers together. Each suggests readings, both judge all of them, and the highest sum wins.

On 50 mouthed takes of phrases neither had trained on: 66% of words right, against 59% for the main model alone.
The helper needs its own process, because the upstream packages clash (see models.py).
"""

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from .models import AutoAvsr
from .rank import score_commands

SUGGESTIONS = 5
CTC_WEIGHT = 0.1  # as in each model's own beam search

_helper = None  # set in the helper's process only


def _load(weights: Path) -> None:
    global _helper
    _helper = AutoAvsr()
    _helper.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=False)


def start_helper(weights: Path) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(1, multiprocessing.get_context("spawn"), _load, (weights,))


@torch.no_grad()
def suggest(model, crops: np.ndarray) -> list[str]:
    texts = [model.text(h.yseq.tolist()) for h in model.beam(model.encode(crops))[:SUGGESTIONS]]
    return [t for t in texts if t]


@torch.no_grad()
def judge(model, crops: np.ndarray, texts: list[str]) -> np.ndarray:
    decoder, ctc = model.log_probs(model.encode(crops), texts)
    return ((1 - CTC_WEIGHT) * decoder + CTC_WEIGHT * ctc.clamp(min=-1e4)).numpy()


def _suggest(crops):
    return suggest(_helper, crops)


def _judge(crops, texts, commands):
    return judge(_helper, crops, texts) if texts else [], score_commands(_helper, crops, commands)[0]


def read_together(ranker, helper, crops: np.ndarray, ranked: list[tuple[str, float]]) -> tuple[str, list[str]]:
    """(what the lips said, commands best first). ranked: the main model's scores for the commands."""
    theirs = helper.submit(_suggest, crops)
    texts = sorted({*suggest(ranker.model, crops), *theirs.result()})
    theirs = helper.submit(_judge, crops, texts, ranker.commands)
    mine = judge(ranker.model, crops, texts) if texts else []
    judged, both = theirs.result()[0], dict(theirs.result()[1])
    text = max(zip(mine, judged, texts), key=lambda x: x[0] + x[1])[2] if texts else ""
    return text, [c for c, s in sorted(ranked, key=lambda x: -(x[1] + both[x[0]]))]
