"""Two tuned lip readers together. Each suggests readings, both judge all of them, and the highest sum wins.

On 50 mouthed takes of phrases neither had trained on: 66% of words right, against 59% for the main model alone.
The helper needs its own process, because the upstream packages clash (see models.py).
"""

import multiprocessing
import signal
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
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C is for the main process, which then stops this one
    _helper = AutoAvsr()
    _helper.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=False)


def start_helper(weights: Path) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(1, multiprocessing.get_context("spawn"), _load, (weights,))


@torch.no_grad()
def suggest(model, crops: np.ndarray) -> list[str]:
    texts = [model.text(h.yseq.tolist()) for h in model.beam(model.encoded(crops))[:SUGGESTIONS]]
    return [t for t in texts if t]


@torch.no_grad()
def judge(model, crops: np.ndarray, texts: list[str]) -> np.ndarray:
    decoder, ctc = model.log_probs(model.encoded(crops), texts)
    return ((1 - CTC_WEIGHT) * decoder + CTC_WEIGHT * ctc.clamp(min=-1e4)).numpy()


def _quick(beam: int) -> None:
    _helper.quick(beam)


def quick(ranker, helper, beam: int) -> None:
    """A smaller search for both, for use while someone waits. Scores in runs/ were made with the full one."""
    ranker.model.quick(beam)
    if helper:
        helper.submit(_quick, beam).result()


def _suggest(crops):
    return suggest(_helper, crops)


def _score(crops, commands):
    return score_commands(_helper, crops, commands)


def _judge(crops, texts):
    return judge(_helper, crops, texts)


def rank_together(ranker, helper, crops: np.ndarray, texts: list[str]) -> tuple[list[tuple[str, float]], float]:
    """score_commands by both models at once: best first by their sum, each with the main model's score."""
    theirs = helper.submit(_score, crops, texts)
    ranked, free = score_commands(ranker.model, crops, texts)
    other = dict(theirs.result()[0])
    return sorted(ranked, key=lambda x: -(x[1] + other.get(x[0], -1e4))), free


def read_together(ranker, helper, crops: np.ndarray) -> list[str]:
    """What the lips may have said, in free text, best first."""
    theirs = helper.submit(_suggest, crops)
    texts = sorted({*suggest(ranker.model, crops), *theirs.result()})
    if not texts:
        return []
    theirs = helper.submit(_judge, crops, texts)
    both = judge(ranker.model, crops, texts) + theirs.result()
    return [texts[i] for i in np.argsort(-both)]
