"""Step 4: score every allowed command against the lips instead of writing free text.

score = mean of the decoder's and CTC's log P(command | lips). The rough free reading is scored the same way, and
    confidence = score(best command) - score(free reading)
is near or above 0 when a command explains the lips as well as anything does, and far below for other phrases.
Under the threshold the answer is NOT_SURE.
"""

import json

import numpy as np
import torch

from . import RUNS
from .clip import Clip
from .models import DEVICE, Chaplin
from .phrases import ALLOWED

NOT_SURE = "not sure"
SHORTLIST = 100  # commands the decoder judges; CTC, which is almost free, picks them from a longer list
LOSE = 0.05  # share of right answers the threshold may refuse on the clips it is set from


@torch.no_grad()
def _score_list(model, crops: np.ndarray, commands: list[str]) -> tuple[list[tuple[str, float]], float]:
    enc = model.encoded(crops)
    free = model.greedy(enc)
    decoder, ctc = model.log_probs(enc, [*commands, free or "a"])
    s = ((decoder + ctc) / 2).nan_to_num(nan=-1e4, posinf=-1e4, neginf=-1e4).clamp(min=-1e4).tolist()
    # Still lips read as nothing. Any stand-in text scores badly there, which would make a command look sure.
    return sorted(zip(commands, s), key=lambda x: -x[1]), s[-1] if free else float("inf")


@torch.no_grad()
def shortlist_commands(model, crops: np.ndarray, commands: list[str]) -> list[str]:
    """Top SHORTLIST commands by CTC log-prob, or all commands if already within SHORTLIST."""
    if len(commands) <= SHORTLIST:
        return list(commands)
    ctc = model.ctc_log_probs(model.encoded(crops), commands)
    return [commands[i] for i in ctc.topk(SHORTLIST).indices.tolist()]


@torch.no_grad()
def score_commands(model, crops: np.ndarray, commands: list[str]) -> tuple[list[tuple[str, float]], float]:
    """(the closest SHORTLIST commands with scores, best first; score of the free reading, infinite when the lips say nothing)."""
    return _score_list(model, crops, shortlist_commands(model, crops, commands))


def pick_threshold(right: list[float]) -> float:
    """Highest threshold that refuses at most LOSE of these right answers' confidences."""
    return sorted(right)[int(LOSE * len(right))] if right else float("-inf")


class LipRanker:
    def __init__(self, model, threshold: float, commands: list[str] = ALLOWED):
        self.model, self.threshold, self.commands = model, threshold, commands

    def rank(self, clip: Clip) -> list[tuple[str, float]] | str:
        ranked, free = score_commands(self.model, clip.mouth(), self.commands)
        return ranked[:3] if ranked[0][1] - free >= self.threshold else NOT_SURE


def in_use(participant: str) -> str:
    """The name of the models the app reads this person with: tuned-<name>.json, .pth and -helper.pth in runs/.

    Those tuned on longer requests too (tune_requests.py) once all three files are there and the short commands
    passed their floor, else those of tune.py. Only the app asks this: a test names the models it reads with.
    To go back to tune.py's, rename runs/tuned-<participant>-req.json.
    """
    name = f"{participant}-req"
    saved = RUNS / f"tuned-{name}.json"
    if not all(p.exists() for p in (saved, saved.with_suffix(".pth"), RUNS / f"tuned-{name}-helper.pth")):
        return participant
    if json.loads(saved.read_text()).get("floor_passed") is not True:
        return participant
    print(f"Reading with the models tuned on longer requests too (runs/tuned-{name}*).", flush=True)
    return name


def load_ranker(participant: str) -> LipRanker:
    """The participant's tuned model and threshold if tune.py has made them, else the untuned model."""
    model = Chaplin(DEVICE)
    saved = RUNS / f"tuned-{participant}.json"
    if saved.exists():
        model.model.load_state_dict(torch.load(saved.with_suffix(".pth"), map_location=DEVICE, weights_only=True), strict=False)
        threshold = json.loads(saved.read_text())["threshold"]
    else:
        print(f"No tuned model for {participant}: using the untuned one, which never says {NOT_SURE!r}. Run silent_dive.tune.")
        threshold = float("-inf")
    ranker = LipRanker(model, threshold)
    score_commands(model, np.zeros((50, 96, 96), np.uint8), ALLOWED)  # the first GPU run is slow; not on the user's time
    return ranker
