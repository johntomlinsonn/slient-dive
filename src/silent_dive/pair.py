"""Two tuned lip readers together: Chaplin + Auto-AVSR.

In-process, Auto-AVSR's weights are mapped into Chaplin's E2E architecture (zero subprocess overhead) so
`read_together` runs synchronous token-level dual-model beam search (`fast_dual_beam_search`), with 4-view
horizontal-flip TTA in full mode and 2-view fast beam search in live `quick()` mode.

Executor-based helpers (used in unit tests) remain supported via `suggest` + `judge`.
"""

import signal
from concurrent.futures import Future
from pathlib import Path

import numpy as np
import torch

from . import rank as _rank
from .fast_decode import fast_beam_search, fast_dual_beam_search, lm_log_probs
from .models import AutoAvsr, load_autoavsr_in_chaplin
from .rank import _score_list, score_commands, shortlist_commands

SUGGESTIONS = 5
CTC_WEIGHT = 0.1  # as in each model's own beam search
CHAPLIN_WEIGHT = 0.4
HELPER_WEIGHT = 0.6

_helper = None  # set by InProcessHelper (or in a helper process)


def _load(weights: Path) -> None:
    global _helper
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl-C is for the main process, which then stops this one
    _helper = AutoAvsr()
    _helper.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=False)


class InProcessHelper:
    """In-process Auto-AVSR helper implementing the Executor interface without spawning a subprocess."""

    def __init__(self, weights: Path | None = None, device: str = "cpu"):
        global _helper
        self.model = load_autoavsr_in_chaplin(weights, device=device)
        self._processes: dict = {}  # compatibility with live.py shutdown cleanup
        self._shutdown = False
        _helper = self.model

    def submit(self, fn, *args, **kwargs) -> Future:
        if self._shutdown:
            raise RuntimeError("cannot schedule new futures after shutdown")
        global _helper
        fut: Future = Future()
        prev = _helper
        _helper = self.model
        try:
            fut.set_result(fn(*args, **kwargs))
        except BaseException as exc:
            fut.set_exception(exc)
        finally:
            _helper = prev
        return fut

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        global _helper
        self._shutdown = True
        if _helper is self.model:
            _helper = None
        self.model = None

    def __enter__(self) -> "InProcessHelper":
        return self

    def __exit__(self, *args) -> None:
        self.shutdown()


def start_helper(weights: Path) -> InProcessHelper:
    return InProcessHelper(weights)


def _supports_fast_decode(model) -> bool:
    inner = getattr(model, "model", None)
    return (
        inner is not None
        and hasattr(inner, "decoder")
        and hasattr(model, "tokens")
        and hasattr(model, "eos")
    )


@torch.no_grad()
def suggest(model, crops: np.ndarray) -> list[str]:
    enc = model.encoded(crops)
    if _supports_fast_decode(model):
        beam_size = getattr(getattr(model, "beam", None), "beam_size", 40)
        hyps = fast_beam_search(
            model,
            enc,
            beam_size=beam_size,
            ctc_weight=CTC_WEIGHT,
            lm_weight=getattr(model, "lm_weight", 0.0),
            pre_beam_score_key="full",
            return_nbest=SUGGESTIONS,
        )
    else:
        hyps = model.beam(enc)[:SUGGESTIONS]
    texts = [model.text(h.yseq.tolist()) for h in hyps]
    return [t for t in texts if t]


@torch.no_grad()
def judge(model, crops: np.ndarray, texts: list[str]) -> np.ndarray:
    decoder, ctc = model.log_probs(model.encoded(crops), texts)
    score = (1 - CTC_WEIGHT) * decoder + CTC_WEIGHT * ctc.clamp(min=-1e4)
    lm_weight = getattr(model, "lm_weight", 0.0)
    if lm_weight:
        score = score + lm_weight * lm_log_probs(model, texts)
    return score.numpy()


def _quick(beam: int) -> None:
    _helper.quick(beam)


def quick(ranker, helper, beam: int) -> None:
    """A smaller search for both, for use while someone waits. Scores in runs/ were made with the full one."""
    ranker.model.quick(beam)
    if helper:
        helper_model = getattr(helper, "model", None)
        if helper_model is not None:
            helper_model.quick(beam)
        else:
            helper.submit(_quick, beam).result()


def _suggest(crops):
    return suggest(_helper, crops)


def _score(crops, commands):
    return score_commands(_helper, crops, commands)


def _shortlist(crops, commands):
    return shortlist_commands(_helper, crops, commands)


def _score_exact(crops, commands):
    return _score_list(_helper, crops, commands)


def _judge(crops, texts):
    return judge(_helper, crops, texts)


def rank_together(ranker, helper, crops: np.ndarray, texts: list[str]) -> tuple[list[tuple[str, float]], float]:
    """score_commands by both models at once: best first by calibrated sum, each with the main model's score."""
    helper_model = getattr(helper, "model", None)
    if len(texts) > _rank.SHORTLIST:
        if helper_model is not None:
            mine_short = shortlist_commands(ranker.model, crops, texts)
            their_short = shortlist_commands(helper_model, crops, texts)
        else:
            theirs_short = helper.submit(_shortlist, crops, texts)
            mine_short = shortlist_commands(ranker.model, crops, texts)
            their_short = theirs_short.result()
        candidates = list(dict.fromkeys([*mine_short, *their_short]))
    else:
        candidates = texts

    if helper_model is not None:
        ranked, free = _score_list(ranker.model, crops, candidates)
        other = dict(_score_list(helper_model, crops, candidates)[0])
    else:
        theirs = helper.submit(_score_exact, crops, candidates)
        ranked, free = _score_list(ranker.model, crops, candidates)
        other = dict(theirs.result()[0])

    return sorted(ranked, key=lambda x: -(CHAPLIN_WEIGHT * x[1] + HELPER_WEIGHT * other.get(x[0], -1e4))), free


@torch.no_grad()
def read_together(ranker, helper, crops: np.ndarray) -> list[str]:
    """What the lips may have said, in free text, best first."""
    helper_model = getattr(helper, "model", None)
    main_model = ranker.model
    if helper_model is not None and _supports_fast_decode(main_model) and _supports_fast_decode(helper_model):
        enc_main = main_model.encoded(crops)
        enc_helper = helper_model.encoded(crops)
        beam_size = getattr(getattr(main_model, "beam", None), "beam_size", 40)
        is_quick = bool(getattr(main_model, "_quick", False)) or beam_size <= 10
        lm_w = getattr(main_model, "lm_weight", 0.2)
        if is_quick:
            hyps = fast_dual_beam_search(
                [
                    (main_model, enc_main, CHAPLIN_WEIGHT),
                    (helper_model, enc_helper, HELPER_WEIGHT),
                ],
                beam_size=max(beam_size, 8),
                ctc_weight=CTC_WEIGHT,
                lm_weight=lm_w,
                pre_beam_score_key="full",
                return_nbest=SUGGESTIONS,
                prob_space=False,
            )
        else:
            crops_flip = np.ascontiguousarray(crops[:, :, ::-1])
            enc_main_flip = main_model.encode(crops_flip)
            enc_helper_flip = helper_model.encode(crops_flip)
            hyps = fast_dual_beam_search(
                [
                    (main_model, enc_main, CHAPLIN_WEIGHT / 2),
                    (main_model, enc_main_flip, CHAPLIN_WEIGHT / 2),
                    (helper_model, enc_helper, HELPER_WEIGHT / 2),
                    (helper_model, enc_helper_flip, HELPER_WEIGHT / 2),
                ],
                beam_size=beam_size,
                ctc_weight=CTC_WEIGHT,
                lm_weight=lm_w,
                pre_beam_score_key="full",
                return_nbest=SUGGESTIONS,
                prob_space=False,
            )
        return list(dict.fromkeys(t for h in hyps if (t := main_model.text(h.yseq.tolist()))))

    theirs = helper.submit(_suggest, crops)
    texts = sorted({*suggest(main_model, crops), *theirs.result()})
    if not texts:
        return []
    theirs = helper.submit(_judge, crops, texts)
    both = CHAPLIN_WEIGHT * judge(main_model, crops, texts) + HELPER_WEIGHT * theirs.result()
    return [texts[i] for i in np.argsort(-both)]
