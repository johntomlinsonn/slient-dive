"""Lip-reading models behind one interface. Mouth crops in, text out.

Two speeds: read() writes free text and needs device="cpu" (its many tiny steps run 3x slower on the Mac GPU,
measured on an M5 Pro); log_probs() scores a list of commands in one batch and is fastest on the GPU.

Each upstream repo ships its own `espnet` package, so one process can load only one model family.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from . import VENDOR, WEIGHTS
from .fast_decode import fast_beam_search, fast_decoder_log_probs
from .kernels import patch_model_kernels

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
_loaded_repo = None


def _use_repo(name: str) -> None:
    global _loaded_repo
    if _loaded_repo not in (None, name):
        raise RuntimeError(f"{_loaded_repo} is loaded; {name} needs its own process")
    if _loaded_repo is None:
        sys.path.insert(0, str(VENDOR / name))
        _loaded_repo = name


def _weights(name: str) -> Path:
    path = WEIGHTS / name
    if not path.exists():
        raise SystemExit(f"{path} is missing. Run scripts/setup.sh")
    return path


def pixels(crops: np.ndarray, size: int = 88) -> torch.Tensor:
    """Gray uint8 [T, 96, 96] -> normalised [T, 88, 88], as both models were trained."""
    m = (crops.shape[1] - size) // 2
    x = torch.from_numpy(crops[:, m : m + size, m : m + size].copy()).float() / 255
    return (x - 0.421) / 0.165


class Chaplin:
    """LRS3_V_WER19.1, from Visual_Speech_Recognition_for_Multiple_Languages, as shipped by Chaplin."""

    name, repo, lm_weight = "chaplin", "chaplin", 0.2
    _quick, _last = False, None  # (clip, its features), see encoded

    def __init__(self, device: str = "cpu"):
        import sentencepiece

        _use_repo(self.repo)
        self.device = device
        spm = VENDOR / "auto_avsr" / "spm" / "unigram"  # both repos use this vocabulary
        self.spm = sentencepiece.SentencePieceProcessor(model_file=str(spm / "unigram5000.model"))
        units = [x.split()[0] for x in (spm / "unigram5000_units.txt").read_text().splitlines()]
        self.tokens = ["<blank>", *units, "<eos>"]
        self.ids = {t: i for i, t in enumerate(self.tokens)}
        self.eos = len(self.tokens) - 1
        self.model = self._build().to(device).eval()
        patch_model_kernels(self, rel_attn_sdpa=True)
        self.beam = self._beam_search()  # shares self.model's weights

    def _build(self):
        from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E

        args = json.loads(_weights("chaplin.json").read_text())
        model = E2E(len(self.tokens), argparse.Namespace(**(args if isinstance(args, dict) else args[2])))
        model.load_state_dict(torch.load(_weights("chaplin.pth"), map_location="cpu", weights_only=True))
        return model

    def _lm(self):
        from espnet.asr.asr_utils import get_model_conf
        from espnet.nets.lm_interface import dynamic_import_lm

        args = get_model_conf(str(_weights("lm.pth")), str(_weights("lm.json")))
        lm = dynamic_import_lm(args.model_module, args.backend)(len(self.tokens), args)
        lm.load_state_dict(torch.load(_weights("lm.pth"), map_location="cpu", weights_only=True))
        lm = lm.to(self.device).eval()
        patch_model_kernels(lm)
        return lm

    def _beam_search(self, beam: int = 40, ctc: float = 0.1):
        from espnet.nets.batch_beam_search import BatchBeamSearch
        from espnet.nets.scorers.length_bonus import LengthBonus

        scorers = self.model.scorers() | {"lm": self._lm() if self.lm_weight else None, "length_bonus": LengthBonus(len(self.tokens))}
        return BatchBeamSearch(
            beam_size=beam, vocab_size=len(self.tokens), scorers=scorers, sos=self.eos, eos=self.eos,
            weights={"decoder": 1 - ctc, "ctc": ctc, "lm": self.lm_weight, "length_bonus": 0.0},
            token_list=self.tokens, pre_beam_score_key="decoder").eval()

    def quick(self, beam: int) -> None:
        """For use while someone waits: the search keeps fewer readings going."""
        self._quick = True
        self.beam.beam_size, self.beam.pre_beam_size = beam, int(1.5 * beam)  # the share espnet uses

    def to(self, device: str):
        self.device = device
        self.model.to(device)
        beam = getattr(self, "beam", None)
        scorers = getattr(beam, "scorers", None) if beam is not None else None
        if isinstance(scorers, dict) and isinstance(scorers.get("lm"), torch.nn.Module):
            scorers["lm"].to(device)
        return self

    def encode(self, crops: np.ndarray) -> torch.Tensor:
        """[T, D] features. Gradients flow when enabled, so tuning uses this too."""
        x = pixels(crops).to(self.device)[None, None]
        return self.model.encoder(x, None)[0][0]

    def _weight_version(self) -> tuple | None:
        m = getattr(self, "model", None)
        if not isinstance(m, torch.nn.Module):
            return None
        p_sig = tuple((id(p), p._version) for p in m.parameters())
        b_sig = tuple((id(b), b._version) for b in m.buffers())
        first = next(m.parameters(), None)
        dev = str(first.device) if first is not None else str(self.device)
        return p_sig, b_sig, dev

    @torch.no_grad()
    def encoded(self, crops: np.ndarray) -> torch.Tensor:
        """encode() for reading, caching the last clip safely across weight reloads."""
        m = getattr(self, "model", None)
        is_module = isinstance(m, torch.nn.Module)
        if is_module and m.training:
            return self.encode(crops)
        if not self._quick and not is_module:
            return self.encode(crops)
        arr = crops if crops.flags.c_contiguous else np.ascontiguousarray(crops)
        digest = hashlib.blake2b(arr.view(np.uint8), digest_size=16).digest()
        key = crops.shape, crops.dtype.str, digest, str(self.device), self._weight_version()
        if self._last is None or self._last[0] != key:
            self._last = key, self.encode(crops)
        return self._last[1]

    @torch.no_grad()
    def greedy(self, enc: torch.Tensor) -> str:
        """Instant rough reading: the best CTC token per frame."""
        return self.text(torch.unique_consecutive(self.model.ctc.ctc_lo(enc).argmax(-1)).tolist())

    @torch.no_grad()
    def read(self, crops: np.ndarray) -> str:
        hyps = fast_beam_search(
            self,
            self.encoded(crops),
            beam_size=self.beam.beam_size,
            ctc_weight=0.1,
            lm_weight=self.lm_weight,
            pre_beam_score_key="full",
            return_nbest=1,
        )
        return self.text(hyps[0].yseq.tolist()) if hyps else ""

    def text(self, ids: list[int]) -> str:
        words = "".join(self.tokens[i] for i in ids if 0 < i < self.eos)
        return words.replace("▁", " ").strip().lower()

    def tokenize(self, text: str) -> list[int]:
        return [self.ids.get(p, self.ids["<unk>"]) for p in self.spm.encode(text.upper(), out_type=str)]

    @torch.no_grad()
    def log_probs(self, enc: torch.Tensor, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """log P(text | lips) for each text, from the decoder and from CTC. Both [N], on the CPU."""
        ys = [torch.tensor(self.tokenize(t), dtype=torch.long) for t in texts]
        return self._decoder_log_probs(enc, ys), self._ctc_log_probs(enc, ys)

    @torch.no_grad()
    def ctc_log_probs(self, enc: torch.Tensor, texts: list[str]) -> torch.Tensor:
        """The CTC half of log_probs: hundreds of texts in a few milliseconds."""
        return self._ctc_log_probs(enc, [torch.tensor(self.tokenize(t), dtype=torch.long) for t in texts])

    def _decoder_log_probs(self, enc, ys):
        return fast_decoder_log_probs(self, enc, ys)

    def _ctc_log_probs(self, enc, ys):
        if not ys:
            return torch.empty(0, dtype=torch.float32)
        lp = self.model.ctc.ctc_lo(enc).log_softmax(-1).cpu()  # CTC loss is not on the Mac GPU
        n = len(ys)
        return -torch.nn.functional.ctc_loss(
            lp[:, None].expand(-1, n, -1), torch.cat(ys), torch.full((n,), len(lp), dtype=torch.long),
            torch.tensor([len(y) for y in ys], dtype=torch.long), reduction="none")


class AutoAvsr(Chaplin):
    """vsr_trlrs2lrs3vox2avsp_base: same design, other training data, no language model."""

    name, repo, lm_weight = "auto_avsr", "auto_avsr", 0.0

    def _build(self):
        from espnet.nets.pytorch_backend.e2e_asr_conformer import E2E

        model = E2E(len(self.tokens), "video")
        model.load_state_dict(torch.load(_weights("auto_avsr.pth"), map_location="cpu", weights_only=True))
        return model

    def encode(self, crops):
        x = pixels(crops).to(self.device)[None, :, None]
        return self.model.encoder(self.model.proj_encoder(self.model.frontend(x)), None)[0][0]


def map_autoavsr_state_dict(sd: dict) -> dict:
    """Map Auto-AVSR state dict keys into Chaplin's E2E parameter layout (idempotent)."""
    out = {}
    for k, v in sd.items():
        if k.startswith("frontend."):
            out["encoder." + k] = v
        elif k.startswith("proj_encoder."):
            out["encoder.embed.0." + k[len("proj_encoder.") :]] = v
        else:
            out[k] = v
    return out


class _AutoAvsrInChaplin(Chaplin):
    """Auto-AVSR weights loaded into Chaplin's E2E architecture (in-process, no espnet clash)."""

    name, repo, lm_weight = "auto_avsr", "chaplin", 0.0

    def _build(self):
        from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E

        args = json.loads(_weights("chaplin.json").read_text())
        model = E2E(len(self.tokens), argparse.Namespace(**(args if isinstance(args, dict) else args[2])))
        sd = map_autoavsr_state_dict(torch.load(_weights("auto_avsr.pth"), map_location="cpu", weights_only=True))
        model.load_state_dict(sd)
        return model


def load_autoavsr_in_chaplin(weights: Path | None = None, device: str = "cpu") -> Chaplin:
    """Load Auto-AVSR (plus optional tuned weights) directly into Chaplin's E2E without a subprocess."""
    model = _AutoAvsrInChaplin(device)
    if weights is not None:
        sd = map_autoavsr_state_dict(torch.load(weights, map_location=device, weights_only=True))
        model.model.load_state_dict(sd, strict=False)
    return model


MODELS = {m.name: m for m in (Chaplin, AutoAvsr)}
