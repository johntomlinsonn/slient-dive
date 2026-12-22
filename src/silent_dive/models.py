"""Lip-reading models behind one interface. Mouth crops in, text out.

Two speeds: read() writes free text and needs device="cpu" (its many tiny steps run 3x slower on the Mac GPU,
measured on an M5 Pro); log_probs() scores a list of commands in one batch and is fastest on the GPU.

Each upstream repo ships its own `espnet` package, so one process can load only one model family.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from . import VENDOR, WEIGHTS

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
    """Gray uint8 [T, 96, 96] -> normalised [T, 88, 88], as all three models were trained."""
    m = (crops.shape[1] - size) // 2
    x = torch.from_numpy(crops[:, m : m + size, m : m + size].copy()).float() / 255
    return (x - 0.421) / 0.165


class Chaplin:
    """LRS3_V_WER19.1, from Visual_Speech_Recognition_for_Multiple_Languages, as shipped by Chaplin."""

    name, repo, lm_weight = "chaplin", "chaplin", 0.3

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
        return lm.eval()

    def _beam_search(self, beam: int = 40, ctc: float = 0.1):
        from espnet.nets.batch_beam_search import BatchBeamSearch
        from espnet.nets.scorers.length_bonus import LengthBonus

        scorers = self.model.scorers() | {"lm": self._lm() if self.lm_weight else None, "length_bonus": LengthBonus(len(self.tokens))}
        return BatchBeamSearch(
            beam_size=beam, vocab_size=len(self.tokens), scorers=scorers, sos=self.eos, eos=self.eos,
            weights={"decoder": 1 - ctc, "ctc": ctc, "lm": self.lm_weight, "length_bonus": 0.0},
            token_list=self.tokens, pre_beam_score_key="decoder").eval()

    def to(self, device: str):
        self.device = device
        self.model.to(device)
        return self

    def encode(self, crops: np.ndarray) -> torch.Tensor:
        """[T, D] features. Gradients flow when enabled, so tuning uses this too."""
        x = pixels(crops).to(self.device)[None, None]
        return self.model.encoder(x, None)[0][0]

    @torch.no_grad()
    def greedy(self, enc: torch.Tensor) -> str:
        """Instant rough reading: the best CTC token per frame."""
        return self.text(torch.unique_consecutive(self.model.ctc.ctc_lo(enc).argmax(-1)).tolist())

    @torch.no_grad()
    def read(self, crops: np.ndarray) -> str:
        return self.text(self.beam(self.encode(crops))[0].yseq.tolist())

    def text(self, ids: list[int]) -> str:
        words = "".join(self.tokens[i] for i in ids if 0 < i < self.eos)
        return words.replace("▁", " ").strip().lower()

    def tokenize(self, text: str) -> list[int]:
        return [self.ids.get(p, self.ids["<unk>"]) for p in self.spm.encode(text.upper(), out_type=str)]

    def log_probs(self, enc: torch.Tensor, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """log P(text | lips) for each text, from the decoder and from CTC. Both [N], on the CPU."""
        ys = [torch.tensor(self.tokenize(t)) for t in texts]
        return self._decoder_log_probs(enc, ys), self._ctc_log_probs(enc, ys)

    @torch.no_grad()
    def ctc_log_probs(self, enc: torch.Tensor, texts: list[str]) -> torch.Tensor:
        """The CTC half of log_probs: hundreds of texts in a few milliseconds."""
        return self._ctc_log_probs(enc, [torch.tensor(self.tokenize(t)) for t in texts])

    def _decoder_log_probs(self, enc, ys):
        from espnet.nets.pytorch_backend.transformer.mask import subsequent_mask

        eos = torch.tensor([self.eos])
        inp = pad_sequence([torch.cat([eos, y]) for y in ys], batch_first=True, padding_value=self.eos).to(self.device)
        out = pad_sequence([torch.cat([y, eos]) for y in ys], batch_first=True, padding_value=-1).to(self.device)
        mask = subsequent_mask(inp.size(1), device=inp.device)[None]
        logits, _ = self.model.decoder(inp, mask, enc[None].expand(len(ys), -1, -1), None)
        lp = logits.log_softmax(-1).gather(-1, out.clamp(min=0)[..., None])[..., 0]
        return (lp * (out >= 0)).sum(1).cpu()

    def _ctc_log_probs(self, enc, ys):
        lp = self.model.ctc.ctc_lo(enc).log_softmax(-1).cpu()  # CTC loss is not on the Mac GPU
        n = len(ys)
        return -torch.nn.functional.ctc_loss(
            lp[:, None].expand(-1, n, -1), torch.cat(ys), torch.full((n,), len(lp)),
            torch.tensor([len(y) for y in ys]), reduction="none")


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


class Usr2:
    """USR 2.0 huge. Reading only: upstream ships its vocabulary without the tokenizer, so it cannot rank commands."""

    name = "usr2"

    def __init__(self, device: str = "cpu"):
        from types import SimpleNamespace

        _use_repo("usr2")
        from espnet.nets.batch_beam_search import BatchBeamSearch
        from espnet.nets.pytorch_backend.e2e_asr_transformer import E2E
        from utils.utils import UNIGRAM1000_LIST as tokens

        self.device, self.tokens, self.eos = device, tokens, len(tokens) - 1
        self.model = E2E(len(tokens), SimpleNamespace(  # conf/model/backbone/resnet_transformer_huge.yaml
            idim=512, adim=1280, aheads=16, eunits=5120, elayers=32, ddim=1280, dheads=16, dunits=5120, dlayers=9,
            gamma_init=0.1))
        state = torch.load(_weights("usr2_huge.pth"), map_location="cpu", weights_only=True, mmap=True)
        state = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
        if any(k.startswith("model.backbone.") for k in state):
            state = {k.removeprefix("model.backbone."): v for k, v in state.items() if k.startswith("model.backbone.")}
        self.model.load_state_dict(state)
        self.model.to(device).eval()
        scorers = self.model.scorers()
        self.beam = BatchBeamSearch(
            beam_size=40, vocab_size=len(tokens), scorers=scorers, sos=self.eos, eos=self.eos,
            weights={"decoder": 0.9, "ctc": 0.1}, token_list=tokens, pre_beam_score_key="decoder").eval()

    text = Chaplin.text

    @torch.no_grad()
    def read(self, crops: np.ndarray) -> str:
        enc = self.model.encoder(xs_v=pixels(crops).to(self.device)[None])
        hyps = self.beam(x=enc.squeeze(0), modality="v", maxlenratio=1.0, minlenratio=0.0)
        return self.text(hyps[0].yseq.tolist())


MODELS = {m.name: m for m in (Chaplin, AutoAvsr, Usr2)}
