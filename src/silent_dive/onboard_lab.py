"""Two dedicated local web apps sharing one loaded Chaplin + Auto-AVSR pair:

    uv run python -m silent_dive.onboard_lab [--port 8768] [--models-port 8769]

  1. http://localhost:8768 — Fast 1.5-Min Onboarding Studio & Accuracy Check
     Record the 20 submodular viseme-bigram-optimal sentences (~43s active mouthing),
     tune a personal model in ~21s, and immediately benchmark its live unseen word accuracy
     side-by-side against the untuned baseline.

  2. http://localhost:8769 — Best Weights Tester (p1 & p2)
     Switch cleanly between p1 and p2's new best Frontier / Fast tuned models and compare
     them live side-by-side against old baselines (runs/tuned-p1*, runs/tuned-p2*) or untuned,
     with 4ms CPU GNMT Pool-15 rescoring and optional local Gemma-4-E4B reranking.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from datetime import datetime
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from . import RECORDINGS, RUNS, WEIGHTS
from .clip import NAME, list_clips
from .fast_decode import fast_beam_search, fast_dual_beam_search
from .fast_tune import tune_personal_fast
from .frontier_train import gnmt_pool_rescore
from .models import Chaplin, load_autoavsr_in_chaplin
from .onboard import UNIVERSAL_ONBOARDING_20, coverage_report
from .pair import CHAPLIN_WEIGHT, CTC_WEIGHT, HELPER_WEIGHT, rank_together
from .phrases import COMMANDS
from .rank import ALLOWED, LipRanker, score_commands
from .record import Recorder, build_queue, pending
from .score import edits, words
from .serve import LocalHandler, decode
from .web import UNTUNED_THRESHOLD, mouth

LAB_RUNS = RUNS / "lab"
LMS_URL = "http://127.0.0.1:1234"
DEFAULT_LLM_MODEL = "google/gemma-4-e4b"

# 10 completely unseen evaluation prompts (disjoint from UNIVERSAL_ONBOARDING_20)
# to measure real onboarding quality right after 21s tuning.
ONBOARD_EVAL_PROMPTS: tuple[str, ...] = (
    "open mail app",
    "scroll down a page",
    "turn up the volume",
    "close this tab",
    "what time is it",
    "check the weather in denver for tomorrow",
    "remind me to buy milk on the way home",
    "summarize this article in two short sentences",
    "find a cheap flight to chicago next weekend",
    "send a quick message to confirm our meeting",
)

# Curated prompts for Website 2 (p1 & p2 best weights tester): commands + unseen natural sentences
MODELS_TEST_PROMPTS: tuple[dict[str, str], ...] = (
    {"group": "command", "phrase": "open mail app"},
    {"group": "command", "phrase": "scroll down a page"},
    {"group": "command", "phrase": "show my open windows"},
    {"group": "command", "phrase": "turn down the volume"},
    {"group": "command", "phrase": "check my calendar"},
    {"group": "unseen", "phrase": "check the weather in denver for the next three days"},
    {"group": "unseen", "phrase": "remind me to buy milk when i leave work"},
    {"group": "unseen", "phrase": "find a cheap flight to chicago for next weekend"},
    {"group": "unseen", "phrase": "summarize this article in two short sentences"},
    {"group": "unseen", "phrase": "what is the fastest route to the airport right now"},
)


def score_phrase(reference: str, hypothesis: str) -> dict[str, Any]:
    """Compute Silent Dive's exact word accuracy (1 - WER) for one live take."""
    ref_w = words(reference)
    hyp_w = words(hypothesis)
    if not ref_w:
        return {"word_accuracy": None, "edits": 0, "ref_words": 0}
    ed = edits(ref_w, hyp_w)
    acc = max(0.0, 1.0 - ed / len(ref_w))
    return {"word_accuracy": round(acc * 100.0, 1), "edits": ed, "ref_words": len(ref_w)}


def _infer_speaker(label_name: str) -> str:
    """Extract speaker key (e.g. 'p1', 'p2', 'p1-onboard') from a tuned model stem."""
    for suffix in ("-frontier", "-fast", "-onboard", "-req"):
        if label_name.endswith(suffix):
            return label_name[: -len(suffix)]
    return label_name


def discover_models(
    participant: str = "p1",
    runs_dir: Path = RUNS,
    lab_dir: Path = LAB_RUNS,
) -> list[dict[str, Any]]:
    """List all tuned model pairs available in runs/lab/ and runs/ plus untuned baseline."""
    found: list[dict[str, Any]] = []

    def _scan(folder: Path, prefix: str, badge: str) -> None:
        if not folder.exists():
            return
        for meta_path in sorted(folder.glob("tuned-*.json")):
            stem = meta_path.stem  # e.g. tuned-p1-frontier
            pth = meta_path.with_suffix(".pth")
            if not pth.exists():
                continue
            helper = folder / f"{stem}-helper.pth"
            try:
                info = json.loads(meta_path.read_text())
            except (OSError, ValueError):
                info = {}
            label_name = stem.removeprefix("tuned-")
            tag = info.get("tag") or ""
            mode_tag = info.get("mode") or ("req" if label_name.endswith("-req") else "legacy")
            clips_n = info.get("clips")
            secs = info.get("total_s")
            detail_parts = [badge, mode_tag]
            if clips_n:
                detail_parts.append(f"{clips_n} clips")
            if secs:
                detail_parts.append(f"{secs:.0f}s tune")
            if helper.exists():
                detail_parts.append("pair")
            speaker = _infer_speaker(label_name)
            found.append({
                "id": f"{prefix}:{label_name}",
                "name": label_name,
                "speaker": speaker,
                "tag": tag,
                "mode": mode_tag,
                "label": f"{label_name} ({', '.join(detail_parts)})",
                "main_pth": str(pth),
                "helper_pth": str(helper) if helper.exists() else "",
                "threshold": float(info.get("threshold", -3.0)),
                "is_lab": prefix == "lab",
                "is_frontier": tag == "frontier" or label_name.endswith("-frontier"),
                "is_onboard": tag == "onboard" or label_name.endswith("-onboard"),
                "mtime": pth.stat().st_mtime,
            })

    _scan(lab_dir, "lab", "NEW")
    _scan(runs_dir, "runs", "baseline")
    # Sort: NEW frontier first, then other NEW lab models, then baseline models; within tier, participant first
    found.sort(
        key=lambda m: (
            not m["is_lab"],
            not m["is_frontier"],
            not m["name"].startswith(participant),
            -m["mtime"],
        )
    )
    found.append({
        "id": "untuned",
        "name": "untuned",
        "speaker": "all",
        "tag": "untuned",
        "mode": "pretrained",
        "label": "untuned (pretrained Chaplin + Auto-AVSR)",
        "main_pth": "",
        "helper_pth": "",
        "threshold": UNTUNED_THRESHOLD,
        "is_lab": False,
        "is_frontier": False,
        "is_onboard": False,
        "mtime": 0.0,
    })
    return found


def _check_lms_model(model_id: str = DEFAULT_LLM_MODEL) -> bool:
    try:
        with urllib.request.urlopen(f"{LMS_URL}/v1/models", timeout=0.6) as resp:
            data = json.loads(resp.read().decode())
        ids = {m.get("id", "") for m in data.get("data", [])}
        return model_id in ids
    except Exception:
        return False


def _llm_pick_nbest(cands: list[tuple[str, float]], model_id: str = DEFAULT_LLM_MODEL) -> str | None:
    """Zero-leakage general-English N-best reranker using local LM Studio if loaded."""
    if len(cands) <= 1:
        return cands[0][0] if cands else None
    max_s = max(s for _, s in cands)
    lines = [f"{i}. {t} (visual_support={s / max(max_s, 1e-6):.2f})" for i, (t, s) in enumerate(cands[:8], 1)]
    payload = {
        "model": model_id,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a lip-reading transcript reranker. Pick the single best candidate from the "
                    "list of visually similar English phrases. Candidate #1 has the strongest visual match; "
                    "only override #1 when another candidate is clearly much more natural, coherent English. "
                    "Output ONLY the exact chosen candidate text in lowercase, no numbering or explanation."
                ),
            },
            {
                "role": "user",
                "content": "Visual lip-reading candidates:\n" + "\n".join(lines) + "\n\nRespond with ONLY the single best candidate's exact text:",
            },
        ],
        "temperature": 0.0,
        "max_tokens": 32,
        "reasoning_effort": "none",
    }
    try:
        req = urllib.request.Request(
            f"{LMS_URL}/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=4.0) as resp:
            raw = (json.loads(resp.read().decode())["choices"][0]["message"].get("content") or "").strip()
        raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
        first = re.sub(r"^\d+[\.\)\:]\s*", "", raw.splitlines()[0].strip()) if raw else ""
        chosen = " ".join(re.sub(r"[^a-z0-9' ]", " ", first.lower()).split())
        cand_texts = [t for t, _ in cands]
        if chosen in cand_texts:
            return chosen
    except Exception:
        return None
    return None


class ModelSlot:
    """Holds an in-process Chaplin + Auto-AVSR pair on CPU with fast weight hot-swapping."""

    def __init__(self, chaplin: Chaplin, chap_base: dict, auto: Chaplin | None, auto_base: dict | None):
        self.chaplin = chaplin
        self.chap_base = chap_base
        self.auto = auto
        self.auto_base = auto_base
        self.loaded_id: str | None = None
        self.threshold: float = -3.0

    def load(self, spec: dict[str, Any]) -> None:
        if self.loaded_id == spec["id"]:
            return
        self.chaplin.model.load_state_dict(self.chap_base, strict=True)
        if spec["main_pth"]:
            sd = torch.load(spec["main_pth"], map_location="cpu", weights_only=True)
            self.chaplin.model.load_state_dict(sd, strict=False)
        self.chaplin.model.eval()
        self.chaplin._last = None

        if self.auto is not None and self.auto_base is not None:
            self.auto.model.load_state_dict(self.auto_base, strict=True)
            if spec["helper_pth"]:
                from .models import map_autoavsr_state_dict

                sd_a = map_autoavsr_state_dict(torch.load(spec["helper_pth"], map_location="cpu", weights_only=True))
                self.auto.model.load_state_dict(sd_a, strict=False)
            self.auto.model.eval()
            self.auto._last = None

        self.threshold = float(spec.get("threshold", -3.0))
        self.loaded_id = spec["id"]

    @torch.no_grad()
    def decode_crops(
        self,
        crops: np.ndarray,
        *,
        beam_size: int = 12,
        use_gnmt: bool = True,
        use_llm: bool = False,
        full_tta: bool = True,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        enc_c = self.chaplin.encoded(crops)
        hyps_c = fast_beam_search(
            self.chaplin, enc_c, beam_size=beam_size, ctc_weight=CTC_WEIGHT,
            lm_weight=self.chaplin.lm_weight, pre_beam_score_key="full", return_nbest=5,
        )
        c_nbest = [t for h in hyps_c if (t := self.chaplin.text(h.yseq.tolist()))]

        a_nbest: list[str] = []
        p_nbest: list[str] = []
        if self.auto is not None:
            enc_a = self.auto.encoded(crops)
            hyps_a = fast_beam_search(
                self.auto, enc_a, beam_size=beam_size, ctc_weight=CTC_WEIGHT,
                lm_weight=0.0, pre_beam_score_key="full", return_nbest=5,
            )
            a_nbest = [t for h in hyps_a if (t := self.auto.text(h.yseq.tolist()))]

            if full_tta:
                crops_f = np.ascontiguousarray(crops[:, :, ::-1])
                members = [
                    (self.chaplin, enc_c, CHAPLIN_WEIGHT / 2),
                    (self.chaplin, self.chaplin.encode(crops_f), CHAPLIN_WEIGHT / 2),
                    (self.auto, enc_a, HELPER_WEIGHT / 2),
                    (self.auto, self.auto.encode(crops_f), HELPER_WEIGHT / 2),
                ]
            else:
                members = [(self.chaplin, enc_c, CHAPLIN_WEIGHT), (self.auto, enc_a, HELPER_WEIGHT)]

            hyps_p = fast_dual_beam_search(
                members, beam_size=beam_size, ctc_weight=CTC_WEIGHT,
                lm_weight=self.chaplin.lm_weight, pre_beam_score_key="full",
                return_nbest=5, prob_space=False,
            )
            p_nbest = [t for h in hyps_p if (t := self.chaplin.text(h.yseq.tolist()))]
        else:
            p_nbest = list(c_nbest)

        raw_text = p_nbest[0] if p_nbest else ""
        gnmt_text = raw_text
        if use_gnmt and p_nbest:
            rescored = gnmt_pool_rescore(
                {"chaplin": c_nbest, "auto_avsr": a_nbest, "together": p_nbest},
                self.chaplin,
            )
            if rescored:
                gnmt_text = rescored[0]

        final_text = gnmt_text if use_gnmt else raw_text
        llm_text = ""
        if use_llm and p_nbest:
            scores: dict[str, float] = {}
            for nb, w in ((p_nbest, 0.45), (a_nbest, 0.30), (c_nbest, 0.25)):
                for rk, h in enumerate(nb[:5]):
                    scores[h] = scores.get(h, 0.0) + w * math.exp(-rk / 2.0)
            cands = sorted(scores.items(), key=lambda x: -x[1])
            picked = _llm_pick_nbest(cands)
            if picked:
                llm_text = picked
                final_text = picked

        ranker = LipRanker(self.chaplin, self.threshold, ALLOWED)
        if self.auto is not None:
            helper_stub = SimpleNamespace(model=self.auto)
            ranked, free = rank_together(ranker, helper_stub, crops, ALLOWED)
        else:
            ranked, free = score_commands(self.chaplin, crops, ALLOWED)
        top_cmds = [p for p, _ in ranked[:3]]
        sure = bool(free != float("inf") and ranked and (ranked[0][1] - free >= self.threshold))

        return {
            "model_id": self.loaded_id,
            "text": final_text,
            "raw_text": raw_text,
            "gnmt_text": gnmt_text,
            "llm_text": llm_text,
            "chaplin": c_nbest[0] if c_nbest else "",
            "auto_avsr": a_nbest[0] if a_nbest else "",
            "nbest": p_nbest[:5],
            "top_commands": top_cmds,
            "sure": sure,
            "seconds": round(time.perf_counter() - t0, 2),
        }


class OnboardLabApp:
    """Shared backend controller for both the Onboarding Studio and the p1/p2 Model Tester."""

    def __init__(
        self,
        participant: str = "p1",
        *,
        onboard_participant: str | None = None,
        root: Path = RECORDINGS,
        runs_dir: Path = RUNS,
        lab_dir: Path = LAB_RUNS,
        slot: ModelSlot | None = None,
    ):
        self.participant = participant
        self.onboard_participant = onboard_participant or f"{participant}-onboard"
        self.root = root
        self.runs_dir = runs_dir
        self.lab_dir = lab_dir
        self.lab_dir.mkdir(parents=True, exist_ok=True)
        self.session = datetime.now().strftime("%Y%m%d-%H%M")

        self.recorder = self._make_recorder()
        self.slot = slot
        self.active_model_id: str = ""
        self.compare_model_id: str = ""
        self.tune_proc: subprocess.Popen | None = None
        self.tune_thread: threading.Thread | None = None
        self._tune_log_lock = threading.Lock()
        self._lms_cache: tuple[float, bool] = (0.0, False)
        self.tune_log = self.lab_dir / "lab-tune.log"
        self.tune_started_at: float = 0.0
        self.tune_target_model: str = ""
        self.last_tune_ok: bool | None = None
        self._select_default_models()

    def _make_recorder(self) -> Recorder:
        q = pending(
            build_queue("onboard"),
            list_clips(self.root, participant=self.onboard_participant),
            self.session,
        )
        return Recorder(q, self.onboard_participant, self.session, self.root)

    def _models(self) -> list[dict[str, Any]]:
        return discover_models(self.participant, self.runs_dir, self.lab_dir)

    def _select_default_models(self) -> None:
        models = self._models()
        ids = [m["id"] for m in models]
        if self.active_model_id not in ids:
            self.active_model_id = ids[0] if ids else "untuned"
        if self.compare_model_id not in ids:
            baseline = next(
                (m["id"] for m in models if not m["is_lab"] and m["id"] != self.active_model_id and m["id"] != "untuned"),
                "untuned",
            )
            self.compare_model_id = baseline

    def _model_by_id(self, mid: str) -> dict[str, Any] | None:
        return next((m for m in self._models() if m["id"] == mid), None)

    @property
    def is_tuning(self) -> bool:
        proc_alive = self.tune_proc is not None and self.tune_proc.poll() is None
        thread_alive = self.tune_thread is not None and self.tune_thread.is_alive()
        return proc_alive or thread_alive

    def _lms_ready_cached(self) -> bool:
        now = time.monotonic()
        if now - self._lms_cache[0] > 5.0:
            self._lms_cache = (now, _check_lms_model())
        return self._lms_cache[1]

    def _check_tune_finished(self) -> None:
        if self.tune_proc is not None and self.tune_proc.poll() is not None:
            ok = self.tune_proc.returncode == 0
            self.last_tune_ok = ok
            self.tune_proc = None
            if ok and self.tune_target_model:
                if self.slot is not None and self.slot.loaded_id == self.tune_target_model:
                    self.slot.loaded_id = None
                self.active_model_id = self.tune_target_model
        if self.tune_thread is not None and not self.tune_thread.is_alive():
            self.tune_thread = None
            if self.last_tune_ok and self.tune_target_model:
                if self.slot is not None:
                    self.slot.loaded_id = None
                self.active_model_id = self.tune_target_model

    def _speaker_clip_counts(self) -> dict[str, dict[str, int]]:
        counts: dict[str, dict[str, int]] = {}
        for who in ("p1", "p2"):
            clips = list_clips(self.root, participant=who)
            counts[who] = {
                "total": len(clips),
                "trainreq": sum(1 for c in clips if c.meta.get("kind") == "trainreq"),
            }
        return counts

    def state(self, message: str = "") -> dict[str, Any]:
        self._check_tune_finished()
        self._select_default_models()
        rec_state = self.recorder.state(message)
        onb_clips = list_clips(self.root, participant=self.onboard_participant, kind="onboard")
        onb_phrases = [c.meta["phrase"] for c in onb_clips]
        cov = coverage_report(onb_phrases, COMMANDS) if onb_phrases else {
            "viseme_fraction": 0.0, "visemes_covered": 0, "visemes_total": 14,
            "phoneme_fraction": 0.0, "phonemes_covered": 0, "phonemes_total": 39,
            "bigram_fraction": 0.0, "bigrams_covered": 0, "bigrams_total": 104,
            "estimated_seconds": 0.0,
        }
        models = self._models()
        onb_model_id = f"lab:{self.onboard_participant}-onboard"
        has_onboard_model = any(m["id"] == onb_model_id for m in models)
        speaker_counts = self._speaker_clip_counts()
        log_text = self.tune_log.read_text(errors="replace")[-4000:] if self.tune_log.exists() else ""
        return {
            "participant": self.participant,
            "onboard_participant": self.onboard_participant,
            "onboard_model_id": onb_model_id if has_onboard_model else "",
            "onboard_saved": len(onb_clips),
            "onboard_total": len(UNIVERSAL_ONBOARDING_20),
            "existing_clips": speaker_counts.get(self.participant, {}).get("total", 0),
            "existing_trainreq": speaker_counts.get(self.participant, {}).get("trainreq", 0),
            "speaker_counts": speaker_counts,
            "coverage": cov,
            "recorder": rec_state,
            "models": models,
            "active_model": self.active_model_id,
            "compare_model": self.compare_model_id,
            "tuning": self.is_tuning,
            "tune_elapsed": round(time.time() - self.tune_started_at, 1) if self.is_tuning else 0.0,
            "tune_target": self.tune_target_model,
            "tune_ok": self.last_tune_ok,
            "tune_log": log_text,
            "lms_ready": self._lms_ready_cached(),
            "onboard_eval_prompts": list(ONBOARD_EVAL_PROMPTS),
            "models_test_prompts": list(MODELS_TEST_PROMPTS),
        }

    def set_onboard_profile(self, name: str) -> dict[str, Any]:
        if self.is_tuning:
            return self.state("Cannot switch onboarding profile while tuning is running.")
        clean = name.strip().lower()
        if not NAME.fullmatch(clean):
            return self.state("Profile name must be 1-20 characters of a-z, 0-9, and '-'.")
        self.onboard_participant = clean
        self.session = datetime.now().strftime("%Y%m%d-%H%M")
        self.recorder = self._make_recorder()
        return self.state(f"Switched onboarding profile to {clean}.")

    def start_tune(
        self,
        preset: str,
        include_trainreq: bool = False,
        participant: str | None = None,
        soup_seeds: int = 1,
    ) -> dict[str, Any]:
        if self.is_tuning:
            return self.state("Tuning is already running.")
        target_who = participant if (participant and NAME.fullmatch(participant)) else self.participant
        if preset == "onboard_new":
            onb_clips = list_clips(self.root, participant=self.onboard_participant, kind="onboard")
            if len(onb_clips) < 5:
                return self.state(f"Record at least 5 onboarding phrases first (currently {len(onb_clips)}).")
            who = self.onboard_participant
            mode = "fast"
            tag = "onboard"
            extra: list[str] = []
        elif preset == "fast_existing":
            who = target_who
            mode = "fast"
            tag = "fast"
            extra = []
        elif preset == "frontier_full":
            who = target_who
            mode = "full"
            tag = "frontier"
            extra = []
            if include_trainreq:
                extra.append("--include-trainreq")
            if soup_seeds > 1:
                extra.extend(["--soup-seeds", str(int(soup_seeds))])
        else:
            return self.state(f"Unknown preset: {preset}")

        self.tune_target_model = f"lab:{who}-{tag}"
        self.tune_started_at = time.time()
        self.last_tune_ok = None

        # Fast mode runs IN-PROCESS reusing the already-loaded models (saves ~6s cold start + 2GB SSD reload!)
        if mode == "fast" and isinstance(self.slot, ModelSlot):
            self.tune_log.write_text(f"[fast_tune:fast] Starting warm in-process tune on {who}...\n")
            slot = self.slot

            def _append_log(msg: str) -> None:
                with self._tune_log_lock:
                    with self.tune_log.open("a") as fh:
                        fh.write(msg + "\n")

            def _worker() -> None:
                try:
                    slot.loaded_id = None
                    auto_pair = (slot.auto, slot.auto_base) if (slot.auto is not None and slot.auto_base is not None) else None
                    tune_personal_fast(
                        who,
                        self.root,
                        out_dir=self.lab_dir,
                        mode="fast",
                        tag=tag,
                        chaplin_pair=(slot.chaplin, slot.chap_base),
                        auto_pair=auto_pair,
                        progress_cb=_append_log,
                    )
                    slot.loaded_id = None
                    self.last_tune_ok = True
                except Exception as exc:
                    import traceback
                    _append_log(f"[fast_tune:error] {exc}\n{traceback.format_exc()}")
                    self.last_tune_ok = False

            self.tune_thread = threading.Thread(target=_worker, daemon=True)
            self.tune_thread.start()
            return self.state(f"Started warm fast tuning (~22s) -> {who}-{tag}...")

        cmd = [
            sys.executable, "-u", "-m", "silent_dive.fast_tune",
            "--participant", who,
            "--root", str(self.root),
            "--out-dir", str(self.lab_dir),
            "--mode", mode,
            "--tag", tag,
            *extra,
        ]
        with self.tune_log.open("w") as out:
            self.tune_proc = subprocess.Popen(cmd, stdout=out, stderr=out)
        return self.state(f"Started {preset} tuning ({mode} mode -> {who}-{tag})...")

    def reset_onboard(self) -> dict[str, Any]:
        if self.is_tuning:
            return self.state("Cannot reset while tuning is running.")
        for c in list_clips(self.root, participant=self.onboard_participant, kind="onboard"):
            c.delete()
        self.session = datetime.now().strftime("%Y%m%d-%H%M")
        self.recorder = self._make_recorder()
        return self.state("Cleared previous onboarding clips. Ready for a fresh 20-sentence run.")

    def select_models(self, active_id: str, compare_id: str = "") -> dict[str, Any]:
        ids = {m["id"] for m in self._models()}
        if active_id in ids:
            self.active_model_id = active_id
        if compare_id == "" or compare_id in ids:
            self.compare_model_id = compare_id
        return self.state()

    def read_video(
        self,
        video: bytes,
        *,
        active_model_id: str | None = None,
        compare_model_id: str | None = None,
        reference: str = "",
        use_gnmt: bool = True,
        use_llm: bool = False,
        compare: bool = False,
        beam_size: int = 15,
    ) -> dict[str, Any]:
        if self.slot is None:
            raise ValueError("Models are not loaded.")
        if self.is_tuning:
            raise ValueError("Fast tuning is in progress (~22s) — wait a few seconds for it to finish.")
        t0 = time.perf_counter()
        frames, times = decode(video)
        crops = mouth(frames, times)
        track_s = round(time.perf_counter() - t0, 2)

        wanted_primary = active_model_id or self.active_model_id
        spec = self._model_by_id(wanted_primary) or self._model_by_id("untuned")
        assert spec is not None
        self.slot.load(spec)
        primary = self.slot.decode_crops(crops, beam_size=beam_size, use_gnmt=use_gnmt, use_llm=use_llm)
        primary["model_label"] = spec["label"]
        primary["track_seconds"] = track_s
        if reference.strip():
            primary["score"] = score_phrase(reference, primary["text"])

        cmp_out = None
        wanted_cmp = compare_model_id if compare_model_id is not None else self.compare_model_id
        if compare and wanted_cmp and wanted_cmp != spec["id"]:
            cspec = self._model_by_id(wanted_cmp)
            if cspec is not None:
                self.slot.load(cspec)
                cmp_out = self.slot.decode_crops(crops, beam_size=beam_size, use_gnmt=False, use_llm=False)
                cmp_out["model_label"] = cspec["label"]
                if reference.strip():
                    cmp_out["score"] = score_phrase(reference, cmp_out["text"])
                self.slot.load(spec)

        return {
            "primary": primary,
            "compare": cmp_out,
            "reference": reference.strip(),
            "frames": int(len(crops)),
        }


def make_server(
    app: OnboardLabApp,
    tracker,
    port: int,
    *,
    default_page: str = "onboard_lab.html",
    onboard_port: int | None = None,
    models_port: int | None = None,
    lock: threading.Lock | None = None,
    tracking_lock: threading.Lock | None = None,
) -> ThreadingHTTPServer:
    from mediapipe.tasks.python import vision

    lips = sorted({c.start for c in vision.FaceLandmarksConnections.FACE_LANDMARKS_LIPS})
    shared_lock = lock or threading.Lock()
    shared_track = tracking_lock or threading.Lock()
    page_data = {
        "participant": app.participant,
        "onboard_participant": app.onboard_participant,
        "onboard_url": f"http://localhost:{onboard_port}" if onboard_port else "/onboard",
        "models_url": f"http://localhost:{models_port}" if models_port else "/models",
    }

    class Handler(LocalHandler):
        def do_GET(self):
            if not self.ours():
                return self.reply(403, b"forbidden", "text/plain")
            path = urllib.parse.urlsplit(self.path).path
            if path == "/":
                return self.reply_page(default_page, page_data)
            if path == "/onboard":
                return self.reply_page("onboard_lab.html", page_data)
            if path == "/models":
                return self.reply_page("models_lab.html", page_data)
            if path == "/state":
                with shared_lock:
                    return self.reply_json(200, app.state())
            return self.reply(404, b"not found", "text/plain")

        def do_POST(self):
            body = self.body()
            if body is None:
                return self.reply_json(400, {"error": "Bad request."})
            split = urllib.parse.urlsplit(self.path)
            action = split.path.lstrip("/")
            query = split.query

            if action == "track":
                try:
                    with shared_track:
                        pts = tracker(decode(body)[0][0], time.monotonic())[lips]
                except ValueError:
                    return self.reply_json(400, {"message": "Bad picture."})
                return self.reply_json(200, {"lips": pts.tolist() if np.isfinite(pts).all() else []})

            if action in ("noise", "take", "skip", "redo") and query.isdecimal():
                with shared_lock:
                    rec_out = app.recorder.act(action, int(query), body)
                    return self.reply_json(200, app.state(rec_out.get("message", "")))

            if action == "reset":
                with shared_lock:
                    return self.reply_json(200, app.reset_onboard())

            if action == "profile":
                try:
                    req = json.loads(body.decode() or "{}")
                except ValueError:
                    return self.reply_json(400, {"error": "Invalid JSON."})
                with shared_lock:
                    return self.reply_json(200, app.set_onboard_profile(req.get("name", "")))

            if action == "tune":
                try:
                    req = json.loads(body.decode() or "{}")
                except ValueError:
                    return self.reply_json(400, {"error": "Invalid JSON."})
                with shared_lock:
                    return self.reply_json(
                        200,
                        app.start_tune(
                            req.get("preset", "onboard_new"),
                            include_trainreq=bool(req.get("include_trainreq", False)),
                            participant=req.get("participant"),
                            soup_seeds=int(req.get("soup_seeds", 1)),
                        ),
                    )

            if action == "select_model":
                try:
                    req = json.loads(body.decode() or "{}")
                except ValueError:
                    return self.reply_json(400, {"error": "Invalid JSON."})
                with shared_lock:
                    return self.reply_json(200, app.select_models(req.get("active", ""), req.get("compare", "")))

            if action == "read":
                qs = urllib.parse.parse_qs(query)
                get1 = lambda k, d="": qs.get(k, [d])[0]
                use_gnmt = get1("gnmt", "1") == "1"
                use_llm = get1("llm", "0") == "1"
                do_cmp = get1("cmp", "0") == "1"
                beam = max(5, min(40, int(get1("beam", "15"))))
                active_id = get1("model", "") or None
                compare_id = get1("compare_model", "") or None
                ref_text = get1("ref", "")
                try:
                    with shared_lock:
                        out = app.read_video(
                            body,
                            active_model_id=active_id,
                            compare_model_id=compare_id,
                            reference=ref_text,
                            use_gnmt=use_gnmt,
                            use_llm=use_llm,
                            compare=do_cmp,
                            beam_size=beam,
                        )
                    return self.reply_json(200, out)
                except ValueError as e:
                    return self.reply_json(422, {"error": str(e)})
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    return self.reply_json(500, {"error": f"Decode error: {e}"})

            return self.reply_json(404, {"error": f"Unknown action: {action}"})

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def build_model_slot() -> ModelSlot:
    torch.set_num_threads(6)
    chap = Chaplin("cpu")
    chap_base = {k: v.detach().cpu().clone() for k, v in chap.model.state_dict().items()}
    auto = auto_base = None
    if (WEIGHTS / "auto_avsr.pth").exists():
        auto = load_autoavsr_in_chaplin(None, device="cpu")
        auto_base = {k: v.detach().cpu().clone() for k, v in auto.model.state_dict().items()}
    return ModelSlot(chap, chap_base, auto, auto_base)


def main(argv=None) -> None:
    def _name(v: str) -> str:
        if not NAME.fullmatch(v):
            raise argparse.ArgumentTypeError("use 1-20 of a-z, 0-9 and '-'")
        return v

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--participant", default="p1", type=_name)
    ap.add_argument("--port", type=int, default=8768, help="Port for Website 1: 1.5-Min Onboarding Studio & Accuracy Check")
    ap.add_argument("--models-port", type=int, default=8769, help="Port for Website 2: Best Weights Tester (p1 & p2)")
    a = ap.parse_args(argv)

    print("Loading Chaplin + Auto-AVSR on CPU (shared by both web apps)...", flush=True)
    slot = build_model_slot()
    app = OnboardLabApp(a.participant, slot=slot)
    shared_lock = threading.Lock()
    shared_track = threading.Lock()
    from .track import Tracker

    with Tracker() as tracker:
        srv_onboard = make_server(
            app, tracker, a.port,
            default_page="onboard_lab.html",
            onboard_port=a.port,
            models_port=a.models_port,
            lock=shared_lock,
            tracking_lock=shared_track,
        )
        srv_models = make_server(
            app, tracker, a.models_port,
            default_page="models_lab.html",
            onboard_port=a.port,
            models_port=a.models_port,
            lock=shared_lock,
            tracking_lock=shared_track,
        )
        t_models = threading.Thread(target=srv_models.serve_forever, daemon=True)
        t_models.start()
        print(f"Website 1 (Onboarding & Quality Check): http://localhost:{a.port}", flush=True)
        print(f"Website 2 (Best Weights Tester p1/p2):  http://localhost:{a.models_port}", flush=True)
        try:
            srv_onboard.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.")
        finally:
            srv_models.shutdown()
            srv_models.server_close()
            srv_onboard.server_close()


if __name__ == "__main__":
    main()
