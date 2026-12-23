"""Step 5: held-out readings over the live program's own command list. Loop: plan/loops/step-5-live-rule.md

    uv run python -m silent_dive.live_cv [--participants p1 p2] [--smoke] [--seed 0] [--resume] [--out NAME] [--force]

For each person and each of the five phrase folds, Chaplin and Auto-AVSR are both tuned on that person's takes of the
other four folds (pair_cv.py's recipe and processes). The pair then reads the fold's mouthed commands, off-list phrases
and idle takes as live.py does, picking from actions.vocabulary(). No threshold is applied and no score is printed:
live_rule.py judges the saved readings.

Readings go to runs/NAME/live-<person>.json after each person's fold, so after a crash the same command with --resume
goes on from there. The tuned models contain faces: they sit in a temporary folder inside runs/ and are deleted once read.
"""

import argparse
import hashlib
import json
import multiprocessing
import os
import resource
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from . import RECORDINGS, RUNS, WEIGHTS, actions, pair, pair_cv, pooled, tune
from .clip import Clip, list_clips
from .models import DEVICE, Chaplin
from .phrases import COMMANDS
from .pooled import check_split, split
from .rank import LipRanker, score_commands
from .score import mac, phrase_fold

FOLDER = "live-cv-readings"  # in runs/, or in runs/smoke/ for --smoke
MODELS = ("chaplin", "auto_avsr")

_reader = None  # Chaplin, set in the reader process only


def candidates() -> list[str]:
    """The live program's list, plus the recorded commands it lacks, so every target can be picked."""
    return list(dict.fromkeys([*actions.vocabulary(), *COMMANDS]))


def fingerprint(commands: list[str]) -> str:
    return hashlib.sha256("\n".join(commands).encode()).hexdigest()[:16]


def held_out(clips: list[Clip]) -> list[Clip]:
    """The clips to read: mouthed commands, off-list phrases and idle takes."""
    return [c for c in clips if (c.meta["kind"], c.meta["mode"]) == ("command", "mouthed")
            or c.meta["kind"] in ("offlist", "idle")]


def file_of(folder: Path, who: str) -> Path:
    return folder / f"live-{who}.json"


def _read_live(weights: Path, helper_weights: Path, clips: list[Clip], commands: list[str]) -> dict:
    """Runs in the reader process. Clip id -> record. The first two steps are web.closest's, without its threshold."""
    global _reader
    if _reader is None:
        torch.set_num_threads(pair_cv.THREADS)
        _reader = Chaplin()
    _reader.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=False)
    ranker, out = LipRanker(_reader, float("-inf"), commands), {}
    with pair.start_helper(helper_weights) as helper:
        helper.submit(torch.set_num_threads, pair_cv.THREADS).result()
        for c in clips:
            crops, t = c.mouth(), time.perf_counter()
            together, free = pair.rank_together(ranker, helper, crops, commands)
            rough = _reader.greedy(_reader.encode(crops))
            seconds = time.perf_counter() - t
            alone, _ = score_commands(_reader, crops, commands)
            out[c.id] = {"kind": c.meta["kind"], "phrase": c.meta["phrase"], "together": together, "free": free,
                         "alone": alone, "rough": rough, "seconds": seconds}
    return out


class Trainer(pooled.Trainer):
    """pooled.py's trainer for Chaplin, plus pair_cv.py's process for Auto-AVSR. Saves one file per person."""

    def __init__(self, clips: dict[str, list[Clip]], seed: int, tmp: Path, readers: ProcessPoolExecutor, folder: Path,
                 tuner: ProcessPoolExecutor, commands: list[str]):
        super().__init__(clips, seed, tmp, readers, folder)
        self.tuner, self.commands = tuner, commands
        self.settings |= {"candidates": len(commands), "candidates_hash": fingerprint(commands)}
        self.folds = {who: {} for who in clips}  # person -> fold, as text -> what its two models were trained on

    def run(self, who: str, fold: int) -> None:
        """Train both models for one person's fold and queue the reading."""
        fit, test = split(self.clips[who], fold)
        before = self.checked[fold]
        paths = [self.tmp / f"{system}-{who}-{fold}.pth" for system in MODELS]
        torch.save(self.train(f"chaplin {who}", fold, fit), paths[0])  # checks the split first
        pair_cv._free_gpu()

        check_split(fit, [c for cs in self.clips.values() for c in split(cs, fold)[1]])
        self.checked[fold] += 1
        seconds, gb = self.tuner.submit(pair_cv._tune_helper, fit, self.seed, paths[1]).result()
        self.gpu_gb = max(self.gpu_gb, gb)
        print(f"fold {fold + 1}: auto_avsr {who} trained on {len(fit)} clips in {seconds:.0f} s", flush=True)

        about = {"training_clips": len(fit), "training_phrases": sorted({c.meta["phrase"] for c in fit}),
                 "splits_checked": self.checked[fold] - before}
        job = self.readers.submit(_read_live, *paths, held_out(test), self.commands)
        self.waiting.append((paths, who, fold, about, job))
        self.collect(wait=False)

    def collect(self, wait: bool) -> None:
        """Save finished readings and delete their weights."""
        left = []
        for paths, who, fold, about, job in self.waiting:
            if not wait and not job.done():
                left.append((paths, who, fold, about, job))
                continue
            self.records[who] |= job.result()
            self.folds[who][str(fold)] = about
            self.save(who)
            for path in paths:
                path.unlink()
        self.waiting = left

    def save(self, who: str) -> None:
        path = file_of(self.folder, who)
        part = path.with_suffix(".part")  # renamed when complete, so a crash never leaves half a file
        part.write_text(json.dumps({"settings": self.settings, "made": {"mac": mac(), "trained_on": DEVICE,
                                                                        "saved": time.strftime("%Y-%m-%d %H:%M")},
                                    "folds": self.folds[who], "clips": self.records[who]}))
        os.replace(part, path)

    def resume(self, folds: range) -> set[tuple[str, int]]:
        """Load the (person, fold) pairs already read, and return them."""
        done = set()
        for who, cs in self.clips.items():
            path = file_of(self.folder, who)
            if not path.exists():
                continue
            old = json.loads(path.read_text())
            if old["settings"] != self.settings:
                sys.exit(f"Cannot resume: {path} was made with other settings, clips or installed apps.\n"
                         f"  saved: {old['settings']}\n  now:   {self.settings}")
            for fold in folds:
                ids = [c.id for c in held_out(split(cs, fold)[1])]
                if str(fold) in old["folds"] and all(i in old["clips"] for i in ids):
                    self.records[who] |= {i: old["clips"][i] for i in ids}
                    self.folds[who][str(fold)] = old["folds"][str(fold)]
                    done.add((who, fold))
        return done


def smoke_clips(clips: list[Clip], folds: range) -> list[Clip]:
    """A few commands, and one off-list phrase and one idle take from the folds that will run."""
    few = [c for c in clips if c.meta["kind"] == "command" and c.meta["phrase"] in pooled.SMOKE_PHRASES]
    for kind in ("offlist", "idle"):
        few += [c for c in clips if c.meta["kind"] == kind and phrase_fold(c.meta["phrase"]) in folds][:1]
    return few


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--participants", nargs="+", default=["p1", "p2"])
    ap.add_argument("--root", type=Path, default=RECORDINGS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="2 folds, 2 epochs, a few clips: proves it runs, numbers mean nothing")
    ap.add_argument("--resume", action="store_true", help="skip what an interrupted run finished")
    ap.add_argument("--out", default=FOLDER, metavar="NAME", help="readings folder in runs/")
    ap.add_argument("--force", action="store_true", help="delete these people's existing readings first")
    a = ap.parse_args()
    people = list(dict.fromkeys(a.participants))
    if Path(a.out).name != a.out or a.out in ("", "..", "readings", "smoke"):
        sys.exit("--out is a plain folder name, and not 'readings' or 'smoke', which other scripts use.")
    if a.resume and a.force:
        sys.exit("--resume keeps the old readings and --force deletes them: give one.")
    if not (WEIGHTS / "auto_avsr.pth").exists():
        sys.exit("weights/auto_avsr.pth is missing (scripts/setup.sh fetches it).")
    clips = {who: [c for c in list_clips(a.root, participant=who) if c.meta["kind"] not in ("demo", "live", "request", "trainreq")] for who in people}
    folds, out = range(5), RUNS
    if a.smoke:
        tune.EPOCHS, folds, out = 2, range(2), RUNS / "smoke"  # two folds: live_rule fits on one, scores on the other
        clips = {who: smoke_clips(cs, folds) for who, cs in clips.items()}
    for who, cs in clips.items():
        if any(not pooled.target(split(cs, f)[1]) or not split(cs, f)[0] for f in folds):
            sys.exit(f"{who} has no mouthed commands to test, or nothing to train on, in some fold.")
        if {c.meta["kind"] for c in held_out(cs)} != {"command", "offlist", "idle"}:
            sys.exit(f"{who} lacks mouthed commands, off-list phrases or idle takes.")

    folder = out / a.out
    old = [p for who in people if (p := file_of(folder, who)).exists()]
    if old and not (a.resume or a.force or a.smoke):  # smoke numbers mean nothing, so they may be replaced
        sys.exit(f"{folder} has readings of an earlier run ({old[0].name}, ...). "
                 "Use --resume to go on from them, another --out name, or --force to replace them.")
    if not a.resume:
        for path in old:  # now, or a crash would leave one person's old readings beside the other's new ones
            path.unlink()

    began, commands = time.time(), candidates()
    print(f"{len(commands)} candidate commands, fingerprint {fingerprint(commands)}", flush=True)
    for cs in clips.values():
        for c in cs:
            c.mouth()  # cached now, so no two processes write the same crop file at once
    folder.mkdir(parents=True, exist_ok=True)
    spawn = multiprocessing.get_context("spawn")
    # One reader: with its helper and the two trainers that is four models, enough for 24 GB.
    readers, tuner = ProcessPoolExecutor(1, spawn), ProcessPoolExecutor(1, spawn, pair_cv._load_tuner, (tune.EPOCHS,))
    with tempfile.TemporaryDirectory(dir=out, prefix="live-cv-") as tmp, readers, tuner:
        trainer = Trainer(clips, a.seed, Path(tmp), readers, folder, tuner, commands)
        done = trainer.resume(folds) if a.resume else set()
        if a.resume:
            print(f"resuming: {len(done)} of {len(folds) * len(people)} person-folds already read", flush=True)
        for fold in folds:
            for who in people:
                if (who, fold) not in done:
                    trainer.run(who, fold)
        trainer.collect(wait=True)
    for who, cs in clips.items():
        tested = {c.id for f in folds for c in held_out(split(cs, f)[1])}
        if trainer.records[who].keys() != tested:
            raise RuntimeError(f"{who}: the readings do not match the test clips")

    checked = sum(f["splits_checked"] for by_fold in trainer.folds.values() for f in by_fold.values())
    expected = len(MODELS) * len(folds) * len(people)
    if checked != expected:
        raise RuntimeError(f"{checked} training sets checked, {expected} expected")
    peak = lambda who: resource.getrusage(who).ru_maxrss / 1e9
    print(f"{checked} training sets checked: no held-out phrase in any of them.\n"
          f"{mac()}, trained on {DEVICE}, read on the CPU. Took {(time.time() - began) / 60:.1f} min. Peak memory: main "
          f"process {peak(resource.RUSAGE_SELF):.1f} GB, largest other process {peak(resource.RUSAGE_CHILDREN):.1f} GB, "
          f"GPU {trainer.gpu_gb:.1f} GB in one process.\n"
          f"saved {sum(map(len, trainer.records.values()))} readings in {folder}. "
          f"Next: uv run python -m silent_dive.live_rule{' --smoke' * a.smoke}")


if __name__ == "__main__":
    main()
