"""Step 3: do two tuned models together read unseen phrases better than one? Loop: plan/loops/step-3-pair-cv.md

    uv run python -m silent_dive.pair_cv [--participants p1 p2] [--smoke] [--seed 0] [--resume] [--out NAME.md] [--force]

For each person and each of the five phrase folds, Chaplin and Auto-AVSR are both tuned on that person's takes of the
other four folds (tune.py's recipe). That person's mouthed commands of the fold are then read three ways:

    chaplin    Chaplin alone: the best beam search reading, as tune.py and pooled.py score it
    auto_avsr  Auto-AVSR alone: the same, from its own beam search
    together   pair.read_together, as the app uses it

Processes, because the upstream packages clash (see models.py): this one trains Chaplin on the GPU, a second trains
Auto-AVSR on the GPU, one after the other. A reader holds Chaplin on the CPU and starts pair.py's helper, which holds
Auto-AVSR. The tuned models contain faces: they sit in a temporary folder inside runs/ and are deleted once read.
Readings are saved after each person's fold, so after a crash the same command with --resume goes on from the first
fold that is not finished for everyone.
"""

import argparse
import json
import multiprocessing
import resource
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median

import torch

from . import RECORDINGS, RUNS, WEIGHTS, pair, pooled, tune
from .baseline import wilson
from .clip import Clip, list_clips
from .models import DEVICE, AutoAvsr, Chaplin
from .pooled import MIN_GAIN, check_split, split, systems_of, target
from .rank import LipRanker
from .score import commands_for, mac, record, word_accuracy

SYSTEMS = ("chaplin", "auto_avsr", "together")
THREADS = 4  # per reading process, as in tune.py

_tuner = None  # (Auto-AVSR, its untuned weights), set in its training process only
_reader = None  # Chaplin, set in the reader process only


def _load_tuner(epochs: int) -> None:
    global _tuner
    tune.EPOCHS = epochs  # a spawned process imports tune.py afresh, so --smoke's change must be passed on
    model = AutoAvsr()
    _tuner = model, {k: v.clone() for k, v in model.model.state_dict().items()}


def _tune_helper(fit: list[Clip], seed: int, path: Path) -> tuple[float, float]:
    """Tune Auto-AVSR and save the tuned part. Returns (seconds, GPU GB)."""
    t = time.time()
    torch.save(tune.train(*_tuner, fit, seed), path)
    return time.time() - t, _free_gpu()


def _free_gpu() -> float:
    """GB the GPU held. Hands it back, so the two training processes do not both keep their peak."""
    if DEVICE != "mps":
        return 0.0
    gb = torch.mps.driver_allocated_memory() / 1e9
    torch.mps.empty_cache()
    return gb


def _read_alone(crops) -> str:
    """Runs in pair.py's helper process."""
    return pair._helper.read(crops)


def _read_three_ways(weights: Path, helper_weights: Path, clips: list[Clip], commands: list[str]) -> dict:
    """Runs in the reader process. System -> clip id -> record; "order" is the commands, best first."""
    global _reader
    if _reader is None:
        torch.set_num_threads(THREADS)
        _reader = Chaplin()
    _reader.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=False)
    ranker, out = LipRanker(_reader, float("-inf"), commands), {s: {} for s in SYSTEMS}
    with pair.start_helper(helper_weights) as helper:
        helper.submit(torch.set_num_threads, THREADS).result()
        for c in clips:
            crops = c.mouth()
            mine = record(_reader, c, commands)
            out["chaplin"][c.id] = mine | {"order": [p for p, _ in mine["ranked"]]}
            t = time.perf_counter()
            text = helper.submit(_read_alone, crops).result()
            out["auto_avsr"][c.id] = {"text": text, "seconds": time.perf_counter() - t}
            t = time.perf_counter()
            texts = pair.read_together(ranker, helper, crops)  # the app's API: free texts, best first
            ranked, _ = pair.rank_together(ranker, helper, crops, commands)  # the commands, best first by both models
            text, order = (texts[0] if texts else ""), [p for p, _ in ranked]
            out["together"][c.id] = {"text": text, "seconds": time.perf_counter() - t, "order": order}
    return out


class Trainer(pooled.Trainer):
    """pooled.py's trainer for Chaplin, plus a second process that trains Auto-AVSR."""

    def __init__(self, clips: dict[str, list[Clip]], seed: int, tmp: Path, readers: ProcessPoolExecutor, folder: Path,
                 tuner: ProcessPoolExecutor):
        super().__init__(clips, seed, tmp, readers, folder)
        self.tuner = tuner

    def run_fold(self, fold: int) -> None:
        for who, cs in self.clips.items():
            fit, test = split(cs, fold)
            paths = [self.tmp / f"{system}-{who}-{fold}.pth" for system in SYSTEMS[:2]]
            torch.save(self.train(f"chaplin {who}", fold, fit), paths[0])  # checks the split first
            _free_gpu()

            check_split(fit, [c for other in self.clips.values() for c in split(other, fold)[1]])
            self.checked[fold] += 1
            seconds, gb = self.tuner.submit(_tune_helper, fit, self.seed, paths[1]).result()
            self.gpu_gb = max(self.gpu_gb, gb)
            print(f"fold {fold + 1}: auto_avsr {who} trained on {len(fit)} clips in {seconds:.0f} s", flush=True)

            for system in SYSTEMS:
                self.counts[f"{system}-{who}"][fold] = str(len(fit))
            job = self.readers.submit(_read_three_ways, *paths, target(test), commands_for(cs))
            self.waiting.append((paths, who, job))
            self.collect(wait=False)

    def collect(self, wait: bool) -> None:
        """Save finished readings and delete their weights."""
        left = []
        for paths, who, job in self.waiting:
            if not wait and not job.done():
                left.append((paths, who, job))
                continue
            for system, records in job.result().items():
                self.records[f"{system}-{who}"] |= records
                self.save(f"{system}-{who}")
            for path in paths:
                path.unlink()
        self.waiting = left

    def resume(self, folds: range) -> list[int]:
        """Load the folds that everyone has finished, and return them. Half-finished folds are run again."""
        saved = {}
        for system in systems_of(SYSTEMS, list(self.clips)):
            path = self.folder / f"{system}.json"
            saved[system] = json.loads(path.read_text()) if path.exists() else {"settings": self.settings, "clips": {}}
            if saved[system]["settings"] != self.settings:
                sys.exit(f"Cannot resume: {path} was made with other settings or clips.\n"
                         f"  saved: {saved[system]['settings']}\n  now:   {self.settings}")
        done = []
        for fold in folds:
            ids = {s: [c.id for c in target(split(self.clips[s.split("-", 1)[1]], fold)[1])] for s in saved}
            if not all(i in saved[s]["clips"] for s in saved for i in ids[s]):
                continue
            done.append(fold)
            for s, old in saved.items():
                self.records[s] |= {i: old["clips"][i] for i in ids[s]}
                self.counts[s][fold] = old["counts"][str(fold)]
                self.checked[fold] = max(self.checked[fold], old["checked"][str(fold)])
        return done


def verdict(acc: dict[str, float], people: list[str]) -> str:
    """The loop file's check 1. acc: system, such as "together-p1" -> share of words right."""
    if not people or any(f"{s}-{who}" not in acc for s in ("chaplin", "together") for who in people):
        return "Check 1: NOT RUN. It needs Chaplin alone and the pair for every person in the same run."
    gains = {who: round(100 * (acc[f"together-{who}"] - acc[f"chaplin-{who}"]), 6) for who in people}
    mean = round(sum(gains.values()) / len(gains), 6)
    ok = mean >= MIN_GAIN and min(gains.values()) >= 0
    each = ", ".join(f"{who} {g:+.1f}" for who, g in gains.items())
    return (f"Check 1: {'PASS' if ok else 'FAIL'}. Together minus Chaplin alone: {mean:+.1f} points on average ({each}). "
            f"Needs at least +{MIN_GAIN:.1f} on average and nobody below 0.")


def gain_ranges(clips: dict[str, list[Clip]], records: dict) -> str:
    """pooled.py's paired bootstrap, which takes the gain of its arm B over its arm A."""
    arms = {"A": "chaplin", "B": "together"}
    return pooled.gain_ranges(clips, {f"{arm}-{who}": records[f"{s}-{who}"] for arm, s in arms.items() for who in clips})


def results(clips: dict[str, list[Clip]], records: dict, counts: dict, notes: list[str], checked: int, expected: int,
            smoke: bool = False) -> str:
    def rate(group, recs, top):
        if "order" not in recs[group[0].id]:
            return "-"
        r = wilson(sum(c.meta["phrase"] in recs[c.id]["order"][:top] for c in group), len(group))
        return f"{r['rate']:.0%} ({r['n']}/{r['N']}, {r['ci95'][0]:.0%} to {r['ci95'][1]:.0%})"

    lines = [f"# Two tuned models together ({time.strftime('%Y-%m-%d %H:%M')})", "", *notes, "",
             "| Person | Read by | Clips | Words right (95% range) | Right first | Right in top 3 | Seconds per clip, median "
             "| Training clips per fold |", "|---|---|---|---|---|---|---|---|"]
    accuracy = {}
    for who, cs in clips.items():
        for system in SYSTEMS:
            name, recs = f"{system}-{who}", records[f"{system}-{who}"]
            group = [c for c in target(cs) if c.id in recs]
            acc, low, high = word_accuracy([(c.meta["phrase"], recs[c.id]["text"]) for c in group])
            accuracy[name] = acc
            lines.append(f"| {who} | {system} | {len(group)} | **{acc:.1%}** ({low:.1%} to {high:.1%}) | {rate(group, recs, 1)} "
                         f"| {rate(group, recs, 3)} | {median(recs[c.id]['seconds'] for c in group):.1f} "
                         f"| {', '.join(n for _, n in sorted(counts[name].items()))} |")
    split_check = (f"Check 2: PASS, {checked} training sets checked: no test phrase in any of them." if checked == expected
                   else f"Check 2: FAIL, {checked} training sets checked, {expected} expected.")
    return "\n".join([*lines, "", "SMOKE RUN, does not count: " * smoke + verdict(accuracy, list(clips)), "",
                      gain_ranges(clips, records), "", split_check, ""])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--participants", nargs="+", default=["p1", "p2"])
    ap.add_argument("--root", type=Path, default=RECORDINGS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="1 fold, 2 epochs, a few clips: proves it runs, numbers mean nothing")
    ap.add_argument("--resume", action="store_true", help="skip the folds an interrupted run finished")
    ap.add_argument("--out", default="pair-cv-results.md", metavar="NAME.md",
                    help="results file in runs/. Its readings go in a folder named after it")
    ap.add_argument("--force", action="store_true", help="replace existing results and readings")
    a = ap.parse_args()
    people = list(dict.fromkeys(a.participants))
    if Path(a.out).name != a.out or not a.out.endswith(".md"):
        sys.exit("--out is a file name ending in .md, without a folder.")
    if not (WEIGHTS / "auto_avsr.pth").exists():
        sys.exit("weights/auto_avsr.pth is missing (scripts/setup.sh fetches it).")
    clips = {who: [c for c in list_clips(a.root, participant=who) if c.meta["kind"] not in ("demo", "live", "request", "trainreq")] for who in people}
    folds, out = range(5), RUNS
    if a.smoke:
        tune.EPOCHS, folds, out = 2, range(1), RUNS / "smoke"
        clips = {who: [c for c in cs if c.meta["kind"] == "command" and c.meta["phrase"] in pooled.SMOKE_PHRASES]
                 for who, cs in clips.items()}
    for who, cs in clips.items():
        if any(not target(split(cs, f)[1]) or not split(cs, f)[0] for f in folds):
            sys.exit(f"{who} has no mouthed commands to test, or nothing to train on, in some fold.")

    report = out / a.out
    folder = out / f"{report.stem}-readings"  # not runs/readings: score.py reads everything in there
    if not a.force and not a.smoke:  # smoke numbers mean nothing, so they may be replaced
        old = [p for p in (folder / f"{s}.json" for s in systems_of(SYSTEMS, people)) if p.exists()]
        if report.exists():
            sys.exit(f"{report} exists. Give another --out name, or --force to replace it.")
        if old and not a.resume:
            sys.exit(f"{folder} has readings of an earlier run ({old[0].name}, ...). "
                     "Use --resume to go on from them, another --out name, or --force to replace them.")

    began = time.time()
    for cs in clips.values():
        for c in cs:
            c.mouth()  # cached now, so no two processes write the same crop file at once
    folder.mkdir(parents=True, exist_ok=True)
    spawn = multiprocessing.get_context("spawn")
    # One reader: with its helper and the two trainers that is four models, enough for 24 GB.
    readers, tuner = ProcessPoolExecutor(1, spawn), ProcessPoolExecutor(1, spawn, _load_tuner, (tune.EPOCHS,))
    with tempfile.TemporaryDirectory(dir=out, prefix="pair-cv-") as tmp, readers, tuner:
        trainer = Trainer(clips, a.seed, Path(tmp), readers, folder, tuner)
        done = trainer.resume(folds) if a.resume else []
        if a.resume:
            print(f"resuming: {len(done)} of {len(folds)} folds already read", flush=True)
        for fold in folds:
            if fold not in done:
                trainer.run_fold(fold)
        trainer.collect(wait=True)
    for system in systems_of(SYSTEMS, people):
        tested = {c.id for f in folds for c in target(split(clips[system.split("-", 1)[1]], f)[1])}
        if trainer.records[system].keys() != tested:
            raise RuntimeError(f"{system}: the readings do not match the test clips")

    peak = lambda who: resource.getrusage(who).ru_maxrss / 1e9
    notes = [f"Mac: {mac()}, training on {DEVICE}, reading on the CPU. Seed: {a.seed}. "
             f"{tune.EPOCHS} epochs, learning rate {tune.LR}, {len(folds)} fold(s). These hold for every row.", "",
             f"Took {(time.time() - began) / 60:.1f} min. Peak memory: main process {peak(resource.RUSAGE_SELF):.1f} GB, "
             f"largest other process {peak(resource.RUSAGE_CHILDREN):.1f} GB, GPU {trainer.gpu_gb:.1f} GB in one process. "
             "Seconds per clip were measured while the GPU was often training; the pair's time covers both beam searches and "
             "the cross-judging, so it is not the other rows' time doubled.", "",
             "Measured on each person's mouthed commands, in 5 folds: every held-out phrase was unseen by both models "
             "(each tuned on the other four folds, aloud and mouthed takes). 'Together' is pair.py's reading: each model "
             "proposes its 5 best texts, both score all of them, the highest sum wins."]
    if done:
        notes += ["", f"Resumed: {len(done)} of {len(folds)} folds came from an earlier run, whose time and memory are "
                      "not in the line above."]
    if a.smoke:
        notes += ["", "**SMOKE RUN: these numbers mean nothing.**"]
    text = results(clips, trainer.records, trainer.counts, notes, sum(trainer.checked.values()),
                   2 * len(folds) * len(people), a.smoke)
    report.write_text(text)
    print(text + f"saved {report}")


if __name__ == "__main__":
    main()
