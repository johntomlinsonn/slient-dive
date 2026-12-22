"""Step 3: one pooled pair of models for both people. Loop: plan/loops/step-3-pooled-pair.md

    uv run python -m silent_dive.pooled_pair [--reuse-own] [--seed 0] [--smoke] [--resume] [--out NAME.md] [--force]

For each of the five phrase folds:

    own     for each person, Chaplin and Auto-AVSR tuned on that person's takes of the other four folds (pair_cv.py,
            unchanged: this half is the run that passed in step-3-pair-cv.md)
    pooled  Chaplin and Auto-AVSR tuned once on both people's takes of the other four folds

Each person's mouthed commands of the fold are read by their own pair and by the pooled pair, three ways each (Chaplin
alone, Auto-AVSR alone, together). The checks compare the 'together' readings, which is what the app uses.

With --reuse-own, the own pairs' readings come from step-3-pair-cv.md's saved run (runs/pair-cv-results-readings,
which must have the same seed, recipe and clips), and only the pooled pair is trained in every fold. The own pair is
retrained in one fold (--spot-fold, default the first) and its readings there must match the saved ones.

Before checks 1 and 2 are read, the own pair must reproduce step-3-pair-cv.md's result (sanity check): without
--reuse-own over all folds, with it on the spot-check fold. The tuned models
contain faces, the pooled ones both people's: they sit in a temporary folder inside runs/ and are deleted once read.
Readings are saved as each pair is read, so after a crash the same command with --resume goes on from the first fold
that is not finished for every system.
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

from . import RECORDINGS, RUNS, WEIGHTS, pair_cv, pooled, tune
from .baseline import wilson
from .clip import Clip, list_clips
from .models import DEVICE
from .pooled import check_split, split, systems_of, target
from .score import commands_for, mac, word_accuracy

MAX_LOSS = 3.0  # points, from the loop file. Agreed by Jack and Ahan before any run; only both together change it.
REPRODUCE = {"p1": 66.0, "p2": 78.5}  # step-3-pair-cv.md, 'together', seed 0
REPRODUCE_WITHIN = 1.0  # points
REPRODUCE_SEED = 0
REUSE = RUNS / "pair-cv-results-readings"
OWN = pair_cv.SYSTEMS
POOLED = tuple(f"pooled_{s}" for s in OWN)
SPOT = tuple(f"spot_{s}" for s in OWN)  # own pair retrained in the spot-check fold, when the rest is reused
ALL = OWN + POOLED


def _read_people(weights: Path, helper_weights: Path, jobs: list[tuple[str, list[Clip], list[str]]]) -> dict:
    """Runs in the reader process: one pooled pair reads each person's held-out clips. -> person -> system -> records."""
    return {who: pair_cv._read_three_ways(weights, helper_weights, clips, commands) for who, clips, commands in jobs}


class Trainer(pair_cv.Trainer):
    """pair_cv.py's trainer (own pairs), plus one pooled pair per fold. spot_fold set: own pairs are reused, and
    retrained only in that fold, as the spot check."""

    spot_fold: int | None = None

    def needed(self, fold: int) -> list[str]:
        """The systems this run trains and reads in that fold."""
        if self.spot_fold is None:
            return list(ALL)
        return list(POOLED) + (list(SPOT) if fold == self.spot_fold else [])

    def run_fold(self, fold: int) -> None:
        if self.spot_fold is None or fold == self.spot_fold:
            super().run_fold(fold)  # own pairs, one per person, exactly as pair_cv.py
            if self.spot_fold is not None:
                for who in self.clips:
                    for system in OWN:
                        self.counts[f"spot_{system}-{who}"][fold] = self.counts[f"{system}-{who}"][fold]
        both = [c for cs in self.clips.values() for c in split(cs, fold)[0]]
        tests = [c for cs in self.clips.values() for c in split(cs, fold)[1]]
        paths = [self.tmp / f"{system}-{fold}.pth" for system in POOLED[:2]]
        torch.save(self.train("chaplin pooled", fold, both), paths[0])  # checks the split first
        pair_cv._free_gpu()

        check_split(both, tests)
        self.checked[fold] += 1
        seconds, gb = self.tuner.submit(pair_cv._tune_helper, both, self.seed, paths[1]).result()
        self.gpu_gb = max(self.gpu_gb, gb)
        print(f"fold {fold + 1}: auto_avsr pooled trained on {len(both)} clips in {seconds:.0f} s", flush=True)

        for who in self.clips:
            for system in POOLED:
                self.counts[f"{system}-{who}"][fold] = str(len(both))
        jobs = [(who, target(split(cs, fold)[1]), commands_for(cs)) for who, cs in self.clips.items()]
        self.waiting.append((paths, None, self.readers.submit(_read_people, *paths, jobs)))
        self.collect(wait=False)

    def collect(self, wait: bool) -> None:
        """Save finished readings and delete their weights. `who` None marks a pooled pair, read for everyone."""
        left = []
        for paths, who, job in self.waiting:
            if not wait and not job.done():
                left.append((paths, who, job))
                continue
            found = job.result()
            own_prefix = "" if self.spot_fold is None else "spot_"
            people, prefix = ({who: found}, own_prefix) if who is not None else (found, "pooled_")
            for person, systems in people.items():
                for system, records in systems.items():
                    name = f"{prefix}{system}-{person}"
                    self.records[name] |= records
                    self.save(name)
            for path in paths:
                path.unlink()
        self.waiting = left

    def resume(self, folds: range) -> list[int]:
        """Load the folds that every system has finished, and return them. Half-finished folds are run again."""
        saved = {}
        names = sorted({n for fold in folds for n in self.needed(fold)})
        for system in systems_of(names, list(self.clips)):
            path = self.folder / f"{system}.json"
            saved[system] = json.loads(path.read_text()) if path.exists() else {"settings": self.settings, "clips": {}}
            if saved[system]["settings"] != self.settings:
                sys.exit(f"Cannot resume: {path} was made with other settings or clips.\n"
                         f"  saved: {saved[system]['settings']}\n  now:   {self.settings}")
        done = []
        for fold in folds:
            these = systems_of(self.needed(fold), list(self.clips))
            ids = {s: [c.id for c in target(split(self.clips[s.split("-", 1)[1]], fold)[1])] for s in these}
            if not all(i in saved[s]["clips"] for s in these for i in ids[s]):
                continue
            done.append(fold)
            for s in these:
                old = saved[s]
                self.records[s] |= {i: old["clips"][i] for i in ids[s]}
                self.counts[s][fold] = old["counts"][str(fold)]
                self.checked[fold] = max(self.checked[fold], old["checked"][str(fold)])
        return done

    def reuse(self, folder: Path, folds: range, smoke: bool = False) -> None:
        """Load the own pairs' saved readings. They must come from the same seed, recipe and clips."""
        for system in systems_of(OWN, list(self.clips)):
            path = folder / f"{system}.json"
            if not path.exists():
                sys.exit(f"Cannot reuse: {path} is missing.")
            old = json.loads(path.read_text())
            if old["settings"] != self.settings and not smoke:  # smoke numbers mean nothing
                sys.exit(f"Cannot reuse: {path} was made with other settings or clips.\n"
                         f"  saved: {old['settings']}\n  now:   {self.settings}")
            ids = {c.id for f in folds for c in target(split(self.clips[system.split("-", 1)[1]], f)[1])}
            if not smoke and not ids <= old["clips"].keys():
                sys.exit(f"Cannot reuse: {path} lacks readings of some test clips.")
            self.records[system] = {i: r for i, r in old["clips"].items() if i in ids}
            self.counts[system] = {int(f): n for f, n in old["counts"].items() if int(f) in folds}


def expected_checks(people: int, folds: int, own_folds: int | None = None) -> int:
    """Training sets check_split must pass in this run: two own models per person in each fold the own pair is
    trained (all folds, or the spot-check fold), and the two pooled models in every fold."""
    return 2 * people * (folds if own_folds is None else own_folds) + 2 * folds


def spot_check(clips: dict[str, list[Clip]], records: dict, fold: int) -> tuple[bool, str]:
    """The retrained own pair against the saved readings, on the spot-check fold's clips. (ok, line)."""
    parts, ok = [], True
    for who, cs in clips.items():
        group = target(split(cs, fold)[1])
        saved, again = records[f"together-{who}"], records.get(f"spot_together-{who}", {})
        if not group or any(c.id not in again or c.id not in saved for c in group):
            return False, f"Sanity check: FAIL, spot-check readings for {who} are missing."
        a = 100 * word_accuracy([(c.meta["phrase"], saved[c.id]["text"]) for c in group])[0]
        b = 100 * word_accuracy([(c.meta["phrase"], again[c.id]["text"]) for c in group])[0]
        same = sum(saved[c.id]["text"] == again[c.id]["text"] for c in group)
        ok = ok and abs(round(b - a, 6)) <= REPRODUCE_WITHIN
        parts.append(f"{who} {b:.1f}% retrained vs {a:.1f}% saved ({b - a:+.1f}; {same}/{len(group)} readings identical)")
    return ok, (f"Sanity check: {'PASS' if ok else 'FAIL'}. Own pair retrained in fold {fold + 1} against the reused "
                f"pair-cv readings, 'together': {', '.join(parts)}. Needs each within {REPRODUCE_WITHIN:.1f} point.")


def sanity(acc: dict[str, float], people: list[str], seed: int, smoke: bool) -> tuple[bool, str]:
    """The own pair must reproduce step-3-pair-cv.md. (ok, line). Not applicable runs are ok but say so."""
    if smoke:
        return True, "Sanity check: SKIPPED (smoke run)."
    if seed != REPRODUCE_SEED or any(who not in REPRODUCE for who in people):
        return True, f"Sanity check: NOT APPLICABLE (reference exists only for seed {REPRODUCE_SEED} and {sorted(REPRODUCE)})."
    if any(f"together-{who}" not in acc for who in people):
        return False, "Sanity check: FAIL, own pair readings are missing."
    diffs = {who: round(100 * acc[f"together-{who}"] - REPRODUCE[who], 6) for who in people}
    ok = all(abs(d) <= REPRODUCE_WITHIN for d in diffs.values())
    each = ", ".join(f"{who} {100 * acc[f'together-{who}']:.1f}% vs {REPRODUCE[who]:.1f}% ({d:+.1f})" for who, d in diffs.items())
    return ok, (f"Sanity check: {'PASS' if ok else 'FAIL'}. Own pair against step-3-pair-cv.md: {each}. "
                f"Needs each within {REPRODUCE_WITHIN:.1f} point.")


def verdict(acc: dict[str, float], top3: dict[str, int], people: list[str]) -> str:
    """The loop file's checks 1 and 2. acc: system -> share of words right; top3: system -> clips right in the top 3."""
    names = [f"{s}-{who}" for s in ("together", "pooled_together") for who in people]
    if not people or any(n not in acc or n not in top3 for n in names):
        return "Check 1: NOT RUN. Check 2: NOT RUN. They need the own and the pooled pair for every person."
    losses = {who: round(100 * (acc[f"pooled_together-{who}"] - acc[f"together-{who}"]), 6) for who in people}
    words_ok = all(loss >= -MAX_LOSS for loss in losses.values())
    top_ok = all(top3[f"pooled_together-{who}"] >= top3[f"together-{who}"] for who in people)
    each = ", ".join(f"{who} {loss:+.1f}" for who, loss in losses.items())
    tops = ", ".join(f"{who} {top3[f'together-{who}']} to {top3[f'pooled_together-{who}']}" for who in people)
    return (f"Check 1: {'PASS' if words_ok else 'FAIL'}. Pooled pair minus own pair, words right: {each} points. "
            f"Needs each person at least -{MAX_LOSS:.1f}.\n\n"
            f"Check 2: {'PASS' if top_ok else 'FAIL'}. Right command in the top 3, own to pooled: {tops} clips. "
            "Needs no drop for anyone.")


def gain_ranges(clips: dict[str, list[Clip]], records: dict) -> str:
    """pooled.py's paired bootstrap, with own pair as its arm A and pooled pair as arm B."""
    arms = {"A": "together", "B": "pooled_together"}
    text = pooled.gain_ranges(clips, {f"{arm}-{who}": records[f"{s}-{who}"] for arm, s in arms.items() for who in clips})
    return text.replace("95% ranges of the gain", "95% ranges of pooled minus own pair, words right", 1)


def right_in_top(group: list[Clip], recs: dict, top: int) -> int:
    return sum(c.meta["phrase"] in recs[c.id]["order"][:top] for c in group)


def results(clips: dict[str, list[Clip]], records: dict, counts: dict, notes: list[str], checked: int, expected: int,
            seed: int, smoke: bool = False, spot_fold: int | None = None) -> str:
    def rate(group, recs, top):
        if "order" not in recs[group[0].id]:
            return "-"
        r = wilson(right_in_top(group, recs, top), len(group))
        return f"{r['rate']:.0%} ({r['n']}/{r['N']}, {r['ci95'][0]:.0%} to {r['ci95'][1]:.0%})"

    lines = [f"# One pooled pair for both people ({time.strftime('%Y-%m-%d %H:%M')})", "", *notes, "",
             "| Person | Pair | Read by | Clips | Words right (95% range) | Right first | Right in top 3 "
             "| Seconds per clip, median | Training clips per fold |", "|---|---|---|---|---|---|---|---|---|"]
    accuracy, top3 = {}, {}
    for who, cs in clips.items():
        for name in ALL:
            system, recs = f"{name}-{who}", records[f"{name}-{who}"]
            group = [c for c in target(cs) if c.id in recs]
            acc, low, high = word_accuracy([(c.meta["phrase"], recs[c.id]["text"]) for c in group])
            accuracy[system] = acc
            if "order" in recs[group[0].id]:
                top3[system] = right_in_top(group, recs, 3)
            owner, reader = ("pooled", name[len("pooled_"):]) if name.startswith("pooled_") else ("own", name)
            lines.append(f"| {who} | {owner} | {reader} | {len(group)} | **{acc:.1%}** ({low:.1%} to {high:.1%}) "
                         f"| {rate(group, recs, 1)} | {rate(group, recs, 3)} "
                         f"| {median(recs[c.id]['seconds'] for c in group):.1f} "
                         f"| {', '.join(n for _, n in sorted(counts[system].items()))} |")
    if spot_fold is None:
        ok, sanity_line = sanity(accuracy, list(clips), seed, smoke)
    else:
        ok, sanity_line = spot_check(clips, records, spot_fold)
        if smoke:
            ok, sanity_line = True, "Sanity check: SKIPPED (smoke run). Would have said: " + sanity_line
    checks = (verdict(accuracy, top3, list(clips)) if ok else
              "Check 1: NOT READ. Check 2: NOT READ. The own pair did not reproduce the passing run, so this setup is "
              "not the model that passed. Find out why before reading the pooled numbers.")
    split_check = (f"Check 3: PASS, {checked} training sets checked: no test phrase in any of them." if checked == expected
                   else f"Check 3: FAIL, {checked} training sets checked, {expected} expected.")
    return "\n".join([*lines, "", sanity_line, "", "SMOKE RUN, does not count: " * smoke + checks, "",
                      gain_ranges(clips, records), "", split_check, ""])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--participants", nargs="+", default=["p1", "p2"])
    ap.add_argument("--root", type=Path, default=RECORDINGS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reuse-own", action="store_true",
                    help="reuse the own pairs' readings from runs/pair-cv-results-readings; retrain them in one fold only")
    ap.add_argument("--spot-fold", type=int, default=1, metavar="N", help="with --reuse-own: the fold (1 to 5) to retrain")
    ap.add_argument("--smoke", action="store_true", help="1 fold, 2 epochs, a few clips: proves it runs, numbers mean nothing")
    ap.add_argument("--resume", action="store_true", help="skip the folds an interrupted run finished")
    ap.add_argument("--out", default="pooled-pair-results.md", metavar="NAME.md",
                    help="results file in runs/. Its readings go in a folder named after it")
    ap.add_argument("--force", action="store_true", help="replace existing results and readings")
    a = ap.parse_args()
    people = list(dict.fromkeys(a.participants))
    if len(people) != 2:
        sys.exit("A pooled pair needs exactly two participants.")
    if Path(a.out).name != a.out or not a.out.endswith(".md"):
        sys.exit("--out is a file name ending in .md, without a folder.")
    if not (WEIGHTS / "auto_avsr.pth").exists():
        sys.exit("weights/auto_avsr.pth is missing (scripts/setup.sh fetches it).")
    clips = {who: [c for c in list_clips(a.root, participant=who) if c.meta["kind"] != "demo"] for who in people}
    folds, out = range(5), RUNS
    if a.smoke:
        tune.EPOCHS, folds, out = 2, range(1), RUNS / "smoke"
        clips = {who: [c for c in cs if c.meta["kind"] == "command" and c.meta["phrase"] in pooled.SMOKE_PHRASES]
                 for who, cs in clips.items()}
    for who, cs in clips.items():
        if any(not target(split(cs, f)[1]) or not split(cs, f)[0] for f in folds):
            sys.exit(f"{who} has no mouthed commands to test, or nothing to train on, in some fold.")

    spot = (a.spot_fold - 1) if a.reuse_own else None
    if spot is not None and spot not in folds:
        sys.exit(f"--spot-fold must be one of {[f + 1 for f in folds]}.")
    report = out / a.out
    folder = out / f"{report.stem}-readings"  # not runs/readings: score.py reads everything in there
    if not a.force and not a.smoke:  # smoke numbers mean nothing, so they may be replaced
        old = [p for p in (folder / f"{s}.json" for s in systems_of(ALL + SPOT, people)) if p.exists()]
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
    # One reader, as pair_cv.py: with its helper and the two trainers that is four models, enough for 24 GB.
    readers, tuner = ProcessPoolExecutor(1, spawn), ProcessPoolExecutor(1, spawn, pair_cv._load_tuner, (tune.EPOCHS,))
    with tempfile.TemporaryDirectory(dir=out, prefix="pooled-pair-") as tmp, readers, tuner:
        trainer = Trainer(clips, a.seed, Path(tmp), readers, folder, tuner)
        trainer.spot_fold = spot
        if spot is not None:
            trainer.reuse(REUSE, folds, a.smoke)
            print(f"reused own-pair readings from {REUSE}; own pair retrained only in fold {spot + 1}", flush=True)
        done = trainer.resume(folds) if a.resume else []
        if a.resume:
            print(f"resuming: {len(done)} of {len(folds)} folds already read", flush=True)
        for fold in folds:
            if fold not in done:
                trainer.run_fold(fold)
                print(f"fold {fold + 1} of {len(folds)} queued, {(time.time() - began) / 60:.1f} min so far", flush=True)
        trainer.collect(wait=True)
    for system in systems_of(ALL, people):
        tested = {c.id for f in folds for c in target(split(clips[system.split("-", 1)[1]], f)[1])}
        if trainer.records[system].keys() != tested:
            raise RuntimeError(f"{system}: the readings do not match the test clips")
    if spot is not None:
        for system in systems_of(SPOT, people):
            tested = {c.id for c in target(split(clips[system.split("-", 1)[1]], spot)[1])}
            if trainer.records[system].keys() != tested:
                raise RuntimeError(f"{system}: the spot-check readings do not match the fold's test clips")

    peak = lambda who: resource.getrusage(who).ru_maxrss / 1e9
    notes = [f"Mac: {mac()}, training on {DEVICE}, reading on the CPU. Seed: {a.seed}. "
             f"{tune.EPOCHS} epochs, learning rate {tune.LR}, {len(folds)} fold(s). These hold for every row.", "",
             f"Took {(time.time() - began) / 60:.1f} min. Peak memory: main process {peak(resource.RUSAGE_SELF):.1f} GB, "
             f"largest other process {peak(resource.RUSAGE_CHILDREN):.1f} GB, GPU {trainer.gpu_gb:.1f} GB in one process. "
             "Seconds per clip were measured while the GPU was often training.", "",
             "Measured on each person's mouthed commands, in 5 folds: every held-out phrase was unseen by every model. "
             "Own pair: tuned on that person's takes of the other four folds (pair_cv.py"
             + (f"; readings reused from {REUSE.name}, retrained only in fold {spot + 1} as a spot check" if spot is not None
                else "") + "). Pooled pair: tuned on both "
             "people's takes of the other four folds, so about twice the clips for the same epochs. 'Together' is "
             "pair.py's reading, as the app uses it.", "",
             "Checks 1 and 2 use the point estimate. A pass means no loss beyond the limit was seen, not that there is "
             "no loss: see the ranges below. One seed: training luck is not in the ranges."]
    if done:
        notes += ["", f"Resumed: {len(done)} of {len(folds)} folds came from an earlier run, whose time and memory are "
                      "not in the line above."]
    if a.smoke:
        notes += ["", "**SMOKE RUN: these numbers mean nothing.**"]
    text = results(clips, trainer.records, trainer.counts, notes, sum(trainer.checked.values()),
                   expected_checks(len(people), len(folds), None if spot is None else 1), a.seed, a.smoke, spot)
    report.write_text(text)
    print(text + f"saved {report}")


if __name__ == "__main__":
    main()
