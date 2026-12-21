"""Steps 2 and 4: one command rebuilds the results table from the saved clips.

    uv run python -m silent_dive.score --participant p1 --lighting "desk lamp, evening"

Every system (an untuned model, or a tuned variant written by tune.py) leaves one record per clip in
runs/readings/<system>.json, and every number below is computed from those records.
"""

import argparse
import json
import multiprocessing
import random
import re
import resource
import subprocess
import sys
import time
from pathlib import Path

from . import RECORDINGS, RUNS, WEIGHTS
from .baseline import wilson
from .clip import Clip, list_clips
from .phrases import ALLOWED, CLASSIFIER, fold_of

READINGS = RUNS / "readings"
FILES = {"chaplin": "chaplin.pth", "auto_avsr": "auto_avsr.pth", "usr2": "usr2_huge.pth"}
PROCESSES = {"chaplin": 4, "auto_avsr": 4, "usr2": 2}  # 4 threads each; usr2 needs about 8 GB per process


def words(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]", " ", text.lower()).split()


def edits(ref: list[str], hyp: list[str]) -> int:
    """Wrong + missing + extra words."""
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1]


def word_accuracy(pairs: list[tuple[str, str]]) -> tuple[float, float, float]:
    """1 - word error rate over (phrase, reading) pairs, with a 95% range from resampling clips."""
    counts = [(edits(words(p), words(t)), len(words(p))) for p, t in pairs]
    rate = lambda c: 1 - sum(e for e, _ in c) / sum(n for _, n in c)
    rng = random.Random(0)
    boot = sorted(rate(rng.choices(counts, k=len(counts))) for _ in range(1000))
    return rate(counts), boot[25], boot[974]


def record(model, clip: Clip, commands: list[str], text: str | None = None) -> dict:
    """Everything the table needs from one clip. The model must be on the CPU to read; pass text if already read."""
    from .rank import score_commands

    crops, start = clip.mouth(), time.perf_counter()
    if text is None:
        text = model.read(crops)
    out = {"text": text, "seconds": time.perf_counter() - start}
    if commands and hasattr(model, "log_probs"):
        out["ranked"], out["free"] = score_commands(model, crops, commands)
    return out


def commands_for(clips: list[Clip]) -> list[str]:
    """The allowed list, or for imported sample clips the phrases they contain."""
    if any(c.meta["kind"] == "sample" for c in clips):
        return sorted({c.meta["phrase"] for c in clips})
    return ALLOWED


def read_clips(system: str, clips: list[Clip], commands: list[str], part: Path) -> None:
    """Runs in its own process: the upstream packages clash, and peak memory is per process."""
    import torch

    from .models import MODELS

    torch.set_num_threads(4)
    model = MODELS[system]()
    records = {c.id: record(model, c, commands) for c in clips}
    gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    part.write_text(json.dumps({"peak_gb": round(gb, 1), "clips": records}))


def read_all(system: str, clips: list[Clip]) -> bool:
    """Score the clips this system has not seen yet, in parallel. False if a process failed."""
    path = READINGS / f"{system}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = json.loads(path.read_text()) if path.exists() else {"peak_gb": 0, "clips": {}}
    todo, commands = [c for c in clips if c.id not in saved["clips"]], commands_for(clips)
    n = min(PROCESSES[system], len(todo))
    jobs = []
    for i in range(n):
        part = READINGS / f"{system}.part{i}"
        jobs.append((part, multiprocessing.get_context("spawn").Process(
            target=read_clips, args=(system, todo[i::n], commands, part))))
    for _, job in jobs:
        job.start()
    ok = True
    for part, job in jobs:
        job.join()
        if job.exitcode:
            ok = False
            continue
        new = json.loads(part.read_text())
        part.unlink()
        saved = {"peak_gb": max(saved["peak_gb"], new["peak_gb"]), "clips": saved["clips"] | new["clips"]}
    path.write_text(json.dumps(saved))
    return ok


def negatives_accepted(clips: list[Clip], records: dict, threshold: float) -> dict:
    hit = [records[c.id]["ranked"][0][1] - records[c.id]["free"] >= threshold for c in clips if c.id in records]
    return wilson(sum(hit), len(hit))


def ranking(clips: list[Clip], records: dict) -> dict:
    """First and top-3 rates, and false accepts. Each fold's NOT_SURE threshold comes from the other folds only."""
    from .rank import pick_threshold

    real = [c for c in clips if c.meta["kind"] in ("command", "sample") and "ranked" in records.get(c.id, {})]
    if not real:
        return {}
    fold = {c.id: phrase_fold(c.meta["phrase"]) for c in clips}

    def parts(c):
        r = records[c.id]
        return [p for p, _ in r["ranked"]], r["ranked"][0][1] - r["free"]

    thresholds = {f: pick_threshold([parts(c)[1] for c in real if fold[c.id] != f and parts(c)[0][0] == c.meta["phrase"]])
                  for f in range(5)}
    first = [parts(c)[0][0] == c.meta["phrase"] for c in real]
    top3 = [c.meta["phrase"] in parts(c)[0][:3] for c in real]
    refused = [parts(c)[1] < thresholds[fold[c.id]] for c in real]
    # Take the right command off the list: now every answer is a wrong one.
    missing = []
    for c in real:
        best = next(s for p, s in records[c.id]["ranked"] if p != c.meta["phrase"])
        missing.append(best - records[c.id]["free"] >= thresholds[fold[c.id]])
    return {"right first": wilson(sum(first), len(real)), "right in top 3": wilson(sum(top3), len(real)),
            "real command refused": wilson(sum(refused), len(real)),
            "false accept, command off the list": wilson(sum(missing), len(real))}


def phrase_fold(phrase: str) -> int:
    f = fold_of(phrase)
    return f if f is not None else sum(phrase.encode()) % 5  # sample and off-list phrases: stable, by phrase


def report(system: str, saved: dict, clips: list[Clip]) -> list[str]:
    lines, records = [], saved["clips"]
    for who in sorted({c.meta["participant"] for c in clips}):
        mine = [c for c in clips if c.meta["participant"] == who and c.id in records]
        for mode in ("aloud", "mouthed"):
            group = [c for c in mine if c.meta["mode"] == mode and c.meta["kind"] in ("command", "sample")]
            if not group:
                continue
            acc, low, high = word_accuracy([(c.meta["phrase"], records[c.id]["text"]) for c in group])
            sec = sorted(records[c.id]["seconds"] for c in group)[len(group) // 2]
            lines.append(f"| {system} | {who} | {mode} | {len(group)} | **{acc:.0%}** ({low:.0%} to {high:.0%}) "
                         f"| {sec:.1f} | {saved.get('peak_gb', '-')} |")
    return lines


def rank_report(system: str, saved: dict, clips: list[Clip]) -> list[str]:
    from .rank import pick_threshold

    lines, records = [], saved["clips"]
    pct = lambda r: f"{r['rate']:.0%} ({r['n']}/{r['N']}, {r['ci95'][0]:.0%} to {r['ci95'][1]:.0%})" if r["N"] else "no clips"
    for who in sorted({c.meta["participant"] for c in clips}):
        for mode in ("aloud", "mouthed"):
            mine = [c for c in clips if c.meta["participant"] == who and c.meta["mode"] == mode]
            rates = ranking(mine, records)
            if not rates:
                continue
            if mode == "mouthed":
                right = [records[c.id]["ranked"][0][1] - records[c.id]["free"] for c in mine
                         if c.meta["kind"] == "command" and c.id in records and records[c.id]["ranked"][0][0] == c.meta["phrase"]]
                threshold = pick_threshold(right)  # from commands only, so off-list and idle clips stay unseen
                for kind, label in (("offlist", "false accept, off-list phrase"), ("idle", "false accept, idle")):
                    group = [c for c in clips if c.meta["participant"] == who and c.meta["kind"] == kind]
                    rates[label] = negatives_accepted(group, records, threshold)
                # Step 4b's clips, picking from its 10 commands only: compare with silent_dive.baseline.
                ten = [c for c in mine if c.meta["kind"] == "classifier" and c.id in records]
                first = [next(p for p, _ in records[c.id]["ranked"] if p in CLASSIFIER) == c.meta["phrase"] for c in ten]
                rates["right first, the 10 baseline commands"] = wilson(sum(first), len(ten))
            lines += [f"| {system} | {who} | {mode} | {k} | {pct(v)} |" for k, v in rates.items()]
    return lines


def mac() -> str:
    out = lambda *k: subprocess.run(["sysctl", "-n", *k], capture_output=True, text=True).stdout.split("\n")
    chip, mem = out("machdep.cpu.brand_string", "hw.memsize")[:2]
    return f"{chip}, {int(mem) // 2**30} GB"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--participant")
    ap.add_argument("--root", type=Path, default=RECORDINGS)
    ap.add_argument("--models", nargs="*", default=list(FILES), choices=FILES)
    ap.add_argument("--lighting", default="not noted")
    a = ap.parse_args()
    where = {"participant": a.participant} if a.participant else {}
    clips = [c for c in list_clips(a.root, **where) if c.meta["kind"] != "demo"]
    if not clips:
        sys.exit(f"No clips in {a.root}. Record some: uv run python -m silent_dive.record --participant p1")

    notes = []
    for m in a.models:
        if not (WEIGHTS / FILES[m]).exists():
            notes.append(f"- {m}: NOT RUN, weights/{FILES[m]} is missing (scripts/setup.sh fetches it)")
        elif not read_all(m, clips):
            notes.append(f"- {m}: FAILED for some clips, see the error above")

    ids = {c.id for c in clips}
    systems = {p.stem: json.loads(p.read_text()) for p in sorted(READINGS.glob("*.json"))}
    systems = {k: v for k, v in systems.items() if ids & v["clips"].keys()}
    spoken = any(c.meta["kind"] == "sample" for c in clips)
    lines = [f"# Results ({time.strftime('%Y-%m-%d %H:%M')})", "", f"Mac: {mac()}. Lighting: {a.lighting}.", ""]
    if spoken:
        lines += ["**Public clips of people SPEAKING, watched without sound. This is not a mouthing score.**", ""]
    lines += ["| System | Person | Mode | Clips | Word accuracy (95% range) | Seconds, median | Peak GB |", "|---|---|---|---|---|---|---|"]
    for k, v in systems.items():
        lines += report(k, v, clips)
    lines += ["", f"Picking from {len(commands_for(clips))} commands:", "", "| System | Person | Mode | Measure | Rate |", "|---|---|---|---|---|"]
    for k, v in systems.items():
        lines += rank_report(k, v, clips)
    text = "\n".join(lines + [""] + notes) + "\n"
    out = RUNS / ("results-samples.md" if spoken else "results.md")
    out.write_text(text)
    print(text + f"saved {out}")


if __name__ == "__main__":
    main()
