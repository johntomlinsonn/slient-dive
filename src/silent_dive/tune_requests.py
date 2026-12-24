"""Tune on the 150 training requests as well (loop: plan/loops/step-3-train-requests.md). Run the stages in this order:

    uv run python -m silent_dive.tune_requests --participant p2 --stage choose    recipe B or C, on the training requests only
    uv run python -m silent_dive.tune_requests --participant p2 --stage floor     are the 50 short commands still read well?
    uv run python -m silent_dive.tune_requests --participant p2 --stage final     runs/tuned-p2-req*, beside the models in use

Then score the final models once: uv run python -m silent_dive.requests --participant p2 --reader pair --tag req
The training itself is tune.py's. The 100 test requests are never trained on or read here.
"""

import argparse
import hashlib
import json
import multiprocessing
import random
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from . import RECORDINGS, RUNS, WEIGHTS, tune
from .clip import NAME, Clip, list_clips
from .models import DEVICE, AutoAvsr, Chaplin
from .phrases import COMMANDS
from .rank import pick_threshold
from .requests import REQUESTS, check_list, commit, shown
from .score import mac, phrase_fold, word_accuracy
from .train_requests import TRAIN_REQUESTS, check_train_list

FLOOR = 60.0  # % of words right on the short commands, from the loop file. Only Jack and Ahan together change it.
RECIPES = {"B": 1, "C": 2}  # how often a pass trains on each training request
MODES = ("aloud", "mouthed")  # what tune.py ships
KINDS = tune.TRAINED_KINDS + ("trainreq",)
TAG = "req"

# Seeded, 30 per fold, the same for both recipes and on every run.
_FOLD = {p: i % 5 for i, p in enumerate(random.Random(0).sample(sorted(TRAIN_REQUESTS), len(TRAIN_REQUESTS)))}


def request_fold(phrase: str) -> int:
    return _FOLD[phrase]


class Guard:
    """Stops a leak before it is trained on or read, and counts what it checked."""

    def __init__(self):
        self.sets = 0

    def __call__(self, fit: list[Clip], test: list[Clip] = ()) -> None:  # raises, not asserts: python -O drops asserts
        trained, read = {c.meta["phrase"] for c in fit}, {c.meta["phrase"] for c in test}
        if wrong := {c.meta["kind"] for c in [*fit, *test]} - set(KINDS):
            raise AssertionError(f"clips of a kind that must stay out: {sorted(wrong)}")
        if near := check_list(sorted(trained | read), REQUESTS):
            raise AssertionError(f"near-copies of test requests: {near}")
        if both := trained & read:
            raise AssertionError(f"phrases on both sides of the split: {sorted(both)}")
        self.sets += 1

    def __str__(self) -> str:
        return (f"Leakage checks: {self.sets} training sets checked, each with the clips it was tested on, 0 problems (no test "
                "request or near-copy of one trained on or read, no phrase on both sides)")


def clips_of(participant: str, root: Path) -> tuple[list[Clip], list[Clip]]:
    """(command takes tune.py trains on, the 150 training requests). Stops if the requests are not complete and clean."""
    if bad := check_train_list():
        sys.exit(f"Refused: near-copies in the training list: {bad}")
    clips = list_clips(root, participant=participant)
    commands = tune.usable(clips, MODES)
    requests = [c for c in clips if c.meta["kind"] == "trainreq"]
    if bad := [c.id for c in requests if c.meta["mode"] != "mouthed" or not c.meta.get("silent") or c.meta.get("tracked", 0) < 0.9]:
        sys.exit(f"Refused: not mouthed, not silent or face not tracked: {bad}")
    if sorted(c.meta["phrase"] for c in requests) != sorted(TRAIN_REQUESTS):
        sys.exit(f"Refused: {participant} needs one take of each of the {len(TRAIN_REQUESTS)} training requests, and has "
                 f"{len(requests)} takes. Record them: scripts/record-train-requests.sh")
    if sorted(c.meta["phrase"] for c in targets(commands)) != sorted(COMMANDS):
        sys.exit(f"Refused: the floor needs one mouthed take of each of the {len(COMMANDS)} commands.")
    return commands, requests


def targets(commands: list[Clip]) -> list[Clip]:
    return tune.usable(commands, ("mouthed",), ("command",))


def training_set(commands: list[Clip], requests: list[Clip], recipe: str) -> list[Clip]:
    return tune.usable([*commands, *requests], MODES, KINDS, {"trainreq": RECIPES[recipe]})


def cross_validate(name: str, clips: list[Clip], split, guard: Guard, loaded, readers) -> tuple[dict, tuple]:
    """(records, words right with its range), from tune.py's folds with each split checked first."""
    def checked(fold):
        fit, test = split(fold)
        guard(fit, test)
        return fit, test

    records = tune.cross_validate(name, *loaded, clips, MODES, readers, checked, RUNS / "train-requests-readings")
    return records, word_accuracy([(c.meta["phrase"], records[c.id]["text"]) for c in clips])


def load(cls):
    """(model, its untuned weights)"""
    model = cls()
    return model, {k: v.clone() for k, v in model.model.state_dict().items()}


def start_readers() -> ProcessPoolExecutor:
    return ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("spawn"))


def experiment(participant: str, commands: list[Clip], requests: list[Clip]) -> dict:
    """Saved with each stage. The next one must match all of it, or it would mix two experiments."""
    ids = "\n".join(sorted(c.id for c in [*commands, *requests]))
    return {"participant": participant, "clips": hashlib.sha256(ids.encode()).hexdigest()[:16],
            "epochs": tune.EPOCHS, "lr": tune.LR, "recipe": tune.recipe_hash()}


def stage_file(stage: str) -> Path:
    return RUNS / f"train-requests-{'choice' if stage == 'choose' else stage}.json"


def earlier(stage: str, this: dict) -> dict:
    path = stage_file(stage)
    if not path.exists():
        sys.exit(f"Refused: run --stage {stage} first ({path} is missing).")
    saved = json.loads(path.read_text())
    if saved["experiment"] != this:
        sys.exit(f"Refused: {path} is from another person, other clips or other settings. Run --stage {stage} again.")
    return saved


def save(stage: str, title: str, lines: list[str], result: dict, guard: Guard, lighting: str) -> None:
    facts = {"mac": mac(), "date": time.strftime("%Y-%m-%d %H:%M"), "commit": commit(), "lighting": lighting}
    text = "\n".join([f"# {title}", "", *lines, "", f"{guard}.", "",
                      f"Person: {result['experiment']['participant']}. Mac: {facts['mac']}, training on {DEVICE}, reading on the CPU. "
                      f"Date: {facts['date']}. Commit: {facts['commit']}. Lighting: {lighting}. "
                      f"{tune.EPOCHS} base epochs, base learning rate {tune.LR} (recipe {tune.recipe_hash()}). 95% ranges from resampling clips.", ""])
    path = stage_file(stage)
    path.write_text(json.dumps(result | facts, indent=1))
    path.with_suffix(".md").write_text(text)
    print(text + f"saved {path.with_suffix('.md')}", flush=True)


def paired_gap(b: dict, c: dict, requests: list[Clip]) -> tuple[float, float, float]:
    """C minus B in points of words right, with a paired 95% range from resampling the same held-out requests."""
    from .requests import _resampled
    from .score import edits, words

    rows = [(len(words(r.meta["phrase"])), *(edits(words(r.meta["phrase"]), words(x[r.id]["text"])) for x in (b, c)))
            for r in requests]
    return _resampled(rows, lambda x: 100 * sum(e - f for _, e, f in x) / sum(n for n, _, _ in x))


def choose(participant: str, commands: list[Clip], requests: list[Clip], lighting: str) -> None:
    """B or C, by 5 folds over the training requests. Every fold also trains on all the command takes."""
    guard, loaded, scores, records = Guard(), load(Chaplin), {}, {}
    with start_readers() as readers:
        for recipe in RECIPES:
            def split(fold):
                rest = [c for c in requests if request_fold(c.meta["phrase"]) != fold]
                return training_set(commands, rest, recipe), [c for c in requests if request_fold(c.meta["phrase"]) == fold]

            records[recipe], scores[recipe] = cross_validate(f"{participant}-choose-{recipe}", requests, split, guard, loaded, readers)
    best = "C" if scores["C"][0] > scores["B"][0] else "B"  # a tie goes to B
    gap = paired_gap(records["B"], records["C"], requests)
    save("choose", "Recipe for tuning on the training requests",
         ["| Recipe | Each training request | Takes read | Words right, Chaplin alone, held-out training requests |", "|---|---|---|---|",
          *(f"| {r} | {n} per pass | {len(requests)} | {shown(scores[r])} |" for r, n in RECIPES.items()),
          "", f"C minus B, paired over the same held-out requests: {gap[0]:+.1f} points (95% range {gap[1]:+.1f} to {gap[2]:+.1f}). "
              "A gap whose range includes zero is noise: one seed, 150 requests. The winner's own held-out score is slightly "
              "too high and is not a result; only the test requests are. The choice uses Chaplin alone and is applied to both readers.",
          "", f"Chosen: **{best}**. The test requests were not read."],
         {"recipe": best, "words_right": scores, "c_minus_b": gap, "experiment": experiment(participant, commands, requests)}, guard, lighting)


def floor(participant: str, commands: list[Clip], requests: list[Clip], lighting: str) -> None:
    """The short commands, held out by phrase as in tune.py, with the chosen recipe's training requests in every fold."""
    this = experiment(participant, commands, requests)
    recipe, guard, tested = earlier("choose", this)["recipe"], Guard(), targets(commands)

    def split(fold):
        rest = [c for c in commands if phrase_fold(c.meta["phrase"]) != fold]
        return training_set(rest, requests, recipe), [c for c in tested if phrase_fold(c.meta["phrase"]) == fold]

    with start_readers() as readers:
        records, rate = cross_validate(f"{participant}-floor-{recipe}", tested, split, guard, load(Chaplin), readers)
    passed = round(100 * rate[0], 6) >= FLOOR
    threshold = pick_threshold([r["ranked"][0][1] - r["free"] for c in tested  # as in tune.py
                                if (r := records[c.id])["ranked"][0][0] == c.meta["phrase"]])
    save("floor", "Short commands after tuning on the training requests",
         [f"{'PASS' if passed else 'FAIL'}: recipe {recipe}, Chaplin alone, {shown(rate)} of words right on {len(tested)} mouthed "
          f"commands held out by phrase. At least {FLOOR:.1f}% needed."],
         {"recipe": recipe, "passed": passed, "words_right": rate, "threshold": threshold, "experiment": this}, guard, lighting)


def final_files(participant: str) -> tuple[Path, Path, Path]:
    """(Chaplin, its settings, the helper): the names requests.py --tag reads. Never the names tune.py writes."""
    return tuple(RUNS / f"tuned-{participant}-{TAG}{end}" for end in (".pth", ".json", "-helper.pth"))


def final(participant: str, commands: list[Clip], requests: list[Clip], root: Path, even_if: bool, only_helper: bool) -> None:
    """Tune Chaplin and the helper on everything with the chosen recipe."""
    this = experiment(participant, commands, requests)
    recipe, measured = earlier("choose", this)["recipe"], earlier("floor", this)
    if measured["recipe"] != recipe:
        sys.exit(f"Refused: the floor was measured for recipe {measured['recipe']}, but {recipe} is chosen. Run --stage floor again.")
    if not measured["passed"]:
        if not even_if:
            sys.exit("Refused: the short commands got worse than the floor allows (runs/train-requests-floor.md).")
        print("\n" + "!" * 80 + "\nWARNING: THE FLOOR FAILED. These models read the short commands worse than the loop allows.\n"
              "They are for diagnosis only: do not ship them or report them as a pass.\n" + "!" * 80 + "\n", flush=True)
    if not (WEIGHTS / "auto_avsr.pth").exists():
        sys.exit("Refused: weights/auto_avsr.pth is missing (scripts/setup.sh fetches it).")
    main_model, settings, helper = final_files(participant)
    guard, fit = Guard(), training_set(commands, requests, recipe)
    guard(fit)
    if not only_helper:
        for old in (main_model, settings, helper):  # so a run that stops halfway leaves nothing that could be scored
            old.unlink(missing_ok=True)
    out = helper if only_helper else main_model
    t = time.time()
    torch.save(tune.train(*load(AutoAvsr if only_helper else Chaplin), fit), out)
    print(f"Recipe {recipe}: trained on {len(fit)} clips in {time.time() - t:.0f} s: {out}\n{guard}", flush=True)
    if only_helper:
        return
    # Its own process: the upstream packages clash.
    subprocess.run([sys.executable, "-m", "silent_dive.tune_requests", "--participant", participant, "--root", str(root),
                    "--stage", "final", "--only-helper", *(["--even-if-floor-fails"] if even_if else [])], check=True)
    settings.write_text(json.dumps({"variant": "+".join(MODES), "threshold": measured["threshold"], "recipe": recipe,
                                    "floor_passed": measured["passed"]}))
    print(f"Done. Score it once: uv run python -m silent_dive.requests --participant {participant} --reader pair --tag {TAG}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--participant", required=True)
    ap.add_argument("--stage", required=True, choices=("choose", "floor", "final"))
    ap.add_argument("--root", type=Path, default=RECORDINGS)
    ap.add_argument("--lighting", default="not noted")
    ap.add_argument("--force", action="store_true", help="replace this stage's earlier result")
    ap.add_argument("--even-if-floor-fails", action="store_true", help="with --stage final: for diagnosis only")
    ap.add_argument("--only-helper", action="store_true", help=argparse.SUPPRESS)  # final starts itself with this
    a = ap.parse_args(argv)
    if not NAME.fullmatch(a.participant):
        ap.error("--participant takes a name such as p2")
    if a.only_helper and a.stage != "final":
        ap.error("--only-helper belongs to --stage final")
    results = final_files(a.participant) if a.stage == "final" else (stage_file(a.stage),)
    if not a.force and not a.only_helper and (old := [str(p) for p in results if p.exists()]):
        sys.exit(f"{', '.join(old)} exists. Use --force to replace it.")
    commands, requests = clips_of(a.participant, a.root)
    for c in [*commands, *requests]:
        c.mouth()  # cached now, so no two processes write the same crop file at once
    RUNS.mkdir(exist_ok=True)
    if a.stage == "final":
        final(a.participant, commands, requests, a.root, a.even_if_floor_fails, a.only_helper)
    else:
        {"choose": choose, "floor": floor}[a.stage](a.participant, commands, requests, a.lighting)


if __name__ == "__main__":
    main()
