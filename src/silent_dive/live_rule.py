"""Step 5: should the live program's rule for "sure" be the baseline? Loop: plan/loops/step-5-live-rule.md

    uv run python -m silent_dive.live_rule [--out NAME.md] [--force] [--smoke] [--readings NAME]

Reads what live_cv.py saved. No training. Two rules, as in web.closest:

    plain   best main score - free reading's score reaches the threshold
    live    plain, and the best command by both models does the same thing, and the best command resembles the rough reading

each with two thresholds:

    recalibrated  refuses at most 5% of the right first answers of the person's other folds, read with this list
    carried over  the one in runs/tuned-<person>.json, set with 100 commands: live with this one is what
                  ships, unless rank.in_use picks models tuned on longer requests

An empty free reading (still lips) is refused by every variant.
"""

import argparse
import functools
import json
import math
import sys
import time
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

from . import RUNS, actions
from .baseline import wilson
from .live_cv import FOLDER, candidates, fingerprint
from .not_sure import NEGATIVES, drop_ranges, measure
from .rank import LOSE, SHORTLIST, pick_threshold
from .score import mac, phrase_fold
from .web import LIKE

# The limits, in percentage points, from the loop file. Only Jack and Ahan together change them.
MAX_EXTRA_REFUSED = 5.0
MIN_DROP = 10.0
UNSEEN = "p2"  # must also meet both limits alone: LIKE was chosen on p1's takes

FOLDS = 5
SPLITS = 20  # 2 models x 5 folds x 2 people
PLAIN, LIVE = "plain, recalibrated", "live, recalibrated"
PLAIN_OLD, LIVE_OLD = "plain, carried over", "live, carried over (ships today)"


@functools.cache
def meaning(command: str):
    """What the command does, as in live.py: two wordings of one action mean the same."""
    return actions.find(command) or command


@dataclass(frozen=True)
class Item:
    """One answer to accept or refuse. A mouthed command gives two: as read, and with the right command removed."""

    phrase: str
    kind: str  # "command" or one of NEGATIVES
    right: bool  # the best command is the one said, word for word
    same_action: bool  # the best command does what was asked, perhaps in other words. For information only
    still: bool  # the free reading was empty
    confidence: float  # best main score - free
    agree: bool  # both models' first command means the same as the main model's best
    like: float  # how much the best command resembles the rough reading, 0 to 1


def item(record: dict, kind: str) -> Item:
    phrase, together = record["phrase"], record["together"]  # best first by both models, with the main model's scores
    if kind == NEGATIVES[0]:
        together = [r for r in together if r[0] != phrase]
    best, score = max(together, key=lambda r: r[1])
    command = kind in ("command", NEGATIVES[0])
    return Item(phrase, kind, kind == "command" and best == phrase, command and meaning(best) == meaning(phrase),
                math.isinf(record["free"]), score - record["free"], meaning(best) == meaning(together[0][0]),
                SequenceMatcher(None, record["rough"], best).ratio())


def items_of(clips: dict[str, dict]) -> list[Item]:
    out = []
    for r in clips.values():
        if r["kind"] == "command":
            out += [item(r, "command"), item(r, NEGATIVES[0])]
        else:
            out.append(item(r, {"offlist": NEGATIVES[1], "idle": NEGATIVES[2]}[r["kind"]]))
    return out


def accepts(i: Item, threshold: float, live: bool) -> bool:
    plain = not i.still and i.confidence >= threshold
    return plain and (not live or (i.agree and i.like >= LIKE))


def evaluate(items: list[Item], carried: float | None) -> tuple[list[tuple[Item, dict[str, bool]]], dict[int, float | None]]:
    """(each item with every variant's accept or refuse, the recalibrated threshold per held-out fold, None if unfitted).

    Without a carried-over threshold those two variants are left out.
    """
    answers, thresholds = [], {}
    for k in range(FOLDS):
        held = [i for i in items if phrase_fold(i.phrase) == k]
        fit = [i for i in items if phrase_fold(i.phrase) != k and i.right]
        if both := {i.phrase for i in fit} & {i.phrase for i in held}:
            raise AssertionError(f"phrases on both sides of the split: {sorted(both)}")
        if not held:
            continue
        thresholds[k] = pick_threshold([i.confidence for i in fit]) if fit else None
        limits = {PLAIN: float("-inf") if thresholds[k] is None else thresholds[k]}
        limits[LIVE] = limits[PLAIN]
        if carried is not None:
            limits |= {PLAIN_OLD: carried, LIVE_OLD: carried}
        answers += [(i, {v: accepts(i, t, v in (LIVE, LIVE_OLD)) for v, t in limits.items()}) for i in held]
    return answers, thresholds


def verdict(refused_plain: dict, refused_live: dict, accepts_plain: dict, accepts_live: dict, splits_ok: bool = True) -> str:
    """The loop file's checks 1 to 3, for the recalibrated threshold. Each dict: person -> percent, 0 to 100, or None."""
    given = (refused_plain, refused_live, accepts_plain, accepts_live)
    people = list(dict.fromkeys(who for d in given for who in d))
    if len(people) < 2 or UNSEEN not in people or any(d.get(who) is None for d in given for who in people):
        return f"Overall: NOT RUN. Checks 1 to 3 need every number for two people, {UNSEEN} among them."
    extra = {who: round(refused_live[who] - refused_plain[who], 6) for who in people}
    drop = {who: round(accepts_plain[who] - accepts_live[who], 6) for who in people}
    mean = round(sum(drop.values()) / len(drop), 6)
    one = max(extra.values()) <= MAX_EXTRA_REFUSED
    two = mean >= MIN_DROP and min(drop.values()) >= 0
    three = extra[UNSEEN] <= MAX_EXTRA_REFUSED and drop[UNSEEN] >= MIN_DROP
    ok = one and two and three and splits_ok
    each = lambda d: ", ".join(f"{who} {v:+.1f}" for who, v in d.items())
    word = lambda passed: "PASS" if passed else "FAIL"
    return (f"Check 1: {word(one)}. Right commands refused, live minus plain: {each(extra)} points. "
            f"Needs at most +{MAX_EXTRA_REFUSED:.1f} for each person.\n\n"
            f"Check 2: {word(two)}. False accepts, plain minus live: {mean:+.1f} points on average ({each(drop)}). "
            f"Needs at least +{MIN_DROP:.1f} on average and nobody below 0.\n\n"
            f"Check 3: {word(three)}. {UNSEEN} alone: {extra[UNSEEN]:+.1f} refused, {drop[UNSEEN]:+.1f} false-accept drop. "
            f"Needs at most +{MAX_EXTRA_REFUSED:.1f} and at least +{MIN_DROP:.1f}.\n\n"
            f"Overall: {word(ok)}. " + ("The live rule becomes the baseline." if ok else "The plain rule stays the baseline."))


def count_splits(folds: dict[str, dict], clips: dict[str, dict]) -> int:
    """Training sets live_cv checked for one person, after checking again that none holds a phrase read in its fold."""
    for r in clips.values():
        fold = str(phrase_fold(r["phrase"]))
        if fold not in folds:
            raise RuntimeError(f"a reading belongs to fold {fold}, which has no training record")
        if r["phrase"] in folds[fold]["training_phrases"]:
            raise AssertionError(f"trained on a phrase it was tested on: {r['phrase']!r}")
    return sum(f["splits_checked"] for f in folds.values())


def pct(r: dict) -> str:
    return f"{r['rate']:.1%} ({r['n']}/{r['N']}, {r['ci95'][0]:.1%} to {r['ci95'][1]:.1%})" if r["N"] else "no clips"


def table(answers: dict[str, list], variants: tuple[str, ...]) -> list[str]:
    columns = ["right refused", "false accepts", *NEGATIVES, "wrong accepted"]
    lines = ["| Person | Rule, threshold | " + " | ".join(c.capitalize() for c in columns) + " |",
             "|---" * (len(columns) + 2) + "|"]
    for who, ans in answers.items():
        for v in variants:
            if v not in ans[0][1]:
                lines.append(f"| {who} | {v} | NOT MEASURED: runs/tuned-{who}.json is not on this Mac" + " |" * len(columns))
                continue
            m = measure(ans, v)
            lines.append(f"| {who} | {v} | " + " | ".join(pct(m[c]) for c in columns) + " |")
    return lines


def same_action(answers: dict[str, list]) -> list[str]:
    """How many accepted "wrong" answers would still have done what was asked. Decides nothing."""
    lines = []
    for who, ans in answers.items():
        for v in ans[0][1]:
            removed = [i for i, a in ans if i.kind == NEGATIVES[0] and a[v]]
            wrong = [i for i, a in ans if i.kind == "command" and not i.right and a[v]]
            lines.append(f"- {who}, {v}: {sum(i.same_action for i in removed)} of {len(removed)} accepted with the right "
                         f"command removed, {sum(i.same_action for i in wrong)} of {len(wrong)} wrong ones accepted")
    return lines


def results(saved: dict[str, dict], carried: dict[str, float | None], notes: list[str], seed: int, smoke: bool = False) -> str:
    """saved: person -> live_cv's file."""
    answers, thresholds, checked = {}, {}, 0
    for who, s in saved.items():
        checked += count_splits(s["folds"], s["clips"])
        answers[who], thresholds[who] = evaluate(items_of(s["clips"]), carried.get(who))
    unfitted = {who for who, t in thresholds.items() if None in t.values()}
    percent = lambda v, name: {who: None if who in unfitted or (r := measure(ans, v)[name])["rate"] is None
                               else 100 * r["rate"] for who, ans in answers.items()}
    check = verdict(percent(PLAIN, "right refused"), percent(LIVE, "right refused"),
                    percent(PLAIN, "false accepts"), percent(LIVE, "false accepts"), checked == SPLITS)
    limits = [f"- {who}: carried over {'not on this Mac' if carried.get(who) is None else format(carried[who], '.2f')}; "
              "recalibrated " + ", ".join(f"fold {k + 1} {'none, no right answers to fit on' if t is None else format(t, '.2f')}"
                                          for k, t in thresholds[who].items()) for who in answers]
    first, absent = [], []
    for who, ans in answers.items():
        right = [i.right for i, _ in ans if i.kind == "command"]
        first.append(f"- {who}: right command first by the main model, before any refusal: {pct(wilson(sum(right), len(right)))}")
        said = [r for r in saved[who]["clips"].values() if r["kind"] == "command"]
        missing = sum(r["phrase"] not in [c for c, _ in r["together"]] for r in said)
        absent.append(f"- {who}: right command not among the {SHORTLIST} that CTC shortlists: {missing} of {len(said)}")
    lines = [f"# The live rule for \"sure\" ({time.strftime('%Y-%m-%d %H:%M')})", "", *notes, "",
             "## Recalibrated threshold (this decides the checks)", "", *table(answers, (PLAIN, LIVE)), "",
             "SMOKE RUN, does not count: " * smoke + check, "",
             f"Check 4: {'PASS' if checked == SPLITS else 'FAIL'}, {checked} training sets checked, {SPLITS} expected: no "
             "held-out phrase in any of them. The threshold fits were checked the same way.", "",
             drop_ranges({who: [(i, {"today": a[PLAIN], "judged": a[LIVE]}) for i, a in ans] for who, ans in answers.items()}, seed),
             "", "## Carried-over threshold (measured, no pass or fail)", "", *table(answers, (PLAIN_OLD, LIVE_OLD)), "",
             "## Behind the numbers", "", "Thresholds:", "", *limits, "", *first, *absent, "",
             "Accepted answers counted as wrong above that do the same thing as the command said, in other words "
             "(\"next tab\" for \"go to next tab\"). For information, decides nothing:", "", *same_action(answers), ""]
    return "\n".join(lines)


def load(folder: Path) -> dict[str, dict]:
    saved = {p.stem.removeprefix("live-"): json.loads(p.read_text()) for p in sorted(folder.glob("live-*.json"))}
    if not saved:
        sys.exit(f"NOT RUN: no readings in {folder}. They come from: uv run python -m silent_dive.live_cv")
    same = lambda s: {k: s["settings"][k] for k in ("seed", "epochs", "lr", "candidates", "candidates_hash")}
    if any(same(s) != same(next(iter(saved.values()))) for s in saved.values()):
        sys.exit("The people's readings were made with different settings or command lists: "
                 + "; ".join(f"{who} {same(s)}" for who, s in saved.items()))
    return saved


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0, help="for the bootstrap ranges only")
    ap.add_argument("--readings", default=FOLDER, metavar="NAME", help="live_cv's --out, a folder in runs/")
    ap.add_argument("--out", default="live-rule-results.md", metavar="NAME.md", help="results file in runs/")
    ap.add_argument("--smoke", action="store_true", help="read and write in runs/smoke/: numbers mean nothing")
    ap.add_argument("--force", action="store_true", help="replace existing results")
    a = ap.parse_args()
    if Path(a.out).name != a.out or not a.out.endswith(".md"):
        sys.exit("--out is a file name ending in .md, without a folder.")
    if Path(a.readings).name != a.readings:
        sys.exit("--readings is a folder name in runs/.")
    root = RUNS / "smoke" if a.smoke else RUNS
    report = root / a.out
    if report.exists() and not (a.force or a.smoke):
        sys.exit(f"{report} exists. Give another --out name, or --force to replace it.")

    saved = load(root / a.readings)
    if not a.smoke:
        for who, s in saved.items():
            if len(s["folds"]) != FOLDS:
                sys.exit(f"NOT RUN: {who} has {len(s['folds'])} of {FOLDS} folds. Finish it with live_cv --resume.")
    carried = {who: json.loads(p.read_text())["threshold"] if (p := RUNS / f"tuned-{who}.json").exists() else None
               for who in saved}
    s, now = next(iter(saved.values()))["settings"], fingerprint(candidates())
    count = lambda clips, kind: sum(r["kind"] == kind for r in clips.values())
    notes = [f"Mac: {mac()}, on the CPU. Bootstrap seed: {a.seed}. No training here: the readings below are the only input, so "
             "the run is deterministic. These hold for every row.", "",
             f"Readings (live_cv.py): seed {s['seed']}, {s['epochs']} epochs, learning rate {s['lr']}, each by two models tuned on "
             "that person's other four phrase folds, so neither saw a phrase it read:", "",
             *(f"- {who}: {v['made']['mac']}, trained on {v['made']['trained_on']}, read on the CPU, {v['made']['saved']}. "
               f"{count(v['clips'], 'command')} mouthed commands, {count(v['clips'], 'offlist')} off-list phrases, "
               f"{count(v['clips'], 'idle')} idle takes." for who, v in saved.items()), "",
             f"Command list: **{s['candidates']} commands**, fingerprint {s['candidates_hash']}: actions.vocabulary() plus the "
             "recorded commands it lacks. **It depends on the apps installed on the Mac that read the clips**, so another Mac "
             "gives other numbers."
             + ("" if now == s["candidates_hash"] else f" **Warning: this Mac's list is now {now}, so apps have changed since, or "
                "the clips were read on another Mac. Which wordings count as the same action may differ.**"), "",
             "- **Right refused:** of the mouthed commands whose best command by the main model is the one said, word for word, "
             "the share refused.",
             "- **False accept:** an answer accepted on a negative. The negatives are the same mouthed commands with the right "
             "one taken off the list, the off-list phrases and the idle takes. Another wording of the right command stays on "
             "the list and counts as a false accept; the last section counts those.",
             "- **Wrong accepted:** of all mouthed commands, the share where another command came first and was accepted.",
             "- Ranges are 95% Wilson ranges.", "",
             "Rules (web.closest):", "",
             "- **plain:** the main model's best score minus the free reading's score reaches the threshold.",
             "- **live:** plain, and the first command by both models' sum does the same thing as the main model's best, and the "
             f"best command's likeness to the rough reading (SequenceMatcher ratio) is at least {LIKE}.",
             f"- **recalibrated:** the threshold refuses at most {LOSE:.0%} of the right first answers of the same person's other "
             "folds. Plain and live share it.",
             "- **carried over:** the threshold in runs/tuned-<person>.json, set on 100 commands. It was set on this person's "
             "held-out readings of all 50 commands, the ones scored here too, so those rows are not a blind test.",
             "- An empty free reading is refused by all four.", "", "Things to read the numbers with:", "",
             "- Live accepts only what plain accepts at the same threshold, so it cannot raise false accepts. That part of check "
             "2 cannot fail.",
             f"- LIKE was chosen on p1's held-out takes, so p1 is not a blind test of it. {UNSEEN} is, hence check 3.",
             "- With the right command removed, 99 shortlisted commands remain where a truly shorter list would give 100.",
             "- The fitting clips of a fold were read by models that had trained on that fold's phrases. Both rules share this.",
             "- One seed and small samples: gaps of a few points are noise."]
    if a.smoke:
        notes += ["", "**SMOKE RUN: these numbers mean nothing.**"]
    text = results(saved, carried, notes, a.seed, a.smoke)
    report.write_text(text)
    print(text + f"saved {report}")


if __name__ == "__main__":
    main()
