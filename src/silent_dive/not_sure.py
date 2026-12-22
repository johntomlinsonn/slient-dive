"""Step 4: a better "not sure" rule for the command list? Loop: plan/loops/step-4-not-sure.md

    uv run python -m silent_dive.not_sure [--participants p1 p2] [--seed 0] [--out NAME.md] [--force]

Compares three rules on readings that pooled.py arm A already saved (runs/readings/A-<person>.json). No training:

    today     refuse if best score - free reading's score is under a threshold (rank.py)
    margin    refuse if best score - second-best score is under a threshold
    combined  refuse if a logistic regression on INPUTS says "probably wrong"

Each rule is fitted on four phrase folds and scored on the fifth. "judged" is margin or combined, whichever accepts
fewer of the FITTING negatives in that split, so the choice never sees the clips it is scored on.
An empty free reading (still lips) is refused by every rule.
"""

import argparse
import json
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import RECORDINGS, RUNS
from .baseline import wilson
from .clip import Clip, list_clips
from .pooled import RESAMPLES, check_split
from .rank import LOSE, pick_threshold
from .score import edits, mac, phrase_fold, words

# The limits, in percentage points, from the loop file. Only Jack and Ahan together change them.
MAX_EXTRA_REFUSED = 2.0
MIN_DROP = 10.0

# Fixed in the code before the first run and unchanged since (attempt 1 in the loop file). The margin idea came from an
# exploratory look at these people's saved readings, so the choice of signals was not blind.
RULES = ("today", "margin", "combined")
CANDIDATES = ("margin", "combined")  # a tie goes to the first, the simpler one
INPUTS = ("margin", "confidence", "spread", "word distance")
CLIP = 40.0  # confidence is clipped to +-CLIP for the combined rule
L2, STEPS = 1.0, 50  # logistic regression: weight penalty (not on the bias) and Newton steps
NEGATIVES = ("command off the list", "off-list phrase", "idle")


@dataclass(frozen=True)
class Item:
    """One answer to accept or refuse. A mouthed command gives two: as read, and with the right command removed."""

    clip: Clip
    kind: str  # "command" or one of NEGATIVES
    right: bool  # the best command is the one said
    still: bool  # the free reading was empty
    confidence: float  # best - free, unclipped
    inputs: tuple[float, ...]  # in the order of INPUTS


def item(clip: Clip, record: dict, kind: str) -> Item:
    phrase, ranked, free = clip.meta["phrase"], record["ranked"], record["free"]
    if kind == NEGATIVES[0]:
        ranked = [r for r in ranked if r[0] != phrase]
        if len(ranked) != len(record["ranked"]) - 1:
            raise ValueError(f"{clip.id}: its command is not on the list exactly once")
    (best, first), (_, second), (_, third) = ranked[:3]
    confidence = first - free
    distance = edits(words(best), words(record["text"])) / len(words(best))
    clipped = max(-CLIP, min(CLIP, confidence))
    return Item(clip, kind, kind == "command" and best == phrase, math.isinf(free), confidence,
                (first - second, clipped, first - third, distance))


def items_of(clips: list[Clip], records: dict) -> list[Item]:
    out = []
    for c in clips:
        kind, mode = c.meta["kind"], c.meta["mode"]
        if kind == "command" and mode == "mouthed":
            out += [item(c, records[c.id], "command"), item(c, records[c.id], NEGATIVES[0])]
        elif kind == "offlist" and mode == "mouthed":
            out.append(item(c, records[c.id], "off-list phrase"))
        elif kind == "idle":
            out.append(item(c, records[c.id], "idle"))
    return out


def fit_logistic(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(mean, spread, weights with the bias last) of an L2 logistic regression. Newton steps from zero: no randomness."""
    mean, sd = x.mean(0), x.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    z = np.column_stack([(x - mean) / sd, np.ones(len(x))])
    w, penalty = np.zeros(z.shape[1]), np.diag([L2] * x.shape[1] + [1e-6])  # the tiny one keeps it solvable
    for _ in range(STEPS):
        p = 1 / (1 + np.exp(-np.clip(z @ w, -30, 30)))
        w = w - np.linalg.solve((z.T * (p * (1 - p))) @ z + penalty, z.T @ (p - y) + penalty @ w)
    slope = z.T @ (1 / (1 + np.exp(-np.clip(z @ w, -30, 30))) - y) + penalty @ w
    if not np.abs(slope).max() < 1e-6:  # also true for NaN
        raise RuntimeError("the logistic regression did not converge")
    return mean, sd, w


class Rules:
    """All three rules and the choice between the candidates, fitted on these items only."""

    def __init__(self, fit: list[Item]):
        moving = [i for i in fit if not i.still]  # still lips are refused before any rule is asked
        self.logistic = fit_logistic(np.array([i.inputs for i in moving]), np.array([float(i.right) for i in moving]))
        right = [i for i in fit if i.right]
        if not right:
            raise ValueError("no right answers to set a threshold from")
        self.thresholds = {r: pick_threshold([self.score(r, i) for i in right]) for r in RULES}
        wrong = [i for i in fit if i.kind in NEGATIVES]
        self.fit_accepts = {r: sum(self.accepts(r, i) for i in wrong) / len(wrong) for r in RULES}
        self.chosen = min(CANDIDATES, key=self.fit_accepts.get)

    def score(self, rule: str, i: Item) -> float:
        if i.still:
            return float("-inf")
        if rule == "today":
            return i.confidence
        if rule == "margin":
            return i.inputs[0]
        mean, sd, w = self.logistic
        return float((np.array(i.inputs) - mean) / sd @ w[:-1] + w[-1])

    def accepts(self, rule: str, i: Item) -> bool:
        if rule == "judged":
            rule = self.chosen
        return not i.still and self.score(rule, i) >= self.thresholds[rule]


def evaluate(fit: list[Item], test: list[Item]) -> tuple[list[tuple[Item, dict[str, bool]]], dict[int, Rules], int]:
    """(each test item with every rule's accept or refuse, the rules per held-out fold, splits checked)."""
    fold = lambda i: phrase_fold(i.clip.meta["phrase"])
    answers, fitted = [], {}
    for k in range(5):
        seen, held = [i for i in fit if fold(i) != k], [i for i in test if fold(i) == k]
        check_split([i.clip for i in seen], [i.clip for i in held])
        fitted[k] = Rules(seen)
        answers += [(i, {r: fitted[k].accepts(r, i) for r in (*RULES, "judged")}) for i in held]
    if len(answers) != len(test):
        raise RuntimeError("some clips are in no fold")
    return answers, fitted, len(fitted)


def measure(answers: list, rule: str) -> dict[str, dict]:
    """Each number of the results table, as a wilson() count and range."""
    def share(keep, hit=lambda i, accepted: accepted):
        hits = [hit(i, a[rule]) for i, a in answers if keep(i)]
        return wilson(sum(hits), len(hits))

    return {"right refused": share(lambda i: i.right, lambda i, accepted: not accepted),
            "false accepts": share(lambda i: i.kind in NEGATIVES),
            **{kind: share(lambda i, kind=kind: i.kind == kind) for kind in NEGATIVES},
            "wrong accepted": share(lambda i: i.kind == "command", lambda i, accepted: accepted and not i.right)}


def verdict(refused_today: dict, refused_judged: dict, accepts_today: dict, accepts_judged: dict) -> str:
    """The loop file's checks 1 and 2. Each argument: person -> percent, 0 to 100."""
    given = (refused_today, refused_judged, accepts_today, accepts_judged)
    people = list(dict.fromkeys(who for d in given for who in d))
    if len(people) < 2 or any(d.get(who) is None for d in given for who in people):
        return "Checks 1 and 2: NOT RUN. They need every number for two people."
    extra = {who: round(refused_judged[who] - refused_today[who], 6) for who in people}
    drop = {who: round(accepts_today[who] - accepts_judged[who], 6) for who in people}
    mean = round(sum(drop.values()) / len(drop), 6)
    one = max(extra.values()) <= MAX_EXTRA_REFUSED
    two = mean >= MIN_DROP and min(drop.values()) >= 0
    each = lambda d: ", ".join(f"{who} {v:+.1f}" for who, v in d.items())
    word = lambda ok: "PASS" if ok else "FAIL"
    return (f"Check 1: {word(one)}. Right commands refused, judged minus today: {each(extra)} points. "
            f"Needs at most +{MAX_EXTRA_REFUSED:.1f} for each person.\n\n"
            f"Check 2: {word(two)}. False accepts, today minus judged: {mean:+.1f} points on average ({each(drop)}). "
            f"Needs at least +{MIN_DROP:.1f} on average and nobody below 0.\n\n"
            f"Overall: {word(one and two)}." + ("" if one and two else " No better rule on this data."))


def drop_ranges(answers: dict[str, list], seed: int) -> str:
    """How sure the false-accept drop is. Paired: each resample scores the same negatives with both rules."""
    rows = {who: [a["today"] - a["judged"] for i, a in ans if i.kind in NEGATIVES] for who, ans in answers.items()}
    drop = lambda r: 100 * sum(r) / len(r)
    rng = random.Random(seed)
    boot = [[drop(rng.choices(r, k=len(r))) for r in rows.values()] for _ in range(RESAMPLES)]

    def shown(value, draws):
        draws = sorted(draws)
        return f"{value:+.1f} ({draws[int(0.025 * RESAMPLES)]:+.1f} to {draws[int(0.975 * RESAMPLES) - 1]:+.1f})"

    drops = [drop(r) for r in rows.values()]
    each = ", ".join(f"{who} {shown(d, [b[n] for b in boot])}" for n, (who, d) in enumerate(zip(rows, drops)))
    return (f"95% ranges of the drop, in points: mean {shown(sum(drops) / len(drops), [sum(b) / len(b) for b in boot])}, "
            f"{each}. Paired bootstrap over the negatives, {RESAMPLES} resamples, rules held as fitted. "
            "It treats a clip's answers as independent and does not cover fitting luck.")


def table(answers: dict[str, list], fitted: dict[str, dict[int, Rules]]) -> list[str]:
    pct = lambda r: (f"{r['rate']:.1%} ({r['n']}/{r['N']}, {r['ci95'][0]:.1%} to {r['ci95'][1]:.1%})" if r["N"]
                     else "no clips")
    lines = ["Rule judged in each split, chosen on the fitting clips (their false accepts: margin / combined):", ""]
    for who, rules in fitted.items():
        picks = ", ".join(f"fold {k + 1} {r.chosen} ({r.fit_accepts['margin']:.1%} / {r.fit_accepts['combined']:.1%})"
                          for k, r in rules.items())
        lines.append(f"- {who}: {picks}")
    columns = ["right refused", "false accepts", *NEGATIVES, "wrong accepted"]
    lines += ["", "| Person | Rule | " + " | ".join(c.capitalize() for c in columns) + " |", "|---" * (len(columns) + 2) + "|"]
    for who, ans in answers.items():
        for rule in (*RULES, "judged"):
            m = measure(ans, rule)
            lines.append(f"| {who} | {rule} | " + " | ".join(pct(m[c]) for c in columns) + " |")
    lines.append("")
    for who, ans in answers.items():
        right = [i.right for i, _ in ans if i.kind == "command"]
        lines.append(f"- {who}: right command first, before any refusal: {pct(wilson(sum(right), len(right)))}")
    return lines


def results(items: dict[str, list[Item]], notes: list[str], seed: int) -> str:
    people, checked = list(items), 0
    own, own_rules, cross, cross_rules = {}, {}, {}, {}
    for who in people:
        own[who], own_rules[who], n = evaluate(items[who], items[who])
        checked += n
        others = [i for p in people if p != who for i in items[p]]
        if others:
            cross[who], cross_rules[who], n = evaluate(others, items[who])
            checked += n
    percent = lambda rule, name: {who: None if (r := measure(ans, rule)[name])["rate"] is None else 100 * r["rate"]
                                  for who, ans in own.items()}
    check = verdict(percent("today", "right refused"), percent("judged", "right refused"),
                    percent("today", "false accepts"), percent("judged", "false accepts"))
    split_check = (f"Check 3: PASS, {checked} splits checked: no held-out phrase in any fitting set." if checked
                   else "Check 3: FAIL, 0 splits checked.")
    lines = [f"# Not-sure rules ({time.strftime('%Y-%m-%d %H:%M')})", "", *notes, "",
             "## Fitted on the same person's other folds (this decides the checks)", "", *table(own, own_rules), "",
             check, "", drop_ranges(own, seed), "", split_check, ""]
    if cross:
        lines += ["## Fitted on the other person's other folds (for information, decides nothing)", "",
                  *table(cross, cross_rules), "", drop_ranges(cross, seed), ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--participants", nargs="+", default=["p1", "p2"])
    ap.add_argument("--root", type=Path, default=RECORDINGS)
    ap.add_argument("--seed", type=int, default=0, help="for the bootstrap ranges only")
    ap.add_argument("--out", default="not-sure-results.md", metavar="NAME.md", help="results file in runs/")
    ap.add_argument("--force", action="store_true", help="replace existing results")
    a = ap.parse_args()
    if Path(a.out).name != a.out or not a.out.endswith(".md"):
        sys.exit("--out is a file name ending in .md, without a folder.")
    report = RUNS / a.out
    if report.exists() and not a.force:
        sys.exit(f"{report} exists. Give another --out name, or --force to replace it.")

    items, sources = {}, []
    for who in dict.fromkeys(a.participants):
        path = RUNS / "readings" / f"A-{who}.json"
        if not path.exists():
            sys.exit(f"{path} is missing. It comes from: uv run python -m silent_dive.pooled --arms A")
        saved = json.loads(path.read_text())
        items[who] = items_of(list_clips(a.root, participant=who), saved["clips"])
        count = {k: sum(i.kind == k for i in items[who]) for k in ("command", *NEGATIVES)}
        if not all(count.values()):
            sys.exit(f"{who} lacks clips for some test set: {count}")
        s = saved["settings"]
        sources.append(f"- runs/readings/A-{who}.json: seed {s['seed']}, {s['epochs']} epochs, learning rate {s['lr']}. "
                       f"Test sets: {', '.join(f'{n} {k}' for k, n in count.items())} "
                       f"({sum(count.values()) - count['command']} negatives).")
    notes = [f"Mac: {mac()}, on the CPU. Seed: {a.seed}, used only for the bootstrap. No training of a lip-reading model: "
             "the saved readings are the only input, so the run is deterministic. These hold for every row.", "",
             "Readings, each from tuned models that never saw the phrase they read (pooled.py arm A):", "", *sources, "",
             "- **Right refused:** of the mouthed commands whose best-ranked command is the one said, the share refused.",
             "- **False accept:** an answer accepted on a negative, where every answer is wrong. The negatives are the same "
             "mouthed commands with the right one taken off the list, the off-list phrases and the idle takes.",
             "- **Wrong accepted:** of all mouthed commands, the share where a wrong command came first and was accepted.",
             "- Ranges are 95% Wilson ranges.", "",
             "Rules, unchanged since the first run (attempt 1 in the loop file; the margin idea came from an earlier exploratory "
             "look at these readings). Each threshold may refuse at most "
             f"{LOSE:.0%} of the right answers it is fitted on, and an empty free reading is always refused:", "",
             "- **today:** best score minus the free reading's score.",
             "- **margin:** best score minus second-best score.",
             f"- **combined:** logistic regression (L2 {L2}, {STEPS} Newton steps) on {', '.join(INPUTS)}. Confidence is "
             f"best minus free, clipped to +-{CLIP:.0f}. Spread is best minus third-best. Word distance is the edits between "
             "the best command and the saved text reading, per word of the command.",
             "- **judged:** margin or combined, whichever has fewer false accepts on the fitting clips of that split. It is a "
             "selection procedure, not one fixed rule: for a person it can use margin in some folds and combined in others.",
             "", "Things to read the numbers with:", "",
             "- Thresholds are set per held-out fold, from the other folds. The older off-list count in step-2-4-models.md used "
             "one threshold from all of a person's commands, so counts can differ by one clip.",
             "- The fitting clips of a fold were read by models that had trained on that fold's phrases. No held-out clip or "
             "phrase enters a fit directly; every rule shares this.",
             "- Word distance uses the saved beam-search text, not the separate greedy reading that gives the free score.",
             "- Right refused counts only commands ranked first correctly (41 and 44 clips), so one extra refusal is about 2.4 "
             "points for the first person.",
             "- The readings were made on 2026-12-21 by `pooled.py` arm A at commit `eeeded8`."]
    text = results(items, notes, a.seed)
    report.write_text(text)
    print(text + f"saved {report}")


if __name__ == "__main__":
    main()
