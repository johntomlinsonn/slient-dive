# Loop: a better "not sure" rule for the command list

- **Plan step:** 4 (pick from known commands), preparing Steps 7 and 9
- **Owner:** Ahan, with Claude
- **Status:** failed (checks 1 and 2 not met; the run completed). Limits agreed by Jack and Ahan on 2026-12-21, before any run (reported by Ahan).

## Goal

Refuse more of the answers that would be wrong (an off-list phrase, still lips, or a command that is not the one said), while refusing no more right commands than today's rule does.

## Why

`rank.py` says "not sure" when `score(best command) - score(free reading)` is under a threshold set from the other folds. With the right command taken off the list, the tuned model still accepted a wrong one 23 of 50 times (p1) and 15 of 50 (p2); off-list phrases were accepted 2 of 10 times each (`step-2-4-models.md`). A rough look at saved held-out readings (exploratory, 100 clips, thresholds taken from the other person) suggested the gap between the best and the second-best command separates right answers from wrong ones better than the current confidence. That look used no fold-honest tuning of the rule, so it is a lead, not a result.

## Method

1. **Readings.** Reuse `runs/readings/A-p1.json` and `A-p2.json`, written by `pooled.py` arm A on 2026-12-21 with the code of commit `eeeded8`. They are fold-honest readings of **all** of each person's clips (the 50 mouthed commands, 10 off-list phrases and 10 idle takes among them), from the tuned Chaplin of the `tune.py` recipe, five phrase folds, seed 0, so a model never saw the phrases it read. They postdate the still-lips fix (`773523e`). **No training is needed**, so this loop runs in seconds. The readings stay in `runs/`; no recordings, crops or weights leave `runs/` or `recordings/`. (Planned first as a fresh regeneration; the arm A files already are that, so it was dropped. The limits did not change.)
2. **Signals per clip**, all from the readings: best score minus free score (today's rule), best minus second-best score, how far the free reading is from the best command in words, the free reading's length, and the spread of the top few scores. Optionally the Auto-AVSR model's agreement, if a later stage has its readings.
3. **Rules compared**, each with its threshold or weights fitted **only on clips of other folds and, for the cross-person check, on the other person's clips**: (a) today's rule, (b) the margin alone, (c) a small combination of the signals (logistic regression with 2 to 4 inputs). No rule sees the clips it is scored on.
4. **Test sets per person**, all held-out: the 50 mouthed commands (accept or refuse), the same 50 with the right command taken off the list, the 10 off-list phrases, the 10 idle takes.

## Check

- **Command:** `uv run python -m silent_dive.not_sure` (writes `runs/not-sure-results.md`)
- **Passes when:** all of these hold, as written in the results file, for the best rule among (b) and (c) against today's rule (a). The candidate rule is named **before** the comparison is read, and its inputs are fixed in the code.
  1. **Right commands refused:** at most **2.0 percentage points above** today's rule, for each person.
  2. **False accepts:** the share of accepted answers across the 70 negatives (50 with the right command removed, 10 off-list, 10 idle) falls by at least **10.0 percentage points on average** against today's rule, and does not rise for either person.
  3. No clip's phrase or take is used to fit a rule that is then scored on it. The script checks this and prints how many splits it checked.
  4. Every number shows its 95% range (Wilson), the Mac, and the seed, and says what was measured.

If 1 or 2 fails, the result is "no better rule on this data". That is a result, not a reason to change a limit.

## Limits

- **Files it may change:** new `src/silent_dive/not_sure.py` and `tests/test_not_sure.py` only. It imports from `tune.py`, `rank.py`, `score.py`, `pooled.py` and `clip.py` and does **not** edit them. Changing `rank.py` to use the winning rule is a separate step, for Jack's review.
- **Most attempts:** 3. Stop earlier if the same failure happens twice, and leave a message in [comms](../comms/README.md).
- **Needs a person for:** confirming the limits, and nothing leaving either Mac. The temporary tuned models contain a face: they stay in `runs/`, are deleted once read, and are never shared.
- **Small samples:** 70 negatives and 50 commands per person. Gaps of a few points are noise. With a few hundred clips overall, a rule that wins by a little may not hold for a third person.
- **Empty readings are always "not sure".** Every candidate rule keeps the still-lips refusal (an empty free reading is refused), as `rank.py` does today. A rule that dropped it would regress.
- **One run, seconds.** No GPU or training. The readings are the only input, so the run is deterministic.

## Attempts

| # | What changed | Result | Evidence | Next |
|---|---|---|---|---|
| 0 | Limits agreed: right commands refused at most 2.0 points above today's rule for each person; false accepts across 70 negatives down by at least 10.0 points on average and not up for either person | Agreed by Ahan and Jack (told to Claude by Ahan, 2026-12-21), before any run | this commit holds the limits | Build, test and review the script, then run it |
| 1 | First run of `not_sure.py` by the build step, before tests and review (a look, nothing changed after it). Apple M5 Pro 24 GB, CPU, 0.6 s, readings from `pooled.py` arm A | **Check 1 FAIL**: judged minus today, right refused +4.9 (p1) and -2.3 (p2), limit +2.0. **Check 2 FAIL**: false-accept drop +7.1 on average (p1 +10.0, p2 +4.3), limit +10.0, neither person rose. Check 3 PASS, 20 splits | `runs/not-sure-results.md` (not committed: `runs/` is git-ignored) | Tests and review, then an official run, which repeats this deterministic result |
| 2 | Official run after 170 tests passed and a review found no bug that changes the outcome: `uv run python -m silent_dive.not_sure --out not-sure-official.md`, code committed first | see Result | `runs/not-sure-official.md` | Report |

## Result

**No better rule on this data.** Official run (attempt 2) gave the same numbers as the first look (attempt 1). Apple M5 Pro 24 GB, CPU, deterministic. Within-person, 70 negatives per person (50 mouthed commands with the right one removed, 10 off-list, 10 idle):

| Person | Rule | Right refused | False accepts of 70 (95% range) |
|---|---|---|---|
| p1 | today | 4.9% (2/41) | 37.1% (26; 26.8 to 48.9) |
| p1 | margin | 7.3% (3/41) | 31.4% (22; 21.8 to 43.0) |
| p1 | combined | 4.9% (2/41) | 30.0% (21; 20.5 to 41.5) |
| p1 | judged | 9.8% (4/41) | 27.1% (19; 18.1 to 38.5) |
| p2 | today | 6.8% (3/44) | 24.3% (17; 15.8 to 35.5) |
| p2 | margin | 4.5% (2/44) | 57.1% (40; 45.5 to 68.1) |
| p2 | combined | 4.5% (2/44) | 20.0% (14; 12.3 to 30.8) |
| p2 | judged | 4.5% (2/44) | 20.0% (14; 12.3 to 30.8) |

- **Check 1 FAIL:** right refused, judged minus today, +4.9 (p1) and -2.3 (p2); limit +2.0 for each. With 41 right answers, one extra refusal is 2.4 points, so the limit allows p1 none.
- **Check 2 FAIL:** false accepts fell +7.1 points on average (p1 +10.0, p2 +4.3), range +1.4 to +13.6; limit +10.0. Neither person rose.
- **Check 3 PASS:** 20 splits checked.
- **"Judged" is a selection procedure,** margin or combined per person per fold on fitting clips only. A single fixed rule also fails: combined alone drops false accepts 5.7 points on average, margin alone raises p2's by 32.9. We did not switch to combined after seeing this.
- **Margin alone is not enough:** it doubles p2's false accepts. The combined rule helps a little and costs no extra refusals.
- **Idle says little:** 18 of 20 idle takes read as empty, which every rule refuses.
- **Cross-person (information only):** drop +3.6 on average (-3.6 to +10.7); the rules did not transfer reliably.
- **Not shown:** 70 negatives per person, one set of readings, ranges probably too narrow (answers treated as independent). The margin idea came from an earlier look at these people's readings, so the choice of signals was not blind.

Next levers, not decided here: more recorded takes (steadier thresholds) and Auto-AVSR agreement as a signal. The limits were not changed.
