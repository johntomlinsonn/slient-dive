# Loop: our models inside the live program, and its extra "sure" checks

- **Plan step:** 5 (live demo) and Part 2, joining `computer-use` and our tuning work
- **Owner:** Ahan, with Claude
- **Status:** planned. The limits below are proposed. Jack and Ahan confirm them **before** the first full run, and they are recorded under Attempts.

## Goal

Measure how the live program's rule for "sure" behaves with our tuned models on phrases they never trained on, using the live program's own command list, and decide whether its extra checks should become the baseline that later "not sure" work is compared with.

## Why

The `computer-use` branch decides "sure" in `web.closest` with three conditions, not the plain confidence rule our earlier loop (`step-4-not-sure.md`) compared against:

1. the best command by the main model's score is also first by both models' summed score;
2. its confidence (best score minus the free reading's score) reaches `ranker.threshold`;
3. the best command resembles the rough reading (`SequenceMatcher` ratio of at least 0.6, `LIKE`).

Also, `live.py` replaces `ranker.commands` with `actions.vocabulary()`, which has **568** commands on this Mac (it reads the installed apps), where our tuning, thresholds and experiments used the 100 in `phrases.ALLOWED`. 45 of the 50 recorded commands are in it. With more rivals the best score can only go up, so a threshold set on 100 commands is not calibrated for 568, and `rank.score_commands` now shortlists 100 of a longer list with CTC before the decoder scores them. Nobody has measured the false-accept rate on that list. `LIKE = 0.6` was chosen by looking at `p1`'s held-out takes (see `web.py`), so `p1` is not a blind test of it; `p2` is.

## Method

Same five phrase folds as `tune.py` (`phrase_fold`). For each person and fold `k`:

1. Tune Chaplin and Auto-AVSR on the other four folds (the `pair_cv.py` recipe, aloud and mouthed takes). Each model needs its own process.
2. For every held-out mouthed command, off-list and idle clip, run the live reading: `pair.rank_together` over the live command list plus any of the 50 recorded commands that list lacks (so each target has its true command available), and the rough greedy reading. Save the main model's scores, the order by both models, the free score and the rough text. **No threshold is applied during reading.**
3. Offline, from the saved readings, score four variants of the rule, thresholds always fitted only on other folds: plain confidence or the three-condition live rule, each with the threshold carried over from the 100-command tuning (`runs/tuned-<person>.json`, as shipped) and recalibrated on the live list (refuse at most 5% of the right top-1 answers among the fitting clips, as `rank.pick_threshold` does).

Test sets per person, all held-out: the mouthed commands (accept or refuse), the same commands with the true command removed from the list, the 10 off-list phrases, the 10 idle takes (an empty free reading is refused by every variant). Negatives are the last three.

## Check

- **Command:** `uv run python -m silent_dive.live_cv` then `uv run python -m silent_dive.live_rule` (writes `runs/live-rule-results.md`)
- **Measured, no pass or fail:** the shipped rule with its carried-over threshold on the live list (false accepts and right refused), so the cost of the 568-command list is on record.
- **Passes when** (decides whether the live rule becomes the baseline), live rule against plain rule, both with the recalibrated threshold:
  1. Right commands refused: at most **5.0 percentage points above** the plain rule, for each person.
  2. False accepts across the negatives fall by at least **10.0 percentage points on average**, and do not rise for either person.
  3. `p2` alone, the person `LIKE` was not chosen on, meets both of the above.
  4. No clip or phrase fitted on is scored on. The script checks this and prints how many splits it checked (20 expected: 2 models x 5 folds x 2 people).
  5. Every number shows its 95% range, the Mac and the seed, and says what was measured, including that the command list depends on the Mac's installed apps.

If it passes, the live rule becomes the baseline for later "not sure" loops (written in AGENTS.md and the loop). If it fails, the plain rule stays the baseline and the result is reported. Neither is a reason to change a limit.

## Limits

- **Files it may change:** new `src/silent_dive/live_cv.py`, `src/silent_dive/live_rule.py` and their tests only. They import from `pair_cv.py`, `pooled.py`, `pair.py`, `rank.py`, `web.py`, `actions.py` and `score.py` and do **not** edit them.
- **Most attempts:** 3. Stop earlier if the same failure happens twice, and leave a message in [comms](../comms/README.md).
- **Needs a person for:** confirming the limits, and nothing leaving either Mac. The temporary tuned models contain a face: they stay in `runs/`, are deleted once read, and are never shared.
- **Run it with `caffeinate -i`, on power.** Training is about 30 minutes (the `pair_cv.py` timing, estimated, not measured for this run); the offline step runs in seconds.
- **The command list depends on the Mac.** `actions.vocabulary()` reads the installed apps, so a different Mac gives a different list and different numbers. The size and a fingerprint of the list used go in the results.
- **One seed, small samples.** About 50 commands and 70 negatives per person. Gaps of a few points are noise; report ranges.

## Attempts

| # | What changed | Result | Evidence | Next |
|---|---|---|---|---|
| 0 | Merged into `main`, tests added, smoke run (2 folds, 2 epochs, 3 commands a person) | Both scripts run to the end. The numbers mean nothing | `tests/test_live_rule.py`, `runs/smoke/live-rule-results.md` on Jack's Mac (M5 Pro), 641 candidate commands, 2026-12-22 | Jack and Ahan confirm the limits, then the full run |

## Result

What we learned, and where it was saved (AGENTS.md or a skill).
