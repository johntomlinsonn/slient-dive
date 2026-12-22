# Loop: tune on both people's takes together

- **Plan step:** 3 (tuning), preparing Part 2
- **Owner:** Ahan, with Claude
- **Status:** ready to run. Ahan confirmed the 3.0-point limit on 2026-12-21, before any full run. Jack confirmed it too, while the first full run was in progress and before anyone read its results (reported by Ahan; see Attempts).

## Goal

Find out whether tuning on `p1` and `p2` together, or starting from the other person's tuning, reads a person's unseen phrases better than tuning on that person alone.

## Why

Adding mouthed takes to training lifted `p1` from 36% (24% to 48%) to 59% (47% to 69%) of words (`step-2-4-models.md`, one Mac, 50 phrases), which suggests more data may help. Both people recorded the same 50 commands, so their takes can be pooled. A new user will only record for about 15 minutes, so we also want to know how much of that is needed and whether another person's data can stand in for some of it.

## Method

Everything uses the **same five phrase folds** for both people (`phrase_fold`). A phrase is never on both sides: a model that trains on fold groups other than `k` is tested only on fold `k`, for each person. This is what keeps the cross-person arms honest. Tuning on one person and testing the other on the same 50 phrases would leak phrases, so `tune --apply-to` is **not** used for this.

Test target: each person's 50 mouthed commands, as in `tune.py`. Training clips: aloud and mouthed, as `tune.py` ships.

| Arm | Trains on (folds other than `k`) | Purpose |
|---|---|---|
| A. Own only | that person's takes | baseline, repeats `tune.py` |
| B. Pooled | both people's takes | does more data help? |
| C. Transfer | the other person's takes, then that person's own | can a new user start from someone else? |
| D. Learning curve | 25%, 50% and 75% of that person's own phrases, all takes of each (fixed seed; the clip share differs a little per fold) | how much recording is enough? |

## Check

- **Command:** `uv run python -m silent_dive.pooled --arms A B C D` (writes `runs/pooled-results.md`)
- **Passes when:** all of these hold, as written in the results file.
  1. Arm B's words right, averaged over the two people, is **at least 3.0 points above** arm A's, and neither person's score drops.
  2. No test phrase appears in a training set. The script asserts this for every fold and every arm.
  3. Every number shows its 95% range, the Mac it ran on, and the seed.

If 1 fails, the result is "no gain from pooling on this data". That is a result, not a reason to change the limit.

## Limits

- **Files it may change:** new `src/silent_dive/pooled.py` and `tests/test_pooled.py` only. It imports from `tune.py`, `score.py` and `clip.py` and does **not** edit them.
- **Most attempts:** 3. Stop earlier if the same failure happens twice, and leave a message in [comms](../comms/README.md).
- **Needs a person for:** confirming the limits, Jack's yes to using his takes (given), and nothing leaving either Mac. The pooled and transfer models contain both faces: they stay in `runs/`, are never shared or published.
- **More data is mixed up with more training steps.** Every stage runs the same 8 epochs, so B and C take more optimiser steps than A, and D fewer. A gain for B shows this recipe works, not on its own that the other person's data helped. Say so in the result.
- **Run it with `caffeinate -i`, on power.** The Mac sleeps after one minute idle otherwise. The run writes its readings per fold, so a crash can be resumed from the last finished fold.
- **One seed, 50 phrases per person.** Gaps of a few points are noise. Report ranges and do not claim more than they support.
- **Old readings:** `runs/readings` made before commit `773523e` still show the old idle result. Ignore idle rows from them.

## Attempts

| # | What changed | Result | Evidence | Next |
|---|---|---|---|---|
| 0 | Limit agreed: arm B at least 3.0 points above arm A on average, nobody below 0 | Confirmed by Ahan, then by Jack (told to Claude by Ahan, 2026-12-21), before results were read | commit `2097371` holds the limit; first full run started after it | Read results when the run ends |

## Result

What we learned, and where it was saved (AGENTS.md or a skill).
