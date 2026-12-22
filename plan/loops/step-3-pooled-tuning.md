# Loop: tune on both people's takes together

- **Plan step:** 3 (tuning), preparing Part 2
- **Owner:** Ahan, with Claude
- **Status:** failed (check 1 not met; the run itself completed). Was: ready to run. Ahan confirmed the 3.0-point limit on 2026-12-21, before any full run. Jack confirmed it too, while the first full run was in progress and before anyone read its results (reported by Ahan; see Attempts).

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
| 1 | First full run, `uv run python -m silent_dive.pooled --arms A B C D`, seed 0, 8 epochs, learning rate 5e-5, 5 folds, Apple M5 Pro 24 GB, 69.9 min | **Check 1 FAIL**: pooled minus own only +0.8 points on average (p1 -1.6, p2 +3.1), range -4.3 to +6.5. Check 2 PASS, 55 training sets checked | `runs/pooled-results.md` (not committed: `runs/` is git-ignored). Code first committed in `eeeded8`, after the run; its file time is before the run started | Stop. The limit stays. See Result |


## Result

**No gain from pooling on this data.** Words right on phrases the model never trained on, one seed, 50 phrases per person, same Mac and recipe for every arm:

| Arm | p1 | p2 |
|---|---|---|
| A. Own only | 58.6% (47.2 to 69.1) | 67.0% (58.2 to 75.4) |
| B. Pooled | 57.1% (46.7 to 67.4) | 70.2% (60.8 to 79.3) |
| C. Transfer | 62.3% (52.1 to 71.5) | 65.4% (56.1 to 74.2) |
| D. 25% / 50% / 75% of own phrases | 37.2 (25.9 to 47.9) / 42.9 (31.6 to 54.0) / 53.9% (43.3 to 64.1) | 52.9 (43.4 to 62.7) / 64.4 (55.0 to 72.9) / 63.9% (54.3 to 73.1) |

- Arm A reproduces the earlier `tune.py` numbers (59% and 67%), so the setup is sound.
- B minus A is +0.8 points on average (range -4.3 to +6.5), below the +3.0 limit. p1 got worse (-1.6) and p2 got better (+3.1), and both ranges include zero.
- C versus A: p1 +3.7 (range -2.7 to +12.8), p2 -1.6 (range -6.7 to +3.2). Neither is distinguishable from noise.
- Right command first and in the top 3 barely moved across A, B and C (82 to 88% first, 92 to 98% in the top 3).
- **Learning curve (paired ranges, same clips):** p1 gains +15.7 points from 50% to 100% of its phrases (+8.2 to +24.1), so more data clearly helped up to there. The last step, 75% to 100%, is +4.7 (-5.2 to +12.3), which is not distinguishable from zero. For p2, 50% to 100% is +2.6 (-2.7 to +8.2): no clear gain, which is not the same as flat. More of p1's takes may still help; the data cannot say more.
- **Not separated:** B and C train for more steps than A, and D for fewer, so the arms differ in training length as well as data. One seed means training luck is not in the ranges.

Next steps are in the discussion, not decided here. The 3.0 limit was not changed.
