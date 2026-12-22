# Loop: two tuned models together, measured on phrases they never trained on

- **Plan step:** 3 (tuning), preparing Part 2
- **Owner:** Ahan, with Claude
- **Status:** passed. Check 1 met on the first full run (+9.4 points, limit +3.0). Limit agreed by Jack and Ahan on 2026-12-21 before the run (reported by Ahan).

## Goal

Find out whether reading with the tuned Chaplin model and the tuned Auto-AVSR model together (`pair.py`) gets more words right on unseen phrases than the tuned Chaplin model alone, for each person.

## Why

`step-2-4-models.md` reports 66% of words for the pair against 59% for Chaplin alone on `p1`, but the range of the gain includes zero, and the script that produced it is not in the repo. `tune.py` tunes the Auto-AVSR helper once, on all 50 phrases, so scoring a person with that final helper would test it on phrases it trained on. This loop measures the pair fold by fold, so every test phrase is unseen by both models.

## Method

Same five phrase folds as `tune.py` (`phrase_fold`). For each person and each fold `k`:

1. Tune Chaplin on that person's aloud and mouthed takes of the other four folds (the `tune.py` recipe).
2. Tune Auto-AVSR on the same takes, the same way. It needs its own process, because the upstream packages clash (see `models.py`).
3. Read that person's mouthed takes of fold `k`, only, three ways: Chaplin alone, Auto-AVSR alone, and the two together as `pair.read_together` does. All three use the same beam search readings.

Test target: each person's 50 mouthed commands, as in `tune.py`. Both `p1` and `p2` are run, so the `p1` row can be compared with the earlier 59% and 66%.

## Check

- **Command:** `uv run python -m silent_dive.pair_cv` (writes `runs/pair-cv-results.md`)
- **Passes when:** all of these hold, as written in the results file.
  1. The pair's words right, averaged over the two people, is **at least 3.0 points above** Chaplin alone, and neither person's score drops.
  2. No test phrase is in a training set of either model. The script checks this before every training and prints how many checks ran (20 expected: 2 models, 5 folds, 2 people).
  3. Every number shows its 95% range, the Mac it ran on, and the seed. The gain has a paired bootstrap range.

If 1 fails, the result is "no gain from the second model on this data". That is a result, not a reason to change the limit.

## Limits

- **Files it may change:** new `src/silent_dive/pair_cv.py` and `tests/test_pair_cv.py` only. It imports from `tune.py`, `pair.py`, `score.py`, `pooled.py` and `models.py` and does **not** edit them.
- **Most attempts:** 3. Stop earlier if the same failure happens twice, and leave a message in [comms](../comms/README.md).
- **Needs a person for:** confirming the limit (done), Jack's yes to using his takes for tuning experiments (given by Jack, reported by Ahan), and nothing leaving either Mac. The temporary tuned models hold a person's face: they stay in `runs/`, are deleted once read, and are never shared.
- **Run it with `caffeinate -i`, on power.** It writes readings per fold and can resume.
- **One seed, 50 phrases per person.** Gaps of a few points are noise. Report ranges and do not claim more than they support.
- **Free reading, not the command list.** `step-2-4-models.md` found the pair does not help picking from the 100 commands, so this loop measures words right, and also reports right first and top 3 for completeness.

## Attempts

| # | What changed | Result | Evidence | Next |
|---|---|---|---|---|
| 0 | Limit agreed: the pair at least 3.0 points above Chaplin alone on average, nobody below 0 | Agreed by Ahan and Jack (told to Claude by Ahan, 2026-12-21), before any full run | this commit holds the limit | Run once the code is tested and reviewed |
| 1 | First full run, `uv run python -m silent_dive.pair_cv`, seed 0, 8 epochs, learning rate 5e-5, 5 folds, Apple M5 Pro 24 GB, 30.7 min, code at commit `eeeded8` | **Check 1 PASS**: pair minus Chaplin alone +9.4 points on average (p1 +7.3, p2 +11.5). Check 2 PASS, 20 training sets checked | `runs/pair-cv-results.md` (not committed: `runs/` is git-ignored) | Write up. Chaplin alone matched pooled arm A, as expected |

## Result

**The two tuned models together read better than Chaplin alone, on phrases neither trained on.** Words right on each person's 50 mouthed commands, 5 folds, one seed, Apple M5 Pro 24 GB, free reading (not the command list):

| Reader | p1 | p2 |
|---|---|---|
| Chaplin alone | 58.6% (47.2 to 69.1) | 67.0% (58.2 to 75.4) |
| Auto-AVSR alone | 62.3% (50.8 to 72.6) | 73.3% (64.2 to 82.0) |
| Together | **66.0%** (54.5 to 75.8) | **78.5%** (70.2 to 86.3) |

- **Check 1 passes:** +9.4 points on average (95% range +4.3 to +14.9). p2's gain is +11.5 (+6.7 to +17.2). p1's is +7.3 (-1.6 to +17.3), so for p1 alone a gain of zero is not ruled out.
- **Sanity checks held:** Chaplin alone equals pooled arm A (58.6% and 67.0%), and the p1 row reproduces the earlier 66.0% for the pair. The p1 half is a repeat on the same takes, folds and recipe as the earlier +7.3, which was published before the limit was agreed, so it is not independent confirmation. The new evidence is p2's +11.5.
- **Auto-AVSR alone scored higher than Chaplin alone** for both people (p1 +3.7, range -6.4 to +14.3; p2 +6.3, range -1.1 to +13.1), but both ranges include zero (paired bootstrap on the saved readings). Chaplin is the main model in the app; whether to change it needs more data.
- **Against the 75% goal:** p2's pair reading is 78.5%, but its range (70.2 to 86.3) crosses 75%. p1's is 66.0% and does not reach it. Per person, as the plan asks.
- **Picking from the command list did not improve:** right first is 84% against 82% (p1) and 88% against 88% (p2); top 3 is unchanged. The gain is in free reading.
- **Speed:** the pair took a median 1.3 to 1.4 s per clip against 0.7 to 0.8 s for Chaplin alone, measured while the GPU was often training. Not a clean figure for the time from key release.
- **Not shown:** one seed, so training luck is outside the ranges. Two people, one evening each, p2's lighting not noted.
