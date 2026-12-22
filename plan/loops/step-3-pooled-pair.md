# Loop: one pooled pair of models for both people

- **Plan step:** 3 (tuning), preparing Part 2
- **Owner:** Ahan, with Claude
- **Status:** failed (checks 1 and 2 not met; sanity check and check 3 passed; the run completed). Limit chosen by Ahan on 2026-12-21 and confirmed by Jack on 2026-12-22 (reported by Ahan), both before any run.

## Goal

Find out whether one pair of models (Chaplin and Auto-AVSR, read together as `pair.read_together`), tuned on both people's takes, reads each person's unseen phrases no more than 3.0 points worse than that person's own tuned pair, so the live app can use one model for both people.

## Why

`step-3-pooled-tuning.md` asked whether pooling makes Chaplin **better** (limit +3.0) and it did not: +0.8 on average (p1 -1.6, p2 +3.1). That run was not designed to show pooling is **not worse**, so it cannot be reused for that claim. `step-3-pair-cv.md` showed the own-person pair beats Chaplin alone (p1 66.0%, p2 78.5%), and the app reads with the pair, so the pair is what a pooled model has to match.

## Method

Same five phrase folds for both people (`phrase_fold`), as in `pooled.py` and `pair_cv.py`. For each fold `k`:

1. **Own pair**, per person: Chaplin and Auto-AVSR each tuned on that person's takes of the other four folds. This repeats `pair_cv.py`'s `together` reading.
2. **Pooled pair**, once per fold: Chaplin and Auto-AVSR each tuned on **both** people's takes of the other four folds.
3. Read each person's mouthed takes of fold `k` with their own pair and with the pooled pair.

A phrase is never on both sides: everything trained on folds other than `k` is tested only on fold `k`, for both people. Training clips: aloud and mouthed, the `tune.py` recipe, 8 epochs.

Code: `src/silent_dive/pooled_pair.py`, a subclass of `pair_cv.py`'s trainer, reusing `pooled.split` and `pooled.check_split`.

**Reuse with a spot check (chosen by Ahan on 2026-12-22, before any run).** The own pairs' readings were saved by the passing run (`runs/pair-cv-results-readings`), with the same seed, recipe and clips (settings hash `12dbdb61b0a5f556`, checked before the run). They are reused, and only the pooled pair is trained in every fold. To prove the setup still builds the model that passed, the own pair is retrained in fold 1 and its readings there are compared with the saved ones. This roughly halves the run. The pass limit is unchanged.

## Check

- **Command:** `caffeinate -i uv run python -m silent_dive.pooled_pair --reuse-own` (writes `runs/pooled-pair-results.md`)
- **Passes when:** all of these hold, as written in the results file.
  1. For **each** person, the pooled pair's words right is **no more than 3.0 points below** their own pair's, on the same clips.
  2. For each person, the right command in the top 3 of the command list does not drop.
  3. No test phrase appears in any training set. The script checks every training set it trains: the two pooled models in each fold and the two own models per person in fold 1 (14 in all).
  4. Every number shows its 95% range (paired bootstrap for differences), the Mac it ran on, and the seed.

**Sanity check before reading check 1:** the own pair must reproduce `step-3-pair-cv.md`'s `together` result on the same seed and recipe (p1 66.0%, p2 78.5%), within 1.0 point. With reuse, the reused readings are those numbers by definition, so the check is made where the own pair is retrained: in fold 1, each person's retrained words right must be within 1.0 point of the saved readings on the same clips. If it is not, the setup differs from the passing model: stop and find out why, and do not read the pooled numbers.

If 1 or 2 fails, the result is "the app keeps one tuned pair per person". That is a result, not a reason to change the limit.

## Limits

- **Files it may change:** new `src/silent_dive/pooled_pair.py` and `tests/test_pooled_pair.py` only. It imports from `pair.py`, `pair_cv.py`, `pooled.py`, `tune.py`, `score.py` and `clip.py` and does not edit them.
- **Most attempts:** 3. Stop earlier if the same failure happens twice, and leave a message in [comms](../comms/README.md).
- **Needs a person for:** Jack confirming the 3.0-point limit before the run; Jack's yes to using his takes (given for `step-3-pooled-tuning.md`, to be re-confirmed for this model). The pooled models contain both faces: they stay in `runs/`, are deleted after reading, and are never shared or published.
- **The point estimate decides, not the range.** With one seed and 50 phrases per person, ranges will be wide; a pass says "no loss larger than 3 points was seen", not "no loss". Say so in the result.
- **More data is mixed up with more training steps.** The pooled pair trains on about twice the clips for the same 8 epochs. Say so in the result.
- **Run it with `caffeinate -i`, on power.** Expect about 40 to 50 minutes: one pooled pair per fold, plus the own pairs in fold 1. Readings are saved per fold so `--resume` can continue after a crash.
- **Smoke run first:** `--smoke` (1 fold, 2 epochs, a few clips) proves it runs; its numbers mean nothing.

## Attempts

| # | What changed | Result | Evidence | Next |
|---|---|---|---|---|
| 0 | Limit chosen: pooled pair at most 3.0 points below own pair, per person; top 3 not lower | Chosen by Ahan, then confirmed by Jack (told to Claude by Ahan, 2026-12-22), before any run | commits `bd99365`, `98d0e8f` hold the limit | Write the script and smoke-run it |
| 1 | Smoke run, `--reuse-own --smoke` (1 fold, 2 epochs, 4 phrases): proves the pipeline runs | Ran in 0.6 min; all checks produced, 6 of 6 training sets checked. Numbers mean nothing | `runs/smoke/pooled-pair-results.md` (git-ignored) | Full run |
| 2 | Full run, `caffeinate -i uv run python -m silent_dive.pooled_pair --reuse-own`, seed 0, 8 epochs, Apple M5 Pro 24 GB, on power. Started 2026-12-22 00:08 | Took 38.2 min. **Sanity PASS** (fold 1 retrained: p1 81.1% = 81.1%, p2 73.0% = 73.0%, 10/10 readings identical each). **Check 1 FAIL**: pooled minus own, words right, p1 -3.1, p2 -4.7 (limit -3.0). **Check 2 FAIL**: top 3 p1 47 → 45, p2 49 → 48. Check 3 PASS, 14 of 14 | `runs/pooled-pair-results.md`, `runs/pooled-pair.log` (git-ignored) | Stop. The limit stays. See Result |

## Result

**The app keeps one tuned pair per person.** One pair tuned on both people read each person's unseen phrases worse than their own pair. Mouthed commands, 5 phrase folds, one seed, Apple M5 Pro 24 GB, the same recipe for every model:

| Person | Own pair | Pooled pair | Pooled minus own (95% range) | Top 3, own → pooled |
|---|---|---|---|---|
| p1 | 66.0% (54.5 to 75.8) | 62.8% (53.6 to 71.6) | -3.1 (-11.1 to +4.7) | 47 → 45 of 50 |
| p2 | 78.5% (70.2 to 86.3) | 73.8% (65.6 to 82.0) | -4.7 (-9.5 to -0.5) | 49 → 48 of 50 |

- **Both checks fail on the point estimate.** p1's loss is just past the limit and its range includes zero. p2's whole range is below zero, so for p2 the loss is unlikely to be noise.
- **The setup is the passing one:** the own pair retrained in fold 1 matched the saved readings word for word, so reusing the other folds is sound.
- **By model:** pooled Chaplin alone matches `step-3-pooled-tuning.md`'s arm B exactly (57.1% and 70.2%), as expected. Pooled Auto-AVSR lost for p1 (62.3 → 57.6) and was about level for p2 (73.3 → 74.3). Yet for p2 the pooled models read together lost 4.7 points (78.5 → 73.8) while each alone was level or better: the own pair gained more from combining two models than the pooled pair did. Why is not shown here.
- **Not separated:** the pooled models trained on about twice the clips for the same 8 epochs, so more data and more training steps are mixed. One seed: training luck is outside the ranges.
- Together with `step-3-pooled-tuning.md` (pooling did not help Chaplin, +0.8), two people's data in one model does not help either person on this data. It says nothing yet about a model trained on many people, which is a different question (see the discussion of calibration for new users).

The 3.0 limit was not changed. The pooled models were deleted after reading. The script and its test were removed from the repo on 2026-12-22, once this loop was closed; both are in git at commit `a6f8e01`.
