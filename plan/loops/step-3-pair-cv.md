# Loop: two tuned models together, measured on phrases they never trained on

- **Plan step:** 3 (tuning), preparing Part 2
- **Owner:** Ahan, with Claude
- **Status:** planned. Jack and Ahan agreed the 3.0-point limit on 2026-12-21, before any full run (reported by Ahan; see Attempts). Waiting on the code.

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

## Result

What we learned, and where it was saved (AGENTS.md or a skill).
