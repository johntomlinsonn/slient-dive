# Loop: how many takes does tuning need? (a learning curve on unseen phrases)

- **Plan step:** 3 (tuning), preparing the first-run setup of Step 12 and Part 3 rows 1 and 2
- **Owner:** Ahan, with Claude
- **Status:** on hold (2026-12-22). Free requests come first, so work starts with [step-3-request-test-set.md](step-3-request-test-set.md). The limits below are **proposed, not yet agreed**. Jack and Ahan must agree them (or change them) before any full run.

## Goal

Find out how many of a person's own takes the tuning needs before free reading is useful, so we know what a first run of about one minute can and cannot deliver.

## Why

Today's tuning trains on 115 to 125 clips per fold for `p1` and 150 to 170 for `p2` (aloud, mouthed and the extra classifier takes), about 10 minutes of recording per person. Earlier runs in `runs/pooled-results.md` already tried 25%, 50% and 75% of that data (words right, p1 / p2: 25% 37.2 / 52.9, 50% 42.9 / 64.4, 75% 53.9 / 63.9, 100% 58.6 / 67.0). The 25% arm (20 to 40 clips per fold) is close to a one-minute budget: it averages about 45% and `p1` is under 40%, so it would miss the check below. Read that before agreeing the limits. What those runs did not do is pick the clips by number of takes, or separate mouthed from aloud takes. The only hints are that `p1` went from 17% (untuned) to 59% of words right with the full recipe, and that aloud-only tuning (36% for `p1`) is far weaker than aloud plus mouthed. A first run of one minute holds about 20 takes (3 s each plus prompts; the time per take is a guess to be timed on the first run). If 20 takes reach most of the gain, the one-minute first run can offer free reading. If not, it should offer commands only and let free reading improve from live takes.

## Method

Same five phrase folds as `tune.py` (`phrase_fold`), free reading with Chaplin alone, the `tune.py` recipe unchanged (8 epochs, learning rate 5e-5). For each person and each test fold `k`, the training pool is that person's takes of the other four folds. The test set is always every mouthed take of fold `k`, so all arms are scored on the same takes.

Arms, where **N** counts distinct phrases and uses one take each (the earliest sitting; `p2` has two):

| Arm | Trains on | Time to record (guess) |
|---|---|---|
| `0` | nothing: the untuned model | none |
| `M<N>` | N mouthed takes | N takes |
| `AM<N>` | N phrases, each aloud and mouthed | 2N takes |

N is 5, 10, 20, 30 and 40 for `M`, and 5, 10 and 20 for `AM`. 40 is every phrase in the four training folds, so `M40` is the mouthed commands of the current recipe, without the aloud or classifier takes. The one-minute budget is 20 takes: **`M20` and `AM10`**.

- Which N phrases are used is drawn at random from the training pool, with the subsets nested (the 10 are inside the 20). Both takes of a phrase stay together, as in `tune.py`. The draw is repeated with 3 subset seeds, because which phrases are picked can matter as much as how many. The training seed stays 0.
- Also reported, outside the check: an `M<N>` run with the number of training steps raised to match the full recipe, to tell "too little data" from "too few steps".
- Reported for each arm and person: words right (with a 95% range), right command first and in the top 3 from the command list, and the "sure" limit that `pick_threshold` would set. Gains over arm `0` get a paired bootstrap range.
- Each person's half runs on that person's own Mac. Only the numbers are shared, never clips or tuned models.

## Check

- **Command:** `uv run python -m silent_dive.learning_curve --participant p1` (and `p2`, on its own Mac), then `uv run python -m silent_dive.learning_curve --merge` (writes `runs/learning-curve-results.md`)
- **Passes when:** all of these hold in the results file, for at least one of the two one-minute arms (`M20` or `AM10`), taken as the mean over subset seeds.
  1. **Useful reading.** Words right averaged over the two people is **at least 50%**, and neither person is **below 40%**.
  2. **Useful command picking.** Right command first on the 50 commands is **at least 70% for each person**.
  3. **No leakage.** No test phrase is in any training set. The script checks every training and prints how many checks ran (expected 220: 2 people x 5 folds x 22 trainings, which is 7 arms with a random draw x 3 subset seeds, plus `M40`, which has no draw; arm `0` trains nothing).
  4. Every number shows its 95% range, the Mac it ran on, and the seeds.

If check 1 or 2 fails, the result is what the curve shows, not a reason to change the limit.

Why these limits (proposed):
- The full recipe scores 58.6% (`p1`) and 67.0% (`p2`) on the same folds, 63% on average, so 50% is about 80% of the full result. The goal of 75% is not expected from one minute, so this limit asks for "useful", not "optimal".
- The untuned model scores 17% for `p1`, so 40% for each person is a real gain.
- The full recipe picks the right command first for 41 and 44 of 50 (82% and 88%). The untuned model does it for 26 of 50 (52%) for `p1`. A limit of 70% needs a real gain and is about 85% of the full result.
- Winning with either of two arms is a choice between two tries at one limit. Treat the winner as a finding to confirm, not a result.

How to read the outcome:

| Result | What the first run offers |
|---|---|
| Checks 1 and 2 pass | Free reading and commands after one minute |
| Check 2 passes, check 1 fails | Commands only after one minute; free reading improves from live takes |
| Both fail | One minute is not enough; find the smallest N that passes and set the first run to it |

## Limits

- **Files it may change:** new `src/silent_dive/learning_curve.py` and `tests/test_learning_curve.py` only. It imports from `tune.py`, `score.py`, `models.py`, `rank.py` and `clip.py` and does **not** edit them. It does not touch the planner, recipe or memory code, so it can run beside the agent-memory work.
- **Most attempts:** 3. Stop earlier if the same failure happens twice, and leave a message in [comms](../comms/README.md).
- **Needs a person for:** agreeing the limits (not done), running each person's half on their own Mac, timing a real 20-take session by hand, and Jack's yes to using his takes for tuning experiments (given before for `pair_cv`; ask again for this one).
- **Tuned models hold a face.** They stay in `runs/`, are deleted once read, and are never shared.
- **Run it with `caffeinate -i`, on power.** It writes readings per arm and can resume.
- **Cost (estimate, not measured):** training takes about 0.1 s per clip per pass, so small arms are quick and reading about 50 clips per arm is most of the time. Expect one to two hours per person.
- **One training seed, 3 subset seeds, 50 phrases per person.** The 95% ranges on 50 phrases are about 10 points wide, so gaps of a few points between arms are noise. Report ranges and do not claim more than they support.
- **One evening per person, one lighting.** `p2`'s lighting is not noted. A first run for a new person on another day may do worse.
- **Free reading with one model.** The second reader (Auto-AVSR) is left out so the curve is cheap. The pair adds 7 to 12 points at full data, but how that holds at small N is not measured here.

## Attempts

| # | What changed | Result | Evidence | Next |
|---|---|---|---|---|
| 0 | Limits proposed: mean 50% and neither person under 40% words right, right first at least 70% for each person, for `M20` or `AM10` | **Not yet agreed** by Jack and Ahan | this file | Agree or change the limits, then write and test the script |

## Result

Not run yet. When done, record the curve (a small table of words right by N and person), the winner of `M20` against `AM10`, and what the first run should offer. Add one line to `AGENTS.md` under "Facts we have learned" with how it was measured.
