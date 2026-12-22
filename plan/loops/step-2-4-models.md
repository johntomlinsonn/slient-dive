# Loop: score, tune and rank

- **Plan step:** 2, 3 and 4
- **Owner:** Claude, for Jack
- **Status:** running. First real mouthed score: 59% of words with the shipped model, 66% with a helper model. Goal is 75%

## Goal

75% of words right on mouthed phrases the model never trained on, and the right command first from a list of 100.

## Check

- **Command:** `uv run python -m silent_dive.tune --participant p1`, then `uv run python -m silent_dive.score --participant p1`
- **Passes when:** the mouthed row of `runs/results.md` reaches 75% word accuracy (limits: Step 6 of the plan, unchanged)

## Limits

- **Files it may change:** `src/silent_dive/models.py`, `score.py`, `tune.py`, `rank.py`, their tests
- **Most attempts:** 3
- **Needs a person for:** recordings

## Attempts

All on an Apple M5 Pro, 48 GB, with Chaplin's model. **These people speak aloud and the model sees video only. None of this is a mouthing score.** Brackets are 95% ranges.

| # | What changed | Result | Evidence | Next |
|---|---|---|---|---|
| 1 | Untuned, GRID s1 and s4, 50 clips each ("set red with b eight again") | 26% and 19% of words; right command first 100 of 100, from 50 | `score --root samples/clips` | Tune |
| 2 | Untuned, 100 captions from 2 presidential addresses | 72% (68 to 76) of words; right phrase first 98 of 100 | same | Tune |
| 3 | Tuned, 5 folds, on 80 (addresses) or 40 (GRID) clips | Addresses 79% (75 to 82), a paired gain of 6.6 points (4.0 to 9.3). GRID s1 72% (66 to 78), s4 74% (68 to 80) | `tune --root samples/clips` | Real mouthing |
| 4 | Whole flow on a fake participant with wrong labels | Ran end to end; right first 0 of 20, as it should be | one-off check | - |
| 5 | Control: same clips with frames scrambled, or one frame frozen | Right first 1 of 50 each, against 48 of 50 | one-off check | - |

False accepts with the right command taken off the list: 30% to 0% (s1) and 8% to 0% (addresses) after tuning, while refusing 7 to 8% of real commands.

### On real mouthed takes (p1, one sitting, 50 mouthed commands, phrases never trained on)

| Reader | Words right | Right first of 100 | In top 3 |
|---|---|---|---|
| Chaplin, untuned | 17% (5 to 28) | 26 of 50 | 40 of 50 |
| Auto-AVSR, untuned | 30% (18 to 42) | 35 of 50 | 46 of 50 |
| USR 2.0, untuned | 25% (14 to 35) | cannot rank | - |
| Chaplin, tuned on aloud only | 36% (24 to 48) | 35 of 50 | 44 of 50 |
| Chaplin, tuned on aloud and mouthed (what `tune` ships) | 59% (47 to 69) | 41 of 50 | 47 of 50 |
| Auto-AVSR, tuned the same way | 62% (51 to 73) | 38 of 50 | 45 of 50 |
| Both tuned, together | 66% (54 to 76) | 42 of 50 | 47 of 50 |

"Together": each model gives its 5 best readings, both score all of them, the highest sum wins. Against tuned Chaplin
alone that is +7.3 points (-1.1 to +17.3), so not certain on 50 takes. On the 100 public address clips, untuned, it was
+4.8 (+2.4 to +7.5). It does not help picking from the list. The browser demo reads this way (`pair.py`); the
dry-run demo only picks commands, so it keeps the main model.

USR 2.0 added 1 point to the other two untuned and needs about 5 s per take, so it was dropped. Its reader and the importer for the public sample clips were removed on 2026-12-22; both are in git at commit `a6f8e01`.

### Second person (p2: 50 mouthed commands, plus a second sitting of 50 baseline takes the same evening)

| Reader | Words right | Right first of 100 | In top 3 |
|---|---|---|---|
| Chaplin, tuned on aloud only | 61% (53 to 70) | 45 of 50 | 50 of 50 |
| Chaplin, tuned on aloud and mouthed (what `tune` ships) | 67% (58 to 75) | 44 of 50 | 49 of 50 |

Same phrases and fold rules as p1, tuned on p2's own Mac. p2 has no helper model yet and no untuned scores. The landmark
baseline, which needs two sittings, got 35 of 110 on the 10 baseline commands. By Step 6 of the plan, both people land on
"decide together": below 75% of words, below 90% right first, above 90% in the top 3.

**Bug found and fixed:** holding the key and doing nothing gave a sure command on 10 of 10 idle takes. The model read
nothing, but the code scored the letter "a" in its place. An empty reading is now always "not sure": 0 of 10, and none of
the 100 command takes read as empty on the held-out tuned models. `runs/readings` made before the fix still say 10 of 10.
Off-list phrases are still accepted 2 of 10 times, and 23 of 50 when the right command is taken off the list.

## Result

The method works on this Mac without a cloud GPU. Still open:

- **Mouthing itself.** Aloud takes read better than mouthed ones (74% against 59%, tuned). Mouthed takes in training helped most (36% to 59%), so more of them is the first thing to try.
- **Weights from Google Drive.** `scripts/setup.sh` was refused (quota), but signed in to Chrome both files downloaded. Move them to `weights/auto_avsr.pth` (MD5 starts 49f77, as published) and `weights/usr2_huge.pth`.
- The pretraining sets include public YouTube talks, so the address clips may flatter the untuned score.
