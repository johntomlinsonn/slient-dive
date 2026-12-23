# Loop: tune on longer requests, and beat the baseline on the test requests

- **Plan step:** Part 3, rows 1 and 2 (collect real requests, tune on them)
- **Owner:** Ahan, with Claude
- **Status:** passed, 2026-12-22, for `p2`. The app uses the new models since the same day (see the last section).

## Goal

Raise free reading of longer requests for `p2` from the baseline of 31.0% words right (tuned Chaplin with Auto-AVSR on the 100 test requests) to at least 41.0%, without making the short commands worse.

## Why

[step-3-request-test-set.md](step-3-request-test-set.md) measured 20.8% (Chaplin) and 31.0% (pair) on 100 longer requests, against 67% and 78.5% on short commands. The untuned models score 7.1% and 13.4%, so tuning on the commands helps, and what is missing is data like the requests. Earlier runs gave the same sign: `p2` words right on commands rose from 52.9% to 67.0% as the training data went from 25% to 100%. How much of that carries to requests is not known: it is what this loop measures.

## Method

1. **Training requests:** 150 requests in `src/silent_dive/train_requests.py`, written apart from the test set. Each is a near-copy of no test request, no phrase in `phrases.py` and no other training request (`uv run python -m silent_dive.train_requests` checks 44,175 pairs). Same style and length (6 to 12 words), generic names only.
2. **Recording:** a new clip kind `trainreq`, mouthed, one take each, by `p2` on Ahan's Mac, all 150 in one sitting (`scripts/record-train-requests.sh`, about 15 to 20 minutes; resumable, and `1`, `2` or `3` records a third if a break is wanted). Ahan read and approved all 150 requests on 2026-12-22. (Aloud takes are left out of the first run: aloud-only tuning scored far below tuning with mouthed takes.) Nothing recorded leaves the Mac.
3. **Recipes**, all tuned the way `tune.py` does (5 folds, 8 epochs, learning rate 5e-5), with the commands' aloud and mouthed takes as today plus:
   - **B:** the 150 training requests, once each.
   - **C:** the 150 training requests, twice each (heavier weight).
4. **Choosing between B and C uses only the training requests:** 5 folds over the 150 (seeded by phrase), words right on the held-out fold. The 100 test requests are not read until the choice is made.
5. **The test is run once:** the chosen recipe is tuned on all 150 plus the commands, for Chaplin and Auto-AVSR, and read on the 100 test requests. The result is compared with `p2-pair.baseline.json` with `--compare`.
6. **The floor:** the same recipe, tuned with `tune.py`'s 5 folds over the 50 short commands (held out by phrase, as before), must keep Chaplin alone's words right on those commands at or above 60% (it was 67.0%).

## Check

- **Commands, in order:** `uv run python -m silent_dive.train_requests` (list clean) and `uv run pytest`; after the sitting `uv run python -m silent_dive.tune_requests --participant p2 --stage choose`, then `--stage floor`, then `--stage final` (each with `--lighting "..."` where it asks); then `uv run python -m silent_dive.requests --participant p2 --reader pair --tag req --lighting "..."` (and `--reader chaplin --tag req`); then `uv run python -m silent_dive.requests --compare runs/requests-readings/p2-pair.baseline.json runs/requests-readings/p2-pair-req.json`. The final models are saved as `runs/tuned-p2-req*.pth`, so the baseline models and readings are never overwritten.
- **Passes when:** all of these hold.
  1. **Gain:** words right of the tuned pair on the 100 test requests is at least 10 points above the baseline, and the paired 95% range stays above zero (`--compare` prints PASS).
  2. **Floor:** words right on the 50 short commands, tuned Chaplin alone, held out by phrase, is at least 60%.
  3. **No leakage:** the training list has 0 near-copies (printed with the pair count). A test shows `tune` trains on `trainreq` takes and on no `request` take, and the 100 test clips are never in a training set. Recipe B or C was chosen without reading the test requests.
  4. Every number says the Mac, the date, the commit and the lighting (or "not noted").

If check 1 or 2 fails, the result is "no sufficient gain" or "short commands got worse". The limits do not change to make an attempt pass.

## Limits

- **Files it may change:** new `src/silent_dive/train_requests.py`, `src/silent_dive/tune_requests.py` (the three stages) and `tests/test_train_requests.py`; `clip.py` (`KINDS`), `record.py` (the `trainreq` kind and thirds; `record.html` needed no change), `pooled.py`, `pair_cv.py`, `live_cv.py` and `score.py` (one line each: leave `request` and `trainreq` clips out of their clip lists, so old experiments neither read the test requests nor change their `--resume` hash), `tune.py` (a constant for the trained kinds, `usable(repeat=)`, `cross_validate(split=, folder=)`, and leaving `trainreq` out of `tune.main`'s clip list), `requests.py` (`--tag`), their tests, and `scripts/record-train-requests.sh`. Nothing else, and not the planner, recipe, bridge or memory code.
- **Most attempts:** 3. Stop earlier if the same failure happens twice, and leave a message in [comms](../comms/README.md).
- **Needs a person for:** recording (about 150 takes), the tuning runs (long: about 25 minutes per full tuning, with several), and any sharing of a tuned model (it holds a face).
- **Side figure (reported with the result, not replacing check 1):** 10 of the 100 test requests share at least 60% of their words with some training request (9 training requests), just under the 70% near-copy line, so part of a gain could be learned templates. The result also gives words right without those 10 test requests, found by `share >= 0.6` over different words, computed before `final` is scored.
- **The B or C choice is weak evidence:** one seed and 150 requests, so a small gap is noise. The result prints the paired C minus B range, and the winner's own held-out score is not a result; a tie goes to B. The choice uses Chaplin alone and is applied to both readers.
- **The test requests stay untouched.** They are scored once for the chosen recipe. Reading them for every candidate would turn them into a training signal.
- **Only `p2`,** one Mac, one tuned model per reader, the same afternoon's sitting for the test set. A gain here does not show it works for anyone else.
- **Unknown beforehand:** whether 150 more takes lift the pair from 31% to 41%. Earlier data gains on the commands do not give a safe prediction for requests.

## Attempts

| # | What changed | Result | Evidence | Next |
|---|---|---|---|---|
| 0 | Limits set: gain of at least 10 points over 31.0% with the paired range above zero; floor of 60% words right on the short commands | Agreed by Ahan, 2026-12-22, before any run | this file | Build the `trainreq` kind, the recipes and the tests |
| 1 | List of 150 drafted by Claude. A first draft had 44 near-copies (43 of a short command, 1 of a test request) and one request of 13 words; they were reworded | List clean: 150 requests, 6 to 12 words, 44,175 pairs, 0 near-copies. Ahan read and approved all 150 on 2026-12-22 | `uv run python -m silent_dive.train_requests`, 2026-12-22 | Ahan reads the list; then build, review, record |
| 2 | Recording, recipes B and C, the three stages (`choose`, `floor`, `final`) and `--tag` scoring built. It adds: each stage refuses unless all 150 training takes and all 50 command takes are present, silent and tracked; a stage refuses if the experiment hash (clip ids, epochs, learning rate) differs from the last; `final` refuses if the floor did not pass unless `--even-if-floor-fails`; `final` never writes `runs/tuned-p2.*` | Built, not run: 762 passed, 2 skipped, with fakes only. No real tuning, training or reading; no training-request clip exists; the recorder page with `trainreq` not opened in a browser | `uv run pytest -q`, Ahan's Mac, 2026-12-22 | Independent tests and review, then Ahan reads the list and records 150 takes |
| 3 | Independent tests (about 105 more) and independent review of the whole diff. Tests: 869 passed, 2 skipped, fakes only. The recorder page with `trainreq` was started once on a spare port with no camera: 150 items, mouthed, `can_tune` false, no take saved | Review found nothing that trains on a test request, overwrites the baseline, or moves a limit. Fixes made: a failed floor now stays visible (a WARNING when scoring, a row note in `--merge`, a line in `--compare`); `pooled`, `pair_cv`, `live_cv` and `score` no longer read the request clips; the B or C choice prints the paired C minus B range; `--only-helper` is refused outside `final`; the side figure above is fixed before scoring | `uv run pytest` and the review, Ahan's Mac, 2026-12-22; no real model has run through `tune_requests.py` | Ahan finishes recording; clips checked; then `choose`, `floor`, `final`, scoring |
| 4 | Ahan recorded all 150 takes in one sitting (`trq`, 2026-12-22 17:30 to 17:42). Tests added for the review fixes. `--compare` now prints the side figure (without the 10 look-alike test requests), fixed in code before any scoring | Clips: 150 phrases once each, all mouthed, silent, face tracked in every frame, 1280x720. Tests: 2 failed at first, because the lists of allowed fields in saved files lacked the two new fields (`floor_passed`, `c_minus_b`); the lists were extended. Then 878 passed, 2 skipped. The last fixes were not reviewed a second time | Clip metadata and `uv run pytest -q`, Ahan's Mac, 2026-12-22 | `choose`, once Ahan says go |
| 5 | `choose` started on Ahan's Mac (M5 Pro 24 GB), then stopped at Ahan's request to move the training to a second Mac | Stopped after 3 of 10 tunings (recipe B, folds 1 to 3, 255 to 260 s each for 320 clips). **No score was computed or seen**, so the restart chooses nothing with hindsight | The run's log, 2026-12-22 | Restart `choose` on the second Mac. Ahan, the owner of the takes, asked for the move by AirDrop: mouth crops and `meta.json` of the 350 training takes only, without video, audio, landmarks or the 100 test requests. The final score is read on Ahan's Mac, where the baseline was read |
| 6 | `choose` run in full on the second Mac (M5 Pro, 48 GB, 2026-12-22 19:04), then checked on Ahan's Mac (M5 Pro, 24 GB). A control was added: the models in use today, which never saw these takes, read the same 150 training requests | Chaplin alone, words right on held-out training requests: B 59.3% (54.7 to 64.0), **C 61.6%** (57.3 to 66.1). C minus B +2.3 (0.0 to +4.8), so B or C is close to a coin toss; C by the rule set before. **Control:** today's Chaplin 39.1% (34.2 to 43.9), today's pair 46.9% (42.6 to 51.3). C minus today's Chaplin **+22.6** (+18.0 to +27.3); whole requests right 2.0% to 12.7%. Not a pass: these are not the test requests | Scores recomputed from the returned readings, same clips and settings, 10 of 10 training sets without a leak; `runs/train-requests-choice.md`, `runs/train-requests-readings/`. 276 tests of the request, training, pair and recorder code pass | `floor` on the second Mac, once Ahan says go |
| 7 | `floor` for recipe C on the second Mac (M5 Pro, 48 GB, 2026-12-22 20:25), checked on Ahan's Mac | **PASS (check 2):** Chaplin alone 77.5% of words right (69.5 to 84.7) on the 50 short commands, held out by phrase; 60% needed. Before, 67.0%: paired gain +10.5 (+3.6 to +17.6); 15 commands better, 30 the same, 5 worse. Right command picked first 45 of 50 (was 44); wrong command accepted when the right one is off the list 6 of 50 (was 15); real command refused 3 of 50 (was 3) | Recomputed from the returned readings; same clips and settings, 5 of 5 training sets without a leak, 0 near-copies between training requests and commands; `runs/train-requests-floor.md` | `final` on the second Mac, then one scoring on the 100 test requests on Ahan's Mac |
| 8 | `final` with recipe C on the second Mac (500 clips, 354 s and 350 s), then the 100 test requests read **once** per reader on Ahan's Mac (M5 Pro, 24 GB, 2026-12-22, lighting not noted, commit `0814672` + uncommitted changes) | **PASS (check 1):** pair 63.7% of words right (58.4 to 68.7) against 31.0%: **+32.7 points** (+27.4 to +38.3). Without the 10 look-alike requests +31.7 (+26.1 to +37.7). Chaplin alone 51.9% (46.2 to 57.3) against 20.8%: +31.2 (+25.3 to +37.3). Whole requests right, pair: 12% (was 1%). 82 requests better, 12 the same, 6 worse | `runs/requests-readings/p2-pair-req.json` and `p2-chaplin-req.json`; baseline files unchanged; both model files fit the code with finite values; full suite 1,070 passed, 2 skipped | A person decides whether the app uses the new models |

What attempt 6 does not show: the held-out takes come from the same sitting as the takes trained on, so part of the +22.6 may be the sitting (light, distance, pace) and not carry over. The training requests are also easier for today's models than the test requests (39.1% against 20.8%; why is not known), so 61.6% must not be set beside the 20.8% baseline.

## Result

**Passed.** All four checks hold: gain +32.7 points (10 needed, range above zero), floor 77.5% (60 needed), no leakage, conditions noted.

**A slip, outside this loop:** on the same day, 20 of the 100 test requests were also read with the *older* models at five search settings, before this rule was seen ([step-12-reader-speed.md](step-12-reader-speed.md)). No new model read them then, the result was dropped, and no setting was chosen by it.

Limits of this result: one person, one Mac, takes of a single day, lighting not noted. 88% of requests still have at least one wrong word. The 100 test requests have now been scored for one tuned recipe: do not choose between further recipes with them.

## Before the app uses the new models

Rule written before the run, 2026-12-22: the app switches for `p2` only if the new **pair**, tuned with recipe C and read on the 50 short commands held out by phrase (`pair_cv.py`'s 5 folds), is not worse than the old pair in the same test: at least 78.5% of words right **and** the right command first for at least 44 of 50. If either is lower, Ahan decides. The old models are kept as a backup.

**Switched before that test had finished, 2026-12-22, at Ahan's request.** The rule above was not met or failed at that moment: 1 of 5 folds was tuned and no score had been seen. The run goes on, and its result is added here either way. If it misses a limit, Ahan decides again.

**Result, 2026-12-22 21:57 (Ahan's Mac, M5 Pro, 24 GB, 59 min): both limits met, so the switch stands.** The new pair, held out by phrase, 10 of 10 training sets without a leak (`runs/pair-cv-req-results.md`):

| `p2`, 50 short commands | Words right | Exactly right | Right command first |
|---|---|---|---|
| Old pair | 78.5% (70.2 to 86.3) | 26 | 44 |
| New Chaplin alone | 77.5% (69.5 to 84.7) | 23 | 45 |
| **New pair** | **82.2%** (73.7 to 89.6) | 31 | 44 |

The new pair against the old one is +3.7 points (-3.2 to +10.8): not worse, but not shown to be better. Against new Chaplin alone it is +4.7 (+1.1 to +8.7) in words and no better at picking the command. 44 of 50 is exactly the limit. 4 of the 6 misses are a phrase that looks the same on the lips as another on the list (cab and tab, male and mail, bin and pin, baste and paste).

Speed, a one-off timing whose script was not kept (`web.closest` then `web.readings` on 12 command and 12 training-request takes, median, beam 5, Ahan's Mac, M5 Pro, 24 GB, 2026-12-22, while the GPU was training): new and old pair the same within 0.03 s; new Chaplin alone 0.58 s against 0.65 s for the pair on commands, 0.97 s against 1.20 s on longer requests.

How the app picks: `rank.in_use()` takes `runs/tuned-<person>-req*` when all three files are there and the short commands passed the floor, else `runs/tuned-<person>*`. The live app and both demos ask it; `requests.py` does not, so the baseline is still scored with the baseline models. The old files are unchanged. To go back: rename `runs/tuned-p2-req.json`.

Not measured: the new models with the live app's smaller search (a beam of 5; the 63.7% was read with 40), and their confidence limit (-3.0, set on 100 commands) on the live app's longer command list.
