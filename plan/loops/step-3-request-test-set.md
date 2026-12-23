# Loop: a test set of longer, real requests, never trained on

- **Plan step:** Part 3, row 3 (and the base for rows 1, 2 and 4)
- **Owner:** Ahan, with Claude
- **Status:** passed (2026-12-22): the baseline is measured for `p2` alone, on Ahan's Mac. The gain limit was agreed by Ahan, who reports that Jack agrees; Jack's own confirmation is open. The test set size and the near-copy rule are **proposed, not yet agreed**.

## Goal

Make one command that prints, for each person, how many words and how many whole requests the current reader gets right on longer, real requests it has never trained on, so every later change to free reading can be judged by the same measure.

## Why

Every score so far is on 50 short commands (3 to 6 words, 5 folds). Free requests are the weakest part: 94 of 116 live readings were not a sure command, and nothing measures how well they were read. Without this set, we can't say whether more data, the second reader or expected-word bias helps, and the fold scores can come out a little high because near-copies ("make me a website", "make me a new website") can land on both sides.

## Method

1. **A fixed list of requests** in `src/silent_dive/requests.py`: about 100 requests of 6 to 12 words, the sort a person says to an agent ("open the calendar and add lunch with Sam on Friday"). Mix: app and site names, people (generic names only, never real contacts: this repo is public), times and numbers, and multi-step requests. Written by us and checked by both of us; no phrase is copied from a recording.
2. **A near-copy rule** (`is_near_copy`): two phrases are near-copies if one contains the other as a whole-word run, or they share at least 70% of the words of the shorter one. Every request must be a near-copy of **no** phrase in `phrases.py` (commands, distractors, off-list, classifier) and of no reviewed live take of either person.
3. **Recording:** a new clip kind `request`, mouthed only, one take each, recorded by each person on their own Mac in two sittings on different days (about half the list each). The recorder checks for silence and a tracked face as it does today.
4. **Never trained on:** `tune.py` takes only the kinds it lists (`command`, `sample`, `classifier`, `live`), so tuning never trains on `request` clips (a test proves it). `tune.main` also leaves `request` clips out of its clip list so tuning does not read them either: one line added on 2026-12-22, after the review found that `cross_validate` read them (a test covers it). The rule for the later tuning loop: any reviewed live take that is a near-copy of a test request is left out of tuning.
5. **Scoring command:** `uv run python -m silent_dive.requests --participant p1 [--reader chaplin|pair]` reads each request clip with the person's tuned model(s) and prints words right and whole requests right (every word correct), each with a 95% range from resampling requests. It saves the readings so a later model can be compared on the same clips with a paired bootstrap.
6. **Baseline:** the readers in use today, for each person: tuned Chaplin alone, and the pair of tuned Chaplin and tuned Auto-AVSR. `p2` has no helper model, so it needs `tune --participant p2 --only-helper` first, done on one Mac only and then shared, so there is one version.

## Check

- **Command:** `uv run pytest tests/test_requests.py`, then `uv run python -m silent_dive.requests --participant p1 --reader pair` (and `p2`, on its own Mac), then `... --merge` (writes `runs/requests-baseline.md`)
- **Passes when:** all of these hold.
  1. **Leakage:** the list has no near-copy of any training phrase, and a test shows `tune.usable` never returns a `request` clip. The script prints how many pairs it checked.
  2. **Size:** at least 100 request takes per person are scored, each with a face tracked and checked silent.
  3. **Enough to see a gain:** the 95% range for words right is **at most 8 points wide on each side** (half-width) for each person's baseline. If it is wider, record more requests; do not change the limit.
  4. **One command:** the merge prints, per person and reader, words right, whole requests right, ranges, the Mac, the lighting (or "not noted"), the date and the code commit.
  5. **Comparable later:** a test shows the saved readings can be compared on the same clips with a paired bootstrap range.

## Limits

- **Gain limit for the loops that use this set** (agreed by Ahan on 2026-12-22, before any run, who reports that Jack agrees; Jack's own confirmation is open): a change counts as an improvement only if words right on this set is **at least 10 points higher** than the baseline for each person, and the paired 95% range of that gain **stays above zero**. If it does not clear this, it is reported as no gain and not shipped.
- **Files it may change:** new `src/silent_dive/requests.py`, `tests/test_requests.py`; `clip.py` (`KINDS`), `tune.py` (one line: leave `request` out of its clip list), `record.py` and `record.html` (the `request` kind, `--part`, and tuning switched off in a request sitting), `tests/test_record.py`, and the two scripts `scripts/record-requests.sh` and `scripts/score-requests.sh`. No other file. (`record.html`, `test_record.py` and the scripts were added to this list on 2026-12-22, after the build showed they were needed.) It does not touch the planner, recipe, bridge or memory code, so it can run beside the agent-memory work.
- **Most attempts:** 3. Stop earlier if the same failure happens twice, and leave a message in [comms](../comms/README.md).
- **Needs a person for:** agreeing the list, the size and the near-copy rule; recording (about 15 minutes per sitting, camera and microphone permission); the second sitting on another day; Jack's yes for anything of his that is scored on another Mac (default: each person scores on their own Mac, and only numbers are shared).
- **Precondition for tuning on live takes** (Part 3 rows 1 and 2, not built yet): `tune.usable` must leave out reviewed live takes that are near-copies of a request, with a test. Today the scorer only warns, and only for the person scored. Until then, **do not say any of these 100 requests in a live session with `--save-takes`**, or review such a take into the recordings.
- **Only `p2` for now** (Jack left out by Ahan on 2026-12-22): the +10 point limit is reported for `p2` alone until `p1` is added.
- **The request recordings are never committed or sent anywhere.** Only the phrase list and the result numbers are in the repo.
- **Two people, one Mac and camera each.** The set shows how the reader does for us; it does not show how it does for other people.
- **Lighting:** note it for each sitting. `p2`'s earlier lighting was never noted.
- **Time cost (estimate):** reading about 100 clips takes a few minutes per reader.

## Attempts

| # | What changed | Result | Evidence | Next |
|---|---|---|---|---|
| 0 | Gain limit agreed: at least +10 points of words right for each person, paired range above zero | Agreed by Ahan, 2026-12-22, before any run. Jack's own confirmation is open | this file | Agree the set size, the near-copy rule and the phrase source; then write the list |
| 1 | List drafted by Claude: 100 requests of 6 to 12 words in `src/silent_dive/requests.py`, with `is_near_copy` and `check_list`. Rule and size as proposed, not yet agreed by Jack | Part of check 1 met: `uv run python -m silent_dive.requests` prints 100 requests, 12,000 pairs checked, 0 near-copies. A first draft had 21 near-copies and one request of 13 words; they were reworded before saving | The run, on Ahan's Mac, 2026-12-22. No reviewed live takes exist yet, so that part of the rule is unchecked | Ahan read and confirmed the list (2026-12-22). Then the tests, the two one-word edits to `clip.py` and `record.py`, and the scoring command |
| 2 | `p2` helper model: not retrained | `runs/tuned-p2-helper.pth` already exists on Ahan's Mac (written 2026-12-21 22:03, after commit `94f911e`) and loads with 610 tensors like the main model. Jack's Mac lacks it. Where it was made is inferred from the time stamp, not logged | `ls` and `torch.load` on Ahan's Mac | Ahan decides whether to share the file with Jack. Baselines for `p2` run on Ahan's Mac |
| 3 | Scope narrowed by Ahan on 2026-12-22: **Jack is left out for now** and is updated later. Only `p2` is recorded and scored, on Ahan's Mac. Ahan confirmed the 100 requests. Scoring command and recorder `--kind request` handed over on branch `request-test-set` | In progress | The `p2`-only baseline cannot show how it does for another person, and the +10 point gain limit is reported for `p2` alone until `p1` is added | Tests, review, then Ahan records two sittings |
| 4 | Scoring command and recorder support built; tuning switched off in request sittings (server refuses, page hides it) after the build found that "Start tuning" would replace the `p2` models the baseline measures; launchers added | Built, not yet measured: 666 passed, 2 skipped. A full path run with `p2`'s real tuned models on 3 synthetic noise clips worked (about 2 s per clip per reader, loading 4 to 5 s; output deleted). No real request clip, no browser check of `--kind request` | `uv run pytest` and that run, on Ahan's Mac (M5 Pro 24 GB), 2026-12-22 | Tests for leakage, scoring and the tuning refusal , review , then Ahan records two sittings |
| 5 | Independent review and fixes. Fixed: `--compare BEFORE AFTER` now applies the +10 point limit (a gain of at least 10 with the paired range above zero), tested at the boundary; the leakage check uses the scorer's own word rule (it split "monday's" differently); `tune.main` leaves `request` clips out so tuning does not read them; `score-requests.sh` stops early below 100 takes and skips a reader that is already scored; `record-requests.sh` stops if the port is in use and opens the page only when it answers; lighting is given for both sittings | Built, not yet measured. Reviewer found nothing that trains on a request clip, replaces the `p2` models in a request sitting, or commits private data. The suite passed after the fixes (see the count below) | `uv run pytest -q`, Ahan's Mac, 2026-12-22 | Ahan records two sittings, then scores; Ahan confirms none of the generic first names (sam, maria, jake, anna) is a real contact |
| 6 | Ahan recorded both sittings (100 takes, `req1` and `req2`) and `scripts/score-requests.sh "not noted"` scored them with `p2`'s tuned models | **Passed, all 5 checks, with one deviation: both sittings were on 2026-12-22 (16:40 to 16:52), not on different days as Method 3 planned.** Chaplin alone 20.8% words right (15.1 to 26.1), 2.0% whole requests (0 to 5). The pair 31.0% (25.7 to 36.0), 1.0% (0 to 3). Range half-widths 5.6 and 5.3 points (limit 8). 100 takes each | `runs/requests-baseline.md`, `runs/requests-readings/p2-*.json`; M5 Pro 24 GB, 2026-12-22 16:57 and 17:01; code at `0b27dcf` plus uncommitted changes. Clips checked first: 100 phrases once each, all silent, all fully tracked, 1280x720 | Read the same clips with the untuned models; then the tuning changes below |
| 7 | Diagnostic, decided before the run: read the same 100 clips with the **untuned** Chaplin and the untuned pair (`--reader chaplin-untuned`, `--reader pair-untuned`; added to `requests.py` with a test), to test whether tuning on 60 short commands hurts free requests. No tuning, baseline files untouched. Reading: untuned at or above tuned would mean tuning hurts; clearly lower, that tuning helps and the lack is data | **Tuning helps.** Untuned Chaplin 7.1% words right (2.2 to 12.7), untuned pair 13.4% (8.8 to 18.0), both 1.0% whole requests. Tuning adds +13.7 points to Chaplin (paired range +7.7 to +19.5) and +17.5 to the pair (+12.7 to +22.5). The pair adds +6.3 over Chaplin when both are untuned (+2.7 to +10.1). The earlier suspicion that short-command tuning hurts free requests is **not supported** | `runs/requests-readings/p2-*-untuned.json`; M5 Pro 24 GB, 2026-12-22; 739 tests passed, 2 skipped. (`--compare` prints PASS or FAIL against the +10 limit even for these diagnostics; that limit does not apply to them) | The lack is data of the right kind: see [step-3-train-requests.md](step-3-train-requests.md) |

## Result

**Baseline, `p2`, 100 mouthed requests never trained on** (M5 Pro 24 GB, 2026-12-22, free reading, lighting not noted):

| Reader | Words right | Whole requests right |
|---|---|---|
| Tuned Chaplin alone | 20.8% (15.1 to 26.1) | 2.0% (0 to 5) |
| Tuned Chaplin + Auto-AVSR | 31.0% (25.7 to 36.0) | 1.0% (0 to 3) |

- The same models score 67% and 78.5% on the 50 short commands. Free requests are far weaker than the command scores show.
- The second reader adds +10.2 points (range +5.8 to +14.9) on requests. That is between two existing readers, not a gain against the baseline.
- **Target for later loops:** words right of about 41% (31.0% plus 10 points), with the paired range above zero (`--compare BEFORE AFTER`). Compare against the pair readings file, copied aside first.
- Words right was about the same for requests of 6 to 8, 9 to 10 and 11 to 12 words (28%, 33%, 30%). Short function words ("called", "it", "that", "in", "on", "to") were found least.
- Not shown: how it does for `p1` or anyone else (Jack left out for now); stability across days (both sittings were the same afternoon); the effect of lighting (not noted); training luck (one tuned model per reader).
- Untuned (diagnostic): Chaplin 7.1%, pair 13.4% words right. Tuning on the short commands helps free requests (+13.7 and +17.5 points); it does not hurt them. What is missing is training data like the requests: see `step-3-train-requests.md`.