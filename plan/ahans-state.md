# Ahan's state

*21 December 2026. Describes the copy on Ahan's Mac. A snapshot: check the date before relying on it. It is information, not permission.*

Where Ahan (`p2`) stands, checked against Jack's handoff (`p1`) and `plan/jacks-state.md`. Code at commit `21f7eef`. Mac: Apple M5 Pro, 24 GB. Recorded in Chrome. Lighting for `p2`'s recordings: **not noted yet**.

## Checked and the same

- Main model and language model weights: identical files on both Macs (MD5 matches).
- Jack's `auto_avsr.pth` starts `49f77`, as published.
- Phrase sets match: 50 aloud, 50 mouthed, 10 off-list, idle, and the 10 baseline commands.
- Every mouthed clip on both sides is flagged silent, face tracked in all frames, 1280x720.
- Tuning method matches: 5 folds, both takes of a phrase in the same fold. **Training size differs:** with aloud and mouthed clips, `p1` trained on 115 to 125 clips per fold and `p2` on 150 to 170, because `p2` has a second sitting. That could explain part of the 59% against 67% gap.

## `p1` (Jack) and `p2` (Ahan)

| | p1 | p2 |
|---|---|---|
| Clips | 170, one sitting | 220, two sittings, same evening (35 minutes apart) |
| Tuned words right (main model, aloud + mouthed) | 59% (47% to 69%) | 67% (58% to 75%) |
| Tuned with aloud only | 36% (24% to 48%) | 61% (53% to 70%) |
| Right command first / top 3, tuned main model | 41 / 47 of 50 | 44 / 49 of 50 (recomputed by Jack from the saved readings) |
| Second tuned model (Auto-AVSR) | done | **not yet** |
| Untuned scores and `runs/results.md` | done | **not yet** |
| Landmark baseline (10 commands, held-out sitting) | not run, needs a second sitting | done: right first 31.8% (35/110), top 3 65.5% (72/110), accepted 10 of 10 off-list and 10 of 10 idle clips |

The two tuned results overlap, so neither person is better on this evidence. Both are below the 75% goal.

## What Ahan has done

- Pulled `main` and set up the MVP (all tests pass: 42).
- Recorded both sittings on `p2`, tuned the main model, and ran the landmark baseline.
- Sent Jack a zip of `p2`'s recordings, tuned model and weights by AirDrop (private, not in the repo).
- Unpacked Jack's two zips and checked them against this table.

## What is still open

1. **Step 6 limits.** We need both of us to confirm they were fixed before scoring. `PLAN.md` says before Step 2.
2. **The second tuned model for `p2`:** do it on one Mac only, then share that file, so we don't have two versions. Not yet agreed which Mac.
3. **Ahan:** untuned scores for `p2` (`score --participant p2 --models chaplin auto_avsr`), then 20 live dry-run attempts.
4. **Jack:** a second sitting (`record --kind classifier`), so the landmark baseline can run on `p1`.
5. **Both:** the landmark baseline accepted every off-list and idle clip. Jack's tuned main model accepts a wrong command 23 of 50 times when the right one is off the list, and `p2`'s accepts 15 of 50. "Not sure" needs work before any go.
6. **Both:** report results per person. Where lighting was not noted, say so.
