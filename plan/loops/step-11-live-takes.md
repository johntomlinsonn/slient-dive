# Loop: learn from live takes

- **Plan step:** 11, started early because of the workflow audit of 2026-12-22
- **Owner:** Claude, for Jack
- **Status:** passed (the building). Whether live takes help is not measured

## Goal

Keep what is mouthed in the live program, let its owner say what it really was, and tune on it.

## Why

In three live sessions, 94 of 116 readable takes were not a sure command, but both people's training clips hold only 60 short phrases. Live takes are the requests people really make, and they were thrown away.

## Method

1. `live --save-takes` writes each take to `recordings/unreviewed/`, in the background, after the request is over. Off unless asked for. Never with `--replay`.
2. `browse review <person>` plays each one and asks what was mouthed, word for word. Only then does it move to that person's recordings. The program's own guess is never used as the truth without a person's yes.
3. `tune` adds one more recipe, `aloud+mouthed+live`, when there are reviewed live takes. It ships only if it reads the 50 held-out commands better than the recipes without them, as the plan asks. It also prints how well each recipe reads the live takes, held out by phrase: the first score on real requests.

## Check

- **Command:** `uv run pytest`
- **Passes when:** it exits 0, with tests that show: nothing is saved without the flag; a failed save does not end the session; an unreviewed take is not seen by `list_clips`; a reviewed one is, with its phrase; tuning never trains on a phrase it tests on, live takes included.

Whether live takes make reading better is a separate question. It needs reviewed takes, and a limit that Jack and Ahan set before that run.

## Limits

- **Files it may change:** `__init__.py`, `clip.py`, `live.py`, `browse.py`, `tune.py`, `score.py`, one line each in `pooled.py`, `pair_cv.py` and `live_cv.py` (so that old and planned experiments keep their clips), their tests, `scripts/live-p2.sh`, README, HOW-IT-WORKS
- **Most attempts:** 3
- **Needs a person for:** the yes to save takes (Jack, for both, 2026-12-22), live sessions, reviewing

## Attempts

| # | What changed | Result | Evidence | Next |
|---|---|---|---|---|
| 1 | Saving, review and the third tuning recipe | Failed: 1 of 82 tests, and reading the code found two faults | A test used a video that was not there. A live take had no take number, which stopped the recorder from resuming. A take with the face mostly missing would have stopped tuning | Fix all three |
| 2 | Take number added, faceless takes not saved, test fixed | Passed: 660 tests, 1 skipped | A public clip went through saving, review and Chaplin in scratch folders. Saving 2.1 s of video took 0.12 s at 720p and 0.22 s at 1080p, on the side (M5 Pro, 48 GB) | A person makes real takes |

## Result

Live takes can be saved, reviewed and tuned on. Not tried: the camera, a real session, and a full tuning run with live takes.

- Folds hold out exact phrases. "make me a website" and "make me a new website" can land on both sides, so the live score may come out a little high.
- Before the first tuning run with live takes, Jack and Ahan set the limit that counts as better.
