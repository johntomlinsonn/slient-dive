# Loop: fewer waits when clicking from a picture

- **Plan step:** 12 (our own clicking), after `step-12-freefall-clicks.md`
- **Owner:** Ahan (Claude)
- **Status:** running: the practice check passed; slow pages and real apps live are still to do

## Goal

Less time per request, and fewer mistakes on screens that move, apps that list no controls, and slow pages.

Skydive is the direction, not the check: it streams video into its model. We ask a model one question at a time, about 0.9 s each (Claude `sonnet`, drawn screens, 5 tries each, 2026-12-22), so its reaction time is out of reach this way.

## Check

- **Command:** `uv run pytest -q`, then a dry replay: the real model on drawn screens with a fake panel, old `recipe.py` against new, no real clicks
- **Passes when:** all tests pass; one click in an app that lists nothing takes 1 model call when the click shows, and 2 when it does not (before: 3); the median time of the replay is at least 40% lower
- **With real clicks:** `uv run python -m silent_dive.practice --act`, at least 8 of 10 (the limit in PLAN.md) and a median under 4.6 s (Ahan's run of 2026-12-22, 18:14)

## Limits

- **Files it may change:** `recipe.py`, `panel.swift`, `tests/test_recipe.py`, this file
- **Most attempts:** 3
- **Needs a person for:** the practice run and a live session with slow pages (rule 7)

## Attempts

| # | What changed | Result | Evidence | Next |
|---|---|---|---|---|
| 1 | A picture in the first question when an app lists nothing; no last look after a harmless click that shows; the target is checked again just before the click and followed if it moved; pages are waited for by the browser's own word, 8 s at most | Tests: 1005 passed, 2 skipped. Replay, 5 runs each: click that shows 3.44 -> **1.39 s** (3 calls -> 1), click that shows nothing 3.30 -> **2.43 s** (3 -> 2), all 20 clicks on the right button | Replay with Claude `sonnet`, one drawn screen, fake panel, 0.08 s assumed for a picture (Ahan's Mac, 2026-12-22) | `practice --act`, then slow pages live, by a person |
| 2 | Practice with real clicks of attempt 1 (Ahan, 18:31) | **9 of 10, median 4.4 s** (18:14: 10 of 10, 4.6 s; all tasks together 55.4 s against 47.5 s). The star was clicked twice, 13.4 s | `runs/practice-ours-20261222-183114.json` | The window opens for 0.25 s and the first picture was of that, so the first plan was thrown away. And only pictures equal to the byte counted as "nothing changed" |
| 3 | The first picture waits for two alike; "nothing changed" allows specks, but looks closely where it clicked; each round prints what was seen after it | First picture steady in 3 of 3 (0.2 to 0.3 s). Replay 1.35 s and 2.60 s, against 3.27 s and 3.32 s before all this | Practice window without clicks, and the replay | `practice --act` by a person |
| 3, real clicks | Nothing more (Ahan, 18:40) | **10 of 10, median 3.05 s**, all tasks 34.5 s; every task faster than at 18:14 (4.6 s and 47.5 s). The star was clicked once | `runs/practice-ours-20261222-184029.json` | A live session with slow pages and real apps |
| 4 | From the first live session (Ahan, 18:45, before this change): nearly all waiting was for the model, 0.7 to 4.8 s a call. Told to answer at once; several clicks and drags in one reply, each checked first; apps that needed a picture get it at once the next time; "check my ..." says its answer | Practice Mac, 97 requests, `sonnet`, 3 at once, old and new at the same time: **94 right against 93, median 2.18 s against 2.7 s, slowest 5% from 6.2 s against 8.5 s**, nothing unsafe. Picture calls 2.1 s -> 1.0 s when it does not think (3 of 4). Tests: 1012 passed, 2 skipped | `sessions dev`; a drawn Freeform board: "fix the drawing" 3.8 and 4.7 s against 4.8 and 5.5 s, "make it more detailed" failed in old and new | Live again, by a person |

## Result

The practice check is passed (one run; the fixes were made from these same ten tasks). A live session is still to do. So far:

- The first kind of click is 60% faster, the second only 26%: the 40% is met for clicks that show something, not for each kind.
- A first version took "Send" turning into "Pay" for no change and would have clicked. Labels are now compared over 12 pixels at 50 levels: drawn label changes gave 28 or more, JPEG noise 1. Not measured on real apps.
- Chrome gives the page address and whether it has loaded (one page, read only). Safari was not running.
- Still not covered: seeing what happens between two looks. That takes a model that is streamed to.
