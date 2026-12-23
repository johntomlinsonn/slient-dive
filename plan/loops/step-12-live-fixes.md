# Loop: faults from the live session, starting early, and drawing on the screen

- **Plan step:** 12, after `step-12-skydive-features.md`
- **Owner:** Ahan (Claude)
- **Status:** passed; used in two live sessions since (see `step-12-reader-speed.md`)

## Goal

Fix what went wrong in Ahan's live session of 2026-12-22 (about 19:20), shorten the wait, and draw and write on the screen as Skydive does.

## Check

- **Commands:** `uv run pytest -q`; `uv run python -m silent_dive.sessions dev --jobs 3`; the unsure readings of that session, old prompt of `intent.py` against new
- **Passes when:** all tests pass; at least 93 of 97 right, nothing unsafe; more readings taken rightly than with the old prompt, in less time
- The readings are from the session the prompt is changed for, so that part shows a repair, not how it does on new ones.

## Limits

- **Files it may change:** `recipe.py`, `live.py`, `intent.py`, `panel.py`, `panel.swift`, `ahead.py`, `sketch.py`, `README.md`, their tests, this file
- **Most attempts:** 3
- **Needs a person for:** a live session

## Attempts

| # | What changed | Result | Evidence | Next |
|---|---|---|---|---|
| 1 | Guessing prompt keeps questions and sensible readings; planner starts on the first free reading (`ahead.py`); text with line breaks or from 150 characters is pasted whole; drawing (`sketch.py`); a click that only shows in the picture counts as a change | Requests 91 of 97, under the limit. Two of the misses passed 3 of 3 when repeated | `sessions dev`, sonnet, 3 at once | Tests found that "add a line" left the screen for the app |
| 2 | "Add ..." stays with the drawing on the screen; a closed drawing is forgotten; places told in the picture's pixels | 94 of 97, 0 unsafe, median 2.11 s, slowest 5% from 8.28 s | same | A new verse stuck to the last line |
| 3 | A line break at the start of a text is kept | 94 of 97, 0 unsafe, median 2.29 s, slowest 5% from 6.51 s. 1,066 tests pass, 2 skipped | same; `pytest` in three parts | A live session |

## Result

- **Guessing:** 20 made-up or remembered readings, twice each: 32 and 33 of 40 with the old prompt, 36 and 37 with the new. Median 0.65 s both; slowest tenth from 1.8 and 2.5 s, now 0.8 and 1.1 s. "Make sounds better" (house) and "make a new talk type hello" (doc) are still guessed wrong.
- **Requests:** not faster by this measure (2.11 s before). It does not include the early start, because there the words are typed, not read from lips. How much that saves is not measured; a live log says "The plan was started early" when it was used.
- **Endless poem:** on a stand-in for Notes, 1 model call and 5 to 6 s, 3 of 3. In the live session it went on for 4 more rounds.
- **Drawing:** a house of 24 shapes in 3.1 s, a note in 0.9 s (one run each, model only). On the real panel it opens, clears, is not in the pictures sent to the model and made no click.
- **Safety change:** a line break in a text no longer asks first in apps such as Slack, because it is pasted and no Return is pressed. Terminals still ask or get one line, also one inside an editor or a web page, when the app names it. The review before the commit found that this did not hold for a terminal in a browser or in editors we did not know; it does now, with tests.
- **Not checked:** pasting into Gmail, Slack, Notes or Freeform for real; marks placed by the model on a real window; two of the requests that went wrong in the session.

## Read for this

- [OSWorld-Human](https://arxiv.org/abs/2506.16042): most of an agent's time goes to model calls (75 to 94%) and to needless steps, so do more per call.
- [Eidolon](https://arxiv.org/abs/2612.21689) and [Speculative Actions](https://arxiv.org/pdf/2510.04371): start on the likely next thing before it is certain. We only start the thinking early, never the clicking. Read as abstracts and search results, not in full.
