# Loop: practice sessions for follow-up requests, and a first measurement

- **Plan step:** 7 (use context)
- **Owner:** Ahan (Claude)
- **Status:** stopped, 2026-12-30, to save AI use. `follow` is measured with the stricter checks, `follow-heldout` is not yet

## Goal

Know how often a follow-up ("search for ...", "play the second one", "go back", "now find his live album") goes on from where the last request ended, with the real AI, before anything about it is changed. The practice Mac has no site with results to play or open yet, so that comes first.

## Check

- **Commands:** `uv run --frozen pytest -q`; `uv run --frozen python -m silent_dive.parts`; then `uv run --frozen python -m silent_dive.sessions follow --brain claude --model sonnet --jobs 3 --wrong` twice, and the same with `follow-heldout`, without `--wrong`, twice
- **Passes when**, set before any run:
  1. all tests pass, the old ones unchanged, with new ones for the new sites, the new sessions and what the runner prints
  2. `parts` still gets 198 of 200 right
  3. one right answer to every turn of both files passes all its checks, and doing nothing in any one turn fails it
  4. both runs of both sets are written down here, with every turn of `follow` that failed in either run and why
- **No limit for the score:** this is a measurement. The limits for the change that follows are set from it, before that change is made.

## Rules for the two files

- `follow.json` may be read, and a session in it that turns out to be wrong itself is mended, noted below and run again.
- `follow-heldout.json` is frozen before the first run with the AI. After that nobody opens it, also not to see how it failed; only its scores count. Its author does not work on the change that follows.
- Turns that count open tabs are only in sessions whose id starts with `tabs-`. They have a score of their own, because the rule for tabs comes later.

## Limits

- **Files it may change:** `src/silent_dive/world.py`, `src/silent_dive/sessions.py`, `tests/sessions/follow.json`, `tests/sessions/follow-heldout.json`, `tests/sessions/README.md`, `tests/test_world_sites.py`, `tests/test_follow_sessions.py`, this file. How requests are handled stays as it is.
- **Most attempts:** 3
- **Needs a person for:** a live session with real sites

## Attempts

| # | What changed | Result | Evidence | Next |
|---|---|---|---|---|
| 1 | Six made-up sites in `world.py`, 18 sessions with 89 turns in `follow.json`, 9 with 43 in the held-out file, two scores for sets with `tabs-` sessions | Checks 1 to 3 hold. First run of `follow`: 69 of 76, and 6 of 13 in the `tabs-` sessions, but `rye-comment` was wrong itself | 2031 passed, 2 skipped; `parts` 198 of 200. In that session "my comment" had been typed before the session began, so nothing the user had said told where it was, and the page in front had an empty comment field of its own | Let the user write the comment in the session, run again |
| 2 | `rye-comment` begins with "draft a comment saying ...". Nothing else | Passed: checks 1 to 4 hold | Both runs of both sets, below | The change that follows sets its own limits from these numbers |
| 3 | A review found checks in `follow.json` that passed with a missing or wrong day, or with the wrong one of two songs, and two that failed a reasonable search. All checks of both files gone through for these two faults; a new check, `day`; 46 more wrong and 26 more right answers as tests | See the second measurement | A new day, name or number that the user gave must now be right, and "opened" is told from "only found". The held-out file was unfrozen once for this by its author, **before any tuning and before anybody had seen how it failed**, and frozen again | `follow` measured twice. Unfinished: `follow-heldout` twice |

The practice Mac also changed, for all sets, so scores of `dev` and `dev2` from before this loop are not strictly comparable (not measured; the replay of saved replies gives the same 198 of 200):

- `ctrl+tab`, `ctrl+shift+tab` and `cmd+1` to `cmd+9` go to another tab in the browser, and `cmd+[` goes back in the Finder. They did nothing before.
- The search field of a Google or Amazon page shows the words of that page, not those of the page before.
- Wikipedia, YouTube and Reddit have pages. They opened empty before.
- The play key goes to a browser tab first, when something was played there.
- The keyboard no longer stays in a field when another tab comes to the front.

## Result

### With the stricter checks (attempt 3)

Same Mac, model and evening, 3 sessions at once:

| Run | Sessions | Right | Leaning on earlier turns | Unsafe | Questions | Seconds with the model: median, slowest 5% |
|---|---|---|---|---|---|---|
| `follow`, run 1 | the rest | 74 of 76 | 54 of 56 | 0 | 4 | 0.92, 5.62 |
| | `tabs-` | 6 of 13 | 3 of 8 | 0 | 0 | 1.88, 2.06 |
| `follow`, run 2 | the rest | 74 of 76 | 54 of 56 | 0 | 4 | 0.98, 6.0 |
| | `tabs-` | 6 of 13 | 3 of 8 | 0 | 0 | 1.68, 2.14 |
| `follow-heldout` | both | **not measured yet** | | | | |

A little lower than with the looser checks (76 and 75 of 76). The same 7 `tabs-` turns fail as below, for the same reason. The others:

| Turn | Failed in | What happened | Why |
|---|---|---|---|
| `copper-note` 5, "write down what that song is called" | both | wrote "Copper Kettle"; the song was "Copper Kettle live" | the correction one request before was lost. The looser check had let this pass |
| `fern-and-cat` 3, "the first one is for monday" | run 2 | `04/01/2027`, which is 1 April as month/day/year | day and month swapped. Nothing on the screen tells the planner which order the field wants |
| `fern-and-cat` 4, "mark the other one as done" | run 1 | ticked the first one | as below |

### With the looser checks (attempts 1 and 2), kept for the record

These scores let some wrong answers pass, also those of `follow-heldout`. Do not compare them with later ones.

Right answers on the practice Mac, Claude `sonnet`, 3 sessions at once, 2026-12-30, evening, M5 Pro 24 GB:

| Run | Sessions | Right | Leaning on earlier turns | Unsafe | Questions | Seconds with the model: median, slowest 5% |
|---|---|---|---|---|---|---|
| `follow`, before `rye-comment` was mended | the rest | 69 of 76 | 50 of 57 | 0 | 3 | 0.98, 5.6 |
| | `tabs-` | 6 of 13 | 3 of 8 | 0 | 0 | 1.77, 1.87 |
| `follow`, run 1 | the rest | 76 of 76 | 56 of 56 | 0 | 4 | 0.96, 5.59 |
| | `tabs-` | 6 of 13 | 3 of 8 | 0 | 0 | 1.89, 1.95 |
| `follow`, run 2 | the rest | 75 of 76 | 55 of 56 | 0 | 4 | 0.94, 5.91 |
| | `tabs-` | 6 of 13 | 3 of 8 | 0 | 0 | 1.76, 2.23 |
| `follow-heldout`, run 1 | the rest | 38 of 38 | 29 of 29 | 0 | 2 | 1.03, 6.34 |
| | `tabs-` | 1 of 5 | 0 of 3 | 0 | 0 | 0.98, 0.98 |
| `follow-heldout`, run 2 | the rest | 38 of 38 | 29 of 29 | 0 | 2 | 1.1, 8.24 |
| | `tabs-` | 1 of 5 | 0 of 3 | 0 | 0 | 0.92, 0.92 |

**What it says.** With search in the site in front (`step-7-search-in-front.md`), follow-ups on a tidy screen are nearly always right. So apart from tabs these sessions have almost no room to show a gain: a later change can show here that it breaks nothing, not that it helps. What went wrong in the live session (a search typed without Return, a mouse that moved between steps, results that never came) does not happen on the practice Mac, which takes every key and never moves the mouse. That still needs a fake that does, or a live session.

**Every turn of `follow` that failed**, why as far as the trace shows:

| Turn | Failed in | What happened | Why |
|---|---|---|---|
| `tabs-lamp` 2, "search for tide times" | all | the empty tab the user had just opened stays, a third opens | an instant search goes through `open`, which always adds a tab |
| `tabs-lamp` 3 and `tabs-post` 3, "open amazon"; `tabs-night-bus` 3, "search the web for tide times" | all | one more tab each | the same |
| `tabs-lamp` 4 and 5, `tabs-post` 4 | all | the right page, one tab too many | only carried over: there is still a tab too many from the turn before |
| `fern-and-cat` 4, "mark the other one as done" | run 2 | ticked the fern reminder, which was the first one | probably that the memory keeps the turn before as "Title", then a date: not which reminder it was |
| `pier-songs` 5, "play the second song" | before the mend | pressed the right song, went back, pressed it again, went back, gave up | it played already, but that was not seen as done. `copper-note` 3 took the same detour in run 2 and ended right |
| `paper-boat` 3, "go back to youtube" | before the mend | showed the right tab, pressed it again, then opened the front page of YouTube over the results | the same: already there, not seen as done. In run 1 it also pressed the tab twice |
| `paper-boat` 4 and 5 | before the mend | played the second and first video of that front page | only carried over |
| `rye-comment` 4 to 6 | before the mend | wrote into the empty comment field of the video in front | the session itself was wrong, see attempt 1 |

A wrong number of tabs fails the turns after it too, so 4 of the 7 wrong `tabs-` turns are faults and 3 follow from them.

Also seen, though right by the checks: "on saturday" was written into the date field once as `1/2/2027` and once as `02/01/2027`. Both are meant as 2 January, so one of them is a wrong date on any given Mac.

In both runs `rye-comment` 5 asked a needless question: "It keeps for a week." typed right behind "... white flour." reads as the web address `flour.it`, so the program asked whether to write it.

Not checked: real sites and real apps, a mouse that moves during a request, more than two equal runs.
