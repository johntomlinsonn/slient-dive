# Loop: practice sessions for follow-up requests, and a first measurement

- **Plan step:** 7 (use context)
- **Owner:** Ahan (Claude)
- **Status:** running since 2026-12-30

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

## Result

Not yet.
