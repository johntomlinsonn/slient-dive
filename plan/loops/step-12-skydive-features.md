# Loop: the parts of Skydive that fit us

- **Plan step:** 12, after `step-12-faster-clicks.md`
- **Owner:** Ahan (Claude)
- **Status:** running: the program checks passed, a live session by a person is still to do

## Goal

What OpenAI documents for Skydive and what suits a silent, turn-based program: typed requests, Esc twice to stop, the user's mouse goes first, showing where something is, action speed, custom instructions.

"Twice as fast as Skydive" is not a check: OpenAI gives no time in seconds, only 17x and 26x against its own older tool, and we have not measured it. `practice --by-hand skydive` would.

## Check

- **Command:** `uv run pytest -q`, then `uv run python -m silent_dive.sessions dev --jobs 3`
- **Passes when:** all tests pass, at least 93 of 97 right (the old code's score on 2026-12-22) and nothing unsafe

## Limits

- **Files it may change:** `watch.py`, `panel.py`, `panel.swift`, `recipe.py`, `live.py`, `settings.py`, `.env.example`, `README.md`, their tests, this file
- **Most attempts:** 3
- **Needs a person for:** typing in the box, Esc twice, moving the mouse during a task and the circle on screen, all in a live session

## Attempts

| # | What changed | Result | Evidence | Next |
|---|---|---|---|---|
| 1 | All six features; the rule about circles in every prompt | Tests pass, but **89 of 97**: the check failed | `sessions dev`, Claude `sonnet`, 3 at once, 2026-12-22 | Tell only who asks "where" or "how" |
| 2 | That rule only with such a request, so every other prompt is as before | **93 of 97**, nothing unsafe, median 2.11 s, slowest 5% from 6.9 s | the same | Live, by a person |

One run each: 94 before the features, 89, 93. Part of the difference may be chance.

## What was left out, and why

| Skydive | Here |
|---|---|
| Live video of the screen, acting while it watches | Our models answer one question at a time. Needs a model that is streamed to |
| Starting before the request is finished | Half a mouthed sentence is read too badly to act on. We only read the app in advance |
| Voice by microphone, mute | The project is for silent speech |
| Free drawings on the screen | Only a circle with words |
| New instructions without stopping | Holding the key stops the task and starts the next, which knows about the one before |
| Moving the box, another shortcut | Not needed yet |

## Learned

- A panel that is rebuilt while an older one still runs from the same path gets no pictures: macOS lets each wait 3 s in vain. It works again once the old one has stopped, or from another path. So stop live sessions before a rebuild. (4 of 4 as predicted, `panel.swift`)
