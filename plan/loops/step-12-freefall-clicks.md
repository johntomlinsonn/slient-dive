# Loop: make Freefall's clicking work

- **Plan step:** Part 3, row 5 ("fix Freefall's clicking, or drop it")
- **Owner:** Claude, for Jack
- **Status:** stopped: Jack dropped Freefall on 2026-12-22, after two attempts of 1 of 10

## Goal

A request that takes looking at the screen gets done, or ends soon with a true reason. The bar Jack set is OpenAI's Skydive, on the same tasks.

## Why the 5 live runs failed

From the logs in `runs/p2-claude` and `runs/p2-codex` (2026-12-22).

| Runs | Log | Cause |
|---|---|---|
| 1 | `Blocked by Dock` | The Dock owns a see-through window over the whole desktop. Freefall took it for a cover, so on a normal desktop it refused **every** mouse click |
| 1 | `Blocked by silent-dive-panel` | Our notch box is 520x200 points and lets clicks through; it was refused for the same reason |
| 1 | `off_target_app` | Locked to Terminal, but the request needed a browser |
| 1 | `the planner returned no text` | Codex gave an empty answer. A second try was added 9 minutes after that session began (`1dd185a`) |
| 1 | `Cancelled (10.8 s)` | No command after 9 s of planning |

In the three refused runs that one refusal ended the task: in drive mode Freefall never let its planner try again.

## What changed

- `scripts/freefall.patch`, applied by `scripts/setup.sh`: Freefall asks macOS which window a click would reach; its planner may try again after a refusal, at most twice in a row; the request goes out with the first picture instead of after a fixed 1.5 s.
- `act.py`: says why it failed, stops after 3 refusals, 30 s of silence or 60 s in all (it was 120), and counts "Could not ..." as failed.
- `bridge.py`: risk questions, whose answer nobody waits for, no longer cost a Codex or Claude Code call.

## Check

- **Command:** `uv run python -m silent_dive.practice --act` (a person starts it; it moves the real mouse)
- **Passes when:** at least **8 of 10** tasks pass (the limit in PLAN.md, set before this work).
- **Against Skydive:** `uv run python -m silent_dive.practice --by-hand skydive`, same tasks and judge. As good means: no fewer tasks passed and no longer a median time. Proposed before any run; Jack and Ahan confirm or change it. Times by hand include the person's reaction.
- If it still fails after 3 attempts, Freefall goes, as PLAN.md says.

## Limits

- **Files it may change:** `act.py`, `bridge.py`, `practice.*`, `scripts/freefall.patch`, `scripts/setup.sh`, their tests, docs
- **Most attempts:** 3
- **Needs a person for:** the run with real clicks (rule 7), and Skydive, which has no way to be started by a program that we found

## Attempts

| # | What changed | Result | Evidence | Next |
|---|---|---|---|---|
| 0 | The changes above | Programs only, no real click yet | `uv run pytest`: 686 passed, 1 skipped. Freefall's own tests for the touched files: 92 Swift and 122 Python passed. Click check on the real desktop with the Dock's window up: old rule allowed 0 of 3 points in Chrome, the new one 3 of 3, and the menu bar is still refused | Jack starts the practice run |
| 1 | Real clicks, planner Codex `gpt-6-luna` (Jack, 16:27) | **1 of 10** (canvas) | 5 tasks ended with "the planner returned no text" (canvas had passed by then), 3 with a refusal whose reason `act.py` hid, 2 with "Could not". The impossible task was clicked at. Some clicks landed: 6 inputs in 4 tasks | see below |
| 2 | The same again (Jack, 16:30) | **1 of 10** (only the impossible one) | 5 refusals without a reason, 3 empty or stopped Codex replies, 2 "Could not" (one of them the impossible task, rightly). No input reached the window | Fixed the hidden reason: Freefall words it `error stopped: ...`, which `act.py` took for a stop by the user. Why the commands were refused is not known: the output was not kept |

Not checked by programs: the shorter start with a real picture of the screen (this shell may not record it), whether the planner acts better on the new request text, and any time saved.

## Result

Failed. Freefall passed 1 of the 10 practice tasks twice, with Codex as its planner; the limit was 8. Jack decided to drop it as the way to click.

- The covered-click fault was real and is fixed, but it was not the only one: empty Codex replies and refused commands remained.
- Why the commands were refused was never found. `act.py` hid the reason, because its test used invented wording instead of a line from a real log.
- Kept: the practice tasks (`silent_dive.practice`) and `NSWindow.windowNumber(at:)` for finding covered clicks.
- `codex.py` still needs `vendor/freefall/src` for its connection to the Codex CLI.

## Our own clicking on the same tasks

| # | What changed | Result | Evidence | Next |
|---|---|---|---|---|
| 1 | First run, planner Claude `sonnet` (Jack, 2026-12-22) | **4 of 10**, median 6.4 s: icon, small, popup, two | Every click aimed right. Clicks that show nothing were repeated (canvas, top, scroll, type), and two tasks went to the real System Settings (drag, no) | No second click on the same thing, field and typing in one reply, look before leaving the app, practice stays in its window as Freefall's did |
| 2 | Those fixes (Jack, 17:09) | **10 of 10**, median 4.0 s. The limit of 8 is passed | `runs/practice-ours-20261222-170925.json` | The same tasks by hand with Skydive, if Jack wants the comparison |

Attempt 2 could not leave the practice window, as Freefall could not. The fixes were made from these same ten tasks, so this shows they are repaired, not how it does on new ones.

First live session by lips with Claude `sonnet` (Jack, same evening, before attempt 2): 20 requests. By the log 13 look right, 3 were cancelled, 4 went wrong: an older `index.html` was opened instead of the new one, "my favorite song" was searched for word by word, "minimize every window" failed without a window, and 2048 stopped after one round. All four are changed and tested by programs only, not yet live.
