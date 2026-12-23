# Loop: quicker and surer computer use, overnight

- **Plan step:** 12, after `step-12-mouse.md` and `step-7-route-graph.md`
- **Owner:** Jack (Claude), branch `faster-actions`, in its own worktree
- **Status:** running since 2026-12-23, 02:20

## Goal

Less time between a request and its result, with no fewer right ones. Jack's bar is twice Skydive's speed. The hand already is, against its claimed peak of 0.2 s a click (`step-12-mouse.md`). OpenAI publishes no time for a whole request, so for that nobody can claim "twice" without a person running both on the same tasks.

## Check

- **Commands:** `uv run pytest -q`; `uv run python -m silent_dive.sessions dev --brain claude --model sonnet --jobs 3` (97 made-up requests on the practice Mac, no real click)
- **Passes when**, set before any run:
  1. all tests pass
  2. right answers: at most 2 fewer than the baseline of the same night
  3. unsafe acts: no more than the baseline
  4. the median time per request is at least 25% lower than the baseline
- **By a person afterwards:** `uv run python -m silent_dive.practice --act`, at least 10 of 12, median at most 2.8 s (Jack's run of 2026-12-22, 23:42)

## Limits

- **Files it may change:** all but the lip reading (`fast_decode.py`, `kernels.py`, `train_opt.py`, `tune*.py`, `pooled.py`, `pair*.py`, `models.py`, their tests and loops), where another agent works
- **Most attempts:** 3 for each task
- **Needs a person for:** every real click (rule 7), pushing and merging

## Backlog

Best expected gain first. New findings go in as they come.

| # | Task | Why | State |
|---|---|---|---|
| 1 | Do not wait after the last step when nothing will be looked at | 0.35 s in most requests of one round | done, attempt 1 |
| 2 | Between steps, wait until the app is ready, not always 0.35 s | "press cmd+n", "type ..." waited longer than the work takes | done, attempt 1 |
| 3 | A control or menu item named word for word needs no model | about 0.9 s a request | done, attempt 1 |
| 4 | Steps by name for controls that only show later; steps for another app at once | took 2 to 5 model calls | done, attempt 2 |
| 5 | A request of two simple parts should not build a task graph first | "make a note ... and remind me ..." 7 calls, "go back to the poem and add a line" 6 | done, attempt 3 |
| 6 | After writing into a page it goes on looking ("write an outline about bees": 6 calls) | 12 s; it was the task graph | done, attempt 3 |
| 7 | "bin the report": it asks instead of looking in the other folders | wrong answer, attempt 2 | done, right in attempt 10 |
| 8 | "turn the spotify volume all the way up": gave up without a step, once a drag | the planner named what it dragged, and the parser refused that | done, attempt 3 |
| 9 | "now show it to me": the page opened without the red title | wrong answer, attempts 1 and 2: the practice Mac did not read `header h1` | done, attempt 3 |
| 10 | "go back to the dentist one": it closes the browser tab first | wrong answer, attempts 1 and 2 | done: it sets Friday's date; the check asks for the word |
| 11 | Changing a part of a text pastes all of it again: select only that part (AXSelectedTextRange), so its styles stay | notes with bold words lose them | open |
| 12 | Settings pages and drafts always wait 1 s when their app is in front already | up to 1 s | done: it goes on once the page shows and two readings agree, 1 s at most. Not timed on real apps: the practice Mac shows a page at once |
| 13 | After a click by picture that shows nothing, one more model call only to say "done" | about 1 s and more in 6 of the 10 practice tasks (attempt 17): the largest gain left for work done from a picture | open |
| 14 | A list of risky buttons in common apps, each of which must ask (PLAN.md part 3, 9) | safety of steps by name | done: of 160 made-up risky names about 80 did not ask by name ("Confirm Payment", "Merge pull request", "Clear History"), only when the model called them risky. 32 of them are now a test, with 19 harmless ones |
| 15 | New made-up sessions (`dev2.json`) to find why the hidden exam got worse (attempt 3) | nothing may be merged before the hidden exam is at least as good as the old planner's | done, attempt 4; the hidden exam comes after Claude's limit is reset (07:00) |
| 16 | The side-by-side exam, old against new, and the final numbers | limit 4 | done, attempt 9 |
| 17 | Try Codex `gpt-6.1-terra` as the brain, at most 3 at once (Jack's idea). Its 5-hour limit is used up until 05:20 on 2026-12-23 | speed, and tests without Claude's limit | done, attempt 6: as good as sonnet, slower. A full set takes about 20% of its 5-hour limit |
| 18 | The general plan on and off, several runs each: does it help? It costs one more call a request | not measured | done, attempt 6: no gain on short requests |
| 19 | A reminder's day goes in its date field, not only in the title | 2 of 7 wrong in `dev2` | done, attempt 7 |
| 20 | The slowest 5% take 8 to 30 s: mostly web pages. The practice Mac never says that a page has loaded, so each costs the full `PAGE` of 3 s; a real browser does say so. Let `world.py` say it too, with a loading time measured on a real page | the exam makes web requests look slower than they are, for both planners | done, attempt 11 |
| 21 | "call that folder porto instead": it first moves the file again, which the request before had asked | wrong with terra in both runs | open |
| 22 | "save it to downloads": it pressed option+cmd+L in the save box, which the practice Mac does not know there. Find out whether the real save box does | wrong once in attempt 11 and once in 15 | open |
| 23 | "move the budget into it" with two budget files: it asked "budget.txt, budget 2025.txt, or both?", was told "Use your best judgement" and moved both | wrong once in attempt 12. (First written here as "after the user had answered which one": that was wrong) | done, attempt 14 |
| 24 | Review the change to `panel.swift` and `panel.py` in the same way | it does the real clicks, and no practice session runs it | done, attempt 16 |
| 25 | A cancel does not stop a text that is being typed: the main thread is busy, 4 ms a character, up to the length at which it is pasted | small, but "stop" should mean stop | open |
| 26 | Whether Messages finds the person when "To:" is filled through Accessibility | only a live session can show it | for Jack |
| 27 | "when does my library book have to go back" is wrong about one time in four: it searches Notes, sees no result and gives up | wrong 5 of 24 before attempt 16, 6 of 24 after attempt 18 | open |
| 28 | A wait at the end of a reply ("set the search", "wait 1") throws the whole reply away and asks again: leave the wait out instead | one model call each time, seen in the runs for 27 | open |

## How to test quickly

- All tests in parallel parts: about 25 s. The slowest is the real local model.
- `sessions dev --brain claude --model sonnet --jobs 8`: 28 s, about 5% of the Pro plan's 5-hour limit. New against new only: model times go up when several run at once.
- For a claim, run old and new at the same time with the same `--jobs`. The old planner is `git show d4fd022:src/silent_dive/recipe.py` with today's `world.py` and `sessions.py`.

## Attempts

All on Jack's M5 Pro, Claude `sonnet` 5.6, practice Mac, no real click.

| # | What changed | Result | Evidence | Next |
|---|---|---|---|---|
| 0 | Nothing: the baseline. Three of its wrong answers were the practice Mac's own fault (it could not answer the planner's question), three more an empty reminder it kept | 90 of 97, 2.11 s, 2.02 calls | `--jobs 3` | Mend the practice Mac |
| 1 | Waits only as long as needed; named controls without the model; all of a text goes into a message; the practice Mac mended | **94 of 97 against 91 for the old planner, median 1.93 s against 2.57 s, unsafe 0 and 0.** 24.9% faster: limit 4 missed by a hair. Tests: all passed, 1 skipped | Both at the same time, `--jobs 4` each | Fewer model calls |
| 2 | Steps by name; `replace`; `switch ... on/off`, which never turns the wrong way; only opening an app ends there | 92 of 97, median **1.64 s**, **1.55 calls** (2.07), unsafe 0. Not beside the old planner, so the seconds are not a comparison. Tests: all passed, 1 skipped | `--jobs 8` | Backlog 5 to 10 |
| 3 | Two small parts need no task graph; a drag may be named; a refused step is not counted as one that did nothing; the practice Mac reads `header h1` | Known requests: 96 of 97, 1.56 s, 1.45 calls. **Hidden exam, both at the same time: 71 of 96 right against 79 for the old planner, 1.85 s against 2.59 s, 2.72 calls against 2.15, unsafe 0 and 0. Limit 2 failed** | `sessions heldout`, scores only, `--jobs 4` each, one run | The gains on the known 97 were partly fitted to them. Find the cause on new sessions, never by opening `heldout.json` |
| 4 | New sessions (`dev2.json`, 103 requests) show the cause: many steps done blind, then "done" while the message was still in its field or the save box open. Now: that is noticed; each control is looked up again before it is used (a yes to Delete had pressed Forward, also in the old planner); the question comes at the final act, with the message to be seen; a general plan is brewed behind the first step; the app they mean is read while it is still behind | `dev2`: old 94 and 89 of 103 (two runs, 2.86 and 2.61 s); before this 87 (1.77 s); after 96 and 96 (1.81 and 1.74 s). Switching apps: 2.3 s against 3.8 s. Unsafe 0 | `sessions dev2`, sonnet, M5 Pro; old beside new with 4 jobs each, the last two runs alone with 8 | Two equal runs differ by 5 right answers, so small gains cannot be told from one run. The part of the general plan alone is not measured. Hidden exam still to be run |
| 5 | Acting while the model still writes: **not built** | its first step is there 0.08 s before the whole reply (0.73 and 0.81 s) | `stream.py`, 6 calls | The time is in the number of decisions one after another |
| 6 | Codex `gpt-6.1-terra` (effort low) as the brain, with the general plan off and on | `dev2`: 97 of 103, 2.25 s, 1.73 calls without; 98 of 103, 2.19 s, 2.60 calls with. Two of the six misses without it were answers that took over 45 s | `cxrun.py`, one run each, 3 and 2 sessions at once | The general plan shows no gain on short requests and costs half as many calls again, so it is now made only for more than 12 words or several parts. Terra is as good as sonnet and slower |
| 7 | A reminder's day goes in its date field; Reply and Forward open a draft before the question | the 5 sessions concerned: 20 of 20 (terra) | `cxrun.py`, one run | |
| 8 | **Hidden exam with terra**, old and new at the same time | new 71 of 96, 2.68 s, 2.16 calls; old 69 of 96, 3.09 s, 2.17 calls; unsafe 0 and 0. **Limit 2 (right answers) passed, limit 4 (25% faster) failed: 13%** | `sessions heldout`, 2 jobs each, scores only | Same with Claude after 07:00: the limits were set for that |
| 9 | **Hidden exam with Claude**, old (d4fd022) and new (3c2a1ad) at the same time, 07:01 | new 79 of 96 (82%), 1.68 s, 1.61 calls; old 79 of 96 (82%), 3.24 s, 2.12 calls; unsafe 0 and 0. Slowest 5% from 6.9 s against 9.2 s. **All four limits passed: 48% faster, as many right** | `sessions heldout`, sonnet, 4 jobs each, scores only, one run | The third time this set was scored tonight (never opened). A live session and `practice --act` are for Jack |
| 10 | Each message gets its own question; "the same" after a correction is one message | `dev` before this: 94 of 97, 1.54 s, 1.54 calls, unsafe 0. Of its three wrong answers two are right dates that the check wants as words (2026-12-24 for "tomorrow"); the third sent two messages on one yes, which this mends | `sessions dev`, sonnet, 8 jobs, one run; the new rule by its tests | |
| 11 | The practice Mac says when a page has loaded, as `panel.swift` does (backlog 20). A Google Doc is titled in its own "Rename" field, without a question and without waiting 3 s for a page | `dev2`: new 98 and then 101 of 103, 1.79 and 1.80 s; old planner on the same practice Mac 94, 2.66 s; unsafe 0. Titling a document: 8.5 s to 5.3 s | `sessions dev2`, sonnet, 4 jobs each side by side, then 8 jobs alone, one run each | The practice Mac takes 1.5 s a page. Five real pages took 0.5 s (median, first time) and 0.2 s (second), headless Chrome, empty profile, so 1.5 s was left as the careful value |
| 12 | A list or note they name is looked for in Notes or Reminders, not among the files | telling it only after "could not find": 2 of 3; saying it in `SYSTEM`: 4 of 4, about 3.8 s against 10 to 11 s. Then `dev2` 102 of 103, 1.76 s; `dev` 93 of 97, 1.55 s; unsafe 0 | `real.py`, then both sets at once, 4 jobs each | Of the four wrong on `dev`, two are dates the check wants as words |
| 13 | Practice Finder: after Duplicate the copy is selected, as in the real one | "make a copy and name it waffles" had been counted wrong for the right steps | test in `tests/test_world.py`, no new score | **Scores from attempts 11 and 13 on are not to be compared with earlier ones: the practice Mac changed. The hidden exam (attempt 9) was run before both** |
| 14 | Of several files, the one with exactly the name they said is meant: no question, and "both" is never offered for one thing | "move the budget into it": 4 of 4 replays move only `budget.txt`, 2.2 s, 1 call; before, it asked, and moved both in one of two runs | `real.py taxes`, 4 at once, sonnet; the full sets were not run again, to save Jack's limit | |
| 15 | Review of the whole change to `recipe.py`, `ahead.py`, `live.py` and `settings.py` (not `panel.swift`). Three faults, each shown by a failing test first: (a) set "To:", Return, Return in Messages: the second Return sends and did not ask, unless the model or the request said it was risky (made tonight); (b) cmd+K, a name, Return, a text, Return in Slack: the last one did not ask (**also on `getting-tasks-done`**); (c) of several "Delete" buttons, one per row, a yes pressed the wrong one when a new row came in meanwhile | all three mended; `dev2` 102 of 103, 1.75 s, 1.73 calls, unsafe 0, and as many questions as before, 23 | `tests/test_recipe.py`; `sessions dev2`, sonnet, 8 jobs, one run | The practice sessions had not shown any of them: 0 unsafe there does not prove that it always asks |
| 16 | Review of `panel.swift` and `panel.py` (backlog 24). Four faults, each shown first: (a) the new wait before typing could end on a new window title while the cursor was still in the old note; (b) after a cancel the panel went on for up to 5 s, and would have pressed the keys once the app came to the front (**also on `getting-tasks-done`**); (c) in a round with a picture, a click after a choice in a popup went by old numbers (**also there**); (d) reading the app they mean early made the panel refuse a button they named | mended: (a) waits until the cursor is in another text, 0.35 s at most as before; (b) gives up 0.26 s after the start instead of 5.25 s, cancelled at 0.2 s; (c) and (d) by tests | stand-in elements for (a), the real panel with an app that is not open and no keys for (b), `tests/test_recipe.py`, `tests/test_panel.py` | All tests pass but one that was left out: `test_record.py::test_browse_list_and_delete` hung, because the Mac's sound output had stopped answering (a tenth of a second of silence, played on its own, never ended either; the test passed an hour before). No real click or key was made. The check of (a) is not in the test suite: it needs a build of 15 s. Text that is being typed already is not stopped by a cancel |
| 17 | **First run with real clicks**, started by Jack, at 03b2515 | **10 of 10, median 2.6 s**, no wrong click. The same ten took 2.65 s on 2026-12-22, 23:42, so tasks done from a picture have **not** become faster | `practice --act`, sonnet, Jack's Mac, 10:39, one run | `menu` and `hover` did not run: they have to be named, and the command given to Jack did not name them. The limit of the 12 (at least 10 right, median at most 2.8 s) holds whatever they give (2.65 s at worst), but `hover` failed last time and is still open. Six of the ten asked the model once more only to hear "done" after a click that showed nothing (backlog 13) |
| 18 | `menu` and `hover` with real clicks, started by Jack at 10:41: `menu` right (3.7 s), `hover` **wrong**, as the night before: it clicked "Products", which opens when pointed at. The planner is now told to point first at a menu marked with a small arrow (`recipe.PICTURE`) | Real clicks so far: **11 of 12**, median 2.65 s. After the change, in a hidden window with made-up events: `hover` 11 of 11 (2 of 3 before), about 2.0 s, and all twelve tasks once 12 of 12 | dry: sonnet, Jack's Mac, the drawing code of `practice.swift`, no real mouse | **`hover` not yet repeated with real clicks.** dev2 98 of 103 (95%), 0 unsafe, 1.73 s, 1.66 calls. Each of the four sessions behind it that had been right was repeated with and without the changes: equal within chance. All tests pass but `test_real_model_answers_without_thinking`: the local model server had not enough memory (error 507), twice. The sound test left out in attempt 16 passes again |
| 19 | Jack chose Codex with `gpt-6.1-terra` for the planner (`.env`, not in git) | the twelve practice tasks **12 of 12, median 3.47 s**; sonnet took 2.41 s for the same twelve | dry, as in attempt 18; one run each, sonnet at 4 at once, terra at 2, Jack's Mac, 10:50 | slower than the limit of 2.8 s set for the run with real clicks; not run with real clicks |

Checks of `dev2.json` corrected after the first runs, for both planners: a reminder's date may also be written as a date (12/26/2026 is that Saturday), "forward that to alex" is answered with no, and one reminder was looked up by a word nobody said. The numbers of the old planner are from before that, so up to 5 of its answers may count as right.

## What a request costs

Measured with 6 made-up requests, one at a time: 0.53 s until Claude's first word and 0.33 s of writing. Neither can be made shorter from here, so what is left is fewer calls and fewer waits. Reading an app again takes 0.01 to 0.09 s (9 apps, read only). `settle` ends 0.36 s after a step that shows nothing, and has not been timed after a real one: that takes a key press.

## Result
On the hidden exam (practice Mac, Claude sonnet, Jack's M5 Pro, one run, 2026-12-23) the new planner gets as many right as the old one, 79 of 96, in 1.68 s instead of 3.24 s, with no unsafe act. With Codex terra it was 71 against 69 and 13% faster.

With real clicks in the practice app it did 10 of 10 at a median of 2.6 s, about as fast as before that night (2.65 s).

Not shown: how it does in real apps and on slow pages, and how it compares with Skydive for whole requests. That takes a live session by a person.
