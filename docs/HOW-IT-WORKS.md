# How Silent Dive works

For people changing the code. The [README](../README.md) covers setup and use, and [plan/PLAN.md](../plan/PLAN.md) covers why each step exists. Everything named here is in `src/silent_dive/` unless a path says otherwise.

## The pipeline

```
 hold right ⌥ ──► camera frames ──► mouth crops ──► lip readers ──► a request ──► an action ──► the Mac
 (listen.py)       (listen.py)       (track.py,      (models.py,     (live.py      (actions.py,    (panel.py keys/typing,
                                      web.mouth)      pair.py)        decider)      recipe.py,      open, mouse)
                                                                                    memory.py)
```

1. **Filming.** `listen.TalkKey` watches right Option. Frames are only read while it is held. `track.py` finds the face with MediaPipe, and `web.mouth` cuts 96×96 mouth crops.
2. **Reading.** Two lip readers, each tuned to the person: **Chaplin** (`runs/tuned-<p>.pth`) and **Auto-AVSR** (`runs/tuned-<p>-helper.pth`). If models tuned on longer requests exist and passed their check (`runs/tuned-<p>-req*`), the app reads with those instead, threshold included (`rank.in_use`). `pair.py` reads with both together: each model proposes its 5 best texts, both models score all of them, and the highest summed score wins. Auto-AVSR runs in its own process, because the two upstream packages clash (`models.py`).
3. **Deciding** (`live.decider`). The lips are scored against every phrase in the command list (`web.closest`). The best command counts as **sure** only if all of these hold:
   - both models put the same command first;
   - its score beats the free reading's score by the person's threshold (`runs/tuned-<p>.json`);
   - it resembles the rough reading (similarity of at least 0.6, `LIKE`).
4. **Doing** (`live.doer`), cheapest first:
   1. a **known command** (`actions.find`): keys, media keys, apps, pages and settings run in under a second, with no AI;
   2. with the planner, **steps from the app's own menus and controls** (`recipe.work`), planned by the AI that `.env` picks (a local Qwen model unless you change it, see the README);
   3. when the app does not list what is needed, **the same loop with a picture** of the app's window: it may then point at places in it (`panel.shot`, `panel.at`).

   `silent_dive.practice --act` tests this on ten fixed tasks with the real mouse; a person starts it.

   `memory.py` gives the planner what was asked and done before (see Memory).
5. **Telling the user.** The box in the notch (`panel.py`, `panel.swift`) shows what it is thinking and doing, and asks yes or no where needed. Return means yes, Esc means no. While the key is held, bars move with the lips (`listen.openness`, only shown, never used for reading), and it says when no face has been seen for 0.4 seconds. The second line says what it understood, so that a misread shows. After a request that went wrong, a tap brings its words back to be corrected. An AI that cannot be used (signed out, over its limit) says so instead of "I did not get that".

## Ways to run it

| Command | Reads lips with | Decides with | Acts with | Needs |
|---|---|---|---|---|
| `live --participant p2` | your tuned pair | commands, then the AI | nothing (**dry run**) | the AI that `.env` picks |
| `live --participant p2 --act` | your tuned pair | commands, then the AI | keys, menus, controls, mouse | same |
| `live --participant p2 --act --no-planner` | your tuned pair | the command list only | keys, media, `open` | nothing extra |
| `scripts/live-p2.sh` | your tuned pair | commands, then `--free-text` | keys, media, `open`, typing | nothing extra; asks `yes` first |
| `live ... --replay VIDEO` | your tuned pair | as above | never (always a dry run) | a saved video |

Options that change the command list or how free text is used:

- `--more-commands` adds the opt-in set: 155 more phrases, 723 in all (see below).
- `--save-takes` keeps the video of each request, to review (`browse review`) and tune on.
- `--free-text` (with `--no-planner`): when no command is sure, the pair reads freely. A reading that `actions.find` turns into typing or a search ("type hello world", "search youtube for cats", "directions to the airport", "translate hello to spanish") is shown, and runs only after Return.

Without `--planner`, **no language model runs at all.** `live.NoPlanner` stands in for it.

## Memory (`memory.py`)

One SQLite file, `runs/memory.db`, only on this Mac. The planner gets, in at most 1500 characters:

1. **This session's last 5 requests**: what was asked, what was done, how it ended, which files were made. A correction or a repeat comes first, with the words that it was wrong.
2. **The names of the last 15 older requests.** The planner itself sees that "that thing with the pups" is "a page about dogs".
3. **Up to 3 older requests that share words**, in full, found by SQLite's own search (FTS5).

Proven steps are replayed without the AI, but only when they were not cancelled, repeated or corrected. Answers read from the screen are kept for the session only. At most 500 requests, 90 days.

Why no vectors: on 40 made-up pairs the right older request was found 20 times by word search, 27 times by Apple's sentence vectors, and 39 times when Codex picked from 15 names. With 40 names it was 33 and slower. (M5 Pro, 2026-12-22)

## Practice Mac (`world.py`, `sessions.py`, `yardstick.py`)

Ten apps with a state, in memory, so computer use can be measured without touching a real app. `python -m silent_dive.sessions dev` runs sessions of several requests through the real `live.doer` and judges what the apps hold afterwards; `yardstick` runs the same sessions with Codex's own agent and tools like those of its Computer Use. `tests/sessions/README.md` has the format. `heldout` is the exam: look at its score, never at its sessions.

## Commands (`actions.py`)

| Table | In the lip reader's list? | Examples |
|---|---|---|
| `KEYS`, `MEDIA_KEYS`, `SITES`, `FOLDERS`, `APPS`, installed apps | yes (default, 568 on Ahan's Mac) | "close this tab", "pause the music", "open github" |
| `ALLOWED` (`phrases.py`) | yes, the 50 recorded commands plus 50 decoys | decoys such as "send this message now" test wrong accepts |
| `MORE_KEYS`, `SETTINGS`, `PLACES`, battery | only `find()`: reachable through the planner's text | "tile left", "wifi settings" |
| `EXTRA_KEYS`, `EXTRA_MEDIA`, `EXTRA_SITES`, plus longer forms of the row above | with `--more-commands` | "pause music", "go to the next desktop", "open wifi settings", "open notion" |
| `SEARCHES`, `LOOKUPS`, "type …", sums, dates | `find()` rules on free text | "search reddit for keyboards", "what is 12 times 7" |

- **`vocabulary(more=False)`** is the list the lip reader picks from. The default list is fixed on purpose: a longer list is misread more often. `tests/test_actions.py` checks that it does not change.
- **To add a command**, add its ways to ask to `EXTRA_*` (opt-in) or to `KEYS` / `MEDIA_KEYS` (default, which changes every measured result). Choose several words with mouth shapes unlike the existing ones, and never reuse a phrase from `ALLOWED`. The tests check uniqueness, that each phrase leads to an action, and that no decoy becomes an action.
- **Toggles.** Play/pause, mute and the dock are single keys, so "pause music" plays music when nothing is playing.

## Safety

- Without `--act` nothing is pressed, typed or opened.
- **Asks first** (`actions.needs_yes`, `RISKY`): sending, replying, posting, calling, deleting, emptying, paying, buying, logging out, resetting and quitting. With `--free-text`, every typed text and every search is shown before it runs.
- **Never by lips alone:** quitting an app asks first (`QUIT`), and `tests/test_actions.py` checks that the opt-in set cannot send, delete or quit.
- Clicks in a picture are judged twice: by what macOS says is at that point, and by what the AI calls it.
- Tap right Option to cancel at any moment.

## Models and tuning

- `tune.py` tunes one person with `phrase_fold`: five groups of the 50 commands. A model is always tested on a group it never trained on, so scores are for unseen phrases. Training uses aloud and mouthed takes; scoring uses mouthed takes only.
- `score.py` rebuilds `runs/results.md` from the saved clips. `rank.py` scores the command list.
- The experiments that compare recipes (`pair_cv.py`, `pooled.py`, `not_sure.py`) all share `pooled.split` and `pooled.check_split`. Each one raises an error if a test phrase is ever in a training set.

## Experiments and loops

Every experiment has a loop file in `plan/loops/`: its pass limit is written down and committed **before** the run, every attempt is logged, and a failed check is reported, not re-run until it passes. Rules: [plan/agents-md/AGENTS.md](../plan/agents-md/AGENTS.md).

| Loop | Question | Result |
|---|---|---|
| `step-3-pair-cv.md` | Do Chaplin and Auto-AVSR together beat Chaplin alone on unseen phrases? | **Passed**: p1 58.6% → 66.0%, p2 67.0% → 78.5% of words right |
| `step-3-pooled-tuning.md` | Does tuning on both people beat tuning on one, by 3+ points? | **Failed**: +0.8 points on average |
| `step-3-pooled-pair.md` | Is one pooled pair at most 3 points worse than each person's own pair? | **Failed**: p1 -3.1, p2 -4.7 points; keep one pair per person |
| `step-4-not-sure.md` | Does a new "not sure" rule do better? | **Failed** checks 1 and 2 |
| `step-11-live-takes.md` | Can live takes be saved, reviewed and tuned on? | Built; whether they help is not measured yet |
| `step-5-live-rule.md` | How does the live "sure" rule behave on the 568-command list? | Not run; limits not confirmed |

All results are one seed, one Apple M5 Pro (24 GB), and two people with 50 phrases each, so ranges are wide. Results files and readings stay in `runs/`, which git ignores.

## Data and privacy

- Recordings sit in `recordings/`, and tuned models and readings in `runs/`. Both stay on the Mac and are git-ignored. Models tuned on clips contain faces, and pooled ones contain both people's.
- Jack's takes are on Ahan's Mac with Jack's yes, for the pooled experiments only. Experiments delete their temporary models after reading.
- With `live --save-takes`, the video of each request goes to `recordings/unreviewed/`. Nothing trains on it until its owner has said in `browse review` what it was. Without the option, live video is never written.
- `runs/memory.db` remembers requests and steps for 90 days, including words you asked it to type. "Forget everything" erases it.
- The local pages (`web.py`, `record.py`) only accept connections from this Mac (`serve.py`).

## Branches and workflow

Everything is on `main`: `computer-use` (live control of the Mac, commands, free text) and `live-rule` (the scripts for `step-5-live-rule.md`) were merged on 2026-12-22. The live-rule scripts only measure: they do not change how the live program decides. Start new work on a branch from `main`.

Loop files and `plan/*-state.md` record what is on each Mac.

## Tests

`uv run pytest` runs everything without a camera, microphone, GPU or weights: models and clips are faked. On 2026-12-22, 758 passed and 1 was skipped on Jack's Mac; the real-oMLX checks are skipped where it is not installed.

Known issues:

- **A checkout path with a space** ("AI Projects") used to fail 34 tests: macOS cannot run a `#!` line that contains a space. The stand-in programs now start through a link (`interpreter()` in `tests/test_act.py` and `tests/test_planner.py`).
- **`objc[…]: Class AVFFrameReceiver is implemented in both … av … and … cv2 …`** is printed at start-up. PyAV and OpenCV each ship their own copy of FFmpeg's `libavdevice`. Nothing here has crashed from it, but it is a known risk of that pair of packages.
