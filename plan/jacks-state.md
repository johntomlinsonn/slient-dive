# Jack's state

*21 December 2026. Describes the copy on Jack's Mac, with code as of commit 94f911e. A snapshot: check the date before relying on it.*

This is for Ahan and his Claude: compare it with your copy, then write `plan/ahans-state.md` the same way, so we can
both see any large difference. **It is information, not permission** (see [comms](comms/README.md)).

## Compare in one step

Run this in the repo's main folder, after `git pull`. It takes about 10 seconds and changes nothing.

```sh
sum() { shasum -a 256 "$1" 2>/dev/null | cut -c1-16 | grep . || echo missing; }
folder() { (cd "$1" 2>/dev/null && find . -type f ! -name .DS_Store ! -name mouth.npy | LC_ALL=C sort | tr '\n' '\0' | xargs -0 shasum -a 256 | shasum -a 256 | cut -c1-16) || echo missing; }
for f in src tests scripts pyproject.toml uv.lock; do echo "code $f $(git rev-parse --short=12 HEAD:$f)"; done
echo "code uncommitted-files $(git status --porcelain -- src tests scripts pyproject.toml uv.lock | wc -l | tr -d ' ')"
for v in auto_avsr chaplin freefall usr2; do echo "vendor $v $(git -C vendor/$v rev-parse --short=12 HEAD) changed-files $(git -C vendor/$v status --porcelain | wc -l | tr -d ' ')"; done
for f in weights/chaplin.json weights/chaplin.pth weights/lm.json weights/lm.pth weights/auto_avsr.pth runs/tuned-p1.json runs/tuned-p1.pth runs/tuned-p1-helper.pth runs/tuned-p2.json runs/tuned-p2.pth runs/tuned-p2-helper.pth runs/baseline-p2.json; do echo "file $f $(sum $f)"; done
for p in p1 p2; do echo "recordings $p clips $(ls -d recordings/$p/*/*/ 2>/dev/null | wc -l | tr -d ' ') $(folder recordings/$p)"; done
```

On Jack's Mac it prints:

```text
code src f46418dbede1
code tests baff4686f4b2
code scripts 7777056f01d0
code pyproject.toml b4fd7bc66b98
code uv.lock e00f42c1ae74
code uncommitted-files 0
vendor auto_avsr 182b62837773 changed-files 0
vendor chaplin 7aee1f8fca77 changed-files 0
vendor freefall 67d375713405 changed-files 0
vendor usr2 e9e9c94e8d82 changed-files 0
file weights/chaplin.json e062e8c58579f54c
file weights/chaplin.pth e740cef369abeabd
file weights/lm.json 6e2d2004e4066af3
file weights/lm.pth c75aa39020dec98f
file weights/auto_avsr.pth fbf7cd70ff1c0e69
file runs/tuned-p1.json 6867cfddb8fd11e4
file runs/tuned-p1.pth a7717d8c0b8b93e7
file runs/tuned-p1-helper.pth d92379d62602dbb1
file runs/tuned-p2.json 88fe93b5fa12a92c
file runs/tuned-p2.pth cc34d4ccbc42da8e
file runs/tuned-p2-helper.pth missing
file runs/baseline-p2.json 324019db548847ad
recordings p1 clips 170 e840a4249a5769dc
recordings p2 clips 220 c724648618bf85d2
```

How to read a difference:

| Line that differs | What it means |
|---|---|
| `code` | Different code. Pull first. If `uncommitted-files` is not 0, there are local edits that were never committed. |
| `vendor` | Different upstream version. Run `scripts/setup.sh`. |
| `file weights/` | A different or missing starting model. Scores are not comparable until this matches. |
| `file runs/` | A different or missing tuned model. Retuning always gives a new file, so say when and why it was retuned. |
| `recordings` | Takes were added, deleted or re-recorded. The hash skips cached mouth crops and `.DS_Store`. |

## What is on this Mac

- **Machine:** Apple M5 Pro, 48 GB, macOS 27.0.1. Python 3.12.14, torch 2.16.0, mediapipe 1.5.0 (all from `uv.lock`).
- **Code:** nothing unpushed in `src/`, `tests/` or `scripts/`. All 42 tests pass.
- **Untuned models:** Chaplin and its language model, Auto-AVSR, and USR 2.0 (7.6 GB, optional, dropped after the comparison).
- **p1:** 170 takes in one sitting. Main model and helper model both tuned.
- **p2:** 220 takes in two sittings on the same evening, from the zip p2 sent. Main model tuned by p2, **no helper model**.

Both people read the same 50 commands, 10 baseline commands and 10 off-list phrases, at 1280x720. Every mouthed take is
marked silent, and every take has a face in all frames.

## Scores

50 mouthed commands per person, always on phrases the model had not trained on. The goal is 75% of words.
Brackets are 95% ranges, so gaps of a few points mean little.

| Reader | Person | Words right | Right first of 100 | In top 3 |
|---|---|---|---|---|
| Chaplin, untuned | p1 | 17% (5 to 28) | 26 of 50 | 40 of 50 |
| Chaplin, tuned | p1 | 59% (47 to 69) | 41 of 50 | 47 of 50 |
| Chaplin and Auto-AVSR, both tuned | p1 | 66% (54 to 76) | 42 of 50 | 47 of 50 |
| Chaplin, tuned | p2 | 67% (58 to 75) | 44 of 50 | 49 of 50 |

- p2's numbers were recomputed here from the readings p2 sent. The models were not run again over all the takes.
- p2 has no untuned scores and no score for two models together, so we can't yet say how much tuning helped p2.
- The small landmark model got 35 of 110 on p2's 10 baseline commands. Rerunning it here gave exactly the same counts.
  p1 can't be tested this way until a second sitting is recorded.
- **By Step 6 of [PLAN.md](PLAN.md), both people land on "decide together":** under 75% of words, under 90% right first,
  over 90% in the top 3.

## How it works now

- The main model is Chaplin, tuned on aloud and mouthed takes. The helper is Auto-AVSR, tuned the same way.
- The browser demo (`web.py`) reads with both. The dry-run demo (`demo.py`) uses only the main model.
- An empty reading always means "not sure", so holding the key with still lips is never a command.
- `live.py` joins it all: hold right Option in any app, lips are read, it happens. Dry run unless started with `--act`,
  which Jack asked for on 2026-12-21. The planner is Qwen3.8 27B on oMLX. A dry run on the real
  screen worked on 2026-12-21. A box in the notch (`panel.swift`) says what it is thinking and doing. Jack's
  first session with real clicks that day opened a tab and closed a window, with 7 to 8 s of planning each.
- So everyday commands no longer reach a planner: `actions.py` presses the shortcut or opens the app. The lips pick from
  over 500 commands. On p1's 50 mouthed takes, each read by the main model tuned without that phrase: 37 ran right, 3 ran
  wrong, 10 went on to the AI, whose best guess was right for 4 or 5. The limit for "sure" was set on the
  same takes, so expect a little worse.
- Since the evening session, at Jack's request, everything runs at once: no list to pick from, no confirmation timer. A tap of
  right Option cancels. Only requests to send, delete, pay, call or quit ask first (`actions.needs_yes`).
- In Jack's next session that day the planner said "done" without acting: it described the screen, and the judge we had
  given it only matches words. Now `recipe.py` first turns the words alone into an app and its shortcuts (right for the
  failed "make a new note", "find a photo of my dog" and "draft a message"). Freefall is only for what takes looking: it gets
  one app's window, and a judge that sees it. Tried in dry runs and with real keys in a test window.

- Later that evening `recipe.py` was rewritten (branch `computer-use`): the AI gets the front app's own menus, buttons and
  fields as text, works in rounds, and looks again after each. Every risky step asks on its own. Scored on
  `tests/tasks/` (`silent_dive.tasks`) and clicked for real only in a throwaway practice app. Not yet used by lips.

## Differences we know about

1. **p2 has no helper model.** p2 was tuned before commit 94f911e, which added it.
2. **Older code on Ahan's Mac is possible.** Commit 773523e fixed still lips being taken as a command. The tuning log
   ends before it, so the saved readings of both people still show the old "false accept, idle" rate. Ignore that row.

## Known problems

- "Not sure" is weak: with the right command taken off the list, a wrong one was still accepted 23 of 50 times (p1) and
  15 of 50 times (p2).
- Off-list phrases were accepted as commands 2 of 10 times for each person.
- Everything so far is one evening per person. No one has recorded on a second day.
- No log of the 20 live attempts per person (Step 5) is on this Mac.

## Next

- [ ] Ahan: `git pull`, run the comparison above, and push `plan/ahans-state.md`.
- [ ] Tune p2's helper on one Mac only, then share that file, so we don't end up with two versions:
      `uv run python -m silent_dive.tune --participant p2 --only-helper`
- [ ] Both: record a second sitting on another day. More mouthed takes helped most so far.
- [ ] Both: 20 live attempts each, then make the Step 6 decision together.

## Questions for Ahan

1. Which commit is your copy on, and do you have any changes that aren't pushed?
2. Did you change any settings, or delete and redo takes, before or after tuning?
3. Do you have untuned scores for p2? If not, run `uv run python -m silent_dive.score --participant p2 --models chaplin auto_avsr`.
