# Silent Dive

Hold a key, mouth a command without making a sound, and an AI agent does it on your Mac.

<!-- Demo: add the video or GIF here. Say if the reader in it is tuned, and show it at real speed. -->

A webcam reads your lips on your own Mac. Common commands (apps, shortcuts, websites, volume) run directly; longer requests go to an AI planner of your choice, local or cloud. It is for places where talking to your computer is awkward: an office, a library, a shared room. It is inspired by OpenAI's Skydive and is not affiliated with OpenAI.

**This is a research project, and it misreads lips often. It reads you far better after you tune it.** Words read correctly on 50 mouthed commands per person, none of them used for tuning (95% range in brackets):

| Lip reader | Person 1 | Person 2 |
|---|---|---|
| As downloaded, not tuned | 17% (5 to 28) | not measured |
| Tuned to the speaker | 59% (47 to 69) | 67% (58 to 75) |

Picking from a list of 100 commands is easier: the right one came first 26 of 50 times untuned, and 41 and 44 of 50 tuned. Only two people have been measured, the two who built it, with their own webcams on Apple M5 Pro Macs ([method and full results](plan/loops/step-2-4-models.md)). Your results may differ.

Those numbers come from the full method, run from Terminal: you record phrases for about 15 minutes, then your Mac trains for about 25. The Mac app has a shorter onboarding of 20 phrases, and how well that one reads has not been measured in the app. Either way, the recordings stay on your Mac.

## Who made it

Jack Tomlinson and Ahan.

## Mac app

[Download Silent Dive for Apple silicon](https://github.com/johntomlinsonn/slient-dive/releases/latest/download/Silent-Dive-arm64.zip) · macOS 15 or later · allow about 6 GB of free space and internet for setup.

1. Unzip and move **Silent Dive** to Applications, then open it. Silent Dive lives in your **Mac's status bar** (top right) rather than the Dock, styled in the same Quiet Ink look as its on-screen popups. This build is ad-hoc signed and has no Apple notarization. If macOS blocks it, review the release and checksum before using **System Settings → Privacy & Security → Open Anyway**.
2. On first launch, the two-step **Setup** window lets you:
   - **Choose your model provider**: any local AI (oMLX, Ollama, LM Studio, or any local OpenAI-compatible server), CLI subscription (Claude Code, Codex, Gemini CLI, OpenCode CLI), cloud API (OpenRouter, OpenAI, Anthropic, Google Gemini, Groq, xAI, DeepSeek, Mistral, Together, Fireworks, DeepInfra, Perplexity, Vercel), custom OpenAI/Anthropic-compatible endpoint, or **Known commands only**. You can test the connection right in the window and switch providers anytime from the status bar icon.
   - **Choose your lip-reader weights** (nothing is downloaded automatically): **upload/import your own weights** (`tuned-*.pth/.json` or `chaplin`/`lm` weight files/folder), **record & tune your own weights** in an onboarding window (20 short phrases), or **download the untuned base weights** (~1.5 GB, lower accuracy) to try immediately.
3. Click the Silent Dive pebble icon in the status bar and choose **Activate** for a dry run. Allow Accessibility for the global right Option key and reopen if prompted. First activation installs the Python runtime and upstream code (weights are only fetched when you explicitly choose to download or tune). Check progress from the status bar popover.
4. Allow Camera when asked. Once the status bar shows **Dry**, hold right Option and mouth “what time is it”, then release. Tap the key to type instead. The camera light stays on while active. Choose **Deactivate** from the status bar to release the key and camera.
5. Click the status bar icon and open **Settings…** (`⌘,`) to change your model provider, action speed (`deliberate` / `balanced` / `fast`), how much it asks (`strict` / `balanced` / `relaxed`), blocked apps, standing instructions (`runs/instructions.txt`), extra commands, reader profile, live take saving, and macOS permissions. API keys can be saved in macOS Keychain or kept for the current session only.
6. Only enable **Allow real actions** when ready. The base reader has no personal training and can misread commands. Clicks and typing may happen immediately. Tap right Option or press Esc twice to cancel. By default, quitting resets real actions back to dry run.

The app keeps its own files under `~/Library/Application Support/Silent Dive` (or the repo folder when started from Terminal). Running `uv run python -m silent_dive.live` or `uv run python -m silent_dive.app` in Terminal launches the exact same status bar app against your local repo environment (`--headless` runs directly in Terminal without the status bar UI). To use an existing tuned reader in the deployed app, copy your own `runs/tuned-<profile>.json` and matching `.pth` into its `runs` folder and select the profile in Settings.

To build from source on Apple silicon with Xcode Command Line Tools and Homebrew uv, run `macos/build.sh` then `macos/check.sh`. The check tests the status bar app, Quiet Ink windows, universal provider settings, signature, `LSUIElement` plist, reader loading, and replays blank video without the camera or real actions.

## Command-line setup

The original CLI and browser demos need an Apple silicon Mac, [uv](https://docs.astral.sh/uv/) and about 6 GB of disk. The project plan is in [plan/PLAN.md](plan/PLAN.md).

```bash
scripts/setup.sh
```

This fetches the pinned upstream code and the model weights. One of the weights sits on Google Drive, which often refuses with "quota used up": [Auto-AVSR](https://drive.google.com/file/d/1r1kx7l9sWnDOCnaFHIGvOtzuhFyFA88_/view) (1 GB), the second model that reads together with the first. Everything else works without it. If it refuses, run the script again later, or open the file in a browser where you are signed in to Google and save it yourself as `weights/auto_avsr.pth`.

## Try it in the browser

```bash
uv run python -m silent_dive.web
```

Open http://localhost:8766, turn the camera on, hold Space and mouth a phrase. The page shows what it read, the closest of 100 commands, and the full list. It runs on this Mac, records no sound and saves nothing. After tuning (below), add `--participant p1`: two models tuned to you then read together.

Already tuned before the second model was added? Run `uv run python -m silent_dive.tune --participant p1 --only-helper` (about 2 minutes).

Tuned on longer requests as well (`tune_requests.py`, all three stages)? The web demo, the terminal demo and the live app then read with those models by themselves, if the short commands passed their check. To go back, rename `runs/tuned-p1-req.json`.

## Let it control your Mac

Needs a tuned participant (below). With the local AI, the default, it also needs [oMLX](https://github.com/jundot/omlx) and the model `lmstudio-community/Qwen3.8-27B-MLX-4bit` in LM Studio's model folder (16 GB of memory while it runs). If `underlotus/Qwen3.8-27B-heretic-ara-oQ4e-mtp` is there too, it uses that: the same model, writing twice as fast. Lip reading and clicking always happen on this Mac. With the local AI the planning does too, so everything stays on it.

1. In System Settings > Privacy & Security, turn on Terminal under Screen & System Audio Recording and Accessibility, then quit and reopen Terminal. macOS asks for the camera the first time you start it: allow it.
2. Try it as a dry run, which only prints what it would do:
   ```bash
   uv run python -m silent_dive.live --participant p1
   ```
3. Let it act:
   ```bash
   uv run python -m silent_dive.live --participant p1 --act
   ```

No oMLX or Qwen model? Add `--no-planner`: only the known commands run (shortcuts, apps, pages, volume), with our tuned reader and no AI, and anything else is refused. It is still a dry run without `--act`.

Two options add to that, still with no AI:

- `--more-commands` lets the lips pick from 155 more commands ("pause music", "go to the next desktop", "open wifi settings", "make it bold", more sites). It is opt-in because a longer list is misread more often.
- `--free-text` reads your lips freely when no command fits. Mouth "type hello world", "search youtube for cats", "directions to the airport" or "translate hello to spanish": the box shows the words, and they run only after you press Return (Esc says no).

For real, with Claude as the planner (it uses your Claude plan):

```bash
SILENT_DIVE_BRAIN=claude SILENT_DIVE_MODEL=sonnet uv run python -m silent_dive.live --participant p1 --act --more-commands
```

`scripts/live-p2.sh` runs all of this for real as `p2`, after you type `yes`. `FEWER=1` drops the extra commands, and `--planner` uses the full AI instead.

Hold **right Option** in any app, mouth a request, and let go. A box drops out of the notch and says what it is thinking and doing. While you hold the key, the bars in it move with your lips: that is how you know it sees you. It says so when it cannot. While it runs, other apps do not see that key; they get it back when you quit.

It knows over 500 commands: every installed app, common websites, shortcuts, volume and brightness (`src/silent_dive/actions.py` lists them). One it is sure of runs in under a second, in the app in front, with no AI involved. So bring the app you want to control to the front first: "close this tab" closes a tab there.

When none fits, an AI turns the reading into a real request and works out the steps (`src/silent_dive/recipe.py`). It does not look at a picture first: it gets the app's own menus, shortcuts, buttons and fields, so it can use an app it has never seen. It presses, types, looks at what changed, and goes on until it is done: about 3 seconds for a simple request, 5 when it has to look in between. It reads the app while you are still speaking. The first request in an app takes a few seconds more.

**Long requests.** With a planner and real actions enabled, try “Start the export, wait until it finishes, then show me the file.” Silent Dive tracks elapsed time and can check the window again after a countdown. Each planner check may use your provider. Leave the app active and the target window open. Quitting or deactivating ends the task.

For complex multi-step requests (such as analyzing a source and producing a diagram, chaining multiple steps, or continuing unfinished work), the planner first builds an in-session task graph (`src/silent_dive/task_graph.py`) of 2 to 12 milestones with verification tests, optional conditional branches, and bounded retry loops. Each milestone runs ordinary checked Mac steps, advances only after recording concrete evidence (or loops back to its `retry` target, up to two retries per milestone, while preserving prior work), and finishes only when the final verification milestone passes.

After every five action rounds, the planner checks the screen against the original goal and reports what remains. If the same sequence of two to six navigation actions repeats twice, Silent Dive asks for a new approach before continuing. It allows one return through the Tab menu when the planner identifies what it learned and what it still needs to do there. If the planner keeps proposing the blocked route, the task stops as unfinished.

If a question appears, type your reply and press Return to continue the same task. Esc cancels. Replies go to the planner, so enter passwords and codes directly in the app that needs them. A reply never replaces a separate action confirmation.

Waiting for a reply has no timer. The planner can request repeated waits of up to 24 hours each. Silent Dive stops and reports unfinished work if it stalls or reaches 120 active planning rounds. Timed waits and page loading checks do not use that allowance.

**It remembers.** Say "make a website about dogs", then "make the title red", then "no, blue": it knows what "it" is, what it made, and that red was wrong. It keeps your requests and the steps it took for 90 days in `runs/memory.db` (on this Mac, git-ignored, readable only by you; it holds words you asked it to type).

- Cancel, correct it ("no, ...", "I meant ...") or say it again, and it treats what it did as wrong and never repeats it.
- Successful shortcuts can be used again without the AI. Plans that asked for input or requested a wait are excluded from automatic replay.
- Mouth "forget that", "forget everything about dogs" or "forget everything" to erase it.

Some apps list nothing (Spotify's window, games). There the same AI gets a picture of that app's window and clicks in it with your real mouse. macOS asks for Screen Recording for this. It can also hover, right-click and drag there, and draw with a site's own pen: "draw a boat with the website's pen" (lines only, in the pen's color). "Draw a boat on my screen" still draws over everything.

**Tap right Option to cancel**, at any moment, or hold it to say something else instead. Clicks and typing do not ask first. Sending, posting, deleting, paying, calling, logging out and quitting do, and so does opening a web address you did not name, on a site we do not know, or giving such a page words from another app. Each one asks separately: Return for yes, Esc for no. It goes by the names of buttons and menus, the words of your request and the AI's own opinion, and a button with an odd name can slip through. So watch the box, and close your password manager first.

**Fewer questions, less safe:** add `--no-trust-checks` to the command (or `FAST=1` before `scripts/live-p2.sh`). Then it no longer asks before an unknown web address, before words from another app or your clipboard go into an unknown page, or before some Returns in a terminal. Text on a page could then talk the AI into sending what it sees to a stranger. Sending, deleting and paying still ask. It saves you those questions; the checks themselves take no time you would notice.

**Other ways to steer it:**

- **Type instead of mouthing:** tap right Option when nothing is running, type in the box, press Return.
- **Put a misread right:** when a request was cancelled, failed or not understood, tap right Option within two minutes. What it understood is in the box already: correct it, or type over it.
- **See what you can say:** type "what can I say". The empty box also names two examples for the app in front.
- **Stop:** press Esc twice within a second, or tap right Option.
- **Watch the orange pointer:** it is the program's own and shows where the mouse is used. Most buttons and menus need no mouse, so then it stays away. For a real click your pointer is borrowed for less than a tenth of a second and put back; after a hover it is put back with the next real click.
- **Take the mouse:** move it and it waits, then looks at the screen again before it goes on. Known commands such as "scroll down" do not wait.
- **Ask where something is** ("where do I turn on dark mode"): it circles it and does not click.
- **Draw and write on the screen** ("draw a house on my screen", "circle the search box", "put a note on the screen that says buy milk"): clicks go through the drawing. Ask for changes ("add a tree"). Say "clear the drawing" or click its ✕ to remove it. In Freeform, Notes, Keynote, Pages, Word and PowerPoint, "draw a house" puts a picture into the app instead.
- **Speed:** `SILENT_DIVE_SPEED` in `.env` is `deliberate` (circles what it is going to click), `balanced` or `fast`.
- **Your own standing wishes:** write them in `runs/instructions.txt`, such as "Use Apple Mail for email." Git ignores that file. They go to the AI with every request it plans, and never switch off a question before something risky.


The camera and its light stay on while the program runs, so filming starts at once. Pictures are only read while you hold the key.

### Choose who does the thinking

| `SILENT_DIVE_BRAIN` | What you need | Where your words and screen go | What it costs |
|---|---|---|---|
| `local` (default) | oMLX and the model above | Nowhere: they stay on this Mac | Nothing, but 16 GB of memory |
| `openrouter` | An [OpenRouter](https://openrouter.ai) API key | To OpenRouter and the host of the model | Paid per use; some models are free, with limits |
| `claude` | Claude Code, signed in | To Anthropic | Uses your plan and counts towards its limits |
| `codex` | Codex, signed in | To OpenAI | Uses your plan and counts towards its limits |

"Words and screen" means what you mouth and what the app in front shows: its text (also the document that is open), sometimes a picture of its window, and your last requests with what was done. They are sent only when a request needs the AI; the commands it knows by itself send nothing.

```bash
cp .env.example .env
chmod 600 .env
```

Then set `SILENT_DIVE_BRAIN` in `.env`, and `OPENROUTER_API_KEY` for OpenRouter. `SILENT_DIVE_MODEL` picks another model; `.env.example` has examples. To go back, set `SILENT_DIVE_BRAIN=local` or delete `.env`. A variable of the same name set in Terminal wins over the file.

On the same 20 made-up practice tasks (M5 Pro, 2026-12-22): local Qwen 18 right at 2.2 s each, Codex with `gpt-6-luna` 18 at 2.0 s, Claude Code with `haiku` 16 at 1.0 s. That is too few to rank them. OpenRouter has not been tried with a real key yet.

Claude Code and Codex only think here: their tools are off, and each request is a new conversation that is not saved. Codex still reads your own `~/.codex/AGENTS.md`, if you have one.

With OpenRouter, text goes only to hosts that say they do not train on it, which can rule out some free models.

### How good is it?

`tests/tasks/` holds 260 requests of many kinds, with the answers that count as right. This scores the AI on them without touching any app:

```bash
uv run python -m silent_dive.tasks --menus
```
```bash
uv run python -m silent_dive.tasks --wrong
```

`--brain NAME` scores another AI for one run; any but `local` is sent the tasks and the saved menus.

Qwen3.8 27B on an M5 Pro, 2026-12-21, given the right words (reading lips adds its own mistakes):

| Tasks | Right |
|---|---|
| Unseen until this one score | 49 of 60 (82%) |
| Mac, files, windows, apps | 47 of 50 |
| Web | 47 of 50 |
| Invented apps it cannot know | 47 of 50 |
| Writing, mail, messages, calendar | 41 of 50 |

Half of the requests took under 2 seconds. The lower four were used while building it, so trust the first one most. Two fixes, for call buttons and new emails, came after it. With real clicks in a small practice app, 19 of 20 requests worked.

## Find out how well it reads you

Use a pseudonym such as `p1`. Recordings stay in `recordings/` on this Mac and are git-ignored.

1. Record in the browser (about 15 minutes). Run this, open http://localhost:8767, turn the camera on, and allow the camera and microphone. Then hold Space for each phrase. Stop and rerun any time: it resumes.
   ```bash
   uv run python -m silent_dive.record --participant p1
   ```
2. On another day or in another sitting, record the 10 baseline commands again:
   ```bash
   uv run python -m silent_dive.record --participant p1 --kind classifier
   ```
3. Tune to you, always testing on phrases the model never trained on (about 25 minutes, no recordings leave the Mac). Press **Start tuning** on the recording page, or run:
   ```bash
   uv run python -m silent_dive.tune --participant p1
   ```
4. Build the results table, untuned and tuned, in `runs/results.md`:
   ```bash
   uv run python -m silent_dive.score --participant p1 --lighting "desk lamp, evening"
   ```
5. Compare with the small landmark model (needs both sittings):
   ```bash
   uv run python -m silent_dive.baseline --participant p1
   ```
6. Try it live, 20 attempts, dry run:
   ```bash
   uv run python -m silent_dive.demo --participant p1
   ```

Review or delete clips with `uv run python -m silent_dive.browse --help`.

### Let it learn from real use

1. Add `--save-takes` to `silent_dive.live` (or `SAVE=1` before `scripts/live-p2.sh`). It keeps the video of each request in `recordings/unreviewed/`, on this Mac. Only the person whose name is in `--participant` should mouth, and only with their yes.
2. Afterwards, say what each one really was. It plays the take; type the words, or press Enter if it got them right:
   ```bash
   uv run python -m silent_dive.browse review p1
   ```
3. Tune again (step 3 above; it takes longer with live takes, not timed yet). It tries your live takes as extra training, uses them only if they make unseen phrases read better, and says how well it reads the live takes themselves.

## Development

`uv run pytest` runs the tests. They need `scripts/setup.sh` but no camera or microphone.

[docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md) explains how the parts fit together: the pipeline, the ways to run it, the command tables, safety, the experiments and their results, the branches, and known issues.

## Licences

Our code is MIT. Upstream code keeps its own licence (Freefall, Chaplin and USR 2.0: MIT; Auto-AVSR and ESPnet: Apache 2.0). **The model weights were trained on research datasets, some limited to non-commercial academic use.** They are not part of this repo; check their terms before you use them.
