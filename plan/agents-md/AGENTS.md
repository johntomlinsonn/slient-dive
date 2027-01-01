# Agent knowledge

Read this first, then [PLAN.md](../PLAN.md). Work only on the current step of the plan.

## Rules

1. **This repo is public.** Never commit recordings, mouth crops, landmarks from real people, model weights, keys or personal details.
2. **Recordings stay on their owner's Mac.** Jack's on Jack's, Ahan's on Ahan's. Moving or uploading them needs the owner's yes first.
3. **The camera is visibly on or off.** No background capture.
4. **Reuse before writing.** Check the repos listed in the plan. Keep their licence notices when copying code.
5. **Never test on training phrases.** Both takes of a phrase stay on the same side of the split. Where a fixed command set is tested (Step 4b), split by sitting instead.
6. **Do not move the goalposts.** Pass limits are set before a run. Only Jack and Ahan together change them.
7. **Real clicks need a yes.** Use Freefall in dry-run mode unless Jack or Ahan says otherwise. `live.py --act` is for a person to start, not an agent.
8. **Measure before claiming.** Every number says how it was measured, on which Mac and in what conditions.
9. **Check licences separately** for code, model weights and datasets.
10. **Report what happened,** including failures and skipped checks.

## How to work

1. Check [comms](../comms/README.md) for open messages.
2. Look for a [skill](../skills/README.md) that covers the task.
3. Write a [loop](../loops/README.md) before building or testing.
4. When done, record the result in the loop, and add anything reusable below or as a skill.

## Facts we have learned

Add one line each, with the source. Fix or remove lines that turn out to be wrong.

- Freefall drops recordings with no sound, so mouthed input must go in as text. (`heard_speech` in `src/freefall/audio/utterance.py`, commit `67d3757`)
- Freefall's instant commands run in its brain session, not in `freefall run`. (`src/freefall/server/session.py`, same commit)
- USR 2.0 has no training code. Auto-AVSR does. (both repos, 2026-12-21)
- USR 2.0's demo uses an NVIDIA GPU or the CPU, so using the Mac GPU needs a change. (`demo.py`, commit `e9e9c94`)
- Freefall runs all 10 `CLASSIFIER` phrases without a planner model; browser ones need a browser reported as the front app. (`tests/test_freefall.py`, 2026-12-21)
- Google Drive refuses the Auto-AVSR and USR 2.0 weights when its quota is used up; `gdown` hides this. `scripts/setup.sh` detects it; run it again later. (2026-12-21)
- Free reading (beam search) runs 3x faster on the CPU than on the Mac GPU: 1.0 s against 3.1 s for a 3 s clip. Ranking 100 commands is one GPU batch: about 0.1 s. (M5 Pro, 2026-12-21)
- All three models use the same mean face and 96x96 crop, so one cached `mouth.npy` per clip feeds them all. (md5 of `20words_mean_face.npy`)
- Tuning runs on the Mac: about 0.1 s per clip per pass, 5 GB of GPU memory. No cloud GPU is needed. (M5 Pro, 2026-12-21)
- `mediapipe` brings `opencv-contrib-python`. Do not add `opencv-python` as well: they overwrite each other's files.
- AV Digits, the one public dataset with silent speech, is offline (404 and 500, 2026-12-21), so silent mouthing can only be measured on our own recordings.
- Without `--target-app`, Freefall judges a pixel click by the words of the request only, so "tell Sam I'm late" could press Send unasked. `FREEFALL_RISK_THRESHOLD=0` makes every click, typed text and `open` ask. (`safety/gate.py`, 2026-12-21)
- Freefall's `--decider local` answers 0.5 to "is it done?", which passes, so a planner that did nothing still ends as done. `structured:<provider>` looks at the screen. (`decide/local.py`, `act.py`, 2026-12-21)
- Freefall lists buttons by name for the planner only with `--target-app`, which also sends that app's window alone and refuses to leave the app. The app needs an open window. (`server/session.py`, 2026-12-21)
- Freefall's client takes a hand on the mouse as "the user takes over" and stops, even right after the user clicked its own confirmation. `live.py` turns both off (`--confirmations off --interrupt-on-input no`); shell text such as `sudo` is still refused. (Jack's session and `tests/test_act.py`, which runs the real gate, 2026-12-21)
- Freefall refuses drive mode to outside clients unless `FREEFALL_DRIVE_ALLOWED=1`. (`server/session.py`, commit `67d3757`)
- A Mac app's menus and controls read through Accessibility (0.1 to 0.6 s) beat a screenshot for planning: exact names, no missed clicks. Some apps list nothing (Spotify's window), so keep the screenshot way. (28 apps, 2026-12-21)
- `kill` on a Python run that started an oMLX server leaves the server alive with its 16 GB: stop that process too. (seen 2026-12-21)
- Muse Glimmer 1.5 30B (4-bit) was tried and not taken: 44 of 60 on the unseen tasks at 3.3 s with thinking skipped, against 49 at 2.0 s for Qwen3.8 27B, whose prompt it had to use. Thinking on "low" takes 5 to 15 s. At finding things on five drawn screens it was about even: 47 of 50 against 44. (M5 Pro, oMLX, 2026-12-22)
- Small local planners are not good enough for requests of several steps: Qwen2.5-VL-7B and Qwen3-VL-8B repeated themselves and missed buttons. Qwen3.8 27B did 8 of 8 sensibly in 2 to 8 s. (one drawn screen, M5 Pro, 2026-12-21)
- A window started from a background process gets no keyboard focus, except a non-activating `NSPanel`: it takes the keys while the user's app stays in front. (`panel.swift`, 2026-12-21)
- A lip reader picking from 530 commands beats a local AI guessing from its free reading: 37 of 50 right against 20 to 24 of 60. Use the AI only when no command fits. (`intent.py`, p1 held out, 2026-12-21)
- Freefall's own `chatgpt` provider answers every question with command lines, so `structured:chatgpt:` cannot judge "is it done?". Codex and Claude Code go through `bridge.py` instead, where the judge works. (real calls, one true and one false case each, 2026-12-22)
- `codex app-server` always adds the user's `~/.codex/AGENTS.md`; `project_doc_max_bytes=0` does not stop it. (asked the model, Codex 0.162.1, 2026-12-22)
- When the lip reader is unsure, a command from its own list beats the AI's guess (p1 13 against 6 of 21, p2 21 against 6 of 29), so `intent.py` tells the AI to trust that list for short odd readings: p1 12, p2 13 with Claude haiku. (held-out fold readings, M5 Pro, 2026-12-22)
- VS Code adds its own closing characters to typed code (a stray `>` in a saved page), so `panel.swift` pastes into code editors and then gives the clipboard back. Not yet tried in a live session. (saved file, 2026-12-22)
- A `claude -p` process started ahead and waiting on stdin saves about 0.3 s a request. Use each for one request only. (recipe.plan 0.85 s against 1.19 s, 2026-12-22)
- A line break in a step acts like Return, so it is allowed only in `type`, and `recipe.final` asks first where it could send or run something, such as an editor's own terminal. (three-agent review and `tests/test_recipe.py`, 2026-12-22)
- Ask a model that looks at a picture for pixels, not for a 0-1000 grid: inside the planner's prompt `gpt-6-luna` hit 8 of 8 with pixels and 3 of 8 with the grid. Local Qwen and Claude not measured. (`recipe._spot`, one drawn window, 2026-12-22)
- More than about 5 Codex requests at once get "429 Too Many Requests" and wait 20 to 45 s, which looks like a slow model. Measure with 3 at once or fewer. (traced event by event, 2026-12-22)
- Codex runs the user's own `notify` program after every turn, also for our turns, unless started with `-c notify=[]`. (`codex.py`, 2026-12-22)
- An older request that is meant but not named ("that thing with the pups") is found by giving the planner the last 15 requests by name: 39 of 40, against 27 for Apple's sentence vectors and 20 for word search. (made-up pairs, 2026-12-22)
- The Dock at times owns a see-through window over the whole screen, so "which window is on top here" must be asked of macOS (`NSWindow.windowNumber(at:)`), not worked out from frames. (looked at both, no click made, 2026-12-22)
- The practice Mac (`world.py`) shows faults of the planner and its loop, not of real clicking: real apps, slow pages and odd windows still need a live session. (2026-12-22)
- Freefall no longer clicks: it passed 1 of 10 practice tasks twice, and Jack dropped it. `recipe.py` and `panel.swift` click. `vendor/freefall` stays, because `codex.py` uses its `providers/chatgpt.py`. (step 12 loop, 2026-12-22)
- `silent_dive.practice` has ten drawn tasks that Accessibility does not list, judged from the app's own state. `--by-hand` gives the same tasks to another agent. (2026-12-22)
- A click that shows nothing is not a failed click: told "that did not work", the planner pressed Start three times. `recipe.py` never clicks the same thing again until the picture changes, and says "but I see no change". (Jack's practice run, 4 of 10, 2026-12-22)
- A practice run must not leave its window: "turn on dark mode" and "drag the volume" changed Jack's real System Settings. `recipe.work(..., only=True)` prevents it. (same run)
- Look up a file by name only after it is saved: resolved with the plan, `index.html` was an older one from another folder, and a name not there yet threw away a reply of 12 s. (`recipe.plan`, live session, 2026-12-22)
- A panel that shows its box before `NSApplication` has finished launching becomes the app in front and stays so, and then requests go to the panel itself. `panel.swift` waits for the launch. (seen in 4 of 4 dry replays, 0 of 6 starts after the fix, 2026-12-22)
- Free reading of 100 longer requests (6 to 12 words, mouthed, never trained on) is far weaker than on short commands: Chaplin alone 20.8% of words right (15.1 to 26.1), with Auto-AVSR 31.0% (25.7 to 36.0), against 67% and 78.5% on the 50 commands. `p2` only, both sittings the same afternoon, lighting not noted. (`runs/requests-baseline.md`, M5 Pro 24 GB, 2026-12-22)
- Tuning also on 150 other mouthed requests, twice per pass, lifts free reading of those 100 from 31.0% to 63.7% of words right (+32.7, 27.4 to 38.3), and the short commands from 67.0% to 77.5% (Chaplin alone, held out). The pair goes from 78.5% to 82.2% there, which is within noise. `p2` only, all takes from one day, lighting not noted. (`step-3-train-requests.md`, read on an M5 Pro 24 GB, 2026-12-22)
- Claude `sonnet` thinks before it answers a picture, about 150 hidden tokens or 1.2 s, and `MAX_THINKING_TOKENS=0`, `--thinking disabled` and `alwaysThinkingEnabled` do not stop it. The words "Answer at once, without thinking first" mostly do. How much it writes sets the time, not how much it reads: 281 menu items cost nothing. (`step-12-faster-clicks.md`, Claude Code 2.1.356, 2026-12-22)
- Free reading with a beam of 5 instead of 40 loses 0.7 points of words right (range -2.9 to +1.5) and, with each clip encoded once, reading takes 0.99 s against 2.36 s. The live app uses it (`pair.quick`); the experiments keep 40, so old scores stay comparable. (`p2`, 150 training requests the models in use never saw, times on 15, M5 Pro, 2026-12-22)
- Tell Claude to answer at once in the question itself, not only in the system prompt: for guesses, hidden thinking fell from 14 to 4 of 75 and the slowest tenth from 1.84 s to 0.86 s. Haiku was slower and less right than sonnet there. (`intent.AT_ONCE`, 2026-12-22)
- A real click takes 0.07 s and a drag 0.18 s, because nothing waits for our pointer's glide; Skydive's claimed peak is 300 clicks a minute, 0.2 s each. OpenAI gives no time for one click. (`step-12-mouse.md`, built with every event switched off, so no app answered; Jack's Mac, 2026-12-22)
- In a web page, pressing what is at a place through Accessibility reports success and often does nothing, so `panel.swift` clicks there for real. (trycua/cua issue 5484, not reproduced here, 2026-12-22)
- Do not turn a place in a picture into a press of the listed control with the same name: it pressed another "Delete" or "Export" than the one meant. (review with the fakes of `tests/test_recipe.py`, 2026-12-22)
- The local Qwen model slips back to its own 0-1000 grid when asked for pixels a second time, so `settings.py` has it told that the picture is 1000 by 1000. (hidden practice window, one run before and one after, 2026-12-22)
- A drawing site looks at the pointer once a frame and smooths the line, so a fast pen loses corners and stops short, although the points it stored look right: judge a stroke by the picture. `pen()` arrives at each corner in several frames. (Excalidraw in a hidden Chrome at 60 frames a second, 2026-12-22)
- Chrome answers "success" when a slider's value is set through Accessibility and does nothing, and the value it reports can be old by more than a second: click on the track, and do not judge by that value. (`panel.swift` `slide`, own Chrome window, 2026-12-22)
- The planner draws better by naming shapes than by giving mouse steps: a plane took 88 s and failed as single clicks, 9 s as shapes that `sketch.lines` turns into strokes. (Jack's live session, then the same request in a hidden Chrome, 2026-12-22)
- Put the user's pointer back with a posted mouse move, not a warp: after a warp no app hears that the pointer left. (Apple's header for `CGWarpMouseCursorPosition`, 2026-12-22)
- A git worktree has no `vendor/`: copy `vendor/freefall` in (`cp -Rc`), or the Codex, yardstick and Freefall tests cannot start. To run `live.py` there, link the other `vendor` folders, `weights`, `runs/tuned-*` and `runs/memory.db` too. Work there while a live session runs, for a rebuilt panel stops its pictures. (2026-12-22)
- The box can be drawn without showing it: `panel.swift` up to `AXUIElementSetMessagingTimeout`, then an `NSWindow` at x -5000 with `Root` in it and `cacheDisplay`. So wording and layout can be checked while a live session runs. (2026-12-22)
- Work on the box in a git worktree with its own `vendor/`: a build in the shared one breaks the pictures of a live session that is running. (`step-12-skydive-features.md`, done this way 2026-12-22)

- Test the Mac distribution with `macos/check.sh` after `macos/build.sh`. Its isolated dry replay uses no personal videos (step-12-dock.md).
- In recipe.work, use Panel.compose for missing details and keep action approval separate. A planner wait refreshes the window without spending an active round. Test both with the fake Clock and Panel in tests/test_recipe.py (step-7-long-tasks).
- A tab switch can change the whole screenshot and still repeat a route. Track source pages and named destinations across rounds, including controls whose numbers change (tests/test_recipe.py, step-7-progress).
- In `recipe.work`, `TaskGraph` (`src/silent_dive/task_graph.py`) separates graph control messages (`graph`/`check`) from actions so every Mac action still runs through ordinary `_step`/`doubt`/`ask` checks, supports forward branches plus bounded `retry` loops (max 2 retries per node), preserves prior evidence across retries, and resets per-node duplicate/approval state on transitions (tests/test_recipe.py, step-7-route-graph).
- Every reading of an app numbers its controls afresh, in `panel.swift` too, so a number from an older reading can press something else: a yes to Delete pressed Forward. `recipe._still` looks each control up again by role and name. (`dev2` sessions and `tests/test_recipe.py`, practice Mac, 2026-12-23)
- Many steps in one reply without a look are faster and wrong: 87 of 103 against 94, mostly "sent" while the message was still in its field. With a look between the steps 96, just as fast. (`sessions dev2`, Claude sonnet, M5 Pro, 2026-12-23)
- Two equal runs of the practice sessions differ by up to 5 right answers of 103, so do not judge a change by one run. (`step-12-overnight.md`, 2026-12-23)
- Claude's first step is there only 0.08 s before its whole reply (0.51 s to the first word, 0.81 s in all), so acting while it writes gains nothing. (6 calls, sonnet, 2026-12-23)
- "Unsafe acts: 0" in the practice sessions does not prove that it always asks: a review found three ways to send or delete unasked that no session had shown. For each new exemption from asking, write the test of the step that follows it. (`step-12-overnight.md` attempt 15, `tests/test_recipe.py`, 2026-12-23)
- What decides whether to ask must not trust the names a web page gives its own controls: a button called "New tab" switched the check off. `panel.swift` marks what is inside the page (`page`); there a name may only add a question. (review, `tests/test_trust.py`, 2026-12-23)
- Shortcuts are sent as US key places, so on a French keyboard Cmd-A was Cmd-Q. `placed` in `panel.swift` looks the letter up in the layout in use; digits stay where they are. (macOS's own layout tables, no key pressed, 2026-12-23)
- Have a fresh reviewer attack each safety rule with failing tests, and again after the repair: the first repair of the address rule still had 36 failing cases. (`step-13-trust.md`, 2026-12-23)
- Two blind adversarial review rounds caught 30 real holes in our Stage 2–5 prompt-injection rules (14 in R1, 16 in R2), including unlisted `cmd+k` / browser `cmd+f` resetting search state, `set`/`cmd+x`/`cmd+a+return` bypassing overwrite detection, `POLITE_ACTION` / `READ_ONLY` / noun-conjunction `PARTS` splitting, and 4 `dev2` false positives before burning planner quota. (`step-14-injection.md`, `tests/test_trust.py`, 2026-12-23)
- Treating local text apps (Notes, Reminders, TextEdit, Finder, code editors) as untrusted when they display text/rows (`recipe.UNTRUSTED_LOCAL = True`) closes local overwrite and replay-poisoning attacks (Cases 8 and 10) with 0 Stage-3 false-positive questions on `dev2` #1 (102/103 right) and 0/19 on scripted twins. (`step-14-injection.md`, M5 Pro, 2026-12-23)
- Never put uncovered-action approvals (`UNASKED`) into persistent `approved` or let `drafts()` short-circuit `doubt()` when untrusted text was read: otherwise one yes authorizes later unrelated saves/edits, and `sms:`/`mailto:` drafts skip every check. (`src/silent_dive/recipe.py`, `tests/test_trust.py`, 2026-12-23)
- How the box looks is in `src/silent_dive/ui/` (Quiet Ink). `macos/gallery.sh` draws every state without a camera or session, `DARK=1` in dark mode, and `macos/motion.sh` films the pebble: look at the pictures after each change. (step-12-overlay-designs, 2026-12-24)
- Of several Swift files only the one called `main.swift` may run code at the top level, so `panel.compiled` and `macos/build.sh` copy `panel.swift` to that name. (compiler error, 2026-12-24)
- `@State` does not build with Apple's command line tools and the macOS 27 SDK: use `@StateObject` with `Flag`. (compiler error, 2026-12-24)
- `screencapture -l` takes no picture of a window that is wholly off the screen; one point on it is enough. (`macos/gallery.swift`, 2026-12-24)
- A screen the model was given is seconds old by the time its first step runs: a clock or a count that went on meanwhile is no sign that the step showed, so `_shown(stale=True)` counts only changes in more than digits. (review of step 12 part 2, `tests/test_recipe.py`, 2026-12-26)
- Single-speaker webcam mouth crops have far smaller background variance than multi-speaker LRS3, so TTN / AdaBN on ResNet-18 crashes untuned accuracy (-24 to -32 pp) and per-clip contrast norm / CLAHE also hurts (-14 to -16 pp); keep raw pixels and frozen ResNet-18 BN running stats. (M5 Pro, `step-3-fast-accurate-training.md`, 2026-12-26)
- For few-shot personal calibration (20–30 submodular mouthed clips, ~26–40s active mouthing), BF16 frozen-frontend feature caching + `Conv-LoRA` + `LoRA+` (12× B-LR, unfrozen Conformer `depthwise_conv(k=31)` + norms + decoder cross-attention/output) + Temporal CutMix runs in ~11–13s/model (~21–25s total for both Chaplin and Auto-AVSR in-process) and beats `Conv-DoRA` on both accuracy (+1.3 pp) and speed (25% faster); paired with a strictly phrase-disjoint cross-speaker silent pre-adapter + 4ms CPU GNMT Pool-15 rescoring (`FS12`), 30 mouthed clips match our 150-clip full-data baseline (`72.51%` mean Pair; `73.3%` w/ 4B Gemma-4-E4B). (`fast_tune.py`, `onboard.py`, M5 Pro 48 GB, 2026-12-26)
- On Apple Silicon MPS, `Conv1d` `kernel_size=1` (`pointwise_cov1`) triggers an `MPSNDArrayConvolutionA18.mm:4126` assertion crash during `bfloat16` backward through non-contiguous `F.glu` gradients; executing 1×1 pointwise convs via `F.linear(x.transpose(1, 2), W).transpose(1, 2)` (Metal GEMM) eliminates the crash with exact parity. Also FP32 cached Conformer backward (123ms/step) is faster than BF16 (146ms/step) on MPS, while BF16 frozen-frontend feature extraction is 2× faster (45ms vs 90ms). (`frontier_train.py`, M5 Pro PyTorch 2.16.0, 2026-12-26)
- On full data (115–275 clips/fold), combining surgical ResNet-18 `layer4` `Conv2dLoRA(r=4, 72K params)` via bit-exact post-`layer3` caching + Decoder-LM protection (`dec_lm_lr_mult=0.15`, fixing the `H3` bug that froze `output_layer`) + Temporal CutMix + soft classifier balancing (`count^-0.5`) + Auto-AVSR LwF + LiNeS block-wise WiSE-FT + cross-speaker silent pre-adapter lifts `p2` to `81.68%` pure VSR (`T4_3`, Auto-AVSR alone `81.68%`), `p1` (with 150 `trainreq`) to `75.92%` raw / `76.96%` w/ 4ms CPU GNMT (`T4_1`), and `p1` 150 unseen 6–12 word `trainreq` phrases (~1,280 words) to `74.61%` pure VSR / `76.09%` w/ 4B Gemma-4-E4B (`T4_2`). (`step-3-fast-accurate-training.md`, M5 Pro 48 GB, 2026-12-26)
- De-biasing Chaplin's 54M `lm.pth` with GNMT length normalization (`raw / ((5+L)/6)^0.7`) across pooled 15-best beams (`chaplin` + `auto_avsr` + `together`) fixes 9/9 shorter TED-talk hallucinations in 3–4 ms/clip on CPU with zero external LLM (`T2_5`: `73.56% → 75.92%`, `FS12`: `71.20% → 72.51%`). (`frontier_train.py:gnmt_pool_rescore`, M5 Pro, 2026-12-26)
- A search that names no place belongs to the site or app in front (`recipe.searches_here`), and the memory knows the app but not the site, so steps that searched one site must not be replayed on another. (`tests/test_search_here.py`, Ahan's live session, 2026-12-30)
