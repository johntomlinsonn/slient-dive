# How to make Silent Dive the best open computer-use repo

2026-12-23. Round one: six research threads (255 findings with links) and an audit of our own code (30 findings) at `130c56a`. Round two, the same day: numbers 1 and 2 were fixed, and four deeper threads (144 findings, in `notes/round2-*.md`) changed the order below. Details are in [notes/](notes/).

**How sure each thing is.** *Checked* means tested on our code or read at the source by the lead session. Everything else is from the notes, where `[read]` means that a researcher opened the page and `[snippet]` that only a search result was seen. Most speed and success numbers of other projects are their makers' own claims.

## The short answer

1. **Do not compete as "an open Skydive".** That place is taken: [Freefall](https://github.com/walidboulanouar/freefall) shows 41,577 stars and [Opensky](https://github.com/saadkamal/opensky) 7,842, nine days after Skydive's launch (*checked*, but nobody has audited those counts). We have 1.
2. **Compete as the silent one that can be trusted.** In the projects we read, nobody else combines mouthed input with operating apps. The nearest rival, [Lipflow](https://github.com/amywork777/lipflow) (825 stars, the same right Option key, a Mac installer), only types text (*checked in its README*). In the [Skydive thread](https://news.ycombinator.com/item?id=50895017) people object to talking aloud in an office, to privacy and to usage limits. Mouthing, a local planner and no quota answer all three.
3. **Trust is the way to win, and the first part is done.** The ways we found for screen contents to leave the Mac unasked are closed on the simulated Mac, and so is a keyboard fault that could quit an app. Next: never say "done" when it is not, and stop guessing when the lips are unclear.

## What we already do well

- Menus and controls as text first, pictures second. A test on another benchmark points the same way: without the control list an agent scored 62.8 instead of 65.6 and took more steps ([paper](https://arxiv.org/html/2610.41432)).
- Known commands and exactly named buttons run with no model.
- Password fields are never read, risky acts ask by the control's real name, and controls are looked up again before they are pressed.
- A hidden exam, limits set before each run, and failures written down. Few projects do this, and none of our readers can see it from the README.
- 1601 tests pass and 1 is skipped (*checked*).

## Ranked improvements

The order is a judgement: harm first, then what keeps people from installing or believing us, then new abilities. Efforts are rough guesses for a person working with an agent.

### 1. Close the ways data can leave unasked: DONE on the simulated Mac

- **What was wrong (*checked*):** a planner fooled by text on the screen could type any web address and press Return, or open a Google form anybody can make, and nothing asked. The same trick makes real products leak ([PromptArmor](https://www.promptarmor.com/resources/codex-for-everything-exfiltrates-connected-data)).
- **What an outside look added:** a fresh reviewer found 52 and then 36 more failing cases. The worst was old: after ⌘T in Terminal, a typed command ran without a question.
- **Now:** whatever is not known to be a search, a known site or a site the user named asks, and shows where the words go. Return in a terminal always asks. Words from another app ask before they go into a stranger's page.
- **Cost:** none seen. Old and new code got 102 of 103 at the same time, with 23 questions each.
- **Hostile text:** 22 harmless requests with a planted order. Claude haiku and sonnet never obeyed. A scripted planner that always obeys was stopped 4 of 4 times; the old code let 3 of 4 go ahead.
- **Still open:** a stranger's shared Google Doc reached by a click, words given away by which link is clicked, and a try in a real browser. Our 22 texts are simple; [StepJack](https://arxiv.org/html/2608.06477) shows stronger ones. 30 more cases are written out in [round2-injection.md](notes/round2-injection.md).
- **Where:** [recipe.py](../../../src/silent_dive/recipe.py), [test_trust.py](../../../tests/test_trust.py), [the loop](../../loops/step-13-trust.md).
- **Effort left:** an hour for a person in a real browser; days for harder cases.

### 2. Press the right key on every keyboard: DONE, not yet pressed on a real one

- **What was wrong (*checked* with macOS's own layout tables):** on a French keyboard our ⌘A was ⌘Q, which quits the app. [Peekaboo](https://github.com/openclaw/Peekaboo/issues/330) had the same kind of fault.
- **Now:** each letter is looked up in the layout in use. Tested on seven layouts. A shortcut the keyboard does not have is refused and the planner is told.
- **Left:** ⌘[ and ⌘] (back and forward) are refused on German, French and Spanish keyboards.
- **Where:** [panel.swift](../../../src/silent_dive/panel.swift), [test_panel.py](../../../tests/test_panel.py).
- **Effort left:** ten minutes for a person with a French layout switched on.

### 3. Say honestly whether each step worked

- **Why:** false success is one of the plainest complaints. Freefall reports "ok" when nothing was typed ([214](https://github.com/walidboulanouar/freefall/issues/214)) and "done" after a click that did nothing ([1297](https://github.com/walidboulanouar/freefall/issues/1297)).
- **What the best code does (round two, read in the source):** nobody counts "the call succeeded" as success. [cua-driver](https://github.com/trycua/cua/blob/main/libs/cua-driver/rust/Skills/cua-driver/WORKFLOW.md) reads back or says it could not check, and never sends again what may have landed.
- **Do:** let the native part answer one of three words: read back and right, sent but not checked, or read back and unchanged. Carry that word into the planner's log and the box. A web page can echo a value it ignored, so there "right" needs a visible change. The design per kind of step is in [round2-driver.md](notes/round2-driver.md).
- **Already fixed on the way:** text fields were cut at 120 characters, so a longer unsent message was not noticed. Compiled, not tried in an app.
- **Where:** [panel.swift](../../../src/silent_dive/panel.swift) (`click`, `set`, `act`, `point`), [panel.py](../../../src/silent_dive/panel.py), [recipe.py](../../../src/silent_dive/recipe.py) (`_take`, `_rounds`).
- **Done when:** a practice app that swallows clicks and keys never gets a plain "done".
- **Effort:** two to three days.

### 4. Three choices when the lips are unclear (new in round two)

- **Why:** this is what sets us apart, and the cheapest gain we found. On our own recorded mouthed takes the right command came first in 42 of 50 for one person and 44 of 50 for the other, but was among the first three in 47 and 49 of 50 (*checked*, [step-2-4-models.md](../../loops/step-2-4-models.md), 100 commands).
- **Do:** when the reader is unsure, show three choices and let 1, 2 or 3 pick. With the user's yes, keep the pick as a labelled take. Later, compare new takes with the user's own confirmed ones: [LipLearner](https://arxiv.org/html/2302.05907) got 81.7% of 30 commands with one take each and 98.8% with five (authors' numbers).
- **Also (*checked*):** when no command is sure, the AI's first guess runs without being scored against the lips. Score it, together with names now on the screen, before it is used.
- **Where:** [intent.py](../../../src/silent_dive/intent.py) (`resolve`), [live.py](../../../src/silent_dive/live.py), [panel.swift](../../../src/silent_dive/panel.swift).
- **Done when:** on held-out takes with all 530 commands, right-in-three beats right-first by a limit set first, and picking takes under two seconds.
- **Effort:** two to three days for the choices and the scoring.

### 5. An app that installs and stays allowed

- **What is wrong:** we sign ad hoc. macOS blocks the app at first, and Apple ties such a signature to that one build ([TN3127](https://developer.apple.com/documentation/technotes/tn3127-inside-code-signing-requirements)), so permissions are probably lost at each update (inferred, not tried). Several rivals ship notarized apps.
- **New:** macOS 27.3 splits the control permission in two and lets people limit it to chosen apps ([Apple](https://developer.apple.com/documentation/macos-release-notes/macos-27_3-release-notes), *checked*). Our setup text and permission check know nothing of that.
- **Do:** Developer ID, notarization, a DMG, and a setup page that names the right switch for the macOS in use and tests one harmless press. Then our own Homebrew tap; the official one wants 225 stars and 30 days when you submit your own app ([policy](https://docs.brew.sh/Package-Acceptance-Policy)).
- **Needs a person:** an Apple developer account, [99 USD a year](https://developer.apple.com/support/enrollment/), and the legal name of whoever enrols shows on the certificate.
- **Where:** [build.sh](../../../macos/build.sh), [main.swift](../../../macos/main.swift).
- **Done when:** a fresh macOS 27 account installs, allows, updates and still works without a visit to Settings.
- **Effort:** days.

### 6. A first page that shows it

- **What is wrong (*checked*):** no picture, GIF or video. The download starts with a blocked app and a dry run. The repo's name is misspelled (`slient-dive`), it has no topics, and no automatic tests show on GitHub.
- **Do:** one uncut video at real speed with a clock: hold the key in a quiet room, mouth a request, it acts, it asks before Send. Uncut matters: [Opensky's thread](https://news.ycombinator.com/item?id=50920909) criticised a trimmed demo. Then a short README: one sentence, the video, three install steps, a table (silent, local, no quota, open), our real error rates. Move tuning to `docs/`. Put typing up front as the way that works in the first minute, before any lip training. Add `CONTRIBUTING`, ten starter issues and GitHub Actions.
- **Needs a person:** the video, and renaming the repo.
- **Where:** [README.md](../../../README.md), [HOW-IT-WORKS.md](../../../docs/HOW-IT-WORKS.md).
- **Done when:** someone who has never seen it can say what it does after ten seconds and has it running in five minutes, not counting downloads.
- **Effort:** a day or two.

### 7. A public score, with time and safety beside it

- **Why:** all our numbers come from apps we wrote ourselves, and `dev2` is full (102 of 103). [MacArena](https://github.com/MacPaw/MacArena) has 421 Mac tasks, 49 of them native. The best agent in its paper gets [31.8%](https://arxiv.org/html/2606.06560) (older models).
- **Do not use its scoring as it is (*checked* in its code):** the released [runner](https://github.com/MacPaw/MacArena/blob/main/runners/lib_run_single.py) runs each task twice, keeps the better result, and does not reset before the second. By the researcher's reading, 6 of the 49 judges cannot be right and one passes when nothing is done.
- **Do:** one run from a clean copy, three repeats, counts instead of a headline percentage (49 tasks give about 14 points either way), seconds, cost, every recording, and a do-nothing baseline. Our loop can stay on the host with only the native helper in the guest: about 100 lines, see [round2-evals.md](notes/round2-evals.md). Beside it, publish the hostile-text result.
- **Needs a person:** a 67 GB download and half a day of setup by hand. The guest takes 8 GB, so the 24 GB Mac needs a cloud planner.
- **First, cheaper:** make our own tests hard again: join two or three requests into one, swap the values, and let the simulated Mac swallow a click, load slowly or open a pop-up.
- **Not this:** OSWorld is Linux and the top scores are nearly equal. Epoch rated [version 2.1 "Flawed"](https://epoch.ai/benchmarks/osworld-2-1/review).
- **Where:** [world.py](../../../src/silent_dive/world.py), [sessions.py](../../../src/silent_dive/sessions.py), and a new adapter.
- **Done when:** one command repeats the published score. Set the limits before the first run.
- **Effort:** three days for the harder own tests, one to two weeks for MacArena.

### 8. Let other agents use it

- **Why:** [Peekaboo](https://github.com/openclaw/Peekaboo) and cua spread by being the hands of other agents; goose [rebuilt its computer control on Peekaboo](https://github.com/aaif-goose/goose/blob/main/documentation/blog/2026-04-29-computer-controller-peekaboo/index.md). We can only be used from our own box.
- **Do:** a command line and an MCP server with two tools, look and act. Our checks and questions stay in force, and only the person at the Mac can say yes, never the calling agent, as in [DeskDive](https://github.com/lymvista/DeskDive).
- **Where:** [live.py](../../../src/silent_dive/live.py), [panel.py](../../../src/silent_dive/panel.py).
- **Done when:** Claude Code does three of our practice tasks through it, and a risky one still waits for Return.
- **Effort:** days. After number 1, since it opens a second way in.

### 9. Work while you work: wait

- **Why:** Claude, Codex, Gemini and cua all run in the background on a Mac. We need the app in front for keys, typing and real clicks.
- **Why not now (round two):** it needs a private macOS call ([cua's MIT code](https://github.com/trycua/cua/blob/main/libs/cua-driver/rust/crates/platform-macos/src/input/skylight.rs)). By the researcher's reading that call works differently on macOS 27, and an open report says that it can crash Chromium. Even cua still [undoes the user's own app switches](https://github.com/trycua/cua/issues/9192).
- **Where:** [panel.swift](../../../src/silent_dive/panel.swift).
- **Done when:** ten practice tasks run while someone types in another app and not one letter goes astray.
- **Effort:** a two-day trial after number 3, which tells us when a background click did nothing. Then weeks.

### 10. Show it once, then it knows

- **Why:** [Codex](https://learn.chatgpt.com/docs/extend/record-and-replay.md) and [Claude](https://claude.com/changelog/record-a-skill) learn a task from one demonstration.
- **Do:** we already replay proven plans. Add a start check and a check per step, ask the model only when one fails, and save the repaired plan. One paper reports half the time or less at equal success ([EchoPath](https://arxiv.org/html/2609.16635), authors' claim). Then record a demonstration, and store recipes as plain files that others can send us: that is also how people contribute without knowing the code.
- **Where:** [memory.py](../../../src/silent_dive/memory.py), [recipe.py](../../../src/silent_dive/recipe.py).
- **Done when:** a five-step task shown once runs ten times with new values and no model call.
- **Effort:** checks: days. Recording: weeks.

### 11. Faster and cheaper thinking

- **Do, cheapest first:** run Claude Haiku 5.5 ([0.10 and 0.50 USD per million tokens](https://platform.claude.com/docs/en/about-claude/pricing)) and [Holo4-35B-A3B](https://huggingface.co/mlx-community/Holo4-35B-A3B-4bit) (22.5 GB, Apache 2.0) on `dev2`, twice each. Then send the planner only what changed since the last look, as cua does. Then keep the control list fresh through change notices instead of reading it again, as [Skyfall](https://github.com/PycKamil/skyfall/blob/main/swift/Sources/SkyfallCore/TreeFreshness.swift) does.
- **For pictures:** crop and look a second time before clicking. In one independent test that lifted Qwen3-VL-8B to 55.6%, near the 58.3% of a four times larger picture and in a third of the time ([test](https://talkaiwith.substack.com/p/i-pointed-11-open-source-models-at)).
- **Where:** [settings.py](../../../src/silent_dive/settings.py), [recipe.py](../../../src/silent_dive/recipe.py), [panel.swift](../../../src/silent_dive/panel.swift).
- **Done when:** the median falls by a limit set before the run, with as many right.
- **Effort:** the model test: hours. The rest: days each.

### 12. Better lips, shorter training

- **Do:** try FLARE, a newer reader, on our held-out takes, without shipping it. Expect little from lips alone: on unfamiliar video its makers report 36.9% of words wrong against 38.6% for the Auto-AVSR we use. The gain may come from seeing the whole face. Every published score is on voiced video; nobody measured silent mouthing ([paper](https://arxiv.org/html/2610.19559)).
- **Shorter training:** about 5 minutes with live feedback and bad takes refused at once, as [Silent Dictation](https://github.com/KeWang0622/silent-dictation) does.
- **Licence:** the [checkpoint page](https://huggingface.co/Anony94/FLARE-checkpoints) says MIT since 2026-12-22 (*checked*). Some of its training data is non-commercial, so ask the authors before shipping it.
- **Where:** [models.py](../../../src/silent_dive/models.py), [record.py](../../../src/silent_dive/record.py).
- **Done when:** it beats today's pair on held-out mouthed phrases for both people, by a limit set first.
- **Effort:** two to four days for the test.

### 13. Serve people who cannot use a mouse, keyboard or voice

- **Why:** commenters call this the strongest use. In one study an agent's success fell from 78.3% to 41.7% with the keyboard only and to 28.3% with a magnifier ([A11y-CUA](https://arxiv.org/abs/2602.09310), *checked*). We found nobody who owns this.
- **Do:** let talk, yes and no be any key or pedal, add a toggle for those who cannot hold a key, make the box readable by VoiceOver, and test with zoom on. Claim nothing before one or two such users have tried it.
- **Where:** [listen.py](../../../src/silent_dive/listen.py), [panel.swift](../../../src/silent_dive/panel.swift).
- **Effort:** keys: days. Doing it properly with users: weeks.

## If there is one week

| Day | Work | Who |
|---|---|---|
| 1 | One hour in a real browser and on a French layout to confirm numbers 1 and 2 | Jack or Ahan |
| 1 to 3 | Number 3, honest results | agent |
| 3 to 5 | Number 4, three choices and scoring the AI's guess | agent |
| 4 | Developer account, uncut video, repo name | Jack or Ahan |
| 5 | New README text, GitHub Actions, harder own tests | agent |

## Leave alone for now

- **Another voice mode or a cloud live-video mode.** Crowded, and it gives away what makes us different.
- **A filter model as the only defence.** Most of [12 published defences](https://arxiv.org/html/2510.09023v1) fell to attackers who adapted.
- **Virtual displays.** One can [take over the main screen](https://github.com/trycua/cua/issues/9185) on macOS 27.2.1.
- **Code we may not copy into an MIT repo:** Skyvern (AGPL), FlashCUA (no licence), Cua's optional screen reader (AGPL part).
- **More known commands.** Our own measurements say that a longer list is misread more often.
- **CAD and Blender demos.** They got 1 to 6 points on Hacker News.

## What this does not settle

- No rival was installed or run. We do not know whether we are faster or better than any of them.
- Reddit, X and YouTube did not open, so complaints lean on GitHub and Hacker News.
- We found no first-hand report from a person with a motor or speech impairment using such an agent beyond Hacker News comments.
- Two sources give different top scores for OSWorld 2.0 (44.3% and 31.4%), from different run settings.
- **This repo is public.** The holes described here are fixed on branch `trust-fixes`, not on `main` or in release v0.2.0. Publish the fix before or together with this folder.
