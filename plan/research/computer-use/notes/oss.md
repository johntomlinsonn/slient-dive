# Open-source computer-use agents and frameworks (read 2026-12-23)

Summary for us:
1. Since Skydive (2026-12-14) there are dozens of open clones; several already ship a notarized or signed Mac app, MCP, voice and confirmations. A clone with silent input alone will not stand out without those basics.
2. The strongest reusable engine is trycua's cua-driver (MIT, Rust): background clicks, snapshot diffs, batched steps with checks, typed "did it work" results. Peekaboo (MIT, Swift) is the closest in our language.
3. The biggest gaps against the best: no MCP/CLI surface, no notarized build, no public benchmark, no per-action outcome check, no AX change notifications.
4. MacArena (MacPaw) and MacAgentBench are public macOS benchmarks with scripted checkers; both run in VMs.
5. Star counts in this wave are a weak signal of use; read the code and the release downloads instead.

## Who leads (stars and last push from the GitHub API, 2026-12-23)
- F1 [read] trycua/cua: 36,926 stars, pushed 2026-12-23, MIT for Cua Driver (Rust); Cua Spaces app is FSL-1.1-MIT and in maintenance mode. The most active engine-level project. https://github.com/trycua/cua
- F2 [read] browser-use 124k stars (MIT), Stagehand 26k (MIT), Skyvern 24k (AGPL-3.0): all active this week, all browser-only. Skyvern's licence rules out copying its code into our MIT app. https://github.com/Skyvern-AI/skyvern
- F3 [read] Archived or stalled: bytedance/UI-TARS-desktop (39.6k stars) is flagged archived, last push 2026-10-09; browser-use/macOS-use is archived, last push 2025-03-05; terminator's last release is 2026-04-05. Do not build on them. https://github.com/bytedance/UI-TARS-desktop
- F4 [read] walidboulanouar/freefall: created 2026-12-15, 41,576 stars, 6,949 forks, 156 watchers, 2,466 open issues and PRs; release 0.3.0 assets show 324,912 downloads, 0.3.1 (12-23) 741. The star-to-watcher ratio is unusual; I could not test whether the numbers are organic. https://github.com/walidboulanouar/freefall
- F5 [read] Other post-launch clones by stars: saadkamal/opensky 7,841 (MIT), lymvista/DeskDive 5,840 (MIT/Apache, Rust), PycKamil/skyfall 1,824 (MIT, Swift). Anil-matcha/open-skydive (4,784) is a repo created in 2023 whose current project is new, so its stars may predate it. https://github.com/saadkamal/opensky

## How the strongest engine works (trycua cua-driver)
- F6 [read] Sees: each window read returns the accessibility tree and a screenshot together; reads cap at 250 nodes, take a `query` filter, and `since:"latest"` returns only added, changed and removed rows. We send the full list each time: a diff and a query would cut planner tokens and time. https://github.com/trycua/cua/blob/main/libs/cua-driver/rust/Skills/cua-driver/WORKFLOW.md
- F7 [read] Acts: background pixel clicks go through private SkyLight `SLEventPostToPid` after a focus-without-raise event, so no pointer move and no window raise. We borrow the pointer; this removes that. Private API, so it can break on a macOS update. https://github.com/trycua/cua/blob/main/libs/cua-driver/rust/Skills/cua-driver/MACOS.md
- F8 [read] Its skylight.rs explains why: public `CGEventPostToPid` is not accepted as live input by Chromium and Catalyst apps, and keyboard events to Chromium need an authentication message on macOS 14+. Symbols are loaded with dlopen and fall back to the public call. MIT, portable to Swift. https://github.com/trycua/cua/blob/main/libs/cua-driver/rust/crates/platform-macos/src/input/skylight.rs
- F9 [read] Checks: every action reports `effect` (confirmed, unverifiable, suspected_noop), a `verify_state` call tests bounded predicates (satisfied, unsatisfied, unknown), and errors carry a hint for the next route. Delivery is never treated as success. https://github.com/trycua/cua/blob/main/libs/cua-driver/rust/Skills/cua-driver/WORKFLOW.md
- F10 [read] Batches: `run_steps` runs many actions in one call, each may carry `wait_for` and `expect`; it stops at the first failure and retries a stale element once by the same role and label. This is the safe form of "many steps per reply" that was wrong for us without a look between steps. https://github.com/trycua/cua/blob/main/libs/cua-driver/rust/Skills/cua-driver/WORKFLOW.md
- F11 [read] Recovers: the tree is known to lie on canvas editors (Monaco, xterm, Figma) and Electron/Catalyst text fields; the driver refuses to trust an Electron text echo and switches to pixel addressing. A ready list of traps to test against. https://github.com/trycua/cua/blob/main/libs/cua-driver/rust/Skills/cua-driver/MACOS.md
- F12 [read] Chromium/Electron trees are off until `AXManualAccessibility` is set, take time to build, and repeated requests restart Chrome's 2 s timer. We set the attribute already; check our backoff covers the 2 s. https://github.com/trycua/cua/blob/main/libs/cua-driver/rust/crates/platform-macos/src/ax/enablement.rs
- F13 [read] An off-by-default "fast path" records element fingerprints and a window image at read time and rechecks them against live state at act time. Same idea as our `_still`, plus pixels. https://github.com/trycua/cua/blob/main/libs/cua-driver/rust/crates/platform-macos/src/fast_path_guard.rs
- F14 [read] cua-driver-bench compares tool layers with agent, model and prompts fixed: ten tasks with checkers, pre-registered method, measures focus and pointer theft. No results published yet (claim of method only). MIT. https://github.com/trycua/cua/blob/main/libs/cua-driver-bench/README.md

## macOS tools and agents worth reading
- F15 [read] openclaw/Peekaboo (5,662 stars, MIT, Swift, v4.11.1 on 2026-12-23): CLI, MCP and signed app; `see` returns numbered elements, snapshots are opaque receipts, background delivery refuses rather than silently falling back, and it stops instead of replaying when an input may already have landed. Copy that last rule. https://github.com/openclaw/Peekaboo/blob/main/docs/automation.md
- F16 [read] Peekaboo adoption by being a tool: goose rebuilt its Computer Controller on it (goose 1.26, 2026-04), and OpenClaw uses it as the default Mac driver with cua as the other choice. https://github.com/aaif-goose/goose/blob/main/documentation/blog/2026-04-29-computer-controller-peekaboo/index.md
- F17 [read] OpenClaw screenshots carry a `frameId` that pixel coordinates must quote, a display change blocks the action, and "A failed CUA action is never retried" through the other driver. https://github.com/openclaw/openclaw/blob/main/docs/nodes/computer-use.md
- F18 [read] Skyfall (MIT, Swift, alpha, macOS 27): all local, a fine-tuned Gemma 4 E2B (~3.2 GB) on the Neural Engine; a cascade of no-model rules, one router call that scores eight routes, then a route-specific decision. An unsure or missing tree match asks or declines. A small fine-tune on our own prompts is the comparable step for us. https://github.com/PycKamil/skyfall
- F19 [read] Skyfall keeps the AX tree cached and invalidated by `AXObserver` notifications instead of walking it per request. We have no AXObserver; our reads cost 0.1 to 0.6 s. https://github.com/PycKamil/skyfall/blob/main/swift/Sources/SkyfallCore/TreeFreshness.swift
- F20 [read] Skyfall also starts planning at the speech pause and shows the plan only if final text matches; its own bench reports speech-end to preview falling from 2,393 to 337 ms (vendor number, synthetic voices). For lips: plan on the first reading while the second model finishes. https://github.com/PycKamil/skyfall
- F21 [read] Skyfall reads closed menus through AX and presses an exactly named command with no model and no screen look; long history or bookmark menus are skipped. We already read menus; the exact-name shortcut is the comparison. https://github.com/PycKamil/skyfall/blob/main/swift/Sources/SkyfallCore/ClosedMenus.swift
- F22 [read] Opensky (MIT, 0.9.12 on 2026-12-23): signed and notarized Mac app with auto-update, local-first pointing, spoken or clicked Allow (pay and delete need a click or key), `show numbers`, saved workflows with `{{variables}}`, `wait for` and `expect selected` steps. https://github.com/saadkamal/opensky/blob/main/docs/commands.md
- F23 [read] Opensky publishes its timing method and raw logs: 266 ms median voice to page scroll (local command, no model), 3.47 s median to first action with a hosted model (own numbers). We should publish ours the same way. https://github.com/saadkamal/opensky/blob/main/docs/latency.md
- F24 [read] DeskDive (Rust, ~10 MB, MIT or Apache-2.0): five swappable model roles (Speech, Brain, Decide, Motor, Verify), 6 MCP tools, `npx skills add` install, excludes its own HUD from screenshots, and MCP callers cannot approve its confirm card. The last rule is needed if we add MCP. https://github.com/lymvista/DeskDive
- F25 [read] Mars-CRM OpenSkydive (MIT, signed and notarized): only two MCP tools, `observe` and `act`; one `act` carries a whole plan and the machine checks each step by AX text, frame hashes or a small local vision model; claims several agents with their own cursors in one app. https://github.com/Mars-CRM-Agent/OpenSkydive
- F26 [read] TipTour (MIT, notarized, Apple silicon) builds on cua-driver 0.76.3 and runs a bundled Core ML YOLO detector plus Apple OCR while the user talks, then sends only labels and positions. A way to cover apps with empty trees without sending pictures. https://github.com/milind-soni/tiptour-macos
- F27 [read] farzaa/clicky (8,197 stars, MIT, Swift) is the upstream TipTour forked from; it needs a Cloudflare worker proxy for its keys and last moved 2026-10-28. Little left to take. https://github.com/farzaa/clicky

## Freefall now (the clone we dropped)
- F28 [read] Since we dropped it: native app, MCP server, plan lines run as they stream, instant commands, per-app notes, ScreenCaptureKit change-only frames, password fields masked, typed text never logged, six timing clocks per action. Still not Developer ID signed. MIT. https://github.com/walidboulanouar/freefall
- F29 [read] Its real-model benchmark: gpt-6-luna and claude-haiku-5.5 each 26/30 on fixture tasks at 3.4 to 3.8 s median (own numbers, 2026-12-15, ten simulated tasks). Not comparable with ours, but same size of test. https://github.com/walidboulanouar/freefall/blob/main/BENCHMARKS.md
- F30 [read] Open bugs show the hard part: background `type` reports ok while nothing is typed (#214, 2026-12-15), and a background click does nothing yet the task ends "done" (#1297, 12-16). Read back every write. https://github.com/walidboulanouar/freefall/issues/214

## Browser and replay projects: speed, caching, checking
- F31 [read] Stagehand caches actions keyed on instruction, page content, URL and options (variable names, not values); a changed page is a cache miss and calls the model again. A key that includes a UI fingerprint would make our plan reuse safer. https://docs.stagehand.dev/v3/best-practices/caching
- F32 [read] browser-use now lets the model write Python in a persistent REPL, offers an `ultrafast` mode on tree ids, judges each finished run with one extra model call, and passes secrets the model never sees. https://github.com/browser-use/browser-use
- F33 [read] browser-harness (19.6k stars, MIT): the agent writes missing helpers into a local workspace and reuses them, with per-site skills. Self-made per-app skills are the pattern to borrow. https://github.com/browser-use/browser-harness
- F34 [read] OpenAdapt (MIT) compiles a recorded run into a deterministic replay, checks identity before a click, reads back after each write, logs writes ahead so a crash does not repeat a send, and can serve compiled workflows as zero-token MCP tools. https://github.com/OpenAdaptAI/OpenAdapt
- F35 [read] FlashCUA (2026-12-18, no licence file, CUDA only) claims ~100 ms screen-to-action and 219 ms per aim target against Skydive's 504 ms with draft-and-check decoding on a B300 GPU (authors' claim). Ideas only; no code we may copy. https://github.com/Pranjal2041/FlashCUA

## Research agents, models, benchmarks
- F36 [read] Agent S (Apache-2.0): notarized desktop app with approvals and local Ollama (v0.3.3, 2026-11-24). Agent S4 (10-20) lets a builder evolve a Python tool library from task traces: 21.3% binary on OSWorld V2 with Qwen3.8-27B, 3.8 times fixed tools (authors' numbers). Same model family as ours, so better tools may matter more than a bigger model. https://github.com/simular-ai/Agent-S/blob/main/agent_s4/README.md
- F37 [read] microsoft/fara (MIT): 4B, 9B and 27B screenshot-only browser models, plus verifiers for correctness, redundant actions and unapproved irreversible actions, with a human-labelled set to test judges. Use that set to test our "is it done" judge. https://github.com/microsoft/fara
- F38 [read] OmniParser V2 (screen parsing) has MIT detector and caption weights after a 2026-07 retrain; the repo itself is CC-BY-4.0 and its last release is 2025-09. An option for empty-tree apps; heavier than OCR. https://github.com/microsoft/OmniParser
- F39 [read] microsoft/UFO (MIT) is Windows-first; UFO3 adds a task graph edited while running across devices. Nothing macOS to take. https://github.com/microsoft/UFO
- F40 [read] MacArena (MacPaw): 421 human-checked macOS tasks, scripted checkers, UTM VMs on Apple silicon, accessibility tree optional; top baseline OpenAI CUA 31.83% overall, no agent above 37% on the new macOS tasks. Repo licence is not a standard one (NOASSERTION). The best target for a public score. https://research.macpaw.com/projects/macarena
- F41 [read] MacAgentBench (MIT): 676 tasks in 25 apps, rule-based checkers, macOS VM in Docker (about 50 GB); top entry OpenClaw with Claude Opus 4.6 at 73.7% Pass@1 (their leaderboard, undated). Harness matters: same model scores 39.2% with the baseline. https://github.com/JetAstra/MacAgentBench
- F42 [snippet] macOSWorld is the older macOS-only benchmark; leading proprietary agents were reported above 30%, open small models far lower. https://arxiv.org/html/2506.04135v4

## What we do that they mostly do not, and the reverse
- F43 [read] None of the READMEs read here offers mouthed silent input; Opensky, Freefall, DeskDive and Skyfall all offer voice. Lips stays our clear difference (among the pages read, not a proof for all). https://github.com/PycKamil/skyfall
- F44 [read] OpenInterpreter ships computer use by depending on trycua and agent-browser rather than writing its own, and Freefall, DeskDive, cua, Peekaboo and Mars-CRM all expose MCP. Being callable by Claude Code and Codex is now standard. https://github.com/openinterpreter/openinterpreter

## Code we could take
| Source | Licence | Language | What, size |
|---|---|---|---|
| cua skylight.rs, enablement.rs | MIT | Rust | click without pointer, web trees; skylight.rs ~94 KB, port only the post path |
| cua-driver as a whole | MIT | Rust | bundle or call it as a second driver (TipTour pins 0.76.3) |
| Peekaboo | MIT | Swift | background delivery, menus, dialogs; large, copy single files |
| Skyfall ClosedMenus, TreeFreshness | MIT | Swift | small, closest fit to panel.swift |
| freefall | MIT | Python/Swift | MCP server, change-gated capture, field masking |
| Not to copy | AGPL-3.0 (Skyvern, workflow-use), none (FlashCUA), FSL (Cua Spaces) | | |

## Ideas for us
1. Check every action and say the result: confirmed, unverifiable or no-op from an AX diff and a read-back of typed text; never retry an input that may have landed. F9, F15, F30, F34. Days.
2. Expose a CLI and MCP server with two tools (observe, act with per-step `wait_for`/`expect`), with approvals only answerable in our notch box. F10, F24, F25, F44. Days.
3. Ship a signed, notarized build with auto-update; several clones already do. F22, F25, F26, F36. Days, needs an Apple Developer ID.
4. Publish a score on a subset of MacArena or MacAgentBench, with method and raw logs; start with 30 to 50 tasks. F40, F41, F23. One to two weeks.
5. Send the planner a tree diff and filtered rows, and cache the tree with AXObserver. F6, F19. Days.
6. Try SkyLight per-process clicks so the pointer is never borrowed, behind a fallback to today's click. F7, F8. Days; private API risk.
7. Let the planner send several steps only when each carries an `expect` checked locally. F10, F25. Days.
8. Exact menu name runs with no model, and plan reuse keyed on a UI fingerprint. F21, F31. Hours to days.
9. Plan speculatively on the first lip reading; show it only if the final reading agrees. F20. Days.
10. Cover empty-tree apps with on-device OCR (plus a small detector) before sending a picture. F26, F38. Days.

## Gaps
- No clone was built or run; all behaviour is from READMEs, docs and file headers, and all speed and success numbers are the authors' own.
- Whether the star counts of the clones (freefall, opensky, DeskDive) are organic: not checked beyond the counts.
- Source read was selective: cua docs and module headers, Skyfall file headers; not the full click or safety code of any project. F7 was not reproduced on a Mac.
- MacArena and MacAgentBench: not checked whether results from 2026-12 exist, how long a run takes, or whether a single 24 GB Mac can hold the VM and our local model at once. MacArena's exact licence terms were not read.
- OSWorld and Skydive-clone user complaints, startups and demos are left to other researchers.
- No public benchmark that compares the post-2026-12-14 clones with each other was found (Opensky cites a tokenstrom.com comparison that I did not open).
