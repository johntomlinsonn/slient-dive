# What users complain about in computer-use agents (to 2026-12-23)

- Themes are ranked by judgement (reaction counts, sources seen, harm): cost, macOS set-up, false 'done', lost clicks lead.
- We are most exposed on: ad-hoc signing (grants lost on update), US-only key codes, untested displays and Spaces.
- Silent input and a local planner answer two real objections (talking aloud, privacy); accuracy is the doubt.
- Agent success drops sharply for keyboard-only, magnifier and blind users (two 2026 studies); nobody owns this.
- Counts are distinct sources cited here, not a census. Reddit and Lobsters did not open.

## 1. Cost and usage limits burn fast

Sources seen and cited: 2. Exposure: LOW with the local planner or no-model commands; MEDIUM on Claude Code, Codex or OpenRouter (the user's own quota).

- F1 [read] Claude Code's most-commented issue seen: usage limits hit at once on Max, 1504 comments, 729 reactions, open since 2026-01-03 (all Claude Code use, not computer use alone). A planner on the user's subscription inherits this; show cost per task. https://github.com/anthropics/claude-code/issues/16157
- F2 [snippet] Codex 'Burning tokens very fast': 630 comments, 307 reactions (2026-03, closed); not specific to computer use. Same risk on the Codex planner. https://github.com/openai/codex/issues/14593

## 2. Breaks on macOS set-up: permissions, updates, install

Sources seen and cited: 4. Exposure: HIGH. macos/build.sh signs ad hoc (codesign --sign -) and there is no notarized build, so grants are likely to be lost on every update (inference from the script, not tested).

- F3 [read] cua #7461 (2026-11): an in-place app update left a wedged daemon and an invalid TCC grant; the set-up wizard stuck at step 1. Sign with a stable identity, restart helpers on update, detect stale grants. https://github.com/trycua/cua/issues/7461
- F4 [read] OpenClaw #7227 (2026-02): Accessibility was granted to the node binary, so every npm package got GUI control. Grant only to our signed app, never to python or uv; check what System Settings lists. https://github.com/openclaw/openclaw/issues/7227
- F5 [read] Claude Code #118956 (2026-12-20): Mac users must re-approve computer use every time, which blocks long or unattended work. Offer a per-app always-allow. https://github.com/anthropics/claude-code/issues/118956
- F6 [snippet] Freefall: local voice model download failed with 404 on a pinned Hugging Face revision (#2156, #1720; 3 reactions each, 2026-12). Mirror or check our weight downloads; our setup also depends on Google Drive weights. https://github.com/walidboulanouar/freefall/issues/2156

## 3. Says it is done, or ok, when nothing happened

Sources seen and cited: 4. Exposure: MEDIUM. We have checks and 'but I see no change', but our own facts note Accessibility presses and Chrome slider sets that report success and do nothing.

- F7 [read] Freefall #214 (2026-12-15, 15 comments): background typing shows a green check while no text arrived. Read the field back after typing. https://github.com/walidboulanouar/freefall/issues/214
- F8 [read] Freefall #1297 (2026-12-16): a sidebar click did nothing, was logged done, and the task ended done. Require a visible state change before 'done'. https://github.com/walidboulanouar/freefall/issues/1297
- F9 [read] cua #4723 (2026-10, fixed): results marked unverifiable still began with a check mark that text models read as success. Planner feedback must say 'sent, not verified'. https://github.com/trycua/cua/issues/4723
- F10 [read] OpenAI forum (2026-10-01): a Dot user was told a task was running; it later admitted none was. Box status must come from real state, not model text. https://community.openai.com/t/dot-repeatedly-reports-progress-but-fails-to-complete-tasks-or-clearly-disclose-that-work-has-stopped/1402528

## 4. Wrong or silently lost clicks and keys

Sources seen and cited: 5. Exposure: HIGH for Chromium/Electron pixel clicks and picture-only apps; lower for Accessibility presses.

- F11 [read] cua #5484 (2026-10, fixed): a pixel click on Electron/Chromium became an AXPress that returned success and did nothing. We already click for real in web pages; test Electron apps the same way. https://github.com/trycua/cua/issues/5484
- F12 [read] cua #7292 (2026-11, open): writing an ID into CGEvent field 58 (timestamp) crashed Chromium renderers on navigation. Audit our CGEvent fields. https://github.com/trycua/cua/issues/7292
- F13 [read] UI-TARS-desktop #591 (open since 2025-05, 20 comments): model clicks at wrong coordinates every time. Prefer named controls over model coordinates. https://github.com/bytedance/UI-TARS-desktop/issues/591
- F14 [read] OpenAI forum (2026-12-19): Skydive acted mid-sentence and clicked Update, which had replaced the Status button. Re-read the control just before pressing (we do). https://community.openai.com/t/skydive-feels-magical-but-it-still-has-problems/1442215
- F15 [read] Claude Code #110654 (2026-11, open): every full-screen click refused because a transparent Apple system window covered the screen. Test with overlay apps and our own overlay present. https://github.com/anthropics/claude-code/issues/110654

## 5. Privacy and trust in what it can see and send

Sources seen and cited: 3. Exposure: LOW to MEDIUM. Camera only while the key is held and a local planner exists; a cloud planner gets window text or pictures.

- F16 [read] HN (2026-12-14): with online models it is privacy, with local models competence; neither felt trustworthy. Publish local-planner success numbers to answer the second half. https://news.ycombinator.com/item?id=50896435
- F17 [read] HN (2026-12-16): a voice-command accessibility user will not use it without local inference. Local is what makes the accessibility audience accept it. https://news.ycombinator.com/item?id=50921621
- F18 [read] Codex #24433 (2026-05, open, 16 reactions): a background suggestions feature read Gmail with computer use, with no visible request. Never act or look without a key press; log each look. https://github.com/openai/codex/issues/24433

## 6. Dangerous actions: deletes, mass sends, proactive acts

Sources seen and cited: 3. Exposure: MEDIUM. We ask before send, delete, pay and quit; our own review found three unasked paths that sessions had not shown.

- F19 [read] OpenClaw #834 (2026-01): after a restart it messaged about 20 WhatsApp contacts on its own. No action on start-up; rate-limit sends. https://github.com/openclaw/openclaw/issues/834
- F20 [read] Codex #59060 (title, closed 2026-11): told to reboot a server it destroyed systemd and containers; 3493 reactions, 440 comments (shell agent, user's claim). Destructive action draws the biggest reaction seen; keep shell out. https://github.com/openai/codex/issues/59060
- F21 [snippet] Google's own warning, as reported by AppleInsider (2026-11-19, page returned 403): content in one app may redirect Gemini into another. Prompt injection: treat screen text as data and confirm cross-app sends. https://appleinsider.com/articles/26/11/19/gemini-can-now-control-mac-apps-but-you-still-shouldnt-let-it

## 7. Takes the mouse, keyboard or focus

Sources seen and cited: 4. Exposure: LOW for presses; MEDIUM for real clicks, drags and typing posted to the front app.

- F22 [read] cua #4277 (2026-09, open): a 'background' click took focus for about 250 ms and the user's keystrokes were lost. Measure whether our presses ever change the front app. https://github.com/trycua/cua/issues/4277
- F23 [read] Codex #36868 (2026-08, open, 12 reactions): during computer use every physical key press arrived twice system-wide. Any event tap must be tested while the user types. https://github.com/openai/codex/issues/36868
- F24 [read] Claude Code #39558 (2026-03, 19 reactions, fixed): the Chrome extension stole focus and keyboard input during parallel tasks. Stop typing if the front app changes. https://github.com/anthropics/claude-code/issues/39558
- F25 [read] Claude Code #87115 (2026-08): request to drive one app without taking pointer, focus and hiding other apps. We mostly do this; say so up front. https://github.com/anthropics/claude-code/issues/87115

## 8. Slowness

Sources seen and cited: 1. Exposure: LOW to MEDIUM. About 1.7 s median is a simulated number; picture fallback and long tasks are the weak part.

- F26 [read] HN (2026-12-14): earlier computer use was too slow in many cases, except form filling. Speed is what turns a demo into use. https://news.ycombinator.com/item?id=50895555

## 9. Unsupported apps, several displays, Spaces

Sources seen and cited: 4. Exposure: HIGH (untested). The box uses the notched screen and y-flips against the main display; apps on another Space may list no windows.

- F27 [read] cua #8899 (2026-11, fixed): on two displays a file dialog field got no typed text, focus went to the other screen. Add a two-display test. https://github.com/trycua/cua/issues/8899
- F28 [read] Codex #40144 (2026-08, open): clicks offset when a display has negative coordinates. Test a display placed below or left of the main one. https://github.com/openai/codex/issues/40144
- F29 [read] cua #3458 (2026-08, open): with all windows on another Space, an app exposes zero accessibility windows. Say 'that window is on another desktop' instead of failing. https://github.com/trycua/cua/issues/3458
- F30 [read] Codex #40305 (2026-08, open): accessibility reading froze DataGrip; similar reports for Logic Pro and Nsight. Cap tree reads and keep a per-app picture-only list. https://github.com/openai/codex/issues/40305

## 10. Languages and keyboard layouts

Sources seen and cited: 4. Exposure: HIGH. actions.py maps letters to US key codes, so shortcuts likely hit the wrong key on AZERTY or Dvorak; typing text is layout-safe; lip reading and prompts are English.

- F31 [read] Peekaboo #330 (fixed 2026-08): typed characters were wrong on a German layout because US key codes were assumed. Resolve shortcut key codes through the current layout. https://github.com/openclaw/Peekaboo/issues/330
- F32 [read] cua #3139 (2026-08, open): Chrome set-up and consent depend on English accessibility titles. Grep our matching code for English button names (send, delete, pay). https://github.com/trycua/cua/issues/3139
- F33 [read] Freefall #82 (2026-12-15): short French requests were heard as English and no setting forces the language. Say English-only, or let the user set it. https://github.com/walidboulanouar/freefall/issues/82
- F34 [snippet] Gemini computer use on Mac is English only and limited to the US, India, Japan and Korea (late 2026). An open tool without region locks is a draw. https://www.archyde.com/gemini-gets-computer-use-on-mac-but-only-for-us-paid-users-on-apple-silicon/

## 11. Refusals, blocked sites, logins and CAPTCHA

Sources seen and cited: 3. Exposure: LOW. We drive the user's own logged-in browser; refusals come from whichever cloud model plans.

- F35 [read] Claude in Chrome blocked all of amazon.com from 2026-12-05: 416 reactions, 278 comments, open. A server-side block list breaks daily work; we have none. https://github.com/anthropics/claude-code/issues/114233
- F36 [read] Codex #29343 (2026-06, open, 20 reactions, 58 comments): computer use silently refuses certain sites. If the planner refuses, say so in the box. https://github.com/openai/codex/issues/29343
- F37 [read] browser-use's human-in-the-loop request: 18 reactions, 24 comments (2025-01). A clean 'your turn' pause is wanted. https://github.com/browser-use/browser-use/issues/221

## 12. Resource use and crashes

Sources seen and cited: 2. Exposure: MEDIUM. The local planner needs about 16 GB, and an oMLX server can outlive the app (our own note).

- F38 [read] Claude Desktop on macOS grew to 131-140 GB and froze a 48 GB Mac (#94559, 2026-09, open). Watch our helper memory. https://github.com/anthropics/claude-code/issues/94559
- F39 [read] Codex app 26.810 spawned computer-use workers until out of memory, 187 threads of them (#38455, 2026-08, 42 comments). Kill children on quit. https://github.com/openai/codex/issues/38455

## What disabled users say and measured gaps

Sources seen and cited: 5. Exposure: direct. These are our likeliest daily users; no first-hand motor-impaired account of an agent app was found beyond HN.

- F40 [read] A11y-CUA (arXiv, CHI 2026): an agent's success fell from 78.3% to 41.7% keyboard-only and 28.3% with magnifier. Test with Full Keyboard Access, zoom and larger text on. https://arxiv.org/abs/2602.09310
- F41 [read] Blind-user diary study (EMNLP 2026): 8 people, 1,258 commands, best model 52.5% success; grounding, planning and knowing when to stop failed. Speak or expose results to VoiceOver; test it. https://arxiv.org/abs/2609.00524
- F42 [read] HN (2026-12-15): push-to-talk rather than live transcription helped one user, who says talking mostly cured their RSI. Hold-a-key suits this; also offer a toggle or pedal for those who cannot hold. https://news.ycombinator.com/item?id=50905310
- F43 [read] HN (2026-12-15): a parent with hands full maps a 3-pedal USB switch to talk, accept and reject. Let talk, yes and no be bound to any key. https://news.ycombinator.com/item?id=50899277
- F44 [read] HN (2026-12-16): wants accessibility backends with menu and text context, not only screen pixels, plus eye tracking later. Our tree-first design is the thing to show this group. https://news.ycombinator.com/item?id=50921698

## What people say they use it for

Sources seen and cited: 2. No measured data on daily use was found.

- F45 [read] HN (2026-12-14): best uses are old UIs with no API or MCP, and QA of software. Aim demos at apps without APIs. https://news.ycombinator.com/item?id=50902009
- F46 [read] HN (2026-12-15): an open office where everyone talks to a laptop is a stated dislike; several ask for subvocal input. Silent mouthing is the difference to lead with; accuracy is the doubt. https://news.ycombinator.com/item?id=50897094

## Ideas for us

1. Sign with a stable Developer ID, notarize, and detect stale or missing grants with a doctor screen and a self-test click. Why: update resets and silent drops. F3-F6, F11-F15. Days (needs an Apple developer account, a person's purchase).
2. Verify every effect: read the field back, require a change before 'done', say 'sent, not checked' otherwise. F7-F10. Days.
3. Resolve shortcut key codes from the current keyboard layout, and test AZERTY, German, Dvorak. F31-F34. Hours.
4. A real-Mac test list: two displays (one below or left), another Space, an Electron app, DataGrip-like app, overlay windows. F27-F30, F11-F15. Days.
5. Accessibility as the headline: VoiceOver-readable box, rebindable talk/yes/no keys and pedals, hands-free toggle, runs with zoom and Full Keyboard Access. F40-F44. Days to weeks.
6. Show cost and data per request (local, or what went to which cloud), with a one-switch local-only mode. F1-F2, F16-F18. Days.
7. Publish measured success, step time and unasked-action rate on real apps, including the local planner. F16-F18, F26. Weeks.

## Gaps

- Source counts per theme cover cited sources only; more were seen in issue lists and search results, so they are lower bounds.

- Reddit: the search JSON returned a block page and searches gave no threads. Lobsters search also returned HTML. No Reddit or Lobsters first-hand post is cited.
- Product Hunt: only search snippets with questions, no complaints worth citing. No App Store or app reviews found.
- No first-hand account from a motor- or speech-impaired user of an agent app, beyond the HN comments above. Speech impairment: nothing.
- AppleInsider returned 403; the Google support thread body was cut off.
- Issue lists were not read for Skyvern and Stagehand beyond titles (mostly old set-up and API issues); Agent-S, macOS-use, Skyvern, Stagehand, terminator and OpenInterpreter top issues are largely 2023-2025 install and model errors.
- Issue bodies were read only in their first part; comment threads were not read.
- Nothing found on games or Citrix for Mac agents, on Retina scaling bugs specific to clicks on one display, or on CGEvent use being blocked by secure input.
- No numbers on how many people use any of these daily.
- Exposure lines come from a few greps of panel.swift, actions.py and macos/build.sh, not from running the app.
