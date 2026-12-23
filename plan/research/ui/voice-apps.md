# Push-to-talk voice apps on the Mac: what makes them easy

[D] documented (official), [R] reviewer or user report, [I] inferred. Checked 2026-12-22; docs read through a summarising fetch tool, not used hands-on.

## 1. Trigger
- Wispr Flow [D]: hold Fn (Ctrl+Opt without Fn), release to paste. Hands-free: Fn+Space, double-tap within 0.5 s, or click the Flow Bar. A tap under 0.5 s pastes nothing and waits another 0.5 s for a second tap. Another app shortcut in the first second cancels. Esc cancels. Sessions warn at 19 min, stop at 20.
  https://docs.wisprflow.ai/articles/6409258247-starting-your-first-dictation and https://docs.wisprflow.ai/articles/6391241694-use-flow-hands-free
- Superwhisper [D]: toggle is Option+Space; on push-to-talk a quick tap acts as toggle; one key can be hold and double-tap. Cancelling over 30 s asks first.
  https://superwhisper.com/docs/get-started/settings-shortcuts.md
- Monologue [D]: hold right Option; hands-free is right Option+Space. Same key as the target app, so the two clash if both run.
  https://www.monologue.to/docs/getting-started/mac.md
- Aqua [D]: hold for text on release, double-press for hands-free live text, ending with a press or saying "send it". https://aquavoice.com/realtime
- Apple [D]: Dictation is a mic key or shortcut, stops on Esc or 30 s of silence; Type to Siri is Command twice.
  https://support.apple.com/guide/mac-help/mh40584/mac , https://support.apple.com/guide/mac-help/mchl0f933212
- Willow [D]: Fn; a July 2025 change dropped the double-tap requirement for a direct hands-free hotkey. https://willowvoice.featurebase.app/changelog/introducing-custom-hotkeys-hey-willow-improvements-v1213

## 2. Feedback while listening
- Wispr [D]: small floating bar with resting, recording and processing states; start sound once the mic is really recording; follows the cursor's display; draggable to screen sides. https://docs.wisprflow.ai/articles/1790396454-move-and-dock-the-flow-bar-on-desktop
- Superwhisper [D]: live waveform is the stated proof the mic works; a flat one means check input. A light shows when context (selection, clipboard) was captured. Mini window stays as a small indicator. https://superwhisper.com/docs/get-started/interface-rec-window
- Apple [D]: mic icon by the cursor plus a ready tone. Voice Control can play a sound when a command is recognised. https://support.apple.com/guide/mac-help/spc002/mac
- Missing input [D]: Wispr says to check shortcut, mic or closed lid; unusable audio offers Select microphone and Troubleshoot. Superwhisper reports no voice found on its Home page, after the fact.
  https://superwhisper.com/docs/common-issues/no-voice-found.md

## 3. After release, errors, fixing
- Wispr [D]: failed insertion leaves text on the clipboard with a Copy button; Paste Last and Copy Last shortcuts; Retry from History (audio kept 14 days, retried text is not auto-pasted); Undo card for a cancelled dictation (8 s). A new dictation is refused while the last still processes. https://docs.wisprflow.ai/articles/2503460374-retry-failed-transcriptions
- Wispr nudges [D], Wispr help: "Don't tap. Hold down {shortcut}." Shown beside the bar for 6 s, at most twice a day, and retired after 50,000 words. https://docs.wisprflow.ai/articles/2012729330-why-your-dictation-was-cancelled-tap-vs-hold-and-interrupted-starts
- Teaching [D]: Wispr dictionary lets you map a wrong spelling to the right one; deleting an entry has no undo. The page read does not describe automatic learning. https://docs.wisprflow.ai/articles/4052411709-teach-flow-your-words-with-the-dictionary
- Superwhisper [D]: History with search, copy, and re-process through another mode. https://superwhisper.com/docs/get-started/history.md
- Apple [D]: unsure words get a blue underline; click to pick an alternative. https://support.apple.com/guide/mac-help/mh40584/mac
- Aqua [D]: say "change X to Y" before the text is sent. https://aquavoice.com/realtime

## 4. First run and learning
- Wispr [D]: install, sign in, privacy choice, Accessibility and mic permissions, mic test (with Change microphone), shortcut test, languages, practice (hold, speak, release), then the hub. Each input is proved before real use. https://docs.wisprflow.ai/articles/3152211871-setup-guide
- Monologue [D]: sign in, permissions (Screen Recording optional), shortcuts, test in Notes. https://www.monologue.to/docs/getting-started/mac.md
- Willow [D]: account, mic and Accessibility; troubleshooting is toggling permissions off and on. https://help.willowvoice.com/en/articles/10876111-setting-up-permissions-microphone-accessibility-etc
- Voice Control [D]: interactive tutorial; "Show commands" lists what works in the current app and task; "Show names/numbers/grid" labels targets on screen; optional on-screen hints.
  https://support.apple.com/guide/mac-help/mh40719/mac
- Talon [D]: "help active" lists commands for the front app; "help context" drills down; "command history" toggles recent commands. Nothing works until a command set is installed.
  https://github.com/talonhub/community

## 5. Menu bar, settings, status
- Superwhisper [D]: menu bar dot is yellow loading, red recording, blue processing, green done. Menu has History, mic, mode, updates; optional left-click to record. https://superwhisper.com/docs/get-started/interface-menu-bar.md
- Wispr [D]: right-click the resting bar to hide it for an hour; notification categories can be turned off. (Flow Bar page above.)

## 6. Complaints
- Wispr [R]: the fixed bottom bar covered Gmail's Send and the Dock (now movable); over-aggressive auto-cleanup changed words. https://www.digitaltrends.com/computing/wispr-flow-asked-its-haters-what-was-wrong-and-more-than-700-people-answered/
- Superwhisper [R]: too many options for new users; overlay intrusive (third-party blog roundup; search result, not verified). https://spokenly.app/blog/superwhisper-review
- Apple [R]: Type to Siri appears on Globe+S despite other settings; Dictation silently stops working (forums). https://discussions.apple.com/thread/256225431
- Aqua [R]: cloud only, small free tier. https://www.getvoibe.com/resources/aqua-voice-review/ (competitor's site)

## Not found
Monologue's indicator visuals (only that Dot and Classic styles exist) and history; Willow's indicator, retry and undo; Aqua's onboarding, history and dictionary; Talon's Mac menu bar, sleep indicator and subtitles; desktop sounds in Superwhisper; any measured evidence that one trigger is easier.

## Ideas worth copying
1. Show a live mouth-tracking mark while the key is held: the camera's version of a waveform [I, from Superwhisper].
2. Say the problem during the hold (no face, mouth not moving, too dark), not after release [I].
3. A quick tap shows a short "hold right Option while you mouth" hint, rate-limited, then retired (Wispr).
4. Underline the unsure word or offer 2-3 numbered alternatives in the box; picking one teaches it (Apple, adapted).
5. Esc cancels, then a few seconds of Undo; one shortcut to redo the last request (Wispr).
6. First run proves camera, then key, then one mouthed practice command with visible success (Wispr).
7. "What can I say" list filtered to the front app, plus recent requests (Voice Control, Talon).
8. Menu bar dot colours for loading, watching, reading, done, and a box that never covers the target (Superwhisper; Wispr complaint).
