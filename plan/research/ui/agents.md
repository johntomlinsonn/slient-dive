# Desktop agent interfaces (not Skydive), 2026-12-22
D = documented (vendor/README), R = reviewer/study, I = my inference. "snippet" = seen only in search results, page not opened.

Status: Vercept is winding down its external product after joining Anthropic (D, https://www.anthropic.com/news/acquires-vercept), so Vy is history. Google shut Project Mariner in May 2026 (R, snippet, https://androidauthority.com/google-project-mariner-shutdown-3664323/).

## 1. Now and next
- Freefall: popover lists finished steps, the step waited on and a Stop button; companion shows Idle/Listening/Thinking/Working/Paused/Error/Done; menu bar says where screen data goes. D https://github.com/walidboulanouar/freefall
- Clicky: a buddy drawn beside your cursor flies to the element it means. D https://raw.githubusercontent.com/farzaa/clicky/main/README.md
- Gemini Mac: works in a background window with a live preview in chat. D https://blog.google/innovation-and-ai/products/gemini-app/computer-use-mac/
- Comet: side panel of steps (D https://www.perplexity.ai/hub/blog/comet-assistant-puts-you-in-control); a blue glow that goes when done (R, snippet, https://sonusahani.com/blogs/perplexity-comet).
- Clear or overwhelming: study users said agents occupying their screen frustrated them, and wanted a plain signal for "your turn". R https://arxiv.org/html/2505.09875v2

## 2. Stop, take over, redirect
- Freefall: Esc twice within 1 s stops all; mouse or typing pauses in Drive/Dry-run, not Background. D (GitHub above)
- Claude: Stop button; Esc when it has the full screen. Background mode leaves your pointer alone. D https://support.claude.com/en/articles/14128542
- Claude Code CLI: global Esc, announced by a macOS notification; the keypress is consumed. D https://code.claude.com/docs/en/computer-use (notification detail: snippet)
- Gemini: pause at any time (D, Google blog). Comet: buttons to stop or give more guidance (D).
- Users find mid-task stopping hard and want to correct, not restart. R (arxiv 2505.09875)

## 3. Confirmations
- Freefall: send, delete, purchase, credentials, quit, close tab/window; a pill with countdown, "Cancel" and "Now". Quit/close asks cannot be turned off. D
- Raycast: card with an AI-written description (it says to check it): Allow (Return), Always allow (Cmd-Return), Deny (Esc). Default Auto asks before secrets and destructive actions. D https://manual.raycast.com/ai/ai-extensions.md
- Claude in Chrome: "Allow this action", "Always allow actions on this site", "Decline"; can approve a plan ("Approve plan" / "Make changes"). D https://support.claude.com/en/articles/12902446
- Manus: default "Approve for me" asks only when a decision is needed; network and outside-folder changes always ask. D https://manus.im/docs/features/desktop
- Siri: can be set to send messages without confirming. D https://support.apple.com/en-au/guide/mac-help/mchl31570551
- Fatigue: Claude Code users approve 93% of prompts and stop reading them; answer is auto-review. D https://www.anthropic.com/engineering/claude-code-auto-mode
- Placement: 81% of 48 preferred mid-task checks to one final check; 13.5% faster (simulated). R https://arxiv.org/html/2510.05307v2

## 4. After the task
- Gemini keeps temporary backups of files it touches. R, snippet, https://techradar.com/ai-platforms-assistants/google-gemini-can-now-take-control-of-your-mac-but-you-might-not-want-to-give-it-full-access-to-everything
- Freefall: local JSONL timing logs, typed text not stored; no UI history or undo described. D
- Siri: past requests kept in the Siri app. R, snippet, https://9to5mac.com/2026/08/19/macos-27-new-siri-app-features/
- No product I checked documented a "that was wrong" control. I

## 5. First run and suggestions
- Freefall: "See it work first" runs "scroll down" dry, no key or permission; then permissions; ends with a dry run on your screen showing where it would act. D
- Manus: copyable example tasks, e.g. sort photos but show the plan first. D
- Claude: advises starting with simple tasks. D (14128542)
- Front-app-aware suggestions: not documented by any product opened. I

## 6. Complaints
- Too many confirmations; "might as well perform the task themselves." (participant, arxiv 2505.09875). R
- Slow. R (same)
- Siri: mishears and asks which of two you meant; repeated AI disclaimers; drops with errors. R https://www.macworld.com/article/3246839/siri-may-know-a-lot-more-but-its-still-not-smart.html
- Siri: fails then works on retry; unclear what is playing; wrong counts. R https://www.macstories.net/stories/macos-27-the-macstories-review/6/
- Vy: ignored instructions and clicked a desktop icon; screenshots capture everything. R, snippet, https://www.fastcompany.com/91447623/ai-control-pc-vercept-vy-browser (fetch refused)
- Comet: fine on simple tasks, falls apart on complex ones. R, snippet, https://techcrunch.com/2025/07/09/perplexity-launches-comet-an-ai-powered-web-browser/
- Highlight: leftover processes after uninstall; trust worries. R, snippet, https://nl-be.trustpilot.com/review/highlightai.com

## Not found
- Vy's overlay, stop control, confirmations, history.
- Highlight's current overlay or suggestions; any hands-on of Simular Pro's takeover (vendor listings only: take over anytime, pauses before sensitive actions).
- Documented Claude screen glow; Gemini confirmation wording; Siri on-screen-action indicator, stop or undo.
- Microsoft: preview docs promise plan review and "Allow Always / Ask every time / Never" for files (https://support.microsoft.com/en-us/windows/ai/ai-features/experimental-agentic-features), no pause UI there; an unverified report says Copilot Actions was retired.

## Ideas worth copying (all I)
1. Box shows four states only: watching lips, "what I understood", doing (current step), done or your turn.
2. Fly a small marker to the target before each click (Clicky); no full-screen glow.
3. Esc stops everything, shown as "esc" in the box while working.
4. Confirm pill naming the real object ("Send to Sam?"), Return yes, Esc no; never auto-send on countdown.
5. Mouth a correction while it works to redirect, keeping finished steps.
6. After done, a few seconds of "Undo · Wrong": Undo only where real; Wrong shows the next two guesses.
7. First run: mouth "scroll down" in dry-run before any account or extra permission (Freefall).
8. Idle hint of three commands for the front app, taken from ones the lip reader reads reliably.
