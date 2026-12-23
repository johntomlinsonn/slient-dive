# Notch apps, launchers and Apple guidance (web research, 2026-12-22)

Marks: [D] official or developer documentation, [R] reviewer, user or vendor claim, [I] my inference. Some [R] items come from search-result summaries, not a full read of the page.

## 1. Smallest state, expanding, leaving

- NotchNook at rest sits around the notch; with music it shows art on one side, a waveform on the other. It grows into widgets and a file tray, and dragging a file onto it opens the tray. [R] https://www.macstories.net/reviews/notchnook-and-mediamate-two-apps-to-add-a-dynamic-island-to-the-mac/
- NotchNook opens by click or downward trackpad drag by default; opening on hover is a setting. [R] https://mezha.ua/en/2024/07/22/the-notchnook-app-has-been-released-for-macbook-which-makes-the-camera-cutout-on-top-of-the-screen-functional/
- Boring Notch has an adjustable hover delay; one blogger settled on about 0.2 s. [R] https://abbogonek.pages.dev/posts/i-m-not-a-fan-of-the-macbook-notch-so-i-turned-it-into-an-activity-hub
- Code Island (agent app) pops out by itself for permission requests, questions and finished tasks; the finished card collapses after 3 s. [R] https://rifqiakrm.github.io/code-island/
- Apple Live Activities: compact (one item each side of the camera), minimal, expanded (touch and hold). Expanded is the compact one enlarged, with the same relative placement. Animations last at most 2 s. Ended activities leave the Dynamic Island at once. Expanded is 371 to 408 pt wide, 84 to 160 pt high. [D] https://developer.apple.com/design/human-interface-guidelines/live-activities.md
- Apple: keep feedback motion brief, avoid extra motion on frequent interactions, let people act without waiting for it, and dismiss the way it came in. [D] https://developer.apple.com/design/human-interface-guidelines/motion.md

## 2. Discoverability without a manual

- Raycast: Cmd-K opens an action panel listing everything possible on the selected item, each with its shortcut, searchable by fuzzy match. Return runs the primary action; Esc goes back. [D] https://manual.raycast.com/action-panel.md
- Raycast ranks results by how often and how recently they were picked; aliases; fallback commands catch text that matches nothing. [D] https://manual.raycast.com/search-bar
- Alfred: unmatched text becomes a list of fallback searches, so there is no dead end. [D] https://alfredapp.com/help/features/default-results/fallback-searches
- Spotlight (macOS 26): browse suggested actions, Cmd-3 filters to actions, short "quick keys" are assigned automatically after an action is run once. [D] https://support.apple.com/en-bw/guide/mac-help/mchl4953dfeb/mac
- Apple: teach by doing, prefer small tips next to the thing over one tour, make tutorials skippable and findable later, ask for permissions with the reason. [D] https://developer.apple.com/design/human-interface-guidelines/onboarding.md

## 3. Status, success, failure, undo

- Raycast toast: three styles (animated, success, failure), updated in place, up to two actions with shortcuts (undo and cancel are the examples). [D] https://developers.raycast.com/api-reference/feedback/toast
- Raycast splits: toast for running work and errors, HUD to confirm after the window closes, alert to ask first. [D] https://developers.raycast.com/api-reference/feedback
- Apple: status passive, warnings interrupting; confirm only significant completions; when a command cannot run, say why. [D] https://developer.apple.com/design/human-interface-guidelines/feedback.md
- Apple alerts: verb button titles, not Yes/No; default on the trailing side; Cancel leading; Esc cancels; do not make Return the default if people should read first; no alert for common undoable actions. [D] https://developer.apple.com/design/human-interface-guidelines/alerts.md
- Apple undo: say what will be undone, show the result, allow several levels, support Cmd-Z. [D] https://developer.apple.com/design/human-interface-guidelines/undo-and-redo.md
- Agent notch apps expand with Approve/Deny buttons [R] https://github.com/farouqaldori/vibe-notch ; one vendor adds global keys Ctrl-Cmd-Y / Ctrl-Cmd-N [R] https://pushary.com/docs/agents/mac-app.md

## 4. Accessibility for a dark overlay, 11 to 14 pt

- Contrast at least 4.5:1 up to 17 pt; 3:1 at 18 pt or bold. macOS default text 13 pt, minimum 10 pt; click targets 28x28 pt default, 20x20 minimum. Not colour alone: add shapes or icons. Avoid auto-dismiss timers; prefer explicit dismissal. Reduce Motion: fade instead of move or zoom, less bounce. [D] https://developer.apple.com/design/human-interface-guidelines/accessibility.md
- Avoid Light and thinner weights. macOS Body 13/16, Callout 12/15, Subheadline 11/14. [D] https://developer.apple.com/design/human-interface-guidelines/typography.md
- WCAG 2.2: parts of controls and state graphics 3:1; a time limit must be removable, adjustable or extendable (with exceptions); status messages must reach assistive tech without taking focus. Its "large text" (18 pt, or 14 pt bold) is stricter than Apple's table on bold. [D] https://www.w3.org/TR/WCAG22/
- VoiceOver: label custom controls, report visible changes. [D] https://developer.apple.com/design/human-interface-guidelines/voiceover.md
- AppKit: post `announcementRequested` with the announcement and priority keys. [D] https://developer.apple.com/documentation/appkit/nsaccessibility-swift.struct/notification/announcementrequested.md
- White on pure black, computed with the WCAG formula: 45% opacity 4.4:1 (fails), 55% 6.3:1, 70% 10:1. So secondary text should be about 55% or more. [I]
- Menu bar extras: the system may hide them, so never rely on the icon as the only way in; clicking one should show a menu. [D] https://developer.apple.com/design/human-interface-guidelines/the-menu-bar.md

## 5. Praise and complaints

- Praise: smooth animation and native feel (Alcove, MediaMate) [R] https://macsources.com/alcove-for-mac-a-truly-native-looking-mac-app/ ; NotchNook's drag-to-tray is the MacStories reviewer's favourite [R] (MacStories URL above).
- Complaints: a fake notch looks jarring on external displays; a preview can cover full-screen video; some widgets did not work. [R] (MacStories URL above)
- Boring Notch closed bug reports: notch closing when hovered, triggering while the pointer travels to a second display, full-screen window controls staying up. [R] https://github.com/TheBoredTeam/boring.notch/issues?q=is%3Aissue+hover+sort%3Acomments-desc

## Not found

- Point sizes or animation timings for NotchNook, Alcove or Boring Notch.
- Reddit or Hacker News complaint threads; battery or CPU complaints.
- Apple guidance written for Mac notch overlays (none seen; Live Activities is the nearest and is iOS-shaped).
- Raycast empty-state or first-launch documentation.

## Ideas worth copying

All [I], built on the findings above.

1. Listening is a small strip beside the notch (icon plus one word); grow downward only for text, choices or errors.
2. Empty typed field shows 3 recent or suggested commands, each numbered; unmatched text goes to the planner, never "no result".
3. Bottom action bar showing only the keys valid now: Return run, Esc cancel, Cmd-K everything else.
4. One status line updated in place: spinner, then check or cross icon with words, never colour alone.
5. Ask with verb buttons ("Send" / "Cancel"), stay until answered, say exactly what will happen, Esc cancels.
6. Done names the action and offers Undo only where it can truly undo; hovering or VoiceOver keeps it open, otherwise it goes after about 3 s.
7. Errors say why and give one next step (Retry or Edit text), and stay until dismissed.
8. Reduce Motion swaps the drop for a fade; every state change posts a VoiceOver announcement, high priority for questions and errors.
