# Skydive interface: what OpenAI itself documents (fetched 2026-12-22)

Sources:
- [L] launch post https://openai.com/index/meet-skydive/
- [H] help article https://help.openai.com/en/articles/20001745-using-skydive-on-mac-and-windows
- [D] docs https://learn.chatgpt.com/docs/features/skydive
- [R] release notes https://help.openai.com/en/articles/6825453-chatgpt-release-notes
- [C] staff announcement https://community.openai.com/t/meet-skydive-use-your-computer-at-the-speed-of-thought/1431315
- [S] system card addendum https://deploymentsafety.openai.com/gpt-6-1-terra/skydive
- [W] what's new https://learn.chatgpt.com/docs/whats-new

Name and date are right: launched 2026-12-14 on macOS [L][R]; Windows added 2026-12-18 [L][C]. Mac needs macOS 26 [H]. "documented" = stated by the source; "inferred" = my reading.

## 1. Start, position, states
- documented: first start from the Skydive icon beside your profile, bottom-left of the ChatGPT app; later also from the Dock icon or a shortcut [L][D].
- documented: Mac default shortcut Control+Space, changeable; Cmd+D switches voice/typing [H]. Windows default Ctrl+Shift+Space [D]. No hold gesture is described.
- documented: small panel opens top-centre on Mac, draggable to either top corner [H].
- documented: typed or spoken, switchable in one session [L]. Labels include "Talk or type", "Listening", "Control computer" [D]. Mic button starts voice, waveform control ends it (Mac) [D]. Text field expands to show the mic mute [H].
- documented: may start step one while you are still talking [L][W].
- documented: usage warnings "Limit reached", "Using credits", "Out of usage"; notices vanish after 20 s [H].

## 2. Showing understanding and action
- documented: its own cursor performs actions [H].
- documented: transparent overlay with pointers, drawings, notes and text; it can circle where to click [L][H]. Clear by asking, or hover a drawing and press its X [H]. Overlay text/background colours can be changed on request [L].
- documented: replies as on-screen text, which OpenAI says is faster than voice turns [L].
- documented: mouse speed is adjustable so you can follow [D]; action speed Deliberate / Balanced / Fast [H].

## 3. Stop, pause, take over, redirect, undo
- documented: Stop button, Esc twice within 1 s, or the start shortcut [L][H]. Stop ends the task but keeps Skydive open [H]. Esc can clear a typed draft [H].
- documented: moving the mouse or typing takes over; some actions may continue and it may retake the pointer once the mouse stops [H][D].
- documented: resume with Return; Cmd+D resumes and listens [H].
- documented: speak or type during an action to redirect [D][C].
- documented: X minimises the panel; quit from the Dock icon [H].
- Undo: not documented.

## 4. Confirmations
- documented: before some actions (sending a message, permanently deleting files) it asks for review and pauses a few seconds [L]. Help tells users to watch before it sends or shares [H].
- documented: a usage pause at 50%+ of allowance asks whether to continue [H].
- documented: real-time safeguards can block a response or stop an action [L][S].
- Exact wording and confirm/deny keys: not documented.

## 5. First run, discoverability, settings
- documented: Screen Recording, then a separate Accessibility/Device Control permission (drag the icon into the list if needed); microphone optional [H][D][R].
- documented: a setup demo with arrow-key pause/step/replay that does not touch screen or mic [D].
- documented: example prompts "Where do I turn on dark mode?" then "Can you turn it on for me?" [H]; "How do I change this chart?" then ask it to make the change [R]; teach layer masks [L].
- documented: settings are shortcut, custom instructions, model speed, mouse speed, keep focus in Skydive, reset memory [D][H].

## 6. Privacy indicators
- documented: video and audio are not retained [H][L]; transcripts, screen text summaries and action records may be kept if safety checks flag something [L].
- documented: listening continues in the background and counts toward usage even when silent [H][D].
- No screen or microphone indicator is described. inferred: the "Listening" label and waveform are the in-app cue; macOS's own dots presumably apply.

## Not found
- Visual look of idle, thinking, acting, asking, done, failed; colours, shapes, animation; any sound.
- Cursor appearance; captions of what it heard; step list or action history; undo.
- Confirmation wording and keys; hold-to-talk; indicator design.
- Video transcript or description: the YouTube page returned none, so no video facts are used.
- Release notes and What's new pages were read only up to 100k characters.
- No other relevant startup named "Skydive" confirmed; search showed an agent-building product listed at https://betalist.com/startups/skydive (not opened).

## Ideas worth copying
1. Two-turn first example: "where is it?" (points) then "do it for me" (acts).
2. Draw on the screen to show the target; each drawing dismissable.
3. Touching the mouse takes over; one key (Return) resumes.
4. Stop ends the task but keeps the panel open.
5. Small top-centre panel, draggable to corners, with a user-set cursor speed.
6. A first-run demo you can step through with arrow keys, using no camera or screen.
