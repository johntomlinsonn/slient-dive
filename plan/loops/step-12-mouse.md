# Loop: a mouse one can see, as quick as Skydive's

- **Plan step:** 12, after `step-12-live-fixes.md`
- **Owner:** Jack (Claude)
- **Status:** works in Jack's own Chrome, the slider too; open: the "hover" practice task

## Goal

The program shows its own pointer gliding to what it uses, clicks more surely, and can hover and right-click, without more model use.

"As fast as Skydive" is only checked for the hand, not the head. The one number in public is a claimed peak of 300 clicks a minute, so 0.2 s a click ([TechCrunch](https://techcrunch.com/2026/12/14/openais-skydive-offers-high-speed-voice-controlled-computer-use/)). OpenAI publishes no time for one click or glide. Our model still takes about 0.9 s an answer, which this loop does not change.

## Check

- **Commands:** `uv run pytest -q`; the panel compiles; a build of the panel that posts no events, timed on the practice window; then, by a person, `uv run python -m silent_dive.practice --act` and `... --act menu hover`
- **Passes when**, set before any run:
  1. all tests pass
  2. from the command to its answer, the median click takes at most 0.2 s and a drag at most 0.4 s, glide included
  3. no model call is added, and `SYSTEM` and `PICTURE` together are no longer than before
  4. practice, by a person: at least 8 of the 10 old tasks, median at most 4.0 s (Jack's run of 2026-12-22), and both new ones

## Limits

- **Files it may change:** `panel.swift`, `panel.py`, `recipe.py`, `memory.py`, `world.py`, `practice.py`, `practice.swift`, their tests, `README.md`, `AGENTS.md`, this file
- **Most attempts:** 3
- **Needs a person for:** every real click (rule 7)

## Attempts

| # | What changed | Result | Evidence | Next |
|---|---|---|---|---|
| 1 | Own pointer that glides; the real pointer arrives before the button goes down, which stays down 20 ms; real clicks in web pages for places in a picture; `hover` and `right`; a slower, smoother drag; a click beside the control the model names moves onto it; the hand's time in the log | Tests: 1,107 passed, 1 skipped. Click 0.199 s, **drag 0.412 s: over the limit** | A build of `panel.swift` with every event post removed, random points over the whole screen, Accessibility calls not included (Jack's Mac, 2026-12-22) | Shorter glide and hold |
| 2 | Glide of 0.09 s at most, 30 ms hold before a drag | Click 0.177 s, drag 0.376 s | the same | Review |
| 3 | From a review by another agent, 6 of 8 findings: a yes to Return in a right-click menu covered a later Return that sends; a click on a nameless field moved to its label; an aimed click could be done twice; Escape did not count as closing the menu; quitting in the middle of a drag could leave the button down; a test for whose move it is | Tests: **1,120 passed**, 1 skipped. Click **0.178 s** (slowest tenth from 0.190), double 0.265 s, drag **0.373 s** (from 0.412). Prompt 1,141 + 6,219 characters, before 1,143 + 6,219; no model call added | the same; the new tests fail when the repeat, menu and hover fixes are taken out | Practice by a person |
| 3, real clicks | Nothing more (Jack, 21:53 and 21:55) | **7 of 10, median about 17 s; right click passed, hover did not: limit 4 failed.** Every answer came from the local Qwen model, because the command Claude gave Jack left out his Claude settings. His run of 17:09 with `sonnet` took 2.1 to 6.9 s a task | `practice-ours-20261222-215353.json`, `-215515.json` | Second round |

## Second round

Asked by Jack on 2026-12-22, after that run: use the mouse only when it is needed, and twice as fast as Skydive. The limits below are tighter than the first ones and were set before any run.

- **Passes when:**
  1. all tests pass, no model call is added, `SYSTEM` and `PICTURE` are no longer than 6,219 and 1,143 characters
  2. from the command to its answer, the median click takes at most 0.1 s (twice the claimed 300 a minute) and a drag at most 0.2 s
  3. what Accessibility can press or set moves no pointer, neither the user's nor ours
  4. a dry practice run (Claude `sonnet`, a hidden window that is handed made-up events, no real mouse): 12 of 12, with no needless click
  5. practice by a person with the same model as on 2026-12-22, 17:09: at least 8 of 10, median at most 4.0 s, and both new tasks

| # | What changed | Result | Evidence | Next |
|---|---|---|---|---|
| 1 | No pointer for what Accessibility does; it now also opens things in place of a double click and gives a text field the keyboard; the click no longer waits for the glide; shorter waits; a place whose name is on the list is pressed by its number | Click 0.074 s, drag 0.184 s. Dry run with `sonnet`: 11 of 12. A review found that a press by number could hit another control of the same name, and that the list was not read again after the screen had changed | Build without events, 40 of each; hidden window, 26 model calls | Fix |
| 2 | Press by number taken out; the list is read again after a change; words selected in a text are safe from the next key; a click on a button's own label or picture presses the button; the local model is told its own 0-1000 grid; after a click that shows nothing the planner is told a menu may want a hover | Tests: **1,123 passed**, 1 skipped (one failed first, because a replay held the local model's memory; it passed alone). Click **0.073 s** (slowest tenth from 0.077), double 0.150 s, drag **0.182 s** (from 0.187). Prompt 1,141 + 6,219 characters. Dry run with `sonnet`: **11 of 12, median 2.4 s: limit 4 failed** | the same; the two new re-read tests fail without the fix | Practice by a person |
| 2, real clicks | Nothing more (Jack, 22:07 and 22:08, Claude `sonnet`) | **10 of 10, median 2.7 s** (his run of 17:09 had 10 of 10 at about 4.0 s); right click passed in 4.0 s; **hover failed: limit 5 not met in full**, for the same one click before the hover as in the dry run | `practice-ours-20261222-220746.json`, `-220801.json`, one run each | Real apps, by a person |

## Third round

Jack's live session of 2026-12-22, 22:10, on Excalidraw in Chrome. Asked to draw and pan with the site's own tools, it failed every time:

- "I can't move or drag the mouse on the canvas": it hears about the mouse only with a picture, and got none.
- It drew over the screen instead, three times.
- One plane was built from single clicks, up to 19 in a reply. Its own new lines counted as a changed screen, so each row stopped after 4 to 8 clicks and was planned again: 88 s, then it gave up.

Set before any run:

- **Passes when:**
  1. all tests pass; `SYSTEM` and `PICTURE` are no longer than 6,219 and 1,143 characters; requests that are not about drawing or dragging cost no more than before
  2. the median click still takes at most 0.1 s, and a pen stroke through 5 points at most 0.3 s
  3. on the real Excalidraw, in a hidden Chrome of its own that gets the same events, with Claude `sonnet`: his five requests (pan, plane, boat on the website, boat with the website's pen, copy the drawing onto the website) all work with the site's tools, each in at most 20 s
  4. by a person: the same in his own Chrome

| # | What changed | Result | Evidence | Next |
|---|---|---|---|---|
| 1 | A pen stroke: the planner names shapes, as for the drawing over the screen, and the code draws their edges with the mouse. Such a request gets a picture at once; the tool and all strokes go in one reply; only the first stroke is checked against the picture | A review found 6 faults: a stroke that starts on a button could press it, "draw it and send it" no longer asked, the pen was used where it was not meant, long strokes could not be stopped, "I can't ..." in somebody's message counted as a failure, words alone counted as a drawing. On the site 3 of 5 passed; twice the test's own Chrome dropped the connection, cause not found. In the pictures every line stopped short and corners were round | Fakes; hidden Chrome, 60 frames a second | Fix, and arrive slowly |
| 2 | All 6 fixed. The pen arrives at each corner and at the end in several frames, by the screen's own frame time | 5 of 5 on the site, 2.9 to 16.3 s. The plane was planned twice: its first line began where the welcome text had been | the same | Allow an emptied place |
| 3 | That | Tests: **1,154 passed**, 1 skipped. Click 0.074 s, stroke through 5 points **0.203 s** at 120 frames a second (0.30 s for a smaller one at 60). On the site **5 of 5, 3.1 to 8.8 s, 6 model calls**: pan 3.1, plane 8.8, boat 8.5, boat with the pen 8.8, copy 7.5. Dry practice as before: 11 of 12. Prompt 1,141 + 6,219 characters | the same; one run of each request | Jack's own Chrome |
| 4 | Nothing: Jack's own test, in his own Chrome, requests mouthed (`runs/mouse-*.log`, not in git) | Practice **11 of 12**, median 2.8 s; "hover" failed again. Excalidraw: house 9.5 s, "color it in" 16.1 s (it found the background colors itself), sun and clouds 6.4 s, pan 3.6 s, moving everything 8.6 s; 52 strokes, median 0.17 s. A circle on neal.fun with its pen 5.6 s, good by his word. **The opacity slider failed**, and three times it said "done" | Jack, M5 Pro, his Chrome, Claude `sonnet`; times from the end of the key press | Fix the slider |
| 5 | Chrome says "success" to a new slider value and leaves the slider alone. There the track is clicked at the right place now; in other apps the value is looked at afterwards. A slider that is switched off is refused. The log names each mouse step | 10 of 10 places right in under 0.1 s, by the page's own value | The real `slide()` on a page of ours in a separate Chrome; the click itself went through DevTools, and the check that nothing covers the slider was off | The slider again, live |
| 6 | Nothing: Jack tried the slider live | 50, 20 and 100 percent all worked, 4.8, 3.8 and 3.2 s, the click itself 0.1 s. The first one was sent back once without a click and worked on the second try; the log does not say why | Jack, his Chrome, `runs/mouse-live2.log` | The "hover" task; log why a step is sent back |

## Result

Limits 1 and 2 of the second round are met, and 3 by reading the code. Limits 4 and 5 failed by the same one task. What to know:

- **The task that failed is "hover".** The planner clicks Products, sees nothing, hovers, and then gets Shoes: right in the end, with one click too many. Most menus with such an arrow do open on a click, so the prompt was not bent to pass. Whether the task is fair is for Jack and Ahan.
- **Twice Skydive's speed** holds against its claimed peak of 0.2 s a click, timed with no app answering. No click was lost at this speed in the practice window; real apps are not tried. A whole request is still mostly the model's 0.9 s an answer.
- **The mouse is still used** for places the app does not list, in web pages, for a field that has words in it, and for rows picked by place.
- **The local model stays too weak for this:** 4 of 6 dry tasks, about 17 s each. Telling it its grid mended the aim, not the score: of scroll, popup, two and hover it passed 2 before and 2 after, but its second try at Pelican no longer lands on Hobby.
- **Better aim is not measured.** No source gives a gain for moving a click onto the named control nearby, and we have not tried it on real windows.
- **Left as it is:** numbered controls in web pages are still pressed through Accessibility, where a press may do nothing. And when no name matches, looking around the point may take up to 0.15 s.
- **Not seen by anyone yet:** the orange pointer itself, a second display, Reduce Motion, right-click menus and hover in real apps.

- **Third round, not covered by the test:** Jack's own Chrome with its real pointer, focus and window; the real panel only ran with its events switched off. Colors and fills are not drawn: the pen keeps the color it has. Other drawing sites are not tried.

## Read for this

- [Meet Skydive](https://openai.com/index/meet-skydive/) and its [help page](https://help.openai.com/en/articles/20001745-using-skydive-on-your-mac): its own cursor, three speeds, moving the mouse can pause it. No times for a click or a glide.
- [trycua/cua issue 5484](https://github.com/trycua/cua/issues/5484): pressing what is at a place in a web page through Accessibility reports success and often does nothing.
- Waits in open tools: [cua](https://github.com/trycua/cua) holds the button 28 ms, [cliclick](https://github.com/BlueM/cliclick) 15 ms. No code was copied.
- [OSWorld-Human](https://arxiv.org/abs/2506.16042): 75 to 94% of an agent's time is model calls.
