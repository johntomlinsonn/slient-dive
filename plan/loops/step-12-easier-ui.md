# Loop: a box that needs no manual

- **Plan step:** 12, after `step-12-live-fixes.md`
- **Owner:** Jack (Claude)
- **Status:** the program checks passed; a live session by a person is still to do

## Goal

Someone who has not read the README can use Silent Dive from the box alone: they see that it sees them, what it understood, and what to do when it went wrong.

## Check

- **Command:** `uv run pytest -q`, and every state of the box drawn offscreen
- **Passes when:** all tests pass, no text is cut off for ordinary sentences, and nothing asks less before it sends, deletes, pays or quits

## Limits

- **Files it may change:** `panel.swift`, `panel.py`, `live.py`, `listen.py`, `intent.py`, `actions.py`, `world.py`, `README.md`, `docs/HOW-IT-WORKS.md`, their tests, `plan/`
- **Most attempts:** 3
- **Needs a person for:** a live session. No program can tell whether it is easy

## What the research said

Six reports by Sonnet agents on 2026-12-22, with sources and what was not found, are in [plan/research/ui](../research/ui). They were read on the web through a summarising tool; nobody used the apps.

| What others do or suffer from | Source | Here |
|---|---|---|
| Skydive users are unsure if it is still listening; some want push-to-talk | skydive-users | We hold a key already. Keep it |
| A moving waveform is the proof that the microphone works | voice-apps (Superwhisper) | Bars that move with the lips |
| A small sign that lips are seen feels more private than video of yourself | silent-speech (CHI 2021, 12 people) | Bars, no video |
| Say what is wrong during the take, not after | voice-apps | "I can't see your mouth" while the key is held |
| Skydive's reviewers could not see what it did, or that it misunderstood | skydive-users | "Understood: …" stays beside the result and the question |
| Fixing a misread quickly: retry, edit, history | voice-apps (Wispr) | A tap brings the words back to correct them |
| Voice Control and Talon list what works in this app | voice-apps | Examples for the app in front, and "what can I say" |
| Setup ends with one practised command | voice-apps (Wispr), agents (Freefall) | "Ready" gives one to try |
| Too many questions are clicked away unread | agents (93% approved) | Ask no more often than now, but show the whole question and the request |

## What was left out, and why

| Idea | Why not |
|---|---|
| Two or three choices when unsure, or a countdown before acting | Jack turned both down after trying: have everything run right away |
| An Undo button | "undo that" is a command already, and most apps' steps cannot be undone from outside |
| Menu bar icon, settings window, an app to double-click | Real app work, which starts after the MVP (PLAN.md Part 2) |
| Moving the box | Nobody has asked for it yet |

## Attempts

| # | What changed | Result | Evidence | Next |
|---|---|---|---|---|
| 1 | All of the above | 1,096 tests passed, 16 states drawn whole, but two Sonnet reviewers found faults the tests did not: the practice Mac could no longer ask, "You asked" was not what they asked but what was read, "undo that" was said to take back anything, and a long box could swallow clicks below it | M5 Pro, 2026-12-22; both reviewers read the code, one ran it | Fix them |
| 2 | Those fixes, with a test for the first | **1,097 passed.** On 3 public clips of people speaking the bars moved with the lips, and with the face blanked for 25 frames the box went Listening, lost, Listening | the same Mac, real face tracker, no camera | Live, by a person |

## To try live

1. The bars move while mouthing, and "I can't see your mouth" comes when you turn away.
2. Cancel a request, tap right Option: its words are there, selected, and typing replaces them.
3. At a question such as "Send?", click another app: the box must now say "click", and Return must not answer it.
4. While a question is open, a click just under the box reaches the app below.
5. With VoiceOver on, each new state is read out.

## Learned

- A stand-in with its own copy of a method hides a changed signature: `world.World.ask` broke while every test passed. Test the real caller against it, as `test_the_live_program_can_ask_in_this_world_too` does.
- SwiftUI selects the words in a text field when it gets the focus, so no code is needed for it. (drawn offscreen, 2 of 3 times; the first time the hidden window gave no focus)
