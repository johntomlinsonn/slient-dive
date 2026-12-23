# Silent Dive plan

Hold a key, mouth a command without making a sound, and an AI agent does it on your Mac.

**Status:** the MVP runs, and `silent_dive.live` acts on the Mac. What to improve next is in [Part 3](#part-3-improve-each-part-of-the-workflow). This plan merges `jacks-plan` and `ahans-plan` (both in git history).
**Current goal:** an MVP that answers one question: *can an open lip-reading model understand our silent commands well enough to be useful?*

**Honest limits we plan around:** a camera sees only visible movement; it does not measure speech muscles or read thoughts. Some sounds look the same on the lips (p, b, m), so some ambiguity is permanent. How subtle mouthing can be is something we measure, not promise.

## What is already decided

| Topic | Decision |
|---|---|
| Release | Open source (MIT for our code), not a commercial product. Users download model weights themselves. |
| Platform | English only, Apple silicon Macs only, MacBook camera. Windows is a later idea. |
| Environment | Python with `uv` and a committed lockfile. |
| Trigger | Hold a key while mouthing. The camera is on only while the key is held, and the screen shows when it is on. |
| Calibration | About 10 minutes. Each phrase is said aloud, then mouthed. |
| Use | Commands first. Dictation and long requests come later. |
| When unsure | Show quick choices the user can press or say out loud. Never pick the nearest command for a phrase that is not on the list. |
| Cues | Lips, what is on screen, the user's history, and where they point or look. |
| Acting | Act by itself, but ask before sending, deleting, paying or entering a password. The MVP runs Freefall in dry-run mode only. |
| Models | Pretrained lip-reading models first. A small landmark classifier is a baseline, not the product. Start local; move to cloud models only if local ones are too big or slow, and never send recordings without the owner's yes. |
| Recordings | Kept, on their owner's Mac only. Each person records only themselves. Clips can be reviewed and deleted. |
| Participants | Both Jack and Ahan record, so every result can also be checked on a second person. |
| Accuracy goal | 75% of words right on mouthed phrases the model was not tuned on, before any context repair. |

**Word accuracy** here means `1 - word error rate`. Extra, missing and wrong words all count as errors.

## What we reuse

| Source | Used for | Know before using |
|---|---|---|
| [Freefall](https://github.com/walidboulanouar/freefall) (MIT) | Computer use, hotkey, safety checks, local models | Reviewed at commit `67d3757`. |
| [Chaplin](https://github.com/amanvirparhar/chaplin) (MIT) | First model to try, webcam capture, context repair prompt | Model 1.0 GB plus language model 215 MB. Published error 19.1%. |
| [Auto-AVSR](https://github.com/mpc001/auto_avsr) (Apache 2.0) | Tuning, because it includes training code | Model 955 MB. Published error 20.3%. |
| [USR 2.0](https://github.com/ahaliassos/usr2) (MIT) | Best published accuracy | Models 1.3, 3.8 or 7.1 GB. The largest has 17.6% error. No training code. Its demo picks an NVIDIA GPU or the CPU, never the Mac GPU. |
| [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) | Face and mouth tracking in the recorder, landmark baseline | Licence of code and model to be checked. |

Published error rates are for recorded talks (the LRS3 test set), **not** silent mouthing at a webcam. Expect worse results at first. Code licences and weight licences are checked separately (see Open questions).

---

# Part 1: the MVP

Command-line scripts only. No app, no Freefall changes, no gaze tracking, no planner model.

## Step 0. Set up the repo

- **Do:** create a `uv` Python environment. Add a root `.gitignore` for `recordings/`, `weights/` and `runs/`. Add the MIT `LICENSE`.
- **Why first:** this repo is **public**, and recordings show our faces and voices.
- **Done when:** `git check-ignore recordings/x weights/x runs/x` lists all three paths.

## Step 1. Record the phrases

- **Do:** write a small recorder. It shows a live preview with the mouth tracked (MediaPipe) and a visible status: tracking, lost, or no face. It shows a phrase, records it aloud, then records it mouthed, and lets you redo a bad take. A browser lists clips so any clip or session can be replayed or deleted.
- **Phrases:** 50 commands of about 3 to 6 words. Include look-alike pairs such as "open mail" and "open male", or "close tab" and "close cab", to expose confusions. Also record about 10 phrases that are *not* on the command list, and 10 idle clips (key held, no mouthing).
- **Save:** per clip, full video and audio, per-frame mouth landmarks, and metadata: phrase, mode (aloud / mouthed / idle), participant (a pseudonym), session, camera settings.
- **Done when:** Jack and Ahan each have the full set on their own Mac, every clip has a face tracked in most frames, and every mouthed clip has been checked for actual silence.
- **Needs each person:** camera and microphone permission, and about 15 minutes.

## Step 2. Score the untuned models

- **Do:** run each model on the same clips with one scoring script. Order: Chaplin's model, Auto-AVSR, then the largest USR 2.0.
- **Report:** word accuracy for aloud and mouthed clips separately, per person, seconds per phrase, and peak memory. Write down the Mac model and lighting.
- **Done when:** one command rebuilds the results table from the saved clips.
- **Watch for:** 50 phrases is roughly 200 words, so treat gaps of a few points between models as noise. Show an uncertainty range.

## Step 3. Tune to each person

Skip this step if a model already reaches 75% on mouthed clips.

- **Do:** adapt Auto-AVSR's training code to a small tuning run that updates only part of the model.
- **Test fairly:** split the 50 phrases into 5 groups. Tune on 4, test on the fifth, and rotate. Both takes of a phrase stay in the same group, so the model never sees a test phrase.
- **Compare:** tuning on aloud clips only, against aloud plus mouthed clips.
- **Second person:** test a model tuned on one person on the other person's clips, to see how much tuning is personal.
- **Done when:** every phrase has one score from a model that never trained on it.
- **Risk:** the training code was written for large GPU servers. If it will not run well on a Mac, ask before renting a cloud GPU, because that would send face recordings off the machine.

## Step 4. Pick from known commands

- **Do:** instead of writing free text, score a list of about 100 allowed commands against the lip video and rank them.
- **Why:** choosing from a list is much easier than open reading, and commands are the first use case.
- **Report:** how often the right command is first, and how often it is in the top 3.
- **Also test:** the not-on-list phrases and idle clips. The system must say "not sure" instead of choosing the nearest one. Report the false-accept rate for each.
- **Done when:** all of these numbers come out of the same scoring script.

## Step 4b. Landmark baseline

- **Do:** train a small GRU on mouth-landmark sequences to pick among 10 commands, as a cheap comparison for Step 4.
- **Needs:** about 5 extra mouthed takes of those 10 commands per person, over 2 sittings. A classifier cannot handle unseen phrases, so here the test split is by sitting, not by phrase.
- **Done when:** its top-1 accuracy and false-accept rate on the held-out sitting sit beside the Step 4 numbers for the same 10 commands.
- **Why:** shows whether the large models earn their size and speed cost on a fixed command set.

## Step 5. End-to-end demo, in dry run

- **Do:** hold a key, mouth a command, see the top 3, and pass the choice to Freefall in dry-run mode, so it shows the action but does not click.
- **How to connect:** send the text to Freefall's local brain as an `input.text.append` message.
  - Do not send silent audio through its speech input. Freefall drops recordings with no sound.
  - Do not use `freefall run --text`. It skips the built-in instant commands and needs a planner model.
- **Commands to use:** the ones Freefall runs without a model, such as "scroll down", "next tab", "zoom in" and "open Safari".
- **Done when:** 20 live attempts per person are logged with the intended command, the result, and the time from key release to the top 3.

## Step 6. Decide

These limits are proposed starting points. Jack and Ahan can change them together **before** Step 2, not after seeing results.

| Result on mouthed clips | Decision |
|---|---|
| 75%+ word accuracy | **Go.** Goal met. Start Part 2. |
| Below 75%, but right command is first 90%+ of the time | **Go, commands only.** Free text waits for a better model. |
| Below both, but right command is in the top 3 at least 90% of the time | **Decide together.** Usable, but it would ask often. |
| Below all of these | **Stop and rethink.** Try more recordings, better lighting or a second camera before writing any app code. |

Also report speed. Aim for under 1 second from key release to the top 3. Report results per person; a "go" for one person and not the other is itself a finding.

---

# Part 2: after a "go"

Outline only. Write details once the MVP has real numbers.

| Step | Build | Done when |
|---|---|---|
| 7. Use context | Re-rank guesses with on-screen names, history and mouse position | Beats Step 4 on the same clips, and never replaces a clear reading with a wrong one |
| 8. Fork Freefall | Add camera input beside its audio input, with the same hotkey and safety checks | Freefall's own tests still pass, and risky actions still ask |
| 9. Ask when unsure | Numbered choices to press or say out loud | Unsure commands never run without a choice |
| 10. Local planner | Compare local models on multi-step tasks, with cloud as a fallback | Success rate and time measured on a fixed task list |
| 11. Learn from corrections (started, see [Part 3](#10-learning-from-use-started)) | Save corrections and retune | A new model replaces the old one only if it scores better on held-back phrases |
| 12. First-run setup | Turn the recorder into onboarding | A new user finishes without help |
| 13. Release | Install guide, privacy page, weight downloads, measured results in the README | Licence question below is settled |

**Later ideas:** dictation, Windows support, webcam gaze tracking, always-on mode, and a second camera. For two cameras, combine each camera's scores instead of stitching the video together.

---

# Part 3: improve each part of the workflow

From the audit of 2026-12-22. It used the held-out readings of both people (50 mouthed commands each, one evening) and three live sessions run as `p2` on Jack's Mac (144 key presses, 121 of them real requests, second lip reader missing). The logs do not hold what was really meant, so how a live request ended is a judgement: at most 66 of the 121 (55%) did what was asked.

**Weakest part: reading free requests**, meaning anything that is not on the command list. 94 of the 116 live readings were not a sure command. Picking a known command already works well.

## Order of work

Best expected gain first. The order is a judgement, not a measurement.

| # | Do | Why | Done when |
|---|---|---|---|
| 1 | Collect real requests: live sessions with `--save-takes`, then `browse review` | Free reading has only seen 60 short phrases per person, none over 5 words | About 50 reviewed takes per person (a starting guess) |
| 2 | Tune on them, with the second lip reader for both people | `p1` gained 15.7 points going from half to all of their phrases. The second reader took `p2` from 67% to 78.5% | The new model beats the old one on held-back phrases, by a limit set before the run **`p2` passed, 2026-12-22:** 31.0% to 63.7% on the 100 test requests ([loop](loops/step-3-train-requests.md)); in the app since the same day at Ahan's request, before the pair's test on the short commands had finished; it then passed (82.2% against 78.5%, right command first 44 of 50 both) |
| 3 | Make a test set of longer, real requests that is never trained on | Today's scores come from short commands, so they do not show the weakest part | One command prints words right and requests right for that set **Done for `p2`** ([loop](loops/step-3-request-test-set.md)) |
| 4 | Decide better when unsure | At least 13 live requests did something else | Fewer wrong actions on saved takes, with no fewer right ones, for both people |
| 5 | ~~Fix Freefall's clicking, or drop it~~ **Dropped by Jack, 2026-12-22:** 1 of 10, twice. Our own clicking replaces it: 10 of 10 on the second run | 0 of 5 live runs worked | 8 of 10 fixed practice tasks work, or it is removed |
| 6 | Make unsure requests faster | 6 to 7 s when the AI has to plan, against 0.5 s when sure | Half of the planned requests start acting within 4 s **Better, 2026-12-22:** reading and guessing take about 1.8 s live ([loop](loops/step-12-reader-speed.md)); starting to act not measured |

The limits in rows 4 to 6 are proposals. Jack and Ahan confirm or change them **before** each run. Each row gets its own [loop](loops/README.md).

## Every stage, and what we can do

Classes: **weakest**, **hurting** (makes results worse), **needs ideas**, **small fix**, **holding up**. Gains are unknown unless a number is given.

### 1. Key press and filming: small fix

*Measured:* 17 of 144 key presses were under 0.5 s and refused; 5 more showed no words.

- Count how many of the short ones were real one-word commands, then lower the limit or pad the clip if they can be read.
- Ask the live camera for the size and frame rate of the training clips (1280x720, 30 a second). Today it takes the camera's default; whether that differs is not measured.
- Say in the box why a take failed: too short, too dark, face too far away or turned.
- Record in more conditions: daylight, dim light, glasses, laptop on the lap, another day.

### 2. Face tracking and mouth crop: holding up

*Measured:* about 4 ms a frame of the 33 ms available, on a public clip (M5 Pro). Not measured on the live camera.

- Log the share of frames with a face in live takes; `--save-takes` now stores it.
- Try head turns and distance on purpose, and warn before reading when they are too large.

### 3. Lip reading, free requests: weakest

*Measured on unseen phrases:* 66% of words right for `p1` and 78.5% for `p2` with both readers. With the main reader alone the whole phrase was exactly right in 15 of 50 and 16 of 50.

- More and longer training phrases, from live takes first, then a recorded set of real requests with names of apps, sites and people.
- A second and third sitting on other days, so tuning does not fit one evening.
- Give the reader words it should expect: app names, open windows, contacts and recent requests, as a bias in the search. The biased score must not make up words that were not mouthed.
- Try a stronger language model in the search, or let one re-rank the reader's best 10 readings instead of rewriting the first.
- Try other tuning settings: more passes, more of the model, stronger changes to speed and crop. Same folds, limit set first.
- Make many readings of each take (small shifts of crop and speed) and combine them.
- Try newer open lip-reading models when their weights and licence allow it.
- Not worth more time now: tuning on both people together (+0.8 points, and worse for the pair) and the small landmark model (32% right).

### 4. Picking a known command: holding up

*Measured on unseen phrases, whole decision:* 40 of 45 for `p1` and 42 of 45 for `p2`, leaving out 5 phrases that were made to look alike.

- Set each person's "sure" limit on the full live list. It was set on 100 commands, and the live list has over 600: run [step-5-live-rule](loops/step-5-live-rule.md).
- Add short forms ("pause", "close", "skip") as names of commands that exist, then check that misreads do not rise.
- Rename or drop commands that look the same on the lips. Scroll, page and tab commands were mixed up most.
- Put commands that fit the app in front first, and those used often.
- Do not add more commands for now: a longer list is misread more often.

### 5. Guessing when unsure: hurting

*Measured:* phrases that are on no list still led to an action in 7 of 10 (`p1`) and 8 of 10 (`p2`).

- Trust the command list's own first choice more. On saved takes it raised `p2` from 10 to 23 right of 39 and did nothing for `p1`, so test it on real requests first.
- Tell the AI how sure the lip reader is of each command, the names on the screen, and that the last request was cancelled. Today it gets the best 5 commands without scores, the app in front and the last requests.
- Do nothing, and say so, when the reading and the guess share almost no words.
- Treat a repeat of a request within a minute as a sign that the last guess was wrong, and do not guess it again.
- Decide together: show 2 or 3 choices when unsure, as this plan says, or keep acting at once, as the live program does now. Count both ways on the same takes.

### 6. Running known commands: holding up

*Measured:* about 0.5 s when sure, 2.5 s when not.

- Check afterwards that it worked (tab closed, app opened) and say so when it did not.
- Offer undo for the last action where the app has one.

### 7. AI planning: holding up, but slow

*Measured:* 49 of 60 unseen practice tasks right given the correct words; 6 to 7 s live.

- Start planning on the likely reading while the second one finishes, and drop the plan if they differ. Nothing runs before the reading is final.
- Send only the menus and controls that fit the request.
- Compare the AI choices (local, Codex, Claude Code) on the same 60 tasks for right answers and time.
- Turn each failed live request into a practice task, so the same fault is caught next time.
- Try the fixes made after the live sessions (empty steps, retyping, pasting code) in a real session. They have only been tested by programs.

### 8. Freefall, clicking by looking at the screen: hurting

*Measured:* 0 of 5 live runs worked; 4 failed and 1 was cancelled.

- Move the notch box out of its way while it clicks: it blocked at least one click.
- Do not hold it inside one app when the request needs another.
- Stop much sooner than today's 2 minutes, and say what it could not do.
- If 10 fixed practice tasks still fail, remove it and say "I cannot do that in this app".

### 9. Box, cancelling and safety: holding up

*Measured:* 26 of 121 requests ended by cancelling, usually after a wrong reading, so cancelling works and is needed. Not measured: how often a risky button with an odd name slips through.

- Leave a moment to cancel before an unsure request starts. Today it starts as soon as it is shown.
- Build a list of risky buttons in common apps, and test that each one asks.
- Let the user fix a wrong reading in the box. That is a correction to learn from.

### 10. Learning from use: started

*Built:* `live --save-takes`, `browse review`, and a tuning recipe that uses reviewed takes only if they help ([step-11-live-takes](loops/step-11-live-takes.md)). Not yet tried in a real session.

- Make reviewing quicker: review right after a session, and offer the closest readings to pick from.
- Keep corrections as text too, so a phrase that is often misread the same way can be repaired.
- Suggest retuning after every 50 new takes, and keep the old model to go back to.
- Delete takes after a time the owner sets.

### 11. Our tests: needs ideas

*Measured:* scores cover 50 short commands per person.

- Test whole requests: was the right thing done, not only were the words right.
- Log for every live request what was meant, what was done and how long it took, so a session gives a score.
- Finish the 20 logged live attempts per person of Step 5.
- Add people beyond the two of us, each with their own yes and on their own Mac.
- Keep near-copies of a phrase on the same side of the split. Today only exact copies are.

---

# Who does what in the MVP

Two roles, A and B. Who takes which is not decided yet; A suits whoever is more comfortable with PyTorch and research code. Recordings stay on their owner's Mac, so the split is about who **writes** the code: both of us run every script on our own clips.

| Role | Owns | Work |
|---|---|---|
| A: models | Steps 2, 3, 4 | Get Chaplin, Auto-AVSR and USR 2.0 running on an Apple silicon Mac (on any sample video first). Write the scoring script. Tune Auto-AVSR (the riskiest step). Rank the command list, including "not sure". |
| B: recorder, baseline, Freefall | Steps 0, 1, 4b, 5 | Repo setup. Recorder with mouth tracking, and the clip browser. Freefall bridge built first with typed text, so it needs no model. Landmark GRU baseline. |
| Both | Steps 1 (recording), 6 | Set the Step 6 limits before any scoring. Record our own clips. Run scoring on our own Macs. 20 live demo attempts each. Decide go or stop together. Review each other's pull requests. |

**Two contracts, agreed on day one:**

1. **Clip format** (B writes, A reads): one folder per clip with `video.mp4`, audio, landmarks and `meta.json` (phrase, mode, participant, session, camera settings).
2. **Ranker** (A writes, B calls): `rank(clip) -> top 3 [(command, score), ...]` or `"not sure"`. B uses a fake ranker until the real one is ready.

**Order of work:**

| Phase | A | B | Both |
|---|---|---|---|
| 1 | Models running, scoring script tested on sample video | Step 0, recorder, Freefall bridge with typed text | Agree the two contracts, set Step 6 limits |
| Sync 1 | | Recorder works | Each records their own clips |
| 2 | Score each person's clips (each runs it on their own Mac), then Step 3 tuning | Step 4b baseline, demo wired to the fake ranker | |
| Sync 2 | Real ranker ready (Step 4) | Swaps it into the demo | 20 live attempts each |
| 3 | | | Step 6 decision |

A's model work sets the MVP's length, especially tuning on a Mac. When B finishes first, B takes the "not sure" handling and the false-accept tests in Step 4 (not-on-list phrases and idle clips).

Work goes on feature branches and pull requests; the other person reviews before merge. Small plan edits may go straight to `main`.

# Open questions

1. **Weight licences.** The code is open, but the weights were trained on research datasets. The LRS2 dataset is limited to non-commercial academic research, and Chaplin's model page lists no licence. Settle this before Step 13.
2. **Speed on our Macs.** Answered: about 0.5 s for a sure command, 6 to 7 s when the AI has to plan (M5 Pro, 2026-12-22).
3. **Other people.** Two people is a first check, not evidence that it works for anyone else.
4. **Who is A and who is B.** See Who does what in the MVP.
