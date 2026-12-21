# Silent Dive plan

Hold a key, mouth a command without making a sound, and an AI agent does it on your Mac.

**Status:** planning. No product code exists yet. This plan merges `jacks-plan` and `ahans-plan` (both in git history).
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
| 11. Learn from corrections | Save corrections and retune | A new model replaces the old one only if it scores better on held-back phrases |
| 12. First-run setup | Turn the recorder into onboarding | A new user finishes without help |
| 13. Release | Install guide, privacy page, weight downloads, measured results in the README | Licence question below is settled |

**Later ideas:** dictation, Windows support, webcam gaze tracking, always-on mode, and a second camera. For two cameras, combine each camera's scores instead of stitching the video together.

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
2. **Speed on our Macs.** Nothing has been run yet. Step 2 answers it.
3. **Other people.** Two people is a first check, not evidence that it works for anyone else.
4. **Who is A and who is B.** See Who does what in the MVP.
