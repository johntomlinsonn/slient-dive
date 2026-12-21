# Silent Dive plan

Hold a key, mouth a command without making a sound, and an AI agent does it on your Mac.

**Status:** planning. No product code exists yet.
**Current goal:** an MVP that answers one question: *can an open lip-reading model understand Jack's silent commands well enough to be useful?*

## What is already decided

| Topic | Decision |
|---|---|
| Release | Open source, not a commercial product. Users download model weights themselves. |
| Platform | English only, Apple silicon Macs only, MacBook camera. (Language and platform are assumptions.) |
| Trigger | Hold a key while mouthing. The camera is on only while the key is held. |
| Calibration | About 10 minutes. Each phrase is said aloud, then mouthed. |
| Use | Commands first. Dictation and long requests come later. |
| When unsure | Show quick choices the user can press or say out loud. |
| Cues | Lips, what is on screen, the user's history, and where they point or look. |
| Acting | Act by itself, but ask before sending, deleting, paying or entering a password. |
| Models | Start local. Move to cloud models if local ones are too big or slow. |
| Recordings | Keep everything, on this Mac only. |
| Accuracy goal | 75% of words right on mouthed phrases the model was not tuned on, before any context repair. |

**Word accuracy** here means `1 - word error rate`. Extra, missing and wrong words all count as errors.

## What we reuse

| Source | Used for | Know before using |
|---|---|---|
| [Freefall](https://github.com/walidboulanouar/freefall) (MIT) | Computer use, hotkey, safety checks, local models | Reviewed at commit `67d3757`. |
| [Chaplin](https://github.com/amanvirparhar/chaplin) (MIT) | First model to try, webcam capture, context repair prompt | Model 1.0 GB plus language model 215 MB. Published error 19.1%. |
| [Auto-AVSR](https://github.com/mpc001/auto_avsr) (Apache 2.0) | Tuning, because it includes training code | Model 955 MB. Published error 20.3%. |
| [USR 2.0](https://github.com/ahaliassos/usr2) (MIT) | Best published accuracy | Models 1.3, 3.8 or 7.1 GB. The largest has 17.6% error. No training code. Its demo picks an NVIDIA GPU or the CPU, never the Mac GPU. |

Published error rates are for recorded talks (the LRS3 test set), **not** silent mouthing at a webcam. Expect worse results at first.

---

# Part 1: the MVP

Command-line scripts only. No app, no Freefall changes, no gaze tracking, no planner model.

## Step 0. Set up the repo

- **Do:** create a Python environment. Add a root `.gitignore` for `recordings/`, `weights/` and `runs/`.
- **Why first:** this repo is **public**, and recordings show Jack's face and voice.
- **Done when:** `git check-ignore recordings/x weights/x runs/x` lists all three paths.

## Step 1. Record the phrases

- **Do:** write a small recorder. It shows a phrase, records it aloud, then records it mouthed. It lets you redo a bad take.
- **Phrases:** 50 commands of about 3 to 6 words. Include look-alike pairs such as "open mail" and "open male", or "close tab" and "close cab", to expose confusions.
- **Save:** full video and audio, plus a list with the phrase, the mode (aloud or mouthed) and the camera settings.
- **Done when:** 100 clips exist, every clip has a face detected, and every mouthed clip has been checked for actual silence.
- **Needs Jack:** camera and microphone permission, and about 10 minutes.

## Step 2. Score the untuned models

- **Do:** run each model on the same clips with one scoring script. Order: Chaplin's model, Auto-AVSR, then the largest USR 2.0.
- **Report:** word accuracy for aloud and mouthed clips separately, seconds per phrase, and peak memory.
- **Done when:** one command rebuilds the results table from the saved clips.
- **Watch for:** 50 phrases is roughly 200 words, so treat gaps of a few points between models as noise. Show an uncertainty range.

## Step 3. Tune to Jack

Skip this step if a model already reaches 75% on mouthed clips.

- **Do:** adapt Auto-AVSR's training code to a small tuning run that updates only part of the model.
- **Test fairly:** split the 50 phrases into 5 groups. Tune on 4, test on the fifth, and rotate. Both takes of a phrase stay in the same group, so the model never sees a test phrase.
- **Compare:** tuning on aloud clips only, against aloud plus mouthed clips.
- **Done when:** every phrase has one score from a model that never trained on it.
- **Risk:** the training code was written for large GPU servers. If it will not run well on this Mac, ask Jack before renting a cloud GPU, because that would send face recordings off the machine.

## Step 4. Pick from known commands

- **Do:** instead of writing free text, score a list of about 100 allowed commands against the lip video and rank them.
- **Why:** choosing from a list is much easier than open reading, and commands are the first use case.
- **Report:** how often the right command is first, and how often it is in the top 3.
- **Also test:** phrases that are *not* on the list. The system must say "not sure" instead of choosing the nearest one.
- **Done when:** both numbers and the false-accept rate come out of the same scoring script.

## Step 5. End-to-end demo, in dry run

- **Do:** hold a key, mouth a command, see the top 3, and pass the choice to Freefall in dry-run mode, so it shows the action but does not click.
- **How to connect:** send the text to Freefall's local brain as an `input.text.append` message.
  - Do not send silent audio through its speech input. Freefall drops recordings with no sound.
  - Do not use `freefall run --text`. It skips the built-in instant commands and needs a planner model.
- **Commands to use:** the ones Freefall runs without a model, such as "scroll down", "next tab", "zoom in" and "open Safari".
- **Done when:** 20 live attempts are logged with the intended command, the result and the time from key release.

## Step 6. Decide

These limits are proposed starting points. Jack can change them **before** Step 2, not after seeing results.

| Result on mouthed clips | Decision |
|---|---|
| 75%+ word accuracy | **Go.** Goal met. Start Part 2. |
| Below 75%, but right command is first 90%+ of the time | **Go, commands only.** Free text waits for a better model. |
| Below both, but right command is in the top 3 at least 90% of the time | **Jack decides.** Usable, but it would ask often. |
| Below all of these | **Stop and rethink.** Try more recordings, better lighting or a second camera before writing any app code. |

Also report speed. Aim for under 1 second from key release to the top 3.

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
| 13. Release | Install guide, privacy page, weight downloads | Licence question below is settled |

**Later ideas:** dictation, webcam gaze tracking, always-on mode, and a second camera. For two cameras, combine each camera's scores instead of stitching the video together.

---

# Open questions

1. **Weight licences.** The code is open, but the weights were trained on research datasets. The LRS2 dataset is limited to non-commercial academic research, and Chaplin's model page lists no licence. Settle this before Step 13.
2. **Speed on this Mac.** Nothing has been run yet. Step 2 answers it.
3. **Other people.** The MVP tests one person, so it says nothing about how well this works for anyone else.
