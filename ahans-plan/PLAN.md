# Silent Dive — project plan

As of 2026-12-21. Ahan's plan, written to be merged with [jacks-plan](../jacks-plan/PLAN.md). Working files: [README](README.md).

## Vision and scope

Silent Dive turns silently mouthed words, seen by a webcam, into text or commands that a user confirms before anything runs. It is an open-source, local-first desktop app for macOS and Windows, with a computer-use agent (FreeFall is one candidate, not yet chosen) for acting on the computer.

**First version:** recognise a small fixed set of silently mouthed commands on the developer's own machine, with measured accuracy, latency and false activations.

**Later:** short sentences and open-ended visual speech recognition using a pretrained model (Auto-AVSR is the first candidate), then confirmed computer actions through FreeFall.

**Honest limits we plan around:**

- A camera sees only visible movement. It does not measure internal speech muscles or read thoughts.
- Different sounds can look the same on the lips (for example p, b and m), so some ambiguity is permanent. Command phrases are chosen to look different.
- How subtle a user's movements can be is an open research question we will measure, not a promise.
- Nothing is executed from an unconfirmed prediction.

**Out of scope for now:** audio input, invisible articulation, cloud processing, training a large speech model from scratch.

## Decisions made so far

These were chosen on 2026-12-21 and can be revisited when the two plans are merged.

| Area | Decision | Why |
| --- | --- | --- |
| Language | Python 3.12 (fall back to 3.11 if MediaPipe lacks wheels) | OpenCV, MediaPipe and PyTorch all ship Python wheels |
| Environment | uv with a committed lockfile | One `uv sync`, same commands on macOS and Windows |
| Milestone 1 UI | OpenCV window with keyboard shortcuts | Least code; PySide6 once the pipeline works |
| Face and mouth tracking | MediaPipe Face Landmarker (to be evaluated) | Runs locally on CPU, gives 478 face landmarks including the lips |
| Saved clips | Raw MP4 + per-frame mouth landmarks (.npz) + JSON metadata | Preprocessing can change later without re-recording |
| Recordings | Stay on each person's machine, never in git | Face video is sensitive; share models and metrics instead |
| Code license | MIT | Simple and permissive; weights and datasets checked separately |
| Git workflow | Feature branches and pull requests, partner reviews | Keeps `main` working |
| Work split | Not fixed yet; code is organised so it can split cleanly | See Work split |
| Hardware | Apple Silicon Macs for both of us; PyTorch uses the MPS backend | Windows support comes at the release milestone, tested on borrowed or CI machines |
| First command set | open notes, start recording, stop recording, send message, clear text, plus idle | Starting point; start/stop recording differ only in the first word, so confusion between them is checked first |
| Computer-use agent | Not chosen; FreeFall is a candidate | The action layer is an allow-list plus a swappable adapter |
| Timeline | No deadline; milestones are ordered, not dated | |

## Architecture

The system is a pipeline with one hard boundary: everything left of the confirmation step only *suggests*; only a confirmed prediction reaches FreeFall.

```
 Webcam ──► Capture ──► Face/mouth tracking ──► Window buffer ──► Recogniser ──► Prediction message
 (OpenCV)   (frames,    (MediaPipe landmarks,   (last N frames)   (GRU on          │
            recording)   tracking status)                          landmarks;       ▼
                │                                                   Auto-AVSR      Confirmation UI
                ▼                                                   later)         (confirm / correct / reject)
          Clip store (local, git-ignored)                                           │ confirmed only
          raw MP4 + landmarks.npz + meta.json                                       ▼
                │                                                                Action layer
                ▼                                                                (allow-list → agent adapter)
          Training + evaluation scripts
```

**Perception / action contract.** Perception emits one message per prediction; the action side never sees video.

```json
{
  "type": "command",
  "label": "open notes",
  "confidence": 0.82,
  "alternatives": [["clear text", 0.11]],
  "tracking_ok": true,
  "window_start_ms": 1734800000000,
  "window_end_ms": 1734800001500,
  "model": "gru-landmarks-v1"
}
```

`type` is `"command"`, `"text"` or `"none"` (idle). A prediction with `tracking_ok: false` is shown as unreliable and cannot be confirmed.

**Proposed layout:**

```
silent_dive/
  capture/      camera access, recording, clip writer
  tracking/     MediaPipe wrapper, mouth landmark extraction, status
  data/         collection tool, clip browser, dataset loading
  models/       preprocessing + model + its expected input format, together
  eval/         metrics, confusion matrix, latency, reports
  ui/           OpenCV app now, PySide6 later, confirmation screen
  actions/      allow-list and agent adapter (FreeFall candidate)
scripts/        train.py, evaluate.py, record.py
data/           local recordings (git-ignored)
```

Each folder is replaceable on its own: a different tracker or model only has to keep the same inputs and outputs.

## Milestones

Each milestone ends with something we can run and a number we have measured. There is no deadline, so milestones are ordered, not dated.

1. **Webcam and mouth tracking**
    - Builds: live preview, mouth landmarks drawn on the face, a visible tracking status (tracking / lost / no face), a clear recording indicator, `r` to start and stop a clip, `q` to quit.
    - Done when: the camera opens on our machines, the mouth stays tracked through a 2-minute session, and clips save only when asked.
    - Measure: frames per second, share of frames with tracking lost.
2. **Data collection**
    - Builds: a tool that shows a target phrase, counts down, records a clip and saves it with label, participant and session; a browser to replay and delete clips.
    - Done when: each of us has recorded at least 3 sessions on different days, idle clips included.
    - Measure: clips per class per session, share of clips dropped for tracking loss.
3. **Offline command recognition**
    - Builds: preprocessing (landmark sequences first, mouth crops second), a GRU baseline in PyTorch, training split by session.
    - Done when: a saved clip runs through the whole pipeline and its prediction is compared with its label.
    - Measure: accuracy on a held-out session, per-class accuracy, confusion matrix, false activations on idle clips.
4. **Live recognition**
    - Builds: sliding windows over the live camera feed, a prediction shown on screen, confirm / correct / reject before anything happens.
    - Done when: a user mouths a trained phrase and sees the prediction; idle behaviour is measured.
    - Measure: end-to-end latency (mouth closes to prediction shown), false activations per minute of idle use.
5. **Computer actions through an agent (FreeFall candidate)**
    - Builds: a confirmed command or text is handed to the agent from a fixed list of allowed actions, through an adapter so the agent can be swapped.
    - Done when: a confirmed command performs its action, and a rejected one performs nothing.
    - Measure: actions completed correctly, any action taken without confirmation (target: zero).
6. **Sentence recognition research**
    - Builds: an evaluation of a pretrained visual speech model (Auto-AVSR first) on genuinely silent clips.
    - Done when: a reproducible evaluation exists with a clear verdict on whether it is a useful base.
    - Measure: word error rate, separately for clearly articulated and subtle speech.
7. **Cross-platform release**
    - Builds: packaged app for macOS and Windows, camera-permission guides, README with demo, architecture, limits and measured results.
    - Done when: someone else follows the instructions and runs the supported workflow on both platforms.

FreeFall work can start in parallel with milestone 2 using typed (fake) predictions, so it does not wait for recognition.

## Work split and git workflow

The work divides into two halves joined by the prediction message, so two people can build in parallel. Who takes which half is not decided yet.

| Half | Owns | Can start with |
| --- | --- | --- |
| Perception (camera to prediction) | Capture, MediaPipe tracking, preprocessing, model training, live inference, sentence-model research | Milestone 1 |
| Data and action (prediction to confirmed action) | Collection tool, clip browser, evaluation harness, confirmation UI, FreeFall integration, packaging | Evaluation harness and confirmation UI using fake predictions |
| Shared | Recording sessions, choosing the phrase set, reviewing each other's PRs, license checks | Day 1 |

**Order of work:**

1. Together: repo skeleton, the prediction message format, `.gitignore`, PR conventions.
2. Perception builds Milestone 1. Data and action builds the evaluation harness and confirmation UI against fake predictions, and studies FreeFall.
3. Data and action builds the collection tool on top of the capture module. Both record sessions.
4. Perception trains models; the harness scores them. Real predictions are wired to the confirmation UI and FreeFall.
5. Live end-to-end run, then sentence research and packaging in parallel.

**Git:** `main` always runs. Each change goes on a branch (`m1-capture`, `m2-collector`), opens a pull request, and the other person reviews it before merge. Recordings, model weights and `.env` files are never committed.

## Data, privacy and consent

- The camera is off until the user starts the app, and the window always shows whether it is on and whether it is recording.
- Recording starts and stops only on an explicit key press or button; there is no background capture.
- Everything stays on the local machine. Nothing is uploaded by the app.
- `data/` is git-ignored. Each clip is a folder (`data/<participant>/<session>/<clip_id>/`) with `video.mp4`, `landmarks.npz` and `meta.json`, so deleting a clip deletes one folder.
- `meta.json` holds: label, participant id (a pseudonym, not a name), session id, timestamp, camera resolution and fps, lighting note, articulation style (clear / subtle), app version.
- Each participant records only themselves. Sharing face video between partners needs written consent and a private storage place, decided later.
- The clip browser lets a user replay and delete any clip, and delete a whole session.

## Evaluation plan

- **Split by session, never by clip.** Clips from one sitting look alike; mixing them between train and test inflates accuracy.
- **Personal model:** train on a person's sessions 1..N-1, test on session N, rotate.
- **Cross-person model:** train on one partner, test on the other. With two people this is a first check only, not a general result.
- **Commands:** overall and per-class accuracy, confusion matrix, false activations on idle clips (idle predicted as a command), and rejection rate.
- **Live:** latency from end of mouthing to prediction shown, false activations per minute of idle use, both with the hardware, camera and lighting written down.
- **Sentences:** word error rate on held-out silent clips with reference transcripts, clear and subtle articulation reported separately.
- **Baseline to beat:** chance level for the command set and a "always predict idle" baseline, so numbers have context.
- Every result in the README states how it was measured; nothing is claimed before it is measured.

## Risks

| Risk | Effect | Mitigation |
| --- | --- | --- |
| Phrases look too similar on the lips | Low accuracy that no model fixes | Pick phrases with different mouth shapes; check with the tracking overlay before collecting much data |
| Too little data (two people) | Overfitting, misleading accuracy | Session-based splits, simple models, landmark features before pixels |
| Lighting, angle, beard, glasses | Tracking loss, accuracy drop | Record varied conditions; show tracking status; reject windows with tracking loss |
| Silent mouthing is smaller than spoken | Pretrained speech models do worse | Evaluate clear and subtle articulation separately |
| Idle movements (chewing, smiling) trigger commands | False activations | Idle class in training, confidence threshold, confirmation step |
| Computer agent acts on a wrong prediction | Unwanted actions on the user's machine | Confirmation required, allow-list of actions, no free-form agent prompts at first |
| Licenses on weights and datasets (Auto-AVSR, GRID, LRS3) | Cannot ship or use commercially | Check code, weights and data licenses separately before relying on them |
| macOS / Windows camera permissions | Setup fails for new users | Document permission steps per platform; clear error when the camera is blocked |

## Open questions and merging the two plans

**Open questions:**

- Who takes perception and who takes data and action?
- Which computer-use agent: FreeFall or another? Needs a link, how it is controlled (API, CLI or MCP) and its license.
- Do start recording / stop recording look too alike? Replace one if the confusion matrix says so.
- Where do we test Windows, since we both develop on Apple Silicon Macs?
- Will we ever share recordings, and under what written consent?

**How to merge with the partner's plan:**

1. Put both plans side by side, section by section (same headings help).
2. Where they agree, keep one version.
3. Where they differ, list the difference in a "Decisions to settle" table with both options and pick one together.
4. Anything only one plan covers goes in, marked with who proposed it.
5. Commit the merged plan through a pull request both of us approve.
