# Agent knowledge

Read this first, then [PLAN.md](../PLAN.md). Work only on the current step of the plan.

## Rules

1. **This repo is public.** Never commit recordings, mouth crops, model weights, keys or personal details.
2. **Recordings stay on Jack's Mac.** Uploading them anywhere needs Jack's yes first.
3. **Reuse before writing.** Check the repos listed in the plan. Keep their licence notices when copying code.
4. **Never test on training phrases.** Both takes of a phrase stay on the same side of the split.
5. **Do not move the goalposts.** Pass limits are set before a run. Only Jack changes them.
6. **Real clicks need a yes.** Use Freefall in dry-run mode unless Jack says otherwise.
7. **Report what happened,** including failures and skipped checks.

## How to work

1. Check [comms](../comms/README.md) for open messages.
2. Look for a [skill](../skills/README.md) that covers the task.
3. Write a [loop](../loops/README.md) before building or testing.
4. When done, record the result in the loop, and add anything reusable below or as a skill.

## Facts we have learned

Add one line each, with the source. Fix or remove lines that turn out to be wrong.

- Freefall drops recordings with no sound, so mouthed input must go in as text. (`heard_speech` in `src/freefall/audio/utterance.py`, commit `67d3757`)
- Freefall's instant commands run in its brain session, not in `freefall run`. (`src/freefall/server/session.py`, same commit)
- USR 2.0 has no training code. Auto-AVSR does. (both repos, 2026-12-21)
- USR 2.0's demo uses an NVIDIA GPU or the CPU, so using the Mac GPU needs a change. (`demo.py`, commit `e9e9c94`)
