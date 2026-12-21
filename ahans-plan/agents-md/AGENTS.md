# Agent knowledge

Read this first, then [PLAN.md](../PLAN.md). Work only on the current milestone.

## Rules

1. **The repo is public.** Never commit recordings, landmarks from real people, model weights, keys or personal details. `data/`, `weights/` and `runs/` are git-ignored.
2. **Recordings stay on the machine they were made on.** Each person records only themselves. Moving or uploading face video needs that person's explicit yes.
3. **The camera is visibly on or off.** No background capture; recording starts and stops only on an explicit action.
4. **Nothing runs unconfirmed.** A prediction is a suggestion. Only a confirmed prediction may reach the action layer, and only actions on the allow-list.
5. **Split by session.** Clips from one recording session never appear on both sides of a train/test split.
6. **Measure before claiming.** Every number in a README or report says how, on what hardware and under what conditions it was measured. Pass limits are set before a run and not changed after.
7. **Check licenses separately** for code, model weights and datasets before relying on them.
8. **Report what happened,** including failures and skipped checks.

## How to work

1. Check [comms](../comms/README.md) for open messages.
2. Look for a [skill](../skills/README.md) that covers the task.
3. Write a [loop](../loops/README.md) before building or measuring.
4. When done, record the result in the loop, and add lasting facts below or as a skill.

## Facts we have learned

One line each, with its source (file and commit, URL, or loop). Fix or remove lines that turn out to be wrong.

- (none yet)
