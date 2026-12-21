# Loops

A loop is a planned cycle: build something, check it, fix it, repeat. Write the loop **before** starting the work.

1. Copy [template.md](template.md) to `step-<number>-<short-name>.md`, using the step number from [PLAN.md](../PLAN.md).
2. Fill in the goal, check and limits.
3. Log every attempt, including failed ones.
4. Finish with a result: passed, failed or stopped.

**Rules**

- The check must be something a program can decide, such as a command that exits 0 or a score above a set limit. "Looks good" does not count.
- Do not change the check to make an attempt pass. If the check is wrong, say so in the log and restart the loop.
- Stop after 3 failed attempts, or when the same failure happens twice. Then leave a message in [comms](../comms/README.md).
- Two loops running at once must not edit the same files.
- A check that needs the camera may be run by a person; the log records exactly what was observed and on which Mac.
