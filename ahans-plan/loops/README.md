# Loops

A loop is one build-and-measure cycle for a milestone. Write it **before** starting.

1. Copy [template.md](template.md) to `m<milestone>-<short-name>.md`, e.g. `m1-tracking-fps.md`.
2. Fill in the goal, the check and the limits.
3. Log every attempt, failed ones included.
4. Finish with a result: passed, failed or stopped.

**Rules**

- The check is decided by a program: a command that exits 0, or a measured number against a limit set in advance. "Looks good" does not count.
- Manual checks that need a camera are allowed, but the loop says so and records exactly what was observed.
- Do not change the check to make an attempt pass. If the check is wrong, say so in the log and start a new loop.
- Stop after 3 failed attempts, or when the same failure happens twice, and leave a message in [comms](../comms/README.md).
- Two loops running at once must not edit the same files.
