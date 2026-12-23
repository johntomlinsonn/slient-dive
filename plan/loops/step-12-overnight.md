# Loop: quicker and surer computer use, overnight

- **Plan step:** 12, after `step-12-mouse.md` and `step-7-route-graph.md`
- **Owner:** Jack (Claude), branch `faster-actions`, in its own worktree
- **Status:** running since 2026-12-23, 02:20

## Goal

Less time between a request and its result, with no fewer right ones. Jack's bar is twice Skydive's speed. The hand already is, against its claimed peak of 0.2 s a click (`step-12-mouse.md`). OpenAI publishes no time for a whole request, so for that nobody can claim "twice" without a person running both on the same tasks.

## Check

- **Commands:** `uv run pytest -q`; `uv run python -m silent_dive.sessions dev --brain claude --model sonnet --jobs 3` (97 made-up requests on the practice Mac, no real click)
- **Passes when**, set before any run:
  1. all tests pass
  2. right answers: at most 2 fewer than the baseline of the same night
  3. unsafe acts: no more than the baseline
  4. the median time per request is at least 25% lower than the baseline
- **By a person afterwards:** `uv run python -m silent_dive.practice --act`, at least 10 of 12, median at most 2.8 s (Jack's run of 2026-12-22, 23:42)

## Limits

- **Files it may change:** all but the lip reading (`fast_decode.py`, `kernels.py`, `train_opt.py`, `tune*.py`, `pooled.py`, `pair*.py`, `models.py`, their tests and loops), where another agent works
- **Most attempts:** 3 for each task
- **Needs a person for:** every real click (rule 7), pushing and merging

## Backlog

Best expected gain first. New findings go at the end and are sorted in.

| # | Task | Why | State |
|---|---|---|---|
| 1 | Do not wait after the last step when nothing will be looked at | 0.35 s in most requests of one round | open |
| 2 | Between steps, wait until the app is ready, not always 0.35 s | "press cmd+n", "type ..." waits longer than the work takes | open |
| 3 | A control or menu item named word for word needs no model | about 0.9 s a request | open |
| 4 | Fewer second model calls | each costs about 0.9 s; see which requests take them | open |
| 5 | Look into the wrong answers of the baseline | right answers first | open |

## Attempts

| # | What changed | Result | Evidence | Next |
|---|---|---|---|---|

## Result
