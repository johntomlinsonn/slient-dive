# Step 7 route graph
Owner Codex / Antigravity. Passed.
Goal: have the planner build an in-session task graph of work milestones with verification tests, conditional branches, and bounded retry loops while keeping the repeated navigation guard.
Check: .venv/bin/python -m pytest tests/test_recipe.py tests/test_memory.py tests/test_live.py exits zero including graph branch, retry, validation, completion, safety, and navigation guard tests.
Limits: three attempts, stop on repeated failure. Fake screens only. Recipe, task graph, tests and docs.
## Attempts
User clarification before building: graph nodes represent planned work. Replace mixed-route check with graph branch, retry, validation and completion tests. Keep existing repeated navigation guard.
1. Upgraded `src/silent_dive/task_graph.py` with forward conditional `branches` and `next` edges, reachability validation, prior-evidence preservation across retries, and bounded retry loops (at most 2 retries per node). Fixed `recipe.py` integration (stale `wait_notice`, node-transition reset of duplicate-step and per-node state, `kept["asked"]` preservation across `approved.clear()`, graph-aware repeated-route prompt, and `first_question()` skipping graph/multi-part requests). Added 20 tests in `tests/test_recipe.py` covering graph validation, branching, branch-switching on retry, retry limits, mixed/invalid graph rejection, safety checks, wait/ask inside a graph, opt-in mid-task graphs, and the navigation guard.
2. Verified on Jack's development Mac outside the sandbox (sandbox blocks `/Users/jack/Applications` and `~/.lmstudio`):
   - Focused new tests inside sandbox: `.venv/bin/python -m pytest tests/test_recipe.py -k "task_graph or needs_graph" -q` -> 19 passed (before adding branch-switch unit test).
   - Full suite outside sandbox: `.venv/bin/python -m pytest -q -rs --disable-warnings` -> 1205 passed, 1 intentionally skipped (`tests/test_tasks.py:72: the exam is not looked at`), 643 warnings in 80.21s.
## Result
Passed with fake panels and clocks. No real-action session or live AI provider run was performed. Task graphs remain in-session only.
