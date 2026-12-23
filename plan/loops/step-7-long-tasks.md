# Step 7 long tasks
Owner Codex. Passed.

Goal: resume after human input and timed or conditional waits, track elapsed time and avoid false completion.
Check: .venv/bin/python -m pytest tests/test_recipe.py tests/test_live.py tests/test_panel.py must exit 0 with new fake-panel tests.
Limits: three attempts, stop on repeated failure. Planner, live panel, tests and docs only. Real actions require a person.
## Attempts
1. Sandbox aborted during PyTorch import before test collection. Retried outside the sandbox with fake panels. All 367 focused tests passed. Review found shortcut routing and slow page loads also need coverage.
2. Added shortcut routing, slow browser polling and outstanding checklist checks. Expanded suite passed (563 passed, one exam skip).
3. Added combined question, wait and resume coverage and continued after drawing or pointing with parts left. Full .venv/bin/python -m pytest -q -rs --disable-warnings on the development Mac outside the sandbox passed (1181 passed, one intentional exam skip, 643 warnings). No real-action session or live provider run.

## Result
Passed with fake panels and clocks. See README.md for user controls and limits. Waits are in-session only and condition checks rely on the planner interpreting the refreshed screen.
