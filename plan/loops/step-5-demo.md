# Loop: dry-run demo

- **Plan step:** 5
- **Owner:** Claude, for Jack
- **Status:** code passed; the 20 live attempts need a person

## Goal

Hold a key, mouth a command, see the top 3, and see what Freefall would do.

## Check

- **Command:** `uv run pytest tests/test_freefall.py`
- **Passes when:** it exits 0 against a real Freefall brain, for all 10 demo commands.

## Limits

- **Files it may change:** `src/silent_dive/freefall.py`, `demo.py`, their tests
- **Most attempts:** 3
- **Needs a person for:** 20 live attempts each

## Attempts

| # | What changed | Result | Evidence | Next |
|---|---|---|---|---|
| 1 | Bridge and demo | Passed | 4 tests; "scroll down a page" plans `scroll 640 360 0 612` | Live attempts |

## Result

Release to top 3 took about 0.3 s on an M5 Pro, measured on a 3 s, 1280x720 clip fed in from a file (goal: under 1 s).
Dry run is the only mode the bridge can ask for.
