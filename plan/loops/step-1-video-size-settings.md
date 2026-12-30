# Loop: video size settings

- **Plan step:** 1
- **Owner:** Ahan (Claude)
- **Status:** running

## Goal

`save_clip` sets the video size without PyAV's deprecated stream settings, and the saved video does not change.

## Check

- **Command:** `uv run --frozen pytest -q -W "error:VideoStream:DeprecationWarning" tests/test_clip.py`
- **Passes when:** it exits 0, the full `uv run --frozen pytest -q` passes, and the same frames still save as a video of the same size and pixel format.

## Limits

- **Files it may change:** `src/silent_dive/clip.py` and this file
- **Most attempts:** 3
- **Needs a person for:** nothing

## Attempts

| # | What changed | Result | Evidence | Next |
|---|---|---|---|---|

## Result

Not finished yet.
