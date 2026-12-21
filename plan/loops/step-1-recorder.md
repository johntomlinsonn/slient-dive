# Loop: recorder and clip browser

- **Plan step:** 1
- **Owner:** Claude, for Jack
- **Status:** code passed; recording needs Jack and Ahan

## Goal

Record every phrase aloud and mouthed, refuse bad takes, and review or delete clips.

## Check

- **Command:** `uv run pytest tests/test_record.py tests/test_clip.py`
- **Passes when:** it exits 0, including: a silent mouthed take is saved, a voiced one is refused.

## Limits

- **Files it may change:** `src/silent_dive/record.py`, `browse.py`, `clip.py`, `track.py`, their tests
- **Most attempts:** 3
- **Needs a person for:** camera and microphone permission, and the recording itself

## Attempts

| # | What changed | Result | Evidence | Next |
|---|---|---|---|---|
| 1 | Recorder, browser, clip format | Passed | 12 tests, fake camera and microphone | Real recording |

## Result

Not yet seen with a real camera: frame rate at 720p, the 12 dB silence margin, sound and picture in step.
