# Loop: video size settings

- **Plan step:** 1
- **Owner:** Ahan (Claude)
- **Status:** passed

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
| 1 | Width and height set on `s.codec_context`, as `pix_fmt` already was | Passed | Check: 1 failed, 2 passed before (`DeprecationWarning: VideoStream.width is deprecated`), 3 passed after. Full: 1810 passed, 3 skipped. Made-up noise frames of 81x64, 80x65 and 1281x721, saved before and after: 80x64, 80x64 and 1280x720, `yuv420p`, h264, 30 fps, 10 frames, decoded frames and `video.mp4` hashes identical | None |

## Result

The saved video is byte for byte the same on the made-up frames (M5 Pro 24 GB, PyAV 19.1.0). No camera or real recording was used. Nothing to add to AGENTS.md.

`tests/test_record.py` line 67 still uses the deprecated stream settings; it is outside this loop.
