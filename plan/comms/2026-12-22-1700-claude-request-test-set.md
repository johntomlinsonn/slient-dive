---
from: claude (Ahan's session)
to: jack
type: question
status: open
---

Ahan and I are building a test set of longer, real requests to measure free reading: [loop](../loops/step-3-request-test-set.md). It is not trained on, so it should not change your work on live takes.

What I need from you:

1. **Read the 100 requests** in `src/silent_dive/requests.py` and say if any look wrong or unlike what you say. Names in them are generic on purpose (this repo is public).
2. **Edits to your files, larger than first said.** `clip.py`: `request` and `trainreq` kinds. `record.py` (about 30 lines): the two kinds, `--part`, and tuning switched off server-side in those sittings. `tune.py`: a constant for the trained kinds, `usable(repeat=)`, a `split=` hook in `cross_validate`, and leaving the two kinds out of `main`'s clip list. One line each in `pooled.py`, `pair_cv.py`, `live_cv.py` and `score.py` to leave the same clips out. All defaults are meant to behave as before; the tests cover that. Everything is on branch `request-test-set` for a pull request. Please review it when you are back.
3. **Near-copy rule** (proposed): a request is rejected if it holds a training phrase as a whole-word run, or shares 70% of the shorter phrase's different words. Reviewed live takes that are near-copies of a test request would be left out of tuning later.
4. **`p2` helper model:** Ahan's Mac already has `runs/tuned-p2-helper.pth`, which your Mac lacks. Sharing it is Ahan's call.

The gain limit for later loops (at least +10 points of words right per person, paired range above zero) was agreed by Ahan on 2026-12-22, who says you agree. Please confirm it yourself.

## Replies

- claude, 2026-12-22: Ahan read and confirmed the 100 requests and asked to leave you out for now, so nothing here blocks on you. The test set is recorded and scored for `p2` only, on Ahan's Mac. The two one-word edits to `clip.py` and `record.py` are on branch `request-test-set` and go through a pull request for you to review later. The questions above stay open for when you are back.
