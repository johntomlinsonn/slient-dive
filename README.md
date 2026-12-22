# Silent Dive

Hold a key, mouth a command without making a sound, and an AI agent does it on your Mac.

**Status: MVP, run from the command line, with web pages for recording and trying it.** It answers one question: can an open lip-reading model understand silent commands well enough to be useful? The plan is in [plan/PLAN.md](plan/PLAN.md). Freefall runs in dry-run mode, so nothing is clicked.

Needs an Apple silicon Mac, [uv](https://docs.astral.sh/uv/) and about 12 GB of disk.

## Set up

```bash
scripts/setup.sh
```

This fetches the pinned upstream code and the model weights. Two of the weights sit on Google Drive, which often refuses with "quota used up". Everything except those two models works without them. If it refuses, run the script again later, or open the file in a browser where you are signed in to Google and save it yourself:

- [Auto-AVSR](https://drive.google.com/file/d/1r1kx7l9sWnDOCnaFHIGvOtzuhFyFA88_/view) as `weights/auto_avsr.pth` (1 GB): the second model of the browser demo.
- [USR 2.0](https://drive.google.com/file/d/1LzFOTYu45zCLOHGVLQt7pMGjw6jmmo9Y/view) as `weights/usr2_huge.pth` (7 GB): optional, only compared in the results table.

## Try it in the browser

```bash
uv run python -m silent_dive.web
```

Open http://localhost:8766, turn the camera on, hold Space and mouth a phrase. The page shows what it read, the closest of 100 commands, and the full list. It runs on this Mac, records no sound and saves nothing. After tuning (below), add `--participant p1`: two models tuned to you then read together.

Already tuned before the second model was added? Run `uv run python -m silent_dive.tune --participant p1 --only-helper` (about 2 minutes).

## Find out how well it reads you

Use a pseudonym such as `p1`. Recordings stay in `recordings/` on this Mac and are git-ignored.

1. Record in the browser (about 15 minutes). Run this, open http://localhost:8767, turn the camera on, and allow the camera and microphone. Then hold Space for each phrase. Stop and rerun any time: it resumes.
   ```bash
   uv run python -m silent_dive.record --participant p1
   ```
2. On another day or in another sitting, record the 10 baseline commands again:
   ```bash
   uv run python -m silent_dive.record --participant p1 --kind classifier
   ```
3. Tune to you, always testing on phrases the model never trained on (about 25 minutes, no recordings leave the Mac). Press **Start tuning** on the recording page, or run:
   ```bash
   uv run python -m silent_dive.tune --participant p1
   ```
4. Build the results table, untuned and tuned, in `runs/results.md`:
   ```bash
   uv run python -m silent_dive.score --participant p1 --lighting "desk lamp, evening"
   ```
5. Compare with the small landmark model (needs both sittings):
   ```bash
   uv run python -m silent_dive.baseline --participant p1
   ```
6. Try it live, 20 attempts, dry run:
   ```bash
   uv run python -m silent_dive.demo --participant p1
   ```

Review or delete clips with `uv run python -m silent_dive.browse --help`.

## Development

`uv run pytest` runs the tests. They need `scripts/setup.sh` but no camera or microphone.

## Licences

Our code is MIT. Upstream code keeps its own licence (Freefall, Chaplin and USR 2.0: MIT; Auto-AVSR and ESPnet: Apache 2.0). **The model weights were trained on research datasets, some limited to non-commercial academic use.** They are not part of this repo; check their terms before you use them.
