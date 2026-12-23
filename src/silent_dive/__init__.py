"""Silent Dive MVP: read mouthed commands from a webcam."""

import os
from pathlib import Path

ROOT = Path(os.environ.get("SILENT_DIVE_HOME", Path(__file__).resolve().parents[2]))
VENDOR = ROOT / "vendor"
WEIGHTS = ROOT / "weights"
RECORDINGS = ROOT / "recordings"
UNREVIEWED = "unreviewed"  # live takes wait in this folder of RECORDINGS, one level too deep for list_clips to see
RUNS = ROOT / "runs"
