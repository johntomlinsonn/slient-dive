"""Silent Dive MVP: read mouthed commands from a webcam."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / "vendor"
WEIGHTS = ROOT / "weights"
RECORDINGS = ROOT / "recordings"
RUNS = ROOT / "runs"
