#!/bin/bash
# Test a release zip in isolation. Reuse the downloads between runs.
set -euo pipefail
cd "$(dirname "$0")/.."
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
swiftc -D DOCK_TEST macos/main.swift macos/test.swift -o "$out/DockTest"
"$out/DockTest"
ditto -xk dist/Silent-Dive-arm64.zip "$out"
app="$out/Silent Dive.app"
codesign --verify --deep --strict "$app"
plutil -lint "$app/Contents/Info.plist"
mkdir -p "dist/First Run"
cd "dist/First Run"
start="$app/Contents/Resources/start.sh"
/bin/bash "$start" --check
# An artificial, empty scene must never trigger an action.
.venv/bin/python - <<'PY'
import av
import numpy as np
with av.open("blank.mp4", "w") as video:
    stream = video.add_stream("mpeg4", rate=25)
    stream.codec_context.width = stream.codec_context.height = 128
    for _ in range(25):
        frame = av.VideoFrame.from_ndarray(np.zeros((128, 128, 3), dtype=np.uint8), format="rgb24")
        video.mux(stream.encode(frame))
    video.mux(stream.encode())
PY
/bin/bash "$start" --participant default --no-planner --replay blank.mp4 | tee "$out/result"
grep -q 'could not see your face' "$out/result"
