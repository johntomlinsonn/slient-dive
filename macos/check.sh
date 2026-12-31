#!/bin/bash
# Test a release zip in isolation. Reuse the downloads between runs.
set -euo pipefail
cd "$(dirname "$0")/.."
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
swiftc -target arm64-apple-macos15 -swift-version 5 -D APP_TEST macos/main.swift macos/AppCore.swift macos/AppViews.swift macos/Onboarding.swift macos/test.swift src/silent_dive/ui/*.swift -o "$out/AppTest"
"$out/AppTest"
ditto -xk dist/Silent-Dive-arm64.zip "$out"
app="$out/Silent Dive.app"
codesign --verify --deep --strict "$app"
plutil -lint "$app/Contents/Info.plist"
test "$(/usr/libexec/PlistBuddy -c 'Print :LSUIElement' "$app/Contents/Info.plist")" = "true"
mkdir -p "dist/First Run"
cd "dist/First Run"
start="$app/Contents/Resources/start.sh"
# Verify that start.sh refuses to auto-download weights in a fresh folder when not explicitly requested.
empty_run="$out/EmptyRun"
mkdir -p "$empty_run"
if (cd "$empty_run" && /bin/bash "$start" --participant default --no-planner >/dev/null 2>&1); then
    echo "Expected start.sh to require explicit weight choice when weights are missing" >&2
    exit 1
fi
SILENT_DIVE_AUTO_DOWNLOAD_WEIGHTS=1 /bin/bash "$start" --check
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
