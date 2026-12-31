#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
version=$(awk -F'"' '/^version = / {print $2; exit}' pyproject.toml)
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
app="$out/Silent Dive.app"
bin="$app/Contents/MacOS"
res="$app/Contents/Resources"
mkdir -p "$bin" "$res/src/silent_dive" "$out/App.iconset" dist
uvroot=$(brew --prefix uv)
cp "$uvroot/bin/uv" "$bin/"
cp "$uvroot/LICENSE-MIT" "$res/uv-LICENSE-MIT"
cp LICENSE pyproject.toml uv.lock macos/start.sh macos/weights.sha256 "$res/"
cp src/silent_dive/*.py "$res/src/silent_dive/"
swift macos/icon.swift "$out/App.iconset"
iconutil -c icns "$out/App.iconset" -o "$res/App.icns"
cat > "$app/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>com.johntomlinsonn.SilentDive</string>
<key>CFBundleName</key><string>Silent Dive</string>
<key>CFBundleExecutable</key><string>SilentDive</string>
<key>CFBundleIconFile</key><string>App</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>$version</string>
<key>CFBundleVersion</key><string>$version</string>
<key>LSMinimumSystemVersion</key><string>15.0</string>
<key>LSUIElement</key><true/>
<key>NSCameraUsageDescription</key><string>Read your lips while you hold right Option. Deactivate to turn off the camera.</string>
<key>NSMicrophoneUsageDescription</key><string>Check that your practice phrases are mouthed without sound, while you record them.</string>
<key>NSAppleEventsUsageDescription</key><string>Carry out your commands in other Mac apps.</string>
</dict></plist>
PLIST
cp src/silent_dive/panel.swift "$out/main.swift"  # of several files, Swift runs only the one with this name
swiftc -target arm64-apple-macos15 -O -swift-version 5 "$out/main.swift" src/silent_dive/ui/*.swift -o "$bin/panel"
swiftc -target arm64-apple-macos15 -O -swift-version 5 macos/main.swift macos/AppCore.swift macos/AppViews.swift macos/Onboarding.swift src/silent_dive/ui/*.swift -o "$bin/SilentDive"
codesign --force --sign - "$bin/panel"
codesign --force --sign - "$bin/uv"
codesign --force --sign - "$app"
codesign --verify --deep --strict "$app"
ditto -c -k --keepParent --norsrc "$app" dist/Silent-Dive-arm64.zip
