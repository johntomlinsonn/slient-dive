#!/bin/bash
# Render PNG previews of the Quiet Ink status bar app windows: macos/app_gallery.sh [folder]. DARK=1 for dark mode.
set -euo pipefail
cd "$(dirname "$0")/.."
folder=${1:-${TMPDIR:-/tmp}/silent-dive-app-gallery}
mkdir -p "$folder"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp macos/app_gallery.swift "$work/main.swift"
swiftc -target arm64-apple-macos15 -swift-version 5 "$work/main.swift" macos/AppCore.swift macos/AppViews.swift macos/Onboarding.swift src/silent_dive/ui/*.swift -o "$work/app_gallery"
"$work/app_gallery" "$folder"
echo "$folder"
