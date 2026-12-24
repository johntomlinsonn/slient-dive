#!/bin/bash
# Draw every state of the overlay without a camera or a session: macos/gallery.sh [folder]. DARK=1 draws it in dark mode.
# The terminal needs Screen Recording.
set -euo pipefail
cd "$(dirname "$0")/.."
folder=${1:-${TMPDIR:-/tmp}/silent-dive-gallery}
mkdir -p "$folder"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp macos/gallery.swift "$work/main.swift"
swiftc -target arm64-apple-macos15 -swift-version 5 "$work/main.swift" src/silent_dive/ui/*.swift -o "$work/gallery"
"$work/gallery" "$folder"
echo "$folder"
