#!/bin/bash
# Film the pebble: macos/motion.sh folder. Writes folder/<light|dark>/<doodle>/<frame>.png, 20 a second.
set -euo pipefail
cd "$(dirname "$0")/.."
folder=$1
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp macos/motion.swift "$work/main.swift"
swiftc -O -target arm64-apple-macos15 -swift-version 5 "$work/main.swift" src/silent_dive/ui/{Doodles,Pebble,PebbleMotion}.swift -o "$work/film"
rm -rf "$folder/light" "$folder/dark"
"$work/film" "$folder"
