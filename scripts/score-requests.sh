#!/usr/bin/env bash
# Score p2's request recordings with the readers in use today, then print the baseline table.
#
#   scripts/score-requests.sh "sitting 1: window light on the left; sitting 2: lamp only, glasses off"
#
# Run it after both sittings (100 takes). It reads every clip twice (Chaplin alone, then Chaplin with Auto-AVSR),
# about 2 s per clip per reader, and writes runs/requests-baseline.md. Nothing leaves this Mac.
# Safe to run again: a reader whose saved readings already cover every take is skipped. If a file covers a different
# number of takes (an early run), the script stops and says so: move it aside (mv), then run it again.
set -euo pipefail
cd "$(dirname "$0")/.."
lighting="${1:?Say how the room was lit at each sitting, in quotes}"
takes=$(uv run python - <<'PY'
from silent_dive.clip import list_clips
print(sum(c.meta["kind"] == "request" for c in list_clips(participant="p2")))
PY
)
if [[ "$takes" -lt 100 ]]; then
  echo "Only $takes of 100 request takes are recorded for p2. Finish both sittings first."; exit 1
fi
for reader in chaplin pair; do
  file="runs/requests-readings/p2-$reader.json"
  if [[ -f "$file" ]]; then
    saved=$(uv run python -c "import json,sys; print(len(json.load(open(sys.argv[1]))['clips']))" "$file")
    if [[ "$saved" -eq "$takes" ]]; then echo "$reader: already scored ($saved takes), skipped."; continue; fi
    echo "$file holds $saved takes, but $takes are recorded. Move it aside (mv $file $file.old) and run again."; exit 1
  fi
  uv run python -m silent_dive.requests --participant p2 --reader "$reader" --lighting "$lighting"
done
uv run python -m silent_dive.requests --merge
echo; echo "Result: runs/requests-baseline.md"
