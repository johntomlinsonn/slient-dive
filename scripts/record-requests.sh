#!/usr/bin/env bash
# Record half of the request test set for p2, one sitting per half, on different days.
#
#   scripts/record-requests.sh 1     first 50 requests (sitting 1)
#   scripts/record-requests.sh 2     last 50 requests (sitting 2, another day)
#
# Quit with Ctrl-C any time; run the same command again to pick up where you left off.
# Mouth each request silently: no whisper, no sound. Hold Space while you mouth it, let go when done.
# Tuning is switched off in this sitting on purpose: it would replace the models the baseline measures.
# Write down how the room was lit, for each sitting: scripts/score-requests.sh asks for both at the end.
set -euo pipefail
cd "$(dirname "$0")/.."
part="${1:-}"
[[ "$part" == "1" || "$part" == "2" ]] || { echo "Usage: $0 1|2"; exit 2; }
port=8767
if lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "Port $port is already in use: another recorder is running. Stop it first (it may allow tuning)."; exit 1
fi
echo "Sitting $part of 2. Steady light, laptop in the same place as last time, face fully in view."
(for _ in $(seq 1 60); do
   curl -s -o /dev/null "http://localhost:$port" && { open -a "Google Chrome" "http://localhost:$port" 2>/dev/null || open "http://localhost:$port"; exit 0; }
   sleep 1
 done) &
exec uv run python -m silent_dive.record --participant p2 --kind request --part "$part" --session "req$part" --port "$port"
