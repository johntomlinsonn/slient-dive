#!/usr/bin/env bash
# Record the 150 training requests for p2, all in one sitting (about 15 to 20 minutes).
#
#   scripts/record-train-requests.sh        all 150 requests
#   scripts/record-train-requests.sh 1|2|3  only a third (requests 1-50, 51-100, 101-150), for a short break
#
# Stop with Ctrl-C any time; run the same command again to pick up where you left off (saved takes are kept).
# Mouth each request silently: no whisper, no sound. Hold Space while you mouth it, let go when done.
# Tuning is switched off in this sitting on purpose: it would replace the models the baseline measures.
# Note how the room is lit: silent_dive.tune_requests asks for it as --lighting.
set -euo pipefail
cd "$(dirname "$0")/.."
part="${1:-}"
if [[ -n "$part" && "$part" != "1" && "$part" != "2" && "$part" != "3" ]]; then echo "Usage: $0 [1|2|3]"; exit 2; fi
port=8767
if lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "Port $port is already in use: another recorder is running. Stop it first (it may allow tuning)."; exit 1
fi
if [[ -n "$part" ]]; then
  echo "Part $part of 3 only."; extra=(--part "$part")
else
  echo "All 150 requests in one sitting."; extra=()
fi
echo "Steady light, face fully in view, laptop where you will keep it."
(for _ in $(seq 1 60); do
   curl -s -o /dev/null "http://localhost:$port" && { open -a "Google Chrome" "http://localhost:$port" 2>/dev/null || open "http://localhost:$port"; exit 0; }
   sleep 1
 done) &
exec uv run python -m silent_dive.record --participant p2 --kind trainreq "${extra[@]+"${extra[@]}"}" --session "trq" --port "$port"
