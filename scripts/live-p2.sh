#!/usr/bin/env bash
# Run Silent Dive live for p2, for real (not a dry run): it presses keys and opens apps and pages in the app in front.
#
#   scripts/live-p2.sh             known commands only (shortcuts, apps, pages, volume), no planner model
#   scripts/live-p2.sh --planner   full computer use: the planner types and moves the mouse (the brain .env picks;
#                                  local needs oMLX + Qwen, ~16 GB)
#
# Both use the opt-in command set too (--more-commands: pause music, desktops, settings, more sites and shortcuts).
# Set FEWER=1 for the default list only.
# Set SAVE=1 to keep the video of each request on this Mac (--save-takes), then say what each one was:
#   uv run python -m silent_dive.browse review p2
# Set FAST=1 for fewer questions, less safe (--no-trust-checks).
# Set HEADLESS=1 to skip the macOS status bar app and run directly in Terminal.
# Set SETUP=1 to open the provider chooser window on startup.
# Without --planner it also writes and searches from your own free reading (--free-text): mouth "type hello world"
# or "search youtube for cats"; the words are shown and run only after you press Return (Esc says no).
#
# Hold right Option, mouth a request, let go. Tap right Option to cancel. Ctrl-C quits.
# Only what cannot be undone (and quitting an app) asks first.
set -euo pipefail
cd "$(dirname "$0")/.."
who=p2

for f in "runs/tuned-$who.pth" "runs/tuned-$who.json"; do
  [[ -e $f ]] || { echo "Missing $f: tune $who first (uv run python -m silent_dive.tune --participant $who)."; exit 1; }
done
[[ -e "runs/tuned-$who-helper.pth" ]] || echo "Note: no runs/tuned-$who-helper.pth, so Chaplin reads alone, without Auto-AVSR."

case "${1:-}" in
  --planner) planner=1 ;;
  "") planner=0 ;;
  *) echo "Usage: $0 [--planner]"; exit 2 ;;
esac

brain=local
(( planner )) && brain=$(uv run python -c 'from silent_dive.settings import settings; print(settings().get("SILENT_DIVE_BRAIN", "local").lower())')
if [[ $planner == 1 && $brain == local ]]; then
  command -v omlx >/dev/null || {
    echo "oMLX is not installed, so the planner cannot run. Use $0 without --planner (known commands only),"
    echo "or install oMLX (https://github.com/jundot/omlx) and the Qwen model named in the README."
    exit 1
  }
  if pgrep -f 'silent_dive\.(pair_cv|pooled|tune)' >/dev/null; then
    echo "A tuning or experiment run is using the GPU. The planner needs about 16 GB more: wait until it finishes."
    exit 1
  fi
fi
if (( planner )); then
  args=(--act)
else
  args=(--act --no-planner --free-text)
fi
[[ ${FEWER:-0} == 1 ]] || args+=(--more-commands)
[[ ${SAVE:-0} == 1 ]] && args+=(--save-takes)
[[ ${FAST:-0} == 1 ]] && args+=(--no-trust-checks)
[[ ${HEADLESS:-0} == 1 ]] && args+=(--headless)
[[ ${SETUP:-0} == 1 ]] && args+=(--setup)

if [[ ${HEADLESS:-0} == 1 ]]; then
  echo "ACTING FOR REAL as $who: actions happen in the app in front of you."
  echo "Needs Terminal allowed under Accessibility (and Screen Recording for --planner) in System Settings > Privacy & Security."
  read -r -p "Type yes to start: " ok
  [[ $ok == yes ]] || { echo "Not started."; exit 0; }
fi
exec uv run python -m silent_dive.live --participant "$who" "${args[@]}"
