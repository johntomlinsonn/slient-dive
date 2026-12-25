# Loop: Status-bar app, Quiet Ink UI, universal providers, weights choice, and terminal parity

- **Plan step:** 12 (packaging & UX polish on `feature/menubar-app-packaging`)
- **Status:** verified and ready for interactive testing before GitHub release

## Goal

Improve the macOS GitHub release app and unify it with terminal startup so testing in Terminal is identical to running the deployed app:

1. Match the app UI/UX to the Quiet Ink agent popups (`src/silent_dive/ui/`).
2. Move the app from the macOS Dock to the status menu (`NSStatusBar`, `LSUIElement=true`).
3. Make choosing/changing the model provider effortless on startup and from the status bar icon, supporting local AIs, CLI subscriptions, cloud APIs, and custom OpenAI/Anthropic-compatible endpoints (OpenCode-style).
4. Provide a Quiet Ink Settings window accessible from the status bar menu covering speed, restrictions (blocked apps, standing instructions, local-app trust), how much it asks (`strict` / `balanced` / `relaxed`), provider/model, reader profile, and live permissions.
5. Never auto-download weights on first run: let the user explicitly choose to **upload/import their own weights**, **record & tune their own weights**, or **download untuned base weights**.
6. Apply the exact same app launcher and settings experience to terminal startup (`silent_dive.live` / `silent_dive.app` / `scripts/live-p2.sh`) before any GitHub release push.

## Checks & Results (2026-12-25, Apple silicon macOS)

1. `uv run pytest tests/test_providers.py tests/test_settings.py tests/test_openrouter.py tests/test_live.py tests/test_panel.py tests/test_trust.py tests/test_tasks.py tests/test_recipe.py`: **904 passed, 1 skipped, 0 failed** (10.75 s).
2. `./macos/build.sh && ./macos/check.sh`: **exit 0**.
   - Verified `NSApp.activationPolicy() == .accessory`, `LSUIElement=true` in `Info.plist`, codesign `--verify --deep --strict`, `plutil -lint`.
   - Verified `AppTest`: status bar template icon, Quiet Ink popover, Startup Setup (Provider + Weights), all 4 Settings tabs, universal provider env/key isolation, `runs/config.json` & `runs/instructions.txt` persistence, weight import from files/folder, and worker lifecycle.
   - Verified `start.sh` refuses to auto-download weights in a fresh folder when `SILENT_DIVE_AUTO_DOWNLOAD_WEIGHTS` is unset.
   - Verified isolated reader loading (`Reader OK`) and blank-video dry replay (`I could not see your face`).
3. `./macos/app_gallery.sh` rendered all 8 Quiet Ink app screens in light and dark mode; visually inspected and fixed popover truncation, sidebar tab wrapping, and literal backticks in prose.
4. Not yet checked by a person: interactive live session with real camera, Accessibility prompts, Keychain save/unlock prompt, live browser recorder/tuning run, and external API provider keys.
