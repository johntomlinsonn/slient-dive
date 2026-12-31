"""Build and launch the native macOS status bar app from Terminal so dev/testing matches the deployed GitHub release.

    uv run python -m silent_dive.app [--setup] [--activate] [--participant p2] [--act] ...
"""

from __future__ import annotations

import os
import plistlib
import shutil
import signal
import subprocess
import sys
from pathlib import Path

from . import ROOT, VENDOR

MACOS_DIR = ROOT / "macos"
UI_DIR = Path(__file__).with_name("ui")
APP_SOURCES = (MACOS_DIR / "main.swift", MACOS_DIR / "AppCore.swift", MACOS_DIR / "AppViews.swift", MACOS_DIR / "Onboarding.swift")
APP_BUNDLE = VENDOR / "SilentDive.app"
BINARY = APP_BUNDLE / "Contents/MacOS/SilentDive"


def sources() -> list[Path]:
    return [*APP_SOURCES, *sorted(UI_DIR.glob("*.swift"))]


def build(force: bool = False) -> Path:
    """Compile the macOS status bar app into a proper signed .app bundle in vendor/SilentDive.app (cached by mtime)."""
    if bundled := os.environ.get("SILENT_DIVE_APP_BIN"):
        return Path(bundled)
    files = sources()
    missing = [p for p in files if not p.is_file()]
    if missing:
        raise RuntimeError(f"Missing macOS app sources: {', '.join(str(p) for p in missing)}")
    newest = max(p.stat().st_mtime for p in files)
    plist_path = APP_BUNDLE / "Contents/Info.plist"
    if force or not BINARY.exists() or not plist_path.exists() or BINARY.stat().st_mtime < newest:
        if not shutil.which("swiftc"):
            raise RuntimeError("The Silent Dive Mac app needs Apple's Swift compiler: xcode-select --install")
        print("Building the Silent Dive menu bar app (once)...", flush=True)
        BINARY.parent.mkdir(parents=True, exist_ok=True)
        plist_path.write_bytes(
            plistlib.dumps({
                "CFBundleIdentifier": "com.johntomlinsonn.SilentDive.dev",
                "CFBundleName": "Silent Dive",
                "CFBundleExecutable": "SilentDive",
                "CFBundlePackageType": "APPL",
                "CFBundleShortVersionString": "0.3.0",
                "CFBundleVersion": "0.3.0",
                "LSMinimumSystemVersion": "15.0",
                "LSUIElement": True,
                "NSCameraUsageDescription": "Read your lips while you hold right Option. Deactivate to turn off the camera.",
                "NSMicrophoneUsageDescription": "Check that your practice phrases are mouthed without sound, while you record them.",
                "NSAppleEventsUsageDescription": "Carry out your commands in other Mac apps.",
            })
        )
        fresh = BINARY.with_suffix(".new")
        done = subprocess.run(
            ["swiftc", "-target", "arm64-apple-macos15", "-O", "-swift-version", "5", *map(str, files), "-o", str(fresh)],
            capture_output=True,
            text=True,
        )
        if done.returncode:
            fresh.unlink(missing_ok=True)
            raise RuntimeError(f"Silent Dive menu bar app did not build:\n{done.stderr[-2000:]}")
        fresh.replace(BINARY)
        subprocess.run(["codesign", "--force", "--sign", "-", str(APP_BUNDLE)], capture_output=True)
    return BINARY


def should_launch_app(args, *, is_tty: bool | None = None, env: dict[str, str] | None = None) -> bool:
    """True when `silent_dive.live` should launch the shared macOS status bar app instead of running headless."""
    env = env if env is not None else dict(os.environ)
    if getattr(args, "headless", False) or getattr(args, "replay", None):
        return False
    if env.get("SILENT_DIVE_APP") == "1" or env.get("SILENT_DIVE_HEADLESS") == "1":
        return False
    if env.get("PYTEST_CURRENT_TEST"):
        return False
    if getattr(args, "app", False):
        return sys.platform == "darwin"
    tty = (sys.stdin.isatty() and sys.stdout.isatty()) if is_tty is None else is_tty
    return sys.platform == "darwin" and tty and MACOS_DIR.is_dir() and all(p.is_file() for p in APP_SOURCES)


def forward_flags(args) -> list[str]:
    """Translate parsed `live.py` arguments into launch flags for the macOS status bar app."""
    out: list[str] = []
    if getattr(args, "participant", None):
        out += ["--participant", args.participant]
    if getattr(args, "act", False):
        out.append("--act")
    if getattr(args, "no_planner", False):
        out.append("--no-planner")
    if getattr(args, "more_commands", False):
        out.append("--more-commands")
    if getattr(args, "free_text", False):
        out.append("--free-text")
    if getattr(args, "save_takes", False):
        out.append("--save-takes")
    if getattr(args, "no_trust_checks", False):
        out.append("--no-trust-checks")
    if getattr(args, "ask", ""):
        out += ["--ask", args.ask]
    for app_name in getattr(args, "block_app", []) or []:
        out += ["--block-app", app_name]
    if getattr(args, "setup", False):
        out.append("--setup")
    if getattr(args, "activate", False):
        out.append("--activate")
    return out


def launch(argv: list[str] | None = None) -> int:
    """Build (if needed) and run the macOS status bar app against the local repo environment."""
    binary = build()
    env = dict(os.environ)
    env["SILENT_DIVE_DEV_ROOT"] = str(ROOT)
    env["SILENT_DIVE_HOME"] = str(ROOT)
    env["SILENT_DIVE_PYTHON"] = sys.executable
    print("Silent Dive is running in your Mac's status bar (top right). Press Ctrl-C here or Quit from the menu bar to stop.", flush=True)
    proc = subprocess.Popen([str(binary), *(argv or [])], env=env)
    try:
        return proc.wait()
    except KeyboardInterrupt:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                return proc.wait(timeout=6)
            except subprocess.TimeoutExpired:
                proc.kill()
                return proc.wait()
        return proc.returncode or 0


def main() -> None:
    raise SystemExit(launch(sys.argv[1:]))


if __name__ == "__main__":
    main()
