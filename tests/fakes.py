"""Shared by the tests that fake a command."""

import sys


def interpreter(folder) -> str:
    """This Python, by a path a #! line can hold: macOS cannot start a #! path with a space in it (a checkout in
    "AI Projects", say), so the stand-in runs from a link in pytest's own folder. The stand-in needs only the stdlib."""
    link = folder / "python"
    if not link.exists():
        link.symlink_to(sys.executable)
    return str(link)
