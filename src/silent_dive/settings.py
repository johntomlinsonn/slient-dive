"""Which model does the thinking: chosen in `.env` in the project folder (see .env.example).

    with open_brain() as brain:
        brain.chat(system, user)      # -> the reply

Every brain has `model`, `chat(system, user, max_tokens=700, picture=None)` and `close()`, and works in a `with`.
`max_tokens=1` only gets the brain ready for the next request; its reply is not used.
"""

import os
from pathlib import Path

from . import ROOT, recipe

NAMES = ("SILENT_DIVE_BRAIN", "SILENT_DIVE_MODEL", "OPENROUTER_API_KEY", "SILENT_DIVE_SPEED")
BRAINS = ("local", "openrouter", "claude", "codex")


def settings(path: Path = ROOT / ".env") -> dict[str, str]:
    """The settings of .env. The same name in the real environment wins."""
    found = {}
    for line in path.read_text().splitlines() if path.exists() else []:
        name, equals, value = line.strip().removeprefix("export ").partition("=")
        if equals and name.strip() in NAMES:
            value = value.strip()
            quoted = len(value) > 1 and value[0] == value[-1] and value[0] in "\"'"
            found[name.strip()] = value[1:-1] if quoted else value.split(" #")[0].strip()
    return {name: value for name in NAMES if (value := os.environ.get(name) or found.get(name))}


def open_brain(model: str | None = None, chosen: dict[str, str] | None = None):
    """Start the chosen brain. RuntimeError, in words for the user, when it cannot run."""
    chosen = settings() if chosen is None else chosen
    brain = chosen.get("SILENT_DIVE_BRAIN", "local").lower()
    model = model or chosen.get("SILENT_DIVE_MODEL")
    recipe.own_grid = brain == "local"
    recipe.brews = brain != "local"  # that one does one thing at a time
    if brain == "local":
        from .planner import Planner
        return Planner(model)
    if brain == "openrouter":
        from .openrouter import OpenRouter
        return OpenRouter(model, chosen.get("OPENROUTER_API_KEY", ""))
    if brain == "claude":
        from .claude_code import ClaudeCode
        return ClaudeCode(model)
    if brain == "codex":
        from .codex import Codex
        return Codex(model)
    raise RuntimeError(f"SILENT_DIVE_BRAIN in .env is not one of {', '.join(BRAINS)}")
