"""Which model does the thinking and how Silent Dive behaves: chosen in Settings (`runs/config.json`), `.env`, or env vars.

    with open_brain() as brain:
        brain.chat(system, user)      # -> the reply

Every brain has `model`, `chat(system, user, max_tokens=700, picture=None)` and `close()`, and works in a `with`.
`max_tokens=1` only gets the brain ready for the next request; its reply is not used.
"""

import json
import os
from pathlib import Path

from . import ROOT, RUNS, providers, recipe

# Core + provider API key names accepted from `.env` and environment variables.
NAMES = (
    "SILENT_DIVE_BRAIN",
    "SILENT_DIVE_MODEL",
    "SILENT_DIVE_BASE_URL",
    "SILENT_DIVE_API_KEY",
    "OPENROUTER_API_KEY",
    "SILENT_DIVE_SPEED",
    "SILENT_DIVE_ASK",
    "SILENT_DIVE_BLOCKED_APPS",
    "SILENT_DIVE_UNTRUSTED_LOCAL",
    *(k for k in providers.ALL_KEY_ENVS if k not in ("OPENROUTER_API_KEY", "SILENT_DIVE_API_KEY")),
)
# Keep the original four first for clear messages and backward compatibility.
BRAINS = (
    "local",
    "openrouter",
    "claude",
    "codex",
    *(pid for pid in providers.PROVIDERS if pid not in ("off", "local", "openrouter", "claude", "codex")),
)
CONFIG_FILE = RUNS / "config.json"


def load_config(path: Path | None = None) -> dict:
    """Shared app & CLI JSON config (`runs/config.json`). Returns {} if missing or invalid."""
    target = CONFIG_FILE if path is None else path
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_config(data: dict, path: Path | None = None) -> None:
    """Write shared JSON config with owner-only permissions (never stores secrets unless explicitly passed)."""
    target = CONFIG_FILE if path is None else path
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, sort_keys=True)
            fh.write("\n")
        tmp.replace(target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _config_as_env(cfg: dict) -> dict[str, str]:
    """Translate `runs/config.json` keys into the SILENT_DIVE_* dict used by `settings()`."""
    out: dict[str, str] = {}
    provider = str(cfg.get("provider") or "").strip().lower()
    if provider and provider != "off":
        out["SILENT_DIVE_BRAIN"] = provider
    models = cfg.get("models")
    if isinstance(models, dict) and provider and models.get(provider):
        out["SILENT_DIVE_MODEL"] = str(models[provider]).strip()
    elif cfg.get("model"):
        out["SILENT_DIVE_MODEL"] = str(cfg["model"]).strip()
    urls = cfg.get("base_urls")
    if isinstance(urls, dict) and provider and urls.get(provider):
        out["SILENT_DIVE_BASE_URL"] = str(urls[provider]).strip()
    elif cfg.get("base_url"):
        out["SILENT_DIVE_BASE_URL"] = str(cfg["base_url"]).strip()
    if cfg.get("speed"):
        out["SILENT_DIVE_SPEED"] = str(cfg["speed"]).strip()
    if cfg.get("ask_level"):
        out["SILENT_DIVE_ASK"] = str(cfg["ask_level"]).strip()
    blocked = cfg.get("blocked_apps")
    if isinstance(blocked, list) and blocked:
        out["SILENT_DIVE_BLOCKED_APPS"] = ", ".join(str(a).strip() for a in blocked if str(a).strip())
    elif isinstance(blocked, str) and blocked.strip():
        out["SILENT_DIVE_BLOCKED_APPS"] = blocked.strip()
    if "untrusted_local" in cfg:
        out["SILENT_DIVE_UNTRUSTED_LOCAL"] = "1" if cfg["untrusted_local"] else "0"
    return {k: v for k, v in out.items() if v}


def settings(path: Path | None = None, config: Path | None = None) -> dict[str, str]:
    """Settings from `runs/config.json`, `.env`, and the real environment (real environment wins, then `.env`, then config)."""
    base = _config_as_env(load_config(config)) if (path is None or config is not None) else {}
    env_path = ROOT / ".env" if path is None else path
    found = {}
    for line in env_path.read_text().splitlines() if env_path.exists() else []:
        name, equals, value = line.strip().removeprefix("export ").partition("=")
        if equals and name.strip() in NAMES:
            value = value.strip()
            quoted = len(value) > 1 and value[0] == value[-1] and value[0] in "\"'"
            found[name.strip()] = value[1:-1] if quoted else value.split(" #")[0].strip()
    return {
        name: value
        for name in NAMES
        if (value := os.environ.get(name) or found.get(name) or base.get(name))
    }


def api_key_for(provider_id: str, chosen: dict[str, str]) -> str:
    """Resolve the API key for a provider from `chosen` (provider-specific key first, then SILENT_DIVE_API_KEY)."""
    spec = providers.PROVIDERS.get(provider_id)
    if spec:
        for env_name in ((spec.env_key,) if spec.env_key else ()) + spec.alt_env_keys:
            if val := chosen.get(env_name):
                return val
    return chosen.get("SILENT_DIVE_API_KEY", "")


def open_brain(model: str | None = None, chosen: dict[str, str] | None = None):
    """Start the chosen brain. RuntimeError, in words for the user, when it cannot run."""
    chosen = settings() if chosen is None else chosen
    brain, inline_model = providers.parse_brain(chosen.get("SILENT_DIVE_BRAIN", "local"), model or chosen.get("SILENT_DIVE_MODEL"))
    spec = providers.PROVIDERS.get(brain)
    if not spec or brain == "off":
        raise RuntimeError(f"SILENT_DIVE_BRAIN in .env is not one of {', '.join(BRAINS)}")
    recipe.own_grid = brain == "local"
    recipe.brews = not spec.is_local  # local models do one thing at a time

    if spec.protocol == "omlx":
        from .planner import Planner
        return Planner(inline_model)
    if spec.protocol == "openrouter":
        from .openrouter import OpenRouter
        return OpenRouter(inline_model, api_key_for("openrouter", chosen))
    if spec.protocol == "claude-cli":
        from .claude_code import ClaudeCode
        return ClaudeCode(inline_model)
    if spec.protocol == "codex-cli":
        from .codex import Codex
        return Codex(inline_model)
    if spec.protocol == "gemini-cli":
        return providers.GeminiCLI(inline_model)
    if spec.protocol == "opencode-cli":
        return providers.OpenCodeCLI(inline_model)
    base_url = chosen.get("SILENT_DIVE_BASE_URL") or spec.base_url
    key = api_key_for(brain, chosen)
    if spec.protocol == "openai":
        return providers.OpenAICompatible(
            inline_model or spec.default_model or None,
            base_url,
            key,
            name=spec.name,
            provider_id=brain,
            env_key=spec.env_key or "SILENT_DIVE_API_KEY",
            needs_key=spec.needs_key,
        )
    if spec.protocol == "anthropic":
        return providers.AnthropicAPI(
            inline_model or spec.default_model or None,
            key,
            base_url,
            name=spec.name,
            provider_id=brain,
            env_key=spec.env_key or "ANTHROPIC_API_KEY",
        )
    if spec.protocol == "gemini":
        return providers.GeminiAPI(
            inline_model or spec.default_model or None,
            key,
            base_url,
            name=spec.name,
            env_key=spec.env_key or "GEMINI_API_KEY",
        )
    raise RuntimeError(f"SILENT_DIVE_BRAIN in .env is not one of {', '.join(BRAINS)}")
