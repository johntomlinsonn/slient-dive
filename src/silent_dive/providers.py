"""Universal model provider catalog, OpenAI/Anthropic/Gemini/CLI adapters, discovery, and connection testing.

Every brain implements:
    model: str
    chat(system: str, user: str, max_tokens: int = 700, picture: bytes | None = None) -> str
    close() -> None
    __enter__ / __exit__

Run as a module for discovery, model listing, or connection checks (used by both the Mac app and CLI):
    python -m silent_dive.providers --catalog
    python -m silent_dive.providers --models ollama
    python -m silent_dive.providers --test openai --model gpt-4o
"""

from __future__ import annotations

import argparse
import base64
import http.client
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import quote, urlsplit

from . import RUNS
from .usage import Used, anthropic, openai

TIMEOUT = 45
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
KEY_RE = re.compile(r"[!-~]+")


@dataclass(frozen=True)
class ProviderSpec:
    id: str
    name: str
    category: str  # "none", "local", "subscription", "api", "custom"
    protocol: str  # "none", "omlx", "claude-cli", "codex-cli", "gemini-cli", "opencode-cli", "openrouter", "openai", "anthropic", "gemini"
    default_model: str = ""
    suggested_models: tuple[str, ...] = ()
    base_url: str = ""
    env_key: str = ""
    alt_env_keys: tuple[str, ...] = ()
    cli: str = ""
    needs_key: bool = False
    allow_custom_url: bool = False
    is_local: bool = False
    privacy: str = ""
    hint: str = ""
    models_path: str = "/models"


PROVIDERS: dict[str, ProviderSpec] = {
    p.id: p
    for p in (
        ProviderSpec(
            id="off",
            name="Known commands only",
            category="none",
            protocol="none",
            is_local=True,
            privacy="Local only · no AI",
            hint="Runs locally with the lip reader only. Unrecognized requests are declined.",
        ),
        ProviderSpec(
            id="local",
            name="oMLX (Local)",
            category="local",
            protocol="omlx",
            default_model="qwen3.5-qwen3.8-27b-4bit",
            suggested_models=("qwen3.5-qwen3.8-27b-mtp", "qwen3.5-qwen3.8-27b-4bit"),
            cli="omlx",
            is_local=True,
            privacy="Local · stays on this Mac",
            hint="Runs a local Qwen model through oMLX on this Mac (~16 GB memory).",
        ),
        ProviderSpec(
            id="ollama",
            name="Ollama (Local)",
            category="local",
            protocol="openai",
            default_model="qwen2.5vl:7b",
            suggested_models=("qwen2.5vl:7b", "qwen3:14b", "llama3.2-vision", "gemma3:12b"),
            base_url="http://127.0.0.1:11434/v1",
            cli="ollama",
            allow_custom_url=True,
            is_local=True,
            privacy="Local · stays on this Mac",
            hint="Connects to your local Ollama server. Start Ollama and pull a vision or chat model.",
        ),
        ProviderSpec(
            id="lmstudio",
            name="LM Studio (Local)",
            category="local",
            protocol="openai",
            default_model="",
            suggested_models=(),
            base_url="http://127.0.0.1:1234/v1",
            allow_custom_url=True,
            is_local=True,
            privacy="Local · stays on this Mac",
            hint="Connects to LM Studio's local OpenAI server (Developer tab → Start Server).",
        ),
        ProviderSpec(
            id="local-openai",
            name="Local Server (OpenAI API)",
            category="local",
            protocol="openai",
            default_model="",
            base_url="http://127.0.0.1:8080/v1",
            allow_custom_url=True,
            is_local=True,
            privacy="Local · stays on this Mac",
            hint="Any local OpenAI-compatible server: llama.cpp, vLLM, MLX-LM, Jan, or KoboldCpp.",
        ),
        ProviderSpec(
            id="claude",
            name="Claude Code",
            category="subscription",
            protocol="claude-cli",
            default_model="haiku",
            suggested_models=("haiku", "sonnet", "opus"),
            cli="claude",
            privacy="Cloud · Anthropic (subscription)",
            hint="Uses your signed-in Claude CLI (`claude`). Requests and visible window content go to Anthropic.",
        ),
        ProviderSpec(
            id="codex",
            name="Codex (ChatGPT)",
            category="subscription",
            protocol="codex-cli",
            default_model="",
            suggested_models=("gpt-6-luna", "gpt-6.1-terra"),
            cli="codex",
            privacy="Cloud · OpenAI (subscription)",
            hint="Uses your signed-in Codex CLI (`codex login`). Requests and visible window content go to OpenAI.",
        ),
        ProviderSpec(
            id="gemini-cli",
            name="Gemini CLI",
            category="subscription",
            protocol="gemini-cli",
            default_model="gemini-2.5-flash",
            suggested_models=("gemini-2.5-flash", "gemini-2.5-pro"),
            cli="gemini",
            privacy="Cloud · Google (CLI account)",
            hint="Uses your signed-in Gemini CLI (`gemini`). Requests and visible window content go to Google.",
        ),
        ProviderSpec(
            id="opencode",
            name="OpenCode CLI",
            category="subscription",
            protocol="opencode-cli",
            default_model="",
            suggested_models=(),
            cli="opencode",
            privacy="Uses your OpenCode provider",
            hint="Uses your configured OpenCode CLI (`opencode run`). Supports any provider or subscription configured in OpenCode (format: provider/model).",
        ),
        ProviderSpec(
            id="openrouter",
            name="OpenRouter",
            category="api",
            protocol="openrouter",
            default_model="anthropic/claude-haiku-5.5",
            suggested_models=(
                "anthropic/claude-haiku-5.5",
                "anthropic/claude-sonnet-4",
                "openai/gpt-4.1-mini",
                "google/gemini-2.5-flash",
                "deepseek/deepseek-v4.1-flash-1214",
                "nvidia/nemotron-3.5-super-vl:free",
            ),
            base_url="https://openrouter.ai/api/v1",
            env_key="OPENROUTER_API_KEY",
            needs_key=True,
            privacy="Cloud · OpenRouter (no-train hosts)",
            hint="One API key for hundreds of models. Hosts that train on your data are excluded.",
        ),
        ProviderSpec(
            id="openai",
            name="OpenAI API",
            category="api",
            protocol="openai",
            default_model="gpt-4.1-mini",
            suggested_models=("gpt-4.1-mini", "gpt-4.1", "gpt-4o-mini", "gpt-4o", "o4-mini"),
            base_url="https://api.openai.com/v1",
            env_key="OPENAI_API_KEY",
            needs_key=True,
            allow_custom_url=True,
            privacy="Cloud · OpenAI API",
            hint="Direct OpenAI API access with your OPENAI_API_KEY. Usage is billed by OpenAI.",
        ),
        ProviderSpec(
            id="anthropic",
            name="Anthropic API",
            category="api",
            protocol="anthropic",
            default_model="claude-3-5-haiku-latest",
            suggested_models=("claude-3-5-haiku-latest", "claude-sonnet-4-20250514", "claude-3-7-sonnet-latest"),
            base_url="https://api.anthropic.com",
            env_key="ANTHROPIC_API_KEY",
            needs_key=True,
            allow_custom_url=True,
            privacy="Cloud · Anthropic API",
            hint="Direct Anthropic Messages API with your ANTHROPIC_API_KEY. Usage is billed by Anthropic.",
        ),
        ProviderSpec(
            id="gemini",
            name="Google Gemini API",
            category="api",
            protocol="gemini",
            default_model="gemini-2.5-flash",
            suggested_models=("gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"),
            base_url="https://generativelanguage.googleapis.com",
            env_key="GEMINI_API_KEY",
            alt_env_keys=("GOOGLE_API_KEY",),
            needs_key=True,
            allow_custom_url=True,
            privacy="Cloud · Google AI API",
            hint="Direct Google Gemini API with GEMINI_API_KEY or GOOGLE_API_KEY.",
        ),
        ProviderSpec(
            id="groq",
            name="Groq",
            category="api",
            protocol="openai",
            default_model="meta-llama/llama-4-scout-17b-16e-instruct",
            suggested_models=("meta-llama/llama-4-scout-17b-16e-instruct", "llama-3.3-70b-versatile"),
            base_url="https://api.groq.com/openai/v1",
            env_key="GROQ_API_KEY",
            needs_key=True,
            privacy="Cloud · Groq API",
            hint="Ultra-fast inference via Groq with your GROQ_API_KEY.",
        ),
        ProviderSpec(
            id="xai",
            name="xAI (Grok)",
            category="api",
            protocol="openai",
            default_model="grok-3-mini",
            suggested_models=("grok-3-mini", "grok-3", "grok-2-vision-1212"),
            base_url="https://api.x.ai/v1",
            env_key="XAI_API_KEY",
            needs_key=True,
            privacy="Cloud · xAI API",
            hint="Direct xAI API with your XAI_API_KEY.",
        ),
        ProviderSpec(
            id="deepseek",
            name="DeepSeek",
            category="api",
            protocol="openai",
            default_model="deepseek-chat",
            suggested_models=("deepseek-chat", "deepseek-reasoner"),
            base_url="https://api.deepseek.com/v1",
            env_key="DEEPSEEK_API_KEY",
            needs_key=True,
            privacy="Cloud · DeepSeek API",
            hint="Direct DeepSeek API with your DEEPSEEK_API_KEY.",
        ),
        ProviderSpec(
            id="mistral",
            name="Mistral",
            category="api",
            protocol="openai",
            default_model="mistral-small-latest",
            suggested_models=("mistral-small-latest", "pixtral-large-latest", "mistral-large-latest"),
            base_url="https://api.mistral.ai/v1",
            env_key="MISTRAL_API_KEY",
            needs_key=True,
            privacy="Cloud · Mistral API",
            hint="Direct Mistral API with your MISTRAL_API_KEY.",
        ),
        ProviderSpec(
            id="together",
            name="Together AI",
            category="api",
            protocol="openai",
            default_model="meta-llama/Llama-4-Scout-17B-16E-Instruct",
            suggested_models=("meta-llama/Llama-4-Scout-17B-16E-Instruct", "Qwen/Qwen2.5-VL-72B-Instruct"),
            base_url="https://api.together.xyz/v1",
            env_key="TOGETHER_API_KEY",
            needs_key=True,
            privacy="Cloud · Together AI",
            hint="Together AI serverless models with your TOGETHER_API_KEY.",
        ),
        ProviderSpec(
            id="fireworks",
            name="Fireworks AI",
            category="api",
            protocol="openai",
            default_model="accounts/fireworks/models/llama4-scout-instruct-basic",
            suggested_models=("accounts/fireworks/models/llama4-scout-instruct-basic",),
            base_url="https://api.fireworks.ai/inference/v1",
            env_key="FIREWORKS_API_KEY",
            needs_key=True,
            privacy="Cloud · Fireworks AI",
            hint="Fireworks AI API with your FIREWORKS_API_KEY.",
        ),
        ProviderSpec(
            id="deepinfra",
            name="DeepInfra",
            category="api",
            protocol="openai",
            default_model="Qwen/Qwen2.5-VL-32B-Instruct",
            suggested_models=("Qwen/Qwen2.5-VL-32B-Instruct", "meta-llama/Llama-4-Scout-17B-16E-Instruct"),
            base_url="https://api.deepinfra.com/v1/openai",
            env_key="DEEPINFRA_API_KEY",
            needs_key=True,
            privacy="Cloud · DeepInfra",
            hint="DeepInfra OpenAI-compatible API with your DEEPINFRA_API_KEY.",
        ),
        ProviderSpec(
            id="perplexity",
            name="Perplexity",
            category="api",
            protocol="openai",
            default_model="sonar",
            suggested_models=("sonar", "sonar-pro"),
            base_url="https://api.perplexity.ai",
            env_key="PERPLEXITY_API_KEY",
            needs_key=True,
            privacy="Cloud · Perplexity API",
            hint="Perplexity Sonar API with your PERPLEXITY_API_KEY.",
        ),
        ProviderSpec(
            id="vercel",
            name="Vercel AI Gateway",
            category="api",
            protocol="openai",
            default_model="anthropic/claude-3.5-haiku",
            suggested_models=("anthropic/claude-3.5-haiku", "openai/gpt-4.1-mini"),
            base_url="https://ai-gateway.vercel.sh/v1",
            env_key="AI_GATEWAY_API_KEY",
            needs_key=True,
            privacy="Cloud · Vercel AI Gateway",
            hint="Vercel AI Gateway with your AI_GATEWAY_API_KEY.",
        ),
        ProviderSpec(
            id="openai-compatible",
            name="Custom OpenAI-Compatible",
            category="custom",
            protocol="openai",
            default_model="",
            base_url="",
            env_key="SILENT_DIVE_API_KEY",
            needs_key=False,
            allow_custom_url=True,
            privacy="Custom endpoint",
            hint="Connect any OpenAI-compatible gateway or server (LiteLLM, Azure, Bedrock proxy, Cloudflare AI Gateway, self-hosted).",
        ),
        ProviderSpec(
            id="anthropic-compatible",
            name="Custom Anthropic-Compatible",
            category="custom",
            protocol="anthropic",
            default_model="",
            base_url="",
            env_key="SILENT_DIVE_API_KEY",
            needs_key=True,
            allow_custom_url=True,
            privacy="Custom Anthropic endpoint",
            hint="Connect any Anthropic Messages API-compatible proxy or self-hosted gateway.",
        ),
    )
}

ALIASES: dict[str, str] = {
    "none": "off",
    "omlx": "local",
    "claude-code": "claude",
    "chatgpt": "codex",
    "lm-studio": "lmstudio",
    "llama.cpp": "local-openai",
    "llamacpp": "local-openai",
    "vllm": "local-openai",
    "mlx": "local-openai",
    "google": "gemini",
    "custom": "openai-compatible",
    "openai_compatible": "openai-compatible",
    "anthropic_compatible": "anthropic-compatible",
}

ALL_KEY_ENVS: tuple[str, ...] = tuple(
    dict.fromkeys(
        k
        for spec in PROVIDERS.values()
        for k in ((spec.env_key,) if spec.env_key else ()) + spec.alt_env_keys
    )
)


def parse_brain(raw: str, model: str | None = None) -> tuple[str, str | None]:
    """Resolve `SILENT_DIVE_BRAIN` (supporting `provider/model` shorthand and aliases) -> (provider_id, model)."""
    raw = (raw or "local").strip()
    if "/" in raw:
        head, _, tail = raw.partition("/")
        head_id = ALIASES.get(head.lower(), head.lower())
        if head_id in PROVIDERS:
            return head_id, model or tail or None
    low = raw.lower()
    return ALIASES.get(low, low), model or None


def is_loopback_url(url: str) -> bool:
    host = (urlsplit(url).hostname or "").lower()
    return host in LOOPBACK_HOSTS


def _validate_url(url: str, name: str) -> tuple[str, str, str]:
    parsed = urlsplit(url.strip().rstrip("/"))
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise RuntimeError(f"{name}: enter a valid http:// or https:// base URL")
    if parsed.scheme != "https" and not is_loopback_url(url):
        raise RuntimeError(f"{name}: remote base URLs must use https://")
    return parsed.scheme, parsed.netloc, parsed.path.rstrip("/")


def _validate_key(key: str, env_name: str, required: bool, provider_name: str) -> str:
    cleaned = (key or "").strip()
    if not cleaned:
        if required:
            label = env_name or "SILENT_DIVE_API_KEY"
            raise RuntimeError(f"{provider_name} needs an API key: set {label} in Settings or .env")
        return ""
    if not KEY_RE.fullmatch(cleaned):
        raise RuntimeError(f"{provider_name} API key has spaces or invalid characters: copy it again")
    return cleaned


def _scrub(text: str, secret: str) -> str:
    if secret:
        return text.replace(secret, "***")
    return text


def _open_conn(scheme: str, netloc: str, timeout: int = TIMEOUT) -> http.client.HTTPConnection:
    cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
    return cls(netloc, timeout=timeout)


class _HTTPBrain:
    """Shared persistent HTTP/HTTPS transport with reconnect, short Retry-After retry, and secret scrubbing."""

    def __init__(self, name: str, base_url: str, key: str, timeout: int = TIMEOUT):
        self._name = name
        self._scheme, self._netloc, self._base_path = _validate_url(base_url, name)
        self._secret = key
        self._timeout = timeout
        self._conn = _open_conn(self._scheme, self._netloc, timeout)
        self._lock = threading.Lock()
        self.used = Used()

    def _headers(self) -> dict[str, str]:
        return {"Content-Type": "application/json"}

    def _send(self, method: str, path: str, body: bytes | None) -> tuple[int, http.client.HTTPMessage, bytes]:
        headers = self._headers()
        with self._lock:
            while True:
                kept = self._conn.sock is not None
                try:
                    self._conn.request(method, self._base_path + path, body, headers)
                    resp = self._conn.getresponse()
                    return resp.status, resp.headers, resp.read()
                except (OSError, http.client.HTTPException) as err:
                    self._conn.close()
                    if isinstance(err, TimeoutError):
                        raise RuntimeError(f"{self._name} did not answer in {self._timeout} s") from None
                    if not kept:
                        raise RuntimeError(f"Cannot reach {self._name} at {self._scheme}://{self._netloc}") from None

    def _json_call(self, method: str, path: str, payload: dict | None = None) -> dict:
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        for again in (True, False):
            status, headers, data = self._send(method, path, body)
            try:
                parsed = json.loads(data) if data else {}
            except ValueError:
                parsed = None
            if 200 <= status < 300 and isinstance(parsed, dict):
                return parsed
            wait = headers.get("Retry-After", "")
            if again and (status == 429 or status >= 500) and wait.isdigit() and int(wait) <= 2:
                time.sleep(int(wait))
                continue
            detail = ""
            if isinstance(parsed, dict):
                err = parsed.get("error")
                if isinstance(err, dict):
                    detail = str(err.get("message") or err.get("type") or "")
                elif err:
                    detail = str(err)
                elif parsed.get("message"):
                    detail = str(parsed["message"])
            else:
                detail = data.decode("utf-8", errors="replace").strip()
            detail = _scrub(detail, self._secret)[:180]
            if status == 401:
                raise RuntimeError(f"{self._name} refused the API key (HTTP 401)")
            if status == 402:
                raise RuntimeError(f"{self._name} reported insufficient credit (HTTP 402)")
            if status == 429:
                raise RuntimeError(f"{self._name} rate limit reached (HTTP 429): {detail or 'try again shortly'}")
            if status >= 500:
                raise RuntimeError(f"{self._name} server error (HTTP {status}): {detail or 'try again'}")
            exc = RuntimeError(f"{self._name} refused the request (HTTP {status}): {detail or 'check model and settings'}")
            exc.status = status
            exc.said = detail.lower()
            raise exc
        raise RuntimeError(f"{self._name} did not respond")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self._name} model={getattr(self, 'model', '')!r}>"


class OpenAICompatible(_HTTPBrain):
    """Any OpenAI Chat Completions API provider (OpenAI, Ollama, LM Studio, Groq, xAI, DeepSeek, Mistral, custom)."""

    def __init__(
        self,
        model: str | None,
        base_url: str,
        key: str = "",
        *,
        name: str = "OpenAI-compatible",
        provider_id: str = "openai-compatible",
        env_key: str = "SILENT_DIVE_API_KEY",
        needs_key: bool = False,
        verify: bool = True,
    ):
        cleaned_key = _validate_key(key, env_key, needs_key, name)
        super().__init__(name, base_url, cleaned_key)
        self.provider_id = provider_id
        self.model = (model or "").strip()
        self._no_temperature = False
        self._use_completion_tokens = False
        try:
            if not self.model:
                # Auto-pick the first advertised model for local servers like LM Studio / Ollama / vLLM.
                models = self.list_models()
                if models:
                    self.model = models[0]
                else:
                    raise RuntimeError(f"{name}: specify a model name in Settings (no models advertised at {base_url})")
            elif verify and is_loopback_url(base_url):
                # Quick reachability check for local servers so startup fails fast with a helpful message.
                self._send("GET", "/models", None)
        except BaseException:
            self.close()
            raise
        self.provider = f"{provider_id}:{self.model}"

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._secret:
            headers["Authorization"] = f"Bearer {self._secret}"
        return headers

    def list_models(self) -> list[str]:
        data = self._json_call("GET", "/models")
        items = data.get("data") or data.get("models") or []
        out = []
        for item in items:
            if isinstance(item, dict) and (mid := item.get("id") or item.get("name")):
                out.append(str(mid))
            elif isinstance(item, str):
                out.append(item)
        return out

    def chat(self, system: str, user: str, max_tokens: int = 700, picture: bytes | None = None) -> str:
        if max_tokens == 1:
            return ""
        user_content: str | list[dict] = user
        if picture:
            url = "data:image/jpeg;base64," + base64.b64encode(picture).decode()
            user_content = [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": user}]
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user_content}]
        while True:
            payload: dict = {"model": self.model, "messages": messages}
            if self._use_completion_tokens:
                payload["max_completion_tokens"] = max_tokens
            else:
                payload["max_tokens"] = max_tokens
            if not self._no_temperature:
                payload["temperature"] = 0
            try:
                reply = self._json_call("POST", "/chat/completions", payload)
                break
            except RuntimeError as err:
                status = getattr(err, "status", 0)
                said = getattr(err, "said", "")
                if status == 400 and "max_completion_tokens" in said and not self._use_completion_tokens:
                    self._use_completion_tokens = True
                elif status == 400 and "temperature" in said and not self._no_temperature:
                    self._no_temperature = True
                else:
                    raise
        self.used.add(**openai(reply.get("usage")))
        try:
            content = reply["choices"][0]["message"].get("content")
            if isinstance(content, list):
                content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
            return (content or "").strip()
        except (LookupError, TypeError, AttributeError):
            raise RuntimeError(f"{self._name} sent no reply: try again") from None


class AnthropicAPI(_HTTPBrain):
    """Direct Anthropic Messages API (or Anthropic-compatible endpoint)."""

    def __init__(
        self,
        model: str | None,
        key: str,
        base_url: str = "https://api.anthropic.com",
        *,
        name: str = "Anthropic API",
        provider_id: str = "anthropic",
        env_key: str = "ANTHROPIC_API_KEY",
    ):
        cleaned_key = _validate_key(key, env_key, True, name)
        super().__init__(name, base_url, cleaned_key)
        self._official = urlsplit(base_url).hostname == "api.anthropic.com"
        self.model = (model or "claude-3-5-haiku-latest").strip()
        self.provider = f"{provider_id}:{self.model}"

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "x-api-key": self._secret,
            "anthropic-version": "2023-06-01",
        }

    def list_models(self) -> list[str]:
        data = self._json_call("GET", "/v1/models")
        return [str(m["id"]) for m in (data.get("data") or []) if isinstance(m, dict) and m.get("id")]

    def _kept(self, system: str) -> str | list[dict]:
        """The system prompt is the same each time, so Anthropic is asked to keep it: read again it costs a tenth or less. Others
        that speak this protocol may not know that."""
        return [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}] if self._official else system

    def chat(self, system: str, user: str, max_tokens: int = 700, picture: bytes | None = None) -> str:
        if max_tokens == 1:
            return ""
        content: list[dict] = []
        if picture:
            content.append({
                "type": "image",
                "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(picture).decode()},
            })
        content.append({"type": "text", "text": user})
        payload = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": 0,
            "system": self._kept(system),
            "messages": [{"role": "user", "content": content}],
        }
        path = "/messages" if self._base_path.endswith("/v1") else "/v1/messages"
        reply = self._json_call("POST", path, payload)
        self.used.add(**anthropic(reply.get("usage")))
        blocks = reply.get("content") or []
        text = "".join(b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")
        if not text and not blocks:
            raise RuntimeError(f"{self._name} sent no reply: try again")
        return text.strip()


class GeminiAPI(_HTTPBrain):
    """Direct Google Gemini generateContent REST API."""

    def __init__(
        self,
        model: str | None,
        key: str,
        base_url: str = "https://generativelanguage.googleapis.com",
        *,
        name: str = "Google Gemini API",
        env_key: str = "GEMINI_API_KEY",
    ):
        cleaned_key = _validate_key(key, env_key, True, name)
        super().__init__(name, base_url, cleaned_key)
        self.model = (model or "gemini-2.5-flash").strip().removeprefix("models/")
        self.provider = f"gemini:{self.model}"

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "x-goog-api-key": self._secret,
        }

    def list_models(self) -> list[str]:
        data = self._json_call("GET", "/v1beta/models")
        out = []
        for m in data.get("models") or []:
            if isinstance(m, dict) and "generateContent" in (m.get("supportedGenerationMethods") or []):
                out.append(str(m.get("name", "")).removeprefix("models/"))
        return [m for m in out if m]

    def chat(self, system: str, user: str, max_tokens: int = 700, picture: bytes | None = None) -> str:
        if max_tokens == 1:
            return ""
        parts: list[dict] = []
        if picture:
            parts.append({"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(picture).decode()}})
        parts.append({"text": user})
        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"temperature": 0, "maxOutputTokens": max_tokens},
        }
        reply = self._json_call("POST", f"/v1beta/models/{quote(self.model, safe='')}:generateContent", payload)
        spent = reply.get("usageMetadata") or {}
        kept = spent.get("cachedContentTokenCount") or 0
        self.used.add(fresh=(spent.get("promptTokenCount") or 0) - kept, cached=kept, out=spent.get("candidatesTokenCount"))
        try:
            cand = reply["candidates"][0]
            out_parts = cand["content"]["parts"]
            return "".join(p.get("text", "") for p in out_parts if isinstance(p, dict)).strip()
        except (LookupError, TypeError, AttributeError):
            raise RuntimeError(f"{self._name} sent no reply: try again") from None


def _run_cli(cmd: list[str], cwd: str, stdin_text: str | None = None, timeout: int = TIMEOUT, env: dict[str, str] | None = None) -> tuple[int, str, str]:
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(stdin_text, timeout=timeout)
        return proc.returncode, out, err
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        proc.wait()
        raise RuntimeError(f"{Path(cmd[0]).name} did not answer within {timeout} seconds") from None


class GeminiCLI:
    """Headless Google Gemini CLI (`gemini`) using the user's existing login."""

    def __init__(self, model: str | None = None):
        self._exe = shutil.which("gemini")
        if not self._exe:
            raise RuntimeError("Gemini CLI is not installed: there is no `gemini` command")
        self.model = (model or "gemini-2.5-flash").strip()
        self.provider = f"gemini-cli:{self.model}"
        self._cwd = tempfile.mkdtemp(prefix="sd-gemini-")

    def chat(self, system: str, user: str, max_tokens: int = 700, picture: bytes | None = None) -> str:
        if max_tokens == 1:
            return ""
        prompt = f"System instructions:\n{system}\n\nUser request:\n{user}"
        cmd = [self._exe, "-p", "", "--output-format", "json"]
        if self.model:
            cmd += ["-m", self.model]
        code, out, err = _run_cli(cmd, self._cwd, stdin_text=prompt)
        if code != 0:
            msg = (err or out).strip()[:240]
            if re.search(r"auth|login|sign in|401", msg, re.I):
                raise RuntimeError("Gemini CLI is not signed in: run `gemini` once in Terminal to sign in")
            raise RuntimeError(f"Gemini CLI failed: {msg or f'exit {code}'}")
        try:
            data = json.loads(out)
            if isinstance(data, dict) and data.get("response"):
                return str(data["response"]).strip()
        except ValueError:
            pass
        return out.strip()

    def close(self) -> None:
        shutil.rmtree(self._cwd, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class OpenCodeCLI:
    """OpenCode CLI (`opencode run`): delegates to any provider/subscription configured in OpenCode."""

    def __init__(self, model: str | None = None):
        self._exe = shutil.which("opencode")
        if not self._exe:
            raise RuntimeError("OpenCode CLI is not installed: install opencode and run `opencode auth login`")
        self.model = (model or "").strip()
        self.provider = f"opencode:{self.model or 'default'}"
        self._cwd = tempfile.mkdtemp(prefix="sd-opencode-")

    def chat(self, system: str, user: str, max_tokens: int = 700, picture: bytes | None = None) -> str:
        if max_tokens == 1:
            return ""
        prompt = f"Follow these system instructions strictly. Do not call tools or edit files; reply with text only.\n\n{system}\n\n{user}"
        cmd = [self._exe, "run"]
        if self.model:
            cmd += ["-m", self.model]
        pic_path: Path | None = None
        try:
            if picture:
                pic_path = Path(self._cwd) / f"screen-{time.monotonic_ns()}.jpg"
                pic_path.write_bytes(picture)
                cmd += ["-f", str(pic_path)]
            cmd.append(prompt)
            code, out, err = _run_cli(cmd, self._cwd)
        finally:
            if pic_path and pic_path.exists():
                pic_path.unlink(missing_ok=True)
        if code != 0:
            msg = (err or out).strip()[:240]
            raise RuntimeError(f"OpenCode CLI failed: {msg or f'exit {code}'}")
        return out.strip()

    def close(self) -> None:
        shutil.rmtree(self._cwd, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _probe_http(url: str, timeout: float = 0.6) -> bool:
    try:
        parsed = urlsplit(url)
        conn = _open_conn(parsed.scheme, parsed.netloc, timeout=timeout)  # type: ignore[arg-type]
        try:
            conn.request("GET", parsed.path or "/")
            resp = conn.getresponse()
            resp.read()
            return 200 <= resp.status < 500
        finally:
            conn.close()
    except OSError:
        return False


def _find_cli(name: str) -> str | None:
    if not name:
        return None
    if found := shutil.which(name):
        return found
    extra_dirs = [
        Path.home() / ".local/bin",
        Path.home() / ".cargo/bin",
        Path.home() / ".omlx/bin",
        Path("/opt/homebrew/bin"),
        Path("/usr/local/bin"),
        Path("/Applications/Codex.app/Contents/Resources"),
    ]
    for folder in extra_dirs:
        candidate = folder / name
        if os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def discover_profiles(runs_dir: Path = RUNS) -> list[str]:
    """Tuned reader profiles in runs/, always starting with 'default'."""
    found: set[str] = set()
    if runs_dir.is_dir():
        for path in runs_dir.glob("tuned-*.json"):
            stem = path.stem.removeprefix("tuned-").removesuffix("-req")
            if stem:
                found.add(stem)
    return ["default", *sorted(found - {"default"})]


def detect_availability(spec: ProviderSpec, env: dict[str, str] | None = None) -> tuple[bool, str]:
    """Fast local availability check (never makes remote network calls)."""
    env = env if env is not None else dict(os.environ)
    if spec.id == "off":
        return True, "Ready"
    if spec.cli:
        cli_path = _find_cli(spec.cli)
        if spec.id == "ollama":
            running = _probe_http("http://127.0.0.1:11434/api/tags")
            if running:
                return True, "Running locally"
            return bool(cli_path), "Installed (start Ollama)" if cli_path else "Not installed"
        if cli_path:
            return True, "Installed"
        return False, f"`{spec.cli}` not found"
    if spec.id == "lmstudio":
        running = _probe_http("http://127.0.0.1:1234/v1/models")
        return running, "Running locally" if running else "Start LM Studio server"
    if spec.id == "local-openai":
        return True, "Custom local URL"
    if spec.env_key:
        keys = (spec.env_key, *spec.alt_env_keys)
        if any(env.get(k) for k in keys):
            return True, "API key in env"
        return False, "Needs API key" if spec.needs_key else "Optional key"
    return True, "Configurable"


def fetch_models(provider_id: str, base_url: str = "", api_key: str = "") -> list[str]:
    """Query a provider for live models, falling back to curated suggestions."""
    pid, _ = parse_brain(provider_id)
    spec = PROVIDERS.get(pid)
    if not spec:
        return []
    url = (base_url or spec.base_url).strip()
    if pid == "ollama":
        try:
            parsed = urlsplit(url)
            root = f"{parsed.scheme}://{parsed.netloc}"
            conn = _open_conn(parsed.scheme, parsed.netloc, timeout=3)
            try:
                conn.request("GET", "/api/tags")
                resp = conn.getresponse()
                if resp.status == 200:
                    data = json.loads(resp.read())
                    names = [str(m["name"]) for m in (data.get("models") or []) if m.get("name")]
                    if names:
                        return names
            finally:
                conn.close()
        except (OSError, ValueError):
            pass
    if pid == "opencode" and (exe := _find_cli("opencode")):
        try:
            code, out, _ = _run_cli([exe, "models"], tempfile.gettempdir(), timeout=8)
            if code == 0:
                lines = [ln.strip() for ln in out.splitlines() if "/" in ln.strip() and not ln.startswith(" ")]
                if lines:
                    return lines[:80]
        except RuntimeError:
            pass
    if spec.protocol in ("openai", "openrouter") and url:
        try:
            brain = OpenAICompatible("probe", url, api_key, name=spec.name, provider_id=pid, needs_key=False, verify=False)
            try:
                models = brain.list_models()
                if models:
                    return models[:100]
            finally:
                brain.close()
        except RuntimeError:
            pass
    if spec.protocol == "anthropic" and url and api_key:
        try:
            brain = AnthropicAPI(spec.default_model or "probe", api_key, url, name=spec.name, provider_id=pid)
            try:
                models = brain.list_models()
                if models:
                    return models[:80]
            finally:
                brain.close()
        except RuntimeError:
            pass
    if spec.protocol == "gemini" and url and api_key:
        try:
            brain = GeminiAPI(spec.default_model or "gemini-2.5-flash", api_key, url, name=spec.name)
            try:
                models = brain.list_models()
                if models:
                    return models[:80]
            finally:
                brain.close()
        except RuntimeError:
            pass
    return list(spec.suggested_models)


def test_provider(provider_id: str, model: str = "", base_url: str = "", api_key: str = "") -> tuple[bool, str]:
    """Quick connectivity and configuration check for a provider. Never leaks secrets."""
    pid, inline_model = parse_brain(provider_id, model or None)
    spec = PROVIDERS.get(pid)
    if not spec:
        return False, f"Unknown provider: {provider_id}"
    chosen_model = inline_model or spec.default_model
    if pid == "off":
        return True, "Known commands only — no AI model required."
    if spec.protocol == "omlx":
        from .planner import DEFAULT, _omlx, _weights
        try:
            _omlx()
            _weights(chosen_model or DEFAULT)
            return True, f"oMLX and weights for {chosen_model or DEFAULT} found on this Mac."
        except RuntimeError as err:
            return False, str(err)
    if spec.protocol in ("claude-cli", "codex-cli", "gemini-cli", "opencode-cli"):
        if not _find_cli(spec.cli):
            return False, f"`{spec.cli}` CLI was not found in PATH."
        return True, f"`{spec.cli}` CLI is installed and ready."
    url = (base_url or spec.base_url).strip()
    if not url:
        return False, f"Enter a base URL for {spec.name}."
    try:
        if spec.protocol == "openrouter":
            from .openrouter import OpenRouter
            with OpenRouter(chosen_model or None, api_key) as brain:
                return True, f"Connected to OpenRouter ({brain.model})."
        if spec.protocol == "openai":
            with OpenAICompatible(
                chosen_model or None,
                url,
                api_key,
                name=spec.name,
                provider_id=pid,
                env_key=spec.env_key,
                needs_key=spec.needs_key,
                verify=False,
            ) as brain:
                models = brain.list_models()
                count = f" ({len(models)} models available)" if models else ""
                return True, f"Connected to {spec.name} · {brain.model}{count}."
        if spec.protocol == "anthropic":
            with AnthropicAPI(chosen_model or None, api_key, url, name=spec.name, provider_id=pid, env_key=spec.env_key) as brain:
                brain.list_models()
                return True, f"Connected to {spec.name} · {brain.model}."
        if spec.protocol == "gemini":
            with GeminiAPI(chosen_model or None, api_key, url, name=spec.name, env_key=spec.env_key) as brain:
                brain.list_models()
                return True, f"Connected to {spec.name} · {brain.model}."
    except RuntimeError as err:
        return False, _scrub(str(err), api_key)
    return False, f"Unsupported protocol: {spec.protocol}"


def catalog_payload() -> dict:
    """Full catalog + local availability + reader profiles as JSON-serializable dict."""
    env = dict(os.environ)
    items = []
    for spec in PROVIDERS.values():
        available, badge = detect_availability(spec, env)
        item = asdict(spec)
        item["suggested_models"] = list(spec.suggested_models)
        item["alt_env_keys"] = list(spec.alt_env_keys)
        item["available"] = available
        item["badge"] = badge
        items.append(item)
    return {
        "providers": items,
        "profiles": discover_profiles(),
    }


def _cli_main() -> None:
    ap = argparse.ArgumentParser(description="Inspect and test Silent Dive AI providers.")
    ap.add_argument("--catalog", action="store_true", help="Print provider catalog and local availability as JSON")
    ap.add_argument("--models", metavar="PROVIDER", help="List available models for PROVIDER as JSON")
    ap.add_argument("--test", metavar="PROVIDER", help="Test connectivity for PROVIDER as JSON")
    ap.add_argument("--model", default="")
    ap.add_argument("--base-url", default="")
    ap.add_argument("--api-key-env", default="", help="Env var name holding the API key to test (keeps keys off argv)")
    a = ap.parse_args()
    api_key = os.environ.get(a.api_key_env, "") if a.api_key_env else os.environ.get("SILENT_DIVE_API_KEY", "")
    if a.catalog:
        print(json.dumps(catalog_payload()))
        return
    if a.models:
        if not api_key and (spec := PROVIDERS.get(parse_brain(a.models)[0])) and spec.env_key:
            api_key = os.environ.get(spec.env_key, "")
        print(json.dumps(fetch_models(a.models, a.base_url, api_key)))
        return
    if a.test:
        if not api_key and (spec := PROVIDERS.get(parse_brain(a.test)[0])) and spec.env_key:
            api_key = os.environ.get(spec.env_key, "")
        ok, message = test_provider(a.test, a.model, a.base_url, api_key)
        print(json.dumps({"ok": ok, "message": message}))
        return
    ap.print_help()


if __name__ == "__main__":
    _cli_main()
