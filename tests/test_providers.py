"""Tests for universal provider adapters, config.json sync, ask levels, blocked apps, and terminal app launch."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from silent_dive import app as mac_app
from silent_dive import live, memory, providers, recipe, settings
from silent_dive.recipe import Plan


class FakeAPI(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def handle_any(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length)) if length else None
        self.server.seen.append((self.command, self.path, dict(self.headers), body))
        status, reply = self.server.replies.pop(0) if self.server.replies else (200, {})
        data = json.dumps(reply).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = handle_any


@pytest.fixture
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeAPI)
    srv.seen, srv.replies = [], []
    threading.Thread(target=srv.serve_forever, args=(0.01,), daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


def test_parse_brain_shorthand_and_aliases():
    assert providers.parse_brain("openai/gpt-4.1-mini") == ("openai", "gpt-4.1-mini")
    assert providers.parse_brain("openrouter/anthropic/claude-haiku-5.5") == ("openrouter", "anthropic/claude-haiku-5.5")
    assert providers.parse_brain("ollama/qwen2.5vl:7b") == ("ollama", "qwen2.5vl:7b")
    assert providers.parse_brain("chatgpt") == ("codex", None)
    assert providers.parse_brain("claude-code", "sonnet") == ("claude", "sonnet")
    assert providers.parse_brain("lm-studio") == ("lmstudio", None)
    assert providers.parse_brain("custom") == ("openai-compatible", None)


def test_openai_compatible_chat_vision_and_fallbacks(server):
    url = f"http://127.0.0.1:{server.server_port}/v1"
    server.replies = [
        (200, {"data": [{"id": "auto-model"}]}),
        (400, {"error": {"message": "Use max_completion_tokens instead of max_tokens"}}),
        (400, {"error": {"message": "temperature is not supported"}}),
        (200, {"choices": [{"message": {"content": " ok "}}]}),
    ]
    with providers.OpenAICompatible(None, url, "sk-secret-key", name="TestAI", provider_id="openai") as brain:
        assert brain.model == "auto-model"
        assert "sk-secret-key" not in repr(brain)
        assert brain.chat("sys", "usr", 50, picture=b"img") == "ok"
        assert brain.chat("sys", "usr", 1) == ""
    last_body = server.seen[-1][3]
    assert last_body["max_completion_tokens"] == 50
    assert "temperature" not in last_body
    assert last_body["messages"][1]["content"][0]["type"] == "image_url"
    assert server.seen[-1][2]["Authorization"] == "Bearer sk-secret-key"


def test_openai_compatible_blocks_insecure_remote_and_scrubs_key(server):
    with pytest.raises(RuntimeError, match="https://"):
        providers.OpenAICompatible("m", "http://example.com/v1", "sk-secret")
    url = f"http://127.0.0.1:{server.server_port}/v1"
    server.replies = [(400, {"error": {"message": "bad key sk-secret-999"}})]
    with providers.OpenAICompatible("m", url, "sk-secret-999", verify=False) as brain:
        with pytest.raises(RuntimeError) as exc:
            brain.chat("sys", "usr")
        assert "sk-secret-999" not in str(exc.value)
        assert "***" in str(exc.value)


def test_anthropic_api_adapter(server):
    url = f"http://127.0.0.1:{server.server_port}"
    server.replies = [(200, {"content": [{"type": "text", "text": " done "}]})]
    with providers.AnthropicAPI("claude-3-5-haiku-latest", "sk-ant-test", url) as brain:
        assert brain.chat("sys", "hello", 100, picture=b"jpg") == "done"
    method, path, headers, body = server.seen[0]
    assert (method, path) == ("POST", "/v1/messages")
    assert headers["x-api-key"] == "sk-ant-test"
    assert headers["anthropic-version"] == "2023-06-01"
    assert body["system"] == "sys"
    assert body["messages"][0]["content"][0]["type"] == "image"


def test_gemini_api_adapter(server):
    url = f"http://127.0.0.1:{server.server_port}"
    server.replies = [(200, {"candidates": [{"content": {"parts": [{"text": " hi "}]}}]})]
    with providers.GeminiAPI("gemini-2.5-flash", "gk-test", url) as brain:
        assert brain.chat("sys", "hello", 100, picture=b"jpg") == "hi"
    method, path, headers, body = server.seen[0]
    assert (method, path) == ("POST", "/v1beta/models/gemini-2.5-flash:generateContent")
    assert headers["x-goog-api-key"] == "gk-test"
    assert body["systemInstruction"] == {"parts": [{"text": "sys"}]}
    assert body["contents"][0]["parts"][0]["inlineData"]["mimeType"] == "image/jpeg"


def test_config_json_roundtrip_and_precedence(tmp_path, monkeypatch):
    for name in settings.NAMES:
        monkeypatch.delenv(name, raising=False)
    cfg = tmp_path / "config.json"
    env_file = tmp_path / ".env"
    settings.save_config(
        {
            "provider": "openai",
            "models": {"openai": "gpt-4.1-mini"},
            "speed": "fast",
            "ask_level": "strict",
            "blocked_apps": ["1Password", "Terminal"],
            "untrusted_local": False,
        },
        cfg,
    )
    loaded = settings.settings(env_file, config=cfg)
    assert loaded["SILENT_DIVE_BRAIN"] == "openai"
    assert loaded["SILENT_DIVE_MODEL"] == "gpt-4.1-mini"
    assert loaded["SILENT_DIVE_SPEED"] == "fast"
    assert loaded["SILENT_DIVE_ASK"] == "strict"
    assert loaded["SILENT_DIVE_BLOCKED_APPS"] == "1Password, Terminal"
    assert loaded["SILENT_DIVE_UNTRUSTED_LOCAL"] == "0"

    # .env overrides config.json, and real environment overrides both.
    env_file.write_text("SILENT_DIVE_SPEED=deliberate\n")
    monkeypatch.setenv("SILENT_DIVE_ASK", "relaxed")
    overridden = settings.settings(env_file, config=cfg)
    assert overridden["SILENT_DIVE_SPEED"] == "deliberate"
    assert overridden["SILENT_DIVE_ASK"] == "relaxed"


def test_strict_ask_level_and_blocked_apps(monkeypatch):
    notes_app = Path("/Applications/Notes.app")
    blocked_app = Path("/Applications/1Password.app")
    monkeypatch.setattr(live.recipe, "installed", lambda: {"notes": notes_app, "1password": blocked_app})
    monkeypatch.setattr(live.recipe, "SETTLE", 0)
    monkeypatch.setattr(live.recipe, "ASK_ALL", False)
    monkeypatch.setattr(live.recipe, "BLOCKED_APPS", set())
    mem = memory.Memory(":memory:")

    # Blocked front app refuses before running any action.
    fake_panel = NS(slowly=0.0)
    live.set_up(fake_panel, "balanced", Path("/nowhere"), ask_level="strict", blocked_apps="1Password, Terminal")
    assert recipe.ASK_ALL is True
    assert recipe.is_blocked("1Password") and recipe.is_blocked("terminal") and not recipe.is_blocked("Notes")

    panel_blocked = NS(
        ask=lambda *a, **k: True,
        front=lambda: blocked_app,
        press=lambda *_: pytest.fail("must not press in blocked app"),
        read=lambda *_, **k: {},
    )
    with ThreadPoolExecutor(1) as pool:
        do = live.doer(panel_blocked, None, True, lambda: False, pool, mem)
        status, said = do("go back", lambda _: None)
    assert status == "failed" and "blocked" in said.lower()

    # Strict mode asks even for ordinary known commands and non-risky planner plans.
    asks = []
    pressed = []
    panel_notes = NS(
        ask=lambda title, text, cancelled: asks.append(title) or False,
        front=lambda: notes_app,
        press=lambda *k: pressed.append(k),
        read=lambda *_, **k: {},
    )
    with ThreadPoolExecutor(1) as pool:
        do = live.doer(panel_notes, None, True, lambda: False, pool, mem)
        status, _ = do("go back", lambda _: None)
    assert status == "cancelled" and len(asks) == 1 and pressed == []

    # Strict doubt() asks for non-risky click/press steps too.
    plan = Plan(notes_app, (("press", "cmd+n"),))
    assert recipe.doubt(plan, {"menus": [("File > New", "cmd+n")], "items": []}, "new note") == ["Notes: ⌘N"]
    monkeypatch.setattr(live.recipe, "ASK_ALL", False)
    assert recipe.doubt(plan, {"menus": [("File > New", "cmd+n")], "items": []}, "new note") == []


def test_app_launch_decision_and_flag_forwarding():
    base = NS(headless=False, replay=None, app=False, participant="p2", act=True, no_planner=False,
              more_commands=True, free_text=False, save_takes=True, no_trust_checks=False, ask="strict",
              block_app=["1Password"], setup=True, activate=False)
    assert mac_app.should_launch_app(base, is_tty=True, env={}) is True
    assert mac_app.should_launch_app(base, is_tty=False, env={}) is False
    assert mac_app.should_launch_app(base, is_tty=True, env={"SILENT_DIVE_APP": "1"}) is False
    assert mac_app.should_launch_app(base, is_tty=True, env={"PYTEST_CURRENT_TEST": "x"}) is False
    assert mac_app.should_launch_app(NS(**vars(base) | {"headless": True}), is_tty=True, env={}) is False
    assert mac_app.should_launch_app(NS(**vars(base) | {"replay": Path("x.mp4")}), is_tty=True, env={}) is False
    assert mac_app.should_launch_app(NS(**vars(base) | {"app": True}), is_tty=False, env={}) is True

    forwarded = mac_app.forward_flags(base)
    assert forwarded == [
        "--participant", "p2", "--act", "--more-commands", "--save-takes",
        "--ask", "strict", "--block-app", "1Password", "--setup",
    ]
