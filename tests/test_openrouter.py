import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from silent_dive import openrouter

KEY = "sk-or-test-not-real"
OK = (200, {"choices": [{"message": {"content": " hello \n"}}]}, {})


def refusal(status, message="nope", headers={}):
    return status, {"error": {"code": status, "message": message}}, headers


class Fake(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def answer(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length)) if length else None
        server = self.server
        server.seen.append((self.command, self.path, dict(self.headers), body, self.client_address))
        status, reply, headers = server.replies.pop(0) if server.replies else OK
        data = json.dumps(reply).encode()
        self.send_response(status)
        for name, value in {"Content-Length": str(len(data)), **headers}.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)
        self.close_connection = server.drop  # without saying so, as an idle server does

    do_GET = do_POST = answer


@pytest.fixture
def server(monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), Fake)
    server.seen, server.replies, server.drop = [], [], False
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    monkeypatch.setattr(openrouter, "URL", f"http://127.0.0.1:{server.server_port}/api/v1")
    yield server
    server.shutdown()
    server.server_close()


def test_payload_and_key_only_in_header(server):
    with openrouter.OpenRouter(None, KEY) as brain:
        assert brain.chat("sys", "usr", 50) == "hello"
    assert brain.provider == "openrouter:anthropic/claude-haiku-5.5"
    assert brain.env == {"OPENROUTER_API_KEY": KEY} and KEY not in repr(brain)
    assert [s[:2] for s in server.seen] == [("GET", "/api/v1/key"), ("POST", "/api/v1/chat/completions")]
    _, path, headers, body, _ = server.seen[1]
    assert headers["Authorization"] == f"Bearer {KEY}" and KEY not in path + json.dumps(body)
    assert body == {
        "model": "anthropic/claude-haiku-5.5", "max_tokens": 50, "temperature": 0, "reasoning": {"enabled": False},
        "provider": {"sort": "latency", "data_collection": "deny"},
        "messages": [{"role": "system", "content": [
            {"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}]},
            {"role": "user", "content": "usr"}]}
    assert server.seen[0][4] == server.seen[1][4]  # one connection


def test_fallbacks_are_remembered(server):
    brain = openrouter.OpenRouter("some/model", KEY)
    server.replies = [refusal(400, "Reasoning is mandatory for this endpoint"),
                      refusal(400, "temperature is not supported")]
    assert brain.chat("sys", "usr", 50) == "hello"
    brain.chat("sys", "usr", 50)
    body = server.seen[-1][3]
    assert body["reasoning"] == {"effort": "low", "exclude": True} and body["max_tokens"] == 2098
    assert "temperature" not in body and body["messages"][0]["content"] == "sys"
    assert len(server.seen) == 5


def test_warm_sends_no_content(server):
    brain = openrouter.OpenRouter(None, KEY)
    assert brain.chat("secret screen", "secret screen", 1) == ""
    assert [s[0] for s in server.seen] == ["GET", "GET"] and server.seen[1][3] is None


def test_reconnects(server):
    server.drop = True
    brain = openrouter.OpenRouter(None, KEY)
    assert brain.chat("sys", "usr") == "hello"
    assert server.seen[0][4] != server.seen[1][4]


@pytest.mark.parametrize("reply, words", [
    (refusal(401), "refused the key"),
    (refusal(402), "no credit left"),
    (refusal(404), "no host for anthropic/claude-haiku-5.5"),
    (refusal(429), "limit is reached"),
    (refusal(503), "having trouble"),
    (refusal(400, f"bad {KEY}"), r"HTTP 400\): bad \*\*\*"),
    ((200, {"error": {"code": 402, "message": KEY}}, {}), "no credit left"),
    ((200, {"choices": [{"error": {"message": "host fell over"}}]}, {}), "having trouble"),
    ((200, {}, {}), "no reply"),
])
def test_errors(server, reply, words):
    brain = openrouter.OpenRouter(None, KEY)
    server.replies = [reply]
    with pytest.raises(RuntimeError, match=words) as error:
        brain.chat("sys", "usr")
    assert KEY not in str(error.value)


def test_short_retry_after_is_retried_once(server):
    brain = openrouter.OpenRouter(None, KEY)
    server.replies = [refusal(429, headers={"Retry-After": "0"})]
    assert brain.chat("sys", "usr") == "hello"
    server.replies = [refusal(429, headers={"Retry-After": "60"})]
    with pytest.raises(RuntimeError):
        brain.chat("sys", "usr")
    assert len(server.seen) == 4


def test_start_errors(server, monkeypatch):
    server.replies = [refusal(401)]
    with pytest.raises(RuntimeError, match="refused the key"):
        openrouter.OpenRouter(None, KEY)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY in .env"):
        openrouter.OpenRouter(None, "")
    with pytest.raises(RuntimeError) as error:
        openrouter.OpenRouter(None, f"{KEY}\nx")
    assert KEY not in str(error.value)
    with socket.socket() as closed:
        closed.bind(("127.0.0.1", 0))
        monkeypatch.setattr(openrouter, "URL", f"http://127.0.0.1:{closed.getsockname()[1]}/api/v1")
    with pytest.raises(RuntimeError, match="cannot reach"):
        openrouter.OpenRouter(None, KEY)
    monkeypatch.setattr(openrouter, "URL", "http://example.com/api/v1")
    with pytest.raises(RuntimeError, match="https"):
        openrouter.OpenRouter(None, KEY)


def test_a_picture_goes_before_the_text_and_is_not_kept(server):
    brain = openrouter.OpenRouter(None, KEY)
    assert brain.chat("sys", "where", picture=b"hi") == "hello"
    body = server.seen[-1][3]
    assert body["provider"]["data_collection"] == "deny"
    assert body["messages"][1]["content"] == [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,aGk="}}, {"type": "text", "text": "where"}]
    assert brain.chat("sys", "where", 1, picture=b"hi") == "" and server.seen[-1][3] is None
