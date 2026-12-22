import json
import os
import threading
import time
import urllib.error
import urllib.request

import pytest

from silent_dive import bridge, claude_code
from silent_dive.claude_code import ClaudeCode
from test_act import interpreter

# Speaks the stream-json protocol. The message text picks what goes wrong.
FAKE = """#!{python}
import json, os, sys, time
log = lambda **what: open({log!r}, "a").write(json.dumps(what | {{"pid": os.getpid()}}) + "\\n")
system = open(sys.argv[sys.argv.index("--system-prompt-file") + 1]).read()
log(argv=sys.argv[1:], cwd=os.getcwd(), system=system, env=sorted(os.environ))
line = sys.stdin.readline()
if not line:
    sys.exit()
content = json.loads(line)["message"]["content"]
log(content=content)
text = content if isinstance(content, str) else " ".join(b['text'] for b in content if b["type"] == "text")
say = lambda **event: print(json.dumps(event), flush=True)
say(type="system", subtype="init", tools=["Bash"] if "TOOLS" in text else [], mcp_servers=[])
if "HANG" in text:
    time.sleep(60)
errors = {{"LOGIN": "Not logged in · Please run /login", "LIMIT": "Claude AI usage limit reached|123"}}
if text in errors:
    say(type="result", subtype="success", is_error=True, result=errors[text])
    sys.exit(1)
say(type="result", subtype="success", is_error=False, result="  re: " + text + "\\n")
"""


@pytest.fixture
def log(tmp_path, monkeypatch):
    path = tmp_path / "log"
    fake = tmp_path / "claude"
    fake.write_text(FAKE.format(python=interpreter(tmp_path), log=str(path)))
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "made-up")
    monkeypatch.setenv("CLAUDECODE", "1")
    return lambda: [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def wait_for(found):
    end = time.monotonic() + 3
    while not found() and time.monotonic() < end:
        time.sleep(0.01)
    return found()


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def test_chat_flags_and_spares(log):
    with ClaudeCode() as brain:
        assert brain.chat("sys", "screen words", 1) == ""
        assert wait_for(lambda: len(log()) == 1)
        first = log()[0]
        brain.chat("sys", "screen words", 1)
        assert brain.chat("sys", "screen words") == "re: screen words"
        assert brain.chat("sys", "more") == "re: more"
        assert wait_for(lambda: sum("argv" in e for e in log()) == 3)
    started = [e for e in log() if "argv" in e]
    asked = [e for e in log() if "content" in e]
    assert asked[0]["pid"] == first["pid"] and asked[1]["pid"] != first["pid"]  # the spare, then its successor
    assert asked[1]["pid"] == started[1]["pid"]
    argv = first["argv"]
    assert argv[argv.index("--tools") + 1] == "" and argv[argv.index("--setting-sources") + 1] == ""
    assert argv[argv.index("--model") + 1] == "haiku" and "sys" not in argv and first["system"] == "sys"
    assert {"--strict-mcp-config", "--safe-mode", "--no-session-persistence", "--disable-slash-commands"} <= set(argv)
    assert not any("screen words" in a for e in started for a in e["argv"])
    assert not os.path.exists(first["cwd"])
    assert "ANTHROPIC_API_KEY" not in first["env"] and "CLAUDECODE" not in first["env"] and "HOME" in first["env"]
    assert not any(alive(e["pid"]) for e in started)


def test_two_threads(log):
    with ClaudeCode("sonnet") as brain:
        got = {}
        threads = [threading.Thread(target=lambda w=w: got.update({w: brain.chat("sys", w)})) for w in ("a", "b")]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert got == {"a": "re: a", "b": "re: b"}
    assert len({e["pid"] for e in log() if "content" in e}) == 2


@pytest.mark.parametrize("words,message", [("TOOLS", "tools or MCP"), ("LOGIN", "not signed in"),
                                           ("LIMIT", "usage limit"), ("HANG", "within")])
def test_errors(log, monkeypatch, words, message):
    if words == "HANG":
        monkeypatch.setattr(claude_code, "TIMEOUT", 0.5)
    with ClaudeCode() as brain, pytest.raises(RuntimeError, match=message):
        brain.chat("sys", words)
    assert not any(alive(e["pid"]) for e in log())


def test_not_installed(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(RuntimeError, match="not installed"):
        ClaudeCode()


def test_bridge(log):
    http = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGk="}}
    messages = [{"role": "system", "content": "sys"},
                {"role": "user", "content": [image, {"type": "text", "text": "what is this"}]}]
    with ClaudeCode() as brain:
        url, key = brain.env["FREEFALL_OPENAI_COMPATIBLE_BASE_URL"], brain.env["OPENAI_COMPATIBLE_API_KEY"]

        def post(path="/chat/completions", key=key, **body):
            request = urllib.request.Request(url + path, json.dumps(body).encode(), {"Authorization": f"Bearer {key}"})
            with http.open(request, timeout=5) as response:
                return response.read().decode()

        assert json.loads(post(messages=messages))["choices"][0]["message"]["content"] == "re: what is this"
        first, done = post(messages=messages, stream=True).strip().split("\n\n")
        assert json.loads(first[6:])["choices"][0]["delta"]["content"] == "re: what is this" and done == "data: [DONE]"
        sent = [e for e in log() if "content" in e][0]["content"]
        assert sent[0]["source"] == {"type": "base64", "media_type": "image/png", "data": "aGk="}
        web = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://x.test/a.png"}}]}]
        for status, wrong in ((401, {"key": "no", "messages": messages}), (404, {"path": "/models"}),
                              (400, {"messages": web}), (502, {"messages": [{"role": "user", "content": "LIMIT"}]})):
            with pytest.raises(urllib.error.HTTPError) as error:
                post(**wrong)
            assert error.value.code == status
        bridge.MAX_BODY, size = 10, bridge.MAX_BODY
        try:
            with pytest.raises((urllib.error.URLError, ConnectionError)):
                post(messages=messages)
        finally:
            bridge.MAX_BODY = size
    assert not any(alive(e["pid"]) for e in log())
