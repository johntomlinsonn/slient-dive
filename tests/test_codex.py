"""The Codex brain against a fake `codex` that speaks the app-server protocol. No real Codex is run."""

import json
import os
import threading
import urllib.request

import pytest

from silent_dive import codex
from test_act import interpreter

FAKE = r'''
import json, os, sys
from pathlib import Path

here = Path(__file__).parent
mode = (here / "mode").read_text()
args = sys.argv[1:]

def log(**entry):
    with open(here / "log", "a") as out:
        out.write(json.dumps(entry) + "\n")

if args[:2] == ["features", "list"]:
    sys.exit(print("shell_tool stable true\napps stable true\nplugins stable true"))
if "mcp" in args:
    sys.exit(print(json.dumps([{"name": "node_repl"}])))

log(argv=args, pid=os.getpid(), cwd=os.getcwd(), files=os.listdir("."), env=sorted(os.environ))

def send(**message):
    print(json.dumps(message), flush=True)

def note(method, thread, **params):
    send(method=method, params={"threadId": thread, **params})

def answer(thread, text):
    note("item/started", thread, item={"type": "agentMessage"})
    note("item/completed", thread, item={"type": "agentMessage", "text": f"  {text}\n"})
    note("turn/completed", thread, turn={"status": "completed"})

threads, held = 0, []
for line in sys.stdin:
    message = json.loads(line)
    log(got=message)
    method, rid, params = message.get("method"), message.get("id"), message.get("params") or {}
    if method == "account/read":
        send(id=rid, result={"account": None if mode == "signed-out" else {"type": "chatgpt"}})
    elif method == "mcpServerStatus/list":
        send(id=rid, result={"data": [{"name": "node_repl", "tools": {}}]})
    elif method == "model/list":
        efforts = [{"reasoningEffort": "minimal"}, {"reasoningEffort": "high"}]
        send(id=rid, result={"data": [
            {"model": "big", "description": "Deep work", "isDefault": True},
            {"model": "old-mini", "description": "Legacy fast model"},
            {"model": "tiny", "description": "Fast and affordable", "supportedReasoningEfforts": efforts}]})
    elif method == "thread/start":
        threads += 1
        send(id=rid, result={"thread": {"id": f"t{threads}"}})
    elif method == "turn/start":
        thread, text = params["threadId"], params["input"][0]["text"]
        send(id=rid, result={"turn": {"id": "u" + thread}})
        if mode == "tool":
            note("item/started", thread, item={"type": "commandExecution"})
        elif mode == "approval":
            send(id=99, method="item/commandExecution/requestApproval", params={"threadId": thread})
        elif mode == "limit":
            note("turn/completed", thread,
                 turn={"status": "failed", "error": {"message": "nope", "codexErrorInfo": "usageLimitExceeded"}})
        elif mode == "die":
            sys.exit(1)
        elif mode == "pair":
            held.append((thread, text))
            if len(held) == 2:
                for thread, text in reversed(held):
                    answer(thread, "re " + text)
        elif mode != "silent":
            answer(thread, "re " + text)
    elif rid is not None and method:
        send(id=rid, result={})
'''


@pytest.fixture
def fake(tmp_path, monkeypatch):
    script = tmp_path / "codex"
    script.write_text(f"#!{interpreter(tmp_path)}\n{FAKE}")
    script.chmod(0o755)
    monkeypatch.setenv("FREEFALL_CODEX_BIN", str(script))
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-key")

    class Fake:
        def mode(self, name):
            (tmp_path / "mode").write_text(name)

        def log(self):
            return [json.loads(line) for line in (tmp_path / "log").read_text().splitlines()]

        def got(self, method):
            return [e["got"] for e in self.log() if e.get("got", {}).get("method") == method]

        def gone(self):
            for pid in [e["pid"] for e in self.log() if "pid" in e]:
                with pytest.raises(ProcessLookupError):
                    os.kill(pid, 0)

    fake = Fake()
    fake.mode("ok")
    return fake


def test_locked_down_and_one_thread_per_request(fake):
    with codex.Codex() as brain:
        assert (brain.model, brain.provider) == ("tiny", "openai-compatible:codex")
        assert [brain.chat("be brief", "one"), brain.chat("be brief", "two")] == ["re one", "re two"]
    started = next(e for e in fake.log() if "argv" in e)
    argv = started["argv"]
    assert argv[0] == "app-server" and "shell_tool" in argv and "plugins" in argv
    assert "mcp_servers.node_repl.enabled=false" in argv and 'web_search="disabled"' in argv
    assert started["files"] == [] and "OPENAI_API_KEY" not in started["env"]
    threads = [m["params"] for m in fake.got("thread/start")]
    assert len(threads) == 2
    for params in threads:
        assert (params["sandbox"], params["approvalPolicy"], params["ephemeral"]) == ("read-only", "never", True)
        assert "dynamicTools" not in params and params["model"] == "tiny"
    assert [m["params"]["effort"] for m in fake.got("turn/start")] == ["minimal", "minimal"]
    fake.gone()


def test_freefall_gets_plain_answers_and_its_pictures_go_along(fake):
    picture = "data:image/png;base64,aGk="
    messages = [{"role": "system", "content": "answer in JSON"},
                {"role": "user", "content": [{"type": "text", "text": "done?"},
                                             {"type": "image_url", "image_url": {"url": picture}}]}]
    with codex.Codex() as brain:
        request = urllib.request.Request(brain.env["FREEFALL_OPENAI_COMPATIBLE_BASE_URL"] + "/chat/completions",
                                         json.dumps({"messages": messages}).encode(),
                                         {"Authorization": f"Bearer {brain.env['OPENAI_COMPATIBLE_API_KEY']}"})
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=5) as response:
            assert json.load(response)["choices"][0]["message"]["content"] == "re done?"
    assert fake.got("thread/start")[0]["params"]["baseInstructions"] == "answer in JSON"
    assert fake.got("turn/start")[0]["params"]["input"][1] == {"type": "image", "url": picture}
    fake.gone()


def test_warm_sends_no_text(fake):
    with codex.Codex("big") as brain:
        assert brain.model == "big"
        assert brain.chat("SCREEN", "SCREEN", 1) == ""
    assert not fake.got("thread/start") and "SCREEN" not in json.dumps(fake.log())


def test_two_threads_at_once(fake):
    fake.mode("pair")
    replies = {}
    with codex.Codex() as brain:
        workers = [threading.Thread(target=lambda w=w: replies.update({w: brain.chat("s", w)})) for w in ("a", "b")]
        for worker in workers:
            worker.start()
        brain.chat("s", "s", 1)
        for worker in workers:
            worker.join(5)
    assert replies == {"a": "re a", "b": "re b"}
    assert len(fake.got("initialize")) == 1
    fake.gone()


@pytest.mark.parametrize("mode, words", [("tool", "tried to use a tool"), ("approval", "tried to use a tool"),
                                         ("limit", "usage limit is reached"), ("die", "stopped before"),
                                         ("silent", "did not answer in")])
def test_errors(fake, monkeypatch, mode, words):
    fake.mode(mode)
    monkeypatch.setattr(codex, "TIMEOUT", 0.3)
    with codex.Codex() as brain:
        with pytest.raises(RuntimeError, match=words):
            brain.chat("s", "u")
    if mode in ("tool", "approval", "silent"):
        assert fake.got("turn/interrupt")
    if mode == "approval":
        assert {"id": 99, "result": {"decision": "cancel"}} in [e.get("got") for e in fake.log()]
    fake.gone()


def test_not_signed_in(fake):
    fake.mode("signed-out")
    with pytest.raises(RuntimeError, match="codex login"):
        codex.Codex()
    fake.gone()


def test_not_installed(monkeypatch):
    monkeypatch.setenv("FREEFALL_CODEX_BIN", "/nowhere/codex")
    with pytest.raises(RuntimeError, match="not installed"):
        codex.Codex()
