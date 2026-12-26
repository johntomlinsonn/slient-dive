"""The user's own Claude Code CLI as the brain, on their plan. No tools, only text and pictures in, text out.

    with ClaudeCode() as brain:
        brain.chat(system, user)      # -> the reply
"""

import base64
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
from pathlib import Path

from .usage import Used, anthropic

DEFAULT = "haiku"
TIMEOUT = 45
SPARES = 4  # one waiting process per system prompt: the planner with and without a picture, the helper
# No tools, hooks, MCP servers, plugins, CLAUDE.md or memory, and nothing saved to disk.
FLAGS = ["-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose", "--safe-mode",
         "--tools", "", "--strict-mcp-config", "--setting-sources", "", "--no-session-persistence",
         "--disable-slash-commands", "--effort", "low"]
LIMIT = re.compile(r"usage limit|limit reached|hit your .{0,30}limit", re.I)
SIGN_IN = re.compile(r"not logged in|/login|authentication|oauth", re.I)


def _env() -> dict[str, str]:
    """Without what a surrounding Claude Code session sets, or an API key that would be billed instead of the plan."""
    env = {k: v for k, v in os.environ.items()
           if k == "CLAUDE_CONFIG_DIR" or not k.startswith(("CLAUDE", "ANTHROPIC_"))}
    return env | {"MAX_THINKING_TOKENS": "0", "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
                  "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
                  # Our question is new each time, yet Claude Code pays to have it kept: for five minutes that is 1.25 times
                  # the price of reading it, for the hour it takes by itself twice the price.
                  "FORCE_PROMPT_CACHING_5M": "1"}


def _kill(proc: subprocess.Popen) -> None:
    """The process and whatever it started."""
    try:
        os.killpg(proc.pid, signal.SIGKILL)  # nothing to save: sessions are not kept
    except (ProcessLookupError, PermissionError):
        pass
    proc.wait()


def _stop(proc: subprocess.Popen) -> None:
    _kill(proc)
    for pipe in (proc.stdin, proc.stdout):
        try:
            pipe.close()
        except OSError:
            pass


class ClaudeCode:
    """A spare `claude` waits for each system prompt. Each process answers one request, so nothing carries over."""

    def __init__(self, model: str | None = None):
        self.model = model or DEFAULT
        self._exe = shutil.which("claude")
        if not self._exe:
            raise RuntimeError("Claude Code is not installed: there is no `claude` command")
        self._lock = threading.Lock()
        self._spares: dict[str, subprocess.Popen] = {}
        self._live: set[subprocess.Popen] = set()
        self._closed = False
        self.used = Used()
        self._cwd = tempfile.mkdtemp(prefix="sd-claude-")

    def _start(self, system: str) -> subprocess.Popen:
        """With the lock held."""
        if self._closed:
            raise RuntimeError("Claude Code is closed")
        # In a private file: it lists the installed apps, and every program can read a command line.
        prompt = Path(self._cwd, f"{hashlib.sha256(system.encode()).hexdigest()}.txt")
        prompt.write_text(system, encoding="utf-8")
        try:
            proc = subprocess.Popen(
                [self._exe, *FLAGS, "--model", self.model, "--system-prompt-file", str(prompt)], cwd=self._cwd, env=_env(),
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8",
                errors="replace", start_new_session=True)
        except OSError as error:
            raise RuntimeError(f"Claude Code did not start: {error}") from error
        self._live.add(proc)
        return proc

    def _spare(self, system: str) -> None:
        """With the lock held."""
        old = self._spares.pop(system, None)
        if not old or old.poll() is not None:
            if old:
                self._end(old)
            old = self._start(system)
        self._spares[system] = old  # the newest goes last
        while len(self._spares) > SPARES:
            self._end(self._spares.pop(next(iter(self._spares))))

    def _end(self, proc: subprocess.Popen) -> None:
        self._live.discard(proc)
        _stop(proc)

    def chat(self, system: str, user: str, max_tokens: int = 700, picture: bytes | None = None) -> str:
        if max_tokens == 1:  # only get ready
            with self._lock:
                self._spare(system)
            return ""
        parts = [{"type": "text", "text": user}]
        if picture:
            parts.insert(0, {"type": "image", "url": "data:image/jpeg;base64," + base64.b64encode(picture).decode()})
        return self._ask(system, parts)

    def _ask(self, system: str, parts: list) -> str:
        content = [_block(p) for p in parts]
        with self._lock:
            proc = self._spares.pop(system, None)
            if not proc or proc.poll() is not None:
                if proc:
                    self._end(proc)
                proc = self._start(system)
            self._spare(system)  # for next time
        expired = threading.Event()
        timer = threading.Timer(TIMEOUT, lambda: (expired.set(), _kill(proc)))
        timer.start()
        try:
            return self._reply(proc, content)
        except (OSError, ValueError) as error:  # the pipe went away under us
            if expired.is_set():
                raise RuntimeError(f"Claude did not answer within {TIMEOUT} seconds") from error
            raise RuntimeError(f"Claude Code stopped without answering: {error}") from error
        except RuntimeError as error:
            if expired.is_set():
                raise RuntimeError(f"Claude did not answer within {TIMEOUT} seconds") from error
            raise
        finally:
            timer.cancel()
            timer.join()
            with self._lock:
                self._end(proc)

    def _reply(self, proc: subprocess.Popen, content: list) -> str:
        proc.stdin.write(json.dumps({"type": "user", "message": {"role": "user", "content": content}}) + "\n")
        proc.stdin.close()
        checked, limited, other = False, False, []
        for line in proc.stdout:
            try:
                event = json.loads(line)
                kind = event["type"]
            except (ValueError, KeyError, TypeError):
                other = [*other, line.strip()][-5:]
                continue
            if kind == "system" and event.get("subtype") == "init":
                if event.get("tools") != [] or event.get("mcp_servers") != []:
                    raise RuntimeError("Claude Code loaded tools or MCP servers, so it was not used")
                checked = True
            elif kind == "rate_limit_event":
                limited = (event.get("rate_limit_info") or {}).get("status") == "rejected"
            elif kind == "result":
                self.used.add(**anthropic(event.get("usage")), dollars=event.get("total_cost_usd"))
                text = str(event.get("result") or "; ".join(event.get("errors") or []) or event.get("subtype"))
                if event.get("is_error") or event.get("subtype") != "success":
                    raise _error(text, event.get("api_error_status"), limited)
                if not checked:
                    raise RuntimeError("Claude Code did not say which tools it loaded, so it was not used")
                return text.strip()
        raise _error(" ".join(other) or "no reply", None, limited)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._spares.clear()
            for proc in list(self._live):
                _kill(proc)  # a thread reading it then sees the end, and closes the pipes
        shutil.rmtree(self._cwd, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _block(part: dict) -> dict:
    if part["type"] == "text":
        return part
    kind, data = part["url"].removeprefix("data:").split(";base64,")
    return {"type": "image", "source": {"type": "base64", "media_type": kind, "data": data}}


def _error(text: str, status, limited: bool) -> RuntimeError:
    if limited or status == 429 or LIMIT.search(text):
        return RuntimeError(f"Your Claude usage limit is reached: {text[:200]}")
    if status == 401 or SIGN_IN.search(text):
        return RuntimeError("Claude Code is not signed in: run `claude` once in Terminal and sign in "
                            "(`claude auth status` tells)")
    return RuntimeError(f"Claude Code failed: {text[:300]}")
