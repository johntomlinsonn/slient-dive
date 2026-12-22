"""The user's own Codex CLI, signed in with ChatGPT, doing the thinking instead of the local model.

    with Codex() as brain:
        brain.chat(system, user)      # -> the reply

Finding the CLI, locking it down and talking to it are Freefall's (vendor/freefall/.../providers/chatgpt.py). Its whole
"chatgpt" provider is not used: it answers everything with commands, also when Freefall asks whether a task is done.
"""

import asyncio
import base64
import shutil
import sys
import tempfile
import threading

from . import VENDOR

# Freefall's module needs nothing outside the standard library. No bytecode: nothing is written into vendor/.
_bytecode, sys.dont_write_bytecode = sys.dont_write_bytecode, True
sys.path.append(str(VENDOR / "freefall/src"))
from freefall.providers import chatgpt  # noqa: E402

sys.dont_write_bytecode = _bytecode

TIMEOUT = 45
NOT_INSTALLED = "Codex is not installed. Install it, then run `codex login` in Terminal."
SIGN_IN = "Codex is not signed in with ChatGPT. Run `codex login` in Terminal."
LIMIT = "Your ChatGPT usage limit is reached. Try again later."
# Leaves out what Codex adds by itself. It still reads the user's own ~/.codex/AGENTS.md; no setting stops that.
CONFIG = {"web_search": "disabled", "include_environment_context": False, "include_permissions_instructions": False,
          "skills": {"include_instructions": False}}
# Plain HTTPS to the same server: Codex opens a WebSocket for each new thread, which is slower (median 1.9 s against 1.5 s), and
# when the server refuses it, Codex tries five times first. No notify: the user's own would run after every turn.
LAUNCH = ["-c", "notify=[]", "-c", 'model_provider="chatgpt_https"', "-c",
          'model_providers.chatgpt_https={name="ChatGPT over HTTPS",base_url="https://chatgpt.com/backend-api/codex",'
          'wire_api="responses",requires_openai_auth=true,supports_websockets=false}']
# A turn that only answers has these. Anything else is a tool.
ITEMS = {"userMessage", "agentMessage", "reasoning", "plan", "contextCompaction"}


def _explain(error: str) -> str:
    low = error.lower()
    if "usage limit" in low or "usagelimit" in low:
        return LIMIT
    if "unauthorized" in low or "not signed in" in low:
        return SIGN_IN
    return error


class Codex:
    """One `codex app-server` that lives as long as the `with` block; each request is a new thread that is not saved."""

    def __init__(self, model: str | None = None):
        path = chatgpt.find_codex()
        if not path:
            raise RuntimeError(NOT_INSTALLED)
        self._dir = tempfile.mkdtemp(prefix="sd-codex-")  # an empty working folder
        self._client, self._closed, self._lock = None, False, asyncio.Lock()
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        try:
            self._argv = chatgpt.launch_argv(path) + LAUNCH
            models = self._run(self._models())
        except BaseException:
            self.close()
            raise
        if not model:
            # On the practice sessions the one made for computer use got 89 of 97 right, the fast one 70 to 77, equally fast.
            model = next((m["model"] for word in ("computer use", "fast") for m in models if not m.get("hidden")
                          and word in m.get("description", "").lower() and "legacy" not in m["description"].lower()), "")
        self.model = model
        efforts = next((m.get("supportedReasoningEfforts") for m in models if m["model"] == model), None)
        self._effort = efforts[0]["reasoningEffort"] if efforts else "low"  # listed from lowest to highest

    def _run(self, work):
        future = asyncio.run_coroutine_threadsafe(work, self._loop)
        try:
            return future.result()
        except RuntimeError as error:
            raise RuntimeError(_explain(str(error))) from error
        except BaseException:
            future.cancel()
            raise

    async def _ready(self):
        """The running app-server, started again if it stopped."""
        async with self._lock:
            if self._closed:
                raise RuntimeError("Codex is closed")
            if self._client and not self._client.closed:
                return self._client
            if self._client:
                await self._client.close()
            transport = chatgpt.ProcessTransport(self._argv, self._dir)
            await transport.start()
            client = chatgpt.CodexClient(transport)
            try:
                await client.start()
                await chatgpt.verify_no_mcp(client, chatgpt.disabled_mcp_servers(self._argv))
                if (client.account or {}).get("type") != "chatgpt":  # an API key would be billed
                    raise RuntimeError(SIGN_IN)
            except BaseException:
                await client.close()
                raise
            self._client = client
            return client

    async def _models(self) -> list:
        return (await (await self._ready()).request("model/list", {}))["data"]

    async def _turn(self, system: str, parts: list) -> str:
        client = await self._ready()
        params = {"baseInstructions": system, "sandbox": "read-only", "approvalPolicy": "never", "ephemeral": True,
                  "cwd": self._dir, "config": CONFIG, "serviceName": "silent-dive"}
        if self.model:
            params["model"] = self.model
        thread = (await client.request("thread/start", params))["thread"]["id"]
        queue = client.subscribe(thread)
        turn, done, reply = "", False, ""
        try:
            turn = (await client.request("turn/start", {
                "threadId": thread, "effort": self._effort,
                "input": [p | {"text_elements": []} if p["type"] == "text" else p for p in parts]}))["turn"]["id"]
            while True:
                message = await queue.get()
                if message is None:
                    raise RuntimeError("Codex stopped before it answered")
                method, data = message.get("method"), message.get("params") or {}
                item = data.get("item") or {}
                if "id" in message:  # Codex asks for a tool or an approval
                    await chatgpt.ChatGPTProvider._deny(client, message)
                    raise RuntimeError(f"Codex tried to use a tool ({method}), so it was stopped")
                if method == "item/started" and item.get("type") not in ITEMS:
                    raise RuntimeError(f"Codex tried to use a tool ({item.get('type')}), so it was stopped")
                if method == "item/completed" and item.get("type") == "agentMessage":
                    reply = item.get("text") or ""
                error = data.get("error") if method == "error" and not data.get("willRetry") else None
                if method == "turn/completed":
                    done = True
                    if data["turn"].get("status") != "completed":
                        error = data["turn"].get("error") or {}
                if error is not None:
                    words = chatgpt.codex_error("Codex failed", error, self.model)
                    raise RuntimeError(f"{words} {error.get('codexErrorInfo') or ''}".strip())
                if done:
                    return reply.strip()
        finally:
            client.unsubscribe(thread)
            if turn and not done and not client.closed:
                try:
                    await client.request("turn/interrupt", {"threadId": thread, "turnId": turn}, timeout=5)
                except RuntimeError:
                    pass  # the error that brought us here is the one to report

    async def _chat(self, system: str, parts: list) -> str:
        try:
            async with asyncio.timeout(TIMEOUT):
                for _ in range(2):  # now and then it ends a turn without a word
                    if reply := await self._turn(system, parts):
                        return reply
                return ""  # each caller has its own way on without an answer
        except TimeoutError:
            raise RuntimeError(f"Codex did not answer in {TIMEOUT} s") from None

    def chat(self, system: str, user: str, max_tokens: int = 700, picture: bytes | None = None) -> str:
        # Codex takes no length limit. 1 only means "get ready": nothing about the screen is sent.
        if max_tokens == 1:
            self._run(self._ready())
            return ""
        parts = [{"type": "text", "text": user}]
        if picture:
            parts.insert(0, {"type": "image", "url": "data:image/jpeg;base64," + base64.b64encode(picture).decode()})
        return self._run(self._chat(system, parts))

    async def _stop(self) -> None:
        async with self._lock:
            self._closed = True
            if self._client:
                await self._client.close()
        await asyncio.sleep(0)  # lets the cancelled readers finish

    def close(self) -> None:
        if self._loop.is_closed():
            return
        self._run(self._stop())
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join()
        self._loop.close()
        shutil.rmtree(self._dir, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
