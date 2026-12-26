"""A model at openrouter.ai as the brain, over one HTTPS connection that stays open between calls.

    with OpenRouter(None, key) as brain:
        brain.chat(system, user)
"""

import base64
import http.client
import json
import re
import threading
import time
from urllib.parse import urlsplit

from .usage import Used, openai

URL = "https://openrouter.ai/api/v1"
DEFAULT = "anthropic/claude-haiku-5.5"
TIMEOUT = 30
ERRORS = {401: "OpenRouter refused the key: check OPENROUTER_API_KEY in .env",
          402: "no credit left on OpenRouter",
          404: "OpenRouter has no host for {model}: check the name (hosts that train on your data are left out)",
          429: "OpenRouter's limit is reached (free models allow only a few requests): try again later"}


class OpenRouter:
    def __init__(self, model: str | None, key: str):
        self.model = model or DEFAULT
        self.provider = f"openrouter:{self.model}"
        key = key.strip()
        if not key:
            raise RuntimeError("no OpenRouter key: put OPENROUTER_API_KEY in .env (make one at openrouter.ai/keys)")
        # http.client quotes a header it cannot send in its error, key and all.
        if not re.fullmatch(r"[!-~]+", key):
            raise RuntimeError("OPENROUTER_API_KEY in .env has spaces or odd characters in it: copy it again")
        self.env = {"OPENROUTER_API_KEY": key}
        url = urlsplit(URL)
        if url.scheme != "https" and url.hostname != "127.0.0.1":
            raise RuntimeError("the OpenRouter address must be https")
        connection = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        self._conn = connection(url.netloc, timeout=TIMEOUT)
        self._path = url.path
        self._lock = threading.Lock()
        self._think = self._no_temperature = False
        self.used = Used()
        try:
            self._call("GET", "/key")
        except BaseException:
            self.close()
            raise

    def _send(self, method: str, path: str, body: bytes | None):
        """(status, headers, bytes). A kept connection that was dropped is opened again, once."""
        headers = {"Authorization": f"Bearer {self.env['OPENROUTER_API_KEY']}", "Content-Type": "application/json"}
        with self._lock:
            while True:
                kept = self._conn.sock is not None
                try:
                    self._conn.request(method, self._path + path, body, headers)
                    response = self._conn.getresponse()
                    return response.status, response.headers, response.read()
                except (OSError, http.client.HTTPException) as error:
                    self._conn.close()
                    if isinstance(error, TimeoutError):
                        raise RuntimeError(f"OpenRouter did not answer in {TIMEOUT} s") from None
                    if not kept:
                        raise RuntimeError("cannot reach OpenRouter: check the network") from None

    def _call(self, method: str, path: str, payload: dict | None = None) -> dict:
        """The reply, or RuntimeError with .status and words for the user."""
        body = None if payload is None else json.dumps(payload).encode()
        for again in (True, False):
            status, headers, data = self._send(method, path, body)
            try:
                reply = json.loads(data)
                choice = (reply.get("choices") or [{}])[0]
                error = reply.get("error") or choice.get("error")
            except (ValueError, AttributeError):
                reply, error = None, None
            if status == 200 and reply is not None and not error:
                return reply
            if status == 200:  # the host failed after OpenRouter had already said OK
                code = error.get("code") if isinstance(error, dict) else None
                status = code if isinstance(code, int) else 502
            wait = headers.get("Retry-After", "")
            if again and (status == 429 or status >= 500) and wait.isdigit() and int(wait) <= 2:
                time.sleep(int(wait))
                continue
            break
        said = str(error.get("message", "") if isinstance(error, dict) else error or "")
        if status in ERRORS:
            words = ERRORS[status].format(model=self.model)
        elif status >= 500:
            words = f"OpenRouter is having trouble (HTTP {status}): try again"
        else:
            words = f"OpenRouter said no (HTTP {status}): {said.replace(self.env['OPENROUTER_API_KEY'], '***')[:160]}"
        failure = RuntimeError(words)
        failure.status, failure.said = status, said.lower()
        raise failure

    def chat(self, system: str, user: str, max_tokens: int = 700, picture: bytes | None = None) -> str:
        if max_tokens == 1:  # get ready: the connection only, nothing from the screen
            self._call("GET", "/key")
            return ""
        if self.model.startswith("anthropic/"):  # Anthropic caches only what is marked
            system = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
        if picture:
            url = "data:image/jpeg;base64," + base64.b64encode(picture).decode()
            user = [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": user}]
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        while True:
            payload = {"model": self.model, "messages": messages, "max_tokens": max_tokens,
                       "reasoning": {"enabled": False},
                       "provider": {"sort": "latency", "data_collection": "deny"}}
            if self._think:  # reasoning counts against max_tokens
                payload |= {"reasoning": {"effort": "low", "exclude": True}, "max_tokens": max_tokens + 2048}
            if not self._no_temperature:
                payload["temperature"] = 0
            try:
                reply = self._call("POST", "/chat/completions", payload)
                break
            except RuntimeError as error:
                status, said = getattr(error, "status", 0), getattr(error, "said", "")
                if status == 400 and "reasoning is mandatory" in said and not self._think:
                    self._think = True
                elif status == 400 and "temperature" in said and "temperature" in payload:
                    self._no_temperature = True
                else:
                    raise
        self.used.add(**openai(reply.get("usage")))
        try:
            return (reply["choices"][0]["message"].get("content") or "").strip()
        except (LookupError, TypeError, AttributeError):
            raise RuntimeError("OpenRouter sent no reply: try again") from None

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
