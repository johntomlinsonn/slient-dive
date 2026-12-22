"""A loopback OpenAI-style endpoint, so Freefall can look at the screen through a brain that is not a web service.

    bridge = Bridge("codex", ask)        # ask(system, parts) -> the reply
    bridge.provider, bridge.env          # for Freefall

parts: {"type": "text", "text": ...} and {"type": "image", "url": "data:image/..."}.
"""

import base64
import hmac
import json
import re
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_BODY = 20 * 1024 * 1024


class Bridge(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, name: str, ask):
        self.name, self.ask, self.key = name, ask, secrets.token_hex(16)
        super().__init__(("127.0.0.1", 0), _Handler)
        self.provider = f"openai-compatible:{name}"
        self.env = {"FREEFALL_OPENAI_COMPATIBLE_BASE_URL": f"http://127.0.0.1:{self.server_port}/v1",
                    "OPENAI_COMPATIBLE_API_KEY": self.key}
        threading.Thread(target=self.serve_forever, args=(0.05,), daemon=True).start()

    def handle_error(self, request, client_address):
        pass  # Freefall hung up, as its judge does when it is out of time

    def close(self) -> None:
        self.shutdown()
        self.server_close()


def _parts(messages: list) -> tuple[str, list]:
    """OpenAI chat messages as one system prompt and the parts of one user message."""
    system, parts = [], []
    for message in messages:
        role, content = message["role"], message.get("content") or ""
        given = [{"type": "text", "text": content}] if isinstance(content, str) else content
        if role == "system":
            system += [p["text"] for p in given]
            continue
        if role == "assistant":
            parts.append({"type": "text", "text": "Your earlier reply:"})
        for part in given:
            if part["type"] == "image_url":
                url = part["image_url"]["url"]
                base64.b64decode(re.fullmatch(r"data:image/(?:jpeg|png|gif|webp);base64,(.+)", url)[1], validate=True)
                parts.append({"type": "image", "url": url})
            elif part["text"]:
                parts.append({"type": "text", "text": part["text"]})
    if not parts:
        raise ValueError("no message")
    return "\n\n".join(system), parts


class _Handler(BaseHTTPRequestHandler):
    timeout = 45

    def log_message(self, *args):
        pass

    def _send(self, status: int, body: str, kind: str = "application/json") -> None:
        data = body.encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _fail(self, status: int, message: str) -> None:
        self._send(status, json.dumps({"error": {"message": message}}))

    def do_POST(self):
        sent = self.headers.get("Authorization", "").encode()
        if not hmac.compare_digest(sent, f"Bearer {self.server.key}".encode()):
            return self._fail(401, "wrong key")
        if self.path != "/v1/chat/completions":
            return self._fail(404, "no such path")
        length = self.headers.get("Content-Length", "")
        if not length.isdigit() or int(length) > MAX_BODY:
            return self._fail(413, "body too large or of unknown size")
        try:
            body = json.loads(self.rfile.read(int(length)))
            system, parts = _parts(body["messages"])
        except (ValueError, KeyError, TypeError, AttributeError):
            return self._fail(400, "not a chat request with text or data-URL images")
        try:
            text = self.server.ask(system, parts)
        except RuntimeError as error:
            return self._fail(502, str(error))
        choice = {"index": 0, "finish_reason": "stop"}
        reply = {"id": self.server.name, "model": self.server.name, "object": "chat.completion"}
        if not body.get("stream"):
            message = {"role": "assistant", "content": text}
            return self._send(200, json.dumps(reply | {"choices": [choice | {"message": message}]}))
        chunk = reply | {"object": "chat.completion.chunk", "choices": [choice | {"delta": {"content": text}}]}
        self._send(200, f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n", "text/event-stream")
