"""A local vision model for Freefall to plan with, served by oMLX on loopback only.

    with Planner() as planner:
        planner.provider, planner.env  # for Freefall's --provider and its environment
"""

import base64
import json
import os
import secrets
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

# Served name -> directory on disk. Freefall picks its coordinate grid from the name (commands.model_space),
# hence the "qwen3.5-" prefix: Qwen3.8 is that architecture and points on the same 0-1000 grid.
# Both are Qwen3.8 27B; the first writes twice as fast (it drafts words ahead) and is used when it is on disk. Smaller
# models and 35B mixtures answer sooner but not well enough: Qwen3.6 35B got 62% of tests/tasks right against 88%, and
# emptied the trash when asked to shut down.
MODELS = {"qwen3.5-qwen3.8-27b-mtp": Path.home() / ".lmstudio/models/underlotus/Qwen3.8-27B-heretic-ara-oQ4e-mtp",
          "qwen3.5-qwen3.8-27b-4bit": Path.home() / ".lmstudio/models/lmstudio-community/Qwen3.8-27B-MLX-4bit"}
DEFAULT = next((name for name, path in MODELS.items() if (path / "config.json").exists()), "qwen3.5-qwen3.8-27b-4bit")
START_TIMEOUT = 180
# A proxy from the environment must never see loopback traffic.
_HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _omlx() -> str:
    path = shutil.which("omlx") or str(Path.home() / ".omlx/bin/omlx")
    if not os.access(path, os.X_OK):
        raise RuntimeError(f"omlx is not installed: {path} is missing")
    return path


def _weights(name: str) -> Path:
    if name not in MODELS:
        raise RuntimeError(f"unknown model {name!r}; pick one of {', '.join(MODELS)}")
    path = MODELS[name]
    if (path / "snapshots").is_dir():  # Hugging Face cache layout
        path = next((p for p in (path / "snapshots").iterdir() if (p / "config.json").exists()), path)
    if not (path / "config.json").exists():
        raise RuntimeError(f"model {name} is not on disk: {path}")
    return path


class Planner:
    """An `omlx serve` of one model that lives as long as the `with` block."""

    def __init__(self, model: str | None = None):
        self.model = model or DEFAULT
        omlx, weights = _omlx(), _weights(self.model)
        self.provider = f"openai-compatible:{self.model}"
        self._home = Path(tempfile.mkdtemp(prefix="sd-omlx-"))
        self._proc = None
        try:
            # A throwaway base path leaves the user's oMLX settings alone; the model dir holds only this model.
            (self._home / "models").mkdir()
            (self._home / "models" / self.model).symlink_to(weights)
            # Freefall sends no thinking switch to this provider, so the server turns it off.
            (self._home / "model_settings.json").write_text(
                json.dumps({"version": 1, "models": {self.model: {"enable_thinking": False, "mtp_enabled": self.model.endswith("-mtp")}}}))
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            self.url = f"http://127.0.0.1:{port}/v1"
            # oMLX allows any web origin, so even on loopback it needs a key. In the environment, not argv.
            key = secrets.token_hex(16)
            self.env = {"FREEFALL_OPENAI_COMPATIBLE_BASE_URL": self.url, "OPENAI_COMPATIBLE_API_KEY": key}
            env = {k: v for k, v in os.environ.items() if not k.startswith("OMLX_")}
            env |= {"OMLX_API_KEY": key, "OMLX_BASE_PATH": str(self._home), "HF_HUB_OFFLINE": "1"}
            with open(self._home / "server.log", "w") as log:
                # ponytail: a SIGKILLed parent leaves the server running; add a watchdog if that bites.
                self._proc = subprocess.Popen(
                    [omlx, "serve", "--host", "127.0.0.1", "--port", str(port), "--base-path", str(self._home),
                     "--model-dir", str(self._home / "models"), "--no-hf-cache", "--headless"],
                    env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            self._wait()
        except BaseException:
            self.close()
            raise

    def _request(self, path: str, body: dict | None = None, timeout: float = 120) -> dict:
        request = urllib.request.Request(
            self.url + path, None if body is None else json.dumps(body).encode(),
            {"Content-Type": "application/json", "Authorization": f"Bearer {self.env['OPENAI_COMPATIBLE_API_KEY']}"})
        with _HTTP.open(request, timeout=timeout) as response:
            return json.load(response)

    def _complete(self, messages: list, max_tokens: int) -> str:
        reply = self._request("/chat/completions", {
            "model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}})
        return (reply["choices"][0]["message"].get("content") or "").strip()

    def _wait(self) -> None:
        """Until the server is up and has answered one image request, so the first real one is fast."""
        deadline = time.monotonic() + START_TIMEOUT
        while True:
            if self._proc.poll() is not None or time.monotonic() > deadline:
                tail = (self._home / "server.log").read_text(errors="replace")[-1500:]
                raise RuntimeError(f"omlx serve did not start:\n{tail}")
            try:
                self._request("/models", timeout=2)
                break
            except OSError:
                time.sleep(0.2)
        jpeg = cv2.imencode(".jpg", np.full((720, 1280, 3), 128, np.uint8))[1].tobytes()
        url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()
        full = time.monotonic() + 20
        while True:
            try:
                self._complete([{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "ok"}]}], 1)
                return
            except OSError as error:
                # 507: no memory. After a quick restart the model of the last run is still on its way out.
                if getattr(error, "code", 0) != 507 or time.monotonic() > full:
                    raise RuntimeError(f"model {self.model} did not answer: {error}") from error
                time.sleep(1)

    def chat(self, system: str, user: str, max_tokens: int = 700, picture: bytes | None = None) -> str:
        if picture and max_tokens != 1:  # 1 only means "get ready"
            url = "data:image/jpeg;base64," + base64.b64encode(picture).decode()
            user = [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": user}]
        return self._complete(
            [{"role": "system", "content": system}, {"role": "user", "content": user}], max_tokens)

    def close(self) -> None:
        if self._proc:
            self._proc.terminate()
            try:
                self._proc.wait(15)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
            self._proc = None
        shutil.rmtree(self._home, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
