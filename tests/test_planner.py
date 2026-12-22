"""The planner wrapper against a fake `omlx`, plus one real model where oMLX is installed."""

import sys
import tempfile
from pathlib import Path

import pytest

from silent_dive import planner

FAKE = f"""#!PYTHON
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
args = sys.argv[1:]
open(os.environ["FAKE_ARGS"], "w").write(json.dumps([os.getpid(), args]))
if os.environ.get("FAKE_DIE"):
    sys.exit("boom")

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        ok = self.headers["Authorization"] == "Bearer " + os.environ["OMLX_API_KEY"]
        self.send_response(200 if ok else 401)
        self.end_headers()
        self.wfile.write(json.dumps({{"choices": [{{"message": {{"content": " hi "}}}}]}}).encode())

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.do_GET()

HTTPServer(("127.0.0.1", int(args[args.index("--port") + 1])), Handler).serve_forever()
"""


def interpreter(folder) -> str:
    """This Python, by a path a #! line can hold: macOS cannot start a #! path with a space in it (a checkout in
    "AI Projects", say), so the stand-in runs from a link in pytest's own folder. The stand-in needs only the stdlib."""
    link = folder / "python"
    if not link.exists():
        link.symlink_to(sys.executable)
    return str(link)


@pytest.fixture
def fake(tmp_path, monkeypatch):
    exe = tmp_path / "omlx"
    exe.write_text(FAKE.replace("#!PYTHON", "#!" + interpreter(tmp_path), 1))
    exe.chmod(0o755)
    (tmp_path / "config.json").write_text("{}")
    monkeypatch.setattr(planner, "_omlx", lambda: str(exe))
    monkeypatch.setitem(planner.MODELS, planner.DEFAULT, tmp_path)
    monkeypatch.setenv("FAKE_ARGS", str(tmp_path / "args"))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return tmp_path


def test_serves_on_loopback_and_stops_even_after_an_error(fake):
    with pytest.raises(KeyError):
        with planner.Planner() as p:
            proc, args = p._proc, (fake / "args").read_text()
            assert p.provider == f"openai-compatible:{planner.DEFAULT}"
            assert p.env["FREEFALL_OPENAI_COMPATIBLE_BASE_URL"].startswith("http://127.0.0.1:")
            assert p.env["OPENAI_COMPATIBLE_API_KEY"] not in args
            assert '"--host", "127.0.0.1"' in args
            assert p.chat("s", "u") == "hi"
            raise KeyError
    assert proc.poll() is not None
    assert not list(fake.glob("sd-omlx-*"))


def test_a_picture_goes_before_the_text(monkeypatch):
    brain, sent = planner.Planner.__new__(planner.Planner), []
    monkeypatch.setattr(brain, "_complete", lambda messages, max_tokens: sent.append(messages[1]["content"]), raising=False)
    brain.chat("s", "where", picture=b"hi")
    brain.chat("s", "where")
    brain.chat("s", "where", 1, picture=b"hi")
    image = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,aGk="}}
    assert sent == [[image, {"type": "text", "text": "where"}], "where", "where"]


def test_server_that_dies_says_why(fake, monkeypatch):
    monkeypatch.setenv("FAKE_DIE", "1")
    with pytest.raises(RuntimeError, match="boom"):
        planner.Planner()
    assert not list(fake.glob("sd-omlx-*"))


def test_missing_model_or_omlx(monkeypatch, tmp_path):
    monkeypatch.setattr(planner, "_omlx", lambda: "omlx")
    with pytest.raises(RuntimeError, match="unknown model"):
        planner.Planner("nope")
    monkeypatch.setitem(planner.MODELS, planner.DEFAULT, tmp_path / "gone")
    with pytest.raises(RuntimeError, match="not on disk"):
        planner.Planner()
    monkeypatch.undo()
    monkeypatch.setattr(planner.shutil, "which", lambda _: None)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    with pytest.raises(RuntimeError, match="omlx is not installed"):
        planner.Planner()


def _missing() -> bool:
    try:
        planner._omlx()
        planner._weights(planner.DEFAULT)
    except RuntimeError:
        return True
    return False


@pytest.mark.skipif(_missing(), reason="omlx or the default model is missing")
def test_real_model_answers_without_thinking():
    with planner.Planner() as p:
        assert "ready" in p.chat("You answer briefly.", "Reply with the single word ready.").lower()
