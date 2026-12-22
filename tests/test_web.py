import http.client
import json
import threading

import numpy as np
import pytest

from silent_dive import web
from silent_dive.clip import save_clip


class Model:
    def read(self, crops):
        return f"{len(crops)} frames"


class Ranker:
    model, commands, threshold = Model(), ["open maps"], -5.0


@pytest.fixture
def ask(monkeypatch):
    monkeypatch.setattr(web, "score_commands", lambda *_: ([("open maps", -9.0)], -1.0))
    monkeypatch.setattr(web, "track_all", lambda frames, times: np.zeros((len(frames), 478, 2)) + 0.5)
    monkeypatch.setattr(web, "crop_mouth", lambda frames, times, points: frames)
    server = web.make_server(Ranker(), 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def ask(method, path, body=None, **headers):
        c = http.client.HTTPConnection("127.0.0.1", server.server_port)
        c.request(method, path, body, headers)
        r = c.getresponse()
        return r.status, r.read().decode()

    yield ask
    server.shutdown()
    server.server_close()


def video(tmp_path, n):
    meta = dict(phrase="x", mode="mouthed", kind="demo", participant="p", session="s", take=1)
    c = save_clip(np.zeros((n, 64, 64, 3), np.uint8), np.arange(n) / 30, np.zeros((n, 478, 2)), meta, root=tmp_path)
    return (c.path / "video.mp4").read_bytes()


def test_page_lists_the_commands(ask):
    status, page = ask("GET", "/")
    assert status == 200 and '"open system settings"' in page and "/*" not in page.split("<main>")[0] and "/*DATA*/" not in page
    assert ask("GET", "/../pyproject.toml")[0] == 404


def test_reads_a_video(ask, tmp_path):
    status, out = ask("POST", "/read", video(tmp_path, 30))
    out = json.loads(out)
    assert (status, out["text"], out["top"], out["sure"]) == (200, "30 frames", ["open maps"], False)


def test_still_lips_get_a_message(ask, tmp_path, monkeypatch):
    monkeypatch.setattr(web, "score_commands", lambda *_: ([("go back", -9.0)], float("inf")))
    status, out = ask("POST", "/read", video(tmp_path, 30))
    assert status == 422 and "no words" in out


def test_bad_input_gets_a_message_not_a_crash(ask, tmp_path):
    assert "Too short" in ask("POST", "/read", video(tmp_path, 5))[1]
    assert "empty" in ask("POST", "/read", b"not a video")[1]
    assert ask("POST", "/read", b"")[0] == 400


def test_other_websites_are_refused(ask):
    assert ask("POST", "/read", b"x", Origin="https://evil.example")[0] == 400
    assert ask("GET", "/", Host="evil.example")[0] == 404
