import http.client
import io
import json
import sys
import threading

import av
import numpy as np
import pytest

from silent_dive import browse, record
from silent_dive.clip import list_clips
from silent_dive.requests import REQUESTS
from silent_dive.phrases import CLASSIFIER, COMMANDS, IDLE_CLIPS, OFF_LIST, fold_of

RATE = record.RATE
rng = np.random.default_rng(0)
QUIET = (rng.standard_normal(RATE) * 0.001).astype(np.float32)
LOUD = (rng.standard_normal(RATE) * 0.1).astype(np.float32)


def test_queue_order_and_counts():
    q = record.build_queue()
    assert q == record.build_queue()
    assert len(q) == 2 * len(COMMANDS) + len(OFF_LIST) + IDLE_CLIPS + 5 * len(CLASSIFIER)
    commands = record.build_queue("command")
    assert [m for _, m, _, _ in commands[:2]] == ["aloud", "mouthed"]
    phrases = [p for _, m, p, _ in commands if m == "mouthed"]
    assert sorted(phrases) == sorted(COMMANDS)
    assert all(fold_of(a) != fold_of(b) for a, b in zip(phrases, phrases[1:]))
    assert all(m == "mouthed" for _, m, _, _ in record.build_queue("offlist"))


def test_resume():
    class Fake:
        def __init__(self, kind, mode, phrase, take, session):
            self.meta = dict(kind=kind, mode=mode, phrase=phrase, take=take, session=session)

    q = record.build_queue()
    command, classifier = q[0], record.build_queue("classifier")[0]
    clips = [Fake(*command, "s1"), Fake(*classifier, "s1")]
    assert command not in record.pending(q, clips, "s2")
    assert classifier not in record.pending(q, clips, "s1")
    assert classifier in record.pending(q, clips, "s2")


def test_quality_check():
    quiet, loud = record.loudness(QUIET, RATE), record.loudness(LOUD, RATE)
    assert quiet == pytest.approx(-60, abs=2) and loud == pytest.approx(-20, abs=2)
    assert record.check("mouthed", 1, 1, quiet, -60) is None
    assert "Not silent" in record.check("mouthed", 1, 1, loud, -60)
    assert record.check("aloud", 1, 1, loud, -60) is None
    assert "Heard nothing" in record.check("aloud", 1, 1, quiet, -60)
    assert record.check("idle", 3, 1, loud, -60) is None
    assert "short" in record.check("mouthed", 0.4, 1, quiet, -60)
    assert "tracked" in record.check("mouthed", 1, 0.89, quiet, -60)
    assert "No sound" in record.check("mouthed", 1, 1, record.loudness(QUIET[:0], RATE), -60)


def media(audio=None, frames=24):
    """What the browser sends: video, sound or both in one file."""
    out = io.BytesIO()
    with av.open(out, "w", format="matroska") as f:
        v = f.add_stream("libx264", rate=30) if frames else None
        a = f.add_stream("pcm_s16le", rate=RATE, layout="mono") if audio is not None else None
        if v:
            v.width, v.height, v.pix_fmt = 128, 72, "yuv420p"
            for _ in range(frames):
                f.mux(v.encode(av.VideoFrame.from_ndarray(np.full((72, 128, 3), 90, np.uint8), format="rgb24")))
            f.mux(v.encode())
        if a:
            x = av.AudioFrame.from_ndarray((audio[None] * 32767).astype(np.int16), format="s16", layout="mono")
            x.sample_rate = RATE
            f.mux(a.encode(x))
            f.mux(a.encode())
    return out.getvalue()


@pytest.fixture
def recorder(tmp_path, monkeypatch):
    monkeypatch.setattr(record, "track_all", lambda frames, times: np.full((len(frames), 478, 2), 0.5, np.float32))
    monkeypatch.setattr(record, "RUNS", tmp_path / "runs")
    queue = [("command", "mouthed", "open mail app", 1), ("command", "aloud", "open mail app", 1)]
    r = record.Recorder(queue, "p1", "s1", tmp_path / "recordings")
    assert r.act("noise", 0, media(QUIET, frames=0))["ready"]
    return r


def test_saves_a_quiet_mouthed_take(recorder):
    out = recorder.act("take", 0, media(QUIET))
    [clip] = list_clips(recorder.root)
    assert (out["message"], out["at"], out["left"], out["mode"]) == ("Saved.", 1, 1, "aloud")
    assert clip.meta["silent"] and clip.meta["tracked"] == 1 and clip.meta["phrase"] == "open mail app"
    assert clip.times[0] == 0 and len(clip.frames()) == len(clip.times) == 24
    assert (clip.path / "audio.wav").exists()


@pytest.mark.parametrize("body, why", [(media(LOUD), "Not silent"), (media(), "No sound"), (media(QUIET, 5), "Too short"),
                                       (media(QUIET, 1), "Too short"), (b"junk", "empty"), (media(QUIET, 0), "empty")])
def test_refuses_a_bad_take(recorder, body, why):
    out = recorder.act("take", 0, body)
    assert why in out["message"] and out["left"] == 2 and list_clips(recorder.root) == []


def test_a_dead_microphone_blocks_recording(recorder):
    assert not recorder.act("noise", 0, media(QUIET * 0, frames=0))["ready"]
    recorder.act("take", 0, media(QUIET))
    assert list_clips(recorder.root) == []


def test_redo_and_skip(recorder):
    recorder.act("take", 0, media(QUIET))
    out = recorder.act("redo", 1)
    assert (out["at"], out["left"], out["redo"]) == (0, 2, False) and list_clips(recorder.root) == []
    assert recorder.act("skip", 0)["at"] == 1
    assert recorder.act("skip", 1)["phrase"] is None and recorder.state()["left"] == 2


def test_a_late_request_never_lands_on_another_phrase(recorder):
    recorder.act("skip", 0)
    for action in ("take", "skip", "redo"):
        assert "out of date" in recorder.act(action, 0, media(LOUD))["message"]
    assert recorder.at == 1 and list_clips(recorder.root) == []


def test_tuning_blocks_recording_and_shows_its_output(recorder, monkeypatch):
    popen, wait = record.subprocess.Popen, "print('fold 1', flush=True); input()"
    asked = []
    monkeypatch.setattr(record.subprocess, "Popen", lambda args, **kw: asked.append(args) or popen(
        [sys.executable, "-c", wait], stdin=record.subprocess.PIPE, **kw))
    assert recorder.act("tune", 0)["tuning"]
    assert asked[0][3:] == ["silent_dive.tune", "--participant", "p1", "--root", str(recorder.root)]
    assert "Tuning is running" in recorder.act("take", 0, media(QUIET))["message"] and list_clips(recorder.root) == []
    recorder.tuning.communicate(b"\n")
    out = recorder.state()
    assert out["tuned"] and not out["tuning"] and "fold 1" in out["log"]


def test_quick_tune_keeps_what_it_replaces(recorder, monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(record, "RUNS", tmp_path)
    monkeypatch.setattr(record.subprocess, "Popen", lambda args, **kw: asked.append(args))
    (tmp_path / "tuned-p1.pth").write_bytes(b"full tune")
    recorder.fast, recorder.queue = True, []  # every phrase was recorded in an earlier sitting
    recorder.tune(b"")
    assert asked[0][-1] == "--fast"
    assert (tmp_path / "tuned-p1.pth.bak").read_bytes() == b"full tune"


def test_progress_moves_forward_and_counts_down():
    log, shares = "", []
    for line in ("[Chaplin] Caching 6 visual views", "[Chaplin] Training Conv-LoRA epoch 1/14...",
                 "[Chaplin] Training Conv-LoRA epoch 14/14...", "[fast_tune:fast] Chaplin tuned on 20 clips",
                 "[Auto-AVSR] Caching 6 visual views", "[Auto-AVSR] Training Conv-LoRA epoch 7/14...",
                 "[fast_tune:fast] Auto-AVSR tuned on 20 clips"):
        log += line + "\n"
        shares.append(record.progress(log, 10, 2)[0])
    assert shares == sorted(shares) and 0.08 < shares[0] < 0.2 and shares[-1] == 0.98
    assert record.progress("", 5, 2)[1] == 40 and record.progress("", 500, 2)[1] == 3


def test_accuracy_test_uses_unrecorded_phrases_and_saves_nothing(recorder, monkeypatch):
    first = record.ONBOARD_EVAL_PROMPTS[0]
    assert first not in record.test_phrases({first}) and len(record.test_phrases({first})) == 10
    phrase = recorder.state()["test"][0]
    recorder.reader = lambda frames, times: phrase
    out = recorder.test(0, media(QUIET))
    assert out["right"] == out["of"] == len(phrase.split()) and list_clips(recorder.root) == []
    recorder.reader = lambda frames, times: ""
    assert recorder.test(0, media(QUIET))["right"] == 0
    assert "out of date" in recorder.test(99, media(QUIET))["message"]


def test_server(recorder):
    server = record.make_server(recorder, lambda rgb, t: np.full((478, 2), 0.5 if rgb.any() else np.nan), 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def ask(method, path, body=None, **headers):
        c = http.client.HTTPConnection("127.0.0.1", server.server_port)
        c.request(method, path, body, headers)
        r = c.getresponse()
        return r.status, r.read().decode()

    try:
        status, page = ask("GET", "/")
        assert status == 200 and '{"participant": "p1"}' in page and "/*" not in page.split("<main>")[0]
        assert json.loads(ask("GET", "/state")[1])["total"] == 2
        assert len(json.loads(ask("POST", "/track", media())[1])["lips"]) > 20
        assert ask("POST", "/track", b"junk")[0] == 400
        assert json.loads(ask("POST", "/take?0", media(QUIET))[1])["message"] == "Saved."
        for path in ("/state?1", "/act?1", "/__init__?1", "/skip", "/skip?x"):
            assert ask("POST", path)[0] == 400
        assert ask("POST", "/redo?1", Origin="https://evil.example")[0] == 400
        assert ask("GET", "/state", Host="evil.example")[0] == 404
        assert len(list_clips(recorder.root)) == 1
    finally:
        server.shutdown()
        server.server_close()


def test_bad_names_rejected():
    for bad in ("../x", "Jack", "a" * 21, ""):
        with pytest.raises(SystemExit):
            record.main(["--participant", bad])


def test_browse_list_and_delete(recorder, monkeypatch, capsys):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    tmp_path = recorder.root
    recorder.act("take", 0, media(QUIET))
    [clip] = list_clips(tmp_path)
    browse.main(["--mode", "mouthed"], tmp_path)
    assert clip.id in capsys.readouterr().out
    browse.main(["play", clip.id], tmp_path)
    monkeypatch.setattr("builtins.input", lambda _: "")
    browse.main(["delete", clip.id], tmp_path)
    browse.main(["delete-session", "p1", "s1"], tmp_path)
    assert clip.path.exists()
    with pytest.raises(SystemExit):
        browse.main(["delete-session", "p1", ".."], tmp_path)
    monkeypatch.setattr("builtins.input", lambda _: "y")
    browse.main(["delete-session", "p1", "s1"], tmp_path)
    assert not (tmp_path / "p1" / "s1").exists()


def fake_clip_of(queue_item, session="s1"):
    class Fake:
        meta = dict(zip(("kind", "mode", "phrase", "take"), queue_item)) | {"session": session}
    return Fake()


def test_all_never_queues_requests():
    assert not {q[0] for q in record.build_queue("all")} & {"request"}
    assert not {q[2] for q in record.build_queue("all")} & set(REQUESTS)
    assert not {q[2] for q in record.build_queue("all", None)} & set(REQUESTS)


def test_request_queue_is_100_mouthed_takes_one_each_in_a_fixed_order():
    queue = record.build_queue("request")
    assert len(queue) == len(REQUESTS) == 100
    assert sorted(q[2] for q in queue) == sorted(REQUESTS) and len({q[2] for q in queue}) == 100
    assert {(k, m, t) for k, m, _, t in queue} == {("request", "mouthed", 1)}
    assert queue == record.build_queue("request") == record.build_queue("request", None)


def test_request_halves_are_the_whole_list_without_overlap():
    one, two = record.build_queue("request", 1), record.build_queue("request", 2)
    assert len(one) == len(two) == 50
    assert not {q[2] for q in one} & {q[2] for q in two}
    assert sorted(q[2] for q in one + two) == sorted(REQUESTS)


@pytest.mark.parametrize("kind", ["command", "offlist", "idle", "classifier", "all"])
@pytest.mark.parametrize("part", ["1", "2"])
def test_part_with_another_kind_is_rejected(kind, part):
    with pytest.raises(SystemExit):
        record.main(["--participant", "p1", "--kind", kind, "--part", part])


def test_part_without_kind_is_rejected():
    with pytest.raises(SystemExit):
        record.main(["--participant", "p1", "--part", "1"])


def test_resumed_request_sitting_continues_where_it_stopped():
    queue = record.build_queue("request", 1)
    saved = [fake_clip_of(q, "s1") for q in queue[:7]]
    left = record.pending(queue, saved, "s2")  # a new session name still resumes: requests are not per session
    assert left == queue[7:] and len(left) == 43
    assert record.pending(queue, saved, "s1") == queue[7:]
    assert record.pending(queue, [], "s1") == queue


def test_no_tuning_in_a_request_sitting(recorder, monkeypatch):
    def fail(*a, **k):
        raise AssertionError("tune started a subprocess")

    monkeypatch.setattr(record.subprocess, "Popen", fail)
    recorder.no_tuning = True
    assert recorder.state()["can_tune"] is False
    out = recorder.act("tune", 0)
    assert "Tuning is off" in out["message"] and not out["tuning"] and recorder.tuning is None
    assert not recorder.log.exists()


def test_tuning_is_on_by_default(recorder):
    assert record.Recorder.no_tuning is False and recorder.state()["can_tune"] is True
