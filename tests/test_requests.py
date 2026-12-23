import json
import re
from contextlib import contextmanager

import numpy as np
import pytest

from silent_dive import record, requests, tune
from silent_dive.clip import list_clips, save_clip
from silent_dive.phrases import ALLOWED, CLASSIFIER, OFF_LIST
from silent_dive.requests import REQUESTS, gain_check, is_near_copy, main


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(requests, "RUNS", tmp_path / "runs")
    return tmp_path / "recordings"


def take(root, phrase, **more):
    meta = dict(phrase=phrase, mode="mouthed", kind="request", participant="p1", session="s1", take=1, silent=True, tracked=1.0)
    return save_clip(np.zeros((2, 16, 16, 3), np.uint8), [0, 0.04], np.full((2, 478, 2), 0.5), meta | more, root=root)


def reader(read):
    @contextmanager
    def opener(participant, kind):
        yield read
    return opener


def test_queue_halves():
    whole, one, two = (record.build_queue("request", part) for part in (None, 1, 2))
    assert one + two == whole and len(one) == len(two) == 50
    assert sorted(p for _, _, p, _ in whole) == sorted(REQUESTS)
    assert {(k, m, t) for k, m, _, t in whole} == {("request", "mouthed", 1)}
    assert "request" not in {q[0] for q in record.build_queue("all")}


def test_never_trained_on(root):
    take(root, REQUESTS[0])
    assert len(list_clips(root)) == 1 and tune.usable(list_clips(root), ("aloud", "mouthed", "live")) == []


def test_score_compare_and_merge(root, tmp_path, capsys):
    for p in REQUESTS[:10]:
        take(root, p)
    args = ["--participant", "p1", "--root", str(root)]
    requests.main(args, reader(lambda c: c.meta["phrase"].rsplit(" ", 1)[0]))
    assert "FAIL: 10 takes" in capsys.readouterr().out
    saved = tmp_path / "runs/requests-readings/p1-pair.json"
    with pytest.raises(SystemExit):  # never replaces a baseline unasked
        requests.main(args, reader(lambda c: ""))
    before = saved.rename(saved.with_name("before.json"))
    requests.main([*args, "--lighting", "desk lamp"], reader(lambda c: c.meta["phrase"].upper()))
    n = sum(len(p.split()) for p in REQUESTS[:10])
    gain, low, high = requests.compare(before, saved)
    assert gain == pytest.approx(1000 / n) and 0 < low <= gain <= high
    requests.main(["--merge"])
    text = (tmp_path / "runs/requests-baseline.md").read_text()
    assert "| p1 | pair | 10 | 100.0% (100.0% to 100.0%) | 100.0%" in text and "desk lamp" in text and text.count("| p1 |") == 1
    run = json.loads(saved.read_text())
    run["clips"].popitem()
    saved.write_text(json.dumps(run))
    with pytest.raises(ValueError):
        requests.compare(before, saved)


@pytest.mark.parametrize("phrase, more", [("not on the list", {}), (REQUESTS[0], {"silent": False}), (REQUESTS[0], {"tracked": 0.5})])
def test_refuses_bad_takes(root, phrase, more):
    take(root, phrase, **more)
    with pytest.raises(SystemExit) as e:
        requests.main(["--participant", "p1", "--root", str(root)], reader(lambda c: ""))
    assert "Refused" in str(e.value)


def test_refuses_a_leaking_list_and_missing_models(root, monkeypatch):
    take(root, REQUESTS[0])
    with pytest.raises(SystemExit, match="Missing"):
        requests.main(["--participant", "p1", "--root", str(root)])
    monkeypatch.setattr(requests, "trained_phrases", lambda: [REQUESTS[0]])
    with pytest.raises(SystemExit, match="near-copies"):
        requests.main(["--participant", "p1", "--root", str(root)], reader(lambda c: ""))


# --- leakage -----------------------------------------------------------------------------------------------------------

def test_list_has_no_near_copy_of_a_trained_phrase_and_prints_the_pair_count(root, capsys):
    trained = ALLOWED + OFF_LIST + CLASSIFIER
    assert requests.trained_phrases() == trained and len(REQUESTS) == len(set(REQUESTS)) == 100
    assert requests.check_list(REQUESTS, trained) == []
    requests.main([])
    out = capsys.readouterr().out
    assert f"{len(REQUESTS)} requests, {len(REQUESTS) * len(trained)} pairs checked, 0 near-copies" in out


@pytest.mark.parametrize("a, b, expected", [
    ("open the mail app", "please open the mail app now", True),              # whole-word run, either way
    ("please open the mail app now", "open the mail app", True),
    ("one two three four five", "one two three four six", True),              # 4 of 5 = 80% share
    ("one two three four five", "one two three nine ten", False),             # 3 of 5 = 60%
    ("a b c d e f g", "a b c d e x", True),                                   # 5 of 6 of the shorter
    ("open the calendar", "play some jazz music", False),
    ("open a cab", "the cabinet is open", False),                             # a fragment of a word is not a match
    ("cab", "cabinet", False),
    ("Open The MAIL app!", "open the mail app", True),                        # case and punctuation ignored
    ("open, the; mail... app", "open the mail app", True),
    ("", "open the mail app", False), ("open the mail app", "", False), ("", "", False), ("  ", "...", False),
])
def test_is_near_copy(a, b, expected):
    assert is_near_copy(a, b) is expected and is_near_copy(b, a) is expected


def test_check_list_catches_a_request_that_contains_a_command():
    command = ALLOWED[0]
    fabricated = f"please {command} and then do something else entirely"
    assert (fabricated, command) in requests.check_list([fabricated, REQUESTS[0]], requests.trained_phrases())
    assert requests.check_list([REQUESTS[0]], requests.trained_phrases()) == []


def test_a_leaking_list_stops_main_and_names_the_pair(root, monkeypatch, capsys):
    monkeypatch.setattr(requests, "REQUESTS", [f"first {ALLOWED[0]} last"])
    with pytest.raises(SystemExit, match="near-copies"):
        requests.main([])
    assert repr(f"first {ALLOWED[0]} last") in capsys.readouterr().out


def test_tune_never_reads_a_request_clip(root):
    clips = [take(root, REQUESTS[0], participant="p1"), take(root, REQUESTS[1], mode="mouthed")]
    for mode in ("aloud", "mouthed", "live", "idle"):
        take(root, ALLOWED[0], kind="command", mode=mode if mode != "idle" else "mouthed")
    all_clips = list_clips(root)
    for modes in [("aloud", "mouthed", "live"), ("mouthed",), ("aloud",), ("live",), ("aloud", "mouthed", "idle", "live")]:
        assert not [c for c in tune.usable(all_clips, modes) if c.meta["kind"] == "request"]
        assert not [c for c in tune.usable(clips, modes) if c.meta["kind"] == "request"]
    assert tune.usable(clips, ("mouthed", "aloud", "live", "idle")) == []


def test_tune_skips_requests_in_a_mix_with_command_and_live_clips(root):
    mix = [take(root, REQUESTS[0]), take(root, ALLOWED[0], kind="command"), take(root, REQUESTS[1]),
           take(root, ALLOWED[1], kind="live", mode="live"), take(root, REQUESTS[2], kind="request")]
    kept = tune.usable(mix, ("aloud", "mouthed", "live"))
    assert {c.meta["kind"] for c in kept} == {"command", "live"} and len(kept) == 2
    assert tune.usable(mix, ("mouthed",)) == [mix[1]]


# --- scoring -----------------------------------------------------------------------------------------------------------

def run_file(tmp_path, name="p1-pair"):
    return tmp_path / "runs/requests-readings" / f"{name}.json"


def drop_last(c):
    return c.meta["phrase"].rsplit(" ", 1)[0]


def test_readings_are_saved_per_clip_and_a_second_run_needs_force(root, tmp_path):
    clips = [take(root, p) for p in REQUESTS[:5]]
    args = ["--participant", "p1", "--root", str(root)]
    requests.main(args, reader(lambda c: "one"))
    saved = json.loads(run_file(tmp_path).read_text())
    assert set(saved["clips"]) == {c.id for c in clips}
    assert {r["phrase"] for r in saved["clips"].values()} == set(REQUESTS[:5]) and all(r["text"] == "one" for r in saved["clips"].values())
    with pytest.raises(SystemExit, match="exists"):
        requests.main(args, reader(lambda c: "two"))
    assert json.loads(run_file(tmp_path).read_text()) == saved  # untouched
    requests.main([*args, "--force"], reader(lambda c: "two"))
    assert all(r["text"] == "two" for r in json.loads(run_file(tmp_path).read_text())["clips"].values())


def make_readings(tmp_path, texts, name="r"):
    """Save a readings file straight from {clip id: (phrase, text)}, as score() would."""
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps({"clips": {i: {"phrase": p, "text": t} for i, (p, t) in texts.items()}}))
    return path


def test_compare_gain_is_positive_for_a_clearly_better_reader(tmp_path):
    ids = {f"c{i}": p for i, p in enumerate(REQUESTS[:30])}
    bad = make_readings(tmp_path, {i: (p, p.rsplit(" ", 3)[0]) for i, p in ids.items()}, "bad")
    good = make_readings(tmp_path, {i: (p, p) for i, p in ids.items()}, "good")
    gain, low, high = requests.compare(bad, good)
    assert gain > 0 and 0 < low <= gain <= high
    assert requests.compare(good, bad)[2] < 0  # the other way round is a loss, range below zero


def test_compare_range_spans_zero_for_a_reader_that_differs_only_by_chance(tmp_path):
    ids = {f"c{i}": p for i, p in enumerate(REQUESTS[:40])}
    # each reader garbles a different half of the clips: same overall rate, different clips
    a = make_readings(tmp_path, {i: (p, "x" if n % 2 else p) for n, (i, p) in enumerate(ids.items())}, "a")
    b = make_readings(tmp_path, {i: (p, p if n % 2 else "x") for n, (i, p) in enumerate(ids.items())}, "b")
    gain, low, high = requests.compare(a, b)
    assert low < 0 < high and abs(gain) < 5  # odd and even requests differ a little in length


def test_compare_of_a_file_with_itself_is_exactly_zero(tmp_path):
    f = make_readings(tmp_path, {f"c{i}": (p, p[:-1]) for i, p in enumerate(REQUESTS[:10])})
    assert requests.compare(f, f) == (0, 0, 0)


def test_compare_refuses_different_clips_or_phrases(tmp_path):
    ids = {f"c{i}": (p, p) for i, p in enumerate(REQUESTS[:5])}
    base = make_readings(tmp_path, ids, "base")
    fewer = make_readings(tmp_path, dict(list(ids.items())[:4]), "fewer")
    other_ids = make_readings(tmp_path, {f"z{i}": v for i, v in enumerate(ids.values())}, "ids")
    other_phrase = make_readings(tmp_path, ids | {"c0": (REQUESTS[50], REQUESTS[50])}, "phrase")
    empty = make_readings(tmp_path, {}, "empty")
    for other in (fewer, other_ids, other_phrase):
        with pytest.raises(ValueError):
            requests.compare(base, other)
        with pytest.raises(ValueError):
            requests.compare(other, base)
    with pytest.raises(ValueError):
        requests.compare(empty, empty)


@pytest.mark.parametrize("more", [{"mode": "aloud"}, {"mode": "idle"}, {"silent": False}, {"silent": None}, {"tracked": 0.89}])
def test_refuses_clips_that_are_not_mouthed_silent_and_tracked(root, more):
    take(root, REQUESTS[0], **more)
    with pytest.raises(SystemExit, match="Refused"):
        requests.main(["--participant", "p1", "--root", str(root)], reader(lambda c: ""))


def test_a_clip_at_exactly_90_percent_tracked_is_kept(root, tmp_path):
    take(root, REQUESTS[0], tracked=0.9)
    requests.main(["--participant", "p1", "--root", str(root)], reader(lambda c: ""))
    assert run_file(tmp_path).exists()


def test_refuses_a_repeated_phrase_and_one_not_on_the_list(root):
    take(root, REQUESTS[0])
    take(root, REQUESTS[0], session="s2")
    with pytest.raises(SystemExit, match="twice"):
        requests.main(["--participant", "p1", "--root", str(root)], reader(lambda c: ""))


def test_a_phrase_off_the_list_is_refused_even_with_good_takes(root):
    take(root, REQUESTS[0])
    take(root, ALLOWED[0])
    with pytest.raises(SystemExit, match="not in REQUESTS"):
        requests.main(["--participant", "p1", "--root", str(root)], reader(lambda c: ""))


def test_only_this_persons_request_clips_are_scored(root):
    take(root, REQUESTS[0])
    take(root, REQUESTS[0], participant="p2")  # another person's take of the same phrase is not a repeat
    take(root, ALLOWED[0], kind="command")      # not a request
    assert [c.meta["participant"] for c in requests.request_clips("p1", root)] == ["p1"]


def test_no_takes_gives_a_message_that_says_how_to_record(root):
    with pytest.raises(SystemExit, match="--kind request"):
        requests.main(["--participant", "p1", "--root", str(root)], reader(lambda c: ""))


@pytest.mark.parametrize("have", [[], ["tuned-p1.pth"], ["tuned-p1.pth", "tuned-p1.json"], ["tuned-p1.json", "tuned-p1-helper.pth"]])
def test_pair_reader_refuses_when_a_tuned_file_is_missing(root, tmp_path, have):
    (tmp_path / "runs").mkdir()
    for name in have:
        (tmp_path / "runs" / name).write_bytes(b"x")
    with pytest.raises(SystemExit, match="Missing"):
        with requests.open_reader("p1", "pair"):
            pass


def test_chaplin_reader_does_not_need_the_helper_file(root, tmp_path):
    (tmp_path / "runs").mkdir()
    for name in ("tuned-p1.pth",):
        (tmp_path / "runs" / name).write_bytes(b"x")
    with pytest.raises(SystemExit, match="tuned-p1.json") as e:
        with requests.open_reader("p1", "chaplin"):
            pass
    assert "helper" not in str(e.value)


def write_run(tmp_path, n, wrong, *, lighting="not noted", name="p1-pair", near=0):
    """A saved readings file of n takes where the first `wrong` readings are empty."""
    clips = {f"c{i}": {"phrase": p, "text": "" if i < wrong else p, "seconds": 1.0} for i, p in enumerate(REQUESTS[:n])}
    path = run_file(tmp_path, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"participant": name.split("-")[0], "reader": name.split("-")[1], "mac": "Test Mac, arm64",
                                "lighting": lighting, "date": "2026-12-22 10:00", "commit": "abc1234", "live_near_copies": near,
                                "clips": clips}))


def test_merge_has_every_field_the_loop_asks_for(tmp_path, root):
    write_run(tmp_path, 100, 0, lighting="north window")
    requests.main(["--merge"])
    text = (tmp_path / "runs/requests-baseline.md").read_text()
    assert "| p1 | pair | 100 | 100.0% (100.0% to 100.0%) | 100.0% (100.0% to 100.0%) | Test Mac, arm64 | north window | 2026-12-22 10:00 | abc1234 |" in text
    assert "Words right" in text and "Whole requests right" in text and "Takes" in text and "Mac" in text
    assert "PASS: 100 takes scored" in text and "FAIL" not in text


def test_merge_lighting_defaults_to_not_noted(root, tmp_path):
    take(root, REQUESTS[0])
    requests.main(["--participant", "p1", "--root", str(root)], reader(lambda c: c.meta["phrase"]))
    requests.main(["--merge"])
    assert "| not noted |" in (tmp_path / "runs/requests-baseline.md").read_text()


def test_merge_prints_fail_for_too_few_takes(tmp_path, root, capsys):
    write_run(tmp_path, 99, 0)
    requests.main(["--merge"])
    assert "FAIL: 99 takes scored, at least 100 needed" in capsys.readouterr().out


def test_merge_prints_fail_for_a_range_wider_than_8_points(tmp_path, root, capsys):
    write_run(tmp_path, 100, 50)  # about half the words right: the range is roughly 10 points to a side
    requests.main(["--merge"])
    out = capsys.readouterr().out
    assert "PASS: 100 takes scored" in out and re.search(r"FAIL: 95% range of words right reaches \d+\.\d points", out)


def test_merge_passes_the_range_check_when_the_set_is_nearly_all_right(tmp_path, root, capsys):
    write_run(tmp_path, 100, 3)
    requests.main(["--merge"])
    assert "FAIL" not in capsys.readouterr().out


def test_merge_warns_about_live_near_copies_and_leaves_out_copies(tmp_path, root, capsys):
    write_run(tmp_path, 100, 0, near=2)
    write_run(tmp_path, 100, 0, name="p1-pair-before")
    out = (requests.main(["--merge"]), capsys.readouterr().out)[1]
    assert "WARNING: 2 near-copies" in out and "Left out p1-pair-before.json" in out
    assert out.count("| p1 | pair |") == 1


def test_merge_with_nothing_saved_stops(tmp_path, root):
    with pytest.raises(SystemExit, match="Nothing to merge"):
        requests.main(["--merge"])


def test_merge_refuses_a_file_with_phrases_off_the_list(tmp_path, root):
    write_run(tmp_path, 3, 0)
    run = json.loads(run_file(tmp_path).read_text())
    run["clips"]["c0"]["phrase"] = "not a request"
    run_file(tmp_path).write_text(json.dumps(run))
    with pytest.raises(SystemExit, match="Refused"):
        requests.main(["--merge"])


@pytest.mark.parametrize("right", [True, False])
def test_zero_width_range_does_not_crash(root, tmp_path, capsys, right):
    for p in REQUESTS[:12]:
        take(root, p)
    requests.main(["--participant", "p1", "--root", str(root)], reader(lambda c: c.meta["phrase"] if right else ""))
    out = capsys.readouterr().out
    want = "100.0% (100.0% to 100.0%)" if right else "0.0% (0.0% to 0.0%)"
    assert f"words right: {want}" in out and f"whole requests right: {want}" in out
    requests.main(["--merge"])
    assert want in (tmp_path / "runs/requests-baseline.md").read_text()


def test_whole_request_needs_every_word_right(root, capsys):
    for p in REQUESTS[:10]:
        take(root, p)
    seen = iter(range(10))
    requests.main(["--participant", "p1", "--root", str(root)],
                  reader(lambda c: c.meta["phrase"] if next(seen) < 4 else drop_last(c)))
    out = capsys.readouterr().out
    n = sum(len(p.split()) for p in REQUESTS[:10])
    lost = sum(1 for p in REQUESTS[4:10])  # one word dropped from each of the last six requests
    assert "whole requests right: 40.0%" in out and f"words right: {100 * (1 - lost / n):.1f}%" in out


# --- hand-worked word error ----------------------------------------------------------------------------------------------

def test_words_right_matches_a_hand_worked_example():
    # reference "open the calendar and add lunch" (6 words) read as "open a calendar add lunch": one wrong, one missing = 2 edits.
    # second pair: 4 words, one extra word = 1 edit. 10 reference words, 3 edits: 70% right.
    acc, low, high = requests.rates({"a": {"phrase": "open the calendar and add lunch", "text": "open a calendar add lunch"},
                                     "b": {"phrase": "call my sister now", "text": "call my sister right now"}})["words"]
    assert acc == pytest.approx(0.7) and low <= acc <= high


# --- rule 2: recordings stay on their owner's Mac -------------------------------------------------------------------------

def strings(x):
    if isinstance(x, dict):
        for k, v in x.items():
            yield str(k)
            yield from strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from strings(v)
    else:
        yield str(x)


def test_saved_readings_and_baseline_hold_no_video_paths_or_landmarks(root, tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    for name in ("tuned-p1.pth", "tuned-p1-helper.pth"):
        (runs / name).write_bytes(b"fake weights " + name.encode())
    clips = [take(root, p) for p in REQUESTS[:6]]
    requests.main(["--participant", "p1", "--root", str(root)], reader(lambda c: c.meta["phrase"]))
    requests.main(["--merge"])
    raw = run_file(tmp_path).read_text()
    baseline = (runs / "requests-baseline.md").read_text()
    run = json.loads(raw)
    assert set(run) == {"participant", "reader", "mac", "lighting", "date", "commit", "live_near_copies", "floor_passed", "weights", "clips"}
    assert all(set(r) == {"phrase", "text", "seconds"} for r in run["clips"].values())
    assert set(run["clips"]) == {c.id for c in clips}
    assert all(re.fullmatch(r"[0-9a-f]{16}", h) for h in run["weights"].values()) and len(run["weights"]) == 2
    for text in (raw, baseline):
        assert str(root) not in text and str(tmp_path) not in text.replace(str(runs), "")
        assert not re.search(r"\.(mp4|npy|wav|npz|png|jpg)", text) and "video" not in text and "landmark" not in text
    for s in strings(run):
        assert not s.startswith("/") and "\\" not in s
    # numbers only: no array-like nesting anywhere in the readings
    assert all(isinstance(r["seconds"], (int, float)) and isinstance(r["text"], str) for r in run["clips"].values())


def _readings(tmp_path, name, texts):
    path = tmp_path / name
    path.write_text(json.dumps({"clips": {f"c{i}": {"phrase": REQUESTS[i], "text": t} for i, t in enumerate(texts)}}))
    return path


def test_gain_check_is_pass_only_at_ten_points_with_the_range_above_zero():
    assert gain_check(10.0, 0.1, 20.0).startswith("PASS")
    assert gain_check(9.9, 5.0, 15.0).startswith("FAIL")   # gain under the limit
    assert gain_check(12.0, 0.0, 24.0).startswith("FAIL")  # range reaches zero
    assert gain_check(12.0, -1.0, 24.0).startswith("FAIL")


def test_compare_command_prints_pass_for_a_big_gain_and_refuses_other_clips(tmp_path, capsys):
    before = _readings(tmp_path, "before.json", ["" for _ in range(40)])
    after = _readings(tmp_path, "after.json", REQUESTS[:40])
    main(["--compare", str(before), str(after)])
    assert "PASS" in capsys.readouterr().out
    other = _readings(tmp_path, "other.json", REQUESTS[:30])
    with pytest.raises(SystemExit, match="Refused"):
        main(["--compare", str(before), str(other)])


@pytest.mark.parametrize("name", ["chaplin-untuned", "pair-untuned"])
def test_untuned_readers_are_named_saved_and_merged_apart_from_the_baseline(root, tmp_path, name):
    [take(root, p) for p in REQUESTS[:5]]
    requests.main(["--participant", "p1", "--root", str(root), "--reader", name], reader(lambda c: "one"))
    saved = tmp_path / "runs" / "requests-readings" / f"p1-{name}.json"
    assert json.loads(saved.read_text())["reader"] == name
    assert f"| p1 | {name} |" in requests.merge()
    assert requests.weight_files("p1", name)[0].name == "chaplin.pth"  # the published weights, never tuned-p1.pth
