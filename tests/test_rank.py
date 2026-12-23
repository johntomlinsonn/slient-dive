import json
from types import SimpleNamespace as NS

import pytest

from silent_dive import demo, rank, requests, web


@pytest.fixture
def runs(tmp_path, monkeypatch):
    """A runs/ folder with tune.py's three files for p1, and a way to add those of tune_requests.py."""
    monkeypatch.setattr(rank, "RUNS", tmp_path)
    for end in (".pth", "-helper.pth", ".json"):
        (tmp_path / f"tuned-p1{end}").write_text("{}")

    def add(settings={"floor_passed": True}, without=None):
        for end, text in ((".pth", ""), ("-helper.pth", ""), (".json", json.dumps(settings))):
            if end != without:
                (tmp_path / f"tuned-p1-req{end}").write_text(text)

    return NS(add=add, path=tmp_path)


def test_the_app_reads_with_the_request_models_once_they_passed(runs, capsys):
    assert rank.in_use("p1") == "p1"
    runs.add()
    assert rank.in_use("p1") == "p1-req"
    assert "tuned-p1-req" in capsys.readouterr().out
    assert rank.in_use("p2") == "p2"  # nobody gets another person's models


@pytest.mark.parametrize("without", [".pth", "-helper.pth", ".json"])
def test_half_a_set_is_never_used(runs, without):
    runs.add(without=without)
    assert rank.in_use("p1") == "p1"


@pytest.mark.parametrize("settings", [{"floor_passed": False}, {"floor_passed": None}, {"threshold": -3.0}])
def test_models_that_did_not_pass_the_floor_are_never_used(runs, settings):
    runs.add(settings)
    assert rank.in_use("p1") == "p1"


def test_renaming_the_settings_goes_back(runs):
    runs.add()
    (runs.path / "tuned-p1-req.json").rename(runs.path / "tuned-p1-req.json.off")
    assert rank.in_use("p1") == "p1"


class Stop(Exception):
    pass


@pytest.mark.parametrize("module, loader", [(web, "load_reader"), (demo, "load_ranker")])
def test_the_demos_ask_which_models_are_in_use(runs, monkeypatch, module, loader):
    def load(name):
        assert name == "p1-req"
        raise Stop

    runs.add()
    monkeypatch.setattr(module, loader, load)
    monkeypatch.setattr("sys.argv", ["app", "--participant", "p1"])
    with pytest.raises(Stop):
        module.main()


def test_scoring_reads_with_the_models_it_names(runs, monkeypatch):
    """Or the baseline would quietly be scored with the new models."""
    def load(name):
        assert name == "p1"
        raise Stop

    runs.add()
    monkeypatch.setattr(requests, "RUNS", runs.path)
    monkeypatch.setattr(web, "load_reader", load)
    monkeypatch.setattr(rank, "load_ranker", load)
    for reader in ("pair", "chaplin"):
        with pytest.raises(Stop), requests.open_reader("p1", reader):
            pass
