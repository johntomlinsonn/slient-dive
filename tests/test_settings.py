"""Which brain .env picks (silent_dive/settings.py). No test reads the user's own .env."""
import sys
from types import SimpleNamespace as NS

import pytest

from silent_dive import recipe, settings


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for name in settings.NAMES:
        monkeypatch.delenv(name, raising=False)


@pytest.mark.parametrize("text, found", [
    ("# SILENT_DIVE_BRAIN=codex\n\nSILENT_DIVE_BRAIN=claude # note", {"SILENT_DIVE_BRAIN": "claude"}),
    ("  SILENT_DIVE_MODEL = haiku  ", {"SILENT_DIVE_MODEL": "haiku"}),
    ('export SILENT_DIVE_MODEL="a b"', {"SILENT_DIVE_MODEL": "a b"}),
    ("OPENROUTER_API_KEY='k # l'", {"OPENROUTER_API_KEY": "k # l"}),
    ("PATH=/x\nOTHER=1\nSILENT_DIVE_MODEL=\nnot a setting", {}),
], ids=["comments", "spaces", "export and quotes", "a # inside quotes", "unknown names and empty values"])
def test_parsing(tmp_path, text, found):
    (tmp_path / ".env").write_text(text)
    assert settings.settings(tmp_path / ".env") == found


def test_no_file_and_the_real_environment_wins(tmp_path, monkeypatch):
    assert settings.settings(tmp_path / ".env") == {}
    (tmp_path / ".env").write_text("SILENT_DIVE_BRAIN=claude\nSILENT_DIVE_MODEL=haiku")
    monkeypatch.setenv("SILENT_DIVE_BRAIN", "codex")
    assert settings.settings(tmp_path / ".env") == {"SILENT_DIVE_BRAIN": "codex", "SILENT_DIVE_MODEL": "haiku"}


@pytest.fixture
def fakes(monkeypatch):
    for module, name in (("planner", "Planner"), ("openrouter", "OpenRouter"), ("claude_code", "ClaudeCode"),
                         ("codex", "Codex")):
        monkeypatch.setitem(sys.modules, f"silent_dive.{module}", NS(**{name: lambda *a, name=name: (name, *a)}))


@pytest.mark.parametrize("chosen, opened", [
    ({}, ("Planner", None)),
    ({"SILENT_DIVE_BRAIN": "Local", "SILENT_DIVE_MODEL": "m"}, ("Planner", "m")),
    ({"SILENT_DIVE_BRAIN": "openrouter", "OPENROUTER_API_KEY": "k"}, ("OpenRouter", None, "k")),
    ({"SILENT_DIVE_BRAIN": "claude"}, ("ClaudeCode", None)),
    ({"SILENT_DIVE_BRAIN": "codex"}, ("Codex", None)),
])
def test_each_name_opens_its_brain(fakes, monkeypatch, chosen, opened):
    monkeypatch.setattr(settings, "settings", lambda: chosen)
    monkeypatch.setattr(recipe, "own_grid", None)
    assert settings.open_brain() == opened
    assert recipe.own_grid == (opened[0] == "Planner")


def test_an_unknown_brain_says_what_to_pick_and_not_the_key():
    with pytest.raises(RuntimeError, match="local, openrouter, claude, codex") as error:
        settings.open_brain(chosen={"SILENT_DIVE_BRAIN": "sk-pasted", "OPENROUTER_API_KEY": "sk-secret"})
    assert "sk-" not in str(error.value)  # not even a key pasted on the wrong line


def test_only_the_local_model_is_told_its_own_grid(monkeypatch):
    import cv2
    import numpy as np

    picture = cv2.imencode(".jpg", np.zeros((588, 600, 3), np.uint8))[1].tobytes()
    for grid, size in ((True, (1000, 1000)), (False, (600, 588))):
        monkeypatch.setattr(recipe, "own_grid", grid)
        assert recipe._size(picture) == size
