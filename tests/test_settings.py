"""Which brain .env picks (silent_dive/settings.py). No test reads the user's own .env."""
import sys
from types import SimpleNamespace as NS

import pytest

from silent_dive import settings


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
    assert settings.open_brain() == opened


def test_an_unknown_brain_says_what_to_pick_and_not_the_key():
    with pytest.raises(RuntimeError, match="local, openrouter, claude, codex") as error:
        settings.open_brain(chosen={"SILENT_DIVE_BRAIN": "sk-pasted", "OPENROUTER_API_KEY": "sk-secret"})
    assert "sk-" not in str(error.value)  # not even a key pasted on the wrong line
