import pytest


@pytest.fixture(autouse=True)
def _no_general_plan(monkeypatch):
    """settings.open_brain turns it on for the whole process: no test may leave it on for the next."""
    from silent_dive import recipe

    monkeypatch.setattr(recipe, "brews", False)
