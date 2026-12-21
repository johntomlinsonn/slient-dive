"""Contract 2: a ranker takes a clip and returns its top 3 commands, or NOT_SURE."""

from typing import Protocol

from .clip import Clip

NOT_SURE = "not sure"


class Ranker(Protocol):
    def rank(self, clip: Clip) -> list[tuple[str, float]] | str: ...


class FakeRanker:
    """Stands in until the real ranker (Step 4) is ready."""

    def rank(self, clip: Clip) -> list[tuple[str, float]] | str:
        if clip.meta["mode"] == "idle":
            return NOT_SURE
        return [("scroll down a page", -1.0), ("scroll up a page", -2.0), ("go to next tab", -3.0)]
