"""What a brain read and wrote, as its provider counted it. Not a guess from the length of the text.

    brain.used.add(fresh=2, written=612, cached=0, out=4, dollars=0.0025)
    brain.used.total()      # {"calls": 1, "read": 614, "fresh": 2, ...}
"""

import threading
from collections import Counter


class Used:
    def __init__(self):
        self._lock, self._sum = threading.Lock(), Counter()
        self._mine = threading.local()  # a call is answered in the thread that asked

    def add(self, fresh: int = 0, written: int = 0, cached: int = 0, out: int = 0, dollars: float = 0.0) -> None:
        """fresh: read at the full price. written: read and kept for later calls. cached: read before, so cheap."""
        one = {"calls": 1, "fresh": fresh or 0, "written": written or 0, "cached": cached or 0, "out": out or 0,
               "dollars": dollars or 0.0}
        self._mine.last = one
        with self._lock:
            self._sum.update(one)

    def last(self) -> dict:
        """The last call of this thread, {} when there was none."""
        return getattr(self._mine, "last", {})

    def total(self) -> dict:
        with self._lock:
            found = {name: self._sum[name] for name in ("calls", "fresh", "written", "cached", "out", "dollars")}
        return found | {"read": found["fresh"] + found["written"] + found["cached"]}


def anthropic(reply: dict) -> dict:
    """The arguments of Used.add from what Anthropic calls usage."""
    u = reply or {}
    return {"fresh": u.get("input_tokens"), "written": u.get("cache_creation_input_tokens"),
            "cached": u.get("cache_read_input_tokens"), "out": u.get("output_tokens")}


def openai(reply: dict) -> dict:
    """The same from what OpenAI and those like it call usage: there the cached ones are part of the prompt's."""
    u = reply or {}
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    return {"fresh": (u.get("prompt_tokens") or 0) - cached, "cached": cached, "out": u.get("completion_tokens"),
            "dollars": u.get("cost") if isinstance(u.get("cost"), (int, float)) else 0.0}
