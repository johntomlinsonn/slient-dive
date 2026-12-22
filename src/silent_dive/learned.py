"""Remember steps that worked: the same request is instant next time, similar ones are examples for the model."""

import json
import os
import re
import tempfile
from pathlib import Path

from . import RUNS

CAP = 500
FLOOR = 0.4  # share of words two requests must have in common to be worth showing
ITEM = re.compile(r"\s*(click|double|set) (\d+)( .*)?", re.I | re.S)  # a step that names an item of one reading


def _words(request: str) -> str:
    return " ".join(w for w in (w.rstrip(".") for w in re.sub(r"[^\w' .+&-]", " ", request.lower()).split()) if w)


def _by_name(step: str, state: dict | None) -> str | list[str] | None:
    """An item step as [verb, role, name, rest], others as they are. None when the item cannot be told by name."""
    if not (m := ITEM.fullmatch(step)):
        return step
    items = (state or {}).get("items", [])
    item = next((i for i in items if i["n"] == int(m[2])), None)
    if not item or not item["name"]:
        return None
    if sum((i["role"], i["name"]) == (item["role"], item["name"]) for i in items) != 1:
        return None
    return [m[1].lower(), item["role"], item["name"], m[3] or ""]


def _by_number(step: str | list[str], state: dict | None) -> str | None:
    if isinstance(step, str):
        return step
    verb, role, name, rest = step
    found = [i["n"] for i in (state or {}).get("items", []) if (i["role"], i["name"]) == (role, name)]
    return f"{verb} {found[0]}{rest}" if len(found) == 1 else None


def _valid(entry) -> bool:
    request, app, steps = entry
    return isinstance(request, str) and isinstance(app, str) and isinstance(steps, list) and all(
        isinstance(s, str) or isinstance(s, list) and len(s) == 4 and all(isinstance(x, str) for x in s) for s in steps)


class Learned:
    def __init__(self, path: Path = RUNS / "learned.json"):
        self.path = path
        self._kept: dict[tuple[str, str], list] = {}  # (words, app) -> steps, least recently used first
        try:
            entries = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(entries, list) or not all(map(_valid, entries)):
                raise ValueError("not a list of entries")
            self._kept = {(request, app): steps for request, app, steps in entries}
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, RecursionError):
            try:
                path.replace(path.with_name(path.name + ".broken"))
            except OSError:
                pass

    def recall(self, request: str, app: str, state: dict | None = None) -> list[str] | None:
        key = _words(request), app.lower()
        if key not in self._kept:
            return None
        steps = [_by_number(s, state) for s in self._kept[key]]
        if None in steps:
            return None
        self._kept[key] = self._kept.pop(key)
        self._save()
        return steps

    def similar(self, request: str, app: str, n: int = 3) -> list[tuple[str, list[str]]]:
        asked = set(_words(request).split())
        scored = []
        for (words, where), steps in reversed(self._kept.items()):  # ties go to the latest used
            if not all(isinstance(s, str) for s in steps):  # no state here to number its items by
                continue
            other = set(words.split())
            score = len(asked & other) / len(asked | other) if asked | other else 0
            if score >= FLOOR:
                scored.append((score, where == app.lower(), words, list(steps)))
        scored.sort(key=lambda s: s[:2], reverse=True)
        return [(words, steps) for _, _, words, steps in scored[:n]]

    def keep(self, request: str, app: str, steps: list[str], state: dict | None = None, asked: bool = False) -> bool:
        """After success. asked: it needed a yes. False when this is not something to replay."""
        words = _words(request)
        if asked or not words or not steps or any(s.split()[:1] in ([], ["say"]) for s in steps):
            return False
        named = [_by_name(s, state) for s in steps]
        if None in named:
            return False
        key = words, app.lower()
        self._kept.pop(key, None)
        self._kept[key] = named
        while len(self._kept) > CAP:
            del self._kept[next(iter(self._kept))]
        self._save()
        return True

    def forget(self, request: str, app: str) -> None:
        if self._kept.pop((_words(request), app.lower()), None) is not None:
            self._save()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle, temp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")  # mkstemp makes it 0600
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as file:
                json.dump([[*key, steps] for key, steps in self._kept.items()], file)
            os.replace(temp, self.path)
        finally:
            Path(temp).unlink(missing_ok=True)
