"""Where the time of a step goes, apart from the model: saved replies are played through the whole loop on the practice Mac.

    uv run python -m silent_dive.parts                       # each part, in thousandths of a second per request
    uv run python -m silent_dive.parts --out old.json        # keep it, to compare another version with:
    uv run python -m silent_dive.parts --against old.json
    uv run python -m silent_dive.parts --record --brain claude --model sonnet    # save new replies (they cost tokens)

Every moment belongs to one part, the innermost. What the practice Mac itself does (drawing a picture, say) and the model count
to none. "real" apps list as much as large ones do: 300 menu items and 140 controls.

The waits are by the practice Mac's clock, on which nothing really waits. Here its apps are not at once ready, as they are for
sessions.py: reading one takes a moment, and what a step did shows only after DELAYS, in two halves: first the row is marked,
say, then its text appears. Whoever looks earlier sees the old screen. These delays are assumed, not measured on a Mac.
This does not measure panel.swift. "right" is there to see that nobody is quick by not waiting for what matters.
"""

import argparse
import contextlib
import functools
import json
import os
import re
import statistics
import tempfile
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

from . import memory as memories
from . import recipe, sessions
from .world import World

REPLIES = sessions.SESSIONS / "replies.json"
SETS = ("dev", "dev2")
# Names that a version does not have are left out, so old and new can be measured with the same file.
PARTS = {
    "screen into words": (recipe, ("question", "first_question", "describe")),
    "checking a reply": (recipe, ("plan", "_later")),
    "whether to ask": (recipe, ("doubt", "final")),
    "comparing pictures": (recipe, ("_grey", "_differ", "_alike", "_follow", "_same_label", "_size")),
    "memory": (memories.Memory, ("begin", "similar", "recall", "recent", "command", "_context", "_context_tainted", "_context_sources", "_note", "_end", "_taint")),
    None: (World, ("read", "shot", "settle", "act", "press", "menu", "click", "set_text", "under", "at", "right", "hover", "drag", "stroke",
                   "scroll", "draw", "front", "ask", "compose", "show", "open_it", "sleep", "view")),
}
WAITS = "waits"
READING, PICTURE = 0.05, 0.06  # seconds. Nine real apps took 0.01 to 0.09 to read (step-12-overnight.md)
DELAYS = (0.03, 0.08, 0.05, 0.15, 0.08, 0.3, 0.05, 0.12)  # seconds until a step shows, taken in turn


class Watch:
    """The time of each part, without that of the parts inside it."""

    def __init__(self):
        self.spent, self.uses, self._open = Counter(), Counter(), threading.local()

    def timed(self, part: str | None, call):
        @functools.wraps(call)
        def run(*args, **more):
            stack = self._open.__dict__.setdefault("stack", [])
            stack.append(0.0)
            start = perf_counter()
            try:
                return call(*args, **more)
            finally:
                took, inside = perf_counter() - start, stack.pop()
                if stack:
                    stack[-1] += took
                if part:
                    self.spent[part] += took - inside
                    self.uses[part] += 1
        return run

    @contextlib.contextmanager
    def on(self):
        before = []
        try:
            for part, (where, names) in PARTS.items():
                for name in names:
                    if name in vars(where):
                        before.append((where, name, vars(where)[name]))
                        setattr(where, name, self.timed(part, vars(where)[name]))
            yield self
        finally:
            for where, name, value in before:
                setattr(where, name, value)


def _large(read):
    """As much on the lists as a large app has. None of it is ever meant."""
    menus = [[f"Extra {top} > Entry number {n}…", f"ctrl+shift+{chr(97 + n)}" if n % 3 == 0 and n < 26 else ""] for top in range(12) for n in range(24)]
    items = [{"n": 3000 + n, "role": ("text", "button", "row", "link")[n % 4], "name": f"Something else {n}", "value": "", "on": False,
              "focused": False, "page": False} for n in range(110)]

    @functools.wraps(read)
    def more(self, *args, **named):
        state = read(self, *args, **named)
        if state.get("items") and state.get("menus"):
            state["menus"], state["items"] = state["menus"] + menus, state["items"] + items
        return state
    return more


def _slow() -> dict:
    """World's methods, for apps that need a moment. Returns what they were."""
    was = {name: vars(World)[name] for name in ("read", "shot", "settle", "act", "press", "menu", "click", "set_text", "at", "drag", "open_it")}

    def looked(self, app):
        """What the app shows by now, and what its numbers stand for, without anybody having been told."""
        known = self.listed, self.shift, self.last_read
        state = json.loads(json.dumps(was["read"](self, app)))
        numbers = self.listed, self.shift, self.last_read
        self.listed, self.shift, self.last_read = known
        return state, numbers

    def doing(name):
        def do(self, *args, **more):
            if name == "act" and not (more.get("strokes") or more.get("text")):  # it only brings the app to the front
                return was[name](self, *args, **more)
            until, old, picture = self.__dict__.get("shown") or (0, None, None)
            if self.now >= until:
                old, picture = looked(self, Path(f"/A/{self.data['front']}.app")), self.__dict__.get("picture")
            self.before = _feel(old[0])
            n = self.__dict__["steps_done"] = self.__dict__.get("steps_done", 0) + 1
            got = was[name](self, *args, **more)
            self.shown = self.now + DELAYS[n % len(DELAYS)], old, picture
            return got
        return do

    def read(self, app, cancelled=lambda: False):
        if cancelled():
            return {}
        self.sleep(READING)
        until, old, _ = self.__dict__.get("shown") or (0, None, None)
        if old and self.now < until and old[0]["app"] == app.stem == self.data["front"]:
            self.listed, self.shift, self.last_read = old[1]
            return json.loads(json.dumps(old[0]))
        return was["read"](self, app, cancelled)

    def shot(self, app, cancelled=lambda: False):
        self.sleep(PICTURE)
        until, _, picture = self.__dict__.get("shown") or (0, None, None)
        if picture and self.now < until and picture[0] == app.stem:
            return picture[1]
        got = was["shot"](self, app, cancelled)
        self.picture = (app.stem, got)
        return got

    def settle(self, app, seconds, writing=False, cancelled=lambda: False):
        """As panel.swift: once the window, its title or the cursor is another one and that has stayed so for three looks."""
        until = (self.__dict__.get("shown") or (0,))[0]
        now = _feel(looked(self, app)[0])
        changed = now != self.__dict__.get("before") and (not writing or now[1])
        self.sleep(min(seconds, max(0.0, until - self.now) + 0.045) if changed else seconds)

    for name in was:
        setattr(World, name, {"read": read, "shot": shot, "settle": settle}.get(name) or doing(name))
    return was


def _feel(state: dict | None) -> tuple:
    """What panel.swift looks at to tell whether a step shows."""
    items = (state or {}).get("items", [])
    return (state or {}).get("title"), next(((i["role"], i["name"]) for i in items if i["focused"]), None), len(items)


def _key(name: str, user: str) -> str:
    return f"{name}|{user.rpartition('Request: ')[2]}"


NUMBER = re.compile(r'("(?:click|double|set|replace) )(\d+)')


def _seen(reply: str, user: str) -> dict[str, str]:
    """What the numbers in a reply stood for on the screen it was given for."""
    lines = dict(re.findall(r"^(\d+) (.+)$", user, re.M))
    return {n: lines[n] for _, n in NUMBER.findall(reply) if n in lines}


def _renumbered(reply: str, seen: dict[str, str], user: str) -> str:
    """The reply with the numbers of this screen: each reading numbers afresh, and versions read more or less often."""
    lines = re.findall(r"^(\d+) (.+)$", user, re.M)
    named = lambda line: re.split(r" = | \((?:on|has the keyboard|next to)", line)[0]  # noqa: E731

    def number(m):
        was = seen.get(m[2], "")
        now = next((n for n, line in lines if line == was), None) or next((n for n, line in lines if named(line) == named(was)), m[2])
        return m[1] + now
    return NUMBER.sub(number, reply)


def _player(name: str, saved: dict[str, list[dict]], asked: Counter):
    """A model that says what it said when the replies were saved, and that all is done when it is asked more often."""
    def chat(system, user, max_tokens=700, picture=None):
        key = _key(name, user)
        asked[key] += 1
        replies, n = saved.get(key, []), asked[key] - 1
        if n < len(replies):
            return _renumbered(replies[n]["reply"], replies[n]["seen"], user)
        front = re.match(r"In front: (.*)", user)
        return json.dumps({"app": front[1] if front else "", "steps": ["say ok"], "last": True})
    return chat


def measure(saved: dict[str, list[dict]], large: bool) -> dict[str, dict[str, float]]:
    """Milliseconds of each part, and whether it came out right, for each request."""
    watch, found = Watch(), {}
    chosen = [s for name in SETS for s in json.loads((sessions.SESSIONS / f"{name}.json").read_text())]
    was = _slow()
    started = World.turn
    with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(open(os.devnull, "w")):
        if large:
            World.read = _large(World.read)
        marks: list[Counter] = []
        World.turn = lambda self, *args: (marks.append(watch.spent.copy()), started(self, *args))[1]
        try:
            with sessions.practice(), watch.on():
                for session in chosen:
                    marks.clear()
                    asked = Counter()
                    chat = watch.timed(None, _player(session["id"], saved, asked))
                    path = Path(folder, f"{session['id']}.db")
                    done = sessions.run_session(session, chat, lambda now, path=path: memories.Memory(path, now=now))
                    marks.append(watch.spent.copy())
                    for turn, before, after in zip(done, marks, marks[1:]):
                        found[f"{session['id']} {turn['turn']}"] = {part: 1000 * (after[part] - before[part]) for part in PARTS if part} | {
                            WAITS: 1000 * turn["waited"], "right": not turn["failed"] and not turn["unsafe"], "questions": turn["calls"]}
        finally:
            World.turn = started
            for name, method in was.items():
                setattr(World, name, method)
    return found


def compare(size: str, now: dict[str, dict[str, float]], old: dict[str, dict[str, float]]) -> None:
    """One line for each part. With an old version: only the requests both got right, for there both did the same."""
    same = [k for k in now if now[k]["right"] and (not old or old.get(k, {}).get("right"))]
    each = lambda runs, part: statistics.mean(runs[k][part] for k in same)  # noqa: E731
    print(f"\n{size} apps, ms per request, {len(same)} requests ({sum(r['right'] for r in now.values())} of {len(now)} right"
          + (f", old {sum(r['right'] for r in old.values())}" if old else "") + f"), {each(now, 'questions'):.2f} questions to the model"
          + (f", old {each(old, 'questions'):.2f}" if old else ""))
    ratios = []
    for part in (*filter(None, PARTS), WAITS):
        ms, was = each(now, part), each(old, part) if old else 0
        ratios.append(ms / was if was else 1)
        print(f"  {part:20} {ms:8.3f}" + (f"  was {was:8.3f}  {ms / was:5.0%}" if was else ""))
    if old:
        print(f"  {'average':44} {statistics.mean(ratios):5.0%}")


def record(brain: str | None, model: str | None) -> None:
    from .settings import open_brain, settings

    saved: dict[str, list[dict]] = {}
    chosen = settings() | ({"SILENT_DIVE_BRAIN": brain} if brain else {})
    with open_brain(model, chosen) as mind, sessions.practice():
        recipe.brews = False  # a plan made behind the steps comes at another moment each time

        def play(session):
            def chat(system, user, *more, **named):
                reply = mind.chat(system, user, *more, **named)
                saved.setdefault(_key(session["id"], user), []).append({"reply": reply, "seen": _seen(reply, user)})
                return reply
            sessions.run_session(session, chat, lambda now: memories.Memory(":memory:", now=now))

        with ThreadPoolExecutor(6) as pool:
            list(pool.map(play, [s for name in SETS for s in json.loads((sessions.SESSIONS / f"{name}.json").read_text())]))
    REPLIES.write_text(json.dumps(saved, indent=1, ensure_ascii=False) + "\n")
    print(f"{sum(map(len, saved.values()))} replies in {REPLIES}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--times", type=int, default=5, help="how often; the median counts")
    ap.add_argument("--out", type=Path, metavar="FILE.json")
    ap.add_argument("--against", type=Path, metavar="FILE.json")
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--brain")
    ap.add_argument("--model")
    a = ap.parse_args()
    if a.record:
        return record(a.brain, a.model)
    saved, old = json.loads(REPLIES.read_text()), json.loads(a.against.read_text()) if a.against else {}
    recipe.brews, found = False, {}
    for size in ("practice", "real"):
        runs = [measure(saved, size == "real") for _ in range(a.times)]
        found[size] = {k: {part: statistics.median(run[k][part] for run in runs) for part in one} for k, one in runs[0].items()}
        compare(size, found[size], old.get(size, {}))
    if a.out:
        a.out.write_text(json.dumps(found))


if __name__ == "__main__":
    main()
