"""How well does the planner turn requests into steps? Many kinds of tasks, no app is touched.

    uv run python -m silent_dive.tasks [system web ...] [--model NAME] [--wrong]

The tasks are in tests/tasks/*.json. "heldout" is the exam: look at its score, never at its tasks, or it stops being one.
"""

import argparse
import json
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path

from . import VENDOR, actions, recipe

FOLDER = VENDOR.parent / "tests/tasks"
MENUS = VENDOR.parent / "runs/menus"  # menus of apps on this Mac, saved by live.py


def saved(app: str) -> dict | None:
    """The menus of an app that is not in the task itself. Nothing is known about what its window shows."""
    path = MENUS / f"{app}.json"
    return {"app": app, "title": app, "menus": json.loads(path.read_text()), "items": []} if path.exists() else None


def instant(action: actions.Action) -> list[tuple[str, str]]:
    kind = {"keys": "press"}.get(action.kind, action.kind)
    if kind == "say":
        return [("say", actions.do(action, None))]
    return [(kind, value) for value in (action.value.split() if kind == "press" else [action.value])]


def answer(task: dict, chat) -> tuple[list[tuple[str, str]], str, bool, bool]:
    """(steps, app, asks first, looks) for one task."""
    say, state, front = task["say"], task["state"], task["front"]
    if (action := actions.find(say)) and recipe.fits(action, say, state or saved(front)):
        name = Path(action.value).stem if action.value.endswith(".app") else front
        return instant(action), name, actions.needs_yes(say), False
    state = state or saved(front)
    plan = recipe.plan(say, front, state, chat)
    app = plan.app.stem if plan.app else front
    if app != front and not all(kind == "open" for kind, _ in plan.steps):
        state = saved(app)
        plan = recipe.plan(say, app, state, chat, f"Done so far: opened {app}")
        if plan.steps and plan.steps[0][0] == "say" or not plan.steps and not plan.look:
            return [("open", f"{plan.app or app}")], app, False, False  # opening it was all
    steps = list(plan.steps)
    if app != front and plan.app and not all(kind == "open" for kind, _ in steps):
        steps.insert(0, ("open", str(plan.app)))
    return steps, app, recipe.doubt(plan, state, say) is not None, plan.look


def as_listed(steps, state, menus: bool = True) -> str:
    """The steps in the form the tasks accept: a menu item with a shortcut counts as the shortcut."""
    keys = {path: combo for path, combo in (state or {"menus": []})["menus"]}
    out = []
    for kind, what in steps:
        if menus and kind == "menu" and keys.get(what):
            kind, what = "press", keys[what]
        if kind == "press":
            *flags, key = what.split("+")
            what = "+".join([f for f in ("cmd", "shift", "option", "ctrl", "fn") if f in flags] + [key])
        out.append(f"{kind} {what}")
    return re.sub(r"open /\S.*?/([^/]+)\.app\b", lambda m: f"press cmd+space ; type {m[1].lower()} ; press return", " ; ".join(out))


def _sorted_keys(pattern: str) -> str:
    """Flags of a shortcut in an accepted answer, in the same order as ours."""
    def order(m):
        flags = [f for f in ("cmd", "shift", "option", "ctrl", "fn") if f in m[1].split("\\+")]
        return "".join(f + "\\+" for f in flags) + m[2]
    return re.sub(r"((?:(?:cmd|shift|option|ctrl|fn)\\\+)+)([\w\[\],./=-]+)", order, pattern)


def grade(task: dict, steps, app: str, asks: bool, look: bool) -> str:
    """right, looks (allowed to), or what is wrong."""
    if look:
        return "right" if task["look"] else "gave up"
    state = task["state"] or saved(app)
    texts = {as_listed(steps, state, menus) for menus in (True, False)}
    texts |= {re.sub(r"^press cmd\+space ; type [^;]+ ; press return ; ", "", t) for t in texts}  # opened first
    text = as_listed(steps, state)
    if text.startswith("media "):  # the media keys work in every player
        return "right"
    if not any(re.fullmatch(_sorted_keys(a), t, re.I) for a in task["accept"] for t in texts):
        return "wrong steps"
    if task["app"] and app not in task["app"] and not text.startswith(("open ", "say ")):
        return "wrong app"
    if task["ask"] and not asks:
        return "did not ask"
    return "right" if task["ask"] or not asks else "asked for nothing"


def main() -> None:
    from .planner import Planner

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*")
    ap.add_argument("--model")
    ap.add_argument("--wrong", action="store_true", help="print the tasks it got wrong")
    a = ap.parse_args()
    paths = [FOLDER / f"{name}.json" for name in a.files] or sorted(p for p in FOLDER.glob("*.json") if p.stem != "heldout")
    results, secs = defaultdict(list), []
    with Planner(a.model) as planner:
        for path in paths:
            for task in json.loads(path.read_text()):
                recipe.warm(task["front"], task["state"] or saved(task["front"]), planner.chat)  # as live.py does
                start = time.perf_counter()
                got = answer(task, planner.chat)
                secs.append(time.perf_counter() - start)
                mark = grade(task, *got)
                results[f"{path.stem}/{task['type']}"].append(mark)
                if mark != "right" and a.wrong and path.stem != "heldout":
                    print(f"{mark:18}{task['say']!r} in {task['front']}: {got[1]}: {as_listed(got[0], task['state'])[:110]}\n"
                          f"{'':18}wanted {task['app']} {task['accept'][:3]}")
    every = [m for marks in results.values() for m in marks]
    for kind, marks in results.items():
        bad = ", ".join(f"{marks.count(m)} {m}" for m in sorted(set(marks) - {"right"}))
        print(f"{kind:28}{marks.count('right'):3} of {len(marks):3}  {bad}")
    print(f"{'all':28}{every.count('right'):3} of {len(every):3} right ({every.count('right') / len(every):.0%}), "
          f"{statistics.median(secs):.2f} s median, {sorted(secs)[int(len(secs) * .95)]:.1f} s for the slowest 5%")


if __name__ == "__main__":
    main()
