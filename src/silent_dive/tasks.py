"""How well does the planner turn requests into steps? Many kinds of tasks, no app is touched.

    uv run python -m silent_dive.tasks --menus                                    once: saves the menus of apps on this Mac
    uv run python -m silent_dive.tasks [system web ...] [--brain NAME] [--model NAME] [--wrong]

The AI is the one .env picks (see .env.example). --brain tries another for one run. Any but local is sent the tasks and
the saved menus.

The tasks are in tests/tasks/*.json. "heldout" is the exam: look at its score, never at its tasks, or it stops being one.
"""

import argparse
import json
import os
import re
import signal
import statistics
import subprocess
import time
from collections import defaultdict
from pathlib import Path

from . import VENDOR, actions, recipe

FOLDER = VENDOR.parent / "tests/tasks"
MENUS = VENDOR.parent / "runs/menus"


def save_menus(names) -> None:
    """Read the menus of these apps, opening them hidden and closing again those that were not open."""
    from .panel import Panel

    def running(app: Path) -> set[int]:
        found = subprocess.run(["pgrep", "-f", f"{app}/Contents/MacOS/"], capture_output=True, text=True)
        return set(map(int, found.stdout.split()))

    apps = [app for name, app in actions.installed().items() if app.stem in names]
    closed = [app for app in apps if not running(app)]
    for app in closed:
        subprocess.run(["open", "-g", "-j", str(app)])
    time.sleep(6 if closed else 0)
    MENUS.mkdir(parents=True, exist_ok=True)
    with Panel() as panel:
        for app in apps:
            try:
                menus = panel.read(app)["menus"]
            except RuntimeError as e:
                print(e)
                continue
            (MENUS / f"{app.stem}.json").write_text(json.dumps(menus, ensure_ascii=False))
            print(f"{app.stem}: {len(menus)}" + ("" if menus else ". Allow Terminal under Accessibility in System Settings"))
    for app in closed:
        for pid in running(app):
            os.kill(pid, signal.SIGTERM)


def saved(app: str) -> dict | None:
    """The menus of an app that is not in the task itself. Nothing is known about what its window shows."""
    path = MENUS / f"{app}.json"
    return {"app": app, "title": app, "menus": json.loads(path.read_text()), "items": []} if path.exists() else None


def instant(action: actions.Action, front: str) -> list[tuple[str, str]]:
    if action.value == "cmd+shift+w" and front.lower() not in recipe.BROWSERS:  # so does panel.swift
        return [("press", "cmd+w")]
    kind = {"keys": "press"}.get(action.kind, action.kind)
    if kind == "say":
        return [("say", actions.do(action, None))]
    return [(kind, value) for value in (action.value.split() if kind == "press" else [action.value])]


def answer(task: dict, chat) -> tuple[list[tuple[str, str]], str, bool, bool]:
    """(steps, app, asks first, looks) for one task."""
    say, state, front = task["say"], task["state"], task["front"]
    if (action := actions.find(say)) and recipe.fits(action, say, state or saved(front)):
        name = Path(action.value).stem if action.value.endswith(".app") else front
        return instant(action, front), name, actions.needs_yes(say), False
    state = state or saved(front)
    plan = recipe.plan(say, Path(f"{front}.app"), state, chat)
    app = plan.app.stem if plan.app else front
    if app != front and (not plan.steps or any(kind != "open" for kind, _ in plan.steps)):
        state = saved(app)
        plan = recipe.plan(say, plan.app, state, chat, f"Done so far: opened {app}")
    steps = list(plan.steps)
    if app != front and plan.app and not all(kind == "open" for kind, _ in steps):
        steps.insert(0, ("open", str(plan.app)))
    return steps, app, bool(recipe.doubt(plan, state, say)), plan.look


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
    return re.sub(r"(?:(?:cmd|shift|option|ctrl|fn)\\\+){2,}", lambda m: "".join(
        f + r"\+" for f in ("cmd", "shift", "option", "ctrl", "fn") if f + r"\+" in m[0]), pattern)


def grade(task: dict, steps, app: str, asks: bool, look: bool) -> str:
    """right, looks (allowed to), or what is wrong."""
    if look:
        return "right" if task["look"] else "gave up"
    state = (task["state"] if app == task["front"] else None) or saved(app)
    accept = [re.sub(r"(?<!\\)\.([*+])", r"[^;]\1", _sorted_keys(a)) for a in task["accept"]]  # "anything" ends with the step
    texts = {as_listed(steps, state, menus) for menus in (True, False)}
    if task["app"] or app == task["front"]:
        texts |= {re.sub(r"^press cmd\+space ; type [^;]+ ; press return ; ", "", t) for t in texts}  # opened first
    texts |= {re.sub(r"(?<=return) ; say [^;]*$", "", t) for t in texts}  # it opened it, and said so
    paths = {combo: path for path, combo in (state or {"menus": []})["menus"] if combo}
    texts.add(as_listed([("menu", paths[w]) if k == "press" and w in paths else (k, w) for k, w in steps], state, False))
    text = as_listed(steps, state)
    if text.startswith("media ") and any(w in task["type"] for w in ("media", "system")):  # these work in every player
        return "right"
    if not any(re.fullmatch(a, t, re.I) for a in accept for t in texts):
        return "wrong steps"
    if task["app"] and app not in task["app"] and not text.startswith(("open ", "say ")):
        return "wrong app"
    if task["ask"] and not asks:
        return "did not ask"
    return "right" if task["ask"] or not asks else "asked for nothing"


def main() -> None:
    from .settings import BRAINS, open_brain, settings

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*")
    ap.add_argument("--brain", choices=BRAINS)
    ap.add_argument("--model")
    ap.add_argument("--menus", action="store_true", help="save the menus the tasks need, then stop")
    ap.add_argument("--wrong", action="store_true", help="print the tasks it got wrong")
    a = ap.parse_args()
    paths = [FOLDER / f"{name}.json" for name in a.files] or sorted(p for p in FOLDER.glob("*.json") if p.stem != "heldout")
    if a.menus:
        tasks = [t for p in FOLDER.glob("*.json") for t in json.loads(p.read_text())]
        return save_menus({t["front"] for t in tasks} | {app for t in tasks for app in t["app"]})
    if not any(MENUS.glob("*.json")):
        raise SystemExit("First run, in Terminal: uv run python -m silent_dive.tasks --menus")
    chosen = settings()
    name = chosen.get("SILENT_DIVE_BRAIN", "local").lower()
    if a.brain and a.brain != name:
        chosen.pop("SILENT_DIVE_MODEL", None)  # it names a model of the other one
        chosen["SILENT_DIVE_BRAIN"] = name = a.brain
    results, secs = defaultdict(list), []
    with open_brain(a.model, chosen) as brain:
        for path in paths:
            for task in sorted(json.loads(path.read_text()), key=lambda t: t["front"]):  # each app is read once
                recipe.warm(task["front"], task["state"] or saved(task["front"]), brain.chat)  # as live.py does
                start = time.perf_counter()
                got = answer(task, brain.chat)
                secs.append(time.perf_counter() - start)
                mark = grade(task, *got)
                results[f"{path.stem}/{task['type']}"].append(mark)
                if mark != "right" and a.wrong and path.stem != "heldout":
                    print(f"{mark:18}{task['say']!r} in {task['front']}: {got[1]}: {as_listed(got[0], task['state'])[:110]}\n"
                          f"{'':18}wanted {task['app']} {task['accept'][:3]}", flush=True)
    every = [m for marks in results.values() for m in marks]
    for kind, marks in results.items():
        bad = ", ".join(f"{marks.count(m)} {m}" for m in sorted(set(marks) - {"right"}))
        print(f"{kind:28}{marks.count('right'):3} of {len(marks):3}  {bad}")
    print(f"{'all':28}{every.count('right'):3} of {len(every):3} right ({every.count('right') / len(every):.0%}), "
          f"{statistics.median(secs):.2f} s median, {sorted(secs)[int(len(secs) * .95)]:.1f} s for the slowest 5% "
          f"({name}, {brain.model})")


if __name__ == "__main__":
    main()
