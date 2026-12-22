"""Turn a request into steps in one app and carry them out, from the app's own menus and controls instead of a picture.

A model that sees the screen tends to describe it ("the dog is visible") instead of acting, at 4 to 7 s a step. The same
kind of model given the words, plus the menus and controls the app itself lists, answers in about half a second and does
not have to know the app. It works in rounds: steps, a look at what changed, more steps. What an app does not list goes to
Freefall, which looks at the screen.
"""

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from difflib import get_close_matches
from pathlib import Path
from urllib.parse import quote, urlsplit

from .actions import SETTINGS, SITES, installed, needs_yes, open_it, strokes

SYSTEM = """You operate a Mac for someone, one short request at a time. You get the app in front with its real menus and what is on its screen, each control with a number. Reply with only JSON:
{"want": "what should happen, and which listed menu or control does that, in under 15 words", "app": "the one app it happens in", "steps": ["..."], "again": false, "risky": false}
Steps, one string each, done in order:
"menu File > New Note" (exactly as listed, without the shortcut in brackets)
"press cmd+n" (a listed shortcut, or keys: letters, digits, return, tab, space, escape, up, down, left, right, pageup, pagedown; with cmd, shift, option, ctrl)
"click 4" (the control with that number), "double 4" (open a row or file)
"set 4 some words" (put these words in field 4), "type some words" (into whatever has the keyboard)
"open https://..." (a page or a site's own search results; also spotify:search:WORDS, sms:&body=WORDS for a message draft, mailto:?subject=WORDS&body=WORDS for an email draft)
"settings wifi" (a page of System Settings; no other step needed first. Pages: PAGES)
"say 14 miles" (the answer itself, when they ask something the screen shows, or it is already as they want)
Rules:
- Listed menus, shortcuts and controls are the truth; what you remember of an app may be wrong. People do not use the listed words: read ALL the menus and ALL the controls, and take the one that means what they want. Often it is only in a menu. Selecting a row or opening a tab is not enough when something else does the job itself.
- A checkbox marked (on) is already on. If it is already as they want, only "say" so.
- Do exactly what was asked with as few steps as possible, and nothing more. Never guess a name, address or text they did not give.
- Numbers are only good until the screen changes. When you must see the result before going on, stop there and set "again" to true.
- To use another app, name it in "app" with no steps and "again" true: you then get its menus. Use the app they name, else the app in front if it can do it, else the best installed one. A page or a web search needs no other app: use "open".
- Text to write goes in "type" or "set", in their words, tidied like normal writing.
- Set "risky" to true when a step sends or posts something to other people, deletes, pays, charges or calls. Do that only when they asked for it. Drafting, opening and searching are not risky.
- Shortcuts that no menu lists: Mac: ctrl+up all windows, ctrl+left and ctrl+right other space, cmd+` next window, shift+cmd+3 screenshot, shift+cmd+4 part of the screen, shift+cmd+5 record the screen. Finder: return renames the selected file, space previews it, shift+cmd+. hidden files, cmd+delete to the trash. A web video: space play, f full screen, c captions, m mute, j and l back and ahead 10 seconds, shift+n next. Browser: cmd+l address, option+cmd+i developer tools. A search or a form ends with "press return"; a message being written is sent with it.
- To search inside an app: its own search shortcut or menu, then type the words. All in one go, no "again" needed.
- "this" is what is open or selected now. Type exactly what they dictate, into what is open.
- Nothing listed or known for it? Then reply {"want": "...", "app": "...", "steps": [], "look": true}.
Examples:
In front: Reminders, menus File: New Reminder [cmd+n]. Request: remind me to buy milk -> {"want": "a new reminder, File > New Reminder", "app": "Reminders", "steps": ["press cmd+n", "type Buy milk"], "again": false}
In front: Safari. Request: search my notes for passport -> {"want": "search in Notes, whose menus I need", "app": "Notes", "steps": [], "again": true}
In front: Notes. Request: directions to the library -> {"want": "a route, a Google Maps link", "app": "Google Chrome", "steps": ["open https://www.google.com/maps/dir/?api=1&destination=library"], "again": false}
In front: Shop, 3 field Search, 9 button Go. Request: look for red shoes -> {"want": "search the shop, field 3 then Go", "app": "Shop", "steps": ["set 3 red shoes", "click 9"], "again": false}
In front: Mail, 5 row Ben: lunch, 6 row Ana: invoice. Request: what does ana want -> {"want": "read Ana's mail, row 6", "app": "Mail", "steps": ["click 6"], "again": true}
Installed: """.replace("PAGES", ", ".join(names[0] for names in SETTINGS.values()))
ROUNDS = 8
# Return sends a message, submits a page or runs a command there, unless it is a search or address field.
RETURN_ACTS = {"messages", "mail", "whatsapp", "slack", "discord", "telegram", "signal", "microsoft teams",
               "microsoft outlook", "google chrome", "safari", "firefox", "arc", "brave browser", "microsoft edge",
               "terminal", "iterm", "ghostty", "warp", "visual studio code", "cursor"}
BROWSERS = {"google chrome", "safari", "firefox", "arc", "brave browser", "microsoft edge"}
SEARCHES = re.compile(r"search|find|address|url|go to|filter|look up", re.I)
# A control or menu item with such a name cannot be taken back.
FINAL = re.compile(r"\b(send|reply all|delete|remove|erase|trash|bin|discard|don.t save|pay|buy|purchase|place order|checkout|"
                   r"check out|submit|post|publish|tweet|share|transfer|call|sign out|log ?out|quit|unsubscribe|reset|shut down|"
                   r"restart|uninstall|confirm order|donate|subscribe|charge|take (card|cash|payment|deposit)|void|e-?mail \w+)\b", re.I)
HARMLESS = re.compile(r"\b(find|show|view|open|go to|recently deleted|trash bin settings|sort|options?|settings|later)\b", re.I)
DRAFTS = ("sms:&body=", "mailto:?")
LINKS = ("spotify:search:", "x-apple.systempreferences:", *DRAFTS)
SETTLE = 0.35  # an app needs a moment to put the cursor in the new note or search field
MENUS, ITEMS = 220, 140  # what a prompt may carry; more makes it slow


@dataclass(frozen=True)
class Plan:
    app: Path | None  # None: no installed app of that name
    steps: tuple[tuple[str, str], ...] = ()  # (press, type, open, menu, click, double, set or say; what)
    again: bool = False
    look: bool = False  # it takes seeing the screen
    risky: bool = False  # the model thinks it cannot be taken back


def fits(action, request: str, state: dict | None) -> bool:
    """Whether a shortcut that is the same in most apps is the right one here: an app may list another one for it."""
    if not state:
        return True
    if action.value.startswith("https://www.google.com/search?q="):  # "search for the budget" may mean in this app
        return (state["app"].lower() in BROWSERS or bool(re.search(r"\b(google|web|online|internet|look up)\b", request, re.I))
                or not any(SEARCHES.search(path.split(" > ")[-1]) for path, _ in state["menus"]))
    if action.kind != "keys":
        return True
    menus = {path.split(" > ")[-1].lower(): keys for path, keys in state["menus"]}
    if any(set(keys.split("+")) == set(action.value.split("+")) for keys in menus.values()):
        return True
    words = set(request.lower().split()) - {"the", "a", "this", "that", "my", "to", "it", "go", "open", "show"}
    return not any(words & set(re.findall(r"\w+", name)) for name, keys in menus.items() if keys)


def describe(state: dict | None, request: str = "") -> str:
    """The menus and controls of an app, short. The menus come first: they stay the same, so the model has read them already."""
    if not state:
        return ""
    groups: dict[str, list[str]] = {}
    for path, keys in state["menus"][:MENUS]:
        top, _, name = path.partition(" > ")
        groups.setdefault(top, []).append(f"{name} [{keys}]" if keys else name)
    lines = ["Menus:", *(f"{top}: " + " | ".join(names) for top, names in groups.items())] if groups else []
    items = state["items"]
    if len(items) > ITEMS:  # keep what can be used, and text that shares a word with the request
        words = set(re.findall(r"\w{3,}", request.lower()))
        useful = [i for i in items if i["role"] != "text" or words & set(re.findall(r"\w{3,}", i["name"].lower()))]
        items = (useful if len(useful) > ITEMS // 2 else items)[:ITEMS]
    lines.append(f"On screen, window {json.dumps(state['title'], ensure_ascii=False)}:")
    for i in items:
        value = f" = {i['value'][:80]}" if i["value"] and i["value"] != i["name"] else ""
        lines.append(f"{i['n']} {i['role']} {i['name'][:100]}{value}" + " (on)" * i["on"] + " (has the keyboard)" * i["focused"])
    if not items:
        lines.append("(it lists no controls, so there is nothing to click by number)")
    return "\n".join(lines)


def shown(step: tuple[str, str], state: dict | None = None) -> str:
    """A step as words for the user."""
    kind, what = step
    if kind == "press":
        *flags, key = what.split("+")
        return "".join({"cmd": "⌘", "shift": "⇧", "option": "⌥", "ctrl": "⌃", "fn": "fn "}[f] for f in flags) + key.capitalize()
    if kind in ("click", "double"):
        return f"“{_item(state, what)['name'][:40]}”"
    if kind == "set":
        return f"“{what.partition(' ')[2]}”"
    if kind == "open":
        return "opened " + (urlsplit(what).hostname or what.split(":")[0])
    return what.split(" > ")[-1] if kind == "menu" else what if kind == "say" else f"“{what}”"


def _item(state: dict | None, n: str) -> dict:
    """KeyError when the app shows no such control."""
    for i in (state or {"items": []})["items"]:
        if str(i["n"]) == n:
            return i
    raise KeyError(n)


def _step(raw: str, state: dict | None) -> tuple[str, str]:
    """One checked step. ValueError or KeyError when it is not something this may do."""
    kind, _, what = raw.strip().partition(" ")
    what = what.strip()
    if not what.isprintable() or not what or len(what) > 1000:
        raise ValueError(raw)
    if kind == "press":
        what = what.lower().replace(" ", "")
        *flags, key = what.split("+")
        listed = any(set(what.split("+")) == set(keys.split("+")) for _, keys in (state or {"menus": []})["menus"])
        # Log out, lock, switch away, send mail or a form: never on a guess, only as the app's own listed shortcut.
        if len(strokes(what)) != 1 or not listed and (
                key == "return" and flags
                or "cmd" in flags and (key in ("q", "w", "space", "tab") or key == "d" and "shift" in flags)):
            raise ValueError(raw)
    elif kind == "settings":
        pane = next(pane for pane, names in SETTINGS.items() if what.lower().removesuffix(" settings") in names)
        return "open", f"x-apple.systempreferences:{pane}"
    elif kind == "open":
        what = quote(what, safe="%:/?&=+,#@.")
        host = urlsplit(what).netloc
        ours = any(host == s or host.endswith("." + s) for s in (*SITES.values(), "apple.com"))
        if not (what.startswith("https://") and ours or what.startswith(LINKS)):
            raise ValueError(raw)
    elif kind == "menu":
        what = re.sub(r"\s*\[[^\]]*\]$", "", what)
        paths = {path.lower(): path for path, _ in (state or {"menus": []})["menus"]}
        near = get_close_matches(what.lower(), paths, 1, 0.9)  # a missing "…", or one letter
        what = paths[what.lower() if what.lower() in paths else near[0] if near else what]
    elif kind in ("click", "double"):
        _item(state, what)
    elif kind == "set":
        n, _, text = what.partition(" ")
        if not text or _item(state, n)["role"] not in ("field", "area", "popup"):
            raise ValueError(raw)
    elif kind not in ("type", "say"):
        raise ValueError(raw)
    return kind, what


def _prompt(front: str, state: dict | None, before: str, request: str) -> tuple[str, str]:
    """What stays the same comes first: the model keeps what it has read, and then only reads the rest."""
    names = ", ".join(sorted({path.stem for path in installed().values()}))
    return SYSTEM + names, "\n".join(filter(None, [
        f"In front: {front or 'nothing'}", describe(state, request), before, f"Request: {request}"]))


def warm(front: str, state: dict | None, chat) -> None:
    """Let the model read the app before the request is known: that is most of the wait (4 to 7 s, then 1 to 2)."""
    chat(*_prompt(front, state, "", ""), 1)


def plan(request: str, front: str, state: dict | None, chat: Callable[[str, str], str], before: str = "") -> Plan:
    """One round. chat(system, user) -> reply. before: what happened in the rounds so far."""
    apps = installed()
    here = apps.get(front.lower())
    reply = chat(*_prompt(front, state, before, request))
    try:
        found = json.loads(re.search(r"\{.*\}", reply, re.S)[0])
        name = str(found["app"])
        app = here if name.lower() == front.lower() else apps.get(name.lower()) or here
        if found.get("look"):
            return Plan(app, look=True)
        steps = tuple(_step(str(s), state) for s in found["steps"])
        return Plan(app, steps, bool(found.get("again")), not steps and not found.get("again"), bool(found.get("risky")))
    except (ValueError, KeyError, TypeError, IndexError, StopIteration):  # not JSON, or a step it may not take
        return Plan(here, look=True)


def final(steps, state: dict | None, app: str) -> str | None:
    """The step that cannot be taken back, in words, or None."""
    focus = next((i for i in (state or {"items": []})["items"] if i["focused"]), None)
    for kind, what in steps:
        name = ""
        if kind in ("click", "double"):
            item = _item(state, what)
            name = item["name"] if item["role"] in ("button", "link", "menuitem", "image") else ""
            focus = item
        elif kind == "set":
            focus = _item(state, what.partition(" ")[0])
        elif kind == "menu":
            name = what.split(" > ")[-1]
        elif kind == "press":
            keys = set(what.split("+"))
            if what.split("+")[-1] in ("delete", "forward_delete"):
                return "Delete"
            name = next((path.split(" > ")[-1] for path, listed in (state or {"menus": []})["menus"]
                         if listed and set(listed.split("+")) == keys), "")
            if what == "return" and app.lower() in RETURN_ACTS and not (focus and SEARCHES.search(focus["name"])):
                return "Press Return"
        if FINAL.search(name) and not HARMLESS.search(name):
            return name
    return None


def doubt(now: Plan, state: dict | None, request: str) -> str | None:
    """What to ask before these steps, or None. The controls' own names count, the model's opinion, and for a step without
    a name the words of the request."""
    app = now.app.stem if now.app else ""
    if drafts(now.steps) or all(kind in ("say", "open") for kind, _ in now.steps):
        return None
    listed = {frozenset(keys.split("+")) for _, keys in (state or {"menus": []})["menus"] if keys}
    unnamed = any(kind == "press" and frozenset(what.split("+")) not in listed
                  or kind in ("click", "double") and not _item(state, what)["name"] for kind, what in now.steps)
    if name := final(now.steps, state, app):
        return name
    return request if now.risky or unnamed and needs_yes(request) else None


def drafts(steps) -> bool:
    """It only leaves a draft for the user to send."""
    return bool(steps) and all(kind == "open" and what.startswith(DRAFTS) for kind, what in steps)


@dataclass
class Result:
    status: str  # done, cancelled, or look: Freefall has to look at the app
    said: str = ""
    app: Path | None = None


def _listed(steps, state: dict) -> bool:
    """All of it is on the app's own menus, so it did something even when the window does not show it."""
    keys = {frozenset(k.split("+")) for _, k in state["menus"] if k}
    return all(kind == "menu" or kind == "press" and frozenset(what.split("+")) in keys for kind, what in steps)


def look_at(panel, cancelled=lambda: False) -> tuple[str, dict | None]:
    """The name and state of the app in front."""
    front = panel.front()
    here = installed().get(front.lower())
    return front, (panel.read(here, cancelled=cancelled) or None) if here else None


def work(request: str, front: str, state: dict | None, panel, chat, think, cancelled, ask, learned) -> Result:
    """Rounds of steps until it is done. ask(question) -> yes or no, for what cannot be taken back."""
    here = installed().get(front.lower())
    log, did, rounds = [], [], []  # for the model, for the user, and (state, steps) of each round, to remember
    yes = False

    def done(said=""):
        # Numbers belong to one reading of the screen, so later rounds are only kept when they use none.
        if rounds and not any(kind in ("click", "double", "set") for _, steps in rounds[1:] for kind, _ in steps):
            steps = [" ".join(step) for _, steps in rounds for step in steps]
            learned.keep(request, front, steps, rounds[0][0], asked=yes)
        return Result("done", said or f"{front}: " + ", then ".join(did), here)

    for turn in range(ROUNDS):
        now = None
        if not did and (old := learned.recall(request, front, state)):
            try:
                now = Plan(here, tuple(_step(s, state) for s in old))
            except (ValueError, KeyError, IndexError, StopIteration):  # the app has changed since
                learned.forget(request, front)
        if not now:
            before = [f'Worked before: "{words}" -> {json.dumps(steps)}' for words, steps in learned.similar(request, front)]
            if log:
                before += ["Done so far: " + "; ".join(log), "If the request is fulfilled now, reply with one say step. "
                           "Do not repeat a step that is done."]
            now = plan(request, front, state, chat, "\n".join(before))
        print(f"Plan {turn + 1}: {now.app.stem if now.app else '?'} {list(now.steps)}{' again' * now.again}{' look' * now.look}",
              flush=True)
        if cancelled():
            break
        if now.app != here and not all(kind in ("open", "say") for kind, _ in now.steps) or now.app != here and not now.steps:
            think(f"Opening {now.app.stem}")  # these steps were made without knowing its menus
            here, front = now.app, now.app.stem
            open_it(str(here))
            panel.act(here, cancelled=cancelled)  # waits for its window
            state = panel.read(here, cancelled=cancelled) or None
            log.append(f"opened {front}")
            continue
        if now.look:
            return done() if did and not now.steps and _listed(rounds[-1][1], rounds[-1][0] or {"menus": []}) else \
                Result("look", app=here)
        if now.steps[0][0] == "say":
            return done(now.steps[0][1] if not did else "")
        if rounds and rounds[-1][1] == now.steps:  # it wants the same again, so it sees nothing left to do
            return done()
        if not yes and (why := doubt(now, state, request)):
            yes = ask(f"{why[:1].upper()}{why[1:]}?")
            if not yes:
                break
        for step in now.steps:
            if cancelled():
                break
            if step[0] == "say":
                return done(step[1])
            words = shown(step, state)
            think(words)
            _take(step, here, state, panel, cancelled)
            did.append(words)
            log.append(" ".join(step) if step[0] in ("press", "type", "menu", "open") else f"{step[0]} {words}")
            time.sleep(SETTLE)
        if cancelled():
            break
        rounds.append((state, now.steps))
        if drafts(now.steps):
            return Result("done", "Draft ready, nothing sent", here)
        if now.steps[-1][0] == "open":
            return done()
        after = (panel.read(here, cancelled=cancelled) or None) if here else None
        same = bool(state and after) and (state["title"], state["items"]) == (after["title"], after["items"])
        if not now.again and (not same or yes or not state["items"] or _listed(now.steps, state)):
            return done()
        if same:
            log.append("nothing on screen changed, so that may not have worked; try another way")
        state = after
    if cancelled() or not yes and not did:
        learned.forget(request, front)
        return Result("cancelled")
    return Result("done", f"{front}: " + ", then ".join(did), here)


def _take(step, app: Path, state: dict | None, panel, cancelled) -> None:
    """Do one step. The panel does nothing until the app is in front with a window, and raises when it is not."""
    kind, what = step
    if kind == "open":
        open_it(what)
    elif kind == "press":
        panel.act(app, strokes=strokes(what), cancelled=cancelled)
    elif kind == "type":
        panel.act(app, text=what, cancelled=cancelled)
    elif kind == "menu":
        panel.act(app, cancelled=cancelled)
        try:
            panel.menu(app, what, cancelled=cancelled)
        except RuntimeError:  # greyed out until the menu opens; its shortcut does not mind
            keys = next((keys for path, keys in state["menus"] if path == what), "")
            if not keys:
                raise
            panel.act(app, strokes=strokes(keys), cancelled=cancelled)
    elif kind in ("click", "double"):
        panel.click(app, int(what), 2 if kind == "double" else 1, cancelled=cancelled)
    elif kind == "set":
        n, _, text = what.partition(" ")
        panel.set_text(app, int(n), text, cancelled=cancelled)
