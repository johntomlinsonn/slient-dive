"""Turn a request into steps in one app and carry them out, from the app's own menus and controls instead of a picture.

A model that sees the screen tends to describe it ("the dog is visible") instead of acting, at 4 to 7 s a step. The same
kind of model given the words, plus the menus and controls the app itself lists, answers in about half a second and does
not have to know the app. It works in rounds: steps, a look at what changed, more steps. What an app does not list goes to
Freefall, which looks at the screen.
"""

import json
import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from difflib import get_close_matches
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

from .actions import SETTINGS, SITES, installed, needs_yes, open_it, strokes
from .panel import Gone

SYSTEM = """You operate a Mac for someone, one short request at a time. You get the app in front with its real menus and what is on its screen, each control with a number. Reply with only JSON:
{"want": "what should happen, and which listed menu or control does that, in under 15 words", "app": "the one app it happens in", "steps": ["..."], "again": false, "risky": false}
Steps, one string each, done in order:
"menu File > New Note" (exactly as listed, without the shortcut in brackets)
"press cmd+n" (a listed shortcut, or keys: letters, digits, return, tab, space, escape, up, down, left, right, pageup, pagedown; with cmd, shift, option, ctrl)
"click 4" (the control with that number), "double 4" (open a row or file)
"set 4 some words" (put these words in field 4, or pick that choice in popup 4; a slider takes a number or 80%), "type some words" (into whatever has the keyboard)
"open https://..." (a page or a site's own search results; also spotify:search:WORDS, sms:&body=WORDS for a message draft, mailto:?subject=WORDS&body=WORDS for an email draft)
"settings wifi" (a page of System Settings; no other step needed first. Pages: PAGES)
"say ANSWER" (answers them in a few words, with what the screen shows: ANSWER is the real name, number or text, never its control number; when they ask something the screen shows, or it is already as they want)
Rules:
- Listed menus, shortcuts and controls are the truth; what you remember of an app may be wrong. People do not use the listed words: read ALL the menus and ALL the controls, and take the one that means what they want. Often it is only in a menu. Selecting a row or opening a tab is not enough when something else does the job itself.
- A checkbox marked (on) is already on. If it is already as they want, only "say" so.
- Do exactly what was asked with as few steps as possible, and nothing more. Never guess a name, address or text they did not give.
- Numbers are only good until the screen changes. When you must see the result before going on, stop there and set "again" to true.
- To use another app, name it in "app" with no steps and "again" true: you then get its menus. Use the app they name, else the app in front if it can do it, else the best installed one. A page or a web search needs no other app: use "open".
- Text to write goes in "type" or "set", in their words, tidied like normal writing.
- Set "risky" to true when a step sends or posts something to other people, deletes, pays, charges or calls. Do that only when they asked for it. Drafting, opening and searching are not risky.
- Shortcuts that no menu lists: Mac: ctrl+up all windows, ctrl+left and ctrl+right other space, cmd+` next window, shift+cmd+3 screenshot, shift+cmd+4 part of the screen, shift+cmd+5 record the screen. Finder: return renames the selected file, space previews it, shift+cmd+. hidden files, cmd+delete to the trash. A web video: space play, f full screen, c captions, m mute, j and l back and ahead 10 seconds, shift+n next. Browser: cmd+l address, option+cmd+i developer tools. A search or a form ends with "press return".
- "Text", "tell", "reply" and "send" mean: write it and send it, with return or the app's own Send. "Write" and "draft" do not send.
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
NO_STEPS = "your last reply had no steps, but this app is open and these are its menus: give the steps, or look"
# Return sends a message, submits a page or runs a command there, unless it is a search or address field.
RETURN_ACTS = {"messages", "mail", "whatsapp", "slack", "discord", "telegram", "signal", "microsoft teams",
               "microsoft outlook", "google chrome", "safari", "firefox", "arc", "brave browser", "microsoft edge",
               "terminal", "iterm", "ghostty", "warp", "visual studio code", "cursor", "windsurf", "zed", "zoom.us", "claude", "chatgpt",
               "messenger"}
# A line break only starts a new line there; elsewhere it could send a message or run a command.
WRITING = {"microsoft word", "notes", "textedit", "pages", "stickies"}
EDITORS = {"visual studio code", "cursor", "windsurf", "xcode", "zed", "sublime text"}  # text is pasted there
LONGEST, LONGEST_CODE = 4000, 20_000  # characters in one step
BROWSERS = {"google chrome", "safari", "firefox", "arc", "brave browser", "microsoft edge"}
SEARCHES = re.compile(r"search|find|address|url|go to|filter|look up", re.I)
MESSAGES = re.compile(r"\b(message|chat|reply|comment|prompt|write|say)\b", re.I)
# A control or menu item with such a name cannot be taken back.
FINAL = re.compile(r"\b(send|reply all|deletes?|remove|erase|trash|bin|discard|don.t save|overwrite|pay|buy|purchase|"
                   r"place (?:your |the |my )?order|checkout|check out|submit|post|publish|tweet|share|transfer|call|block|"
                   r"sign out|log ?(?:out|off)|quit|leave meeting|unsubscribe|reset|shut down|restart|uninstall|donate|"
                   r"subscribe|charge|nudge|notify|invite|take (?:card|cash|payment|deposit)|void|e-?mail \w+|"
                   r"^facetime|dial|(?:start|join) (?:an? )?(?:audio|video|meeting)|(?:audio|video) chat)\b", re.I)
LOOKS = re.compile(r"(find|show|view|open|go to|sort|recently deleted)\b", re.I)  # "Show Trash": it only looks
AGREE = re.compile(r"(ok|okay|yes|continue|confirm|proceed|agree|allow|accept|done)\b", re.I)
WARNING = re.compile(r"are you sure|can.?not be undone|can.t be undone|permanently|do you want to|will be (deleted|charged|sent)", re.I)
ACTING_LINK = re.compile(r"log_?-?out|sign_?-?out|unsubscribe|delete|checkout|/buy", re.I)
TO_SEARCH = {"cmd+l", "cmd+f", "cmd+t", "option+cmd+f", "cmd+option+f", "cmd+k"}  # then the keyboard is in a search field
QUESTION = re.compile(r"\s*(what|who|whose|when|where|which|why|how|is|are|am i|does|did|has|do (i|you|we|they)|"
                      r"can you (tell|read)|read|tell me)\b", re.I)
DRAFTS = ("sms:&body=", "mailto:?")
EMAIL = {"mail", "microsoft outlook"}
EMAIL_HINT = ("A new email starts in its To field, so words typed there are lost. Use one step: "
              '"open mailto:?subject=WORDS&body=WORDS", also when it is for a person whose address you do not know, with a body of at most three short sentences.')
COMPOSE = re.compile(r"\b(write|compose|draft)\b.*\b(essay|paragraph|poem|story|article|summary|letter|about|on)\b", re.I)
COMPOSE_HINT = ('They want you to write it yourself: at most 250 words, in one "type" step after clicking where it goes, into what is '
                'open in front (also a Google Docs page in a browser), with \\n between paragraphs.')
EDITOR_HINT = ('Code goes in one "type" step: the whole file, with \\n and its indentation. It is pasted as it is. To replace what is '
               'in a file: click its text, "press cmd+a", then "type". To show an HTML file of theirs in the browser, once it is '
               'saved: "open index.html", with its own file name. Asked only to show it, that is the only step: change nothing, and "app" is still this '
               'editor, also when they name the browser.')
PLACE = re.compile(r"(?:check|open|show|see|look|log|sign|go|get|view|read|find)\b.* (?:on|in|from) (?:my |the )?(\w+)$")  # "check my grades on canvas"
COULD_NOT = re.compile(r"\s*(could not|couldn.t|cannot|can.t|forbidden)\b", re.I)
LINKS = ("spotify:search:", "x-apple.systempreferences:", *DRAFTS)
PAGE = 3  # seconds for a web page to open. ponytail: a fixed wait; a slow page still loses what is typed
SETTLE = 0.35  # an app needs a moment to put the cursor in the new note or search field
MENUS, ITEMS = 300, 140  # what a prompt may carry; more makes it slow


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
        return (state["app"].lower() in BROWSERS or bool(re.search(r"\b(google|web|online|internet|look up|search up)\b", request, re.I))
                or not any(SEARCHES.search(path.split(" > ")[-1]) for path, _ in state["menus"]))
    menus = {path.split(" > ")[-1].lower(): keys for path, keys in state["menus"]}
    if action.kind == "media" and action.value == "play" and state["app"].lower() not in ("spotify", "music"):
        return bool(re.search(r"\b(music|song)\b", request, re.I)) or not menus.keys() & {"play", "pause", "play/pause"}
    if action.kind != "keys":
        return True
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
    what = " ".join(what.split())
    if kind == "open":
        return "opened " + (urlsplit(what).hostname or what.startswith("file:") and unquote(what.split("/")[-1]) or what.split(":")[0])
    return what.split(" > ")[-1] if kind == "menu" else what if kind == "say" else f"“{what if len(what) < 80 else what[:80] + '…'}”"


def _item(state: dict | None, n: str) -> dict:
    """KeyError when the app shows no such control."""
    for i in (state or {"items": []})["items"]:
        if str(i["n"]) == n:
            return i
    raise KeyError(n)


def _in_editor(state: dict | None) -> bool:
    """In its text, that is: a line break in a code editor's own terminal would run a command."""
    state = state or {}
    return state.get("app", "").lower() in EDITORS and not any(
        i["focused"] and "terminal" in i["name"].lower() for i in state["items"])


def _own_page(what: str) -> str | None:
    """The address of an HTML file in the user's home folder, from its path or only its name (then the one changed last).
    No other kind of file, also not behind a link, and nothing hidden or downloaded: what is on the screen could have asked for it."""
    if re.match(r"(?!file:)[a-z-]+:", what, re.I):
        return None
    path, home = Path(unquote(what.removeprefix("file://"))), Path.home().resolve()
    if path.suffix.lower() not in (".html", ".htm") or not re.fullmatch(r"[\w .()-]+", path.name):
        return None

    def ours(file: Path) -> bool:
        return file.is_file() and file.suffix.lower() in (".html", ".htm") and file.is_relative_to(home) and not any(
            part.startswith(".") or part.lower() in ("library", "node_modules", "downloads") for part in file.relative_to(home).parts)

    if path.is_absolute() and path.exists():
        return path.resolve().as_uri() if ours(path.resolve()) else None
    try:
        found = subprocess.run(["mdfind", "-onlyin", str(home), f'kMDItemFSName == "{path.name}"'], capture_output=True,
                               text=True, timeout=5).stdout.splitlines()
    except (OSError, subprocess.TimeoutExpired):
        found = []
    near = [home / folder / path.name for folder in ("", "Desktop", "Documents")]  # too new for Spotlight to know
    files = [file for file in {Path(f).resolve() for f in [*found, *near]} if ours(file)]
    return max(files, key=lambda file: file.stat().st_mtime).as_uri() if files else None


def _step(raw: str, state: dict | None) -> tuple[str, str]:
    """One checked step. ValueError or KeyError when it is not something this may do."""
    kind, _, what = raw.strip().partition(" ")
    what = what.strip()
    longest, breaks = LONGEST, r"\n" if kind == "type" else r"(?!)"  # elsewhere a line break could press a button
    if kind == "type" and _in_editor(state):
        what, longest, breaks = "\n".join(what.splitlines()), LONGEST_CODE, r"[\n\t]"
    elif kind == "type":
        lines = [" ".join(line.split()) for line in what.splitlines()]
        what = "\n".join(lines) if (state or {}).get("app", "").lower() in WRITING else " ".join(filter(None, lines))
    if not re.sub(breaks, "", what).isprintable() or not what or len(what) > longest:
        raise ValueError(raw)
    if kind == "press":
        what = what.lower().replace(" ", "")
        what = what[:-1] + "=" if what.endswith("++") else what  # the menus say cmd++, the key is the one with =
        *flags, key = what.split("+")
        listed = any(set(what.split("+")) == set(keys.split("+")) for _, keys in (state or {"menus": []})["menus"])
        # Log out, lock, switch away, send mail or a form: never on a guess, only as the app's own listed shortcut.
        if len(strokes(what)) != 1 or not listed and (
                key == "return" and flags
                or "cmd" in flags and (key in ("q", "w", "space", "tab") or key == "d" and "shift" in flags)):
            raise ValueError(raw)
    elif kind == "settings":
        pane = next((pane for pane, names in SETTINGS.items() if what.lower().removesuffix(" settings") in names), None)
        if not pane:
            raise ValueError(raw)
        return "open", f"x-apple.systempreferences:{pane}"
    elif kind == "open" and (page := _own_page(what)):
        what = page
    elif kind == "open":
        what = re.sub(r"^mailto:[^@?]*\?", "mailto:?", what)  # a name is no address: the user fills that in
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
        if not text or _item(state, n)["role"] not in ("field", "area", "popup", "slider"):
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


def _unknown_site(request: str, state: dict | None) -> str:
    """Without this it looks for the site in whatever app is in front, and gives up."""
    if not (m := PLACE.match(request.lower().strip(" .?!"))):
        return ""
    name = m[1]
    if any(name in known for known in (*installed(), *SITES)) or name in describe(state).lower():
        return ""
    return (f'If "{name}" is a website and you do not know its address, do not look for it here. Use one step: '
            f'"open https://www.google.com/search?q={name}+login"')


def plan(request: str, here: Path, state: dict | None, chat: Callable[[str, str], str], before: str = "") -> Plan:
    """One round, with the app here in front. chat(system, user) -> reply. before: what happened in the rounds so far."""
    apps, front = installed(), here.stem
    email = front.lower() in EMAIL
    reply = chat(*_prompt(front, state, "\n".join(filter(None, [before, email and EMAIL_HINT, not email and COMPOSE.search(request) and COMPOSE_HINT,
                    _in_editor(state) and EDITOR_HINT, _unknown_site(request, state)])), request))
    try:
        text = re.search(r"\{.*\}", reply, re.S)[0]
        try:
            found = json.loads(text)
        except ValueError:  # after a long text Claude at times leaves out the ] of the steps
            found = json.loads(re.sub(r'(?<=[^\\]"), *(?="(?:again|risky|look)":)', "], ", text, count=1))
        name = str(found["app"])
        app = here if name and name.lower() in front.lower() else apps.get(name.lower())
        if found.get("look") or not app and any(not str(s).startswith(("open ", "say ")) for s in found["steps"]):
            return Plan(app, look=True)
        steps = tuple(_step(str(s), state) for s in found["steps"])
        if email and app == here and len(steps) > 1 and (
                steps[0] == ("press", "cmd+n") or steps[0][0] == "menu" and re.search(r" > New (Message|Email)", steps[0][1])):
            return Plan(app, steps[:1], again=True)  # then it sees the fields, and fills them by number
        return Plan(app, steps, bool(found.get("again")), not steps and not found.get("again"), bool(found.get("risky")))
    except (ValueError, KeyError, TypeError, IndexError):  # not JSON, or a step it may not take
        return Plan(here, look=True)


def _grave(item: dict, state: dict) -> bool:
    """Whether pressing it cannot be taken back, by its name. Rows and texts only when that is all they say."""
    name, role = item["name"].strip(), item["role"]
    if role in ("field", "area", "slider", "checkbox", "radio", "tab") or LOOKS.match(name):
        return False
    if AGREE.match(name):  # agree to what?
        return any(WARNING.search(f"{i['name']} {i['value']}") for i in state["items"]) or bool(FINAL.search(name))
    short = len(name.split()) <= (2 if role in ("row", "cell", "text") else 6)
    return bool(FINAL.search(name) if short else role not in ("row", "cell", "text") and FINAL.match(name))


def final(steps, state: dict | None, app: str) -> list[str]:
    """What in these steps cannot be taken back, in words to ask with."""
    state = state or {"menus": [], "items": []}
    asks = lambda i: any(WARNING.search(f"{t['name']} {t['value']}") for t in i)  # noqa: E731
    focus = next((i for i in state["items"] if i["focused"]), None)
    searching = False
    # Lines pasted into an editor's own terminal run there. None: it does not say where the keyboard is.
    terminal = "terminal" in focus["name"].lower() if focus and focus["name"] else None
    out = []
    for kind, what in steps:
        if kind == "type" and "\n" in what:
            if app.lower() in EDITORS:
                if terminal is not False:
                    out.append("Paste several lines")
                continue
            kind, what = "press", "return"  # that is how a new line is typed
        if kind in ("click", "double") and (name := _item(state, what)["name"]):
            terminal = "terminal" in name.lower()
        elif kind == "menu" and "terminal" in what.lower() or kind == "press" and "`" in what:
            terminal = True
        if kind in ("click", "double"):
            focus, searching = _item(state, what), False
            if _grave(focus, state):
                out.append(focus["name"])
        elif kind == "set":
            focus, searching = _item(state, what.partition(" ")[0]), False
        elif kind == "open":
            focus, searching = None, False
            if ACTING_LINK.search(what):
                out.append("Open " + what[:80])
        elif kind == "menu":
            name = what.split(" > ")[-1]
            if FINAL.search(name) and not LOOKS.match(name):
                out.append(name)
            focus, searching = None, bool(SEARCHES.search(name))
        elif kind == "press":
            keys = frozenset(what.split("+"))
            name = next((path.split(" > ")[-1] for path, listed in state["menus"]
                         if listed and frozenset(listed.split("+")) == keys), "")
            role = focus["role"] if focus else ""
            if what in ("return", "space", "ctrl+m", "ctrl+j"):
                search = searching or role == "field" and SEARCHES.search(focus["name"])
                if focus and _grave(focus, state):
                    out.append(focus["name"])
                elif what != "space" and not search and (
                        app.lower() in RETURN_ACTS or asks(state["items"]) or focus and MESSAGES.search(focus["name"])):
                    out.append("Press Return")
            elif what in ("delete", "forward_delete"):
                if role not in ("field", "area") and not searching:
                    out.append("Delete")
            elif keys & {"delete", "forward_delete"}:
                out.append(name or "Delete")
            else:
                if FINAL.search(name) and not LOOKS.match(name):
                    out.append(name)
                focus, searching = None, what in TO_SEARCH or bool(SEARCHES.search(name))
    return list(dict.fromkeys(out))


def doubt(now: Plan, state: dict | None, request: str) -> list[str]:
    """What to ask before these steps, if anything. The controls' own names count, the model's opinion, and for a step
    without a name the words of the request."""
    if drafts(now.steps):
        return []
    if names := final(now.steps, state, now.app.stem if now.app else ""):
        return names
    if all(kind in ("say", "open") for kind, _ in now.steps):
        return []
    listed = {frozenset(keys.split("+")) for _, keys in (state or {"menus": []})["menus"] if keys}
    unnamed = any(kind == "press" and frozenset(what.split("+")) not in listed
                  or kind in ("click", "double") and not _item(state, what)["name"] for kind, what in now.steps)
    return [request] if now.risky or unnamed and needs_yes(request) else []


def drafts(steps) -> bool:
    """It only leaves a draft for the user to send."""
    return bool(steps) and all(kind == "open" and what.startswith(DRAFTS) for kind, what in steps)


@dataclass
class Result:
    status: str  # done, cancelled, failed, or look: Freefall has to look at the app
    said: str = ""
    app: Path | None = None


def _listed(steps, state: dict) -> bool:
    """All of it is on the app's own menus, so it did something even when the window does not show it."""
    keys = {frozenset(k.split("+")) for _, k in state["menus"] if k}
    return all(kind == "menu" or kind == "press" and frozenset(what.split("+")) in keys for kind, what in steps)


def look_at(panel, cancelled=lambda: False) -> tuple[Path, dict | None]:
    """The app in front and its state."""
    here = panel.front()
    return here, (panel.read(here, cancelled=cancelled) or None) if here.stem else None


def work(request: str, here: Path, state: dict | None, panel, chat, think, cancelled, ask, learned) -> Result:
    """Rounds of steps until it is done. ask(question) -> yes or no, for what cannot be taken back."""
    front = here.stem
    log, did, rounds = [], [], []  # for the model, for the user, and (state, steps) of each round, to remember
    failed, question = False, bool(QUESTION.match(request))
    approved: set[str] = set()  # each thing is asked once; a yes to one is not a yes to another

    def done(said=""):
        # Numbers belong to one reading of the screen, so later rounds are only kept when they use none.
        if rounds and not question and not any(kind in ("click", "double", "set") for _, steps in rounds[1:] for kind, _ in steps):
            steps = [" ".join(step) for _, steps in rounds for step in steps]
            learned.keep(request, front, steps, rounds[0][0], asked=bool(approved))
        return Result("done", said or f"{front}: " + ", then ".join(did), here)

    for turn in range(ROUNDS):
        now = None
        if not did and (old := learned.recall(request, front, state)):
            try:
                now = Plan(here, tuple(_step(s, state) for s in old))
            except (ValueError, KeyError, IndexError):  # the app has changed since
                learned.forget(request, front)
        if not now:
            before = [f'Worked before: "{words}" -> {json.dumps(steps)}' for words, steps in learned.similar(request, front)]
            if log:
                before += ["Done so far: " + "; ".join(log), "If the request is fulfilled now, reply with one say step. "
                           "Do not repeat a step that is done. If it cannot be done, reply with one step: say Could not WHY"]
            now = plan(request, here, state, chat, "\n".join(before))
        print(f"Plan {turn + 1}: {now.app.stem if now.app else '?'} {list(now.steps)}{' again' * now.again}{' look' * now.look}",
              flush=True)
        if cancelled():
            break
        if now.app and now.app != here and (not now.steps or not all(kind in ("open", "say") for kind, _ in now.steps)):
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
        if not now.steps:  # "again", but it has this app's menus already
            if log and log[-1] == NO_STEPS:
                return Result("look", app=here)
            log.append(NO_STEPS)
            continue
        if now.steps[0][0] == "say" and did and not question and COULD_NOT.match(now.steps[0][1]):
            return Result("failed", now.steps[0][1], here)
        if now.steps[0][0] == "say":
            return done(now.steps[0][1] if question or not did else "")
        opens = next((n for n, (kind, what) in enumerate(now.steps if now.again else now.steps[:-1])
                      if kind == "open" and what.startswith("https://")), None)
        if opens is not None:  # the page has to open first; then it plans, and asks about, the rest from what is there
            now = replace(now, steps=now.steps[: opens + 1], again=True)
        if rounds and rounds[-1][1] == now.steps:  # it wants the same again, so it sees nothing left to do
            return done() if opens is None else Result("look", app=here)
        # A yes to "Reply ok and send it?" covers the Send button it needs, not a Delete button.
        said = {w.lower() for w in FINAL.findall(request)} if request in approved else set()
        why = [w for w in doubt(now, state, request) if w not in approved
               and not said & {f.lower() for f in FINAL.findall(w)} and not (w == "Press Return" and said)]
        if why:
            words = " and ".join(why)
            if not ask(f"{words[:1].upper()}{words[1:]}?"):
                return Result("cancelled")
            approved.update(why)
        picked = None  # the row a later step is about
        for step in now.steps:
            if cancelled():
                break
            if step[0] == "say":
                return done(step[1] if question else "")
            if picked and final([step], state, front):
                _picked(picked, panel.read(here, cancelled=cancelled))
                if cancelled():  # then nothing was read
                    break
            picked = _item(state, step[1]) if step[0] == "click" and _item(state, step[1])["role"] in ("row", "cell") else picked
            words = shown(step, state)
            think(words)
            try:
                _take(step, here, state, panel, cancelled)
            except Gone:
                if failed:
                    raise
                failed = True
                log.append(f"{words} did not work; try another way")
                break
            did.append(words)
            log.append(" ".join(step) if step[0] in ("press", "type", "menu", "open") else f"{step[0]} {words}")
            time.sleep(SETTLE)
        if cancelled():
            break
        if log[-1].endswith("try another way"):
            state = panel.read(here, cancelled=cancelled) or None
            continue
        rounds.append((state, now.steps))
        if drafts(now.steps):
            return Result("done", "Draft ready, add who it is for. Nothing is sent", here)
        if now.steps[-1][0] == "open":
            if opens is None:
                return done()
            think("Waiting for the page")
            end, before = time.monotonic() + PAGE, here
            waits = lambda: panel.front() == before and before.stem.lower() not in BROWSERS  # noqa: E731, B023
            while not cancelled() and ((t := time.monotonic()) < end or t < end + 2 * PAGE and waits()):
                time.sleep(0.05)
            if waits():  # or it would type the rest into the app from before
                return Result("cancelled") if cancelled() else Result("failed", "The page did not open", here)
            here, state = look_at(panel, cancelled)
            front = here.stem
            continue
        after = panel.read(here, cancelled=cancelled) or None
        same = bool(state and after) and (state["title"], state["items"]) == (after["title"], after["items"])
        # Not every app lists its page of text (Word does not), and trying again would type it twice.
        typed = any(kind == "type" for kind, _ in now.steps)
        if not now.again and (typed or not same or approved or not state["items"] or _listed(now.steps, state)):
            return done()
        if same and not typed:
            log.append("nothing on screen changed, so that may not have worked; try another way")
        state = after
    if cancelled() or not did:
        learned.forget(request, front)
        return Result("cancelled")
    return Result("done", f"{front}: " + ", then ".join(did), here)


def _picked(row: dict, state: dict) -> None:
    """Nothing is deleted or sent when the row it is about did not get selected."""
    rows = [i for i in state.get("items", []) if i["role"] == row["role"] and i["on"]]
    if rows and not any(i["name"] == row["name"] for i in rows):
        raise RuntimeError(f"I could not select “{row['name'][:40]}”, so I stopped")


def _take(step, app: Path, state: dict | None, panel, cancelled) -> None:
    """Do one step. The panel does nothing until the app is in front with a window, and raises when it is not."""
    kind, what = step
    if kind == "open":
        open_it(what)
    elif kind == "press":
        panel.act(app, strokes=strokes(what), cancelled=cancelled)
    elif kind == "type" and app.stem.lower() in EDITORS:
        panel.act(app, text=what, cancelled=cancelled, paste=True)
    elif kind == "type":
        for n, line in enumerate(what.split("\n")):
            if cancelled():
                return
            if n:
                panel.act(app, strokes=strokes("return"), cancelled=cancelled)
            if line:
                panel.act(app, text=line, cancelled=cancelled)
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
        if _item(state, n)["role"] != "popup":
            return panel.set_text(app, int(n), text, cancelled=cancelled)
        panel.click(app, int(n), cancelled=cancelled)
        time.sleep(SETTLE)
        choices = {i["name"].lower(): i["n"] for i in panel.read(app, cancelled=cancelled).get("items", [])
                   if i["role"] == "menuitem"}
        near = next((c for c in choices if text.lower() in c), None) or (get_close_matches(text.lower(), choices, 1) or [None])[0]
        if near is None:
            panel.act(app, strokes=strokes("escape"), cancelled=cancelled)
            raise Gone(f"There is no choice “{text}”")
        panel.click(app, choices[near], cancelled=cancelled)
