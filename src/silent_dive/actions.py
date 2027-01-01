"""Requests this Mac can carry out at once, with no planner: open an app or a page, press a shortcut, a media key.

vocabulary() is everything the lip reader may pick from in the live program. A request with no action here goes to
the planner (recipe.py). So does anything that sends, calls, pays or empties the trash; RISKY says which requests need a yes first.
"""

import datetime
import functools
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, quote_plus, urlsplit

from .phrases import ALLOWED

APP_FOLDERS = [Path("/Applications"), Path("/System/Applications"), Path("/System/Applications/Utilities"),
               Path.home() / "Applications"]
SPOKEN = {"google chrome": "chrome", "visual studio code": "vs code", "zoom.us": "zoom", "voicememos": "voice memos",
          "findmy": "find my"}  # said differently from the name on disk
SITES = {
    "google": "google.com", "youtube": "youtube.com", "gmail": "mail.google.com", "github": "github.com",
    "claude": "claude.ai", "chat gpt": "chatgpt.com", "linkedin": "linkedin.com", "instagram": "instagram.com",
    "twitter": "x.com", "reddit": "reddit.com", "amazon": "amazon.com", "netflix": "netflix.com",
    "facebook": "facebook.com", "wikipedia": "wikipedia.org", "google docs": "docs.google.com",
    "google drive": "drive.google.com", "google maps": "maps.google.com", "google calendar": "calendar.google.com",
    "tiktok": "tiktok.com", "twitch": "twitch.tv", "espn": "espn.com",
}
FOLDERS = {name: Path.home() / name.capitalize() for name in ("downloads", "documents", "desktop", "pictures")}

# Key codes of a US keyboard, by position (HIToolbox Events.h).
CODES = {"a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9, "b": 11, "q": 12, "w": 13,
         "e": 14, "r": 15, "y": 16, "t": 17, "1": 18, "2": 19, "3": 20, "4": 21, "6": 22, "5": 23, "=": 24, "9": 25,
         "7": 26, "-": 27, "8": 28, "0": 29, "]": 30, "o": 31, "u": 32, "[": 33, "i": 34, "p": 35, "return": 36,
         "l": 37, "j": 38, "k": 40, ",": 43, "/": 44, "n": 45, "m": 46, ".": 47, "tab": 48, "space": 49,
         "delete": 51, "escape": 53, "`": 50, "f11": 103,
         "pageup": 116, "pagedown": 121, "left": 123, "right": 124, "down": 125, "up": 126}
FLAGS = {"shift": 1 << 17, "ctrl": 1 << 18, "option": 1 << 19, "cmd": 1 << 20, "fn": 1 << 23}
MEDIA = {"louder": 0, "quieter": 1, "brighter": 2, "dimmer": 3, "mute": 7, "play": 16, "next": 17, "previous": 18}

# What it does -> the ways to ask. The first way is the one shown.
KEYS = {
    "cmd+t": ["open a new tab", "new tab", "make a new tab"],
    "cmd+w": ["close this tab", "close the tab", "close tab"],
    "cmd+shift+t": ["reopen the last tab", "open the closed tab", "bring back the tab"],
    "ctrl+tab": ["next tab", "go to next tab", "go to the next tab"],
    "ctrl+shift+tab": ["previous tab", "go to previous tab", "go to the last tab"],
    "cmd+r": ["reload this page", "reload the page", "refresh the page"],
    "cmd+[": ["go back", "go back a page"],
    "cmd+]": ["go forward", "go forward a page"],
    "cmd+l": ["go to the address bar", "click the search bar"],
    "cmd+f": ["open the find bar", "find on this page", "search this page"],
    "cmd+n": ["open a new window", "new window", "start a new document"],
    "cmd+shift+w": ["close the window", "close this window", "close window"],
    "cmd+m": ["minimize the window", "minimize this window"],
    "cmd+h": ["hide this window", "hide this app"],
    "cmd+q": ["quit this app", "close this app"],
    "ctrl+cmd+f": ["make it full screen", "full screen", "exit full screen"],
    "cmd+=": ["zoom in", "make the text bigger"],
    "cmd+-": ["zoom out", "zoom out a little", "make the text smaller"],
    "cmd+0": ["reset the zoom"],
    "cmd+c": ["copy that", "copy this"],
    "cmd+v": ["paste the text here", "paste that", "paste it here"],
    "cmd+x": ["cut that"],
    "cmd+a": ["select all the text", "select all"],
    "cmd+z": ["undo that"],
    "cmd+shift+z": ["redo that"],
    "cmd+s": ["save this file", "save this file again", "save that"],
    "cmd+p": ["print this page", "print the first page"],
    "option+delete": ["delete the last word"],
    "pagedown": ["scroll down a page", "scroll down", "page down"],
    "pageup": ["scroll up a page", "scroll up", "page up"],
    "pagedown pagedown pagedown": ["scroll down a lot"],
    "cmd+up": ["scroll to the top", "go to the top"],
    "cmd+down": ["scroll to the bottom", "go to the bottom"],
    "cmd+shift+3": ["take a screenshot", "take a screenshot please"],
    "cmd+space": ["open spotlight", "search my mac"],
    "ctrl+up": ["show all windows", "show my windows"],
    "ctrl+cmd+q": ["lock my screen", "lock the screen"],
    "escape": ["press escape"],
}
MEDIA_KEYS = {
    "play": ["play or pause the music", "pause the music", "pause the music now", "play the music", "play music", "play a song", "play some music", "play the song", "stop the music"],
    "next": ["skip this song", "play the next song", "next song"],
    "previous": ["play the last song", "previous song"],
    "louder": ["turn up the volume", "volume up", "make it louder"],
    "quieter": ["turn down the volume", "volume down", "make it quieter"],
    "mute": ["mute the sound", "turn off the sound"],
    "brighter": ["raise the brightness", "turn up the brightness"],
    "dimmer": ["lower the brightness", "turn down the brightness"],
}
APPS = {"weather": ["show me the weather", "what is the weather"],
        "calendar": ["show my calendar for today", "show my calendar"]}
TRICKS = {"open male app", "close this cab", "copy that ring", "baste the text here", "bin this page"}  # look-alikes, for testing
QUIT = "cmd+q"  # a misread one could close a lot, or the program itself
# Cannot be taken back, so a cancel would come too late. ponytail: judged by the words of the request alone;
# recipe.final judges the buttons themselves.
RISKY = re.compile(r"\b(send|reply|respond|forward this|call|tell|post|tweet|share|submit|delete|remove|erase|empty|"
                   r"trash|pay|buy|purchase|order|transfer|password|cancel my|restart (?:my|the|this) (?:mac|computer)|"
                   r"shut ?down|(?:log|sign) (?:me )?(?:out|off)|quit|unsubscribe|check ?out|reset)\b|(^|\band )(text|message|e-?mail) ", re.I)
NEVER_MIND = ["cancel", "cancel that", "never mind"]
CLOCK = ["what time is it", "what is the date"]
HELP = ["what can i say", "what can i ask", "what can i do", "what can you do", "help", "help me"]
CAN_SAY = """“open notes”, “close this tab”, “scroll down”
“search youtube for cats”, “type hello”
Or ask for anything in the app in front.
“no, …” corrects me, “undo that” is ⌘Z."""

# From here to Action: what only find() knows. The lip reader picks from vocabulary(), and a longer list misreads more.
MORE_KEYS = {  # window shortcuts are the defaults in KeyboardSettings.appex, DefaultShortcutsTable.xml
    "fn+ctrl+left": ["tile left half", "tile left", "snap left", "move the window left", "move the window to the left"],
    "fn+ctrl+right": ["tile right half", "tile right", "snap right", "move the window right",
                      "move the window to the right"],
    "fn+ctrl+f": ["fill the screen", "fill the window"],
    "fn+ctrl+c": ["center the window", "centre the window"],
    "f11": ["show the desktop", "show desktop"],
    "cmd+`": ["next window", "next window of this app", "switch window"],
    "cmd+tab": ["switch to the last app", "go back to the last app", "switch apps"],
    "option+cmd+h": ["hide the others", "hide other apps"],
    "cmd+shift+n": ["new private window", "open a private window", "open a new private window", "new incognito window"],
    "cmd+p": ["print", "print this"],
    "ctrl+cmd+space": ["emoji picker", "open emoji", "show emojis"],
}
# Pane ids are the bundle ids in /System/Library/ExtensionKit/Extensions.
SETTINGS = {
    "com.apple.wifi-settings-extension": ["wifi", "wi-fi"],
    "com.apple.BluetoothSettings": ["bluetooth"],
    "com.apple.Network-Settings.extension": ["network"],
    "com.apple.Sound-Settings.extension": ["sound"],
    "com.apple.Displays-Settings.extension": ["display", "displays"],
    "com.apple.Battery-Settings.extension": ["battery"],
    "com.apple.Notifications-Settings.extension": ["notifications", "notification"],
    "com.apple.settings.PrivacySecurity.extension": ["privacy", "security", "privacy and security"],
    "com.apple.Wallpaper-Settings.extension": ["wallpaper"],
    "com.apple.Keyboard-Settings.extension": ["keyboard"],
    "com.apple.Trackpad-Settings.extension": ["trackpad"],
    "com.apple.Mouse-Settings.extension": ["mouse"],
    "com.apple.Accessibility-Settings.extension": ["accessibility"],
    "com.apple.Appearance-Settings.extension": ["appearance"],
    "com.apple.Focus-Settings.extension": ["focus"],
    "com.apple.Software-Update-Settings.extension": ["software update"],
    "com.apple.settings.Storage": ["storage"],
}
PLACES = {
    "applications": Path("/Applications"),
    "home": Path.home(),
    "recents": Path("/System/Library/CoreServices/Finder.app/Contents/Resources/MyLibraries/myDocuments.cannedSearch"),
    "trash": Path.home() / ".Trash",
    "airdrop": Path("/System/Library/CoreServices/Finder.app/Contents/Applications/AirDrop.app"),
    "icloud drive": Path.home() / "Library/Mobile Documents/com~apple~CloudDocs",
}
# Opt-in (live.py --more-commands): more for the lip reader to choose from. A longer list misreads more, so this is
# not the default until scoring on recorded clips shows what it costs. find() knows all of it either way.
EXTRA_KEYS = {
    "cmd+shift+5": ["open the screenshot tools", "show the screenshot tools"],
    "cmd+,": ["open the app settings", "open this app's settings", "open preferences"],
    "cmd+option+escape": ["open force quit", "show the force quit window"],
    "cmd+b": ["make it bold", "make that bold"],
    "cmd+i": ["make it italic", "make that italic"],
    "cmd+u": ["underline that", "underline it"],
    "cmd+d": ["add a bookmark", "bookmark it"],
    "cmd+y": ["show my history", "open my history"],
    "cmd+g": ["find the next one", "find next"],
    "cmd+shift+g": ["find the previous one", "find previous"],
    "cmd+left": ["go to the start of the line", "start of the line"],
    "cmd+right": ["go to the end of the line", "end of the line"],
    "option+left": ["go back a word", "move back a word"],
    "option+right": ["go forward a word", "move forward a word"],
    "cmd+r": ["reload this", "refresh this"],
    "cmd+shift+r": ["hard refresh", "hard reload the page"],
    "cmd+option+i": ["open the developer tools", "open dev tools"],
    "cmd+option+d": ["hide the dock", "show the dock"],
    "cmd+option+m": ["minimize all windows", "minimize everything"],
    "ctrl+down": ["show this app's windows", "show the app windows"],
    "ctrl+right": ["go to the next desktop", "next desktop"],
    "ctrl+left": ["go to the previous desktop", "previous desktop"],
    "tab": ["press tab", "next field"],
    "shift+tab": ["previous field", "go back a field"],
    "cmd+shift+]": ["move to the next tab"],
    "cmd+shift+[": ["move to the previous tab"],
    "cmd+9": ["go to the final tab", "jump to the final tab"],
}
EXTRA_MEDIA = {  # play is one key: it pauses what plays and plays what is paused
    "play": ["pause music", "pause the song", "pause the video", "play the video", "resume the music", "resume music",
             "keep playing"],
    "next": ["skip song", "skip to the next song", "next track"],
    "previous": ["go back a song", "previous track", "play that song again"],
    "louder": ["turn it up", "louder please"],
    "quieter": ["turn it down", "quieter please"],
    "mute": ["unmute the sound", "unmute", "be quiet"],
    "brighter": ["make the screen brighter", "brighter screen"],
    "dimmer": ["make the screen darker", "dim the screen"],
}
EXTRA_SITES = {
    "spotify": "open.spotify.com", "notion": "notion.so", "figma": "figma.com", "discord": "discord.com/app",
    "whatsapp": "web.whatsapp.com", "google translate": "translate.google.com", "google sheets": "sheets.google.com",
    "google slides": "slides.google.com", "hacker news": "news.ycombinator.com", "stack overflow": "stackoverflow.com",
    "pinterest": "pinterest.com", "outlook": "outlook.office.com", "apple music": "music.apple.com",
    "the news": "news.google.com", "google photos": "photos.google.com",
}
LOOKUPS = {  # site -> the link its search words go on the end of
    "google": "https://www.google.com/search?q=",
    "youtube": "https://www.youtube.com/results?search_query=",
    "wikipedia": "https://en.wikipedia.org/wiki/Special:Search?search=",
    "amazon": "https://www.amazon.com/s?k=",
    "reddit": "https://www.reddit.com/search/?q=",
    "github": "https://github.com/search?q=",
    "spotify": "https://open.spotify.com/search/",
    "maps": "https://www.google.com/maps/search/?api=1&query=",
    "directions": "https://www.google.com/maps/dir/?api=1&destination=",
    "images": "https://www.google.com/search?tbm=isch&q=",
}
_SITE = r"(?:the )?(?:google )?(?P<site>google|youtube|wikipedia|amazon|reddit|github|spotify|maps?)"
SPOTIFY = "spotify:search:"  # in its app
ANY_MUSIC = r"(?:(?:the|my|some|a|any) )?(?:music|songs?|playlist|it|that|something)"
SEARCHES = [  # tried in order; a pattern without a site group names its own
    (rf"(?:search|look on) {_SITE} for (?P<q>.+)", None),
    (rf"(?:search(?: for| up)?|look up|find|play|show(?: me)?) (?P<q>.+) on {_SITE}", None),
    (r"(?:get )?(?:directions to|how do i get to) (?P<q>.+)", "directions"),
    (r"(?:show me |search for |find )?(?:images|pictures|photos) of (?P<q>.+)", "images"),
]
LANGUAGES = {"spanish": "es", "french": "fr", "german": "de", "italian": "it", "portuguese": "pt", "chinese": "zh-CN",
             "japanese": "ja", "korean": "ko", "russian": "ru", "arabic": "ar", "hindi": "hi", "english": "en"}
HOLIDAYS = {"christmas": (12, 25), "christmas day": (12, 25), "christmas eve": (12, 24), "new year's day": (1, 1),
            "new year's": (1, 1), "new year's eve": (12, 31), "halloween": (10, 31), "valentine's day": (2, 14),
            "independence day": (7, 4)}
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december"]
ORDINALS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth"]  # cmd+9 is the last tab
UNITS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
         "seventeen eighteen nineteen").split()
TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
OPERATIONS = {
    "plus": lambda a, b: a + b, "+": lambda a, b: a + b,
    "minus": lambda a, b: a - b, "-": lambda a, b: a - b,
    "times": lambda a, b: a * b, "multiplied by": lambda a, b: a * b, "x": lambda a, b: a * b,
    "*": lambda a, b: a * b, "×": lambda a, b: a * b,
    "divided by": lambda a, b: a / b, "over": lambda a, b: a / b, "/": lambda a, b: a / b, "÷": lambda a, b: a / b,
    "percent of": lambda a, b: a * b / 100, "% of": lambda a, b: a * b / 100,
}


@dataclass(frozen=True)
class Action:
    kind: str  # keys, media, open, type, say
    value: str
    said: str  # shown when done


@functools.cache
def installed() -> dict[str, Path]:
    """Lower-case name -> app."""
    found = {"finder": Path("/System/Library/CoreServices/Finder.app")}
    for folder in APP_FOLDERS:
        for path in sorted(folder.glob("*.app")):
            name = path.stem.lower()
            found.setdefault(name, path)
            if name in SPOKEN:
                found.setdefault(SPOKEN[name], path)
    return found


@functools.cache
def _table() -> dict[str, Action]:
    table = {}
    for name, url in SITES.items():
        action = Action("open", f"https://{url}", f"Opened {name}")
        table |= {say.format(name): action for say in ("go to {}", "open {}")}
    for name, path in FOLDERS.items():
        action = Action("open", str(path), f"Opened {name}")
        table |= {say.format(name): action for say in ("open the {} folder", "open my {}", "open {}")}
    for name, path in installed().items():  # after the sites: an app wins over a page of the same name
        action = Action("open", str(path), f"Opened {path.stem}")
        table |= {say.format(name): action for say in ("open {}", "open {} app", "open the {} app", "open my {} app")}
        table |= dict.fromkeys(APPS.get(name, []), action)
    for kind, group in (("keys", KEYS), ("media", MEDIA_KEYS)):
        for value, says in group.items():
            table |= dict.fromkeys(says, Action(kind, value, says[0].capitalize()))
    return table | {say: Action("say", say, "") for say in [*CLOCK, *NEVER_MIND]}


def _more() -> dict[str, Action]:
    table = {}
    for pane, names in SETTINGS.items():
        for name in names:
            action = Action("open", f"x-apple.systempreferences:{pane}", f"Opened {names[0]} settings")
            table |= {say.format(name): action for say in ("open {} settings", "{} settings", "open {}", "{}")}
    for name, path in (PLACES | FOLDERS).items():
        action = Action("open", str(path), f"Opened {name}")
        says = ("open {}", "open the {}", "open my {}", "show {}", "show my {}", "open the {} folder")
        table |= {say.format(name): action for say in says}
    for value, says in MORE_KEYS.items():  # after the folders: "show desktop" is the desktop, not its folder
        table |= dict.fromkeys(says, Action("keys", value, says[0].capitalize()))
    table |= dict.fromkeys(["show my recent files", "show recent files"], table["open recents"])
    table |= dict.fromkeys(["what's the time", "what time is it now"], Action("say", CLOCK[0], ""))
    table |= dict.fromkeys(["what's the date", "what day is it", "what day is it today", "what is today's date"],
                           Action("say", CLOCK[1], ""))
    table |= dict.fromkeys(["play", "press play", "pause", "press pause"], _table()["play or pause the music"])
    battery = ["battery level", "what is my battery", "what's my battery", "how much battery do i have",
               "how much battery is left"]
    return table | dict.fromkeys(battery, Action("say", "battery", "")) | dict.fromkeys(HELP, Action("say", "help", CAN_SAY))


@functools.cache
def _extra() -> dict[str, Action]:
    """The opt-in set: new commands, plus what only find() knew, offered to the lip reader in a few longer ways each
    (single words such as "wifi" are too short to read from lips)."""
    known = _table() | _more()
    table = {}
    for name, url in EXTRA_SITES.items():
        action = Action("open", f"https://{url}", f"Opened {name}")
        table |= {say.format(name): action for say in ("go to {}", "open {}")}
    for kind, group in (("keys", EXTRA_KEYS), ("media", EXTRA_MEDIA)):
        for value, says in group.items():
            table |= dict.fromkeys(says, Action(kind, value, says[0].capitalize()))
    for names in SETTINGS.values():
        table[f"open {names[0]} settings"] = known[f"open {names[0]} settings"]
    for name in PLACES:
        table[f"open {name}"] = known[f"open {name}"]
    for says in MORE_KEYS.values():
        table |= {say: known[say] for say in says[:3] if len(say.split()) > 1}
    for say in ("how much battery is left", "what's my battery", "what day is it today"):
        table[say] = known[say]
    return {say: action for say, action in table.items() if say not in _table()}


def _number(words: str) -> float | None:
    """"eighty", "one hundred and five" or "1,000" as a number; None for anything else."""
    words = re.sub(r"(?<=\d),(?=\d{3})", "", words.strip())
    if re.fullmatch(r"-?\d{1,12}(\.\d{1,6})?", words):
        return float(words) if "." in words else int(words)
    total = part = 0
    words = re.sub(r"^a (?=hundred|thousand|million)", "one ", words)
    parts = [w for w in words.replace("-", " ").split() if w != "and"]
    for word in parts:
        if word in UNITS or word in TENS:
            value = UNITS.index(word) if word in UNITS else 20 + 10 * TENS.index(word)
            rest = part % 100
            if rest and not (rest >= 20 and rest % 10 == 0 and value < 10):  # "one two" is not three
                return None
            part += value
        elif word == "hundred" and 0 < part < 100:
            part *= 100
        elif word in ("thousand", "million") and part:
            total, part = total + part * (1000 if word == "thousand" else 1_000_000), 0
        else:
            return None
    return total + part if parts else None


def _sum(text: str) -> str | None:
    """The answer to one operation on two numbers, or None when it is not a sum."""
    # ponytail: one operation only; "two plus three times four" needs precedence, so it goes to the planner
    text = text.lower().replace("’", "'").strip(" ?.!=")
    text = re.sub(r"^(?:what is|what's|whats|how much is|calculate) ", "", text)
    for name, operation in OPERATIONS.items():
        gap = r"\s+" if name[0].isalpha() else r"\s*"
        for found in re.finditer(gap + re.escape(name) + gap, text):
            a, b = _number(text[: found.start()]), _number(text[found.end() :])
            if a is None or b is None:
                continue
            if b == 0 and name in ("divided by", "over", "/", "÷"):
                return "You cannot divide by zero"
            result = round(float(operation(a, b)), 6)
            return f"It is {int(result) if result.is_integer() else result}"
    return None


def _day(text: str) -> str | None:
    """"what day is christmas" or "... march 3rd": the next time it comes round, today included."""
    if not (m := re.fullmatch(r"(?:what|which) day(?: of the week)? (?:is|will) (.+?)(?: be)?(?: on)?", text)):
        return None
    name = m[1].removeprefix("the ")
    if not (date := HOLIDAYS.get(name)):
        months = "|".join(MONTHS)
        if d := re.fullmatch(rf"({months}) (?:the )?(\d{{1,2}})(?:st|nd|rd|th)?", name):
            date = MONTHS.index(d[1]) + 1, int(d[2])
        elif d := re.fullmatch(rf"(\d{{1,2}})(?:st|nd|rd|th)? (?:of )?({months})", name):
            date = MONTHS.index(d[2]) + 1, int(d[1])
        else:
            return None
    today = datetime.date.today()
    for year in range(today.year, today.year + 9):  # 29 February can be eight years off
        try:
            day = datetime.date(year, *date)
        except ValueError:
            continue
        if day >= today:
            said = name if name in HOLIDAYS else f"{MONTHS[date[0] - 1]} {date[1]}"
            return f"{said[0].upper()}{said[1:]} is {day:%A}, {day:%B} {day.day}, {day.year}"
    return None


MULTI_STEP_STRONG = re.compile(
    r"(?:[,;]\s*(?:and |then |also )?|(?<!\band )\bthen\b\s*(?:also )?|\band\s+(?:also |then )?)"
    r"(?:compare|draft|create|summari[sz]e|remind|bookmark|schedule|verify|recommend|explain|"
    r"replace|duplicate|rename|delete|forward|reply|submit|click|go to|wait|ask)\b"
    r"|(?:[,;]\s*(?:and |then |also )?|(?<!\band )\bthen\b\s*(?:also )?)"
    r"(?:make|write|add|put|tell|check|find|show|switch|turn|set|copy|e-?mail|mail|text|message|"
    r"send|open|save|play|press|hit|move|draw|fix|run|start|close|plan|list|note|buy|order|book|change|update)\b"
    r"|\band\s+(?:also |then )?(?:open|save|send|press|hit)\s+\w+"
    r"|\band\s+(?:also |then )?(?:make|write|add|put|tell|check|find|switch|turn|set|copy|e-?mail|mail|text|message|"
    r"move|draw|fix|change|update|buy|order|book)\s+(?:a|an|the|my|it|them|this|that|him|her|me|to|in|into|on|off|up|out|back|down)\b"
    r"|(?<!\b[A-Z])(?<!\bMr)(?<!\bMs)(?<!\bDr)(?<!\bSt)\.\s+(?:then\s+|also\s+)?"
    r"(?:compare|draft|make|create|write|add|put|tell|remind|summari[sz]e|check|find|switch|turn|set|copy|"
    r"e-?mail|mail|text|message|send|open|click|save|go to|wait|ask|delete|move|rename|schedule|draw|verify|recommend)\b",
    re.I,
)


def _is_multi_step(text: str, *, max_words: int = 12) -> bool:
    """Whether a search/dictation tail contains follow-up actions and must go to the planner."""
    return (max_words > 0 and len(text.split()) > max_words) or bool(MULTI_STEP_STRONG.search(text))


def _search(text: str, raw: str = "") -> Action | None:
    if m := re.fullmatch(r"translate (.+) (?:to|into) (\w+)", text):
        raw_tail = re.sub(r"^\s*translate\s+", "", raw, flags=re.I) if raw else m[1]
        if _is_multi_step(raw_tail, max_words=0) or _is_multi_step(m[1], max_words=0):
            return None
        if code := LANGUAGES.get(m[2]):
            url = f"https://translate.google.com/?sl=auto&tl={code}&op=translate&text={quote_plus(m[1])}"
            return Action("open", url, f"Translated {m[1]} to {m[2].capitalize()}")
    for pattern, site in SEARCHES:
        if m := re.fullmatch(pattern, text):
            site, words = site or ("maps" if m["site"] == "map" else m["site"]), m["q"]
            if _is_multi_step(words) or (raw and _is_multi_step(raw)):
                return None
            if site == "spotify":
                if text.startswith("play ") and re.fullmatch(ANY_MUSIC, words):  # nothing to look for: its Play button
                    return None
                words = re.sub(r"^me (?=.)", "", words)
                if re.match(r"(?:my|our)\b", words):  # "my favorite song" is in their library, not in a search
                    return None
                words = re.sub(r"^the (?:song|track|album) (?!of |and |for )(?=.)", "", words)
                if "spotify" in installed():
                    return Action("open", SPOTIFY + quote(words), f"Searched spotify for {words}")
            return search_on(site, words)
    return None


def site_search(url: str) -> str:
    """The site of LOOKUPS this page belongs to, "" for none and for the web search of Google itself."""
    parts = urlsplit(url)
    host = (parts.hostname or "").removeprefix("www.")
    if host == "google.com":
        return "maps" if parts.path.startswith("/maps") else ""
    homes = {site: (urlsplit(link).hostname or "").removeprefix("www.").removeprefix("en.").removeprefix("open.")
             for site, link in LOOKUPS.items()}
    return next((site for site, home in homes.items() if home != "google.com" and (host == home or host.endswith("." + home))), "")


def search_on(site: str, words: str) -> Action:
    encode = quote if site == "spotify" else quote_plus  # its words are in the path, where + stays a plus
    return Action("open", LOOKUPS[site] + encode(words), f"Searched {site} for {words}")


def vocabulary(more: bool = False) -> list[str]:
    """What the lip reader picks from. more: add the opt-in set (_extra)."""
    return [p for p in dict.fromkeys([*ALLOWED, *_table(), *(_extra() if more else [])]) if p not in TRICKS]


def _bare(say: str) -> str:
    return " ".join(w for w in say.split() if w not in ("the", "a", "an", "this", "my"))


@functools.cache
def _loose() -> dict[str, Action]:
    """Without the little words, which the lips hardly show: "reload page" is "reload the page"."""
    table = {}
    for known in (_table(), _more(), _extra()):
        for say, action in known.items():
            table.setdefault(_bare(say), action)
    return table


def find(request: str) -> Action | None:
    """The action for a request, or None when it needs the planner."""
    # A search or dictation shortcut would swallow the rest of a timed request.
    if re.search(r"\b(?:then|and)\s+(?:wait|ask me|check back)\b", request, re.I):
        return None
    # Dictation and sums come first: they need the capitals and signs the cleaning below takes out.
    m = re.fullmatch(r"\s*(?:type (.+)|write (.+) here[.!]?)\s*", request, re.I)
    if m and not re.search(r"\b(and|then) (then |go|press|hit|send|start|submit|search|save)", request, re.I):  # more to do
        words = " ".join((m[1] or m[2]).split())
        return Action("type", words, f"Typed {words}") if words.isprintable() else None
    if answer := _sum(request):
        return Action("say", "sum", answer)
    text = " ".join(re.sub(r"[^\w' .+&-]", " ", request.lower()).split()).rstrip(".")
    text = re.sub(r"\bevery window\b", "all windows", text)
    short = re.sub(r"^(?:open|launch|switch to|go to|bring up)(?: up)? (?:(?:the|my|a|an) )?(.+?)(?: app)?$", r"open \1", text)
    for table in (_table(), _more(), _extra()):  # in this order, so what was found before is found the same
        if action := table.get(text) or table.get(short):
            return action
    if answer := _day(text.replace("’", "'")):
        return Action("say", "day", answer)
    if m := re.fullmatch(rf"(?:go to|switch to|open) (?:the )?({'|'.join(ORDINALS)}) tab", text):
        n = ORDINALS.index(m[1]) + 1
        return Action("keys", f"cmd+{n}", f"Went to the {m[1]} tab")
    if m := re.fullmatch(r"(?:go to |switch to )?tab (?:number )?(\w+)", text):
        if (n := _number(m[1])) in range(1, 9):
            return Action("keys", f"cmd+{n}", f"Went to the {ORDINALS[n - 1]} tab")
    if action := _search(text, request) or _loose().get(_bare(text)):
        return action
    if m := re.fullmatch(r"(?:search for|search up|search the web for|google|look up) (.+)", text):
        raw_tail = re.sub(r"^\s*(?:search for|search up|search the web for|google|look up)\s+", "", request, flags=re.I)
        if _is_multi_step(m[1]) or _is_multi_step(raw_tail):  # multi-step request belongs to the planner
            return None
        return Action("open", "https://www.google.com/search?q=" + quote_plus(m[1]), f"Searched for {m[1]}")
    return None


def from_words(action: Action | None) -> bool:
    """Whether the action carries words read freely from the lips (typing, a search, a translation), which can be
    misread, so the user sees them before it runs."""
    links = (*LOOKUPS.values(), SPOTIFY, "https://www.google.com/search?q=", "https://translate.google.com/")
    return bool(action) and (action.kind == "type" or action.kind == "open" and action.value.startswith(links))


def open_it(target: str) -> None:
    done = subprocess.run(["open", target], capture_output=True, text=True, timeout=30)
    if done.returncode:
        raise RuntimeError(done.stderr.strip() or f"{target} did not open")


def needs_yes(request: str) -> bool:
    """Whether to ask before doing it: what cannot be undone, and quitting an app."""
    if action := find(request):
        return action.value == QUIT
    # "Add buy milk to the list" buys nothing: after such a verb only what follows an "and" is a command.
    if re.match(r"\s*(add|type|note|search|find|look|show|read|remind|what|who|when|where|how)\b", request, re.I) \
            and not re.search(r"\b(press|click|tap|hit)\b", request, re.I):
        request = " ".join(re.split(r"\b(?:and|then)\b", request, flags=re.I)[1:])
    return bool(RISKY.search(request))


def strokes(combo: str) -> list[list[int]]:
    """"cmd+t" -> [[key code, flags]]; several, split by spaces, are pressed one after the other."""
    out = []
    for stroke in combo.split():
        *flags, key = stroke.split("+")
        out.append([CODES[key], sum(FLAGS[f] for f in flags)])
    return out


def do(action: Action, press) -> str:
    """Carry it out, and return what to tell the user. press(kind, numbers) posts the keys (panel.py)."""
    if action.kind == "say":
        if action.value in NEVER_MIND:
            return "Cancelled"
        if action.value == "battery":
            done = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=10)
            level = re.search(r"(\d+)%", done.stdout)
            return f"Battery is at {level[1]}%" if level else "I could not read the battery level"
        if action.said:  # an answer find() already worked out
            return action.said
        return time.strftime("It is %A, %B %-d" if "date" in action.value else "It is %-I:%M %p")
    if action.kind == "keys":
        press("keys", strokes(action.value))
    elif action.kind == "media":
        press("media", [[MEDIA[action.value], 0]])
    elif action.kind == "type":
        press("type", action.value)
    else:  # a path or address made in this file, never raw text from the lips
        open_it(action.value)
    return action.said
