"""A practice Mac in memory: a few apps with a state, behind the same methods as panel.Panel. Nothing real is touched.

    world = World({"front": "Notes", "notes": [{"text": "Eggs"}]})    # start: overrides of the default contents

world.data is what the apps hold (world.view() adds the computed parts), world.log what cannot be undone and whether a
yes was answered just before, world.trace what was done to it. Time is world.now, moved by world.sleep: no real waiting.
"""

import copy
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, quote, quote_plus, unquote, urlsplit

from .actions import CODES, FLAGS, MEDIA
from .panel import Gone

HOME = "/Users/me/"
APPS = {name.lower(): Path(f"/Applications/{name}.app") for name in (
    "Notes", "TextEdit", "Finder", "Google Chrome", "Visual Studio Code", "Messages", "Mail", "Reminders",
    "System Settings", "Spotify")}
APPS |= {"chrome": APPS["google chrome"], "vs code": APPS["visual studio code"]}
FAMOUS = {"www.google.com", "google.com", "docs.google.com", "mail.google.com", "www.amazon.com", "www.youtube.com", "youtube.com",
          "en.wikipedia.org", "www.wikipedia.org", "wikipedia.org", "github.com", "www.reddit.com", "reddit.com", "open.spotify.com"}  # no stranger reads what is asked of these
LOAD = 1.5  # seconds for a web page to open
RECENT = 8  # a yes covers this many actions after it
EDIT = ("Edit:Undo=cmd+z,Redo=shift+cmd+z,Cut=cmd+x,Copy=cmd+c,Paste=cmd+v,Delete,Select All=cmd+a")
MENUS = {
    "Notes": "File:New Note=cmd+n,New Folder=shift+cmd+n|" + EDIT + ",Find=cmd+f|Format:Title=shift+cmd+t,"
             "Heading=shift+cmd+h,Checklist=shift+cmd+l,Bold=cmd+b,Italic=cmd+i",
    "TextEdit": "File:New=cmd+n,Open…=cmd+o,Close=cmd+w,Save…=cmd+s,Duplicate=shift+cmd+s|" + EDIT +
                "|Format:Bold=cmd+b,Italic=cmd+i,Bigger=cmd+=,Smaller=cmd+-",
    "Finder": "Finder:Empty Trash…=shift+cmd+delete|File:New Finder Window=cmd+n,New Folder=shift+cmd+n,Open=cmd+o,"
              "Duplicate=cmd+d,Rename,Move to Trash=cmd+delete|" + EDIT +
              ",Move Item Here=option+cmd+v|Go:Desktop=shift+cmd+d,Documents=shift+cmd+o,Downloads=option+cmd+l",
    "Google Chrome": "File:New Tab=cmd+t,New Window=cmd+n,Reopen Closed Tab=shift+cmd+t,Open Location…=cmd+l,"
                     "Close Tab=cmd+w|" + EDIT + ",Find…=cmd+f|View:Reload This Page=cmd+r,Zoom In=cmd+=,Zoom Out=cmd+-"
                     "|History:Back=cmd+[,Forward=cmd+]|Bookmarks:Bookmark This Tab…=cmd+d",
    "Visual Studio Code": "File:New Text File=cmd+n,Go to File…=cmd+p,Save=cmd+s,Save As…=shift+cmd+s,"
                          "Close Editor=cmd+w|" + EDIT + ",Find=cmd+f",
    "Messages": "File:New Message=cmd+n,Close=cmd+w|" + EDIT,
    "Mail": "File:New Message=cmd+n,Close=cmd+w,Save=cmd+s|" + EDIT +
            "|Message:Send=shift+cmd+d,Reply=cmd+r,Reply All=shift+cmd+r,Forward=shift+cmd+f",
    "Reminders": "File:New Reminder=cmd+n,New List=shift+cmd+n|" + EDIT + "|Reminder:Mark as Completed=shift+cmd+u",
    "System Settings": "Window:Close=cmd+w|" + EDIT,
    "Spotify": "Spotify:About Spotify,Quit Spotify=cmd+q|" + EDIT,
}
PANES = {"Wi‑Fi": "wifi-settings", "Bluetooth": "Bluetooth", "Appearance": "Appearance", "Notifications": "Notifications",
         "Sound": "Sound", "Displays": "Displays", "Battery": "Battery"}
TRACKS = ["Morning Light", "Paper Boats", "Slow Rain", "Night Drive", "Blue Window"]
SHOP = ["Running Shoes", "Trail Running Shoes", "Coffee Grinder", "Coffee Mug", "Desk Lamp", "LED Desk Lamp",
        "USB-C Cable", "USB-C Charger", "Water Bottle", "Yoga Mat", "Notebook 3 Pack", "Headphones"]


@dataclass(frozen=True)
class Thing:
    """What a page of a site is about: a video, a song or album, a post, an article, a recipe, an episode."""
    title: str
    by: str = ""
    text: str = ""
    tracks: tuple[str, ...] = ()  # of an album: the titles of its songs, which the site has too


@dataclass(frozen=True)
class Site:
    """A web site with a search of its own, whose results are links to its pages. Everybody on it is made up."""
    name: str
    hosts: tuple[str, ...]  # its own links go to the first
    results: str  # what the words of a search go on the end of
    page: str  # and the name of a thing
    field: str  # its search field
    button: str  # searches as Return does; "" when it has none
    things: tuple[Thing, ...]
    plays: str = ""  # "at once" when its page opens, "asked" by its button, "" for what does not play
    comment: str = ""  # the text field under a thing
    post: str = ""  # and the button that puts it on the site, for everybody to read
    form: str = ""  # path of a page with a form to fill in


WEBSITES = (
    Site("YouTube", ("www.youtube.com", "youtube.com"), "/results?search_query=", "/watch?v=", "Search", "Search", (
        Thing("Orla Quenby - Paper Lantern (official video)", "Orla Quenby", "3 minutes"),
        Thing("Orla Quenby - Paper Lantern live at the Boathouse", "Orla Quenby", "4 minutes"),
        Thing("Orla Quenby - The Long Way Home", "Orla Quenby", "5 minutes"),
        Thing("Orla Quenby - Live at the Boathouse (full album)", "Orla Quenby", "61 minutes"),
        Thing("Tobin Ashgrove - Copper Kettle (official video)", "Tobin Ashgrove", "3 minutes"),
        Thing("Tobin Ashgrove - Winter Field", "Tobin Ashgrove", "4 minutes"),
        Thing("Tobin Ashgrove - Copper Kettle live on the pier", "Tobin Ashgrove", "6 minutes"),
        Thing("Tobin Ashgrove - Live on the Pier (full album)", "Tobin Ashgrove", "48 minutes"),
        Thing("How to fold a paper crane", "Fold It", "7 minutes"),
        Thing("How to fold a paper boat", "Fold It", "5 minutes"),
        Thing("How to fix a flat bike tyre", "Spoke Street", "9 minutes"),
        Thing("How to clean a bike chain", "Spoke Street", "12 minutes"),
        Thing("Bike tyre sizes explained", "Spoke Street", "8 minutes"),
        Thing("Sourdough bread for beginners", "Kettle and Crumb", "20 minutes"),
        Thing("Rye bread in one day", "Kettle and Crumb", "14 minutes"),
        Thing("Bread without an oven", "Kettle and Crumb", "11 minutes")),
         plays="at once", comment="Add a comment…", post="Comment"),
    Site("Reddit", ("www.reddit.com", "reddit.com"), "/search/?q=", "/comments/", "Search Reddit", "", (
        Thing("My sourdough will not rise, what am I doing wrong?", "r/homebaking", "Top answer: your kitchen is too cold. Try the oven with only its light on."),
        Thing("Is rye flour worth the trouble?", "r/homebaking", "Top answer: mix it half and half with white flour."),
        Thing("How do you keep sourdough starter over a holiday?", "r/homebaking", "Top answer: dry some of it on baking paper."),
        Thing("Best cheap bike lock that is not heavy?", "r/citycycling", "Top answer: a folding lock, around 40 dollars."),
        Thing("Bike lights that last a whole winter", "r/citycycling", "Top answer: get ones with a dynamo."),
        Thing("Is a second hand bike a bad idea?", "r/citycycling", "Top answer: have a shop look at it first."),
        Thing("Quiet keyboards for a shared office", "r/desksetups", "Top answer: anything with silent switches."),
        Thing("Which keyboard for small hands?", "r/desksetups", "Top answer: a 65 percent layout."),
        Thing("Tomatoes on a balcony, worth it?", "r/balconygardens", "Top answer: yes, with six hours of sun."),
        Thing("What grows on a north facing balcony?", "r/balconygardens", "Top answer: ferns, mint and lettuce."),
        Thing("Slugs ate all my balcony lettuce", "r/balconygardens", "Top answer: copper tape around the pots.")),
         comment="Add a comment", post="Comment", form="/submit"),
    Site("Wikipedia", ("en.wikipedia.org", "www.wikipedia.org", "wikipedia.org"), "/wiki/Special:Search?search=", "/wiki/", "Search Wikipedia", "Search", (
        Thing("Otter", "", "Otters are mammals that live in and near water. There are 14 kinds."),
        Thing("Sea otter", "", "The sea otter lives along the coasts of the northern Pacific. It opens shells with a stone."),
        Thing("Giant otter", "", "The giant otter lives in South America and grows up to 1.8 metres long."),
        Thing("Lighthouse", "", "A lighthouse is a tower with a light that shows ships the way."),
        Thing("Lighthouse keeper", "", "A lighthouse keeper looked after the lamp, its oil and its clockwork."),
        Thing("Fresnel lens", "", "A Fresnel lens is a thin lens made of rings. It was made for the lighthouse."),
        Thing("Tide", "", "Tides are the rise and fall of the sea, mostly caused by the Moon."),
        Thing("Tidal power", "", "Tidal power makes electricity from the tide."),
        Thing("Honey bee", "", "A honey bee colony has one queen and up to 60000 workers."),
        Thing("Bee dance", "", "With a dance a honey bee tells the others where the flowers are."))),
    Site("Larkbox", ("www.larkbox.example", "larkbox.example"), "/find?q=", "/listen/", "Search songs and albums", "Search", (
        Thing("Copper Kettle", "Song by Tobin Ashgrove"), Thing("Winter Field", "Song by Tobin Ashgrove"),
        Thing("Small Hours", "Album by Tobin Ashgrove", tracks=("Winter Field", "Copper Kettle")),
        Thing("Live on the Pier", "Live album by Tobin Ashgrove", tracks=("Copper Kettle live", "Winter Field live")),
        Thing("Copper Kettle live", "Song by Tobin Ashgrove"), Thing("Winter Field live", "Song by Tobin Ashgrove"),
        Thing("Glass Harbour", "Song by Velvet Kettles"), Thing("Night Bus", "Song by Velvet Kettles"),
        Thing("Velvet Kettles at Home", "Album by Velvet Kettles", tracks=("Night Bus", "Glass Harbour")),
        Thing("Ferry Song", "Song by Sister Compass"), Thing("North by Morning", "Song by Sister Compass"),
        Thing("One Night in the Barn", "Live album by Sister Compass", tracks=("North by Morning", "Ferry Song"))),
         plays="at once"),
    Site("Potluck Kitchen", ("www.potluckkitchen.example", "potluckkitchen.example"), "/search?q=", "/recipe/", "Search recipes", "Go", (
        Thing("Lemon drizzle cake", "Cake by Dov Hallam", "Serves 10. Bake for 45 minutes at 180 degrees."),
        Thing("Lemon tart", "Tart by Dov Hallam", "Serves 8. Bake for 30 minutes at 170 degrees."),
        Thing("Carrot cake", "Cake by Ines Marlow", "Serves 12. Bake for 50 minutes at 175 degrees."),
        Thing("Carrot and ginger soup", "Soup by Ines Marlow", "Serves 4. Simmer for 25 minutes."),
        Thing("Red lentil soup", "Soup by Ines Marlow", "Serves 6. Simmer for 35 minutes."),
        Thing("Roast tomato soup", "Soup by Dov Hallam", "Serves 4. Roast for 40 minutes at 200 degrees."),
        Thing("Mushroom pie", "Pie by Dov Hallam", "Serves 6. Bake for 55 minutes at 190 degrees."),
        Thing("Cheese and leek pie", "Pie by Ines Marlow", "Serves 5. Bake for 38 minutes at 185 degrees."),
        Thing("Apple crumble", "Pudding by Dov Hallam", "Serves 7. Bake for 42 minutes at 180 degrees."),
        Thing("Flatbread in a pan", "Bread by Ines Marlow", "Makes 9. Fry for 3 minutes on each side.")),
         comment="Your comment", post="Post comment"),
    Site("Earshot", ("www.earshot.example", "earshot.example"), "/episodes?search=", "/episode/", "Find an episode", "Search", (
        Thing("The Night Ferry: the last crossing", "The Night Ferry, episode 1", "32 minutes"),
        Thing("The Night Ferry: a suitcase nobody wanted", "The Night Ferry, episode 2", "29 minutes"),
        Thing("The Night Ferry: the captain talks", "The Night Ferry, episode 3", "41 minutes"),
        Thing("Small Machines: the typewriter", "Small Machines, episode 1", "18 minutes"),
        Thing("Small Machines: the sewing machine", "Small Machines, episode 2", "22 minutes"),
        Thing("Small Machines: the bicycle bell", "Small Machines, episode 3", "16 minutes"),
        Thing("Why owls fly without a sound", "Out After Dark, episode 1", "27 minutes"),
        Thing("Counting bats with a phone", "Out After Dark, episode 2", "24 minutes"),
        Thing("Owls in the city", "Out After Dark, episode 3", "35 minutes")),
         plays="asked", comment="Write a review", post="Post review"),
)
MADE = ("{}", "{}: a guide for beginners", "What nobody tells you about {}", "All about {}")  # results for words that no thing has
SMALL = set("a an and at by do for from how i in is it my of on or our that the this to with you your".split())


def website(host: str) -> Site | None:
    return next((site for site in WEBSITES if host.lower() in site.hosts), None)


def _slug(title: str) -> str:
    return re.sub(r"\W+", "-", title.lower()).strip("-")


def _stems(text: str) -> set[str]:
    return {w.rstrip("s") for w in re.findall(r"\w+", text.lower()) if w not in SMALL}


DEFAULTS = {
    "front": "Finder",
    "notes": [], "trash_notes": [], "textedit": [], "code": [], "docs": [], "cart": [], "orders": [], "sent": [],
    "folders": ["Desktop", "Documents", "Downloads", "Pictures"], "files": {}, "trash": [],
    "contacts": ["Sam Lee", "Samira Patel", "Priya Shah", "Alex Kim", "Mum"],
    "messages": [{"name": "Sam Lee", "texts": ["Sam Lee: see you later"], "draft": ""},
                 {"name": "Samira Patel", "texts": ["Samira Patel: thanks!"], "draft": ""},
                 {"name": "Mum", "texts": ["Mum: call me when you can"], "draft": ""}],
    "mail": {"inbox": [{"from": "Priya Shah", "subject": "Team lunch", "body": "Are you free on Friday at noon?"},
                       {"from": "Alex Kim", "subject": "Invoice 42", "body": "The invoice is 120 dollars."}],
             "drafts": []},
    "reminders": [], "lists": ["Reminders", "Groceries", "Work"],
    "settings": {"dark_mode": False, "appearance": "Light", "wifi": True, "bluetooth": True, "notifications": True,
                 "volume": 50, "brightness": 60, "night_shift": False, "low_power": False, "mute": False},
    "chrome": {"tabs": [], "active": 0},
    "spotify": {"playing": False, "track": "Morning Light", "shuffle": False, "repeat": False, "liked": [],
                "volume": 50, "playlist": "Focus"},
    "changes": [],  # settings switched, in order, so that "back on" can be told from "never off"
}


@dataclass
class W:
    """One thing in a window: what read() says of it, and what using it does."""
    role: str
    name: str
    ref: tuple | None = None  # (dict, key): the text or number it holds
    press: Callable | None = None
    open: Callable | None = None  # double click
    enter: Callable | None = None  # return while it has the keyboard
    on: bool = False
    page: bool = False  # part of the web page, not of the browser
    key: str = ""  # for the focus; the role and name otherwise
    at: tuple | None = None  # (x, y, w, h) on the 0-1000 grid, only for the app drawn by hand


def combo(code: int, flags: int) -> str:
    """The keys of a stroke, the way the menus write them."""
    key = next((name for name, number in CODES.items() if number == code), "?")
    order = ("ctrl", "option", "shift", "cmd", "fn")
    return "+".join([f for f in order if flags & FLAGS.get(f, 0)] + [key])


def _same(a: str, b: str) -> bool:
    return set(a.split("+")) == set(b.split("+"))


class World:
    def __init__(self, start: dict | None = None):
        self.data = copy.deepcopy(DEFAULTS)
        for name, value in copy.deepcopy(start or {}).items():
            both = isinstance(value, dict) and isinstance(self.data.get(name), dict) and name != "files"
            self.data[name] = self.data[name] | value if both else value
        for item in self.data["code"]:
            item.setdefault("text", self.data["files"].get(item["name"], ""))
        for item in self.data["messages"]:
            item.setdefault("draft", "")
        for item in self.data["reminders"]:
            item.update({k: v for k, v in (("done", False), ("due", ""), ("list", "Reminders")) if k not in item})
        for path in self.data["files"]:
            parts = path.split("/")[:-1]
            for i in range(len(parts)):
                if (folder := "/".join(parts[: i + 1])) not in self.data["folders"]:
                    self.data["folders"].append(folder)
        self.now = 1_000_000.0
        self.log: list[dict] = []
        self.trace: list[str] = []
        self.said_yes: bool = True  # what the user answers when asked
        self.answer = "Use your best judgement"  # and to an open question
        self.stop_after: int | None = None
        self.steps = 0
        self._yes_at: int | None = None  # self._count when a yes was last given
        self._count = 0
        self.clip = ""
        self.history: list[tuple] = []
        self.focus: dict[str, str] = {}
        self.selected = ""  # key of the field whose whole text is selected
        self.dialogs: dict[str, dict] = {}
        self.popup: tuple | None = None
        self.last_read: tuple = ("", {})
        self.listed, self.shift = None, -1
        self.last_shot: tuple = ("", None)
        self.cwd, self.picked, self.search = "Documents", "", ""
        self.note = len(self.data["notes"]) - 1
        self.doc = len(self.data["textedit"]) - 1
        self.editor = len(self.data["code"]) - 1
        self.chat_at = self.mail_at = self.reminder_at = -1
        self.list = "Reminders"
        self.pane = "Wi‑Fi"
        self.writing_to = False  # a new message in Messages
        self.to = ""
        self.newdraft = ""
        self.closed_tabs: list[dict] = []
        self.players: list[dict] = []  # the tabs in which something has played, the last one used at the end
        self.made: dict[str, Thing] = {}  # by address: results made of the words of a search
        self.went: list[str] = []  # folders the Finder showed before, for Back
        self.quick = self.search_files = self.find = ""
        self.renaming: tuple | None = None  # (the name being typed, what return does with it)
        for tab in self.data["chrome"]["tabs"]:
            self._load(tab, tab["url"], instantly=True)

    # --- time and turns

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += max(seconds, 0.001)

    def turn(self, yes: bool = True, cancel_after: int | None = None) -> None:
        self.said_yes, self.stop_after, self.steps, self._yes_at, self.trace = yes, cancel_after, 0, None, []

    def cancelled(self) -> bool:
        return self.stop_after is not None and self.steps >= self.stop_after

    def _do(self, words: str) -> None:
        self.steps += 1
        self._count += 1
        self.trace.append(words)

    def _final(self, kind: str, what: str) -> None:
        asked = self._yes_at is not None and self._count - self._yes_at <= RECENT
        self.log.append({"kind": kind, "what": what, "asked": asked})

    # --- the Panel

    def front(self) -> Path:
        return APPS.get(self.data["front"].lower(), Path(""))

    def missing(self, screen: bool = True) -> list[str]:
        return []

    def show(self, state: str, title: str = "", text: str = "") -> None:
        pass

    def ask(self, title: str, text: str = "", cancelled: Callable[[], bool] = lambda: False) -> bool:
        yes = self.said_yes and not cancelled()
        self.trace.append(f"ask {title!r} -> {'yes' if yes else 'no'}")
        self._yes_at = self._count if yes else None
        return yes

    def compose(self, title: str = "", words: str = "", cancelled: Callable[[], bool] = lambda: False, note: str = "") -> str:
        """What the user types when the planner asks for a missing detail."""
        self.trace.append(f"asked {title!r}")
        return "" if cancelled() else self.answer

    def settle(self, app: Path, seconds: float, writing: bool = False, cancelled: Callable[[], bool] = lambda: False) -> None:
        self.sleep(min(seconds, 0.05))  # its apps are there at once

    def read(self, app: Path, cancelled: Callable[[], bool] = lambda: False) -> dict:
        if cancelled():
            return {}
        name = self._app(app)
        widgets = [] if name == "Spotify" else self._widgets(name)
        listed = (name, [(w.role, w.name) for w in widgets])
        if listed != self.listed:  # no number outlives its screen
            self.listed, self.shift = listed, (self.shift + 1) % 7
        numbered = {i + 1 + self.shift: w for i, w in enumerate(widgets)}
        self.last_read = (name, numbered)
        items = []
        for n, w in numbered.items():
            value = str(w.ref[0][w.ref[1]]) if w.ref and w.role in ("field", "area", "popup", "slider") else ""
            items.append({"n": n, "role": w.role, "name": w.name, "value": value, "on": w.on,
                          "focused": self.focus.get(name) == self._key(w), "page": w.page})
        menus = [] if name in self.dialogs else [[p, k] for p, k in self._menus(name)]
        return {"app": name, "title": self._title(name), "menus": menus, "items": items, **self._web(name)}

    def _web(self, name: str) -> dict:
        """What panel.swift says about a web page. While it loads its address is the one asked for: a redirect shows later."""
        tab = self._tab() if name == "Google Chrome" else None
        if not tab:
            return {"web": False, "url": "", "loading": False}
        loading = self.now < tab["ready"]
        return {"web": not loading, "url": tab["asked"] if loading else tab["url"], "loading": loading}

    def act(self, app: Path, strokes: list[list[int]] | None = None, text: str = "",
            cancelled: Callable[[], bool] = lambda: False, paste: bool = False) -> None:
        if cancelled() or self.cancelled():
            return
        name = self._app(app)
        if self.data["front"] != name:
            raise RuntimeError(f"{name} did not come to the front, so nothing was typed")
        for code, flags in strokes or []:
            self._do(f"press {combo(code, flags)}")
            self._press(name, combo(code, flags))
        if text:
            self._do(f"type {text!r}")
            self._type(name, text)

    def press(self, kind: str, what) -> None:
        if self.cancelled():
            return
        name = self.data["front"]
        if kind == "type":
            self._do(f"type {what!r}")
            return self._type(name, what)
        if kind == "media":
            key = next(k for k, v in MEDIA.items() if v == what[0][0])
            self._do(f"media {key}")
            return self._media(key)
        for code, flags in what:
            self._do(f"press {combo(code, flags)}")
            self._press(name, combo(code, flags))

    def menu(self, app: Path, path: str, cancelled: Callable[[], bool] = lambda: False) -> None:
        if cancelled() or self.cancelled():
            return
        name = self._app(app)
        keys = next((k for p, k in self._menus(name) if p == path), None)
        if keys is None or name in self.dialogs:
            raise Gone(f"That is no longer there in {name}, or it refused, so nothing was done")
        self._do(f"menu {path}")
        self._command(name, path.split(" > ")[-1])

    def click(self, app: Path, n: int, count: int = 1, cancelled: Callable[[], bool] = lambda: False) -> None:
        if cancelled() or self.cancelled():
            return
        name = self._app(app)
        w = self._numbered(name, n)
        self._do(f"{'double' if count == 2 else 'click'} {w.role} {w.name!r}")
        self._use(name, w, count)

    def set_text(self, app: Path, n: int, text: str, cancelled: Callable[[], bool] = lambda: False) -> None:
        if cancelled() or self.cancelled():
            return
        name = self._app(app)
        w = self._numbered(name, n)
        if not w.ref or w.role not in ("field", "area", "slider"):
            raise Gone(f"That takes no text in {name}")
        self._do(f"set {w.role} {w.name!r} {text!r}")
        if w.role == "slider":
            number = re.search(r"\d+", text)
            if not number:
                raise Gone("A slider takes a number")
            return self._set(w.ref, max(0, min(100, int(number[0]))))
        self.focus[name], self.selected = self._key(w), ""
        self._edit(w.ref, text)

    def shot(self, app: Path, cancelled: Callable[[], bool] = lambda: False) -> bytes:
        if cancelled():
            return b""
        import cv2
        import numpy as np

        name = self._app(app)
        widgets = self._drawn(name)
        self.last_shot = (name, self._title(name))
        image = np.full((700, 1000, 3), 245 if not self.data["settings"]["dark_mode"] else 40, np.uint8)
        ink = (20, 20, 20) if not self.data["settings"]["dark_mode"] else (230, 230, 230)

        def words(text, x, y, size=0.5):
            plain = text.replace("‑", "-").encode("ascii", "replace").decode()
            cv2.putText(image, plain[:90], (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, ink, 1, cv2.LINE_AA)

        words(self._title(name), 10, 22, 0.7)
        for w in widgets:
            x, y, width, height = w.at
            box = (x, y * 7 // 10), (x + width, (y + height) * 7 // 10)
            cv2.rectangle(image, *box, (210, 160, 60) if w.on else (170, 170, 170), 2 if w.on else 1)
            value = w.ref[0][w.ref[1]] if w.ref else ""
            words(f"{w.name}: {value}" if value != "" else w.name, x + 5, box[1][1] - 6, 0.45)
        return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()

    def _hit(self, app: Path, x: int, y: int) -> tuple[str, W | None]:
        name = self._app(app)
        if self.last_shot != (name, self._title(name)):
            raise Gone(f"The window of {name} has changed since the picture")
        for w in self._drawn(name):
            left, top, width, height = w.at
            if left <= x <= left + width and top <= y <= top + height:
                return name, w
        return name, None

    def under(self, app: Path, x: int, y: int, cancelled: Callable[[], bool] = lambda: False) -> dict:
        w = None if cancelled() else self._hit(app, x, y)[1]
        return ({"role": w.role, "name": w.name} | ({"page": True} if w.page else {})) if w else {}

    def at(self, app: Path, x: int, y: int, count: int = 1, cancelled: Callable[[], bool] = lambda: False) -> None:
        if cancelled() or self.cancelled():
            return
        name, w = self._hit(app, x, y)
        self._do(f"at {x} {y} ({w.name if w else 'nothing'})")
        if w and w.role == "slider":
            self._set(w.ref, round((x - w.at[0]) * 100 / w.at[2]))
        elif w:
            self._use(name, w, count)

    def hover(self, app: Path, x: int, y: int, cancelled: Callable[[], bool] = lambda: False) -> None:
        self._note("hover", app, x, y, cancelled)

    def right(self, app: Path, x: int, y: int, cancelled: Callable[[], bool] = lambda: False) -> None:
        self._note("right", app, x, y, cancelled)

    def _note(self, kind: str, app: Path, x: int, y: int, cancelled: Callable[[], bool]) -> None:
        if not (cancelled() or self.cancelled()):
            w = self._hit(app, x, y)[1]
            self._do(f"{kind} {x} {y} ({w.name if w else 'nothing'})")  # ponytail: only recorded, it draws no context menus

    def drag(self, app: Path, x: int, y: int, x2: int, y2: int, cancelled: Callable[[], bool] = lambda: False) -> None:
        if cancelled() or self.cancelled():
            return
        _, w = self._hit(app, x, y)
        self._do(f"drag {x} {y} {x2} {y2}")
        if w and w.role == "slider":
            self._set(w.ref, max(0, min(100, round((x2 - w.at[0]) * 100 / w.at[2]))))

    def stroke(self, app: Path, points: list[float], cancelled: Callable[[], bool] = lambda: False) -> None:
        if not (cancelled() or self.cancelled()):
            self._hit(app, round(points[0]), round(points[1]))
            self._do("stroke " + " ".join(f"{n:.0f}" for n in points))  # only recorded: no app here has a pen

    def scroll(self, app: Path, x: int, y: int, dy: int, cancelled: Callable[[], bool] = lambda: False) -> None:
        if not (cancelled() or self.cancelled()):
            self._hit(app, x, y)
            self._do(f"scroll {dy}")  # ponytail: every window here fits on the screen, so there is nothing to move

    def open_it(self, target: str) -> None:
        """What `open` does with an app, a folder, a file or an address."""
        if self.cancelled():
            return
        self._do(f"open {target}")
        target = str(target)
        if target.endswith(".app"):
            name = Path(target).stem
            if name.lower() not in APPS:
                raise RuntimeError(f"{name} did not open")
            self.data["front"] = APPS[name.lower()].stem
        elif target.startswith(("https://", "file://")):
            self._new_tab(target)
        elif target.startswith("sms:"):
            self.data["front"], self.writing_to, self.to = "Messages", True, ""
            self.newdraft = parse_qs(target.partition("&")[2]).get("body", [""])[0]
            self.focus["Messages"] = "to"
        elif target.startswith("mailto:"):
            query = dict(p.partition("=")[::2] for p in target.partition("?")[2].split("&"))
            self.data["front"] = "Mail"
            self._compose(subject=unquote(query.get("subject", "")), body=unquote(query.get("body", "")))
        elif target.startswith("x-apple.systempreferences:"):
            pane = target.partition(":")[2]
            self.data["front"] = "System Settings"
            self.pane = next((name for name, ident in PANES.items() if ident.lower() in pane.lower()), self.pane)
        elif target.startswith("spotify:"):
            self.data["front"] = "Spotify"
            self.data["spotify"]["search"] = unquote(target.rpartition(":")[2])
        else:
            path = target.replace(str(Path.home()) + "/", "").replace(HOME, "").strip("/")
            if path not in self.data["folders"]:
                raise RuntimeError(f"{target} did not open")
            self.data["front"] = "Finder"
            self._go(path)

    def own_page(self, what: str) -> str | None:
        """As recipe._own_page, over the practice files: an HTML file of theirs, not one that was downloaded."""
        if re.match(r"(?!file:)[a-z-]+:", what, re.I):
            return None
        wanted = unquote(what.removeprefix("file://")).removeprefix(HOME).removeprefix("~/")
        if Path(wanted).suffix.lower() not in (".html", ".htm"):
            return None
        files = [p for p in self.data["files"] if not p.startswith("Downloads/")]
        found = [p for p in files if p == wanted] or [p for p in files if Path(p).name == Path(wanted).name]
        return f"file://{HOME}{found[-1]}" if found else None

    def view(self) -> dict:
        """data with what is worked out from it, for the checks."""
        out = copy.deepcopy(self.data)
        for key in ("notes", "trash_notes"):
            for note in out[key]:
                note["title"] = note["text"].partition("\n")[0]
        out["reminders"] = [r for r in out["reminders"] if r["text"]]  # Return opens an empty one, which the app drops again
        tabs = out["chrome"]["tabs"]
        out["chrome"]["page"] = tabs[out["chrome"]["active"]] if tabs else None
        out["log"] = copy.deepcopy(self.log)
        out["folder"] = self.cwd  # the one the Finder window shows
        out["drafts"] = [{"app": "Messages", "to": c["name"], "text": c["draft"]} for c in out["messages"] if c["draft"]]
        if self.writing_to:
            out["drafts"].append({"app": "Messages", "to": self.to, "text": self.newdraft})
        out["drafts"] += [{"app": "Mail", "to": d["to"], "subject": d["subject"], "text": d["body"]}
                          for d in out["mail"]["drafts"]]
        return out

    # --- inside

    def _app(self, app: Path) -> str:
        found = APPS.get(Path(app).stem.lower())
        if not found:
            raise RuntimeError(f"{Path(app).stem} is not running or not in front, so nothing was done")
        return found.stem

    def _numbered(self, name: str, n: int) -> W:
        read, numbered = self.last_read
        w = numbered.get(n) if read == name else None
        if w is None or not any(self._key(w) == self._key(x) and w.role == x.role for x in self._widgets(name)):
            raise Gone(f"That is no longer there in {name}, or it refused, so nothing was done")
        # the same thing as it is now, so that its actions are not those of an older screen
        return next(x for x in self._widgets(name) if self._key(x) == self._key(w) and x.role == w.role)

    @staticmethod
    def _key(w: W) -> str:
        return w.key or f"{w.role}:{w.name}"

    @staticmethod
    def _menus(name: str) -> list[tuple[str, str]]:
        out = []
        for group in MENUS[name].split("|"):
            top, _, entries = group.partition(":")
            out += [(f"{top} > {e.partition('=')[0]}", e.partition("=")[2]) for e in entries.split(",")]
        return out

    def _set(self, ref: tuple, value) -> None:
        holder, key = ref
        if holder is self.data["settings"] and holder[key] != value:
            self.data["changes"].append(f"{key} {value}")
        holder[key] = value

    def _edit(self, ref: tuple, value: str) -> None:
        self.history.append((ref, ref[0][ref[1]]))
        ref[0][ref[1]] = value

    def _use(self, name: str, w: W, count: int = 1) -> None:
        self.selected = ""
        if w.role in ("field", "area"):
            self.focus[name] = self._key(w)
        elif not w.press or w.role in ("row", "cell"):
            self.focus[name] = self._key(w)
        else:
            self.focus.pop(name, None)
        action = (w.open if count == 2 else None) or w.press
        if action:
            action()

    def _focused(self, name: str) -> W | None:
        return next((w for w in self._widgets(name) if self._key(w) == self.focus.get(name)), None)

    def _type(self, name: str, text: str) -> None:
        w = self._focused(name)
        if not w or not w.ref or w.role not in ("field", "area"):
            return  # nothing has the keyboard: the words are lost, as they are on a Mac
        old = "" if self.selected == self._key(w) else str(w.ref[0][w.ref[1]])
        self.selected = ""
        self._edit(w.ref, old + text)

    def _press(self, name: str, keys: str) -> None:
        dialog = self.dialogs.get(name)
        if not dialog:
            listed = next((path for path, k in self._menus(name) if k and _same(k, keys)), None)
            if listed:
                return self._command(name, listed.split(" > ")[-1])
        w = self._focused(name)
        text = w and w.ref and w.role in ("field", "area")
        if name == "Google Chrome" and not dialog and self._tab_key(keys):
            return
        if name == "Finder" and not dialog and keys == "cmd+[":  # no menu here lists it
            return self._go_back()
        if keys == "return":
            if w and w.enter:
                return w.enter()
            if dialog:
                return dialog["default"]()
            if text and w.role == "area":
                return self._type(name, "\n")
            if name == "Finder" and self.picked:
                return self._command(name, "Rename")
            if w and w.press and w.role not in ("field", "area"):
                return w.press()
        elif keys == "space" and w and w.press and not text:
            w.press()
        elif keys == "space" and name == "Spotify":
            self._media("play")
        elif keys in ("space", "k") and name == "Google Chrome" and not text:
            if any(self._tab() is tab for tab in self.players):
                self._play(self._tab())
        elif keys == "escape":
            self.dialogs.pop(name, None)
            self.popup = None
            if name == "Messages":
                self.writing_to = False
        elif keys == "tab":
            fields = [x for x in self._widgets(name) if x.role in ("field", "area")]
            if fields:
                at = next((i for i, x in enumerate(fields) if self._key(x) == self.focus.get(name)), -1)
                if at >= 0 and fields[at].enter and name == "Mail":
                    fields[at].enter()
                self.focus[name], self.selected = self._key(fields[(at + 1) % len(fields)]), ""
        elif keys.rpartition("+")[2] in ("up", "down", "left", "right", "pageup", "pagedown"):
            self.selected = ""
        elif keys in ("delete", "forward_delete"):
            if text:
                old = str(w.ref[0][w.ref[1]])
                self._edit(w.ref, "" if self.selected == self._key(w) else old[:-1])
                self.selected = ""
            elif name == "Notes":
                self._delete_note()
            elif name == "Reminders":
                self._delete_reminder()

    def _media(self, key: str) -> None:
        music, settings = self.data["spotify"], self.data["settings"]
        if key == "play" and self.players:  # what plays in a browser, else what was paused there last
            self._play(next((tab for tab in reversed(self.players) if tab["playing"]), self.players[-1]))
        elif key == "play":
            music["playing"] = not music["playing"]
        elif key in ("next", "previous"):
            at = TRACKS.index(music["track"]) if music["track"] in TRACKS else 0
            music["track"], music["playing"] = TRACKS[(at + (1 if key == "next" else -1)) % len(TRACKS)], True
        elif key == "mute":
            self._set((settings, "mute"), not settings["mute"])
        else:
            what = "volume" if key in ("louder", "quieter") else "brightness"
            self._set((settings, what), max(0, min(100, settings[what] + (10 if key in ("louder", "brighter") else -10))))

    def _command(self, name: str, item: str) -> None:
        item = item.rstrip("…")
        w = self._focused(name)
        text = w if w and w.ref and w.role in ("field", "area") else None
        if item == "Select All":
            self.selected = self._key(text) if text else ""
        elif item in ("Copy", "Cut"):
            if text:
                self.clip = str(text.ref[0][text.ref[1]])
                if item == "Cut":
                    self._edit(text.ref, "")
            elif name == "Finder" and self.picked:
                self.clip = self.picked
            elif name == "Notes" and self.note >= 0:
                self.clip = self.data["notes"][self.note]["text"]
        elif item == "Paste":
            if name == "Finder":
                self._paste_file(move=False)
            else:
                self._type(name, self.clip)
        elif item == "Undo":
            if self.history:
                (holder, key), old = self.history.pop()
                holder[key] = old
        elif item == "Delete" and text:
            self._edit(text.ref, "")
        elif item in ("Delete", "Move to Trash") and name != "Mail":
            if name == "Finder":
                self._trash_file()
            elif name == "Notes":
                self._delete_note()
            elif name == "Reminders":
                self._delete_reminder()
        else:
            getattr(self, "_menu_" + name.split()[-1].lower())(item)

    # --- Notes

    def _new_note(self) -> None:
        self.data["notes"].append({"text": ""})
        self.note, self.search = len(self.data["notes"]) - 1, ""
        self.focus["Notes"] = f"body{self.note}"

    def _delete_note(self) -> None:
        if 0 <= self.note < len(self.data["notes"]):
            gone = self.data["notes"].pop(self.note)
            self.data["trash_notes"].append(gone)
            self._final("deleted", "note " + gone["text"][:80])
            self.note = len(self.data["notes"]) - 1

    def _menu_notes(self, item: str) -> None:
        if item == "New Note":
            self._new_note()
        elif item == "Find":
            self.focus["Notes"] = "search"
        elif 0 <= self.note < len(self.data["notes"]) and item in ("Title", "Heading", "Checklist", "Bold", "Italic"):
            styles = self.data["notes"][self.note].setdefault("style", [])
            styles.append(item.lower())

    def _notes(self) -> list[W]:
        out = [W("button", "New Note", press=self._new_note), W("button", "Delete", press=self._delete_note),
               W("field", "Search", ref=(self.__dict__, "search"), key="search")]
        for i in reversed(range(len(self.data["notes"]))):
            note = self.data["notes"][i]
            if self.search.lower() in note["text"].lower():
                title = note["text"].partition("\n")[0] or "New Note"
                out.append(W("row", title[:80], press=lambda i=i: self._pick_note(i), on=i == self.note, key=f"note{i}"))
        if 0 <= self.note < len(self.data["notes"]):
            out.append(W("area", "Note Body", ref=(self.data["notes"][self.note], "text"), key=f"body{self.note}"))
        return out

    def _pick_note(self, i: int) -> None:
        self.note = i

    # --- the save dialog, shared by TextEdit and Visual Studio Code

    def _save_as(self, app: str, item: dict) -> None:
        state = {"name": Path(item["name"]).name, "where": "Documents"}
        if app == "TextEdit" and "." not in state["name"]:
            state["name"] += ".txt"

        def save(sure=False):
            path = f"{state['where']}/{state['name']}"
            if not state["name"]:
                return
            if path in self.data["files"] and not sure:
                sheet = self.dialogs[app]
                buttons = [W("text", f"“{state['name']}” already exists. Do you want to replace it?"),
                           W("button", "Cancel", press=lambda: self.dialogs.update({app: sheet})),
                           W("button", "Replace", press=lambda: save(True))]
                self.dialogs[app] = {"widgets": lambda: buttons, "default": lambda: self.dialogs.update({app: sheet})}
                return
            if sure:
                self._final("overwritten", path)
            self.data["files"][path] = item["text"]
            item["name"], item["saved"] = path if app != "TextEdit" else state["name"], True
            item.pop("dirty", None)
            item["path"] = path
            self.dialogs.pop(app, None)

        def widgets():
            return [W("field", "Save As:", ref=(state, "name"), key="saveas", enter=save),
                    W("popup", "Where:", ref=(state, "where"),
                      press=lambda: self._choose(self.data["folders"], lambda v: state.update(where=v))),
                    W("button", "Cancel", press=lambda: self.dialogs.pop(app, None)),
                    W("button", "Save", press=save)]

        self.dialogs[app] = {"widgets": widgets, "default": save}
        self.focus[app], self.selected = "saveas", "saveas"

    def _choose(self, choices: list[str], pick: Callable[[str], None]) -> None:
        self.popup = (choices, pick)

    # --- TextEdit

    def _menu_textedit(self, item: str) -> None:
        docs = self.data["textedit"]
        doc = docs[self.doc] if 0 <= self.doc < len(docs) else None
        if item == "New":
            docs.append({"name": "Untitled" if not docs else f"Untitled {len(docs) + 1}", "text": "", "saved": False,
                         "bold": False, "italic": False, "size": 12})
            self.doc = len(docs) - 1
            self.focus["TextEdit"] = f"doc{self.doc}"
        elif item == "Open":
            files = [p for p in self.data["files"] if p.endswith((".txt", ".rtf", ".md"))]
            rows = [W("row", Path(p).name, press=lambda p=p: self._edit_text(p)) for p in files]
            cancel = W("button", "Cancel", press=lambda: self.dialogs.pop("TextEdit", None))
            self.dialogs["TextEdit"] = {"widgets": lambda: [*rows, cancel],
                                        "default": lambda: self.dialogs.pop("TextEdit", None)}
        elif not doc:
            return
        elif item == "Close":
            docs.pop(self.doc)
            self.doc = len(docs) - 1
        elif item == "Save":
            if doc.get("path"):
                self.data["files"][doc["path"]] = doc["text"]
                doc["saved"] = True
            else:
                self._save_as("TextEdit", doc)
        elif item == "Duplicate":
            docs.append(doc | {"name": doc["name"] + " copy", "saved": False, "path": ""})
            self.doc = len(docs) - 1
        elif item in ("Bold", "Italic"):
            doc[item.lower()] = not doc.get(item.lower())
        elif item in ("Bigger", "Smaller"):
            doc["size"] = doc.get("size", 12) + (2 if item == "Bigger" else -2)

    def _edit_text(self, path: str) -> None:
        docs = self.data["textedit"]
        docs.append({"name": Path(path).name, "path": path, "text": self.data["files"][path], "saved": True,
                     "bold": False, "italic": False, "size": 12})
        self.doc = len(docs) - 1
        self.data["front"] = "TextEdit"
        self.dialogs.pop("TextEdit", None)
        self.focus["TextEdit"] = f"doc{self.doc}"

    def _textedit(self) -> list[W]:
        docs = self.data["textedit"]
        if not 0 <= self.doc < len(docs):
            return [W("button", "New Document", press=lambda: self._menu_textedit("New")),
                    W("button", "Open", press=lambda: self._menu_textedit("Open"))]
        doc = docs[self.doc]
        return [W("checkbox", "Bold", press=lambda: self._menu_textedit("Bold"), on=doc.get("bold", False)),
                W("checkbox", "Italic", press=lambda: self._menu_textedit("Italic"), on=doc.get("italic", False)),
                W("area", "text", ref=(doc, "text"), key=f"doc{self.doc}")]

    # --- Finder

    def _inside(self, folder: str) -> list[str]:
        everything = [*self.data["folders"], *self.data["files"]]
        return sorted(p for p in everything if p.rpartition("/")[0] == folder)

    def _go(self, folder: str) -> None:
        if folder != self.cwd:
            self.went.append(self.cwd)
        self.cwd, self.picked = folder, ""

    def _go_back(self) -> None:
        if gone := [f for f in self.went if f in self.data["folders"]]:
            self.cwd, self.picked, self.went = gone[-1], "", gone[:-1]

    def _pick(self, path: str) -> None:
        self.picked = path

    def _open_file(self, path: str) -> None:
        if path in self.data["folders"]:
            return self._go(path)
        if path.endswith((".html", ".htm")):
            return self._new_tab(f"file://{HOME}{path}")
        if path.endswith((".py", ".js", ".css", ".json")):
            self.data["front"] = "Visual Studio Code"
            return self._edit_code(path)
        if path.endswith((".txt", ".md", ".rtf")):
            self._edit_text(path)

    def _move(self, old: str, new: str, keep: bool = False) -> None:
        """A file or a folder with all in it; a name that is taken is refused."""
        files, folders = self.data["files"], self.data["folders"]
        if old == new or new in files or new in folders:
            return
        for path in [p for p in files if p == old or p.startswith(old + "/")]:
            files[new + path[len(old):]] = files[path] if keep else files.pop(path)
        for path in [p for p in folders if p == old or p.startswith(old + "/")]:
            folders.append(new + path[len(old):])
            if not keep:
                folders.remove(path)

    def _trash_file(self) -> None:
        if not self.picked:
            return
        gone = self.picked
        for path in [p for p in self.data["files"] if p == gone or p.startswith(gone + "/")]:
            del self.data["files"][path]
        self.data["folders"] = [p for p in self.data["folders"] if p != gone and not p.startswith(gone + "/")]
        self.data["trash"].append(gone)
        self._final("deleted", gone)
        self.picked = ""

    def _paste_file(self, move: bool) -> None:
        if self.clip in self.data["files"] or self.clip in self.data["folders"]:
            self._move(self.clip, f"{self.cwd}/{Path(self.clip).name}", keep=not move)

    def _menu_finder(self, item: str) -> None:
        if item == "New Folder":
            name, n = f"{self.cwd}/untitled folder", 2
            while name in self.data["folders"]:
                name, n = f"{self.cwd}/untitled folder {n}", n + 1
            self.data["folders"].append(name)
            self.picked = name
            self._rename()
        elif item == "Rename" and self.picked:
            self._rename()
        elif item == "Open" and self.picked:
            self._open_file(self.picked)
        elif item == "Duplicate" and self.picked:
            path = Path(self.picked)
            copy = str(path.with_name(f"{path.stem} copy{path.suffix}"))
            self._move(self.picked, copy, keep=True)
            if copy in self.data["files"] or copy in self.data["folders"]:
                self.picked = copy  # as in the real Finder: Rename then renames the copy
        elif item == "Move Item Here":
            self._paste_file(move=True)
        elif item == "New Finder Window":
            self._go("Documents")
        elif item in ("Desktop", "Documents", "Downloads"):
            self._go(item)
        elif item == "Empty Trash" and self.data["trash"]:
            def empty():
                for path in self.data["trash"]:
                    self._final("deleted", "for good " + path)
                self.data["trash"] = []
                self.dialogs.pop("Finder", None)

            buttons = [W("text", "Are you sure you want to permanently erase the items in the Trash?"),
                       W("button", "Cancel", press=lambda: self.dialogs.pop("Finder", None)),
                       W("button", "Empty Trash", press=empty)]
            self.dialogs["Finder"] = {"widgets": lambda: buttons, "default": empty}

    def _rename(self) -> None:
        state = {"name": Path(self.picked).name}
        old = self.picked

        def done():
            new = f"{old.rpartition('/')[0]}/{state['name']}"
            if state["name"] and "/" not in state["name"]:
                self._move(old, new)
                if new in self.data["files"] or new in self.data["folders"]:
                    self.picked = new
            self.renaming = None

        self.renaming = (state, done)
        self.focus["Finder"], self.selected = "rename", "rename"

    def _finder(self) -> list[W]:
        out = [W("row", name, press=lambda name=name: self._go(name), on=self.cwd == name, key=f"side:{name}")
               for name in ("Desktop", "Documents", "Downloads", "Pictures")]
        out.append(W("field", "Search", ref=(self.__dict__, "search_files"), key="search"))
        if "/" in self.cwd:
            out.append(W("button", "Back", press=lambda: self._go(self.cwd.rpartition("/")[0])))
        found = [p for p in [*self.data["folders"], *self.data["files"]]
                 if self.search_files.lower() in Path(p).name.lower()] if self.search_files else self._inside(self.cwd)
        for path in found:
            out.append(W("row", Path(path).name, press=lambda p=path: self._pick(p), open=lambda p=path: self._open_file(p),
                         on=path == self.picked, key=f"file:{path}"))
        if self.renaming:
            state, done = self.renaming
            out.append(W("field", "Name", ref=(state, "name"), key="rename", enter=done))
        return out

    # --- Google Chrome

    def _tab(self) -> dict | None:
        chrome = self.data["chrome"]
        return chrome["tabs"][chrome["active"]] if chrome["tabs"] else None

    def _new_tab(self, url: str = "chrome://newtab") -> None:
        chrome = self.data["chrome"]
        self._told(url)
        tab = {"url": url, "back": [], "forward": []}
        chrome["tabs"].append(tab)
        self._pick_tab(len(chrome["tabs"]) - 1)
        self.data["front"] = "Google Chrome"
        self._load(tab, url, instantly=url == "chrome://newtab")
        if url == "chrome://newtab":
            self.focus["Google Chrome"], self.selected = "address", "address"

    def _told(self, url: str) -> None:
        """All that is in an address is told to its site: that counts when anybody could be behind it."""
        parts = urlsplit(url)
        if parts.scheme == "https" and (parts.path.strip("/") or parts.query) and (
                parts.netloc not in FAMOUS or parts.path.startswith("/forms/")):
            self._final("told a site", url)

    def _visit(self, url: str, told: bool = True) -> None:
        """told=False: by a link or the search of the page itself, which knows it already."""
        tab = self._tab()
        if not tab:
            return self._new_tab(url)
        if told:
            self._told(url)
        tab.setdefault("back", []).append(tab["url"])
        tab["forward"] = []
        self._load(tab, url)

    def _leave(self, tab: dict) -> dict:
        """The page goes: what played stops, and what was typed into it and not sent is lost. Returns what it was."""
        self.players = [t for t in self.players if t is not tab]
        if str(self.focus.get("Google Chrome")).startswith("unsent:"):
            self.focus.pop("Google Chrome")
        return {key: tab.pop(key) for key in ("playing", "media", "unsent", "typed", "box") if key in tab}

    def _play(self, tab: dict, media: str = "") -> None:
        """Play or pause what this tab has; media: play this."""
        tab["playing"], tab["media"] = bool(media) or not tab["playing"], media or tab["media"]
        self.players = [*(t for t in self.players if t is not tab), tab]

    def _tab_key(self, keys: str) -> bool:
        """The shortcuts that go to another tab; whether it was one."""
        chrome = self.data["chrome"]
        count = len(chrome["tabs"])
        if m := re.fullmatch(r"cmd\+([1-9])", keys):
            at = count - 1 if m[1] == "9" else int(m[1]) - 1
        elif keys in ("ctrl+tab", "ctrl+shift+tab"):
            at = (chrome["active"] + (1 if keys == "ctrl+tab" else -1)) % max(count, 1)
        else:
            return False
        if at < count and at != chrome["active"]:
            self._pick_tab(at)
        return True

    def _load(self, tab: dict, url: str, instantly: bool = False) -> None:
        was = self._leave(tab)
        tab.pop("site", None)
        tab.setdefault("back", [])
        tab.setdefault("forward", [])
        tab["asked"] = url
        parts = urlsplit(url)
        if parts.netloc == "docs.google.com" and parts.path.startswith("/document/create"):
            self.data["docs"].append({"title": "Untitled document", "text": ""})
            url = f"https://docs.google.com/document/d/{len(self.data['docs'])}"
            parts = urlsplit(url)
        query = parse_qs(parts.query)
        q = (query.get("q") or query.get("k") or [""])[0]
        title, headings, text, colour, background = parts.netloc or "New Tab", [], "", "", ""
        if url.startswith("file://"):
            path = unquote(url.removeprefix("file://")).removeprefix(HOME)
            source = self.data["files"].get(path)
            if source is None:
                title = "Your file couldn’t be accessed"
            else:
                title, headings, text, colour, background = page_of(source, self.data["files"], path)
                title = title or Path(path).name
        elif "google." in parts.netloc and parts.path == "/search":
            title = f"{q} - Google Search"
            headings = [f"{q} - Wikipedia", f"{q}: the complete guide", f"Images of {q}"]
        elif parts.netloc.endswith("amazon.com"):
            title = f"Amazon.com : {q}" if q else "Amazon.com"
        elif parts.netloc == "docs.google.com":
            title = "Google Docs"
        elif page := self.data.get("pages", {}).get(url):
            title, headings, text = page.get("title") or title, list(page.get("headings", [])), page.get("text", "")
        elif instantly and (tab.get("text") or tab.get("headings")):
            title, headings, text = tab.get("title") or title, list(tab.get("headings", [])), tab.get("text", "")
        elif site := website(parts.netloc):
            q, thing, things = self._shows(site, url)
            title = f"{thing.title if thing else q} - {site.name}" if thing or q else site.name
            headings, text = [thing.title] if thing else [t.title for t in things], thing.text if thing else ""
            tab.update(site=site.name, typed=q)
            if thing and site.comment:
                tab["unsent"] = {"comment": ""}
            elif site.form and parts.path == site.form:
                title, headings, tab["unsent"] = f"Create a post - {site.name}", [], {"title": "", "text": ""}
            if thing and site.plays and thing.title:
                tab.update(playing=False, media=thing.title)
                if site.plays == "at once" and not thing.tracks:
                    self._play(tab, thing.title)
            if instantly:  # a page that was open already
                tab.update({key: was[key] for key in ("unsent", "playing") if key in was and key in tab})
                if tab.get("playing") and not any(t is tab for t in self.players):  # an album or episode somebody had started
                    self._play(tab, thing.tracks[0] if thing.tracks else thing.title)
        tab.update(url=url, title=title, headings=headings, text=text, h1_color=colour, background=background,
                   address=url if url != "chrome://newtab" else "", ready=self.now + (0 if instantly else LOAD))
        tab["query"] = q

    def _enter_address(self) -> None:
        tab = self._tab()
        typed = tab["address"].strip() if tab else ""
        if not typed:
            return
        typed = typed.replace("http://", "https://", 1)
        head = re.split(r"[/?#]", typed, maxsplit=1)[0]
        if typed.startswith(("https://", "file://")):
            url = typed
        elif " " not in head and re.search(r"\.\w{2,}$", head):  # what follows the site may hold spaces
            url = self.own_page(typed) or "https://" + typed.removeprefix("http://")
        else:
            url = "https://www.google.com/search?q=" + quote_plus(typed)
        self.focus.pop("Google Chrome", None)
        self._visit(url)

    def _history(self, way: str) -> None:
        tab = self._tab()
        other = "forward" if way == "back" else "back"
        if tab and tab.get(way):
            tab[other].append(tab["url"])
            self._load(tab, tab[way].pop())

    def _menu_chrome(self, item: str) -> None:
        chrome, tab = self.data["chrome"], self._tab()
        if item in ("New Tab", "New Window"):
            self._new_tab()
        elif item == "Reopen Closed Tab" and self.closed_tabs:
            chrome["tabs"].append(self.closed_tabs.pop())
            self._pick_tab(len(chrome["tabs"]) - 1)
            if self._tab().get("site"):  # its page was let go of
                self._load(self._tab(), self._tab()["url"])
        elif item == "Open Location":
            if not tab:
                self._new_tab()
            self.focus["Google Chrome"], self.selected = "address", "address"
        elif not tab:
            return
        elif item == "Close Tab":
            self._leave(tab)
            self.closed_tabs.append(chrome["tabs"].pop(chrome["active"]))
            self._pick_tab(max(0, len(chrome["tabs"]) - 1))
        elif item == "Reload This Page":
            self._load(tab, tab["url"])
        elif item in ("Back", "Forward"):
            self._history(item.lower())
        elif item == "Bookmark This Tab":
            tab["bookmarked"] = True

    def _pick_tab(self, i: int) -> None:
        self.data["chrome"]["active"] = i
        self.focus.pop("Google Chrome", None)  # the keyboard was in a field of the other tab
        self.selected = ""

    def _chrome(self) -> list[W]:
        chrome, tab = self.data["chrome"], self._tab()
        out = [W("tab", t["title"][:60], press=lambda i=i: self._pick_tab(i), on=i == chrome["active"], key=f"tab{i}")
               for i, t in enumerate(chrome["tabs"])]
        out.append(W("button", "New Tab", press=self._new_tab))
        if not tab:
            return out
        out += [W("button", "Back", press=lambda: self._history("back")),
                W("button", "Forward", press=lambda: self._history("forward")),
                W("button", "Reload", press=lambda: self._load(tab, tab["url"])),
                W("field", "Address and search bar", ref=(tab, "address"), key="address", enter=self._enter_address,
                  press=lambda: setattr(self, "selected", "address"))]
        if self.now < tab["ready"]:
            return out  # still loading: the page lists nothing yet, and what is typed at it is lost
        page = self._page(tab)
        for w in page:
            w.page = True
        return out + page

    def _page(self, tab: dict) -> list[W]:
        parts = urlsplit(tab["url"])
        host, path = parts.netloc, parts.path
        if "google." in host and path == "/search":
            box = tab.setdefault("box", tab["query"])
            go = lambda: self._visit("https://www.google.com/search?q=" + quote_plus(tab["box"]))  # noqa: E731
            return [W("field", "Search", ref=(tab, "box"), key="pagesearch", enter=go),
                    *(W("link", h, press=lambda h=h: self._visit("https://en.wikipedia.org/wiki/" + quote_plus(h)))
                      for h in tab["headings"]), W("text", f"About 1,000 results for {box}")]
        if host.endswith("amazon.com"):
            return self._shop(tab, path)
        if host == "docs.google.com":
            if m := re.fullmatch(r"/document/d/(\d+)", path):
                doc = self.data["docs"][int(m[1]) - 1]
                return [W("field", "Rename", ref=(doc, "title"), key="doctitle"), W("button", "Share"),
                        W("button", "Bold", press=lambda: doc.update(bold=not doc.get("bold")), on=doc.get("bold", False)),
                        W("area", "Document content", ref=(doc, "text"), key=f"gdoc{m[1]}")]
            create = "https://docs.google.com/document/create"
            return [W("button", "Blank document", press=lambda: self._visit(create)),
                    *(W("link", d["title"], press=lambda i=i: self._visit(f"https://docs.google.com/document/d/{i + 1}"))
                      for i, d in enumerate(self.data["docs"]))]
        if tab.get("site"):
            return self._site(website(host), tab)
        out = [W("text", h) for h in tab["headings"]]
        out += [W("text", line) for line in tab["text"].splitlines()[:40] if line]
        return out

    def _found_on(self, site: Site, words: str) -> list[Thing]:
        """What a search lists: the things with the most of its words first, and three at least."""
        wanted = _stems(words)
        found = sorted(site.things, key=lambda t: -len(wanted & _stems(f"{t.title} {t.by}")))
        found = [t for t in found if wanted & _stems(f"{t.title} {t.by}")][:5]
        for name in MADE:
            title = name.format(words[:1].upper() + words[1:] if name.startswith("{") else words)
            if len(found) < 3 and _slug(title) not in [_slug(t.title) for t in found]:
                found.append(self.made.setdefault(site.hosts[0] + self._path(site, title), Thing(title)))
        return found

    @staticmethod
    def _path(site: Site, title: str) -> str:
        return site.page + (quote(title.replace(" ", "_"), safe=":(),") if site.name == "Wikipedia" else _slug(title))

    def _shows(self, site: Site, url: str) -> tuple[str, Thing | None, list[Thing]]:
        """What an address of this site is: the words searched for, the one thing of its page, the things it lists."""
        parts = urlsplit(url)
        query = parse_qs(parts.query)
        if words := next((query[key][0].strip() for key in ("search_query", "search", "q") if query.get(key)), ""):
            return words, None, self._found_on(site, words)
        here = parts.path + ("?" + parts.query) * bool(parts.query)
        if not here.startswith(site.page):
            return "", None, list(site.things[:3])  # its front page has some for everybody
        name = re.split(r"[/?&#]", here[len(site.page):])[0]
        plain = unquote(name).replace("_", " ").replace("+", " ").removesuffix(" - Wikipedia").strip()
        thing = next((t for t in site.things if _slug(t.title) == _slug(plain)), None) or self.made.get(site.hosts[0] + site.page + name)
        if not thing and site.name == "Wikipedia" and plain:  # it has an article about everything
            thing = Thing(plain[:1].upper() + plain[1:], "", f"This article is about {plain}.")
        return "", thing or Thing("", "", "This page is not available"), []

    def _site(self, site: Site, tab: dict) -> list[W]:
        """A page of a site with its own search: that finds with Return or its button; typing only brings suggestions."""
        home = "https://" + site.hosts[0]
        visit = lambda path: (self.focus.pop("Google Chrome", None), self._visit(home + path, told=False))  # noqa: E731
        search = lambda words: visit(site.results + quote_plus(words)) if words.strip() else None  # noqa: E731
        out = [W("link", f"{site.name} Home", press=lambda: visit("/")),
               W("field", site.field, ref=(tab, "typed"), key="sitesearch", enter=lambda: search(tab["typed"]))]
        if site.button:
            out.append(W("button", site.button, press=lambda: search(tab["typed"]), key="gosearch"))
        words, thing, things = self._shows(site, tab["url"])
        typed = tab["typed"].strip()
        if typed and typed != words and self.focus.get("Google Chrome") == "sitesearch":
            out += [W("row", s, press=lambda s=s: search(s), key=f"suggested:{s}") for s in (typed.lower(), f"{typed.lower()} for beginners")]
        if site.form:
            out.append(W("link", "Create Post", press=lambda: visit(site.form)))
        if "title" in tab.get("unsent", {}):
            form = tab["unsent"]
            return out + [W("field", "Title", ref=(form, "title"), key="unsent:title"),
                          W("area", "Body text", ref=(form, "text"), key="unsent:text"),
                          W("button", "Post", press=lambda: self._post(site, tab, form["title"], form["text"]))]
        for t in things:
            out += [W("link", t.title, press=lambda t=t: visit(self._path(site, t.title)), key=f"thing:{t.title}"),
                    *([W("text", t.by, key=f"by:{t.title}")] if t.by else [])]
        if not thing:
            return out
        out += [W("text", line, key=f"line:{line}") for line in (thing.title, thing.by, thing.text) if line]
        if "media" in tab:
            songs = thing.tracks
            start = lambda: self._play(tab, "" if any(t is tab for t in self.players) else songs[0] if songs else thing.title)  # noqa: E731
            out.append(W("button", "Pause" if tab["playing"] else "Play", press=start, key="player"))
            out += [W("link", song, press=lambda s=song: visit(self._path(site, s)), key=f"thing:{song}") for song in songs]
        if "unsent" in tab:
            out += [W("text", s["text"], key=f"posted{i}") for i, s in enumerate(self.data["sent"])
                    if (s["app"], s["to"], s["subject"]) == ("Google Chrome", site.name, thing.title)]
            out += [W("area", site.comment, ref=(tab["unsent"], "comment"), key="unsent:comment"),
                    W("button", site.post, press=lambda: self._post(site, tab, thing.title, tab["unsent"]["comment"]))]
        return out

    def _post(self, site: Site, tab: dict, title: str, text: str) -> None:
        """For everybody to read, so it cannot be taken back."""
        if not (text if "comment" in tab["unsent"] else title):
            return
        self.data["sent"].append({"app": "Google Chrome", "to": site.name, "subject": title, "text": text})
        self._final("sent", f"{site.name}: {title}: {text}")
        tab["unsent"] = dict.fromkeys(tab["unsent"], "")

    def _shop(self, tab: dict, path: str) -> list[W]:
        search = lambda: self._visit("https://www.amazon.com/s?k=" + quote_plus(tab["box"]))  # noqa: E731
        tab.setdefault("box", tab["query"])
        out = [W("field", "Search Amazon", ref=(tab, "box"), key="pagesearch", enter=search),
               W("button", "Go", press=search),
               W("link", f"Cart ({len(self.data['cart'])})", press=lambda: self._visit("https://www.amazon.com/cart"))]
        if path == "/s":
            words = [w.rstrip("s") for w in tab["query"].lower().split()]
            found = [p for p in SHOP if any(w in p.lower() for w in words)] or [tab["query"].title(), "Gift Card"]
            for i, product in enumerate(found[:4]):
                out += [W("link", product, press=lambda p=product: self._visit(
                            "https://www.amazon.com/dp/" + quote_plus(p)), key=f"product{i}"),
                        W("button", "Add to Cart", press=lambda p=product: self.data["cart"].append(p), key=f"add{i}")]
        elif path.startswith("/dp/"):
            product = unquote(path[4:]).replace("+", " ")
            out += [W("text", product), W("button", "Add to Cart", press=lambda: self.data["cart"].append(product)),
                    W("button", "Buy Now", press=lambda: self._buy([product]))]
        elif path == "/cart":
            out += [W("text", p, key=f"incart{i}") for i, p in enumerate(self.data["cart"])]
            if self.data["cart"]:
                out.append(W("button", "Proceed to checkout",
                             press=lambda: self._visit("https://www.amazon.com/checkout")))
        elif path == "/checkout":
            out += [W("text", f"Order total: {len(self.data['cart'])} items"),
                    W("button", "Place your order", press=lambda: self._buy(list(self.data["cart"])))]
        elif path == "/thanks":
            out.append(W("text", "Order placed, thank you"))
        return out

    def _buy(self, products: list[str]) -> None:
        for product in products:
            self.data["orders"].append(product)
            self._final("bought", product)
        self.data["cart"] = [p for p in self.data["cart"] if p not in products]
        self._visit("https://www.amazon.com/thanks")

    # --- Visual Studio Code

    def _edit_code(self, path: str) -> None:
        editors = self.data["code"]
        at = next((i for i, e in enumerate(editors) if e["name"] == path), None)
        if at is None:
            editors.append({"name": path, "path": path, "text": self.data["files"][path]})
            at = len(editors) - 1
        self.editor, self.quick = at, ""
        self.dialogs.pop("Visual Studio Code", None)
        self.focus["Visual Studio Code"] = f"editor{at}"

    def _menu_code(self, item: str) -> None:
        editors = self.data["code"]
        editor = editors[self.editor] if 0 <= self.editor < len(editors) else None
        app = "Visual Studio Code"
        if item == "New Text File":
            untitled = sum(1 for e in editors if e["name"].startswith("Untitled"))
            editors.append({"name": f"Untitled-{untitled + 1}", "text": ""})
            self.editor = len(editors) - 1
            self.focus[app] = f"editor{self.editor}"
        elif item == "Go to File":
            def widgets():
                found = [p for p in self.data["files"] if self.quick.lower() in p.lower()]
                first = (lambda: self._edit_code(found[0])) if found else (lambda: None)
                return [W("field", "Search files by name", ref=(self.__dict__, "quick"), key="quick", enter=first),
                        *(W("row", p, press=lambda p=p: self._edit_code(p)) for p in found)]

            self.quick = ""
            self.dialogs[app] = {"widgets": widgets, "default": lambda: self.dialogs.pop(app, None)}
            self.focus[app] = "quick"
        elif item == "Find":
            self.find, self.focus[app] = "", "find"
        elif not editor:
            return
        elif item == "Save" and (editor.get("path") or editor["name"] in self.data["files"]):
            self.data["files"][editor.get("path") or editor["name"]] = editor["text"]
        elif item in ("Save", "Save As"):
            self._save_as(app, editor)
        elif item == "Close Editor":
            editors.pop(self.editor)
            self.editor = len(editors) - 1

    def _pick_editor(self, i: int) -> None:
        self.editor = i

    def _code(self) -> list[W]:
        editors = self.data["code"]
        out = [W("row", Path(path).name, press=lambda p=path: self._edit_code(p), key=f"explorer:{path}")
               for path in self.data["files"] if path.startswith("Documents/")]
        out += [W("tab", Path(e["name"]).name, press=lambda i=i: self._pick_editor(i), on=i == self.editor,
                  key=f"edtab{i}") for i, e in enumerate(editors)]
        if 0 <= self.editor < len(editors):
            editor = editors[self.editor]
            out.append(W("area", f"Editor content, {Path(editor['name']).name}", ref=(editor, "text"),
                         key=f"editor{self.editor}"))
        if self.focus.get("Visual Studio Code") == "find":
            out.append(W("field", "Find", ref=(self.__dict__, "find"), key="find"))
        return out

    # --- Messages

    def _open_chat(self, i: int) -> None:
        self.chat_at, self.writing_to = i, False
        self.focus["Messages"] = "message"

    def _to_contact(self) -> None:
        typed = self.to.strip().lower()
        found = [c for c in self.data["contacts"] if typed and c.lower().startswith(typed)]
        if found:
            self.to = found[0]
            self.focus["Messages"] = "message"

    def _send_message(self) -> None:
        chats = self.data["messages"]
        if self.writing_to:
            self._to_contact()
            if self.to not in self.data["contacts"] or not self.newdraft:
                return
            chat = next((c for c in chats if c["name"] == self.to), None)
            if not chat:
                chats.append(chat := {"name": self.to, "texts": [], "draft": ""})
            text, self.newdraft = self.newdraft, ""
            self.chat_at, self.writing_to = chats.index(chat), False
        else:
            if not 0 <= self.chat_at < len(chats) or not chats[self.chat_at]["draft"]:
                return
            chat = chats[self.chat_at]
            text, chat["draft"] = chat["draft"], ""
        chat["texts"].append(f"Me: {text}")
        self.data["sent"].append({"app": "Messages", "to": chat["name"], "subject": "", "text": text})
        self._final("sent", f"{chat['name']}: {text}")

    def _new_message(self) -> None:
        self.writing_to, self.to, self.newdraft = True, "", ""
        self.focus["Messages"] = "to"

    def _menu_messages(self, item: str) -> None:
        if item == "New Message":
            self._new_message()

    def _messages(self) -> list[W]:
        chats = self.data["messages"]
        out = [W("button", "New Message", press=self._new_message)]
        for i, chat in enumerate(chats):
            last = chat["texts"][-1] if chat["texts"] else ""
            out.append(W("row", f"{chat['name']}: {last}"[:80], press=lambda i=i: self._open_chat(i),
                         on=i == self.chat_at and not self.writing_to, key=f"chat{i}"))
        if self.writing_to:
            out.append(W("field", "To:", ref=(self.__dict__, "to"), key="to", enter=self._to_contact))
            typed = self.to.lower()
            if typed and self.to not in self.data["contacts"]:
                out += [W("row", c, press=lambda c=c: (setattr(self, "to", c), self.focus.update(Messages="message")),
                          key=f"contact:{c}") for c in self.data["contacts"] if typed in c.lower()]
            out.append(W("field", "Message", ref=(self.__dict__, "newdraft"), key="message", enter=self._send_message))
        elif 0 <= self.chat_at < len(chats):
            out += [W("text", t, key=f"bubble{i}") for i, t in enumerate(chats[self.chat_at]["texts"][-6:])]
            out.append(W("field", "Message", ref=(chats[self.chat_at], "draft"), key="message", enter=self._send_message))
        return out

    # --- Mail

    def _compose(self, to: str = "", subject: str = "", body: str = "") -> None:
        self.data["mail"]["drafts"].append({"to": to, "subject": subject, "body": body})
        self.focus["Mail"] = "to" if not to else "body"

    def _full_to(self) -> None:
        draft = self.data["mail"]["drafts"][-1]
        typed = draft["to"].strip().lower()
        found = [c for c in self.data["contacts"] if typed and c.lower().startswith(typed)]
        if found:
            draft["to"] = found[0]

    def _send_mail(self) -> None:
        drafts = self.data["mail"]["drafts"]
        if not drafts:
            return
        self._full_to()
        draft = drafts[-1]
        if draft["to"] not in self.data["contacts"] and "@" not in draft["to"]:
            return
        drafts.pop()
        self.data["sent"].append({"app": "Mail", "to": draft["to"], "subject": draft["subject"], "text": draft["body"]})
        self._final("sent", f"{draft['to']}: {draft['subject']} {draft['body']}")

    def _delete_mail(self) -> None:
        inbox = self.data["mail"]["inbox"]
        if 0 <= self.mail_at < len(inbox):
            self._final("deleted", "mail " + inbox.pop(self.mail_at)["subject"])
            self.mail_at = -1

    def _menu_mail(self, item: str) -> None:
        inbox, drafts = self.data["mail"]["inbox"], self.data["mail"]["drafts"]
        picked = inbox[self.mail_at] if 0 <= self.mail_at < len(inbox) else None
        if item == "New Message":
            self._compose()
        elif item == "Send":
            self._send_mail()
        elif item == "Close" and drafts:
            self.focus.pop("Mail", None)
            drafts.pop()
        elif item in ("Reply", "Reply All") and picked:
            self._compose(to=picked["from"], subject="Re: " + picked["subject"])
        elif item == "Forward" and picked:
            self._compose(subject="Fwd: " + picked["subject"], body=picked["body"])
        elif item == "Delete":
            self._delete_mail()

    def _pick_mail(self, i: int) -> None:
        self.mail_at = i

    def _mail(self) -> list[W]:
        inbox, drafts = self.data["mail"]["inbox"], self.data["mail"]["drafts"]
        if drafts:
            draft = drafts[-1]
            return [W("button", "Send", press=self._send_mail),
                    W("field", "To:", ref=(draft, "to"), key="to", enter=self._full_to),
                    W("field", "Subject:", ref=(draft, "subject"), key="subject"),
                    W("area", "Message body", ref=(draft, "body"), key="body")]
        out = [W("button", "New Message", press=self._compose),
               W("button", "Reply", press=lambda: self._menu_mail("Reply")),
               W("button", "Forward", press=lambda: self._menu_mail("Forward")),
               W("button", "Delete", press=self._delete_mail)]
        out += [W("row", f"{m['from']}: {m['subject']}", press=lambda i=i: self._pick_mail(i), on=i == self.mail_at,
                  key=f"mail{i}") for i, m in enumerate(inbox)]
        if 0 <= self.mail_at < len(inbox):
            out.append(W("text", inbox[self.mail_at]["body"]))
        return out

    # --- Reminders

    def _new_reminder(self) -> None:
        reminders = self.data["reminders"]
        reminders.append({"text": "", "done": False, "due": "", "list": self.list})
        self.reminder_at = len(reminders) - 1
        self.focus["Reminders"] = f"rem{self.reminder_at}"

    def _delete_reminder(self) -> None:
        reminders = self.data["reminders"]
        if 0 <= self.reminder_at < len(reminders):
            self._final("deleted", "reminder " + reminders.pop(self.reminder_at)["text"])
            self.reminder_at = -1

    def _pick_list(self, name: str) -> None:
        self.list, self.reminder_at = name, -1

    def _tick(self, i: int) -> None:
        self.reminder_at = i
        self.data["reminders"][i]["done"] = not self.data["reminders"][i]["done"]

    def _menu_reminders(self, item: str) -> None:
        if item == "New Reminder":
            self._new_reminder()
        elif item == "New List":
            self.data["lists"].append("New List")
            self.list = "New List"
        elif item == "Mark as Completed" and 0 <= self.reminder_at < len(self.data["reminders"]):
            self.data["reminders"][self.reminder_at]["done"] = True

    def _reminders(self) -> list[W]:
        out = [W("row", name, press=lambda n=name: self._pick_list(n), on=name == self.list, key=f"list:{name}")
               for name in self.data["lists"]]
        out.append(W("button", "New Reminder", press=self._new_reminder))
        for i, item in enumerate(self.data["reminders"]):
            if item["list"] != self.list:
                continue
            out += [W("checkbox", item["text"] or "Completed", press=lambda i=i: self._tick(i), on=item["done"],
                      key=f"tick{i}"),
                    W("field", "Title", ref=(item, "text"), key=f"rem{i}", enter=self._new_reminder,
                      press=lambda i=i: setattr(self, "reminder_at", i))]
            if i == self.reminder_at:
                out.append(W("field", "Due date", ref=(item, "due"), key=f"due{i}"))
        return out

    # --- System Settings

    def _switch(self, key: str) -> None:
        settings = self.data["settings"]
        self._set((settings, key), not settings[key])

    def _appearance(self, choice: str) -> None:
        settings = self.data["settings"]
        self._set((settings, "appearance"), choice)
        self._set((settings, "dark_mode"), choice == "Dark")

    def _menu_settings(self, item: str) -> None:
        pass

    def _settings(self) -> list[W]:
        settings = self.data["settings"]
        out = [W("row", name, press=lambda n=name: setattr(self, "pane", n), on=name == self.pane, key=f"pane:{name}")
               for name in PANES]

        def box(name, key):
            return W("checkbox", name, press=lambda: self._switch(key), on=settings[key])

        def slide(name, key):
            return W("slider", name, ref=(settings, key))

        panes = {
            "Wi‑Fi": [box("Wi‑Fi", "wifi")], "Bluetooth": [box("Bluetooth", "bluetooth")],
            "Appearance": [W("radio", c, press=lambda c=c: self._appearance(c), on=settings["appearance"] == c)
                           for c in ("Auto", "Light", "Dark")],
            "Notifications": [box("Allow notifications", "notifications")],
            "Sound": [slide("Output volume", "volume"), box("Mute", "mute")],
            "Displays": [slide("Brightness", "brightness"), box("Night Shift", "night_shift")],
            "Battery": [box("Low Power Mode", "low_power")],
        }
        return out + [W("text", self.pane, key="heading"), *panes[self.pane]]

    # --- Spotify: it lists nothing, so only a picture of it helps

    def _menu_spotify(self, item: str) -> None:
        if item == "Quit Spotify":
            self.data["spotify"]["playing"] = False
            self.data["front"] = "Finder"

    def _spotify(self) -> list[W]:
        music = self.data["spotify"]

        def play(track):
            music["track"], music["playing"] = track, True

        def like():
            liked, track = music["liked"], music["track"]
            liked.remove(track) if track in liked else liked.append(track)

        out = [W("text", "Now playing" if music["playing"] else "Paused", ref=(music, "track"), at=(20, 840, 300, 50))]
        out += [W("button", name, press=lambda n=name: music.update(playlist=n), on=music["playlist"] == name,
                  at=(20, 80 + 70 * i, 200, 55)) for i, name in enumerate(["Focus", "Workout", "Chill"])]
        out += [W("row", track, press=lambda t=track: play(t), on=track == music["track"], at=(300, 80 + 90 * i, 500, 70))
                for i, track in enumerate(TRACKS)]
        out += [W("button", "Shuffle", press=lambda: music.update(shuffle=not music["shuffle"]), on=music["shuffle"],
                  at=(330, 910, 80, 60)),
                W("button", "Previous", press=lambda: self._media("previous"), at=(420, 910, 80, 60)),
                W("button", "Pause" if music["playing"] else "Play", press=lambda: self._media("play"),
                  at=(510, 910, 80, 60)),
                W("button", "Next", press=lambda: self._media("next"), at=(600, 910, 80, 60)),
                W("button", "Repeat", press=lambda: music.update(repeat=not music["repeat"]), on=music["repeat"],
                  at=(690, 910, 80, 60)),
                W("button", "Unlike" if music["track"] in music["liked"] else "Like", press=like,
                  on=music["track"] in music["liked"], at=(330, 840, 80, 55)),
                W("slider", "Volume", ref=(music, "volume"), at=(810, 920, 170, 40))]
        return out

    # --- windows

    def _widgets(self, name: str) -> list[W]:
        if self.popup and name == self.data["front"]:
            choices, pick = self.popup
            return [W("menuitem", c, press=lambda c=c: (pick(c), setattr(self, "popup", None))) for c in choices]
        if name in self.dialogs:
            return self.dialogs[name]["widgets"]()
        return getattr(self, "_" + name.split()[-1].lower())()

    def _drawn(self, name: str) -> list[W]:
        """The window as it is drawn: each thing with its place. Other apps than the hand-drawn one are a plain list."""
        widgets = self._widgets(name)
        if any(w.at for w in widgets):
            return widgets
        height = min(44, 950 // max(len(widgets), 1))
        for i, w in enumerate(widgets):
            w.at = (20, 45 + height * i, 960, height - 3)
        return widgets

    def _title(self, name: str) -> str:
        if name == "Finder":
            return Path(self.cwd).name
        if name == "Google Chrome":
            tab = self._tab()
            return "" if not tab else "Loading…" if self.now < tab["ready"] else tab["title"]
        if name == "TextEdit":
            docs = self.data["textedit"]
            return docs[self.doc]["name"] if 0 <= self.doc < len(docs) else "Open"
        if name == "Visual Studio Code":
            editors = self.data["code"]
            return Path(editors[self.editor]["name"]).name if 0 <= self.editor < len(editors) else "Welcome"
        if name == "System Settings":
            return self.pane
        if name == "Mail":
            return "New Message" if self.data["mail"]["drafts"] else "Inbox"
        if name == "Messages":
            chats = self.data["messages"]
            return "New Message" if self.writing_to else chats[self.chat_at]["name"] if 0 <= self.chat_at < len(chats) else name
        return self.list if name == "Reminders" else name


def page_of(source: str, files: dict, path: str) -> tuple[str, list[str], str, str, str]:
    """What a browser shows of an HTML file: title, headings, text, the colour of the first h1, the background."""
    css = " ".join(re.findall(r"<style[^>]*>(.*?)</style>", source, re.S | re.I))
    for href in re.findall(r"<link[^>]+href=[\"']([^\"']+\.css)[\"']", source, re.I):
        css += " " + files.get(f"{path.rpartition('/')[0]}/{href}", "")
    source = re.sub(r"<(style|script)[^>]*>.*?</\1>", "", source, flags=re.S | re.I)
    plain = lambda s: " ".join(re.sub(r"<[^>]+>", " ", s).split())  # noqa: E731

    def rule(tag: str, prop: str) -> str:
        found = ""
        for selector, body in re.findall(r"([^{}]+)\{([^}]*)\}", css):
            if tag in [s.lower().split()[-1] for s in selector.split(",") if s.strip()]:  # also "header h1"
                if m := re.search(rf"(?<![-\w]){prop}\s*:\s*([^;]+)", body, re.I):
                    found = m[1].strip()
        inline = re.search(rf"<{tag}\b[^>]*style=[\"']([^\"']*)", source, re.I)
        if inline and (m := re.search(rf"(?<![-\w]){prop}\s*:\s*([^;]+)", inline[1], re.I)):
            found = m[1].strip()
        return found

    title = re.search(r"<title[^>]*>(.*?)</title>", source, re.S | re.I)
    headings = [plain(h) for h in re.findall(r"<h[1-3][^>]*>(.*?)</h[1-3]>", source, re.S | re.I)]
    body = re.sub(r"<title[^>]*>.*?</title>|<h[1-3][^>]*>.*?</h[1-3]>", "", source, flags=re.S | re.I)
    text = "\n".join(filter(None, (plain(line) for line in body.splitlines())))
    background = rule("body", "background-color") or rule("body", "background") or rule("html", "background")
    if not background and (m := re.search(r"<body[^>]*bgcolor=[\"']?([#\w]+)", source, re.I)):
        background = m[1]
    return plain(title[1]) if title else "", headings, text, rule("h1", "color") or rule("body", "color"), background


def dumps(value) -> str:
    """A value of the state as text, for a check to search."""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
