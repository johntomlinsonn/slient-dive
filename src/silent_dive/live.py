"""Hold right Option in any app, mouth a request, let go: it happens. Press the key again to cancel. Ctrl-C quits.

Tap right Option to type a request instead. While it works, Esc twice stops it, and it waits while you use the mouse.

    uv run python -m silent_dive.live --participant p1 [--act] [--more-commands] [--free-text] [--save-takes] [--replay VIDEO]

Without --act it only shows what it would do. --replay reads one saved video instead of the camera, never acting.
--save-takes keeps what was filmed, on this Mac, for `silent_dive.browse review` and then tuning.
"""

import argparse
import re
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import closing, contextmanager, nullcontext
from datetime import datetime
from pathlib import Path

import numpy as np

from . import RECORDINGS, RUNS, UNREVIEWED, actions, recipe
from .ahead import Ahead
from .clip import save_clip
from .intent import look_alikes, resolve
from .memory import Task, forgets_all
from .pair import quick
from .rank import in_use
from .serve import decode
from .track import Tracker
from .web import closest, load_reader, mouth, readings

TAP_SECONDS = 0.35
SPEEDS = {"deliberate": (0.6, 0.8), "balanced": (0.35, 0.0), "fast": (0.15, 0.0)}  # pause after a step, circle before a click
ASK_LEVELS = ("strict", "balanced", "relaxed")
MANNERS = RUNS / "instructions.txt"  # the user's own, never in git
BEAM = 5  # 40 in the experiments. See plan/loops/step-12-reader-speed.md
STARTING = "Getting ready", "This takes about a minute"
RECENT_SECONDS = 120  # a request that went wrong is said again about this soon
AGAIN = "Hold right ⌥ to say it again, or tap it to type"
FIRST = "what time is it"  # to try first: it works in every app and changes nothing
# To name in the empty box. By the app in front; each runs without the AI.
EXAMPLES = dict.fromkeys(recipe.BROWSERS, ("close this tab", "search youtube for cats")) | {"finder": ("open my downloads", "what can I say")}
ANYWHERE = ("open notes", "what can I say")


def such_as(front: str) -> str:
    """front: "Safari: its window", as in Eyes."""
    return " or ".join(f"“{say}”" for say in EXAMPLES.get(front.partition(":")[0].lower(), ANYWHERE))


def asked(request: str, title: str) -> str:
    """The second line: what it took them to say, so that a misread shows. Empty when the title says just that."""
    plain = lambda text: re.sub(r"\W+", " ", text.lower()).strip()  # noqa: E731
    if plain(request) == plain(title):
        return ""
    shown = request if len(request) <= 84 else request[:83].rstrip() + "…"
    return f"Understood: “{shown}”"


def finished(job, cancelled) -> bool:
    """Wait for a job on the side, so a cancel frees the user at once: a model cannot be stopped halfway."""
    while not wait([job], 0.02).done:
        if cancelled():
            return False
    return not cancelled()


def set_up(panel, speed: str, manners: Path, ask_level: str = "balanced", blocked_apps: str = "",
           untrusted_local: bool | None = None) -> None:
    """How fast it acts, how often it asks, which apps are blocked, and how the user likes things done."""
    speed = (speed or "balanced").lower()
    if speed not in SPEEDS:
        raise RuntimeError(f"SILENT_DIVE_SPEED in .env is not one of {', '.join(SPEEDS)}")
    ask_level = (ask_level or "balanced").lower()
    if ask_level not in ASK_LEVELS:
        raise RuntimeError(f"SILENT_DIVE_ASK is not one of {', '.join(ASK_LEVELS)}")
    recipe.SETTLE, panel.slowly = SPEEDS[speed]
    recipe.ASK_ALL = ask_level == "strict"
    recipe.BLOCKED_APPS = {name.strip().lower() for name in (blocked_apps or "").split(",") if name.strip()}
    if untrusted_local is not None:
        recipe.UNTRUSTED_LOCAL = bool(untrusted_local)
    recipe._manners = manners.read_text(encoding="utf-8").strip() if manners.is_file() else ""
    if recipe._manners:
        print(f"Your own instructions are used ({manners.relative_to(RUNS.parent) if manners.is_relative_to(RUNS.parent) else manners})."
              + " Only the start of them: they are too long." * (len(recipe._manners) > recipe.MANNERS), flush=True)


def handle(take, decide, do, show, cancelled, pool, first="Reading your lips") -> dict:
    """One take, from key release (now) to the outcome, which it returns. Errors are shown and printed, never raised.

    decide(take, think) -> the request or None, do(request, think) -> (status, what to say). think(text) tells the user what is going on, and think(text, read)
    also what the lips seemed to say. cancelled() is true once the user has pressed the key again.
    """
    released = time.perf_counter()
    since = lambda: f"{time.perf_counter() - released:.1f} s"  # noqa: E731
    state = ["think", first]
    out = {"taken_for": None, "outcome": "failed", "read": ""}

    def think(text, read=""):
        out["read"] = read or out["read"]
        if not cancelled():  # a cancelled reading goes on for a moment, but says nothing more
            show(*state, text)

    def drop():
        print(f"Cancelled ({since()})", flush=True)
        show("stop", "Cancelled", "Tap right ⌥ to type it instead")
        return out | {"outcome": "cancelled"}

    think("")
    try:
        reading = pool.submit(decide, take, think)
        if not finished(reading, cancelled):
            return drop()
        request = reading.result()
        if request is None:
            print(f"Nothing done ({since()})", flush=True)
            show("error", "I did not get that", f"It looked like “{out['read']}”. {AGAIN}" if out["read"] else AGAIN)
            return out | {"outcome": "not understood"}
        out["taken_for"] = request
        print(f"Understood: {request} ({since()} after the key)", flush=True)
        title = request[:1].upper() + request[1:]
        state[:] = ["act", title if len(title) <= 52 else title[:51].rstrip() + "…"]
        think("")
        status, said = do(request, think)
        if status == "cancelled":
            return drop()
        print(f"{status}: {said} ({since()})", flush=True)
        shown_said = (said or request)
        if status == "done" and len(shown_said) > 750:
            body, sep, skip_tail = shown_said.rpartition(" (skipped: ")
            if sep and len(skip_tail) < 160:
                keep = max(80, 750 - len(sep) - len(skip_tail) - 1)
                shown_said = body[:keep].rstrip() + "…" + sep + skip_tail
            else:
                shown_said = shown_said[:749].rstrip() + "…"
        show("done" if status == "done" else "error", shown_said, asked(request, said or request))
        return out | {"outcome": status}
    except ValueError as e:  # nothing to read; the message is for the user
        print(e, flush=True)
        show("error", str(e), AGAIN)
    except Exception as e:  # a failed request must not end the session
        print(f"Failed: {type(e).__name__}: {e}", flush=True)
        # Our own errors are written for the user; "[Errno 61]" is not.
        show("error", *([str(e)] if isinstance(e, RuntimeError) else ["Something went wrong", "The details are in Terminal"]))
    return out


def save(take, participant: str, session: str, outcome: dict, root: Path = RECORDINGS) -> None:
    """Keep a take until its owner says what it was (browse.py). Runs on the side: a full disk must not end the session."""
    try:
        frames, times, points = take
        tracked = float(np.isfinite(np.asarray(points)[:, 0, 0]).mean())
        if times[-1] < 0.5 or tracked < 0.5:  # as web.mouth: a tap or no face, nothing to learn from
            return
        save_clip(frames, times, points, {
            "participant": participant, "session": session, "phrase": "", "mode": "live", "kind": "live", "take": 1, **outcome,
            "created": datetime.now().astimezone().isoformat(timespec="seconds"),
            "tracked": round(tracked, 3)}, root=Path(root) / UNREVIEWED)
    except Exception as e:
        print(f"Take not saved: {type(e).__name__}: {e}", flush=True)


def written(texts: list[str]) -> str | None:
    """--free-text without a planner: the best of the first three free readings that find()'s own rules turn into
    typing or a search ("type ...", "search youtube for ..."). No model guesses what was meant."""
    return next((text for text in texts[:3] if actions.from_words(actions.find(text))), None)


def decider(ranker, helper, chat, free_text=False, front=lambda: "", ended=list, early=lambda text: None, names=list):
    """(take, think) -> request: the lips against every known command, and the AI only when none of them fits.
    front(): the app and window in front, which tells the AI what odd words may be. ended(): Memory.recent, how the last
    requests went: one that was cancelled or corrected was a wrong guess. early(reading): hears the best free reading at once.
    names(): what the screen and the installed apps are called, for words the reader does not know."""
    recent = deque(maxlen=3)  # (when, what was read, what it was taken for)
    texts = []  # the last free reading

    def context():  # asked for after the free reading
        how = {task["taken_for"]: task["ended"] for task in ended()}
        said = [{"read": read, "taken_for": taken} | ({"ended": how[taken]} if taken in how else {})
                for when, read, taken in recent if time.monotonic() - when < RECENT_SECONDS]
        return {k: v for k, v in (("in_front", front()), ("on_screen", look_alikes(texts, names())), ("recent", said)) if v}

    def decide(take, think):
        start = time.perf_counter()
        frames, times, points = take
        times = np.asarray(times) - times[0]  # the camera's clock does not start at 0, which reading expects
        crops = mouth(np.asarray(frames), times, None if points is None else np.asarray(points))
        commands, sure = closest(ranker, crops, helper, meaning=lambda c: actions.find(c) or c)
        print(f"Closest: {commands[:5]}, {'sure' if sure else 'not sure'} ({time.perf_counter() - start:.1f} s)", flush=True)

        texts.clear()

        def free():
            texts[:] = readings(ranker, crops, helper)
            print(f"The lips said something like: {texts[:3]} ({time.perf_counter() - start:.1f} s)", flush=True)
            if texts:
                early(texts[0])
                think(f"Looks like “{texts[0]}”. Working out what you meant", texts[0])
            return texts

        if chat is NoPlanner.chat:  # no model to hand the free reading to: spend seconds on it only if asked
            if sure or not free_text:
                return commands[0] if sure else None
            return written(free())
        if not sure and recipe.wipes(next(iter(free()), "")):  # needs no AI
            return "clear the drawing"
        request = resolve(commands, sure, lambda: texts, chat, context)
        recent.append((time.monotonic(), texts[0] if texts else commands[0], request))
        return request

    return decide


class Eyes:
    """Reads the app in front while the user is still speaking, and has the model read it too: later that costs seconds."""

    def __init__(self, panel, chat):
        self.panel, self.chat, self.pool, self.last = panel, chat, ThreadPoolExecutor(1), None
        self.front = ""  # the app and its window, empty until they are read
        self.seen = None  # (app, state)

    def open(self) -> None:
        self.front, self.seen = "", None  # what was in front for the last request may not be now
        if not self.last or self.last.done():
            self.last = self.pool.submit(self._read)

    def names(self) -> list[str]:
        """What the screen shows and which apps there are, for the one who guesses at misread words."""
        try:
            items = (self.seen[1] or {}).get("items", []) if self.seen else []
            return [path.stem for path in recipe.installed().values()] + [i["name"][:100] for i in items if i["name"]]
        except (OSError, RuntimeError) as e:
            print(f"No names from the screen: {e}", flush=True)
            return []

    def _read(self) -> None:
        try:
            here, state = recipe.look_at(self.panel)
            self.seen = here, state
            self.front = f"{here.stem}: {state['title'][:100]}" if state else here.stem
            recipe.warm(here.stem, state, self.chat)
        except (OSError, RuntimeError, ValueError) as e:  # it only saves time
            print(f"Not read in advance: {e}", flush=True)


def starter(chat: Ahead, eyes, memory):
    """early(reading): has the planner start on it, as it would for that request. Nothing is done with it: see ahead.py."""
    def early(text):
        try:
            if not eyes.seen or (action := actions.find(text)) and recipe.fits(action, text, eyes.seen[1]) or memory.recall(text, eyes.seen[0].stem, eyes.seen[1]):
                return
            here, state = eyes.seen
            asked = recipe.first_question(text, here, state, memory, Task(memory, text, here.stem).context(), eyes.panel)
            if asked:
                chat.start(*asked)
        except Exception as e:  # it only saves time
            print(f"Not started early: {type(e).__name__}: {e}", flush=True)

    return early


class NoPlanner:
    """--no-planner: no model at all. Known commands still run; a request that needs a model is refused."""

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    @staticmethod
    def chat(*_):
        raise RuntimeError("no planner")  # decider and doer never get this far without one


class NoEyes:
    front = ""

    def open(self) -> None:
        pass


YES_REPLY = re.compile(r"\b(?:yes|yeah|yep|yup|sure|ok|okay|confirm|go ahead|do it|send it|approve|please do)\b", re.I)
NO_REPLY = re.compile(r"\b(?:no|nope|nah|cancel|stop|don't|dont|never mind|abort)\b", re.I)


def interpret_reply(kind: str, question: str, texts: list[str], chat) -> str:
    """Turn lip-reading hypotheses into an answer for an ask ('yes'/'no') or compose ('typed ...') thought bubble, or ''."""
    cleaned = [t.strip() for t in texts if t and t.strip()]
    if not cleaned:
        return ""
    if kind == "ask":
        top = cleaned[:3]
        yes = any(YES_REPLY.search(t) for t in top)
        no = any(NO_REPLY.search(t) for t in top)
        if yes and not no:
            return "yes"
        if no and not yes:
            return "no"
        if chat is not NoPlanner.chat:
            try:
                verdict = chat(
                    "The user was asked a yes/no confirmation question and replied via silent lip-reading. "
                    "Reply with ONLY one word: yes, no, or unclear.",
                    f"Question: {question}\nLip readings: {cleaned[:5]}",
                ).strip().lower()
                if verdict.startswith("yes"):
                    return "yes"
                if verdict.startswith("no"):
                    return "no"
            except Exception:
                pass
        return ""
    ans = cleaned[0]
    if chat is not NoPlanner.chat:
        try:
            picked = chat(
                "Turn noisy silent lip-reading guesses into the user's concise answer to the question. "
                "Reply with ONLY the answer text, no quotes or commentary.",
                f"Question: {question}\nLip readings: {cleaned[:5]}",
            ).strip().strip('"\'“”')
            if picked:
                ans = " ".join(picked.split())[:500]
        except Exception:
            pass
    return f"typed {ans}" if ans else ""


def mouth_answerer(held, film_fn, ranker, helper, chat, panel):
    """Non-blocking callback for Panel.mouth_reply: when right Option is held inside a thought bubble, read the user's lips."""
    def reply(kind: str, question: str, cancelled=lambda: False) -> str | None:
        if not held() or cancelled():
            return None
        pressed = time.monotonic()

        def bubble_show(state, title="", text=""):
            if state == "go":
                panel.show("bubble_status", "Listening… let go when done")
            elif state == "lost":
                panel.show("bubble_status", "I can't see your mouth — face the camera")
            elif state == "wait":
                panel.show("bubble_status", title or "Let go of right ⌥")

        take = film_fn(bubble_show)
        if time.monotonic() - pressed < TAP_SECONDS:
            panel.show("bubble_status", "")
            return None
        if take is None:
            panel.show("bubble_status", "Didn't see your mouth — hold right ⌥ again or type")
            return None
        panel.show("bubble_status", "Reading your lips…")
        try:
            frames, times, points = take
            times = np.asarray(times) - times[0]
            crops = mouth(np.asarray(frames), times, None if points is None else np.asarray(points))
            texts = readings(ranker, crops, helper)
            print(f"Bubble lips ({kind}): {texts[:3]}", flush=True)
            result = interpret_reply(kind, question, texts, chat)
        except Exception as e:
            print(f"Bubble lip-read failed: {type(e).__name__}: {e}", flush=True)
            result = ""
        if not result:
            hint = "Didn't catch yes or no — hold right ⌥ again, or press return/esc" if kind == "ask" else "Didn't catch that — hold right ⌥ again or type"
            panel.show("bubble_status", hint)
            return None
        print(f"Answered bubble by lips: {result.removeprefix('typed ')}", flush=True)
        return result

    return reply


def doer(panel, chat, acting, cancelled, pool, memory, has_planner=True, trust=True):
    """(request, think) -> (status, what to say): a known command at once, else steps from what the app lists or, when it
    lists nothing, from a picture of its window. Every request is remembered, so that the next one can lean on it."""
    def do(request, think):
        ask = lambda why: panel.ask(why, asked(request, why), cancelled=cancelled)  # noqa: E731
        if forgets_all(request) and acting and not ask("Forget everything I remember?"):  # lips are misread
            return "cancelled", ""
        if told := memory.command(request):
            return "done", told
        action = actions.find(request)
        if action and action.kind == "say":
            return "done", actions.do(action, panel.press)
        if not has_planner and action and action.value.startswith(actions.LOOKUPS["google"]) and (m := recipe.SEARCH.fullmatch(request)):
            here, state = recipe.look_at(panel, cancelled)
            if recipe.searches_here(request, state) and (site := actions.site_search(state["url"])):
                action, request = actions.search_on(site, m["words"]), f"search {site} for {m['words']}"
        if not has_planner and actions.from_words(action):  # read freely, so maybe misread: the user checks the words
            if not acting:
                return "done", f"Would do: {action.said}"
            title = f"Type “{action.value}”?" if action.kind == "type" else f"{request[:1].upper()}{request[1:]}?"
            if not ask(title):
                return "cancelled", ""
            return "done", actions.do(action, panel.press)
        here, state = recipe.look_at(panel, cancelled)
        task = memory.begin(request, here.stem)

        def ended(status, said="", **more):
            task.end(status, said, here.stem, **more)
            return status, said

        try:
            if cancelled():  # a tap while the app was being read: the read comes back empty and would pass as "fits"
                return ended("cancelled")
            if recipe.is_blocked(here.stem):
                return ended("failed", f"{here.stem} is blocked by your restrictions.")
            if action and recipe.fits(action, request, state):
                if acting and (recipe.ASK_ALL or actions.needs_yes(request)) and not ask(f"{request[:1].upper()}{request[1:]}?"):
                    return ended("cancelled")
                return ended("done", actions.do(action, panel.press) if acting else f"Would do: {request}")
            if not has_planner:
                return ended("failed", "That needs the planner. Start again without --no-planner.")
            think("Working out the steps")
            if acting:
                job = pool.submit(recipe.work, request, here, state, panel, chat, think, cancelled, ask, memory, task, False, trust)
            else:
                job = pool.submit(recipe.plan, request, here, state, chat, task.context())
            if not finished(job, cancelled):
                return ended("cancelled")  # work() may only find out later, after the next request has begun
            got = job.result()
            if acting:
                return got.status, got.said  # work() has ended the task
            app = (got.app or here).stem
            if got.look:
                return ended("done", f"Would do: look at a picture of {app}'s window and go on from there")
            steps = ", then ".join(recipe.shown(step, state) for step in got.steps)
            return ended("done", f"Would do: {app}: {steps or 'open it and go on there'}")
        except Exception as e:
            ended("failed", str(e))
            raise

    return do


def check_allowed(panel, acting: bool) -> None:
    """RuntimeError when macOS does not let us act. Only looks; never asks macOS for anything."""
    missing = panel.missing()
    where = ("Turn on the app you run this from (Terminal, for example) in System Settings > Privacy & Security, "
             "then reopen that app.")
    if "Accessibility" in missing and acting:
        raise RuntimeError(f"macOS has not allowed: Accessibility. {where}")
    if missing:  # most apps list their controls, so this is no reason to stop
        print(f"Note: macOS has not allowed {' and '.join(missing)}, so some apps cannot be used. {where}", flush=True)


def who_thinks(chosen: dict[str, str]) -> str:
    """Says where the words and the screen go. RuntimeError for a choice that cannot work, before the slow part."""
    from . import providers
    from .settings import BRAINS, api_key_for

    name, inline_model = providers.parse_brain(chosen.get("SILENT_DIVE_BRAIN", "local"), chosen.get("SILENT_DIVE_MODEL"))
    spec = providers.PROVIDERS.get(name)
    if not spec or name == "off":
        raise RuntimeError(f"SILENT_DIVE_BRAIN in .env is not one of {', '.join(BRAINS)}")
    if spec.needs_key and not api_key_for(name, chosen):
        key_name = spec.env_key or "SILENT_DIVE_API_KEY"
        raise RuntimeError(f"{key_name} is empty: put your key in Settings or .env (see .env.example)")
    if spec.is_local:
        label = f"{name}, {inline_model}" if inline_model and name != "local" else name
        return f"Thinking: {label}. Everything stays on this Mac."
    return (f"Thinking: {name}, {inline_model or spec.default_model or 'its default model'}. The words you mouth, what you "
            f"asked before and what the app in front shows (text, and sometimes a picture of its window) go to {name}.")


def run(film, one, held, eyes, typed=None) -> None:
    """typed: called after a tap, for a request that is typed."""
    while True:
        while not held():
            time.sleep(0.005)
        eyes.open()
        pressed = time.monotonic()
        take = film()
        if typed and time.monotonic() - pressed < TAP_SECONDS:
            typed()
        elif take is not None:
            one(take)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--participant", default=None)
    ap.add_argument("--act", action="store_true", help="really move the mouse and type")
    ap.add_argument("--replay", type=Path, metavar="VIDEO", help="read this video once instead of the camera")
    ap.add_argument("--no-planner", action="store_true",
                    help="no model at all: only known commands run, anything else is refused")
    ap.add_argument("--free-text", action="store_true",
                    help="with --no-planner: when no command fits, read freely; 'type ...' and 'search ... for ...' "
                         "run after you confirm the words")
    ap.add_argument("--more-commands", action="store_true",
                    help="let the lips pick from the opt-in set too (actions.EXTRA_*): more commands, more misreads")
    ap.add_argument("--save-takes", action="store_true",
                    help="keep the video of each request on this Mac, to review and tune on")
    ap.add_argument("--no-trust-checks", action="store_true",
                    help="fewer questions, less safe: do not ask before an unknown web address, before other apps' words or "
                         "the clipboard go into an unknown page, or before some Returns in a terminal")
    ap.add_argument("--ask", choices=ASK_LEVELS, default="",
                    help="how much it asks: strict (confirm every action), balanced (default trust checks), or relaxed")
    ap.add_argument("--block-app", action="append", default=[], metavar="APP",
                    help="never act in or switch to this app (repeatable)")
    ap.add_argument("--headless", action="store_true",
                    help="run directly in Terminal without launching the macOS status bar app")
    ap.add_argument("--app", action="store_true",
                    help="launch the macOS status bar app (default when run interactively in Terminal)")
    ap.add_argument("--setup", action="store_true",
                    help="open the provider chooser window on startup")
    ap.add_argument("--activate", action="store_true",
                    help="activate immediately when starting the macOS status bar app")
    a = ap.parse_args()
    from . import app as mac_app
    if mac_app.should_launch_app(a):
        raise SystemExit(mac_app.launch(mac_app.forward_flags(a)))
    from .settings import load_config
    if not a.participant:
        a.participant = str(load_config().get("participant") or "default")
    if not re.fullmatch(r"[\w-]+", a.participant):  # it names folders and files
        raise SystemExit("participant: letters, digits, - and _ only")
    if a.replay and a.act:
        raise SystemExit("--replay is always a dry run: leave out --act")
    take = None
    if a.replay:
        try:
            take = (*decode(a.replay.read_bytes()), None)
        except (OSError, ValueError) as e:
            raise SystemExit(f"{a.replay}: {e}")

    from .listen import Camera, TalkKey, film
    from .memory import Memory
    from .panel import Panel
    from .settings import open_brain, settings
    from .watch import Hands

    helper = None
    try:
        if not a.no_planner:
            chosen = settings()
            print(who_thinks(chosen), flush=True)
        with Panel() as panel:  # before the models, which take most of a minute to load
            if not a.no_planner:
                check_allowed(panel, a.act)
            panel.show("wait", *STARTING)
            ranker, helper = load_reader(in_use(a.participant))
        quick(ranker, helper, BEAM)
        ranker.commands = actions.vocabulary(a.more_commands)
        # The key first: it fails at once without permission, and the models take most of a minute.
        with (TalkKey() if take is None else nullcontext() as key, Panel() as panel,
              nullcontext(panel.show("wait", *STARTING)),  # the planner is started next, and is slow too
              (NoPlanner() if a.no_planner else open_brain(chosen=chosen)) as brain,
              ThreadPoolExecutor(1) as saving,  # leaving waits for the last take
              closing(Memory() if a.act else Memory(":memory:")) as memory):  # what a dry run would do was not done
            cfg_env = settings()
            ask_level = ("relaxed" if a.no_trust_checks else a.ask or cfg_env.get("SILENT_DIVE_ASK", "balanced")).lower()
            blocked = ",".join(part for part in (cfg_env.get("SILENT_DIVE_BLOCKED_APPS", ""), *a.block_app) if part)
            untrusted_local = (
                cfg_env["SILENT_DIVE_UNTRUSTED_LOCAL"].lower() not in ("0", "false", "no", "off")
                if "SILENT_DIVE_UNTRUSTED_LOCAL" in cfg_env else None
            )
            set_up(panel, cfg_env.get("SILENT_DIVE_SPEED", ""), MANNERS, ask_level, blocked, untrusted_local)
            trust_on = ask_level != "relaxed"
            hands = panel.hands = Hands() if a.act else None
            pool = ThreadPoolExecutor(1)  # one reading at a time: the models are shared
            session = datetime.now().strftime("%Y%m%d-%H%M")
            eyes = NoEyes() if a.no_planner else Eyes(panel, brain.chat)
            chat, early = brain.chat, lambda text: None  # noqa: E731
            from . import providers as _providers
            _brain_id, _ = _providers.parse_brain(chosen.get("SILENT_DIVE_BRAIN", "local")) if not a.no_planner else ("off", None)
            if not a.no_planner and not _providers.PROVIDERS[_brain_id].is_local:  # local servers do one thing at a time
                chat = Ahead(brain.chat)
                early = starter(chat, eyes, memory)
            wrong = [0.0, ""]  # when the last request went wrong, and its words
            decide = decider(ranker, helper, brain.chat, a.free_text, lambda: eyes.front, memory.recent, early, [].copy if a.no_planner else eyes.names)

            def show(state, title="", text=""):
                panel.show(state, f"Dry run. {title}" if state in ("act", "done") and not a.act else title, text)

            answering = [False]
            ref = [0]

            def one(take, words=""):
                ref[0] = key.presses if key else 0
                cancelled = lambda: (not answering[0] and bool(key) and key.presses != ref[0]) or bool(hands) and hands.stopped  # noqa: E731

                with hands or nullcontext():
                    outcome = handle(take, (lambda *_: words) if words else decide,
                                     doer(panel, chat, a.act, cancelled, pool, memory, not a.no_planner, trust_on),
                                     show, cancelled, pool, *["One moment"] * bool(words))
                read = outcome.pop("read")
                wrong[:] = time.monotonic(), "" if outcome["outcome"] == "done" else outcome["taken_for"] or words or read
                if a.save_takes and key and not words:
                    saving.submit(save, take, a.participant, session, outcome)
                end = time.monotonic() + TAP_SECONDS
                while key and key.held() and time.monotonic() < end:
                    time.sleep(0.01)  # a tap only cancels; still held after this, it is the next request

            def typed():
                before = key.presses
                words = wrong[1] if time.monotonic() - wrong[0] < RECENT_SECONDS else ""
                title = "Put it right, or type something else" if words else f"Type a request, such as {such_as(eyes.front)}"
                if words := panel.compose(title, words, cancelled=lambda: key.presses != before):
                    one(None, words)
                while key.held():  # the press that closed the box is not the next request
                    time.sleep(0.01)

            if a.no_planner:
                print("No planner: known commands only. Anything that needs a model is refused, not guessed.")
            if not trust_on:
                print("TRUST CHECKS OFF: text on the screen can talk the planner into sending what it sees to a website "
                      "without a question. Sending, deleting and paying still ask.")
            elif ask_level == "strict":
                print("STRICT ASKING: Silent Dive will ask before clicking, typing, or running commands.")
            if recipe.BLOCKED_APPS:
                print(f"BLOCKED APPS: {', '.join(sorted(recipe.BLOCKED_APPS))}")
            if a.act and a.no_planner:
                print("ACTING: shortcuts, apps and pages happen at once, in the app in front. Tap right Option to "
                      "cancel. Only what cannot be undone asks first.")
            elif a.act:
                print("ACTING: shortcuts, apps and pages happen at once, in the app in front. For the rest it types "
                      "and moves your real mouse. Tap right Option to cancel. Only what cannot be undone asks first.")
            else:
                print("Dry run: showing what would be done. Add --act to really do it.")
            if take:
                one(take)
                return
            with Tracker() as tracker, Camera() as camera:
                eyes.open()
                camera.ready()  # the light stays on from here; a no from macOS shows at the first press

                @contextmanager
                def in_prompt():
                    answering[0] = True
                    try:
                        yield
                    finally:
                        if key:
                            ref[0] = key.presses
                        answering[0] = False

                panel.on_prompt = in_prompt
                panel.mouth_reply = mouth_answerer(
                    key.held,
                    lambda show_fn: film(key.held, camera, tracker, show_fn, panel.lips),
                    ranker, helper, brain.chat, panel,
                )
                print("Hold right Option, mouth a request, let go. Tap it to type instead. Esc twice stops a task. Ctrl-C quits.", flush=True)
                if a.save_takes:
                    print("SAVING: the video of each request is kept on this Mac. When you are done, say what each one was: "
                          f"uv run python -m silent_dive.browse review {a.participant}", flush=True)
                panel.show("done", "Ready" if a.act else "Ready. Dry run: nothing is really done",
                           f"Try it: hold right ⌥, mouth “{FIRST}”, let go.\nTap right ⌥ to type, such as “help”" + ". Takes are saved" * a.save_takes)
                run(lambda: film(key.held, camera, tracker, show, panel.lips), one, key.held, eyes, typed)
    except KeyboardInterrupt:
        print("\nStopped.")
    except (ImportError, OSError, RuntimeError) as e:  # a missing client or model at start-up
        raise SystemExit(str(e))
    finally:
        if helper:
            for process in list((helper._processes or {}).values()):
                process.kill()  # it only reads, and waiting for it makes people press Ctrl-C again
            helper.shutdown(cancel_futures=True)


if __name__ == "__main__":
    main()
