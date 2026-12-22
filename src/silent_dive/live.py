"""Hold right Option in any app, mouth a request, let go: it happens. Press the key again to cancel. Ctrl-C quits.

    uv run python -m silent_dive.live --participant p1 [--act] [--more-commands] [--free-text] [--save-takes] [--replay VIDEO]

Without --act it only shows what it would do. --replay reads one saved video instead of the camera, never acting.
--save-takes keeps what was filmed, on this Mac, for `silent_dive.browse review` and then tuning.
"""

import argparse
import re
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import closing, nullcontext
from datetime import datetime
from pathlib import Path

import numpy as np

from . import RECORDINGS, UNREVIEWED, actions, recipe
from .clip import save_clip
from .intent import resolve
from .memory import forgets_all
from .serve import decode
from .track import Tracker
from .web import closest, load_reader, mouth, readings

TAP_SECONDS = 0.35
RECENT_SECONDS = 120  # a request that went wrong is said again about this soon


def finished(job, cancelled) -> bool:
    """Wait for a job on the side, so a cancel frees the user at once: a model cannot be stopped halfway."""
    while not wait([job], 0.02).done:
        if cancelled():
            return False
    return not cancelled()


def handle(take, decide, do, show, cancelled, pool) -> dict:
    """One take, from key release (now) to the outcome, which it returns. Errors are shown and printed, never raised.

    decide(take, think) -> the request or None, do(request, think) -> (status, what to say). think(text) tells the user what is going on. cancelled() is true once the user has
    pressed the key again.
    """
    released = time.perf_counter()
    since = lambda: f"{time.perf_counter() - released:.1f} s"  # noqa: E731
    state = ["think", "Reading your lips"]
    out = {"taken_for": None, "outcome": "failed"}

    def think(text):
        if not cancelled():  # a cancelled reading goes on for a moment, but says nothing more
            show(*state, text)

    def drop():
        print(f"Cancelled ({since()})", flush=True)
        show("error", "Cancelled")
        return out | {"outcome": "cancelled"}

    think("")
    try:
        reading = pool.submit(decide, take, think)
        if not finished(reading, cancelled):
            return drop()
        request = reading.result()
        if request is None:
            print(f"Nothing done ({since()})", flush=True)
            show("error", "I did not get that", "Hold right ⌥ and say it again")
            return out | {"outcome": "not understood"}
        out["taken_for"] = request
        print(f"Understood: {request} ({since()} after the key)", flush=True)
        state[:] = ["act", request[:1].upper() + request[1:]]
        think("")
        status, said = do(request, think)
        if status == "cancelled":
            return drop()
        print(f"{status}: {said} ({since()})", flush=True)
        show("done" if status == "done" else "error", said or request)
        return out | {"outcome": status}
    except ValueError as e:  # nothing to read; the message is for the user
        print(e, flush=True)
        show("error", str(e))
    except Exception as e:  # a failed request must not end the session
        print(f"Failed: {type(e).__name__}: {e}", flush=True)
        show("error", str(e))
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


def decider(ranker, helper, chat, free_text=False, front=lambda: "", ended=list):
    """(take, think) -> request: the lips against every known command, and the AI only when none of them fits.
    front(): the app and window in front, which tells the AI what odd words may be. ended(): Memory.recent, how the last
    requests went: one that was cancelled or corrected was a wrong guess."""
    recent = deque(maxlen=3)  # (when, what was read, what it was taken for)

    def context():
        how = {task["taken_for"]: task["ended"] for task in ended()}
        said = [{"read": read, "taken_for": taken} | ({"ended": how[taken]} if taken in how else {})
                for when, read, taken in recent if time.monotonic() - when < RECENT_SECONDS]
        return {k: v for k, v in (("in_front", front()), ("recent", said)) if v}

    def decide(take, think):
        start = time.perf_counter()
        frames, times, points = take
        times = np.asarray(times) - times[0]  # the camera's clock does not start at 0, which reading expects
        crops = mouth(np.asarray(frames), times, None if points is None else np.asarray(points))
        commands, sure = closest(ranker, crops, helper, meaning=lambda c: actions.find(c) or c)
        print(f"Closest: {commands[:5]}, {'sure' if sure else 'not sure'} ({time.perf_counter() - start:.1f} s)", flush=True)

        texts = []

        def free():
            texts[:] = readings(ranker, crops, helper)
            print(f"The lips said something like: {texts[:3]} ({time.perf_counter() - start:.1f} s)", flush=True)
            if texts:
                think(f"Looks like “{texts[0]}”. Working out what you meant")
            return texts

        if chat is NoPlanner.chat:  # no model to hand the free reading to: spend seconds on it only if asked
            if sure or not free_text:
                return commands[0] if sure else None
            return written(free())
        request = resolve(commands, sure, free, chat, context)
        recent.append((time.monotonic(), texts[0] if texts else commands[0], request))
        return request

    return decide


class Eyes:
    """Reads the app in front while the user is still speaking, and has the model read it too: later that costs seconds."""

    def __init__(self, panel, chat):
        self.panel, self.chat, self.pool, self.last = panel, chat, ThreadPoolExecutor(1), None
        self.front = ""  # the app and its window, empty until they are read

    def open(self) -> None:
        self.front = ""  # what was in front for the last request may not be now
        if not self.last or self.last.done():
            self.last = self.pool.submit(self._read)

    def _read(self) -> None:
        try:
            here, state = recipe.look_at(self.panel)
            self.front = f"{here.stem}: {state['title'][:100]}" if state else here.stem
            recipe.warm(here.stem, state, self.chat)
        except (OSError, RuntimeError, ValueError) as e:  # it only saves time
            print(f"Not read in advance: {e}", flush=True)


class NoPlanner:
    """--no-planner: no model at all. Known commands still run; a request that needs a model is refused."""

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    @staticmethod
    def chat(*_):
        raise RuntimeError("no planner")  # intent.guesses goes on without a model


class NoEyes:
    front = ""

    def open(self) -> None:
        pass


def doer(panel, chat, acting, cancelled, pool, memory, has_planner=True):
    """(request, think) -> (status, what to say): a known command at once, else steps from what the app lists or, when it
    lists nothing, from a picture of its window. Every request is remembered, so that the next one can lean on it."""
    def do(request, think):
        ask = lambda why: panel.ask(why, cancelled=cancelled)  # noqa: E731
        if forgets_all(request) and acting and not ask("Forget everything I remember?"):  # lips are misread
            return "cancelled", ""
        if told := memory.command(request):
            return "done", told
        action = actions.find(request)
        if action and action.kind == "say":
            return "done", actions.do(action, panel.press)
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
            if action and recipe.fits(action, request, state):
                if acting and actions.needs_yes(request) and not ask(f"{request[:1].upper()}{request[1:]}?"):
                    return ended("cancelled")
                return ended("done", actions.do(action, panel.press) if acting else f"Would do: {request}")
            if not has_planner:
                return ended("failed", "That needs the planner. Start again without --no-planner.")
            think("Working out the steps")
            if acting:
                job = pool.submit(recipe.work, request, here, state, panel, chat, think, cancelled, ask, memory, task)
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
    from .settings import BRAINS

    name = chosen.get("SILENT_DIVE_BRAIN", "local").lower()
    if name not in BRAINS:
        raise RuntimeError(f"SILENT_DIVE_BRAIN in .env is not one of {', '.join(BRAINS)}")
    if name == "openrouter" and not chosen.get("OPENROUTER_API_KEY"):
        raise RuntimeError("OPENROUTER_API_KEY is empty: put your key in .env (see .env.example)")
    if name == "local":
        return "Thinking: local. Everything stays on this Mac."
    return (f"Thinking: {name}, {chosen.get('SILENT_DIVE_MODEL') or 'its default model'}. The words you mouth, what you "
            f"asked before and what the app in front shows (text, and sometimes a picture of its window) go to {name}.")


def run(film, one, held, eyes) -> None:
    while True:
        while not held():
            time.sleep(0.005)
        eyes.open()
        take = film()
        if take is not None:
            one(take)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--participant", required=True)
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
    a = ap.parse_args()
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

    helper = None
    try:
        if not a.no_planner:
            chosen = settings()
            print(who_thinks(chosen), flush=True)
            with Panel() as panel:  # before the models, which take most of a minute to load
                check_allowed(panel, a.act)
        ranker, helper = load_reader(a.participant)
        ranker.commands = actions.vocabulary(a.more_commands)
        # The key first: it fails at once without permission, and the models take most of a minute.
        with (TalkKey() if take is None else nullcontext() as key, Panel() as panel,
              (NoPlanner() if a.no_planner else open_brain(chosen=chosen)) as brain,
              ThreadPoolExecutor(1) as saving,  # leaving waits for the last take
              closing(Memory() if a.act else Memory(":memory:")) as memory):  # what a dry run would do was not done
            pool = ThreadPoolExecutor(1)  # one reading at a time: the models are shared
            session = datetime.now().strftime("%Y%m%d-%H%M")
            eyes = NoEyes() if a.no_planner else Eyes(panel, brain.chat)
            decide = decider(ranker, helper, brain.chat, a.free_text, lambda: eyes.front, memory.recent)

            def show(state, title="", text=""):
                panel.show(state, f"Dry run. {title}" if state == "done" and not a.act else title, text)

            def one(take):
                before = key.presses if key else 0
                cancelled = lambda: bool(key) and key.presses != before  # noqa: E731

                outcome = handle(take, decide, doer(panel, brain.chat, a.act, cancelled, pool, memory, not a.no_planner),
                                 show, cancelled, pool)
                if a.save_takes and key:
                    saving.submit(save, take, a.participant, session, outcome)
                end = time.monotonic() + TAP_SECONDS
                while key and key.held() and time.monotonic() < end:
                    time.sleep(0.01)  # a tap only cancels; still held after this, it is the next request

            if a.no_planner:
                print("No planner: known commands only. Anything that needs a model is refused, not guessed.")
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
                print("Hold right Option, mouth a request, let go. Ctrl-C quits.", flush=True)
                if a.save_takes:
                    print("SAVING: the video of each request is kept on this Mac. When you are done, say what each one was: "
                          f"uv run python -m silent_dive.browse review {a.participant}", flush=True)
                show("done", "Ready", "Hold right ⌥, mouth a request, let go" + ". Takes are saved" * a.save_takes)
                run(lambda: film(key.held, camera, tracker, show), one, key.held, eyes)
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
