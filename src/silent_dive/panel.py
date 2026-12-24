"""The box in the notch (panel.swift): what is being thought and done, and a yes or no before anything that cannot be undone."""

import base64
import contextlib
import json
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path

from . import VENDOR

SOURCE = Path(__file__).with_name("panel.swift")
UI = SOURCE.with_name("ui")  # the designs
BINARY = VENDOR / "silent-dive-panel"


def compiled(*options: str) -> subprocess.CompletedProcess:
    with tempfile.TemporaryDirectory() as folder:
        # Of several files, Swift runs only the one called main.swift.
        main = shutil.copy(SOURCE, Path(folder) / "main.swift")
        return subprocess.run(["swiftc", "-swift-version", "5", str(main), *map(str, sorted(UI.glob("*.swift"))), *options],
                              capture_output=True, text=True)


def build() -> Path:
    """The compiled panel; compiling takes about 15 s, the first time and after a change."""
    if bundled := os.environ.get("SILENT_DIVE_PANEL"):
        return Path(bundled)
    newest = max(s.stat().st_mtime for s in [SOURCE, *UI.glob("*.swift")])
    if not BINARY.exists() or BINARY.stat().st_mtime < newest:
        if not shutil.which("swiftc"):
            raise RuntimeError("The panel needs Apple's Swift compiler. Install it with: xcode-select --install")
        print("Building the panel (once)...", flush=True)
        fresh = BINARY.with_suffix(".new")  # a stopped build must not leave half a program behind
        done = compiled("-O", "-o", str(fresh))
        if done.returncode:
            raise RuntimeError(f"The panel did not build:\n{done.stderr[-2000:]}")
        fresh.replace(BINARY)
    return BINARY


class Gone(RuntimeError):
    """The app is there, but that control is not, or it refused."""


class Moved(Gone):
    """The user was using the mouse, so the screen may be another one now. Nothing was done."""


ACTS = {"act", "menu", "click", "set", "at", "right", "hover", "drag", "stroke", "scroll"}  # what the user's own hands go before


class Panel:
    """One panel process, kept for the whole session so the box appears at once."""

    def __init__(self, argv: list[str] | None = None):
        # Its own session: Ctrl-C is for us, and it leaves when its input closes.
        self._proc = subprocess.Popen(argv or [str(build())], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                      start_new_session=True)
        self._answers: queue.Queue[str | None] = queue.Queue()
        self._writing, self._asking = threading.Lock(), threading.Lock()
        self.hands = None  # watch.Hands, when the user's mouse goes first
        self.slowly = 0.0  # seconds a circle shows where it will click, before it does
        self.on_prompt = None  # optional context manager factory while waiting for a bubble reply
        self.mouth_reply = None  # optional (kind, title, cancelled) -> str | None when user holds right Option
        self._late = 0  # answers still to come for requests that were cancelled
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        for line in self._proc.stdout:
            self._answers.put(line.strip())
        self._answers.put(None)

    def show(self, state: str, title: str = "", text: str = "", note: str = "") -> None:
        """state: wait, go, lost, think, act, done, stop, error or hide. text: a second, smaller line."""
        try:
            payload = {"state": state, "title": title, "text": text}
            if note:
                payload["note"] = note
            self._send(**payload)
        except OSError:  # it is gone; the terminal still says everything
            pass

    def lips(self, openness: float) -> None:
        """One more bar beside "Listening", 0 to 1 high: they move with the user's mouth."""
        with contextlib.suppress(OSError):
            self._send(state="lips", n=round(openness * 100))

    def press(self, kind: str, what: list[list[int]] | str) -> None:
        """Press keys in the app in front. kind: keys, media, or type with the text."""
        try:
            self._send(state=kind, **{"text" if kind == "type" else "strokes": what})
        except OSError as e:
            raise RuntimeError("the panel closed") from e

    def _send(self, **message) -> None:
        with self._writing:
            self._proc.stdin.write(json.dumps(message) + "\n")
            self._proc.stdin.flush()

    def ask(self, title: str, text: str = "", cancelled: Callable[[], bool] = lambda: False) -> bool:
        """Return, Esc, click, or mouthed yes/no in the box, however long that takes. cancelled counts as a no."""
        ctx = self.on_prompt() if self.on_prompt else contextlib.nullcontext()
        with ctx:
            self._forget()
            self.show("ask", title, text)
            try:
                return self._answer(cancelled, prompt=("ask", title)) == "yes"
            finally:
                self.show("hide")

    def compose(self, title: str = "Type a request", words: str = "", cancelled: Callable[[], bool] = lambda: False,
                note: str = "") -> str:
        """What the user types or mouths in the box, "" when they press Esc. words: there already, selected, to put right or replace."""
        is_question = bool(note) or title.rstrip().endswith("?")
        ctx = self.on_prompt() if (is_question and self.on_prompt) else contextlib.nullcontext()
        with self._asking, ctx:  # as ask: a cancelled one is closed without an answer, so none is waited for later
            self._forget()
            self.show("compose", title, words, note=note)
            try:
                answer = self._answer(cancelled, prompt=("compose", title) if is_question else None)
            finally:
                self.show("hide")
        return answer.removeprefix("typed ").strip() if answer.startswith("typed ") else ""

    def ring(self, app: Path, text: str, n: int | None = None, x: int | None = None, y: int | None = None,
             seconds: float = 8, cancelled: Callable[[], bool] = lambda: False) -> None:
        """A circle with words around item n of the last read, or x, y of the last shot. Clicks go through it."""
        place = {"n": n} if n is not None else {"x": x, "y": y}
        self._operate(app, "ring", cancelled, text=text, seconds=seconds, **place)

    def draw(self, shapes: list[dict], over: Path | None = None, into: Path | None = None,
             cancelled: Callable[[], bool] = lambda: False) -> None:
        """Shapes (sketch.parse) on the screen until they are cleared; clicks go through them. over: places are those of
        this app's last shot, else of a square in the middle. into: pasted into this app as a picture instead."""
        if into:
            self._after_user(into, cancelled)
            if not cancelled() and self._request(cancelled, state="act", app=str(into), shapes=shapes) == "away":
                raise RuntimeError(f"{into.stem} did not come to the front, so nothing was drawn")
        elif self._request(cancelled, state="draw", shapes=shapes, text=str(over or "")) == "gone":
            raise Gone("The window has changed, so nothing was drawn")

    def drawn(self) -> bool:
        """Whether a drawing is on the screen: the user can close it."""
        return self._request(state="drawn") == "yes"

    def wipe(self) -> None:
        self._request(state="wipe")

    def front(self) -> Path:
        """The app in front; its name is .stem."""
        return Path(self._request(state="front"))

    def act(self, app: Path, strokes: list[list[int]] | None = None, text: str = "",
            cancelled: Callable[[], bool] = lambda: False, paste: bool = False) -> None:
        """Press keys or type in this app, once it is in front with a window. RuntimeError, and no key, when it is not.
        paste: the text goes in at once, through the clipboard, which then gets back what was on it."""
        self._after_user(app, cancelled)
        if cancelled():
            return
        answer = self._request(cancelled, state="act", app=str(app), strokes=strokes or [], text=text, paste=paste)
        if answer == "away":
            raise RuntimeError(f"{app.stem} did not come to the front, so nothing was typed")
        if answer == "gone":
            raise Gone("This keyboard layout has no key for that shortcut, so nothing was pressed")

    def read(self, app: Path, cancelled: Callable[[], bool] = lambda: False) -> dict:
        """The running app's state: app, title, menus and items. {} when cancelled."""
        answer = self._operate(app, "read", cancelled)
        return json.loads(answer) if answer else {}

    def settle(self, app: Path, seconds: float, writing: bool = False, cancelled: Callable[[], bool] = lambda: False) -> None:
        """Wait until the last step shows and the app is at rest, this long at most. writing: and the keyboard is in a text."""
        self._request(cancelled, state="settle", app=str(app), seconds=seconds, n=int(writing))

    def menu(self, app: Path, path: str, cancelled: Callable[[], bool] = lambda: False) -> None:
        """Press a menu item, as listed by read."""
        self._operate(app, "menu", cancelled, text=path)

    def click(self, app: Path, n: int, count: int = 1, cancelled: Callable[[], bool] = lambda: False) -> None:
        """Click item n of the last read; count 2 is a double click."""
        self._operate(app, "click", cancelled, n=n, count=count)

    def set_text(self, app: Path, n: int, text: str, cancelled: Callable[[], bool] = lambda: False) -> None:
        """Replace the text of field n of the last read."""
        self._operate(app, "set", cancelled, n=n, text=text)

    def shot(self, app: Path, cancelled: Callable[[], bool] = lambda: False) -> bytes:
        """A JPEG of the app's front window only, b"" when cancelled. The pointing calls below are over this picture."""
        answer = self._request(cancelled, state="shot", app=str(app))
        if answer == "denied":
            raise RuntimeError("macOS has not allowed Screen Recording. Allow it for your terminal in System Settings > "
                               "Privacy & Security > Screen Recording, then start again")
        if answer == "away":
            raise RuntimeError(f"{app.stem} has no window on screen, so there is nothing to look at")
        if answer == "late":
            raise RuntimeError(f"The picture of {app.stem} took too long")
        return base64.b64decode(answer)

    def under(self, app: Path, x: int, y: int, cancelled: Callable[[], bool] = lambda: False) -> dict:
        """{"role", "name", "page": whether a web page made it} of what is at x, y (0 to 1000 over the last shot), {} when unknown. Does nothing to the app."""
        answer = self._operate(app, "under", cancelled, x=x, y=y)
        return json.loads(answer) if answer else {}

    def at(self, app: Path, x: int, y: int, count: int = 1, cancelled: Callable[[], bool] = lambda: False) -> None:
        """Click that point of the last shot; count 2 is a double click."""
        self._operate(app, "at", cancelled, x=x, y=y, count=count)

    def right(self, app: Path, x: int, y: int, cancelled: Callable[[], bool] = lambda: False) -> None:
        """Right-click that point of the last shot."""
        self._operate(app, "right", cancelled, x=x, y=y)

    def hover(self, app: Path, x: int, y: int, cancelled: Callable[[], bool] = lambda: False) -> None:
        """Rest the pointer on that point of the last shot. It goes back to the user's place with the next real click."""
        self._operate(app, "hover", cancelled, x=x, y=y)

    def drag(self, app: Path, x: int, y: int, x2: int, y2: int, cancelled: Callable[[], bool] = lambda: False) -> None:
        self._operate(app, "drag", cancelled, x=x, y=y, x2=x2, y2=y2)

    def stroke(self, app: Path, points: list[float], cancelled: Callable[[], bool] = lambda: False) -> None:
        """One line with the button down, through x y x y ..."""
        self._operate(app, "stroke", cancelled, path=points)

    def scroll(self, app: Path, x: int, y: int, dy: int, cancelled: Callable[[], bool] = lambda: False) -> None:
        """dy in pixels, above 0 is down."""
        self._operate(app, "scroll", cancelled, x=x, y=y, dy=dy)

    def missing(self, screen: bool = True) -> list[str]:
        """The macOS permissions not given (Screen Recording only when screen). Only looks."""
        found = json.loads(self._request(state="missing") or "[]")
        return [name for name in found if screen or name != "Screen Recording"]

    def _after_user(self, app: Path, cancelled: Callable[[], bool]) -> None:
        if self.hands and self.hands.busy():
            self.show("think", "Your turn", "I go on when the mouse is still")
            if self.hands.wait(cancelled) and not cancelled():
                raise Moved(f"You used the mouse, so nothing was done in {app.stem}")

    def _operate(self, app: Path, state: str, cancelled: Callable[[], bool], **message) -> str:
        if state in ACTS:
            if self.slowly and state in ("click", "at", "right"):
                place = {k: message[k] for k in ("n", "x", "y") if k in message}
                self._request(cancelled, state="ring", app=str(app), text="", seconds=self.slowly, **place)
                end = time.monotonic() + self.slowly
                while time.monotonic() < end and not cancelled():
                    time.sleep(0.02)
            self._after_user(app, cancelled)
            if cancelled():
                return ""
            with self.hands.ours() if self.hands else contextlib.nullcontext():
                answer = self._request(cancelled, state=state, app=str(app), **message)
        else:
            answer = self._request(cancelled, state=state, app=str(app), **message)
        if answer == "away":
            raise RuntimeError(f"{app.stem} is not running or not in front, so nothing was done")
        if answer == "gone":
            raise Gone(f"That is no longer there in {app.stem}, or it refused, so nothing was done")
        return answer

    def _request(self, cancelled: Callable[[], bool] = lambda: False, **message) -> str:
        """Send and wait for the one line that answers it; "" when cancelled. One at a time, from any thread."""
        with self._asking:
            self._forget()
            try:
                self._send(**message)
            except OSError as e:
                raise RuntimeError("the panel closed") from e
            answer = self._answer(cancelled)
            while answer and self._late:  # that was the answer to a request given up on
                self._late -= 1
                answer = self._answer(cancelled)
            if not answer:
                self._late += 1
                with contextlib.suppress(OSError):
                    self._send(state="drop")  # or it would still press the keys once the app comes to the front
            return answer

    def _forget(self) -> None:
        """Drop answers to earlier questions."""
        while not self._answers.empty():
            if self._answers.get() is None:
                self._answers.put(None)
                break
            self._late = max(0, self._late - 1)

    def _answer(self, cancelled: Callable[[], bool] = lambda: False,
                prompt: tuple[str, str] | None = None) -> str:
        while not cancelled():
            try:
                answer = self._answers.get(timeout=0.03)
            except queue.Empty:
                if prompt and self.mouth_reply and (spoken := self.mouth_reply(*prompt, cancelled)):
                    return spoken
                continue
            if answer is None:
                self._answers.put(None)  # still gone the next time
                raise RuntimeError("the panel closed")
            return answer
        return ""

    def close(self) -> None:
        try:
            self._proc.stdin.close()
        except OSError:
            pass
        try:
            self._proc.wait(2)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
