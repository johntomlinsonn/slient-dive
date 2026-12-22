"""The box in the notch (panel.swift): what is being thought and done, and a yes or no before anything that cannot be undone."""

import base64
import json
import queue
import shutil
import subprocess
import threading
from collections.abc import Callable
from pathlib import Path

from . import VENDOR

SOURCE = Path(__file__).with_name("panel.swift")
BINARY = VENDOR / "silent-dive-panel"


def build() -> Path:
    """The compiled panel; compiling takes about 15 s, the first time and after a change."""
    if not BINARY.exists() or BINARY.stat().st_mtime < SOURCE.stat().st_mtime:
        if not shutil.which("swiftc"):
            raise RuntimeError("The panel needs Apple's Swift compiler. Install it with: xcode-select --install")
        print("Building the panel (once)...", flush=True)
        fresh = BINARY.with_suffix(".new")  # a stopped build must not leave half a program behind
        done = subprocess.run(["swiftc", "-O", "-swift-version", "5", str(SOURCE), "-o", str(fresh)],
                              capture_output=True, text=True)
        if done.returncode:
            raise RuntimeError(f"The panel did not build:\n{done.stderr[-2000:]}")
        fresh.replace(BINARY)
    return BINARY


class Gone(RuntimeError):
    """The app is there, but that control is not, or it refused."""


class Panel:
    """One panel process, kept for the whole session so the box appears at once."""

    def __init__(self, argv: list[str] | None = None):
        # Its own session: Ctrl-C is for us, and it leaves when its input closes.
        self._proc = subprocess.Popen(argv or [str(build())], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                      start_new_session=True)
        self._answers: queue.Queue[str | None] = queue.Queue()
        self._writing, self._asking = threading.Lock(), threading.Lock()
        self._late = 0  # answers still to come for requests that were cancelled
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        for line in self._proc.stdout:
            self._answers.put(line.strip())
        self._answers.put(None)

    def show(self, state: str, title: str = "", text: str = "") -> None:
        """state: go, think, act, done, error or hide. text: a second, smaller line."""
        try:
            self._send(state=state, title=title, text=text)
        except OSError:  # it is gone; the terminal still says everything
            pass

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

    def ask(self, title: str, cancelled: Callable[[], bool] = lambda: False) -> bool:
        """Return or Esc in the box, however long that takes. cancelled counts as a no."""
        self._forget()
        self.show("ask", title)
        try:
            return self._answer(cancelled) == "yes"
        finally:
            self.show("hide")

    def front(self) -> Path:
        """The app in front; its name is .stem."""
        return Path(self._request(state="front"))

    def act(self, app: Path, strokes: list[list[int]] | None = None, text: str = "",
            cancelled: Callable[[], bool] = lambda: False, paste: bool = False) -> None:
        """Press keys or type in this app, once it is in front with a window. RuntimeError, and no key, when it is not.
        paste: the text goes in at once, through the clipboard, which then gets back what was on it."""
        answer = self._request(cancelled, state="act", app=str(app), strokes=strokes or [], text=text, paste=paste)
        if answer == "away":
            raise RuntimeError(f"{app.stem} did not come to the front, so nothing was typed")

    def read(self, app: Path, cancelled: Callable[[], bool] = lambda: False) -> dict:
        """The running app's state: app, title, menus and items. {} when cancelled."""
        answer = self._operate(app, "read", cancelled)
        return json.loads(answer) if answer else {}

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
        """{"role", "name"} of what is at x, y (0 to 1000 over the last shot), {} when unknown. Does nothing to the app."""
        answer = self._operate(app, "under", cancelled, x=x, y=y)
        return json.loads(answer) if answer else {}

    def at(self, app: Path, x: int, y: int, count: int = 1, cancelled: Callable[[], bool] = lambda: False) -> None:
        """Click that point of the last shot; count 2 is a double click."""
        self._operate(app, "at", cancelled, x=x, y=y, count=count)

    def drag(self, app: Path, x: int, y: int, x2: int, y2: int, cancelled: Callable[[], bool] = lambda: False) -> None:
        self._operate(app, "drag", cancelled, x=x, y=y, x2=x2, y2=y2)

    def scroll(self, app: Path, x: int, y: int, dy: int, cancelled: Callable[[], bool] = lambda: False) -> None:
        """dy in pixels, above 0 is down."""
        self._operate(app, "scroll", cancelled, x=x, y=y, dy=dy)

    def missing(self, screen: bool = True) -> list[str]:
        """The macOS permissions not given (Screen Recording only when screen). Only looks."""
        found = json.loads(self._request(state="missing") or "[]")
        return [name for name in found if screen or name != "Screen Recording"]

    def _operate(self, app: Path, state: str, cancelled: Callable[[], bool], **message) -> str:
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
            return answer

    def _forget(self) -> None:
        """Drop answers to earlier questions."""
        while not self._answers.empty():
            if self._answers.get() is None:
                self._answers.put(None)
                break
            self._late = max(0, self._late - 1)

    def _answer(self, cancelled: Callable[[], bool] = lambda: False) -> str:
        while not cancelled():
            try:
                answer = self._answers.get(timeout=0.03)
            except queue.Empty:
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
