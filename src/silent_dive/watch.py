"""The user's hands during a task: Esc twice stops it, and their mouse goes before ours.

It asks macOS two things, 25 times a second and only while a task runs: is Esc down, and where is the pointer. No other
key is looked at. That Freefall stopped at any touch of the mouse was a nuisance (AGENTS.md), so here a move only makes
us wait until it is over, and a nudge does not count.
"""

import contextlib
import ctypes
import math
import threading
import time

ESC, HARDWARE = 53, 1  # kCGEventSourceStateHIDSystemState
TWICE = 1.0  # seconds between the two presses
NUDGE = 12  # points
STILL = 0.6  # seconds without a move before we go on


class _Point(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]


def _mac():
    """(is Esc down, where the pointer is), as two functions."""
    cg = ctypes.CDLL("/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices")
    cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    cg.CGEventSourceKeyState.restype, cg.CGEventSourceKeyState.argtypes = ctypes.c_bool, [ctypes.c_int32, ctypes.c_uint16]
    cg.CGEventCreate.restype, cg.CGEventCreate.argtypes = ctypes.c_void_p, [ctypes.c_void_p]
    cg.CGEventGetLocation.restype, cg.CGEventGetLocation.argtypes = _Point, [ctypes.c_void_p]
    cf.CFRelease.restype, cf.CFRelease.argtypes = None, [ctypes.c_void_p]

    def pointer():
        event = cg.CGEventCreate(None)
        if not event:
            return 0.0, 0.0
        place = cg.CGEventGetLocation(event)
        cf.CFRelease(event)
        return place.x, place.y

    return lambda: cg.CGEventSourceKeyState(HARDWARE, ESC), pointer


class Hands:
    """`with hands:` around a task. stopped: Esc was pressed twice. Panel calls wait() before it does something."""

    def __init__(self, esc=None, pointer=None, clock=time.monotonic):
        if esc is None:
            esc, pointer = _mac()
        self._esc, self._pointer, self._clock = esc, pointer, clock
        self.stopped = False
        self._lock, self._over = threading.Lock(), threading.Event()
        self._ours = 0  # steps of ours that may move the pointer
        self._reset()

    def _reset(self):
        self._down, self._pressed, self._rest, self._moved = self._esc(), -math.inf, self._pointer(), -math.inf

    def look(self) -> None:
        """One look at the key and the pointer."""
        with self._lock:
            now, down = self._clock(), self._esc()
            if down and not self._down:
                self.stopped = self.stopped or now - self._pressed <= TWICE
                self._pressed = now
            self._down = down
            place = self._pointer()
            if self._ours:
                self._rest = place
            elif math.dist(place, self._rest) > NUDGE:
                self._rest, self._moved = place, now

    def busy(self) -> bool:
        """The user is moving the mouse, or did a moment ago."""
        return self._clock() - self._moved < STILL

    def wait(self, cancelled=lambda: False) -> bool:
        """Until the mouse is at rest. True when that took waiting: the screen may be another one now."""
        waited = False
        while self.busy() and not cancelled():
            waited = True
            time.sleep(0.03)
        return waited

    @contextlib.contextmanager
    def ours(self):
        """What moves the pointer in here is us."""
        with self._lock:
            self._ours += 1
        try:
            yield
        finally:
            with self._lock:
                self._ours -= 1
                self._rest = self._pointer()

    def _run(self, over):
        while not over.wait(0.04):
            self.look()

    def __enter__(self):
        self.stopped = False
        self._reset()
        self._over = threading.Event()
        threading.Thread(target=self._run, args=(self._over,), name="hands", daemon=True).start()
        return self

    def __exit__(self, *_):
        self._over.set()
