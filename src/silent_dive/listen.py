"""Hold right Option in any app to be filmed."""

import ctypes
import threading
import time

import cv2
import numpy as np

RIGHT_OPTION = 61
MAX_SECONDS = 15
NO_PICTURE_SECONDS = 1

_cg = ctypes.CDLL("/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices")
_cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
_ptr, _TAP = ctypes.c_void_p, ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p)
for _f, _result, *_args in [
    (_cg.CGEventTapCreate, _ptr, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64, _TAP, _ptr),
    (_cg.CGEventTapEnable, None, _ptr, ctypes.c_bool),
    (_cg.CGEventGetIntegerValueField, ctypes.c_int64, _ptr, ctypes.c_uint32),
    (_cg.CGEventGetFlags, ctypes.c_uint64, _ptr),
    (_cf.CFMachPortCreateRunLoopSource, _ptr, _ptr, _ptr, ctypes.c_long),
    (_cf.CFRunLoopGetCurrent, _ptr),
    (_cf.CFRunLoopAddSource, None, _ptr, _ptr, _ptr),
    (_cf.CFRunLoopRun, None),
    (_cf.CFRunLoopStop, None, _ptr),
    (_cf.CFMachPortInvalidate, None, _ptr),
]:
    _f.restype, _f.argtypes = _result, _args
MODIFIER_CHANGED, KEYCODE = 12, 9  # kCGEventFlagsChanged, kCGKeyboardEventKeycode
RIGHT_OPTION_BIT = 0x40  # NX_DEVICERALTKEYMASK: the right one only, whatever the left one does


class TalkKey:
    """Right Option is ours inside the `with` block: we see it before other apps do, and they never see it.

    The tap is told about modifier keys only, never about letters, and passes on every one but right Option.
    """

    def __init__(self):
        self.down, self.presses = False, 0
        self._tap = self._loop = None
        self._ready = threading.Event()
        self._callback = _TAP(self._event)  # kept: macOS calls it for as long as the tap lives

    def held(self) -> bool:
        return self.down

    def _event(self, _proxy, kind, event, _info):
        if kind != MODIFIER_CHANGED:  # macOS turned the tap off, because we were slow for example
            self.down = False  # its release may have been missed
            _cg.CGEventTapEnable(self._tap, True)
            return event
        if _cg.CGEventGetIntegerValueField(event, KEYCODE) != RIGHT_OPTION:
            return event
        down = bool(_cg.CGEventGetFlags(event) & RIGHT_OPTION_BIT)
        self.presses += down and not self.down
        self.down = down
        return None

    def _run(self):
        # 0, 0, 0: where keys enter macOS, ahead of taps already there, and allowed to keep an event.
        self._tap = _cg.CGEventTapCreate(0, 0, 0, 1 << MODIFIER_CHANGED, self._callback, None)
        if self._tap:
            self._loop = _cf.CFRunLoopGetCurrent()
            source = _cf.CFMachPortCreateRunLoopSource(None, self._tap, 0)
            _cf.CFRunLoopAddSource(self._loop, source, _ptr.in_dll(_cf, "kCFRunLoopCommonModes"))
        self._ready.set()
        if self._tap:
            _cf.CFRunLoopRun()

    def __enter__(self):
        threading.Thread(target=self._run, name="talk-key", daemon=True).start()
        self._ready.wait()
        if not self._tap:
            raise RuntimeError("macOS did not let us read right Option. Turn on the app you run this from in System "
                               "Settings > Privacy & Security > Accessibility, then quit and reopen that app.")
        return self

    def __exit__(self, *_):
        _cf.CFMachPortInvalidate(self._tap)  # gives the key back to the other apps
        _cf.CFRunLoopStop(self._loop)


class Camera:
    """Open for the whole session, so filming starts at once. Frames are read only while the key is held."""

    def __init__(self, open_camera=lambda: cv2.VideoCapture(0)):
        self._open, self._camera = open_camera, None

    def ready(self) -> bool:
        """Opens it if it is not open yet. False when macOS says no; a later try may work."""
        if self._camera is None:
            self._camera = self._open()
        if not self._camera.isOpened():
            self.close()
        return self._camera is not None

    def read(self):
        return self._camera.read()

    def close(self) -> None:
        if self._camera is not None:
            self._camera.release()
            self._camera = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def film(held, camera, tracker, show=lambda *_: None):
    """(RGB frames, seconds, face points) from while the key is held, or None if no face was seen."""
    while not held():
        time.sleep(0.005)
    frames, times, points, problem = [], [], [], "I did not see your face. Hold the key until it says Go."
    if not camera.ready():
        problem = "The camera did not open. Allow it for this app if macOS asks, then try again."
    else:
        end = time.monotonic() + MAX_SECONDS
        last = time.monotonic()
        while held() and time.monotonic() < end:
            ok, bgr = camera.read()
            t = time.monotonic()
            if not ok:
                if t - last > NO_PICTURE_SECONDS:  # unplugged, or the Mac slept: open it afresh next time
                    camera.close()
                    frames, problem = [], "The camera stopped. Try again."
                    break
                time.sleep(0.01)
                continue
            last = t
            frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            face = tracker(frame, t)
            if not frames:
                if not np.isfinite(face).all():
                    continue
                print("GO", flush=True)
                show("go", "Listening", "Let go when you are done")
            frames.append(frame)
            times.append(t)
            points.append(face)
    if not frames:
        print(problem, flush=True)
        show("error", problem)
    elif held():
        show("think", "That is long enough. Let go of the key.")
    while held():  # a stuck key must not film again
        time.sleep(0.01)
    return (frames, [t - times[0] for t in times], points) if frames else None
