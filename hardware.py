"""Switch hardware is only opened by the explicit live entry points."""

import socket
import subprocess
import threading
import time
from collections import deque
from contextlib import ExitStack, contextmanager
from http.client import HTTPException
import cv2 as cv
import numpy as np

from bridge.hud import ROOT, Reader, selected, course_matches, known_race
from bridge.pabb2 import controller, report
from bridge.startup19 import Route
from bridge.course_map19 import CourseMap
from bridge.stream import HISTORY_INTERVAL_NS, LatestFrames, between
from bridge.switch_view import open_capture


MAX_FRAME_AGE_NS = 100_000_000
RACE_SCREENS = frozenset({"grid", "race", "resume", "restart", "retry"})
ORDER_SCREENS = frozenset({"controller_order", "usb_registered"})
START_SCREENS = {
    "auto": ORDER_SCREENS | RACE_SCREENS,
    "order": ORDER_SCREENS,
    "grid": frozenset({"grid"}),
    "resume": RACE_SCREENS,
}


class RecoverableRunError(IOError):
    """Live hardware or observation failure that permits a verified retry."""


class CaptureUnavailable(RecoverableRunError):
    pass


class NavigationTimeout(RecoverableRunError, RuntimeError):
    pass


class ControllerUnavailable(RecoverableRunError):
    pass


def controller_call(operation, *args, **kwargs):
    try:
        return operation(*args, **kwargs)
    except OSError as exc:
        raise ControllerUnavailable(str(exc)) from exc


def require_controller(board):
    if not board.ready or not controller_call(board.connected):
        raise ControllerUnavailable(
            "Switch USB disconnected or controller session lost"
        )


class Camera:
    """Consume only fresh images, discarding any backlog."""

    worker = None

    def __enter__(self):
        if self.worker is not None and self.worker.is_alive():
            raise CaptureUnavailable("Previous GC311G2 capture is still closing")
        self.worker = None
        self.frame = None
        self.history = deque(maxlen=32)
        self.error = None
        self.changed = threading.Condition()
        self.stop = threading.Event()
        self.last = 0
        try:
            with socket.create_connection(("127.0.0.1", 18765), timeout=0.2):
                pass
        except OSError:
            self.web = None
            try:
                self.cap = open_capture()
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                raise CaptureUnavailable(str(exc)) from exc
            self.worker = threading.Thread(target=self.receive, daemon=True)
            self.worker.start()
        else:
            try:
                self.web = LatestFrames().__enter__()
            except (OSError, HTTPException) as exc:
                raise CaptureUnavailable(str(exc)) from exc
        return self

    def receive(self):
        try:
            while not self.stop.is_set():
                ok, f = self.cap.read()
                stamp = time.perf_counter_ns()
                if not ok:
                    raise IOError("Video disconnected")
                with self.changed:
                    self.frame = stamp, f
                    if (
                        not self.history
                        or stamp - self.history[-1][0] >= HISTORY_INTERVAL_NS
                    ):
                        self.history.append(self.frame)
                    self.changed.notify_all()
        except Exception as exc:
            with self.changed:
                self.error = exc
                self.changed.notify_all()
        finally:
            self.cap.release()

    def next(self, after=0):
        end = time.monotonic() + 0.8
        while time.monotonic() < end:
            if self.web:
                try:
                    packet = self.web.next()
                except (OSError, HTTPException, ValueError, KeyError) as exc:
                    raise CaptureUnavailable(f"MJPEG stream: {exc}") from exc
                if packet is None:
                    continue
                _, (ts, _, _), jpg = packet
            else:
                with self.changed:
                    self.changed.wait_for(
                        lambda: self.error
                        or (self.frame and self.frame[0] > self.last),
                        0.15,
                    )
                    if self.error:
                        raise CaptureUnavailable(str(self.error)) from self.error
                    if not self.frame:
                        continue
                    ts, f = self.frame
            if ts is None or ts <= self.last:
                continue
            self.last = ts
            if ts < after:
                continue
            if not 0 <= time.perf_counter_ns() - ts < MAX_FRAME_AGE_NS:
                continue
            if self.web:
                try:
                    f = cv.imdecode(np.frombuffer(jpg, np.uint8), 1)
                except cv.error as exc:
                    raise CaptureUnavailable(f"Invalid MJPEG frame: {exc}") from exc
                if time.perf_counter_ns() - ts >= MAX_FRAME_AGE_NS:
                    continue
            if f is None or f.shape != (720, 1280, 3):
                raise CaptureUnavailable("Expected 1280x720 GC311G2 video")
            return ts, f
        raise CaptureUnavailable("No fresh capture within 800 ms")

    def recent_between(self, after, before, limit=2):
        """Return a few intermediate frames for visual checks, outside control."""
        if self.web:
            packets = self.web.recent_between(after, before, limit)
            return [
                (stamp, cv.imdecode(np.frombuffer(jpg, np.uint8), 1))
                for stamp, jpg in packets
            ]
        with self.changed:
            return between(self.history, after, before, limit)

    def __exit__(self, *args):
        self.stop.set()
        if self.web:
            self.web.__exit__(*args)
        else:
            self.worker.join(2)


@contextmanager
def connected():
    with ExitStack() as stack:
        board = controller_call(stack.enter_context, controller())
        require_controller(board)
        try:
            yield board
        except BaseException:
            if board.ready:
                try:
                    controller_call(board.release)
                except ControllerUnavailable:
                    pass
            raise
        else:
            if board.ready:
                controller_call(board.release)


class Navigator:
    def __init__(self, cam, folder):
        self.cam, self.folder = cam, folder
        self.recovery_screens = None
        self.recovery_timeout = 12
        self.reader = Reader()
        self.route = Route(ROOT / "startup19/route.json")
        self.map = CourseMap(ROOT / "startup19")
        self.grid = cv.imread(str(ROOT / "verified12.jpg"))
        self.pause = cv.imread(str(ROOT / "resume.jpg"))
        self.race = cv.imread(str(ROOT / "stopped.jpg"))

    def is_grid(self, f, hud):
        return (
            hud["cue"] == "running"
            and hud["lap"] == 1
            and cv.absdiff(cv.resize(f, (720, 405)), self.grid).mean() < 11
        )

    def identify(self, f, allowed):
        small = cv.resize(f, (720, 405))
        state = self.route.identify(small, allowed)
        if state:
            return state
        if "course_map" in allowed and self.map.matches(small):
            return "course_map"
        if "retry" in allowed and selected(small):
            return "retry"
        hud = self.reader.observe(f)
        if self.is_grid(f, hud):
            return "grid"
        if hud["cue"] == "pause" and course_matches(f, self.pause):
            return hud["menu"]
        # Restart-only recognition tolerates one poor digit. It cannot
        # authorize a driving action or supply a reward.
        if hud["cue"] in ("running", "unknown") and known_race(
            f, hud, self.reader.vision, self.race
        ):
            return "race"
        return "unknown"

    def stable(self, allowed, timeout=6):
        end = time.monotonic() + timeout
        previous, name, f = None, "unknown", None
        count = 0
        while time.monotonic() < end:
            ts, f = self.cam.next()
            name = self.identify(f, allowed)
            if name in allowed and 0 <= time.perf_counter_ns() - ts < MAX_FRAME_AGE_NS:
                count = count + 1 if name == previous else 1
                if count >= 3:
                    self.last = f
                    return name
                previous = name
            else:
                previous, count = None, 0
        # Preserve the frame that caused each failure, including across reruns.
        path = self.folder / f"unknown_screen_{time.time_ns()}.jpg"
        if f is None:
            raise NavigationTimeout(f"No frame for {sorted(allowed)}. Input stopped.")
        cv.imwrite(str(path), f)
        hud = self.reader.observe(f)
        raise NavigationTimeout(
            f"Screen {name}, expected {sorted(allowed)}. "
            f"HUD {hud['cue']}, lap={hud['lap']}, timer_ms={hud['timer_ms']}. "
            f"Input stopped. See {path}"
        )

    def prepare(self, board, start):
        self.navigate(board, START_SCREENS[start])

    def navigate(self, board, allowed, timeout=10):
        home_left_moves = 0
        for _ in range(64):
            state = self.stable(allowed, timeout)
            print("Screen", state, flush=True)
            if state == "grid":
                self.recovery_screens = None
                return
            require_controller(board)
            # Repeat validation on fresh frames immediately before each pulse.
            if state == "course_map":
                state = self.stable({"course_map", "course_selected"})
            else:
                self.stable({state})
            timeout = 35
            source = state
            if state in self.route.steps:
                allowed = set(self.route.steps[state]["next"])
                if state in ("home_world", "user_selected", "game_title", "game_main"):
                    allowed.update(
                        (
                            "game_main",
                            "game_multi_up",
                            "game_single",
                            "single_survival",
                            "single_time_trial",
                            "single_vs_up",
                        )
                    )
                    timeout = 90
                if state == "start_confirm":
                    timeout = 90
                emit = self.route.emit, (state, board), {}
            elif state == "home_move_left":
                if home_left_moves >= 3:
                    raise NavigationTimeout(
                        "Could not reach the leftmost HOME game tile"
                    )
                home_left_moves += 1
                allowed = {"home_move_left", "home_world"}
                emit = board.pulse, (150,), {"dpad": 6}
            elif state == "course_map":
                allowed = {"course_map", "course_selected"}
                emit = (
                    board.pulse,
                    (),
                    self.map.action(cv.resize(self.last, (720, 405))),
                )
            elif state == "race":
                allowed = {"resume", "restart"}
                emit = self.pause_once, (board,), {}
            elif state == "resume":
                allowed = {"restart"}
                emit = board.pulse, (65,), {"dpad": 4}
            elif state in ("restart", "retry"):
                allowed = {"grid"}
                emit = board.pulse, (80, ["A"]), {}
            else:
                raise RuntimeError("Unexpected navigation state")
            # An interrupted pulse may have reached the console. Recover by
            # observing its successors before considering the original screen.
            self.recovery_screens = frozenset(allowed)
            self.recovery_source = source
            self.recovery_timeout = timeout
            operation, args, kwargs = emit
            controller_call(operation, *args, **kwargs)
            time.sleep(0.35)
        raise NavigationTimeout("Navigation limit exceeded")

    def recovery_entry(self, default):
        if self.recovery_screens is None:
            return default, 12
        try:
            self.stable(self.recovery_screens, timeout=self.recovery_timeout)
        except NavigationTimeout:
            # A report that did not advance may be retried only after seeing
            # the original screen still present.
            return {self.recovery_source}, 6
        return self.recovery_screens, self.recovery_timeout

    @staticmethod
    def pause_once(board):
        # PLUS exists only in the verified menu path, never in the action set.
        cmd = bytearray(report(65))
        cmd[3] = 2
        board._command(bytes(cmd))
        board.release()

    def restart(self, board):
        # Safe only after a verified race. A car can still be on the grid.
        state = self.stable(RACE_SCREENS, 12)
        print("Restart source", state, flush=True)
        if state in ("race", "grid"):
            require_controller(board)
            self.stable({state})
            self.recovery_screens = frozenset({"resume", "restart"})
            self.recovery_source = state
            self.recovery_timeout = 10
            controller_call(self.pause_once, board)
            self.navigate(board, self.recovery_screens)
        else:
            self.navigate(board, {state})
