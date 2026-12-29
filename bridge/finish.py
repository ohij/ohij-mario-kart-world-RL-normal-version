"""Fail-closed three-lap record verification. No controller access."""

import cv2 as cv
from .hud import ROOT

TEMPLATE = ROOT / "results20.png"


def finish_patch(frame):
    # Fixed menu text; exclude the moving course background.
    return cv.cvtColor(cv.resize(frame, (720, 405))[88:320, 460:610], cv.COLOR_BGR2GRAY)


class Race:
    def __init__(self):
        self.laps = []
        self.pending = None
        self.count = 0
        self.last_ms = None
        self.freeze = None
        self.last_t = None
        self.final_entry = None
        self.frozen = None
        self.events = []
        self.menu_count = 0
        self.reset_count = 0

    def update(self, o, t, banner=False):
        if self.last_t is not None and (t <= self.last_t or t - self.last_t > 0.5):
            self.pending = None
            self.count = 0
            self.freeze = None
            self.frozen = None
            self.menu_count = 0
        self.last_t = t
        if o.get("cue") in ("pause", "loading", "ready", "count3", "count2", "count1"):
            self.frozen = None
            self.freeze = None
            self.menu_count = 0
        self.menu_count = self.menu_count + 1 if banner else 0
        if self.menu_count >= 3 and self.frozen is not None:
            ms, stamp = self.frozen
            if 0 <= t - stamp <= 15:
                return dict(
                    verified=True,
                    laps=list(self.laps),
                    timer_ms=ms,
                    evidence="ordered-laps+frozen-HUD+results-menu-v0209",
                    menu_frames=self.menu_count,
                    events=list(self.events),
                )
        ms, lap = o.get("timer_ms"), o.get("lap")
        valid = (
            isinstance(ms, int)
            and 0 < ms < 600000
            and o.get("digit_error", 1) <= 0.135
            and lap in (1, 2, 3)
            and o.get("cue") not in ("pause", "loading")
        )
        if not valid:
            self.freeze = None
            self.pending = None
            self.count = 0
            return None
        # Sustained timer reset is a new attempt, not evidence carried from an
        # earlier lap. One OCR outlier cannot erase a valid run.
        reset = self.last_ms is not None and ms < self.last_ms - 1500
        self.reset_count = self.reset_count + 1 if reset else 0
        if reset:
            self.frozen = None
            if self.reset_count >= 3:
                self.events.append(dict(t=t, event="timer_reset", timer_ms=ms))
                self.laps = []
                self.final_entry = None
                self.last_ms = ms
                self.pending = None
                self.count = 0
                self.reset_count = 0
            return None
        if self.pending != lap:
            self.pending, self.count = lap, 0
        self.count += 1
        if self.count >= 3 and lap == len(self.laps) + 1:
            self.laps.append(lap)
            self.events.append(dict(t=t, event="lap", lap=lap, timer_ms=ms))
            if lap == 3:
                self.final_entry = ms
        if self.last_ms is not None and (ms < self.last_ms or ms - self.last_ms > 1500):
            self.freeze = None
            self.last_ms = ms
            return None
        if (
            self.laps == [1, 2, 3]
            and lap == 3
            and self.final_entry is not None
            and ms > self.final_entry + 3000
        ):
            if ms != self.last_ms or self.freeze is None:
                self.freeze = t
            if t - self.freeze >= 1:
                self.frozen = (ms, t)
        else:
            self.freeze = None
        if self.frozen is not None and ms != self.frozen[0]:
            self.frozen = None
        self.last_ms = ms
        return None


class Finish:
    def __init__(self):
        f = cv.imread(str(TEMPLATE))
        if f is None:
            raise RuntimeError("Missing bridge/results20.png")
        self.ref = finish_patch(f)
        if self.ref.std() < 12:
            raise ValueError("Finish banner template lacks detail")
        self.race = Race()
        self.banner_seen = False
        self.similarity = 0.0

    def update(self, frame, o, t):
        similarity = float(
            cv.matchTemplate(finish_patch(frame), self.ref, cv.TM_CCOEFF_NORMED)[0, 0]
        )
        self.similarity = similarity
        self.banner_seen = similarity >= 0.92
        return self.race.update(o, t, self.banner_seen)
