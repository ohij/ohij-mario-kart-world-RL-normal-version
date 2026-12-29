"""Visual evidence used for driving penalties on the calibrated circuit."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from bridge.hud import ROOT

OFFROAD_DISTANCE = 19.0
RESCUE_CANDIDATE = 0.76
RESCUE_AFTER_FADE = 0.70
RESCUE_WITH_STABLE_MARKER = 0.55


@dataclass
class Recovery:
    expires: float
    clock: tuple[float, int, int]
    fade_duration: float
    score: float = 0.0
    marker_anchor: tuple[float, np.ndarray] | None = None
    stable_at: float = float("-inf")

    def observe_marker(self, marker, tracker, t):
        point = np.array([marker.get("map_x"), marker.get("map_y")], dtype=float)
        if (
            marker.get("map_score", 0) < tracker.threshold
            or not np.isfinite(point).all()
        ):
            return
        if (
            self.marker_anchor is None
            or t - self.marker_anchor[0] > 0.30
            or np.linalg.norm(point - self.marker_anchor[1]) > 2
        ):
            self.marker_anchor = t, point
            self.stable_at = float("-inf")
        elif (
            t - self.marker_anchor[0] >= 0.075 and tracker.project(point)[1].min() <= 12
        ):
            self.stable_at = t
            self.marker_anchor = t, point

    def stable_marker(self, t):
        # The kart marker and the clock need not be visible on the same frame.
        return t - self.stable_at <= 0.30


class DrivingEvents:
    def __init__(self, tracker):
        self.tracker = tracker
        self.templates = []
        # Lift is the V0.26.3 calibration crop. Approach and return come from
        # frames 241 and 259 of the retained local Simple RL training capture.
        for name in ("lift", "approach", "return"):
            reference = cv.imread(str(ROOT / f"rescue_{name}.png"), cv.IMREAD_GRAYSCALE)
            if reference is None:
                raise ValueError(f"Missing rescue_{name}.png")
            self.templates.extend(
                cv.resize(reference, None, fx=scale, fy=scale)
                for scale in (0.65, 0.8, 1.0, 1.2)
            )
        self.last_race = None
        self.race_clock = None
        self.fade = None
        self.recovery = None
        self.rescue_hit = None
        self.rescue_latched = False
        self.last_marker = None
        self.outside_since = None
        self.outside_count = 0
        self.inside_since = None
        self.offroad_latched = False

    def match_rescue(self, frame):
        image = cv.resize(frame, (640, 360), interpolation=cv.INTER_LINEAR)
        roi = cv.cvtColor(image[65:235, 180:490], cv.COLOR_BGR2GRAY)
        if roi.std() <= 8:
            return 0.0
        return max(
            cv.minMaxLoc(cv.matchTemplate(roi, ref, cv.TM_CCOEFF_NORMED))[1]
            for ref in self.templates
        )

    def recovery_phase(self, frame, hud, marker, t):
        if hud["cue"] not in ("running", "unknown", "loading"):
            self.fade = self.recovery = None
            return "inactive"

        dark = (
            hud["cue"] != "running"
            and marker.get("map_score", 0) < 0.48
            and np.mean(frame[::32, ::32].max(axis=2) <= 24) >= 0.97
        )
        if dark:
            if self.fade is not None:
                start, last, clock = self.fade
                if t - last <= 0.30 and t - start <= 1.3:
                    self.fade = start, t, clock
                    return "fade"
                self.fade = None
            # A held R report can span 850 ms before the next regular sample.
            if self.race_clock is not None and 0 <= t - self.race_clock[0] <= 1.0:
                self.fade = t, t, self.race_clock
                self.recovery = None
                return "fade"
            self.recovery = None
            return "scan"

        if self.fade is not None:
            start, last, clock = self.fade
            self.fade = None
            if 0.07 <= last - start <= 1.2 and t - last <= 0.30:
                self.recovery = Recovery(t + 0.9, clock, last - start)

        if self.recovery is not None:
            anchor_t, lap, timer = self.recovery.clock
            if t > self.recovery.expires:
                self.recovery = None
            else:
                self.recovery.observe_marker(marker, self.tracker, t)
                if hud["cue"] != "running" or hud.get("timer_ms") is None:
                    return "return_waiting_for_hud"
                advance = hud["timer_ms"] - timer
                if hud["lap"] == lap and 0 <= advance <= (t - anchor_t) * 1000 + 400:
                    if advance > 0 and (
                        marker.get("map_score", 0) >= 0.58
                        or self.recovery.stable_marker(t)
                    ):
                        return "return_verified"
                    return "return_waiting_for_hud"
                self.recovery = None
                self.rescue_hit = None
                return "inactive"
        return "scan"

    def update(self, frame, hud, marker, t, *, intermediate=None):
        phase = self.recovery_phase(frame, hud, marker, t)
        running = hud["cue"] == "running" and hud.get("lap") in (1, 2, 3)
        if running:
            self.last_race = t
            if hud.get("timer_ms") is not None:
                self.race_clock = t, hud["lap"], hud["timer_ms"]
        score = 0.0
        scans = 0
        recovery = self.recovery
        if (
            phase not in ("inactive", "fade")
            and self.last_race is not None
            and t - self.last_race <= 3
        ):
            score = self.match_rescue(frame)
            scans = 1
            if recovery is not None:
                if (
                    intermediate is not None
                    and score < 0.90
                    and not self.rescue_latched
                ):
                    for extra in intermediate():
                        if extra is not None:
                            score = max(score, self.match_rescue(extra))
                            scans += 1
                recovery.score = max(recovery.score, score)
        corroboration = None
        if phase == "return_verified":
            if recovery.score >= RESCUE_AFTER_FADE:
                corroboration = "fade_and_return"
            elif (
                recovery.fade_duration >= 0.15
                and recovery.stable_marker(t)
                and recovery.score >= RESCUE_WITH_STABLE_MARKER
            ):
                # Some return poses match weakly. A sustained blackout, the
                # same race clock and a stationary on-course marker support it.
                corroboration = "fade_and_stable_marker"
        rescued = self.rescue(
            0.0 if phase == "return_waiting_for_hud" else score,
            t,
            corroborated=corroboration is not None,
        )
        if rescued or corroboration:
            self.recovery = None
        distance, offroad = self.offroad(
            marker, hud, t, running and not rescued and score < RESCUE_CANDIDATE
        )
        return dict(
            kind="rescue" if rescued else "offroad" if offroad else None,
            rescue_score=round(recovery.score if corroboration else score, 4),
            rescue_phase=phase,
            rescue_evidence=(corroboration or "template") if rescued else None,
            rescue_frames=scans,
            track_distance=None if distance is None else round(distance, 2),
        )

    def rescue(self, score, t, *, corroborated=False):
        since_hit = float("inf") if self.rescue_hit is None else t - self.rescue_hit
        if since_hit > 1.8 and self.fade is None and self.recovery is None:
            self.rescue_latched = False
        if score < RESCUE_CANDIDATE and not corroborated:
            return False
        self.rescue_hit = t
        confirmed = corroborated or score >= 0.90 or 0.045 <= since_hit <= 0.45
        if not confirmed or self.rescue_latched:
            return False
        self.rescue_latched = True
        return True

    def offroad(self, marker, hud, t, running):
        point = np.array([marker.get("map_x"), marker.get("map_y")], dtype=float)
        clock = hud.get("timer_ms")
        lap = hud.get("lap")
        previous, self.last_marker = self.last_marker, None
        if (
            not running
            or not clock
            or hud.get("digit_error", 1) > 0.135
            or marker.get("map_score", 0) < max(0.65, self.tracker.threshold)
            or not np.isfinite(point).all()
        ):
            self.outside_since = self.inside_since = None
            self.outside_count = 0
            return None, False

        self.last_marker = t, lap, clock, point
        _, distances = self.tracker.project(point)
        distance = float(distances.min())
        if previous is not None:
            old_t, old_lap, old_clock, old_point = previous
            gap = t - old_t
            if (
                not 0 < gap <= 0.40
                or lap != old_lap
                or not 0 < clock - old_clock <= gap * 1000 + 150
                or np.linalg.norm(point - old_point) > 48 * gap + 3
            ):
                self.outside_since = self.inside_since = None
                self.outside_count = 0
        if distance >= OFFROAD_DISTANCE:
            self.inside_since = None
            if self.outside_since is None:
                self.outside_since = t
            self.outside_count += 1
            if (
                not self.offroad_latched
                and self.outside_count >= 3
                and t - self.outside_since >= 0.32
            ):
                self.offroad_latched = True
                return distance, True
        else:
            self.outside_since = None
            self.outside_count = 0
            if distance <= 14:
                if self.inside_since is None:
                    self.inside_since = t
                if t - self.inside_since >= 0.25:
                    self.offroad_latched = False
            else:
                self.inside_since = None
        return distance, False
