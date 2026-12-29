"""Only the HUD marker and clock affect progress. Coordinates refer to a 720p HUD."""

import csv
from pathlib import Path
import cv2 as cv
import numpy as np
from bridge.hud import Reader

# Fixed minimap geometry. Follow the lower loop at the crossing.
# No action, speed, timestamp, or image from a driving replay is loaded here.
COURSE = np.array(
    [
        (1219, 499),
        (1218, 478),
        (1216, 456),
        (1209, 443),
        (1195, 433),
        (1179, 431),
        (1161, 436),
        (1149, 448),
        (1143, 464),
        (1140, 491),
        (1135, 509),
        (1125, 521),
        (1111, 525),
        (1082, 522),
        (1069, 527),
        (1061, 540),
        (1062, 552),
        (1080, 586),
        (1091, 612),
        (1090, 630),
        (1080, 643),
        (1067, 648),
        (1054, 641),
        (1045, 627),
        (1045, 610),
        (1054, 598),
        (1068, 593),
        (1082, 595),
        (1113, 606),
        (1140, 614),
        (1161, 617),
        (1177, 613),
        (1189, 603),
        (1197, 587),
        (1200, 565),
        (1210, 547),
        (1217, 528),
        (1219, 499),
    ],
    dtype=float,
)


def reward_components(
    before,
    after,
    finish=False,
    *,
    brake=0.0,
    offroad=0.0,
    rescue=0.0,
    r_hold=0.0,
    r_repeat=0.0,
):
    progress = (
        100.0 * (after - before) if before is not None and after is not None else 0.0
    )
    return dict(
        progress=progress,
        action=-0.002,
        finish=10.0 * finish,
        brake=-brake,
        offroad=-offroad,
        rescue=-rescue,
        r_hold=r_hold,
        r_repeat=-r_repeat,
    )


def reward(before, after, finish=False):
    return sum(reward_components(before, after, finish).values())


def gray(frame):
    return cv.cvtColor(
        cv.resize(frame, (84, 84), interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY
    )


class Tracker:
    def __init__(self, threshold=0.58):
        self.threshold = threshold
        self.vec = np.diff(COURSE, axis=0)
        self.lengths = np.linalg.norm(self.vec, axis=1)
        self.arc = np.r_[0, np.cumsum(self.lengths)]
        self.length = float(self.arc[-1])
        self.last = None
        self.reason = "start"

    def reject(self, reason):
        self.reason = reason
        return None

    def project(self, point):
        rel = point - COURSE[:-1]
        fraction = np.clip((rel * self.vec).sum(1) / self.lengths**2, 0, 1)
        distance = np.linalg.norm(rel - fraction[:, None] * self.vec, axis=1)
        return fraction, distance

    def read(self, t, hud, marker):
        lap, clock = hud["lap"], hud["timer_ms"]
        if (
            hud["cue"] != "running"
            or lap not in (1, 2, 3)
            or not clock
            or hud["digit_error"] > 0.135
        ):
            return self.reject("hud")
        if marker["map_x"] is None or not marker["map_score"] >= self.threshold:
            return self.reject("marker")
        point = np.array([marker["map_x"], marker["map_y"]], dtype=float)
        if not np.isfinite(point).all():
            return self.reject("marker")
        if self.last:
            old_t, old_lap, ms, pos, prev = self.last
            dt = t - old_t
            if dt <= 0 or lap not in (old_lap, old_lap + 1) or clock < ms:
                return self.reject("clock_or_lap")
            # A split time can freeze temporarily. Re-anchor when it advances.
            if clock == ms or clock - ms > 1000 * dt + 400:
                return self.reject("clock")
            if np.linalg.norm(point - prev) > 48 * dt + 3:
                return self.reject("jump")
            if lap != old_lap and abs(pos - old_lap * self.length) > 40:
                return self.reject("lap_jump")
            radius = min(90, 42 * dt + 3)
        else:
            if lap != 1:
                return self.reject("start")
            pos, radius = 0.0, 18.0
        fraction, dist = self.project(point)
        routes = self.arc[:-1] + fraction * self.lengths
        # Unwrap around the start without giving a full lap for moving backwards.
        routes += self.length * np.rint((pos - routes) / self.length)
        valid = (np.abs(routes - pos) <= radius) & (dist < 19)
        valid &= (routes >= (lap - 1) * self.length - 30) & (
            routes <= lap * self.length + 30
        )
        if not valid.any():
            return self.reject("off_map_or_jump")
        best = int(np.argmin(np.where(valid, dist + 0.035 * abs(routes - pos), np.inf)))
        if np.any(
            valid & (abs(routes - routes[best]) > 18) & (dist <= dist[best] + 1.0)
        ):
            return self.reject("ambiguous")
        pos = float(routes[best])
        self.last = t, lap, clock, pos, point
        self.reason = "ok"
        return min(1.0, max(0.0, pos / (3 * self.length)))


def frames(source):
    """Read either an MP4 or one timestamped V0.26 capture, never its actions."""
    if source.is_dir():
        with (
            (source / "video.mjpg").open("rb") as f,
            (source / "frames.csv").open() as table,
        ):
            for row in csv.DictReader(table):
                f.seek(int(row["offset"]))
                data = np.frombuffer(f.read(int(row["length"])), np.uint8)
                yield int(row["capture_ns"]) / 1e9, cv.imdecode(data, 1)
    else:
        cap = cv.VideoCapture(str(source))
        try:
            fps = cap.get(cv.CAP_PROP_FPS)
            if not cap.isOpened() or fps <= 0:
                raise ValueError(source)
            i = 0
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                yield i / fps, f
                i += 1
        finally:
            cap.release()


def audit(source, cfg):
    from collections import Counter

    tracker, reader = Tracker(cfg["min_marker_score"]), Reader()
    reasons = Counter()
    n = valid = 0
    last = next_t = None
    peak = 0.0
    for t, f in frames(Path(source)):
        if next_t is not None and t < next_t:
            continue
        next_t = t + cfg["action_ms"] / 1000 - 0.004
        f = cv.resize(f, (1280, 720))
        hud = reader.observe(f)
        if not n and hud["cue"] != "running":
            continue
        p = tracker.read(t, hud, reader.vision.locate(f))
        reasons[tracker.reason] += 1
        valid += int(last is not None and p is not None)
        peak = max(peak, p or 0.0)
        last = p
        n += 1
    if n < 2:
        raise ValueError("No usable race video")
    return dict(
        samples=n,
        valid_pairs=valid,
        coverage=valid / (n - 1),
        peak=peak,
        scans=dict(reasons),
    )
