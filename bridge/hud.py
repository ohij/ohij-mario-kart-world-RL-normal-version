from pathlib import Path
import cv2 as cv
import numpy as np

PROFILE = Path(__file__).resolve().with_name("state10.npz")
ROOT = Path(__file__).resolve().parent
DIGIT_X = (1051, 1100, 1125, 1170, 1197, 1224)


def glyphs(frame):
    # Green also works when the split flashes yellow.
    g = frame[:, :, 1]
    time = np.stack([g[36:71, x - 13 : x + 13] for x in DIGIT_X])
    return time > 184, g[654:684, 188:214] > 185


class Vision:
    def __init__(self):
        with np.load(ROOT / "hud09.npz") as z:
            self.__dict__.update(z)
        self.prev = None

    def hud(self, f):
        digits, lap = glyphs(f)
        dist = np.mean(digits[:, None] != self.digits, axis=(2, 3))
        # Digit templates were sampled in different columns. Retry only rejected
        # glyphs at adjacent offsets, keeping the original confidence threshold.
        for i in np.flatnonzero(dist.min(1) > 0.135):
            if digits[i].sum() < 100 or dist[i].min() > 0.21:
                continue
            x = DIGIT_X[i]
            patches = np.stack(
                [f[36:71, x - 13 + k : x + 13 + k, 1] > 184 for k in (-2, -1, 1, 2)]
            )
            errors = np.mean(patches[:, None] != self.digits, axis=(2, 3))
            best = errors.min(0)
            other = best[self.values != self.values[best.argmin()]]
            if best.min() < 0.10 and other.min() - best.min() > 0.035:
                dist[i] = best
        nums = self.values[dist.argmin(1)]
        error = dist.min(1).max()
        ms = int(nums @ [60000, 10000, 1000, 100, 10, 1])
        lap_errors = (lap != self.laps).mean((1, 2))
        lap_id = int(lap_errors.argmin() + 1) if lap_errors.min() < 0.17 else None
        if error > 0.135 or nums[1] > 5 or digits.sum((1, 2)).min() < 100:
            ms = None
        return dict(timer_ms=ms, digit_error=round(float(error), 4), lap=lap_id)

    def locate(self, f):
        roi = cv.cvtColor(f[370:690, 985:1275], cv.COLOR_BGR2GRAY)
        scores = cv.matchTemplate(roi, self.marker, cv.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv.minMaxLoc(scores)
        return dict(
            map_x=x + 1002 if score > 0.48 else None,
            map_y=y + 387 if score > 0.48 else None,
            map_score=round(score, 3),
        )


def thumbnail(frame):
    return cv.cvtColor(
        cv.resize(frame, (320, 180), interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY
    )


def score(a, b):
    return float(cv.matchTemplate(a, b, cv.TM_CCOEFF_NORMED)[0, 0])


class Reader:
    def __init__(self, end_templates=None):
        self.vision = Vision()
        with np.load(PROFILE) as z:
            self.refs = dict(z)
        self.end = {}
        if end_templates:
            for k in ("finish", "results"):
                f = cv.imread(str(Path(end_templates) / (k + ".png")))
                if f is None:
                    raise ValueError("Provide full 16:9 finish.png and results.png")
                self.end[k] = thumbnail(f)

    def observe(self, f):
        if f.shape[:2] != (720, 1280):
            f = cv.resize(f, (1280, 720))
        g = thumbnail(f)
        hud = self.vision.hud(f)
        ms = hud["timer_ms"]
        lap = hud["lap"]
        cue = "unknown"
        menu = ""
        # Match five text lines, separately read which button is red.
        if ms is None or lap is None:
            rows = [g[y - 5 : y + 5, 137:183] for y in range(50, 131, 20)]
            sim = [
                score(row, self.refs["pause"][y - 5 : y + 5, 137:183])
                for row, y in zip(rows, range(50, 131, 20))
            ]
            if np.median(sim) > 0.55 and g.mean() > 25:
                cue = "pause"
                rgb = f[170:565, 462:818:5]
                red = (rgb[:, :, 2].astype(int) - rgb[:, :, 1] > 65) & (
                    rgb[:, :, 2] > 135
                )
                strength = [red[i : i + 52].mean() for i in range(0, 340, 80)]
                if max(strength) > 0.30:
                    menu = ["resume", "restart", "course", "character", "quit"][
                        int(np.argmax(strength))
                    ]
            elif g.mean() < 42 and score(g, self.refs["loading"]) > 0.42:
                cue = "loading"
        if cue == "unknown" and self.end:
            for k, ref in self.end.items():
                if score(g[42:138, 42:278], ref[42:138, 42:278]) > 0.82:
                    cue = k + "_candidate"
                    break
        if cue == "unknown" and ms == 0 and lap == 1:
            roi = np.s_[53:96, 142:178]
            scores = [
                score(g[roi], self.refs[k][roi])
                for k in ("count3", "count2", "count1", "go")
            ]
            patch = f[210:386, 550:730]
            warm = np.mean((patch[:, :, 2] > 205) & (patch[:, :, 0] < 85))
            if warm > 0.44:
                cue = "go"
            elif max(scores) > 0.80 and warm > 0.08:
                cue = ("count3", "count2", "count1", "go")[int(np.argmax(scores))]
            else:
                cue = "ready"
        elif cue == "unknown" and ms is not None and ms > 0 and lap:
            cue = "running"
        elif (
            cue == "unknown"
            and score(g[56:156, 30:290], self.refs["grid"][56:156, 30:290]) > 0.82
        ):
            cue = "ready"
        return dict(**hud, cue=cue, menu=menu, static_key=cv.resize(g, (32, 18)))


def course_matches(frame, ref):
    def title(img):
        area = cv.cvtColor(cv.resize(img, (720, 405))[5:24, 585:710], cv.COLOR_BGR2GRAY)
        return cv.subtract(area, cv.GaussianBlur(area, (7, 7), 0))

    return cv.matchTemplate(title(frame), title(ref), cv.TM_CCOEFF_NORMED).item() > 0.90


def matching_map_sections(visible, expected, min_coverage):
    matched = 0
    for y in (slice(0, 90), slice(90, None)):
        for x in (slice(0, 75), slice(75, None)):
            part = expected[y, x]
            if part.any() and visible[y, x][part].mean() >= min_coverage:
                matched += 1
    return matched


def map_outline_matches(area, expected, ring):
    # The translucent outline can take on the road's color. Compare its
    # centerline with its local background even where it stops looking white.
    gray = cv.cvtColor(area, cv.COLOR_BGR2GRAY)
    bright_edges = cv.subtract(gray, cv.GaussianBlur(gray, (0, 0), 4)) >= 10
    center = cv.distanceTransform(expected.astype(np.uint8), cv.DIST_L2, 3) >= 1.9
    if not center.any():
        return False
    coverage = bright_edges[center].mean()
    return (
        coverage >= 0.45
        and coverage - bright_edges[ring].mean() >= 0.32
        and matching_map_sections(bright_edges, center, 0.35) >= 3
    )


def known_race(frame, observation, vision, reference):
    if observation["lap"] not in (1, 2, 3) or observation["cue"] not in (
        "unknown",
        "running",
    ):
        return False
    if observation["timer_ms"] == 0:
        return False
    if reference is None:
        return False
    frame = cv.resize(frame, (720, 405))
    reference = cv.resize(reference, (720, 405))

    def map_area(image):
        return image[210:385, 575:]

    def outline(area):
        hsv = cv.cvtColor(area, cv.COLOR_BGR2HSV)
        return (hsv[:, :, 1] < 65) & (hsv[:, :, 2] > 165)

    area = map_area(frame)
    current, expected = outline(area), outline(map_area(reference))
    # White map geometry tolerates background changes and a moving player marker.
    expected_size = int(expected.sum())
    if expected_size < 200:
        return False
    overlap = int((current & expected).sum())
    dice = 2 * overlap / (current.sum() + expected_size)
    running = observation["cue"] == "running" and bool(observation["timer_ms"])
    if dice < 0.80:
        if not running:
            return False
        ring = cv.dilate(expected.astype(np.uint8), np.ones((13, 13), np.uint8))
        ring = ring.astype(bool) & ~expected
        if not ring.any():
            return False
        if (
            overlap >= 0.86 * expected_size
            and current[expected].mean() - current[ring].mean() >= 0.60
            and matching_map_sections(current, expected, 0.70) == 4
        ):
            return True
        return map_outline_matches(area, expected, ring)
    if running:
        return True
    # Re-read digit shapes only when the full-resolution OCR was uncertain.
    digits, _ = glyphs(cv.resize(frame, (1280, 720)))
    errors = np.mean(digits[:, None] != vision.digits, axis=(2, 3))
    best = errors.min(1)
    if (
        np.count_nonzero(best <= 0.135) < 5
        or best.max() > 0.20
        or digits.sum((1, 2)).min() < 100
    ):
        return False
    # Only recognize timer appearance; do not invent an OCR time or accept zero.
    return bool(np.any(vision.values[errors.argmin(1)] != 0))


REF = cv.imread(str(ROOT / "retry181.jpg"))


def selected(f):
    if REF is None or f.shape != REF.shape:
        return False
    close_pixels = True
    gains = []
    for y in (102, 152, 203, 254, 305):
        r = f[y - 13 : y + 13, 435:620]
        template = REF[y - 13 : y + 13, 435:620]
        minimum = 0.89
        if cv.absdiff(r, template).mean() > 18:
            close_pixels = False
            minimum = 0.92
        if cv.matchTemplate(r, template, cv.TM_CCOEFF_NORMED).item() <= minimum:
            return False
        gains.append(r.std() / template.std())
    if close_pixels:
        return True
    # After the 10-minute limit the same menu can stay dimmed. Require all
    # five labels, uniform contrast reduction, and the red Retry focus.
    blue, green, red, _ = cv.mean(f[89:115, 435:620])
    return (
        0.16 <= min(gains) <= max(gains) <= 0.85
        and max(gains) - min(gains) <= 0.08
        and red >= 1.4 * max(blue, green)
    )
