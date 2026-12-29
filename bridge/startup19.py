"""Observed-screen startup routes. Each edge sends exactly one bounded input."""

import json
from pathlib import Path
import cv2 as cv


def pixels_match(image, reference, tolerance=10):
    # Reject flat patches; a matching background is not a menu.
    return (
        cv.absdiff(image, reference).mean() <= tolerance
        and reference.std() >= 8
        and cv.matchTemplate(image, reference, cv.TM_CCOEFF_NORMED).item() >= 0.90
    )


class Route:
    def __init__(self, path):
        self.path = Path(path)
        self.steps = {}
        if not self.path.exists():
            return
        profile = json.loads(self.path.read_text(encoding="utf-8"))
        for step in profile["steps"]:
            name = step["name"]
            if name in self.steps:
                raise ValueError("Duplicate startup state: " + name)
            action = step["action"]
            if set(action) - {"buttons", "dpad", "ms", "lx", "ly"}:
                raise ValueError("Unsupported startup input")
            if not 1 <= action.get("ms", 100) <= 250:
                raise ValueError("Startup pulse must be 1..250 ms")
            if not set(action.get("buttons", [])) <= {"A", "B", "L", "R", "X"}:
                raise ValueError("Unsupported startup button")
            if action.get("dpad", 8) not in (0, 2, 4, 6, 8):
                raise ValueError("Unsupported startup direction")
            if any(
                type(action[k]) is not int or not 0 <= action[k] <= 255
                for k in ("lx", "ly")
                if k in action
            ):
                raise ValueError("Invalid startup stick value")
            image = cv.imread(str(self.path.parent / step["image"]))
            if image is None or image.shape != (405, 720, 3):
                raise ValueError("Expected 720x405 startup reference: " + name)
            regions = step["regions"]
            if not regions or any(
                not (0 <= x0 < x1 <= 720 and 0 <= y0 < y1 <= 405)
                for x0, y0, x1, y1 in regions
            ):
                raise ValueError("Invalid startup regions")
            if not step["next"]:
                raise ValueError("Startup successor required")
            self.steps[name] = dict(step, reference=image)

    def identify(self, frame, allowed=None):
        frame = cv.resize(frame, (720, 405))
        matches = []
        for name, step in self.steps.items():
            if allowed is not None and name not in allowed:
                continue
            if not step.get("entry", True) and (allowed is None or len(allowed) > 1):
                continue
            for x0, y0, x1, y1 in step["regions"]:
                a = frame[y0:y1, x0:x1]
                b = step["reference"][y0:y1, x0:x1]
                if step.get("matching") == "template":
                    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
                    ref = cv.cvtColor(b, cv.COLOR_BGR2GRAY)
                    _, score, _, pos = cv.minMaxLoc(
                        cv.matchTemplate(gray, ref, cv.TM_CCOEFF_NORMED)
                    )
                    if ref.std() < 8 or score < 0.95:
                        break
                    continue
                if step.get("matching") in ("white_text", "yellow_text"):

                    def white(img):
                        hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)
                        if step["matching"] == "yellow_text":
                            return (
                                (hsv[:, :, 0] >= 15)
                                & (hsv[:, :, 0] <= 42)
                                & (hsv[:, :, 1] > 100)
                                & (hsv[:, :, 2] > 160)
                            )
                        return (hsv[:, :, 1] < 90) & (hsv[:, :, 2] > 235)

                    am, bm = white(a), white(b)
                    total = int(am.sum() + bm.sum())
                    if (
                        bm.sum() < 30
                        or total == 0
                        or 2 * int((am & bm).sum()) / total < 0.80
                    ):
                        break
                    continue
                if not pixels_match(a, b, step.get("tolerance", 10)):
                    break
            else:
                matches.append(name)
        if len(matches) == 1:
            return matches[0]
        if (
            not matches
            and allowed
            and "home_move_left" in allowed
            and self.home_move_left(frame)
        ):
            return "home_move_left"
        return None

    def home_move_left(self, frame):
        reference = self.steps["home_controller"]["reference"]
        # The HOME icon strip and the leftmost game's cover are independent
        # of the order of the other games.
        if not (
            pixels_match(frame[295:335, 145:385], reference[295:335, 145:385])
            and pixels_match(frame[125:245, 65:195], reference[125:245, 65:195])
        ):
            return False

        # At 720x405, the white inner outline of a focused game tile runs
        # just above and below the cover art. Check the fully visible slots.
        focused = []
        for x in (74, 226, 379, 532):
            top = frame[109:113, x : x + 111]
            bottom = frame[257:261, x : x + 111]
            if all(
                (edge.min(axis=2) > 235).mean(axis=1).max() >= 0.75
                for edge in (top, bottom)
            ):
                focused.append(x)
        return len(focused) == 1 and focused[0] != 74

    def emit(self, name, board):
        action = self.steps[name]["action"]
        return board.pulse(
            action.get("ms", 100),
            action.get("buttons", []),
            dpad=action.get("dpad", 8),
            **{k: action[k] for k in ("lx", "ly") if k in action},
        )
