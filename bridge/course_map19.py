"""Bounded visual cursor movement on the calibrated course map."""

import cv2 as cv
import numpy as np


class CourseMap:
    def __init__(self, folder):
        self.orb = cv.ORB_create(nfeatures=900)
        self.matcher = cv.BFMatcher(cv.NORM_HAMMING)
        self.refs = []
        self.target = cv.imread(str(folder / "map_target.png"), 0)
        if self.target is None:
            return
        for name in ("course_north.png", "course_selected.png"):
            f = cv.imread(str(folder / name), 0)
            if f is not None:
                k, d = self.orb.detectAndCompute(f, None)
                self.refs.append((k, d))

    def matches(self, frame):
        if self.target is None:
            return False
        gray = cv.cvtColor(cv.resize(frame, (720, 405)), cv.COLOR_BGR2GRAY)
        k, d = self.orb.detectAndCompute(gray, None)
        if d is None:
            return False
        for rk, rd in self.refs:
            if rd is None:
                continue
            pairs = self.matcher.knnMatch(rd, d, k=2)
            good = [
                m
                for pair in pairs
                if len(pair) == 2
                for m, n in [pair]
                if m.distance < 0.70 * n.distance
            ]
            if len(good) < 18:
                continue
            a = np.float32([rk[m.queryIdx].pt for m in good])
            b = np.float32([k[m.trainIdx].pt for m in good])
            matrix, inliers = cv.estimateAffinePartial2D(
                a, b, method=cv.RANSAC, ransacReprojThreshold=2.0
            )
            if matrix is not None and inliers.sum() >= 18:
                if (
                    0.96 < np.hypot(matrix[0, 0], matrix[1, 0]) < 1.04
                    and abs(matrix[1, 0]) < 0.025
                ):
                    return True
        return False

    def action(self, frame):
        if not self.matches(frame):
            raise RuntimeError("Course map not confirmed")
        gray = cv.cvtColor(cv.resize(frame, (720, 405)), cv.COLOR_BGR2GRAY)
        best = (-1, None, None)
        for scale in np.linspace(0.60, 1.15, 12):
            target = cv.resize(
                self.target, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA
            )
            _, score, _, pos = cv.minMaxLoc(
                cv.matchTemplate(gray, target, cv.TM_CCOEFF_NORMED)
            )
            if score > best[0]:
                best = (score, pos, target.shape)
        score, pos, shape = best
        if score < 0.72:
            # Observed northern starting location -> southwest. Each small
            # move requires another map observation; no unbounded key holds.
            return dict(ms=650, lx=0, ly=255)
        hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
        yellow = cv.inRange(hsv, (18, 140, 170), (42, 255, 255))
        contours, hierarchy = cv.findContours(
            yellow, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE
        )
        rings = []
        if hierarchy is not None:
            for i, c in enumerate(contours):
                x0, y0, w, h = cv.boundingRect(c)
                if (
                    hierarchy[0, i, 2] >= 0
                    and 9 <= w <= 25
                    and 9 <= h <= 25
                    and 0.75 < w / h < 1.33
                ):
                    rings.append((x0 + w / 2, y0 + h / 2))
        cx, cy = (
            min(rings, key=lambda p: (p[0] - 360) ** 2 + (p[1] - 202) ** 2)
            if rings
            else (360, 202)
        )
        x = pos[0] + shape[1] / 2 - cx
        y = pos[1] + shape[0] / 2 - cy
        distance = max(abs(x), abs(y))
        if distance < 12:
            raise RuntimeError("Target icon centered but course name unconfirmed")
        scale = 127 / distance
        # Short taps snap back onto the previously selected landmark. Cross
        # its capture radius, then observe again before any further input.
        return dict(
            ms=max(500, min(900, round(distance * 5))),
            lx=round(128 + scale * x),
            ly=round(128 + scale * y),
        )
