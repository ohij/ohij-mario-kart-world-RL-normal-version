"""Sample the latest observation without encoding on the controller thread."""

import base64
import threading
import time

import cv2 as cv
import numpy as np

from sessions import write_json


class PreviewWriter:
    def __init__(self, folder):
        self.path = folder / "live_preview.json"
        self.changed = threading.Condition()
        self.pending = None
        self.enabled = True
        self.next_sample = 0.0

    def __enter__(self):
        self.thread = threading.Thread(target=self.write, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        with self.changed:
            self.enabled = False
            self.changed.notify()
        self.thread.join(2)

    def publish(self, episode, index, elapsed, frame, stack):
        now = time.monotonic()
        if now < self.next_sample:
            return
        self.next_sample = now + 0.25
        with self.changed:
            if self.enabled:
                self.pending = episode, index, elapsed, frame, stack
                self.changed.notify()

    def write(self):
        try:
            while True:
                with self.changed:
                    self.changed.wait_for(
                        lambda: self.pending is not None or not self.enabled
                    )
                    if self.pending is None:
                        return
                    episode, index, elapsed, frame, stack = self.pending
                    self.pending = None
                image = cv.resize(frame, (720, 405), interpolation=cv.INTER_AREA)
                inputs = np.concatenate(stack, axis=1)
                write_json(
                    self.path,
                    dict(
                        episode=episode,
                        index=index,
                        elapsed=elapsed,
                        jpeg=self.encode(image),
                        inputs=self.encode(inputs),
                    ),
                )
        except (OSError, cv.error) as exc:
            with self.changed:
                self.enabled = False
            print(f"Telemetry preview stopped: {exc}", flush=True)

    @staticmethod
    def encode(image):
        ok, encoded = cv.imencode(".jpg", image, [cv.IMWRITE_JPEG_QUALITY, 75])
        if not ok:
            raise OSError("Telemetry JPEG encoding failed")
        return base64.b64encode(encoded).decode("ascii")
