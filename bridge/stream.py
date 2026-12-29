from collections import deque
import threading
import time
import urllib.request


CLOCK = time.perf_counter_ns
HISTORY_INTERVAL_NS = 25_000_000


def between(samples, after, before, limit):
    eligible = [(stamp, data) for stamp, data in samples if after < stamp < before]
    if len(eligible) <= limit:
        return eligible
    return [eligible[(2 * i + 1) * len(eligible) // (2 * limit)] for i in range(limit)]


def read_frame(stream):
    if stream.readline(128).strip() != b"--frame":
        raise IOError("missing MJPEG boundary")
    headers = {}
    for _ in range(16):
        line = stream.readline(512)
        if line == b"\r\n":
            break
        name, value = line.split(b":", 1)
        headers[name.lower()] = value.strip()
    size = int(headers[b"content-length"])
    if not 0 < size <= 8_000_000:
        raise IOError("bad JPEG length")
    jpg = stream.read(size)
    received = CLOCK()
    if len(jpg) != size or stream.read(2) != b"\r\n" or not jpg.endswith(b"\xff\xd9"):
        raise IOError("incomplete JPEG")
    meta = tuple(
        int(headers[k]) if k in headers else None
        for k in (b"x-capture-ns", b"x-source-id", b"x-stream-id")
    )
    return received, meta, jpg


class LatestFrames:
    def __init__(self):
        self.changed = threading.Condition()
        self.done = threading.Event()
        self.latest = None
        self.history = deque(maxlen=32)
        self.serial = self.consumed = 0
        self.failure = None

    def receive(self):
        try:
            while not self.done.is_set():
                packet = read_frame(self.stream)
                with self.changed:
                    self.latest = packet
                    _, (stamp, _, _), jpg = packet
                    if stamp is not None and (
                        not self.history
                        or stamp - self.history[-1][0] >= HISTORY_INTERVAL_NS
                    ):
                        self.history.append((stamp, jpg))
                    self.serial += 1
                    self.changed.notify_all()
        except Exception as exc:
            with self.changed:
                self.failure = exc
                self.changed.notify_all()

    def next(self):
        with self.changed:
            self.changed.wait_for(
                lambda: self.serial != self.consumed or self.failure, 0.1
            )
            if self.serial != self.consumed:
                self.consumed = self.serial
                return self.latest
            if self.failure:
                raise self.failure
            return None

    def recent_between(self, after, before, limit):
        with self.changed:
            return between(self.history, after, before, limit)

    def __enter__(self):
        self.stream = urllib.request.urlopen("http://127.0.0.1:18765/live", timeout=3)
        self.thread = threading.Thread(target=self.receive, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *unused):
        self.done.set()
        self.thread.join(3.5)
        self.stream.close()
