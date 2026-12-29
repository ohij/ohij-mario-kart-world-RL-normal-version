"""Read-only local dashboard for existing JSONL, preview frames, and MP4 files."""

import json
import re
import subprocess
import tempfile
import threading
import time
import webbrowser
from collections import OrderedDict
from contextlib import contextmanager, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from learner import ACTIONS
from sessions import ROOT

HOST, PORT = "127.0.0.1", 18766
GROUPS = ("train", "random", "explore")
ID = re.compile(r"[0-9]{1,22}\Z")
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}


def json_file(path):
    try:
        return json.loads(path.read_bytes())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def event_rows(path, offset=0, limit=1024 * 1024):
    """Consume complete lines only. A writer may be halfway through the last row."""
    try:
        with path.open("rb") as f:
            f.seek(offset)
            block = f.read(limit)
    except FileNotFoundError:
        return [], offset
    end = block.rfind(b"\n") + 1
    return [
        json.loads(line) for line in block[:end].splitlines() if line.strip()
    ], offset + end


def metrics_tail(path):
    try:
        with path.open("rb") as f:
            offset = max(0, f.seek(0, 2) - 512 * 1024)
            f.seek(offset)
            if offset:
                f.readline()
            rows, _ = event_rows(path, f.tell())
    except FileNotFoundError:
        return []
    return rows[-160:]


def lookup_video(folder, token):
    root = folder / "episodes"
    video = root / f"{token}.mp4"
    if (root / f"{token}.json").is_file() or (root / f"{token}.failure.json").is_file():
        if video.is_file():
            return video
    for key in (
        "best_reward_v4",
        "best_reward_v3",
        "best_reward_v2",
        "best_reward",
        "best_progress",
        "fastest_complete",
    ):
        best = folder / "best_runs" / key
        meta = json_file(best.with_suffix(".json"))
        if meta and meta["episode"] == token and best.with_suffix(".mp4").is_file():
            return best.with_suffix(".mp4")
    return None


class VideoCache:
    """Convert the recorder's MPEG-4 Part 2 video for browser playback on demand."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.lock = threading.Lock()
        self.files = OrderedDict()

    @contextmanager
    def open(self, source):
        metadata = source.stat()
        key = source, metadata.st_size, metadata.st_mtime_ns
        with self.lock:
            converted = self.files.get(key)
            if converted is None:
                converted = self.folder / f"{time.time_ns()}.mp4"
                try:
                    subprocess.run(
                        [
                            "ffmpeg",
                            "-nostdin",
                            "-v",
                            "error",
                            "-threads",
                            "2",
                            "-i",
                            str(source),
                            "-an",
                            "-c:v",
                            "libx264",
                            "-threads",
                            "2",
                            "-preset",
                            "ultrafast",
                            "-crf",
                            "24",
                            "-pix_fmt",
                            "yuv420p",
                            "-movflags",
                            "+faststart",
                            str(converted),
                        ],
                        check=True,
                        capture_output=True,
                        timeout=60,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                except (OSError, subprocess.SubprocessError) as exc:
                    converted.unlink(missing_ok=True)
                    raise OSError("Browser video conversion failed") from exc
                self.files[key] = converted
            self.files.move_to_end(key)
            while len(self.files) > 3:
                _, expired = self.files.popitem(last=False)
                with suppress(PermissionError):
                    expired.unlink(missing_ok=True)
            # Take the file handle before another request can evict this clip.
            stream = converted.open("rb")
        with stream:
            yield stream


class Dashboard(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_body_headers(self, status, media, length, extra=()):
        self.send_response(status)
        self.send_header("Content-Type", media)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'",
        )
        for key, value in extra:
            self.send_header(key, value)
        self.end_headers()

    def respond(self, data, media="application/json"):
        if not isinstance(data, bytes):
            data = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_body_headers(200, media, len(data))
        self.wfile.write(data)

    def do_GET(self):
        if self.headers.get("Host") not in (f"{HOST}:{PORT}", f"localhost:{PORT}") or (
            self.headers.get("Sec-Fetch-Site") == "cross-site" and self.path != "/"
        ):
            self.send_error(403)
            return
        target = urlsplit(self.path)
        try:
            if target.path in ASSETS:
                name, media = ASSETS[target.path]
                self.respond((ROOT / "dashboard_ui" / name).read_bytes(), media)
            else:
                params = {k: v[0] for k, v in parse_qs(target.query).items()}
                self.api(target.path, params)
        except (BrokenPipeError, ConnectionResetError):
            return
        except (ValueError, KeyError):
            self.send_error(400, "Invalid dashboard request or log data")
        except OSError:
            self.send_error(503, "Session data temporarily unavailable")

    def context(self, params):
        group = params.get("group", "train")
        mode = params.get("view", "run")
        token = params.get("session")
        if (
            group not in GROUPS
            or mode not in ("run", "evaluation")
            or (token is not None and not ID.fullmatch(token))
        ):
            raise ValueError("Invalid session")
        base = self.server.store
        staged = ROOT / "local_data" / "simple_rl"
        bucket = base / "sessions" / group
        if not (base / "sessions").is_dir() and (staged / "sessions").is_dir():
            bucket = staged / "sessions" / group
        active = (json_file(bucket / "active.json") or {}).get("id")
        sessions = (
            sorted(
                (
                    p.name
                    for p in bucket.iterdir()
                    if ID.fullmatch(p.name) and p.is_dir()
                ),
                reverse=True,
            )
            if bucket.is_dir()
            else []
        )
        if token is None:
            token = active if active in sessions else next(iter(sessions), None)
        if token not in sessions:
            return None, sessions, active, None
        folder = bucket / token
        output = folder / "evaluation" if mode == "evaluation" else folder
        return output, sessions, active, token

    def api(self, path, params):
        folder, sessions, active, session_id = self.context(params)
        if path == "/api/catalog":
            episodes = []
            if folder:
                episodes = sorted(
                    (
                        p.stem
                        for p in (folder / "episodes").glob("*.jsonl")
                        if ID.fullmatch(p.stem)
                    ),
                    reverse=True,
                )
            self.respond(
                dict(
                    sessions=sessions,
                    active=active,
                    session=session_id,
                    episodes=episodes,
                    actions=ACTIONS,
                )
            )
            return
        if folder is None:
            self.send_error(404)
            return
        if path == "/api/metrics":
            self.respond(metrics_tail(folder / "metrics.jsonl"))
            return
        if path == "/api/preview":
            self.respond(json_file(folder / "live_preview.json"))
            return
        episode = params.get("episode", "")
        if not ID.fullmatch(episode):
            raise ValueError("Invalid episode")
        if path == "/api/episode":
            offset = int(params.get("offset", "0"))
            if not 0 <= offset < 2**53:
                raise ValueError("Invalid offset")
            root = folder / "episodes"
            rows, cursor = event_rows(root / f"{episode}.jsonl", offset)
            self.respond(
                dict(
                    rows=rows,
                    offset=cursor,
                    summary=json_file(root / f"{episode}.json"),
                    failure=json_file(root / f"{episode}.failure.json"),
                    video=lookup_video(folder, episode) is not None,
                    active=time.time() - (root / f"{episode}.jsonl").stat().st_mtime
                    < 5,
                )
            )
            return
        if path == "/api/video":
            source = lookup_video(folder, episode)
            if source is not None:
                if params.get("browser") == "1":
                    with self.server.video_cache.open(source) as stream:
                        self.video(stream)
                else:
                    with source.open("rb") as stream:
                        self.video(stream)
                return
        self.send_error(404)

    def video(self, stream):
        size = stream.seek(0, 2)
        start, end, status = 0, size - 1, 200
        extra = [("Accept-Ranges", "bytes")]
        requested = self.headers.get("Range")
        if requested:
            match = re.fullmatch(r"bytes=([0-9]*)-([0-9]*)", requested)
            if not match or not any(match.groups()):
                self.send_body_headers(
                    416, "video/mp4", 0, [("Content-Range", f"bytes */{size}")]
                )
                return
            first, last = match.groups()
            if first:
                start = int(first)
                if last:
                    end = min(end, int(last))
            else:
                start = max(0, size - int(last))
            if start > end:
                self.send_body_headers(
                    416, "video/mp4", 0, [("Content-Range", f"bytes */{size}")]
                )
                return
            status = 206
            extra.append(("Content-Range", f"bytes {start}-{end}/{size}"))
        remaining = end - start + 1
        stream.seek(start)
        self.send_body_headers(status, "video/mp4", remaining, extra)
        while remaining:
            packet = stream.read(min(128 * 1024, remaining))
            if not packet:
                return
            self.wfile.write(packet)
            remaining -= len(packet)


def serve(cfg):
    url = f"http://{HOST}:{PORT}/"
    with (
        tempfile.TemporaryDirectory(prefix="mkw-dashboard-") as scratch,
        ThreadingHTTPServer((HOST, PORT), Dashboard) as server,
    ):
        server.store = Path(cfg["storage"])
        server.video_cache = VideoCache(scratch)
        print(f"Training dashboard: {url}", flush=True)
        webbrowser.open(url)
        server.serve_forever()
