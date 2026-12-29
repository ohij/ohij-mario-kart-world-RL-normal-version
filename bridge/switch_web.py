"""Loopback-only capture preview. No serial access, recording or audio."""

import sys
import time
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
from switch_view import open_capture

HOST = "127.0.0.1:18765"
URL = "http://" + HOST + "/"
PAGE = """<!doctype html><html lang="ko"><meta charset="utf-8">
<title>Switch 2 · GC311G2</title>
<style>
body{margin:0;background:#101216;color:white;font:16px system-ui}
header{height:56px;display:flex;align-items:center;gap:16px;padding:0 3vw}
span{color:#9aaaba;font-size:14px}button{margin-left:auto;color:white;
background:#303845;border:none;border-radius:8px;padding:8px 16px;cursor:pointer}
img{width:100%;height:calc(100vh - 60px);object-fit:contain}
</style><header><b>Switch 2</b><span>GC311G2 · 720p · 60 FPS 모드 · 영상 전용</span>
<button onclick="document.querySelector('img').requestFullscreen()">전체 화면</button>
</header><img src="/live" onerror="setTimeout(()=>this.src='/live',1500)" alt="캡처보드 연결을 확인하세요">
</html>""".encode()


class Preview(BaseHTTPRequestHandler):
    disable_nagle_algorithm = True

    def do_GET(self):
        if (
            self.headers.get("Host") != HOST
            or self.headers.get("Sec-Fetch-Site") == "cross-site"
            and self.path != "/"
        ):
            return self.send_error(403)
        if self.path not in ("/", "/live"):
            return self.send_error(404)
        page = self.path == "/"
        self.send_response(200)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header(
            "Content-Type",
            "text/html; charset=utf-8"
            if page
            else "multipart/x-mixed-replace; boundary=frame",
        )
        self.end_headers()
        if page:
            self.wfile.write(PAGE)
            return
        self.connection.settimeout(3)
        last = None
        try:
            while True:
                with self.server.changed:
                    if not self.server.changed.wait_for(
                        lambda: self.server.jpeg is not last, 5
                    ):
                        return
                    last = self.server.jpeg
                    meta = self.server.meta
                self.wfile.write(
                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                    + str(len(last)).encode()
                    + meta
                    + b"\r\n\r\n"
                    + last
                    + b"\r\n"
                )
                self.server.active = time.monotonic()
        except OSError:
            return


def main():
    with ThreadingHTTPServer(("127.0.0.1", 18765), Preview) as server:
        server.changed = threading.Condition()
        server.jpeg = None
        cap = open_capture()
        try:
            server.active = time.monotonic()
            threading.Thread(target=server.serve_forever, daemon=True).start()
            print(URL, flush=True)
            if "--open" in sys.argv:
                webbrowser.open(URL)
            source_id = 0
            stream_id = 0
            while time.monotonic() - server.active < 120:
                ok, frame = cap.read()
                capture_ns = time.perf_counter_ns()
                source_id += 1
                if not ok:
                    raise RuntimeError("Capture disconnected")
                ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 83])
                if ok:
                    with server.changed:
                        server.jpeg = jpg.tobytes()
                        stream_id += 1
                        server.meta = (
                            f"\r\nX-Capture-Ns: {capture_ns}\r\nX-Source-Id: {source_id}"
                            f"\r\nX-Stream-Id: {stream_id}"
                        ).encode()
                        server.changed.notify_all()
        finally:
            cap.release()


if __name__ == "__main__":
    main()
