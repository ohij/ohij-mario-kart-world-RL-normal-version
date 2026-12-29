"""Standalone GC311G2 viewer. Never opens COM5."""

import re
import subprocess
import cv2


def open_capture():
    devices = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-list_devices",
            "true",
            "-f",
            "dshow",
            "-i",
            "dummy",
        ],
        capture_output=True,
        timeout=10,
    )
    names = re.findall(r'"([^"]+)" \(video\)', devices.stderr.decode("utf8", "replace"))
    if "StreamLine Mini+ GC311G2" not in names:
        raise RuntimeError(
            "GC311G2 video unavailable. Check the USB cable and close OBS or another preview."
        )
    index = names.index("StreamLine Mini+ GC311G2")
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Close SerialPrograms or OBS and retry")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 60)
    return cap


def main():
    cap = open_capture()
    title = "Switch 2 - GC311G2"
    try:
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(title, 960, 540)
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Capture disconnected")
            cv2.imshow(title, frame)
            if (
                cv2.waitKey(1) in (27, ord("q"))
                or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1
            ):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
