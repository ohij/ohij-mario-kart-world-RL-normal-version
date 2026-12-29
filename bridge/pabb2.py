"""Synchronous PABotBase2 client for the project's ESP32-S3. Python 3.10+."""

from contextlib import contextmanager
import os
import secrets
import struct
import time

import serial
from serial.tools.list_ports import comports

NEUTRAL_MS = 32


def crc32c(data, seed):
    for byte in data:
        seed ^= byte
        for _ in range(8):
            seed = (seed >> 1) ^ (0x82F63B78 if seed & 1 else 0)
    return seed


def packet(seq, op, data, session):
    raw = bytes((0x81, seq, len(data) + 8, op)) + data
    return raw + struct.pack("<I", crc32c(raw, 0xFFFFFFFF if op == 1 else session))


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def report(ms, buttons=(), lx=128, ly=128, rx=128, ry=128, dpad=8):
    """Raw axes 0..255, positive right/down. D-pad clockwise from up, 8 neutral."""
    names = ("Y", "B", "A", "X", "L", "R", "ZL", "ZR")
    require(type(ms) is int and 1 <= ms <= 1000, "duration must be 1..1000 ms")
    require(type(dpad) is int and 0 <= dpad <= 8, "bad dpad")
    require(isinstance(buttons, (tuple, list, set)), "pass a collection of buttons")
    bits = 0
    for name in buttons:
        bits |= 1 << names.index(name)
    return struct.pack("<HHB", ms, bits, dpad) + bytes((lx, ly, rx, ry))


class Board:
    def __init__(self, port):
        self.port = port
        self.session = secrets.randbelow(0xFFFFFFFE) + 1
        self.seq = self.tx = self.rx = 0
        self.buffer = bytearray()
        self.stream = bytearray()
        self.recent = {}
        self.ready = False
        self.command_id = 0
        self.started = False

    def send(self, op, data=b"", ack_seq=None, *, timing=None):
        seq = self.seq if ack_seq is None else ack_seq
        raw = packet(seq, op, data, self.session)
        if timing is not None:
            timing.update(packet_seq=seq, write_start_ns=time.perf_counter_ns())
        written = self.port.write(raw)
        if timing is not None:
            timing["write_end_ns"] = time.perf_counter_ns()
        require(written == len(raw), "short write")
        if ack_seq is None:
            self.seq = (seq + 1) % 256
        return seq

    def receive(self, deadline, stop=None):
        buf = self.buffer
        while time.monotonic() < deadline:
            if stop is not None and stop.is_set():
                return None
            if len(buf) >= 4:
                if buf[0] != 0x81:
                    del buf[0]
                    continue
                size = buf[2] or 256
                require(size >= 8, "invalid packet size")
                if len(buf) >= size:
                    raw = bytes(buf[:size])
                    del buf[:size]
                    require(crc32c(raw, self.session) == 0, "CRC/session mismatch")
                    op = raw[3] & 127
                    if 0x20 <= op <= 0x28:
                        continue
                    return raw[1], op, raw[4:-4]
            buf.extend(self.port.read(max(1, self.port.in_waiting)))
        raise TimeoutError(
            f"no response after seq={(self.seq - 1) % 256}, bytes={buf.hex()}"
        )

    def exchange(self, op, data=b""):
        seq = self.send(op, data)
        num, code, reply = self.receive(time.monotonic() + 1)
        require((num, code) == (seq, op + 64), f"unexpected {num=} {code=:x}")
        if op == 1:
            require(not reply, "bad reset response")
            return
        return struct.unpack("<I", reply)[0]

    def _submit(self, op, mid, body=b"", *, timing=None):
        msg = struct.pack("<HBB", 4 + len(body), op, mid) + body
        seq = self.send(0x12, struct.pack("<H", self.tx) + msg, timing=timing)
        self.tx = (self.tx + len(msg)) % 65536
        return seq

    def _events(self, deadline, stop=None):
        frame = self.receive(deadline, stop)
        if frame is None:
            return []
        num, code, data = frame
        if code == 0x52:
            require(len(data) == 4, "bad ACK")
            return [(None, num, None)]
        require(code == 0x12, f"transport error {code:#x}")
        (offset,) = struct.unpack_from("<H", data)
        if offset != self.rx:
            require(self.recent.get(num) == data, f"unexpected stream offset {offset}")
            self.send(0x52, struct.pack("<I", 4096 - len(self.stream)), num)
            return []
        self.recent[num] = data
        self.recent.pop((num - 128) % 256, None)
        stream = self.stream
        stream.extend(data[2:])
        self.rx = (self.rx + len(data) - 2) % 65536
        self.send(0x52, struct.pack("<I", 4096 - len(stream)), num)
        events = []
        while len(stream) >= 4:
            length, kind, rid = struct.unpack_from("<HBB", stream)
            require(4 <= length <= 4096, "bad message length")
            if len(stream) < length:
                break
            payload = bytes(stream[4:length])
            del stream[:length]
            if 1 <= kind <= 4:
                continue
            require(kind in (0x12, 0x14, 0x43), f"unexpected message {kind:#x}")
            value = payload if kind == 0x14 else struct.unpack("<I", payload)[0]
            events.append((kind, rid, value))
        return events

    def message(self, op, mid, body=b"", seconds=1):
        seq = self._submit(op, mid, body)
        deadline = time.monotonic() + seconds
        ack = False
        result = None
        while not ack or result is None:
            for kind, rid, value in self._events(deadline):
                if kind is None:
                    require(rid == seq, "unexpected ACK")
                    ack = True
                    continue
                expected = {0x90: 0x43, 0x31: 0x14}.get(op, 0x12)
                require(kind == expected and rid == mid, f"unexpected {kind=:x} {rid=}")
                result = value
        return result

    def probe(self, initialize=False):
        self.initialized_mode = False
        require(not self.started, "use a fresh session")
        self.started = True
        self.exchange(1, struct.pack("<I", self.session))
        info = {"transport": self.exchange(2)}
        require(info["transport"] == 2026061800, info)
        require(self.exchange(3) >= 23 and self.exchange(4) >= 1, "transport limits")
        for mid, (name, op, expected) in enumerate(
            [
                ("protocol", 0x20, 2026061806),
                ("device", 0x22, 0x12),
                ("firmware", 0x21, 2026101400),
                ("mode", 0x32, 0x1010),
            ]
        ):
            info[name] = self.message(op, mid)
            if name == "mode" and info[name] == 0 and initialize:
                # Official Message_u32, id 0. This firmware also returns a
                # RET_U32; consume it before querying the new mode.
                # Never reset pairings/settings with RESET_TO_CONTROLLER.
                self.message(0x33, 0, struct.pack("<I", 0x1010))
                time.sleep(0.5)
                info[name] = self.message(op, 5)
                self.initialized_mode = True
            require(info[name] == expected, f"unexpected {name}: {info[name]}")
        self.info = info.copy()
        self.ready = True
        return info

    def connected(self):
        require(self.ready, "probe required or session lost")
        self.ready = False
        mode, status = struct.unpack("<IB", self.message(0x31, 4))
        require(mode == 0x1010, "controller mode changed")
        self.ready = True
        return bool(status & 1)

    def _command(self, body):
        require(self.ready, "probe required or session lost")
        self.ready = False  # No retries or additional writes after an uncertain result.
        mid = self.command_id
        self.command_id = (mid + 1) % 256
        start = time.perf_counter_ns()
        stamp = self.message(0x90, mid, body, seconds=2)
        end = time.perf_counter_ns()
        self.ready = True
        return dict(
            command_id=mid,
            report_hex=body.hex(),
            send_start_ns=start,
            finished_rx_ns=end,
            device_timestamp=stamp,
        )

    def release(self):
        return self._command(report(NEUTRAL_MS))

    def pulse(self, ms, buttons=(), **axes):
        """One bounded input followed by a neutral command. Single caller only."""
        if not self.connected():
            raise IOError("Switch 2 USB disconnected")
        action = self._command(report(ms, buttons, **axes))
        return action, self.release()


def connect(name):
    target = next((p for p in comports() if p.device == name), None)
    if target is None:
        raise IOError(f"Controller port {name} is unavailable")
    expected_serial = os.environ.get("MKW_RL_CONTROLLER_SERIAL")
    if not expected_serial:
        raise ValueError("Set MKW_RL_CONTROLLER_SERIAL to your CH343 serial number")
    require(
        (target.vid, target.pid, target.serial_number)
        == (0x1A86, 0x55D3, expected_serial),
        "expected CH343 not found",
    )
    port = serial.Serial(None, 921600, timeout=0.003, write_timeout=0.3)
    port.dtr = port.rts = False
    port.port = name
    port.open()
    return port


@contextmanager
def controller(name=None):
    port_name = name or os.environ.get("MKW_RL_COM_PORT", "COM5")
    with connect(port_name) as port:
        board = Board(port)
        board.probe(initialize=True)
        if board.initialized_mode:
            deadline = time.monotonic() + 5
            while not board.connected():
                if time.monotonic() >= deadline:
                    raise IOError(
                        "Wired controller enabled but Switch USB not connected"
                    )
                time.sleep(0.25)
        yield board
