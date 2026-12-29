import http.client
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

import cv2 as cv
import numpy as np

from bridge.hud import ROOT
from bridge.pabb2 import report
from dashboard import HOST, PORT, Dashboard, ThreadingHTTPServer, event_rows
from hardware import CaptureUnavailable
from learner import Replay
from main import config
from runner import episode
from sessions import write_json
from telemetry import PreviewWriter


class FrameClock:
    def __init__(self, frames):
        self.frames = iter(frames)
        self.now = 0

    def snapshot(self, *args):
        frame = next(self.frames)
        self.now = frame[0]
        return frame

    def time(self):
        return self.now


class TelemetryTests(unittest.TestCase):
    def test_stale_decision_refreshes_without_sending_or_learning_old_action(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            nav, board = Mock(), Mock(ready=True)
            agent = Mock(training=True, mode="train", epsilon=1, steps=0, updates=0)
            agent.loss = agent.mean_q = None
            old_image = np.zeros((405, 720, 3), np.uint8)
            fresh_image = np.full_like(old_image, 90)
            hud = dict(cue="running", timer_ms=1000, lap=1, digit_error=0.02)
            clock = FrameClock(
                [
                    (0, old_image, hud, {}, 0.0),
                    (160_000_000, fresh_image, dict(hud, timer_ms=1160), {}, 0.004),
                    (340_000_000, fresh_image, dict(hud, timer_ms=1340), {}, 0.005),
                ]
            )
            actions = iter((12, 6))

            def select_action(_):
                action = next(actions)
                if action == 12:
                    clock.now += 120_000_000
                return action, "random"

            agent.choose.side_effect = select_action
            board._command.side_effect = lambda *_: {"send_start_ns": clock.now}
            board.release.side_effect = lambda: {"send_start_ns": clock.now}
            with (
                patch("runner.snapshot", side_effect=clock.snapshot) as snapshot,
                patch("runner.time.perf_counter_ns", side_effect=clock.time),
            ):
                result = episode(nav, board, agent, folder, config(), 0.46)
            board._command.assert_called_once_with(report(150, ("A",), lx=0))
            self.assertEqual(snapshot.call_args_list[1].args[-1], 152_000_000)
            self.assertEqual(result["observation_refreshes"], 1)
            self.assertEqual(result["actions"], 1)
            self.assertEqual(result["valid"], 1)
            agent.learn.assert_called_once()
            state, action, reward, *_ = agent.learn.call_args.args
            self.assertTrue(np.all(state == 90))
            self.assertEqual(action, 6)
            self.assertAlmostEqual(reward, 0.098)

    def test_capture_break_after_command_does_not_store_unobserved_transition(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            nav, board = Mock(), Mock(ready=True)
            agent = Mock(training=True, mode="train", epsilon=1, steps=0, updates=0)
            agent.loss = agent.mean_q = None
            agent.choose.return_value = (6, "random")
            board._command.return_value = {"send_start_ns": 0}
            frame = cv.imread(str(ROOT / "verified12.jpg"))
            hud = dict(cue="running", timer_ms=1000, lap=1, digit_error=0.02)
            with (
                patch(
                    "runner.snapshot",
                    side_effect=[
                        (0, frame, hud, {}, 0.0),
                        CaptureUnavailable("Capture disconnected after input"),
                    ],
                ),
                patch("runner.time.perf_counter_ns", return_value=0),
                self.assertRaises(CaptureUnavailable),
            ):
                episode(nav, board, agent, folder, config(), 30)
            board._command.assert_called_once()
            board.release.assert_called_once()
            agent.learn.assert_not_called()
            agent.save.assert_called_once()
            failure = next((folder / "episodes").glob("*.failure.json"))
            self.assertEqual(json.loads(failure.read_bytes())["actions"], 1)

    def test_episode_records_actual_input_and_reward_breakdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            nav, board, agent = (
                Mock(),
                Mock(ready=True),
                Mock(training=True, mode="train"),
            )
            agent.device = "cpu"
            agent.steps = agent.updates = 0
            agent.epsilon, agent.loss, agent.mean_q = 1, None, None
            agent.choose.return_value = (6, "random")
            agent.action_scores.return_value.tolist.return_value = list(range(18))
            frame = cv.imread(str(ROOT / "verified12.jpg"))
            board._command.return_value = dict(
                send_start_ns=0, report_hex="960004000800808080"
            )
            hud = dict(cue="running", timer_ms=1000, lap=1, digit_error=0.02)
            next_hud = dict(hud, timer_ms=1200)
            lost = dict(hud, cue="unknown", timer_ms=None)
            clock = FrameClock(
                [
                    (0, frame, hud, {}, 0.0),
                    (200000000, frame, next_hud, {}, 0.003),
                    (3500000000, frame, lost, {}, None),
                ]
            )
            with (
                PreviewWriter(folder) as preview,
                patch("runner.snapshot", side_effect=clock.snapshot),
                patch("runner.time.perf_counter_ns", side_effect=clock.time),
            ):
                result = episode(
                    nav,
                    board,
                    agent,
                    folder,
                    config(),
                    30,
                    preview=preview,
                    keep_video=True,
                )
            token = result["episode"]
            rows, _ = event_rows(folder / "episodes" / f"{token}.jsonl")
            self.assertEqual(rows[0]["action"], 6)
            self.assertEqual(rows[0]["kind"], "random")
            self.assertEqual(rows[0]["trace"]["q_values"], list(range(18)))
            self.assertEqual(
                rows[0]["trace"]["reward_parts"],
                dict(
                    progress=0.3,
                    action=-0.002,
                    finish=0.0,
                    brake=0.0,
                    offroad=0.0,
                    rescue=0.0,
                    r_hold=0.0,
                    r_repeat=0.0,
                ),
            )
            self.assertAlmostEqual(rows[0]["reward"], 0.298)
            self.assertTrue(rows[0]["trace"]["replay_added"])
            self.assertEqual(rows[1]["trace"]["reward_status"], "next_progress_missing")
            self.assertEqual(agent.learn.call_count, 1)
            self.assertTrue((folder / "episodes" / f"{token}.mp4").is_file())
            preview = json.loads((folder / "live_preview.json").read_bytes())
            self.assertEqual(preview["episode"], token)
            self.assertTrue(preview["inputs"])

    def test_long_r_is_one_command_and_short_r_spam_is_penalized(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            nav, board, agent = (
                Mock(),
                Mock(ready=True),
                Mock(training=True, mode="train"),
            )
            agent.steps, agent.updates, agent.epsilon = 0, 0, 1
            agent.loss = agent.mean_q = None
            agent.choose.side_effect = [(a, "random") for a in (7, 7, 18, 19, 6)]
            nav.cam.recent_between.return_value = []
            board._command.side_effect = [
                {"send_start_ns": t * 1000000} for t in (0, 200, 400, 1100, 2000)
            ]
            board.release.side_effect = [
                {"send_start_ns": 1050000000},
                {"send_start_ns": 1950000000},
                None,
            ]
            frame = cv.imread(str(ROOT / "verified12.jpg"))
            hud = dict(cue="running", timer_ms=1000, lap=1, digit_error=0.02)
            lost = dict(hud, cue="unknown", timer_ms=None)
            clock = FrameClock(
                [
                    (0, frame, hud, {}, 0.0),
                    (200000000, frame, dict(hud, timer_ms=1200), {}, 0.001),
                    (400000000, frame, dict(hud, timer_ms=1400), {}, 0.002),
                    (1100000000, frame, dict(hud, timer_ms=2100), {}, 0.005),
                    (2000000000, frame, dict(hud, timer_ms=3000), {}, 0.005),
                    (5200000000, frame, lost, {}, None),
                ]
            )
            with (
                patch("runner.snapshot", side_effect=clock.snapshot) as snapshot,
                patch("runner.time.perf_counter_ns", side_effect=clock.time),
            ):
                summary = episode(nav, board, agent, folder, config(), 30)
            self.assertEqual(
                board._command.call_args_list,
                [
                    call(report(150, ("A", "R"), lx=0)),
                    call(report(150, ("A", "R"), lx=0)),
                    call(report(650, ("A", "R"), lx=48)),
                    call(report(850, ("A", "R"), lx=128)),
                    call(report(150, ("A",), lx=0)),
                ],
            )
            self.assertEqual(board.release.call_count, 3)
            self.assertEqual(snapshot.call_args_list[3].args[2], 1082000000)
            rows, _ = event_rows(folder / "episodes" / f"{summary['episode']}.jsonl")
            self.assertEqual(
                [row["reward_parts"]["r_repeat"] for row in rows[:4]],
                [0.0, -0.02, 0.0, 0.0],
            )
            self.assertEqual(
                [row["reward_parts"]["r_hold"] for row in rows[:4]],
                [0.0, 0.0, 0.006, 0.0],
            )
            self.assertEqual(summary["penalties"]["r_repeat"], -0.02)
            self.assertEqual(summary["r_hold_bonus"], 0.006)

    def test_brake_and_delayed_rescue_share_one_real_transition(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            nav, board, agent = (
                Mock(),
                Mock(ready=True),
                Mock(training=True, mode="train"),
            )
            agent.steps, agent.updates, agent.epsilon = 0, 0, 1
            agent.loss = agent.mean_q = None
            agent.choose.return_value = (12, "random")
            agent.learn.return_value = 17
            board._command.return_value = {"send_start_ns": 0}
            frame = cv.imread(str(ROOT / "verified12.jpg"))
            running = dict(cue="running", timer_ms=1000, lap=1, digit_error=0.02)
            lost = dict(running, cue="unknown", timer_ms=None)
            with (
                patch(
                    "runner.snapshot",
                    side_effect=[
                        (0, frame, running, {}, 0.0),
                        (200000000, frame, lost, {}, None),
                        (400000000, frame, lost, {}, None),
                        (3300000000, frame, lost, {}, None),
                    ],
                ),
                patch(
                    "runner.DrivingEvents.update",
                    side_effect=[{"kind": None}, {"kind": "rescue"}, {"kind": None}],
                ),
                patch("runner.time.perf_counter_ns", return_value=0),
            ):
                summary = episode(nav, board, agent, folder, config(), 30)
            rows, _ = event_rows(folder / "episodes" / f"{summary['episode']}.jsonl")
            self.assertAlmostEqual(rows[0]["reward"], -0.012)
            self.assertEqual(rows[0]["reward_status"], "penalty_only")
            self.assertEqual(rows[1]["penalty_credit_index"], 0)
            self.assertEqual(rows[1]["reward"], -2.0)
            self.assertEqual(summary["valid"], 1)
            self.assertAlmostEqual(summary["reward"], -2.012)
            agent.learn.assert_called_once()
            agent.add_delayed_reward.assert_called_once_with(17, -2.0, False)

    def test_late_reward_updates_only_the_original_replay_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            replay = Replay(Path(tmp) / "memory.sqlite", 2)
            state = np.zeros((4, 84, 84), np.uint8)
            try:
                replay.add(state, 12, -0.012, state[-1], False, False)
                replay.add(state, 6, 0.3, state[-1], False, False)
                replay.add_delayed_reward(1, -1.0)
                values = replay.db.execute(
                    "SELECT id,reward FROM replay ORDER BY id"
                ).fetchall()
                self.assertEqual(values, [(1, -1.012), (2, 0.3)])
                self.assertEqual(replay.total, 2)
            finally:
                replay.db.close()

    def test_recovery_fade_keeps_episode_alive_and_charges_one_penalty(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            nav, board, agent = (
                Mock(),
                Mock(ready=True),
                Mock(training=True, mode="train"),
            )
            nav.cam.recent_between.return_value = []
            agent.steps, agent.updates, agent.epsilon = 0, 0, 1
            agent.loss = agent.mean_q = None
            agent.choose.return_value = (6, "random")
            agent.learn.return_value = 17
            board._command.return_value = {"send_start_ns": 0}
            frame = cv.imread(str(ROOT / "verified12.jpg"))
            black = np.zeros_like(frame)
            running = dict(cue="running", timer_ms=1000, lap=1, digit_error=0.02)
            lost = dict(running, cue="unknown", timer_ms=None)
            marker = dict(map_x=1219, map_y=499, map_score=0.85)
            clock = FrameClock(
                [
                    (0, frame, running, marker, 0.0),
                    (200000000, frame, dict(running, timer_ms=1200), marker, 0.001),
                    (400000000, black, dict(lost, cue="loading"), {}, None),
                    (580000000, black, lost, {}, None),
                    (660000000, frame, lost, marker, None),
                    (760000000, frame, lost, marker, None),
                    (850000000, frame, dict(running, timer_ms=1850), {}, None),
                    (1030000000, frame, dict(running, timer_ms=2030), marker, 0.001),
                    (4100000000, frame, lost, {}, None),
                ]
            )
            board._command.side_effect = lambda *_: {"send_start_ns": clock.now}
            with (
                patch("runner.snapshot", side_effect=clock.snapshot),
                patch("driving_events.DrivingEvents.match_rescue", return_value=0.59),
                patch("runner.time.perf_counter_ns", side_effect=clock.time),
            ):
                summary = episode(nav, board, agent, folder, config(), 30)
            rows, _ = event_rows(folder / "episodes" / f"{summary['episode']}.jsonl")
            self.assertEqual(summary["penalties"]["rescue"], -2.0)
            self.assertEqual(
                rows[5]["driving_event"]["rescue_evidence"], "fade_and_stable_marker"
            )
            self.assertEqual(rows[5]["reward_parts"]["rescue"], -2.0)
            self.assertEqual(rows[5]["penalty_credit_index"], 1)
            self.assertIsNone(rows[6]["driving_event"]["kind"])
            self.assertEqual(board._command.call_count, 4)

    def test_read_only_endpoints_with_live_and_saved_episode(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Path(tmp)
            bucket = store / "sessions" / "train"
            root = bucket / "100" / "episodes"
            root.mkdir(parents=True)
            write_json(bucket / "active.json", {"id": "100"})
            log = root / "200.jsonl"
            log.write_bytes(b'{"t":1}\n{"t":')
            write_json(root / "200.json", {"episode": "200"})
            (root / "200.mp4").write_bytes(b"0123456789")
            with ThreadingHTTPServer((HOST, 0), Dashboard) as server:
                server.store = store
                worker = threading.Thread(target=server.serve_forever, daemon=True)
                worker.start()

                def request(path, extra=None):
                    with_connection = http.client.HTTPConnection(
                        HOST, server.server_port, timeout=3
                    )
                    try:
                        with_connection.request(
                            "GET",
                            path,
                            headers={"Host": f"{HOST}:{PORT}", **(extra or {})},
                        )
                        response = with_connection.getresponse()
                        return response.status, response.read()
                    finally:
                        with_connection.close()

                try:
                    status, page = request("/")
                    self.assertEqual(status, 200)
                    self.assertIn(b'href="/app.css"', page)
                    self.assertEqual(
                        json.loads(request("/api/catalog")[1])["episodes"], ["200"]
                    )
                    url = "/api/episode?session=100&episode=200"
                    first = json.loads(request(url)[1])
                    self.assertEqual(first["rows"], [{"t": 1}])
                    self.assertTrue(first["video"])
                    with log.open("ab") as stream:
                        stream.write(b"2}\n")
                    self.assertEqual(
                        json.loads(request(url + f"&offset={first['offset']}")[1])[
                            "rows"
                        ],
                        [{"t": 2}],
                    )
                    self.assertEqual(
                        request(
                            "/api/video?session=100&episode=200", {"Range": "bytes=2-4"}
                        ),
                        (206, b"234"),
                    )
                    self.assertEqual(request("/api/catalog?group=../train")[0], 400)
                finally:
                    server.shutdown()
                    worker.join()
