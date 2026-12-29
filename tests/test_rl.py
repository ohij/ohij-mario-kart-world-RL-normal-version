import random
import io
import json
import tempfile
import unittest
import struct
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch
import cv2 as cv
import numpy as np
import torch
from bridge.hud import ROOT, selected
from bridge.pabb2 import report
from hardware import (
    START_SCREENS,
    Camera,
    CaptureUnavailable,
    ControllerUnavailable,
    NavigationTimeout,
    Navigator,
)
from driving_events import DrivingEvents
from learner import ACTIONS, Agent, Replay, network, targets
from main import RECOVERY_DELAYS, config, run_episodes
from progress import Tracker, reward
from runner import episode
from sessions import session, storage, write_json
from bridge.finish import Race


class Tests(unittest.TestCase):
    def test_clock_offset_at_fifty_seconds(self):
        from bridge.hud import Vision, DIGIT_X

        vision = Vision()
        frame = np.zeros((720, 1280, 3), np.uint8)
        for i, (x, num) in enumerate(zip(DIGIT_X, [0, 5, 5, 3, 5, 8])):
            x -= 2 if i == 1 else 0
            frame[36:71, x - 13 : x + 13, 1] = (
                vision.digits[vision.values == num][0] * 255
            )
        self.assertEqual(vision.hud(frame)["timer_ms"], 55358)
        frame[36:71, 1085:1115] = 0
        self.assertIsNone(vision.hud(frame)["timer_ms"])

    def test_hud_loss_truncates_without_reward(self):
        with tempfile.TemporaryDirectory() as tmp:
            nav, board, agent = (
                Mock(),
                Mock(ready=True),
                Mock(training=False, mode="random"),
            )
            agent.choose.return_value = (0, "random")
            board._command.return_value = {"send_start_ns": 0}
            agent.steps = agent.updates = 0
            agent.epsilon = 1.0
            agent.loss = agent.mean_q = None
            frame = cv.imread(str(ROOT / "verified12.jpg"))
            initial = dict(cue="running", timer_ms=1000, lap=1, digit_error=0.02)
            lost = dict(cue="unknown", timer_ms=None, lap=1, digit_error=0.2)
            with (
                patch(
                    "runner.snapshot",
                    side_effect=[
                        (0, frame, initial, {}, 0.0),
                        (3100000000, frame, lost, {}, None),
                    ],
                ),
                patch("runner.time.perf_counter_ns", return_value=0),
            ):
                result = episode(nav, board, agent, Path(tmp), config(), 60)
            self.assertEqual(result["reason"], "hud_timeout")
            agent.learn.assert_not_called()
            board.release.assert_called_once()
            agent.save.assert_called_once()

    def test_storage_migration_and_session_isolation(self):
        with tempfile.TemporaryDirectory() as tmp, patch("sessions.ROOT", Path(tmp)):
            target = Path(tmp) / "disk"
            local = Path(tmp) / "local_data" / "simple_rl"
            folder = session(local, "train")
            (folder / "sentinel").write_bytes(b"live")
            write_json(local / "transfer_pending.json", dict(destination=str(target)))
            cfg = dict(storage=str(target))
            self.assertEqual(storage(cfg), target)
            self.assertEqual(
                (session(target, "train") / "sentinel").read_bytes(), b"live"
            )
            self.assertEqual(storage(cfg), target)
            self.assertNotEqual(session(target, "explore"), session(target, "train"))
            self.assertEqual(session(target, "eval"), session(target, "train"))
            old = session(target, "train")
            self.assertNotEqual(session(target, "train", True), old)
            self.assertTrue((old / "sentinel").exists())

    def test_menu_only_never_earns_bonus(self):
        race = Race()
        for i in range(10):
            self.assertIsNone(race.update(dict(cue="unknown"), i * 0.15, True))

    def test_finish_with_ordered_laps(self):
        race = Race()
        for i in range(100):
            lap = min(3, 1 + i // 20)
            h = dict(
                lap=lap,
                cue="running",
                timer_ms=100 + min(80, i) * 150,
                digit_error=0.05,
            )
            self.assertIsNone(race.update(h, i * 0.15))
        for i in range(3):
            result = race.update(dict(cue="unknown"), 15 + i * 0.15, True)
        self.assertEqual(result["timer_ms"], 12100)

    def test_restart_commands(self):
        board = Mock()
        nav = Navigator(None, None)
        with (
            patch.object(
                nav,
                "stable",
                side_effect=[
                    "race",
                    "race",
                    "resume",
                    "resume",
                    "restart",
                    "restart",
                    "grid",
                ],
            ),
            patch("hardware.time.sleep"),
        ):
            nav.restart(board)
        board._command.assert_called_once()
        self.assertEqual(board.pulse.call_count, 2)
        board.pulse.assert_called_with(80, ["A"])

    def test_restart_recovers_after_unacknowledged_pause_without_resending_plus(self):
        nav = Navigator(None, None)
        board = Mock(ready=True)
        screens = iter(
            ["race", "race", "resume", "resume", "resume", "restart", "restart", "grid"]
        )

        def stable(allowed, timeout=6):
            state = next(screens)
            self.assertIn(state, allowed)
            return state

        board._command.side_effect = TimeoutError("Pause response lost")
        with (
            patch.object(nav, "stable", side_effect=stable),
            patch("hardware.time.sleep"),
        ):
            with self.assertRaises(ControllerUnavailable):
                nav.restart(board)
            allowed, timeout = nav.recovery_entry(START_SCREENS["auto"])
            nav.navigate(board, allowed, timeout)
        board._command.assert_called_once()
        self.assertEqual(
            board.pulse.call_args_list, [call(65, dpad=4), call(80, ["A"])]
        )

    def test_camera_skips_old_packets_and_accepts_fresh_one(self):
        cam = Camera()
        cam.last = 0
        cam.web = Mock()
        frame = np.zeros((720, 1280, 3), np.uint8)
        cam.web.next.side_effect = [
            (0, (1_000_000, 0, 0), b"old"),
            (0, (125_000_000, 0, 0), b"fresh"),
        ]
        with (
            patch("hardware.cv.imdecode", return_value=frame),
            patch("hardware.time.perf_counter_ns", return_value=140_000_000),
        ):
            stamp, returned = cam.next()
        self.assertEqual(stamp, 125_000_000)
        self.assertIs(returned, frame)

    def test_auto_entry_recognizes_dim_retry_and_requires_retry_focus(self):
        nav = Navigator(None, None)
        retry = cv.imread(str(ROOT / "retry181.jpg"))
        dim = np.clip(retry.astype(float) * 0.28 - 13, 0, 255).astype(np.uint8)
        self.assertEqual(nav.identify(dim, START_SCREENS["auto"]), "retry")
        dim[89:115, 435:620] = dim[89:115, 435:620, ::-1].copy()
        self.assertFalse(selected(dim))
        self.assertFalse(selected(np.zeros_like(dim)))

    def test_supervisor_finishes_1000_episodes_with_injected_failures(self):
        goal = 1000
        args = SimpleNamespace(
            start="auto", episodes=goal, seconds=60, keep_video=False
        )
        agent = Mock(steps=19124, updates=3532)
        cfg = config()
        completed = 0
        interrupted = set()

        def drive(nav, board, learner, *_args, **_kwargs):
            nonlocal completed
            self.assertIs(learner, agent)
            if completed % 11 == 0 and completed not in interrupted:
                interrupted.add(completed)
                fault = completed // 11 % 3
                if fault == 0:
                    raise CaptureUnavailable("injected capture drop")
                if fault == 1:
                    raise ControllerUnavailable("injected controller timeout")
                return {"reason": "hud_timeout"}
            completed += 1
            agent.steps += 1
            return {"reason": "limit"}

        def restart(_board):
            if completed % 17 == 0:
                raise NavigationTimeout("injected restart delay")

        with (
            tempfile.TemporaryDirectory() as tmp,
            redirect_stdout(io.StringIO()) as trace,
            patch("main.Camera") as camera,
            patch("main.Navigator") as navigator,
            patch("main.connected"),
            patch("main.episode", side_effect=drive),
            patch("main.time.sleep"),
            patch("main.shutil.disk_usage", return_value=SimpleNamespace(free=2**40)),
        ):
            path = Path(tmp)
            nav = navigator.return_value
            nav.recovery_entry.side_effect = lambda allowed: (allowed, 1)
            nav.stable.return_value = "race"
            nav.restart.side_effect = restart
            run_episodes(args, cfg, path, path, agent, None)
            log = [
                json.loads(line)
                for line in (path / "recoveries.jsonl").read_text().splitlines()
            ]
        self.assertEqual(completed, goal)
        self.assertEqual(agent.steps, 19124 + goal)
        self.assertEqual(len(log), 91 + 58)
        self.assertEqual(camera.return_value.__enter__.call_count, 1 + len(log))
        self.assertTrue(all(event["retry_seconds"] in RECOVERY_DELAYS for event in log))
        self.assertIn("Episode 1000/1000", trace.getvalue())
        self.assertIn("race", nav.recovery_entry.call_args_list[0].args[0])

    def test_supervisor_stops_persistent_unknown_screen_without_opening_controller(
        self,
    ):
        args = SimpleNamespace(start="auto", episodes=1, seconds=60, keep_video=False)
        with (
            tempfile.TemporaryDirectory() as tmp,
            redirect_stdout(io.StringIO()),
            patch("main.Camera"),
            patch("main.Navigator") as navigator,
            patch("main.connected") as connect,
            patch("main.time.sleep") as sleep,
            patch("main.shutil.disk_usage", return_value=SimpleNamespace(free=2**40)),
        ):
            path = Path(tmp)
            nav = navigator.return_value
            nav.recovery_entry.return_value = START_SCREENS["auto"], 1
            nav.stable.side_effect = NavigationTimeout("Unknown screen")
            with self.assertRaisesRegex(
                RuntimeError, "Recovery exhausted after 8 retries"
            ):
                run_episodes(args, config(), path, path, Mock(steps=7, updates=2), None)
        connect.assert_not_called()
        self.assertEqual(
            sleep.call_args_list, [call(delay) for delay in RECOVERY_DELAYS]
        )

    def test_action_space(self):
        self.assertEqual(len(set(ACTIONS)), 21)
        self.assertEqual([hold for _, _, hold in ACTIONS[18:]], [650, 850, 650])
        for buttons, lx, hold in ACTIONS:
            vals = struct.unpack("<HHBBBBB", report(hold or 150, buttons, lx=lx))
            self.assertTrue(vals[1] & ~38 == 0)
            self.assertEqual(vals[2:], (8, lx, 128, 128, 128))
            self.assertFalse({"A", "B"} <= set(buttons))

    def test_legacy_checkpoint_expands_with_existing_replay_and_adam_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            config_old = dict(
                config(),
                device="cpu",
                batch_size=1,
                warmup=1,
                capacity=4,
                train_every=1,
            )
            state = np.zeros((4, 84, 84), np.uint8)
            (folder / "checkpoints").mkdir()
            (folder / "replay_buffer").mkdir()
            replay = Replay(folder / "replay_buffer/memory.sqlite", 4)
            replay.add(state, 7, 0.1, state[-1], False, False)
            replay.db.close()
            previous = network(18)
            optimizer = torch.optim.Adam(previous.parameters())
            for param in previous.parameters():
                param.grad = torch.ones_like(param)
            optimizer.step()
            torch.save(
                dict(
                    model=previous.state_dict(),
                    target=previous.state_dict(),
                    optimizer=optimizer.state_dict(),
                    steps=1,
                    updates=1,
                    rng=random.Random(42).getstate(),
                ),
                folder / "checkpoints/latest.pt",
            )
            agent = Agent(folder, config_old, "train")
            try:
                self.assertEqual((agent.steps, agent.updates), (1, 1))
                self.assertTrue(
                    torch.equal(agent.model[-1].weight[:18], previous[-1].weight)
                )
                self.assertTrue(
                    torch.equal(
                        agent.model[-1].weight[18:], previous[-1].weight[[7, 9, 11]]
                    )
                )
                moments = agent.opt.state[agent.model[-1].weight]["exp_avg"]
                self.assertTrue(
                    torch.equal(
                        moments[:18], optimizer.state[previous[-1].weight]["exp_avg"]
                    )
                )
                self.assertEqual(torch.count_nonzero(moments[18:]).item(), 0)
                agent.learn(state, 18, 0.2, state[-1], False, False)
                self.assertEqual((agent.steps, agent.updates), (2, 2))
                agent.save()
            finally:
                agent.close()
            restored = Agent(folder, config_old, "train")
            try:
                self.assertEqual((restored.steps, restored.updates), (2, 2))
            finally:
                restored.close()

    def test_rewards(self):
        self.assertAlmostEqual(reward(0.1, 0.103), 0.298)
        self.assertLess(reward(0.1, 0.098), 0)
        self.assertEqual(reward(0.1, 0.1), -0.002)
        self.assertAlmostEqual(reward(0.999, 1, True), 10.098)

    def test_offroad_requires_continuous_confident_positions(self):
        monitor = DrivingEvents(Tracker())
        marker = dict(map_x=1246, map_y=499, map_score=0.90)
        hud = dict(cue="running", timer_ms=1000, lap=1, digit_error=0.02)
        outcomes = []
        for i in range(8):
            hud["timer_ms"] = 1000 + 200 * i
            score = 0.20 if i == 2 else 0.90
            outcomes.append(
                monitor.offroad(dict(marker, map_score=score), hud, i * 0.2, True)[1]
            )
        self.assertEqual(
            outcomes, [False, False, False, False, False, True, False, False]
        )
        self.assertFalse(monitor.rescue(0.55, 1.8))
        self.assertFalse(monitor.rescue(0.82, 2.0))
        self.assertTrue(monitor.rescue(0.82, 2.2))
        self.assertFalse(monitor.rescue(0.95, 2.4))

    def test_rescue_checks_mid_pulse_frames_after_confirmed_race_fade(self):
        monitor = DrivingEvents(Tracker())
        bright = np.full((720, 1280, 3), 180, np.uint8)
        dark = np.zeros_like(bright)
        marker = dict(map_x=1219, map_y=499, map_score=0.80)
        hud = dict(cue="running", timer_ms=10000, lap=1, digit_error=0.02)
        with patch.object(
            monitor, "match_rescue", side_effect=[0.8145, 0.62, 0.72, 0.81, 0.82]
        ):
            self.assertIsNone(monitor.update(bright, hud, marker, 0)["kind"])
            loading = dict(cue="loading")
            self.assertEqual(
                monitor.update(dark, loading, {}, 0.2)["rescue_phase"], "fade"
            )
            monitor.update(dark, loading, {}, 0.3)
            restored = dict(hud, timer_ms=10400)
            result = monitor.update(
                bright, restored, marker, 0.4, intermediate=lambda: [bright, bright]
            )
            self.assertEqual(result["kind"], "rescue")
            self.assertEqual(result["rescue_evidence"], "fade_and_return")
            self.assertEqual(result["rescue_frames"], 3)
            self.assertIsNone(monitor.update(bright, restored, marker, 0.55)["kind"])

    def test_rescue_fade_needs_visual_evidence_and_same_race_clock(self):
        frame = np.full((720, 1280, 3), 180, np.uint8)
        dark = np.zeros_like(frame)
        hud = dict(cue="running", timer_ms=12000, lap=2)
        marker = dict(map_x=1219, map_y=499, map_score=0.80)
        for score, restored in (
            (0.68, dict(hud, timer_ms=12400)),
            (0.82, dict(hud, timer_ms=300, lap=1)),
        ):
            monitor = DrivingEvents(Tracker())
            with patch.object(monitor, "match_rescue", return_value=score):
                self.assertIsNone(monitor.update(frame, hud, marker, 0)["kind"])
                monitor.update(dark, dict(cue="unknown"), {}, 0.2)
                monitor.update(dark, dict(cue="unknown"), {}, 0.3)
                self.assertIsNone(monitor.update(frame, restored, marker, 0.4)["kind"])

    def test_weak_rescue_match_needs_sustained_fade_and_stable_return(self):
        frame = np.full((720, 1280, 3), 180, np.uint8)
        dark = np.zeros_like(frame)
        hud = dict(cue="running", timer_ms=12000, lap=2)
        lost = dict(cue="unknown")
        marker = dict(map_x=1219, map_y=499, map_score=0.80)
        for duration, dx, score, rescued in (
            (0.18, 0, 0.58, True),
            (0.08, 0, 0.58, False),
            (0.18, 5, 0.58, False),
            (0.18, 0, 0.54, False),
        ):
            with self.subTest(duration=duration, dx=dx, score=score):
                monitor = DrivingEvents(Tracker())
                with patch.object(monitor, "match_rescue", return_value=score):
                    monitor.update(frame, hud, marker, 0)
                    monitor.update(dark, lost, {}, 0.86)
                    monitor.update(dark, lost, {}, 0.86 + duration)
                    self.assertIsNone(monitor.update(frame, lost, marker, 1.10)["kind"])
                    restored = dict(hud, timer_ms=13220)
                    result = monitor.update(
                        frame, restored, dict(marker, map_x=1219 + dx), 1.22
                    )
                    self.assertEqual(result["kind"], "rescue" if rescued else None)

    def test_time_limit(self):
        q = targets(
            torch.zeros(2), torch.tensor([1.0, 0.0]), torch.ones((2, 18)), 0.995
        )
        self.assertTrue(torch.allclose(q, torch.tensor([0.0, 0.995])))

    def test_tracking(self):
        t = Tracker()

        def locate(s, y, score=0.8):
            return t.read(
                s,
                dict(cue="running", lap=1, timer_ms=int(1000 * s), digit_error=0.02),
                dict(map_x=1219, map_y=y, map_score=score),
            )

        a, b, c = locate(1, 499), locate(1.15, 494), locate(1.3, 498)
        self.assertLess(a, b)
        self.assertLess(c, b)
        self.assertIsNone(locate(1.45, 497, 0.1))
        self.assertIsNone(locate(1.6, 432))
        self.assertIsNotNone(locate(1.75, 496))

    def test_screens(self):
        n = Navigator(None, None)
        for name, item in n.route.steps.items():
            self.assertEqual(n.identify(item["reference"], {name}), name)
        for name, state in [
            ("verified12", "grid"),
            ("resume", "resume"),
            ("restart", "restart"),
            ("stopped", "race"),
            ("retry181", "retry"),
        ]:
            self.assertEqual(
                n.identify(
                    cv.imread(str(ROOT / (name + ".jpg"))),
                    {"resume", "restart", "race", "grid", "retry"},
                ),
                state,
            )

    def test_home_launch_uses_leftmost_world_with_reordered_tiles(self):
        nav = Navigator(Mock(), None)
        names = ("home_controller", "home_third", "home_second", "home_world")
        frames = {name: nav.route.steps[name]["reference"].copy() for name in names}
        for frame in frames.values():
            # Change the adjacent games' art and titles, leaving the focus outline.
            second = frame[115:254, 214:355].copy()
            frame[115:254, 214:355] = frame[115:254, 367:508]
            frame[115:254, 367:508] = second
            frame[85:106, 210:510] = 233
        frames["grid"] = cv.imread(str(ROOT / "verified12.jpg"))
        for name in (*names, "grid"):
            frames[name] = cv.resize(frames[name], (1280, 720))

        board = Mock()
        expected_pulses = [
            call(150, [], dpad=0),
            call(150, dpad=6),
            call(150, dpad=6),
            call(150, ["A"], dpad=8),
        ]
        sequence = (*names, "grid")
        nav.cam.next.side_effect = lambda: (0, frames[sequence[board.pulse.call_count]])
        with (
            patch("hardware.time.perf_counter_ns", return_value=0),
            patch("hardware.time.sleep"),
        ):
            nav.navigate(board, {"home_controller"})
        self.assertEqual(board.pulse.call_args_list, expected_pulses)

    def test_home_launch_requires_world_and_tile_focus(self):
        nav = Navigator(None, None)
        allowed = {"home_move_left", "home_world"}
        controller = nav.route.steps["home_controller"]["reference"]
        third = nav.route.steps["home_third"]["reference"].copy()
        self.assertIsNone(nav.route.identify(controller, allowed))
        self.assertEqual(nav.route.identify(third, allowed), "home_move_left")
        third[115:254, 65:195] = third[115:254, 217:347]
        self.assertIsNone(nav.route.identify(third, allowed))
        world = nav.route.steps["home_world"]["reference"].copy()
        world[115:210, 65:195] = world[115:210, 217:347]
        self.assertIsNone(nav.route.identify(world, allowed))

    def test_restart_with_bright_map_background(self):
        n = Navigator(None, None)
        frame = n.race.copy()
        frame[210:385, 575:600] = 245
        self.assertEqual(n.identify(frame, {"race"}), "race")
        # A blank white overlay must not match, even with a readable timer.
        frame[210:385, 575:] = 245
        self.assertEqual(n.identify(frame, {"race"}), "unknown")

    def test_restart_recognizes_a_tinted_minimap_after_rescue(self):
        with tempfile.TemporaryDirectory() as tmp:
            n = Navigator(Mock(), Path(tmp))
            board = Mock()
            frame = n.race.copy()
            area = frame[210:385, 575:]
            hsv = cv.cvtColor(area, cv.COLOR_BGR2HSV)
            outline = (hsv[:, :, 1] < 65) & (hsv[:, :, 2] > 165)
            area[:] = (120, 155, 175)
            area[outline] = (155, 190, 210)
            self.assertEqual(n.identify(frame, {"race"}), "race")

            rescue = frame.copy()
            rescue[210:385, 575:] = (120, 155, 175)
            self.assertEqual(n.identify(rescue, {"race"}), "unknown")
            wrong_course = frame.copy()
            wrong_course[210:385, 575:] = np.roll(area, 17, axis=1)
            self.assertEqual(n.identify(wrong_course, {"race"}), "unknown")

            frames = [rescue] * 4 + [frame] * 6
            frames += [n.pause] * 6
            frames += [cv.imread(str(ROOT / "restart.jpg"))] * 6
            frames += [n.grid] * 3
            n.cam.next.side_effect = [(0, img) for img in frames]
            with (
                patch("hardware.time.perf_counter_ns", return_value=0),
                patch("hardware.time.sleep"),
            ):
                n.restart(board)
            board._command.assert_called_once()
            self.assertEqual(
                board.pulse.call_args_list, [call(65, dpad=4), call(80, ["A"])]
            )

    def test_navigation_failures_keep_distinct_capture_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            n = Navigator(Mock(), Path(tmp))
            n.cam.next.return_value = (0, n.race)
            for timestamp in (111, 222):
                with (
                    patch("hardware.time.time_ns", return_value=timestamp),
                    patch("hardware.time.monotonic", side_effect=[0, 0, 2]),
                    self.assertRaisesRegex(RuntimeError, "HUD running, lap=1"),
                ):
                    n.stable({"controller_order"}, timeout=1)
            self.assertEqual(
                sorted(p.name for p in Path(tmp).glob("unknown_screen_*.jpg")),
                ["unknown_screen_111.jpg", "unknown_screen_222.jpg"],
            )

    def test_gpu_learn_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = dict(
                config(),
                warmup=8,
                capacity=12,
                batch_size=8,
                target_every=16,
                decay_steps=32,
            )
            agent = Agent(tmp, cfg, "train")
            print("Training device", agent.device)
            x = np.zeros((4, 84, 84), np.uint8)
            old = agent.model[-1].bias.detach().clone()
            for i in range(16):
                agent.learn(x, 1, 0.3, x[-1], False, False)
            self.assertEqual(agent.updates, 3)
            self.assertFalse(torch.equal(old, agent.model[-1].bias))
            self.assertTrue(torch.equal(agent.model[-1].bias, agent.target[-1].bias))
            agent.save()
            agent.close()
            b = Agent(tmp, cfg, "train")
            self.assertEqual((b.steps, b.updates), (16, 3))
            self.assertTrue(torch.equal(b.model[-1].bias, agent.model[-1].bias))
            for _ in range(4):
                b.learn(x, 1, 0.1, x[-1], False, True)
            self.assertEqual(b.updates, 4)
            b.close()
            e = Agent(tmp, cfg, "eval")
            self.assertEqual(e.epsilon, 0)
            self.assertIsNone(e.buffer)

    def test_camera_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            agent = Agent(tmp, config(), "train")
            board = Mock(ready=True)
            nav = Mock()
            nav.cam.next.side_effect = IOError("disconnect")
            with self.assertRaises(IOError):
                episode(nav, board, agent, Path(tmp), config(), 1)
            board.release.assert_called_once()
            board._command.assert_not_called()
            self.assertTrue(agent.path.exists())
            agent.close()
