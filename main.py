import argparse
from contextlib import nullcontext
import json
import math
import shutil
import time
from pathlib import Path
import cv2 as cv
import torch
import yaml
from serial.tools.list_ports import comports

from hardware import (
    RACE_SCREENS,
    START_SCREENS,
    Camera,
    Navigator,
    RecoverableRunError,
    connected,
)
from bridge.hud import ROOT as BRIDGE
from learner import Agent, ACTIONS
from progress import audit
from runner import EpisodeInterrupted, episode
from sessions import ROOT, lock, read_json, session, stats, storage, write_json
from telemetry import PreviewWriter


RECOVERY_DELAYS = (1, 2, 4, 8, 15, 15, 15, 15)


def run_episodes(args, cfg, base, output, agent, preview):
    nav = Navigator(None, output)
    camera = Camera()
    completed = failures = 0
    entry = START_SCREENS[args.start]
    while completed < args.episodes:
        try:
            if shutil.disk_usage(base).free < 1024**3:
                raise IOError("Less than 1 GiB available")
            with camera as cam:
                nav.cam = cam
                allowed, timeout = nav.recovery_entry(entry)
                first = nav.stable(allowed, timeout)
                print("Entry", first, flush=True)
                with connected() as board:
                    nav.navigate(board, allowed, timeout)
                    entry = RACE_SCREENS
                    while completed < args.episodes:
                        if shutil.disk_usage(base).free < 1024**3:
                            raise IOError("Less than 1 GiB available")
                        print(f"Episode {completed + 1}/{args.episodes}", flush=True)
                        result = episode(
                            nav,
                            board,
                            agent,
                            output,
                            cfg,
                            args.seconds,
                            preview=preview,
                            keep_video=args.keep_video,
                        )
                        if result["reason"] == "hud_timeout":
                            raise EpisodeInterrupted("HUD unreadable for 3 seconds")
                        completed += 1
                        failures = 0
                        if completed < args.episodes:
                            nav.restart(board)
        except RecoverableRunError as exc:
            # Hardware scopes have closed. Leave the SQLite replay and model
            # open, and count only attempts that reached a normal ending.
            delay = (
                RECOVERY_DELAYS[failures] if failures < len(RECOVERY_DELAYS) else None
            )
            event = dict(
                time_ns=time.time_ns(),
                episode=min(completed + 1, args.episodes),
                completed=completed,
                steps=agent.steps,
                updates=agent.updates,
                failure=type(exc).__name__,
                detail=str(exc),
                retry_seconds=delay,
            )
            with (output / "recoveries.jsonl").open("a", encoding="utf8") as log:
                print(json.dumps(event, ensure_ascii=False), file=log)
            if completed == args.episodes:
                print(f"Run complete. Controller cleanup: {exc}", flush=True)
                break
            if delay is None:
                raise RuntimeError(
                    f"Recovery exhausted after {len(RECOVERY_DELAYS)} retries. "
                    f"{completed}/{args.episodes} episodes completed. "
                    f"See {output / 'recoveries.jsonl'}"
                ) from exc
            failures += 1
            print(
                f"Recovery {failures}/{len(RECOVERY_DELAYS)} in {delay}s: {exc}",
                flush=True,
            )
            time.sleep(delay)
    print(f"Completed {completed}/{args.episodes} episodes.", flush=True)


def config():
    c = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf8"))
    if not (
        1 <= c["batch_size"] <= c["warmup"] <= c["capacity"]
        and 0 <= c["epsilon_min"] <= 1
        and 0 < c["gamma"] <= 1
        and 50 <= c["action_ms"] <= 300
        and 0 < c["learning_rate"] < 1
        and min(c["target_every"], c["train_every"], c["decay_steps"]) > 0
        and all(
            math.isfinite(c[key]) and c[key] >= 0
            for key in (
                "brake_cost",
                "offroad_cost",
                "rescue_cost",
                "r_hold_bonus",
                "r_repeat_cost",
            )
        )
        and 0 < c["r_repeat_window_ms"] <= 2000
    ):
        raise ValueError("Invalid config")
    return c


def run(args, cfg, base):
    folder = session(base, args.mode)
    output = folder / "evaluation" if args.mode.startswith("eval") else folder
    output.mkdir(exist_ok=True)
    profile = dict(config=cfg, conditions=read_json(BRIDGE / "conditions20.json"))
    if not (folder / "profile.json").exists():
        write_json(folder / "profile.json", profile)
    old = read_json(folder / "profile.json")
    if old["conditions"] != profile["conditions"] or any(
        old["config"][k] != cfg[k]
        for k in ("capacity", "action_ms", "gamma", "learning_rate")
    ):
        raise ValueError(
            "Session parameters changed. Use Reset_Simple_RL.cmd to keep the previous session."
        )
    agent = Agent(folder, cfg, args.mode)
    print(
        "Session",
        output,
        "device",
        agent.device,
        "steps",
        agent.steps,
        "updates",
        agent.updates,
        flush=True,
    )
    if args.telemetry:
        print("Live telemetry: run Dashboard.cmd (http://127.0.0.1:18766/)", flush=True)
    try:
        preview_context = PreviewWriter(output) if args.telemetry else nullcontext()
        with preview_context as preview:
            run_episodes(args, cfg, base, output, agent, preview)
        print("Recent", stats(output))
    finally:
        agent.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode",
        nargs="?",
        default="check",
        choices=[
            "check",
            "screen",
            "audit",
            "train",
            "random",
            "eval",
            "explore",
            "eval-explore",
            "reset",
            "stats",
            "dashboard",
        ],
    )
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--start", choices=START_SCREENS, default="auto")
    parser.add_argument("--video", type=Path)
    parser.add_argument(
        "--telemetry",
        action="store_true",
        help="Record detailed decisions and live preview",
    )
    parser.add_argument(
        "--keep-video", action="store_true", help="Keep each episode MP4 for analysis"
    )
    parser.add_argument(
        "--group", choices=["train", "random", "explore"], default="train"
    )
    args = parser.parse_args()
    cfg = config()
    if args.mode == "dashboard":
        from dashboard import serve

        serve(cfg)
        return
    if args.seconds is None:
        args.seconds = cfg["episode_seconds"]
    if not 1 <= args.seconds <= 590 or args.episodes < 1:
        parser.error("Require 1..590 seconds and positive episodes")
    cv.setNumThreads(2)
    torch.set_num_threads(4)
    if args.mode == "audit":
        if not args.video:
            parser.error("--video required")
        print(audit(args.video, cfg))
        return
    if args.mode == "check":
        nav = Navigator(None, None)
        print(
            "GPU:", torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU"
        )
        print(
            "Actions:",
            len(ACTIONS),
            "menu states:",
            len(nav.route.steps),
            "COM:",
            [p.device for p in comports()],
        )
        print("Default storage:", cfg["storage"], "warmup:", cfg["warmup"])
        return
    with lock(ROOT / "local_data" / "active.lock"):
        if args.mode == "screen":
            with Camera() as cam:
                nav = Navigator(cam, ROOT / "local_data")
                print(
                    nav.stable(
                        set(nav.route.steps)
                        | {
                            "grid",
                            "retry",
                            "race",
                            "restart",
                            "resume",
                            "course_map",
                            "home_move_left",
                        }
                    )
                )
            return
        base = storage(cfg)
        if args.mode == "reset":
            print("New session:", session(base, args.group, reset=True))
        elif args.mode == "stats":
            for group in ("train", "random", "explore"):
                bucket = base / "sessions" / group
                if (bucket / "active.json").exists():
                    folder = session(base, group)
                    print(
                        group, stats(folder), "evaluation", stats(folder / "evaluation")
                    )
        else:
            run(args, cfg, base)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted. Checkpoint saved if a training episode was active.")
        raise SystemExit(130)
