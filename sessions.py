"""Session isolation, crash-safe metadata and best-run archives."""

from contextlib import contextmanager
from pathlib import Path
import json
import os
import shutil
import time

ROOT = Path(__file__).resolve().parent


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )
    os.replace(tmp, path)


def read_json(path, fallback=None):
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else fallback


@contextmanager
def lock(path):
    import msvcrt

    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("a+b") as f:
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("Another Simple RL session is active") from exc
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def storage(cfg):
    # Never split an existing session silently across drives. Stage only a new
    # experiment locally, then copy it on the first run with access to D:.
    base = Path(cfg["storage"])
    local = ROOT / "local_data" / "simple_rl"
    flag = local / "transfer_pending.json"
    try:
        base.mkdir(parents=True, exist_ok=True)
        with (base / "write.test").open("ab"):
            pass
    except PermissionError:
        if base.exists() or (local.exists() and not flag.exists()):
            raise
        local.mkdir(parents=True, exist_ok=True)
        if not flag.exists():
            write_json(flag, dict(destination=str(base)))
        print("D: denied. Staging new session in", local, flush=True)
        return local
    if flag.exists():
        if read_json(flag)["destination"] != str(base) or (base / "sessions").exists():
            raise RuntimeError(
                "Storage conflict. Check local_data and D: before continuing."
            )
        if (local / "sessions").exists():
            temp = base / f"transfer_{time.time_ns()}"
            shutil.copytree(local / "sessions", temp)
            temp.rename(base / "sessions")
        flag.rename(local / "transferred.json")
        print("Transferred staged sessions to", base, flush=True)
    return base


def session(base, mode, reset=False):
    group = {"eval": "train", "eval-explore": "explore"}.get(mode, mode)
    bucket = base / "sessions" / group
    active = bucket / "active.json"
    if reset or not active.exists():
        if mode.startswith("eval"):
            raise RuntimeError("No matching training session")
        bucket.mkdir(parents=True, exist_ok=True)
        write_json(active, dict(id=str(time.time_ns())))
    folder = bucket / read_json(active)["id"]
    folder.mkdir(exist_ok=True)
    return folder


def finish_episode(agent, folder, summary, events, video, cfg, *, keep_video=False):
    episode = summary["episode"]
    best = folder / "best_runs"
    best.mkdir(exist_ok=True)
    write_json(folder / "episodes" / f"{episode}.json", summary)
    with (folder / "metrics.jsonl").open("a", encoding="utf8") as out:
        print(json.dumps(summary, ensure_ascii=False), file=out)
    if summary["reason"] == "hud_timeout":
        # Keep the evidence and committed replay, but a capture interruption
        # cannot become the best episode or a prefix for a future run.
        return
    if summary["coverage"] < cfg["min_coverage"] or not summary["valid"]:
        print("Low reward coverage. Keeping diagnostics, excluding from best runs.")
        return
    version = summary.get("reward_version", 1)
    reward_key = f"best_reward_v{version}" if version > 1 else "best_reward"
    scores = {reward_key: summary["reward"], "best_progress": summary["peak"]}
    if summary["finish_ms"]:
        scores["fastest_complete"] = -summary["finish_ms"]
    for key, value in scores.items():
        info = best / (key + ".json")
        old = read_json(info)
        if old and value <= old["score"]:
            continue
        tmp = best / (key + ".tmp.mp4")
        shutil.copyfile(video, tmp)
        os.replace(tmp, best / (key + ".mp4"))
        write_json(info, dict(score=value, episode=episode))
    if not keep_video:
        video.unlink()
    # Only intact, measured prefixes can be replayed from the starting grid.
    if agent.training:
        path = folder / "trajectories"
        path.mkdir(exist_ok=True)
        for i, row in enumerate(events):
            if row["action"] is None or row["progress"] is None or row["terminated"]:
                continue
            level = int(row["progress"] * 100)
            if level < 1:
                continue
            target = path / f"{level:03d}.json"
            old = read_json(target)
            if old and old["seconds"] <= row["t"]:
                continue
            prefix = events[: i + 1]
            if any(
                e["action"] is None
                or e["reward"] is None
                or e.get("reward_status", "scored") != "scored"
                or e.get("driving_event", {}).get("kind")
                for e in prefix
            ):
                break
            write_json(
                target,
                dict(
                    episode=episode,
                    seconds=row["t"],
                    progress=row["progress"],
                    actions=[e["action"] for e in prefix],
                    ms=cfg["action_ms"],
                ),
            )


def get_prefix(agent, cfg):
    if agent.mode != "explore":
        return []
    paths = sorted((agent.folder / "trajectories").glob("*.json"))
    if not paths:
        return []
    record = read_json(paths[-1])
    if record["ms"] != cfg["action_ms"]:
        return []
    actions = record["actions"]
    return actions[: int(len(actions) * agent.rng.uniform(0.6, 1.0))]


def stats(folder):
    path = folder / "metrics.jsonl"
    if not path.exists():
        return dict(episodes=0)
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf8").splitlines()
        if line
    ][-100:]
    means = {
        k: sum(r[k] for r in rows) / len(rows)
        for k in ("peak", "reward", "coverage", "elapsed")
    }
    return dict(
        episodes=len(rows),
        means=means,
        finishes=sum(bool(r["finish_ms"]) for r in rows),
        updates=rows[-1]["updates"],
        steps=rows[-1]["steps"],
    )
