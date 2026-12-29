"""Non-driving smoke test on copies of the newest live session's records."""

from pathlib import Path
import sqlite3
import tempfile
import zlib
import numpy as np
import torch
from main import config
from learner import Agent
from sessions import ROOT, read_json


def verify():
    cfg = config()
    root = ROOT / "local_data" / "simple_rl"
    if not (root / "transfer_pending.json").exists():
        root = Path(cfg["storage"])
    group = root / "sessions" / "train"
    source = group / read_json(group / "active.json")["id"]
    db = source / "replay_buffer" / "memory.sqlite"
    with tempfile.TemporaryDirectory() as tmp:
        cfg.update(warmup=64, capacity=1024)
        agent = Agent(tmp, cfg, "train")
        before = agent.model[-1].weight.detach().clone()
        conn = sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)
        try:
            rows = conn.execute(
                "SELECT frames,action,reward,terminal,truncated FROM replay ORDER BY id LIMIT 512"
            )
            for blob, a, r, term, trunc in rows:
                frames = np.frombuffer(zlib.decompress(blob), np.uint8).reshape(
                    5, 84, 84
                )
                agent.learn(frames[:4], a, r, frames[-1], term, trunc)
            agent.save()
        finally:
            conn.close()
            agent.close()
        restored = Agent(tmp, cfg, "train")
        try:
            delta = (before - restored.model[-1].weight).abs().max().item()
            assert restored.steps == agent.steps and restored.updates == agent.updates
            assert delta > 0 and torch.equal(
                agent.model[-1].weight, restored.model[-1].weight
            )
            print(
                dict(
                    device=agent.device,
                    steps=agent.steps,
                    updates=agent.updates,
                    last_loss=agent.loss,
                    max_weight_change=delta,
                    resume=True,
                )
            )
        finally:
            restored.close()


if __name__ == "__main__":
    verify()
