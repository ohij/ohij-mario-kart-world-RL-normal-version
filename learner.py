"""Pixel-only DQN. The session directory owns both replay and network state."""

import math
import os
import random
import sqlite3
import zlib
from pathlib import Path
import numpy as np
import torch
from torch import nn

SHORT_ACTIONS = [
    (tuple(b for b in (pedal, drift) if b), lx, None)
    for pedal in ("", "A", "B")
    for lx in (0, 128, 255)
    for drift in ("", "R")
]
ACTIONS = SHORT_ACTIONS + [
    (("A", "R"), 48, 650),
    (("A", "R"), 128, 850),
    (("A", "R"), 208, 650),
]
HOLD_PRIORS = (7, 9, 11)


def network(action_count=len(ACTIONS)):
    return nn.Sequential(
        nn.Conv2d(4, 32, 8, 4),
        nn.ReLU(),
        nn.Conv2d(32, 64, 4, 2),
        nn.ReLU(),
        nn.Conv2d(64, 64, 3, 1),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(3136, 512),
        nn.ReLU(),
        nn.Linear(512, action_count),
    )


def extend_action_head(state):
    for key in ("9.weight", "9.bias"):
        previous = state[key]
        state[key] = torch.cat((previous, previous[list(HOLD_PRIORS)]), dim=0)


def targets(reward, terminated, next_q, gamma):
    return reward + gamma * (1 - terminated) * next_q.max(1).values


class Replay:
    def __init__(self, path, capacity):
        self.capacity = capacity
        self.db = sqlite3.connect(path, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("""CREATE TABLE IF NOT EXISTS replay
            (slot INTEGER PRIMARY KEY, id INTEGER, frames BLOB, action INTEGER,
             reward REAL, terminal INTEGER, truncated INTEGER)""")
        self.total, n = self.db.execute(
            "SELECT coalesce(max(id),0),count(*) FROM replay"
        ).fetchone()
        if n != min(capacity, self.total):
            raise RuntimeError(
                "Replay discontinuity or capacity change. Use a new session."
            )

    def add(self, state, action, value, nxt, terminal, truncated):
        # One atomic replacement, with the overlapping frames stored once.
        blob = zlib.compress(state.tobytes() + nxt.tobytes(), 1)
        self.db.execute(
            "REPLACE INTO replay VALUES(?,?,?,?,?,?,?)",
            (
                self.total % self.capacity,
                self.total + 1,
                blob,
                action,
                value,
                int(terminal),
                int(truncated),
            ),
        )
        self.total += 1

    def sample(self, rng, n, device):
        ids = rng.sample(range(min(self.capacity, self.total)), n)
        rows = self.db.execute(
            "SELECT frames,action,reward,terminal FROM replay WHERE slot IN ("
            + ",".join("?" * n)
            + ")",
            ids,
        ).fetchall()
        images, a, r, d = zip(*rows)
        frames = np.frombuffer(
            b"".join(map(zlib.decompress, images)), np.uint8
        ).reshape(n, 5, 84, 84)
        pixels = torch.tensor(frames, device=device, dtype=torch.float32) / 255
        return (
            pixels[:, :-1],
            torch.tensor(a, device=device),
            torch.tensor(r, device=device),
            pixels[:, 1:],
            torch.tensor(d, device=device, dtype=torch.float32),
        )

    def add_delayed_reward(self, transition_id, delta, terminal=False):
        updated = self.db.execute(
            """UPDATE replay SET reward = reward + ?, terminal = max(terminal, ?),
               truncated = CASE WHEN ? THEN 0 ELSE truncated END
               WHERE slot = ? AND id = ?""",
            (
                delta,
                terminal,
                terminal,
                (transition_id - 1) % self.capacity,
                transition_id,
            ),
        )
        if updated.rowcount != 1:
            raise RuntimeError("Delayed reward transition no longer in replay")


class Agent:
    def __init__(self, folder, cfg, mode):
        self.cfg, self.mode = cfg, mode
        self.training = mode in ("train", "explore")
        self.folder = Path(folder)
        self.rng = random.Random(cfg["seed"])
        self.updates = self.steps = 0
        self.loss = self.mean_q = None
        self.buffer = None
        self.device = "none"
        if mode == "random":
            self.rng.seed()
            return
        self.device = cfg["device"]
        if self.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.manual_seed(cfg["seed"])
        self.model = network().to(self.device)
        self.target = network().to(self.device).eval()
        self.target.load_state_dict(self.model.state_dict())
        self.opt = torch.optim.Adam(self.model.parameters(), lr=cfg["learning_rate"])
        self.discount = torch.tensor(
            [
                cfg["gamma"] ** ((hold or cfg["action_ms"]) / cfg["action_ms"])
                for _, _, hold in ACTIONS
            ],
            device=self.device,
        )
        self.path = self.folder / "checkpoints" / "latest.pt"
        if self.path.exists():
            data = torch.load(self.path, map_location=self.device, weights_only=True)
            old_head = data["model"]["9.bias"].numel() == len(SHORT_ACTIONS)
            if old_head:
                extend_action_head(data["model"])
                extend_action_head(data["target"])
            self.model.load_state_dict(data["model"])
            self.target.load_state_dict(data["target"])
            self.opt.load_state_dict(data["optimizer"])
            if old_head:
                for param in self.model[-1].parameters():
                    for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                        state = self.opt.state.get(param, {})
                        if name in state:
                            previous = state[name]
                            state[name] = torch.cat(
                                (
                                    previous,
                                    torch.zeros_like(param[len(SHORT_ACTIONS) :]),
                                ),
                                dim=0,
                            )
            self.steps, self.updates = data["steps"], data["updates"]
            self.rng.setstate(data["rng"])
        if self.training:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            (self.folder / "replay_buffer").mkdir(exist_ok=True)
            self.buffer = Replay(
                self.folder / "replay_buffer" / "memory.sqlite", cfg["capacity"]
            )
            if self.buffer.total < self.steps:
                self.close()
                raise RuntimeError(
                    "Checkpoint is ahead of replay. Check the data folder."
                )
            self.steps = self.buffer.total
        elif not self.updates:
            raise RuntimeError(
                "Evaluation requires a trained checkpoint in this session."
            )
        # Compile/warm up the prediction path before any device inputs.
        self.predict(np.zeros((4, 84, 84), np.uint8))

    def close(self):
        if self.buffer is not None:
            self.buffer.db.close()

    @property
    def epsilon(self):
        if not self.training:
            return float(self.mode == "random")
        elapsed = max(0, self.steps - self.cfg["warmup"])
        return 1 - (1 - self.cfg["epsilon_min"]) * min(
            1, elapsed / self.cfg["decay_steps"]
        )

    @torch.no_grad()
    def action_scores(self, state):
        x = torch.as_tensor(state, device=self.device).unsqueeze(0).float() / 255
        return self.model(x)[0]

    def predict(self, state):
        return self.action_scores(state).argmax().item()

    def choose(self, state, *, trace=None):
        if self.rng.random() < self.epsilon:
            return self.rng.randrange(len(ACTIONS)), "random"
        if trace is not None:
            scores = self.action_scores(state)
            trace["q_values"] = scores.tolist()
            return scores.argmax().item(), "greedy"
        return self.predict(state), "greedy"

    def learn(self, state, action, r, nxt, terminal, truncated):
        if not self.training:
            return
        self.buffer.add(state, action, r, nxt, terminal, truncated)
        self.steps = self.buffer.total
        c = self.cfg
        if self.steps >= c["warmup"] and self.steps % c["train_every"] == 0:
            x, a, r, y, d = self.buffer.sample(self.rng, c["batch_size"], self.device)
            with torch.no_grad():
                truth = targets(r, d, self.target(y), self.discount[a])
            q = self.model(x).gather(1, a[:, None]).flatten()
            loss = nn.functional.smooth_l1_loss(q, truth)
            self.loss, self.mean_q = loss.item(), q.detach().mean().item()
            if not math.isfinite(self.loss):
                raise ValueError("Non-finite loss")
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(
                self.model.parameters(), 10, error_if_nonfinite=True
            )
            self.opt.step()
            self.updates += 1
        if self.steps % c["target_every"] == 0:
            self.target.load_state_dict(self.model.state_dict())
        return self.steps

    def add_delayed_reward(self, transition_id, delta, terminal=False):
        if self.training:
            self.buffer.add_delayed_reward(transition_id, delta, terminal)

    def save(self):
        if not self.training:
            return
        temp = self.path.with_suffix(".tmp")
        with temp.open("wb") as out:
            torch.save(
                dict(
                    model=self.model.state_dict(),
                    target=self.target.state_dict(),
                    optimizer=self.opt.state_dict(),
                    steps=self.steps,
                    updates=self.updates,
                    rng=self.rng.getstate(),
                ),
                out,
            )
            out.flush()
            os.fsync(out.fileno())
        os.replace(temp, self.path)
