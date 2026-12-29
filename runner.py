"""One action per decision. No control state from the previous project."""

import json
import math
import time
from collections import Counter
from dataclasses import dataclass
import cv2 as cv
import numpy as np
from bridge.finish import Finish
from bridge.hud import selected
from bridge.pabb2 import NEUTRAL_MS, report
from driving_events import OFFROAD_DISTANCE, DrivingEvents
from hardware import (
    MAX_FRAME_AGE_NS,
    ControllerUnavailable,
    RecoverableRunError,
    controller_call,
    require_controller,
)
from learner import ACTIONS
from progress import Tracker, gray, reward_components
from sessions import finish_episode, get_prefix, write_json


class EpisodeInterrupted(RecoverableRunError):
    pass


def snapshot(nav, tracker, after=0):
    stamp, f = nav.cam.next(after)
    hud = nav.reader.observe(f)
    marker = nav.reader.vision.locate(f)
    p = tracker.read(stamp / 1e9, hud, marker)
    return stamp, f, hud, marker, p


def reward_status(action, before, after, gap, action_ms):
    if action is None:
        return "hold"
    if before is None:
        return "prior_progress_missing"
    if after is None:
        return "next_progress_missing"
    if gap > action_ms + 100:
        return "frame_gap"
    return "scored"


def observe_action(nav, driving, finish, stamp, ts, start, image, obs, mark, long_hold):
    incidents = {}
    record = None
    if long_hold:
        # Continue lap and event recognition on frames captured during the hold.
        for frame_stamp, frame in nav.cam.recent_between(stamp, ts, limit=3):
            if frame is None:
                continue
            t = (frame_stamp - start) / 1e9
            hud = nav.reader.observe(frame)
            record = finish.update(frame, hud, t) or record
            evidence = driving.update(frame, hud, nav.reader.vision.locate(frame), t)
            if evidence["kind"] and not finish.banner_seen and not record:
                incidents[evidence["kind"]] = evidence

    t = (ts - start) / 1e9
    record = finish.update(image, obs, t) or record
    intermediate = None
    if not long_hold:

        def intermediate():
            return (frame for _, frame in nav.cam.recent_between(stamp, ts))

    evidence = driving.update(image, obs, mark, t, intermediate=intermediate)
    if evidence["kind"] and not record and not finish.banner_seen:
        incidents[evidence["kind"]] = evidence
    if incidents:
        evidence["kind"] = "rescue" if "rescue" in incidents else "offroad"
        if "rescue" in incidents and incidents["rescue"] is not evidence:
            onset = incidents["rescue"]
            evidence["rescue_evidence"] = onset.get("rescue_evidence")
            evidence["rescue_score"] = onset.get("rescue_score")
    return record, evidence, incidents


@dataclass
class Transition:
    state: np.ndarray
    action: int
    next_frame: np.ndarray
    terminal: bool
    truncated: bool
    index: int
    elapsed: float
    replay_id: int | None = None
    parts: dict | None = None

    def credit(self, agent, parts, terminal=False):
        reward = sum(parts.values())
        if self.parts is not None:
            if self.replay_id is not None:
                agent.add_delayed_reward(self.replay_id, reward, terminal)
            return False
        self.replay_id = agent.learn(
            self.state,
            self.action,
            reward,
            self.next_frame,
            self.terminal or terminal,
            self.truncated and not terminal,
        )
        self.parts = parts
        return True


def episode(nav, board, agent, folder, cfg, limit, *, preview=None, keep_video=False):
    tracker, finish = Tracker(cfg["min_marker_score"]), Finish()
    driving = DrivingEvents(tracker)
    prefix = get_prefix(agent, cfg)
    token = str(time.time_ns())
    root = folder / "episodes"
    root.mkdir(exist_ok=True)
    video = root / f"{token}.mp4"
    writer = cv.VideoWriter(str(video), cv.VideoWriter_fourcc(*"mp4v"), 15, (720, 405))
    if not writer.isOpened():
        raise IOError("MP4 encoder failed")
    rows = []
    reason = "limit"
    total = peak = 0.0
    valid = decisions = recorded = 0
    refreshes = consecutive_stale = 0
    refresh_after = 0
    failed = False
    record = None
    pending_finish = None
    last_input = None
    last_r_tap_ns = None
    ms = cfg["action_ms"]
    try:
        with (root / f"{token}.jsonl").open("x", encoding="utf8", buffering=1) as log:
            nav.stable({"grid"})
            stamp, f, hud, _, p = snapshot(nav, tracker)
            if not nav.is_grid(f, hud) or p is None:
                raise EpisodeInterrupted("Grid or starting marker not confirmed")
            stack = np.repeat(gray(f)[None], 4, axis=0)
            finish.update(f, hud, 0.0)
            start = time.perf_counter_ns()
            deadline = start + int(limit * 1e9)
            last_running, last_clock = start, hud["timer_ms"]
            last_advance = start
            print("Driving", token, "epsilon", round(agent.epsilon, 4), flush=True)
            while time.perf_counter_ns() + ms * 1_000_000 <= deadline:
                # A slow optimizer step must not cause an action from an old frame.
                # Re-anchor the observation without training across the gap.
                menu_at_refresh = False
                if refresh_after or time.perf_counter_ns() - stamp > 85_000_000:
                    prior_stamp = stamp
                    stamp, f, hud, _, p = snapshot(nav, tracker, refresh_after)
                    newest = gray(f)[None]
                    if refresh_after or stamp - prior_stamp > (ms + 100) * 1_000_000:
                        stack = np.repeat(newest, 4, axis=0)
                        last_input = pending_finish = last_r_tap_ns = None
                    else:
                        stack = np.concatenate((stack[1:], newest))
                    refreshes += 1
                    refresh_after = 0
                    menu_at_refresh = selected(cv.resize(f, (720, 405)))
                    if hud["cue"] == "pause" or (
                        menu_at_refresh and not finish.race.frozen
                    ):
                        raise EpisodeInterrupted(
                            "Screen changed during a processing delay"
                        )
                    if hud["cue"] == "running":
                        last_running = stamp
                        if hud["timer_ms"] != last_clock:
                            last_clock, last_advance = hud["timer_ms"], stamp
                a = None
                kind = "hold"
                receipt = None
                hold_ms = r_gap_ms = None
                span_ms = ms
                repeat = 0.0
                trace = None
                if preview is not None:
                    trace = dict(
                        epsilon=agent.epsilon,
                        updates_before=agent.updates,
                        policy_time=(stamp - start) / 1e9,
                        source_hud={
                            k: hud.get(k)
                            for k in ("cue", "lap", "timer_ms", "digit_error")
                        },
                    )
                if (
                    hud["cue"] == "running"
                    and not menu_at_refresh
                    and not finish.banner_seen
                    and not finish.race.frozen
                    and pending_finish is None
                ):
                    if len(rows) < len(prefix):
                        a, kind = prefix[len(rows)], "prefix"
                    elif trace is None:
                        a, kind = agent.choose(stack)
                    else:
                        a, kind = agent.choose(stack, trace=trace)
                    buttons, lx, hold_ms = ACTIONS[a]
                    duration = hold_ms or ms
                    span_ms = duration + (NEUTRAL_MS if hold_ms else 0)
                    require_controller(board)
                    now = time.perf_counter_ns()
                    age = now - stamp
                    if not 0 <= age < MAX_FRAME_AGE_NS:
                        # No drive report was sent. Resume from a new observation,
                        # without pairing any old image, reward or action with it.
                        release = controller_call(board.release)
                        consecutive_stale += 1
                        if consecutive_stale >= 5:
                            raise EpisodeInterrupted(
                                f"Decision deadline missed {consecutive_stale} times "
                                f"(last frame age {age / 1e6:.1f} ms)"
                            )
                        if consecutive_stale == 1:
                            print(
                                f"Decision frame {age / 1e6:.1f} ms old. "
                                "Refreshing observation.",
                                flush=True,
                            )
                        refresh_after = (
                            release["send_start_ns"] + NEUTRAL_MS * 1_000_000
                        )
                        continue
                    if now + span_ms * 1_000_000 > deadline:
                        break
                    receipt = controller_call(
                        board._command, report(duration, buttons, lx=lx)
                    )
                    decisions += 1
                    sent_ns = receipt["send_start_ns"]
                    after = sent_ns + duration * 1_000_000
                    if hold_ms:
                        # One bounded R-down report followed by an explicit release.
                        release = controller_call(board.release)
                        after = release["send_start_ns"] + NEUTRAL_MS * 1_000_000
                        last_r_tap_ns = None
                    elif "R" in buttons:
                        if last_r_tap_ns is not None:
                            r_gap_ms = (sent_ns - last_r_tap_ns) / 1e6
                            if 0 < r_gap_ms <= cfg["r_repeat_window_ms"]:
                                repeat = cfg["r_repeat_cost"]
                        last_r_tap_ns = sent_ns
                else:
                    controller_call(board.release)
                    last_r_tap_ns = None
                    after = time.perf_counter_ns() + 40_000_000
                ts, image, obs, mark, q = snapshot(nav, tracker, after)
                consecutive_stale = 0
                t = (ts - start) / 1e9
                record, evidence, incidents = observe_action(
                    nav, driving, finish, stamp, ts, start, image, obs, mark, hold_ms
                )
                incident_cost = {
                    name: cfg[f"{name}_cost"] for name in sorted(incidents)
                }
                if "rescue" in incidents:
                    last_r_tap_ns = None
                # The verified results menu appears seconds after the last drive
                # action. Retain the transition into a stopped lap-3 timer and
                # award it only if that same timer is confirmed by the menu.
                if pending_finish is not None and obs["timer_ms"] not in (
                    None,
                    pending_finish[0],
                ):
                    pending_finish = None
                small = cv.resize(image, (720, 405))
                while recorded < round(t * 15):
                    writer.write(small)
                    recorded += 1
                if obs["cue"] == "running":
                    last_running = ts
                    if obs["timer_ms"] != last_clock:
                        last_clock, last_advance = obs["timer_ms"], ts
                menu = selected(small)
                if record:
                    reason = "finish"
                    q = 1.0
                elif (
                    menu
                    and not finish.race.frozen
                    and last_clock
                    and last_clock >= 599000
                ):
                    reason = "game_timeout"
                    q = p
                elif menu and not finish.race.frozen:
                    raise EpisodeInterrupted("Unverified race result")
                elif obs["cue"] == "pause" or (
                    obs["cue"] == "loading"
                    and evidence.get("rescue_phase")
                    not in ("fade", "return_waiting_for_hud")
                ):
                    raise EpisodeInterrupted("Unexpected game state")
                elif not finish.race.frozen and ts - last_running > 3e9:
                    # Do not train across the missing interval. The outer loop
                    # must verify the race/menu again before issuing any input.
                    reason = "hud_timeout"
                    cv.imwrite(str(root / f"{token}.hud.jpg"), image)
                    print(
                        "HUD unreadable. Ending this attempt for verified restart.",
                        flush=True,
                    )
                elif not finish.race.frozen and ts - last_advance > 5e9:
                    raise EpisodeInterrupted("Game clock frozen for 5 seconds")
                elif finish.race.frozen and t - finish.race.frozen[1] > 15:
                    raise EpisodeInterrupted("Results not verified")
                terminal = reason in ("finish", "game_timeout")
                truncated = not terminal and (
                    reason == "hud_timeout"
                    or time.perf_counter_ns() + ms * 1_000_000 > deadline
                )
                nxt = gray(image)
                gap = (ts - stamp) / 1e6
                credit = None
                penalty_credit = None
                parts = None
                reward_before, reward_after = p, q
                reward_action = a
                scoring = reward_status(a, p, q, gap, span_ms)
                current = None
                if a is not None:
                    if 0 < gap <= span_ms + 100:
                        current = Transition(
                            stack, a, nxt, terminal, truncated, len(rows), t
                        )
                    last_input = current
                brake = cfg["brake_cost"] if a is not None and "B" in buttons else 0.0
                hold_bonus = 0.0
                if (
                    current is not None
                    and hold_ms
                    and scoring == "scored"
                    and q - p >= 0.0001
                    and not incidents
                    and (evidence.get("track_distance") or 0) < OFFROAD_DISTANCE
                ):
                    hold_bonus = cfg["r_hold_bonus"]
                if (
                    current is not None
                    and p is not None
                    and p > 0.94
                    and finish.race.laps == [1, 2, 3]
                    and obs["lap"] == 3
                    and obs["timer_ms"] == hud["timer_ms"]
                ):
                    pending_finish = obs["timer_ms"], current, p, brake, repeat
                if trace is not None and a is not None and agent.mode != "random":
                    if "q_values" not in trace:
                        trace["q_values"] = agent.action_scores(stack).tolist()
                    trace["q_values"] = [
                        value if math.isfinite(value) else None
                        for value in trace["q_values"]
                    ]
                recipient = None
                if (
                    record
                    and pending_finish
                    and pending_finish[0] == record["timer_ms"]
                ):
                    _, recipient, reward_before, finish_brake, finish_repeat = (
                        pending_finish
                    )
                    credit = recipient.index
                    reward_after = 1.0
                    parts = reward_components(
                        reward_before,
                        reward_after,
                        True,
                        brake=finish_brake,
                        r_repeat=finish_repeat,
                    )
                    for key in ("progress", "action", "brake", "r_repeat"):
                        parts[key] -= (recipient.parts or {}).get(key, 0.0)
                    scoring = "finish_credit"
                elif current is not None and (
                    scoring == "scored"
                    or brake
                    or repeat
                    or any(incident_cost.values())
                ):
                    recipient = current
                    if scoring != "scored":
                        reward_before = reward_after = None
                        scoring = "penalty_only"
                    parts = reward_components(
                        reward_before,
                        reward_after,
                        bool(record),
                        brake=brake,
                        r_hold=hold_bonus,
                        r_repeat=repeat,
                        **incident_cost,
                    )
                elif (
                    a is None
                    and any(incident_cost.values())
                    and last_input is not None
                    and t - last_input.elapsed <= 1.2
                ):
                    # The rescue may be confirmed during a neutral frame. Credit
                    # the last timely action instead of training a fabricated input.
                    recipient = last_input
                    penalty_credit = recipient.index
                    reward_before = reward_after = None
                    parts = reward_components(None, None, **incident_cost)
                    if recipient.parts is not None:
                        parts["action"] = 0.0
                    scoring = "incident_credit"
                elif brake or repeat or any(incident_cost.values()):
                    # Record a verified cost even when the timing does not
                    # support storing an action/observation pair in replay.
                    parts = reward_components(
                        None, None, brake=brake, r_repeat=repeat, **incident_cost
                    )
                    parts["action"] = 0.0
                    scoring = "penalty_unpaired"
                r = sum(parts.values()) if parts is not None else None
                if recipient is not None:
                    reward_action = recipient.action
                    added = recipient.credit(agent, parts, terminal=credit is not None)
                    valid += int(added)
                else:
                    added = False
                if r is not None:
                    total += r
                if q is not None:
                    peak = max(peak, q)
                row = dict(
                    t=t,
                    action=a,
                    kind=kind,
                    progress=q,
                    prior=p,
                    reward=r,
                    marker=mark,
                    status=tracker.reason,
                    lap=obs["lap"],
                    timer_ms=obs["timer_ms"],
                    terminated=terminal,
                    truncated=truncated,
                    epsilon=agent.epsilon,
                    interval_ms=gap,
                    receipt=receipt,
                    finish_credit_index=credit,
                    penalty_credit_index=penalty_credit,
                    reward_status=scoring,
                    r_hold_ms=hold_ms,
                    r_tap_gap_ms=r_gap_ms,
                    reward_parts=parts,
                    reward_action=reward_action,
                    transition_added=added,
                    driving_event=evidence,
                )
                if trace is not None:
                    trace.update(
                        reward_status=scoring,
                        reward_parts=parts,
                        reward_before=reward_before,
                        reward_after=reward_after,
                        reward_action=reward_action,
                        total_reward=total,
                        hud={k: obs.get(k) for k in ("cue", "digit_error", "menu")},
                        steps=agent.steps,
                        updates=agent.updates,
                        replay_added=added and agent.training,
                        replay_adjusted=recipient is not None
                        and not added
                        and agent.training,
                        loss=agent.loss,
                        batch_mean_q=agent.mean_q,
                        action_ms=hold_ms or ms,
                        min_marker_score=cfg["min_marker_score"],
                        max_interval_ms=span_ms + 100,
                        device=agent.device,
                        finish_similarity=finish.similarity,
                        laps_seen=finish.race.laps.copy(),
                        timer_frozen=finish.race.frozen is not None,
                    )
                    row["trace"] = trace
                rows.append(row)
                print(json.dumps(row), file=log)
                if preview is not None:
                    preview.publish(token, len(rows) - 1, t, image, stack)
                if len(rows) % 50 == 0:
                    print(
                        f"{t:.1f}s | actions {decisions} | valid {valid} | peak {peak:.2%} | "
                        f"reward {total:.3f} | buffer {agent.steps} | updates {agent.updates}",
                        flush=True,
                    )
                stack = np.concatenate((stack[1:], nxt[None]))
                stamp, hud, p = ts, obs, q
                if terminal or truncated:
                    break
            elapsed = (time.perf_counter_ns() - start) / 1e9
    except BaseException as exc:
        failed = True
        write_json(
            root / f"{token}.failure.json",
            dict(error=str(exc), actions=decisions, valid=valid, refreshes=refreshes),
        )
        raise
    finally:
        try:
            if board.ready:
                controller_call(board.release)
        except ControllerUnavailable:
            if not failed:
                raise
        finally:
            writer.release()
            agent.save()
    summary = dict(
        episode=token,
        reason=reason,
        elapsed=elapsed,
        actions=decisions,
        valid=valid,
        observation_refreshes=refreshes,
        coverage=valid / max(1, decisions),
        peak=peak,
        reward=total,
        reward_version=4,
        penalties={
            key: sum((row["reward_parts"] or {}).get(key, 0.0) for row in rows)
            for key in ("brake", "offroad", "rescue", "r_repeat")
        },
        r_hold_bonus=sum(
            (row["reward_parts"] or {}).get("r_hold", 0.0) for row in rows
        ),
        steps=agent.steps,
        updates=agent.updates,
        epsilon=agent.epsilon,
        loss=agent.loss,
        q=agent.mean_q,
        finish_ms=record["timer_ms"] if record else None,
        counts=dict(
            Counter(row["action"] for row in rows if row["action"] is not None)
        ),
        policy=dict(Counter(row["kind"] for row in rows)),
    )
    finish_episode(agent, folder, summary, rows, video, cfg, keep_video=keep_video)
    print(json.dumps(summary), flush=True)
    if not valid and reason != "hud_timeout":
        raise EpisodeInterrupted(
            "No verified transitions. Inspect the HUD and video before continuing."
        )
    return summary
