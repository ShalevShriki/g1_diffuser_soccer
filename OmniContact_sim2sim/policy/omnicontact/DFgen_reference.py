"""`--reference-source Diffusion`: ask a diffusion planner for a plan, decode it, hand it to CFtrack.

The planner is any object with
    plan(start_state: (22,) np.ndarray, goal_pos: (3,) np.ndarray, task: str) -> (H, 22) np.ndarray
set as `policy.dfu_planner` (see DFgen_client.PlannerClient for the socket client to the
comp_diffuser planner server). If there is no planner, the task is not supported, or the
decoder rejects the plan, the CFgen reference is used instead and the fallback is counted.

Replanning (DiffusionReplanner, enabled with --dfu-replan), same rule as comp_diffuser's
'ada_dist' replanning: while the robot walks to the ball (reference phase < 13, i.e. before
the backswing), every 0.2 s compare the real state with the plan's state *at the current
moment*: the real ball vs the plan's ball, the real pelvis vs the plan's pelvis. If either is
off by more than ball_dist / pelvis_dist, replan. If so, ask the planner again from the *current* state in a background thread (the
robot keeps following the old reference meanwhile), then decode the new plan against the
then-current state and swap it in. Never during backswing, strike or recovery.
"""
from __future__ import annotations

import threading
import time
import traceback
from typing import Any

import numpy as np

from policy.omnicontact import dfu_state
from policy.omnicontact.CFgen_reference import (
    commit_cfgen_reference,
    initialize_cfgen_reference,
    set_active_object_profile,
)
from policy.omnicontact.DFgen_decoder import decode_kick_plan

DIFFUSION_TASKS = {"kickball"}


BACKSWING_PHASE = 13  # CFgen kick phases: 11/12 approach+settle, 13 backswing, 14 strike, 15 recover, 16 pad


class DiffusionReplanner:
    CHECK_EVERY = 10   # control ticks (0.2 s)
    COOLDOWN = 50      # ticks after a swap before the next check (1 s)

    def __init__(self, ball_dist=0.15, pelvis_dist=0.35, max_replans=3, enabled=True, blocking=False):
        self.enabled = bool(enabled)
        self.blocking = bool(blocking)  # plan inside the control tick (tests: no planning delay)
        self.ball_dist = float(ball_dist)
        self.pelvis_dist = float(pelvis_dist)
        self.max_replans = int(max_replans)
        self.n_requests = 0
        self.n_applied = 0
        self.n_rejected = 0
        self.ticks = 0
        self.last_swap_tick = 0
        self.plan_ball_xy = None
        self._thread = None
        self._lock = threading.Lock()
        self._result = None
        self._request_tick = 0
        self.log = []

    def plan_made(self, ball_pos):
        self.plan_ball_xy = np.asarray(ball_pos, dtype=np.float32).reshape(-1)[:2].copy()
        self.last_swap_tick = self.ticks

    def _current_phase(self, policy) -> int:
        phase = getattr(policy, "ref_phase", None)
        if phase is None or len(phase) == 0:
            return 0
        return int(phase[min(int(policy.counter_step), len(phase) - 1)])

    def _trigger_reason(self, policy):
        ball = np.asarray(policy.state_cmd.ball_pos, dtype=np.float32)[:2]
        ref_ball = getattr(policy, "dfu_ref_ball", None)
        if ref_ball is not None and len(ref_ball):
            # real ball vs. where the plan has the ball now (plan drift or a moved ball)
            planned = np.asarray(ref_ball[min(int(policy.counter_step), len(ref_ball) - 1)], dtype=np.float32)[:2]
            dev = float(np.linalg.norm(ball - planned))
            if dev > self.ball_dist:
                return f"real ball {dev:.2f} m from the plan's ball"
        elif self.plan_ball_xy is not None:  # params mode: no planned ball path
            moved = float(np.linalg.norm(ball - self.plan_ball_xy))
            if moved > self.ball_dist:
                return f"ball moved {moved:.2f} m since the plan"
        ref_base = getattr(policy, "ref_base_pos", None)
        if ref_base is not None and len(ref_base):
            ref = np.asarray(ref_base[min(int(policy.counter_step), len(ref_base) - 1)], dtype=np.float32)[:2]
            drift = float(np.linalg.norm(np.asarray(policy.state_cmd.base_pos, dtype=np.float32)[:2] - ref))
            if drift > self.pelvis_dist:
                return f"real pelvis {drift:.2f} m from the plan's pelvis"
        return None

    def _worker(self, planner, start, goal, task):
        try:
            plan = np.asarray(planner.plan(start, goal, task), dtype=np.float32)
            res = {"plan": plan}
        except Exception as exc:
            res = {"error": repr(exc)}
        with self._lock:
            self._result = res

    def tick(self, policy, fk_info) -> None:
        self.ticks += 1
        with self._lock:
            res, self._result = self._result, None
        if res is not None:
            self._thread = None
            self._apply(policy, fk_info, res)
        if not self.enabled or self._thread is not None or self.n_requests >= self.max_replans:
            return
        if self.ticks % self.CHECK_EVERY or self.ticks - self.last_swap_tick < self.COOLDOWN:
            return
        if self._current_phase(policy) >= BACKSWING_PHASE:
            return
        reason = self._trigger_reason(policy)
        if reason is None:
            return
        planner = getattr(policy, "dfu_planner", None)
        if planner is None:
            return
        start = _start_state(policy, fk_info)
        goal = np.asarray(policy.goal_pos, dtype=np.float32).reshape(3)
        self.n_requests += 1
        self._request_tick = self.ticks
        self.log.append({"tick": self.ticks, "event": "request", "reason": reason})
        print(f"[Diffusion] replan #{self.n_requests} requested: {reason}", flush=True)
        if self.blocking:
            self._worker(planner, start, goal, policy.task)
            with self._lock:
                res, self._result = self._result, None
            self._apply(policy, fk_info, res)
            return
        self._thread = threading.Thread(target=self._worker, args=(planner, start, goal, policy.task), daemon=True)
        self._thread.start()

    def _apply(self, policy, fk_info, res) -> None:
        elapsed = self.ticks - self._request_tick
        if "error" in res:
            self.n_rejected += 1
            self.log.append({"tick": self.ticks, "event": "error", "reason": res["error"]})
            print(f"[Diffusion] replan failed ({res['error']}); keeping the current reference", flush=True)
            return
        if self._current_phase(policy) >= BACKSWING_PHASE:
            self.n_rejected += 1
            self.log.append({"tick": self.ticks, "event": "late", "reason": "backswing already started"})
            print("[Diffusion] replan arrived after the backswing started; discarded", flush=True)
            return
        traj, target_yaw, info, generator = _decode(policy, res["plan"], fk_info, time_offset_frames=elapsed)
        if traj is None:
            self.n_rejected += 1
            self.log.append({"tick": self.ticks, "event": "rejected", "reason": info.get("reason")})
            print(f"[Diffusion] replan rejected ({info.get('reason')}); keeping the current reference", flush=True)
            return
        policy.traj_generator = generator
        commit_cfgen_reference(policy, traj, target_yaw, np.asarray(policy.goal_pos, dtype=np.float32).reshape(3))
        policy.counter_step = 0
        policy.dfu_last_plan = res["plan"]
        policy.dfu_ref_ball = info.pop("_ref_ball", None)
        policy.dfu_last_info = info
        self.n_applied += 1
        self.plan_made(policy.state_cmd.ball_pos)
        self.log.append({"tick": self.ticks, "event": "applied", "elapsed_ticks": elapsed})
        print(f"[Diffusion] replan applied after {elapsed} ticks | strike at {info['strike_frame_50hz']} "
              f"| aim err {info.get('aim_err_deg', float('nan')):.1f} deg", flush=True)


def _start_state(policy: Any, fk_info: dict) -> np.ndarray:
    """direct mode plans whole-body states (53D); params mode plans the 22D state."""
    if getattr(policy, "dfu_mode", "direct") == "direct":
        ref_dof = None
        dof = getattr(policy, "dof_pos", None)
        if getattr(policy, "dfu_replanner", None) is not None and dof is not None and len(dof):
            ref_dof = np.asarray(dof)[min(int(policy.counter_step), len(dof) - 1)]  # replanning mid-episode
        return dfu_state.full_state_from_sim(policy.state_cmd, fk_info, ref_dof)
    return dfu_state.state_from_sim(policy.state_cmd, fk_info)


def _decode(policy: Any, plan: np.ndarray, fk_info: dict, time_offset_frames: int = 0):
    """Plan -> (traj, target_yaw, info, generator) with the decoder chosen by --dfu-mode."""
    goal = np.asarray(policy.goal_pos, dtype=np.float32).reshape(3)
    if getattr(policy, "dfu_mode", "direct") == "direct":
        from policy.omnicontact.DFgen_direct import plan_to_reference
        from policy.omnicontact.CFgen_meta6_kickball import CfGenKickBall
        planner = getattr(policy, "dfu_planner", None)
        traj, yaw, info = plan_to_reference(
            plan, float(getattr(planner, "last_plan_hz", 10.0)),
            pelvis_pos=fk_info["pelvis"]["pos"],
            ball_pos=policy.state_cmd.ball_pos,
            ball_quat=policy.state_cmd.ball_quat,
            goal_pos=goal,
            task=policy.task,
            time_offset_frames=time_offset_frames,
            ball_vel=getattr(policy.state_cmd, "ball_lin_vel", None),
        )
        return traj, yaw, info, CfGenKickBall(pad=30)  # generator kept only for code that expects one
    traj, yaw, info = decode_kick_plan(
        plan,
        pelvis_pos=fk_info["pelvis"]["pos"],
        pelvis_quat=fk_info["pelvis"]["quat"],
        ball_pos=policy.state_cmd.ball_pos,
        ball_quat=policy.state_cmd.ball_quat,
        ball_half_dims=policy.box_dims,
        goal_pos=goal,
        max_aim_err_deg=float(getattr(policy, "dfu_max_aim_err_deg", 60.0)),
        time_offset_frames=time_offset_frames,
    )
    return traj, yaw, info, info.pop("generator", None)


def _make_replanner(policy: Any) -> None:
    cfg = dict(getattr(policy, "dfu_replan_cfg", {}) or {})
    if cfg.get("enabled") and getattr(policy, "dfu_planner", None) is not None:
        policy.dfu_replanner = DiffusionReplanner(
            ball_dist=cfg.get("ball_dist", 0.15), pelvis_dist=cfg.get("pelvis_dist", 0.35),
            max_replans=cfg.get("max_replans", 3), blocking=cfg.get("blocking", False))
        policy.dfu_replanner.plan_made(policy.state_cmd.ball_pos)
    else:
        policy.dfu_replanner = None


def _fallback(policy: Any, fk_info: dict, reason: str) -> None:
    policy.dfu_fallbacks = int(getattr(policy, "dfu_fallbacks", 0)) + 1
    policy.dfu_last_info = {"ok": False, "reason": reason, "fallback": "CFgen"}
    print(f"[Diffusion] fallback to CFgen: {reason}", flush=True)
    initialize_cfgen_reference(policy, fk_info)
    _make_replanner(policy)


def initialize_diffusion_reference(policy: Any, fk_info: dict) -> None:
    if policy.task not in DIFFUSION_TASKS:
        return _fallback(policy, fk_info, f"task '{policy.task}' not supported by the diffusion planner")
    planner = getattr(policy, "dfu_planner", None)
    if planner is None:
        return _fallback(policy, fk_info, "no planner configured (--planner-addr)")

    start = _start_state(policy, fk_info)
    goal = np.asarray(policy.goal_pos, dtype=np.float32).reshape(3)
    t0 = time.perf_counter()
    try:
        plan = np.asarray(planner.plan(start, goal, policy.task), dtype=np.float32)
    except Exception as exc:  # timeout, connection refused, server error
        traceback.print_exc()
        return _fallback(policy, fk_info, f"planner call failed: {exc!r}")
    plan_time = time.perf_counter() - t0

    traj, target_yaw, info, generator = _decode(policy, plan, fk_info)
    info["plan_time_s"] = plan_time
    if traj is None:
        return _fallback(policy, fk_info, info.get("reason", "decoder rejected the plan"))

    set_active_object_profile(policy, "ball", policy.box_dims)
    policy.traj_generator = generator
    commit_cfgen_reference(policy, traj, target_yaw, goal)
    policy.dfu_last_plan = plan
    policy.dfu_ref_ball = info.pop("_ref_ball", None)
    policy.dfu_last_info = info
    _make_replanner(policy)
    print(
        f"[Diffusion] plan ok in {plan_time:.2f}s | strike at {info['strike_frame_50hz']} | "
        f"aim err {info.get('aim_err_deg', float('nan')):.1f} deg | {info.get('mode', 'params')} {info.get('params_used', '')}",
        flush=True,
    )
