"""Decode a diffusion plan (22D states at 10 Hz, see dfu_state.py) into a CFtrack reference.

Mode A ("planned approach + primitive strike"):
  The plan decides *where and when*: aim direction, stance relative to the ball,
  backswing height, strike length and the time of the strike. The strike itself is
  the existing leg-IK kick from CFgen_kickball_cartesian.generate_cartesian, so the
  reference stays inside CFtrack's training distribution.

The decoder never trusts the plan blindly: decode_kick_plan returns (None, None, info) with
info["reason"] when a sanity check fails, and the caller falls back to CFgen.
"""
from __future__ import annotations

import numpy as np

from policy.omnicontact import dfu_state as S
from policy.omnicontact.CFgen_kickball_cartesian import generate_cartesian
from policy.omnicontact.CFgen_meta6_kickball import CfGenKickBall
from common.utils import normalize_quat

# Clip ranges for the parameters read from a plan (wider than the recorder's ±30%).
PARAM_RANGES = {
    "standoff": (0.15, 0.45),
    "lateral": (0.0, 0.20),
    "lift_z": (0.10, 0.30),
    "strike_frames": (10, 30),
}
BACKSWING_FRAMES = 25          # phase 13 length at 50 Hz (canonical(), lift_end)
DEFAULT_MAX_AIM_ERR_DEG = 60.0
DEFAULT_MAX_BALL_START_ERR = 0.5


def _circular_mean_yaw(cos_sin: np.ndarray) -> float:
    c, s = float(np.mean(cos_sin[:, 0])), float(np.mean(cos_sin[:, 1]))
    return float(np.arctan2(s, c))


def _wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def extract_kick_from_plan(plan: np.ndarray, ball_xy: np.ndarray, plan_hz: float = S.PLAN_HZ) -> dict:
    """Read kick time, aim and kick parameters out of a (H, 22) world-frame plan."""
    plan = np.asarray(plan, dtype=np.float32)
    contact = plan[:, S.RFOOT_CONTACT] > 0.5
    if not contact.any():
        return {"ok": False, "reason": "plan has no right-foot contact"}
    k_strike = int(np.argmax(contact))
    ratio = S.CONTROL_HZ / plan_hz
    back_steps = int(round(BACKSWING_FRAMES / ratio))
    k_back = k_strike - back_steps
    if k_back < 1:
        return {"ok": False, "reason": f"strike too early in plan (step {k_strike})"}

    # contiguous contact run starting at k_strike
    run = 0
    while k_strike + run < len(contact) and contact[k_strike + run]:
        run += 1

    yaw = _circular_mean_yaw(plan[k_back:k_strike + run, S.YAW_CS])
    rot = np.array([[np.cos(-yaw), -np.sin(-yaw)], [np.sin(-yaw), np.cos(-yaw)]])
    rel = rot @ (plan[k_back, S.PELVIS_XY] - np.asarray(ball_xy, dtype=np.float32)[:2])
    params = {
        "standoff": float(-rel[0]),
        "lateral": float(rel[1]),
        "lift_z": float(plan[k_back:k_strike + 1, S.RANKLE.stop - 1].max()),
        "strike_frames": int(round(run * ratio + 1)),
    }
    raw = dict(params)
    for key, (lo, hi) in PARAM_RANGES.items():
        params[key] = type(params[key])(np.clip(params[key], lo, hi))
    return {
        "ok": True, "k_strike": k_strike, "k_back": k_back, "contact_steps": run,
        "strike_frame_50hz": int(round(k_strike * ratio)), "aim_yaw": yaw,
        "params": params, "params_raw": raw,
    }


def decode_kick_plan(
    plan: np.ndarray,
    *,
    pelvis_pos: np.ndarray,
    pelvis_quat: np.ndarray,
    ball_pos: np.ndarray,
    ball_quat: np.ndarray,
    ball_half_dims: np.ndarray,
    goal_pos: np.ndarray | None = None,
    max_aim_err_deg: float = DEFAULT_MAX_AIM_ERR_DEG,
    max_ball_start_err: float = DEFAULT_MAX_BALL_START_ERR,
    match_timing: bool = True,
    time_offset_frames: int = 0,
):
    """Mode A decoder. Returns (traj_data, target_yaw, info) or (None, None, info).

    time_offset_frames: control ticks (50 Hz) that passed between the plan's start state and
    now (replanning runs in the background); the strike time is moved earlier by that much.
    """
    plan = np.asarray(plan, dtype=np.float32)
    ball_pos = np.asarray(ball_pos, dtype=np.float32).reshape(3)
    info = {"mode": "A"}
    if plan.ndim != 2 or plan.shape[1] != S.STATE_DIM or not np.isfinite(plan).all():
        info["reason"] = f"bad plan shape/values {plan.shape}"
        return None, None, info

    ball_err = float(np.linalg.norm(plan[0, S.BALL_POS][:2] - ball_pos[:2]))
    info["plan_ball_start_err"] = ball_err
    if ball_err > max_ball_start_err:
        info["reason"] = f"plan starts with the ball {ball_err:.2f} m away from the real ball"
        return None, None, info

    kick = extract_kick_from_plan(plan, ball_pos[:2])
    info.update(kick)
    if not kick["ok"]:
        return None, None, info

    yaw = kick["aim_yaw"]
    if goal_pos is not None:
        g = np.asarray(goal_pos, dtype=np.float32).reshape(-1)
        goal_dir = float(np.arctan2(g[1] - ball_pos[1], g[0] - ball_pos[0]))
        info["aim_err_deg"] = float(np.degrees(_wrap(yaw - goal_dir)))
        if abs(info["aim_err_deg"]) > max_aim_err_deg:
            info["ok"] = False
            info["reason"] = f"planned aim is {info['aim_err_deg']:.0f} deg off the goal direction"
            return None, None, info

    # The aim already contains any aim correction, so give generate_cartesian a target
    # exactly along the planned heading (no extra 15 deg rotation as in CfGenKickBall.generate).
    target = ball_pos.copy()
    target[:2] += np.array([np.cos(yaw), np.sin(yaw)], dtype=np.float32)

    generator = CfGenKickBall(pad=30)
    params = {k: generator.cfg[k] for k in (
        "standoff", "lateral", "lift_z", "strike_frames", "weight_shift",
        "follow_x", "settle_frames", "recover_frames", "forward_shift", "foot_y", "foot_yaw_deg")}
    params.update(kick["params"])

    def _generate(p):
        return generate_cartesian(
            generator,
            pelvis_pos=np.asarray(pelvis_pos, dtype=np.float32).reshape(3),
            pelvis_quat=normalize_quat(pelvis_quat),
            obj_pos=ball_pos,
            obj_quat=normalize_quat(ball_quat),
            box_half_dims=np.asarray(ball_half_dims, dtype=np.float32).reshape(3),
            target_obj_pos=target,
            task="kickball",
            parameters=p,
        )

    traj, target_yaw = _generate(params)
    if match_timing:
        # Shift the strike to the planned time by changing the settle pause before the backswing.
        got = int(np.argmax(traj["ref_contact"][:, 1] > 0.5))
        want = kick["strike_frame_50hz"] - int(time_offset_frames)
        settle = int(np.clip(params["settle_frames"] + (want - got), 10, 250))
        info["timing_shift_frames"] = int(want - got)
        if settle != params["settle_frames"]:
            params["settle_frames"] = settle
            traj, target_yaw = _generate(params)
    info["params_used"] = {k: params[k] for k in ("standoff", "lateral", "lift_z", "strike_frames", "settle_frames")}
    info["reference_frames"] = int(len(traj["ref_contact"]))
    info["generator"] = generator
    info["ok"] = True
    return traj, float(target_yaw), info
