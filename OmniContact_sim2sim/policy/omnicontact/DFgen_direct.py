"""Direct decoder: every step of a whole-body diffusion plan becomes the CFtrack reference.

The plan is (H, 53) at plan_hz (see dfu_state, FULL_STATE_DIM): pelvis position and
orientation, 29 joint angles, ankles, ball, contact flags. This is the G1 counterpart of
comp_diffuser's ant pipeline, where the diffusion plans the whole state trajectory and an
inverse-dynamics model turns it into motor commands. Here CFtrack plays the inverse-dynamics
role: it receives the reference built from the plan and outputs the 29 motor targets.

Per 50 Hz control frame:
    base pose and joint angles   <- plan, interpolated (PCHIP; yaw unwrapped)
    wrists, torso, ankles        <- forward kinematics of that pose (same builder CFgen uses)
    contact flags                <- plan contact channels (> 0.5)
    object (ball) reference      <- plan ball position at the plan's first step, held
                                    (CFgen's kick holds the ball's start position the same way)
    phase                        <- labelled from the plan's right-foot contact, for
                                    logging, replanning gates and end-of-reference handling

Nothing here is scripted: if the plan walks a curve, steps differently or kicks with a
different swing, that is what CFtrack is asked to track.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator

from policy.omnicontact import dfu_state as S
from policy.omnicontact.CFgen_builder import _TrajBuilder
from policy.omnicontact.CFgen_meta1_loco import KINEMATICS

CONTROL_HZ = 50.0
BACKSWING_FRAMES = 25          # label only: frames before the first strike contact
PHASE_APPROACH, PHASE_BACKSWING, PHASE_STRIKE, PHASE_RECOVER, PHASE_PAD = 11, 13, 14, 15, 16
END_PAD = 30

_m = KINEMATICS.model
_jnt = np.arange(1, 1 + S.N_DOF)
JOINT_LO = np.where(_m.jnt_limited[_jnt].astype(bool), _m.jnt_range[_jnt, 0], -np.inf).astype(np.float32)
JOINT_HI = np.where(_m.jnt_limited[_jnt].astype(bool), _m.jnt_range[_jnt, 1], np.inf).astype(np.float32)


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def resample(plan: np.ndarray, plan_hz: float, control_hz: float = CONTROL_HZ) -> dict:
    """Interpolate a (H, 53) plan to the control rate. Returns per-frame arrays."""
    plan = np.asarray(plan, dtype=np.float64)
    h = len(plan)
    t = np.arange(h) / float(plan_hz)
    n = int(round(t[-1] * control_hz)) + 1
    tc = np.arange(n) / control_hz

    def pchip(x):
        return PchipInterpolator(t, x, axis=0)(tc)

    yaw = np.unwrap(np.arctan2(plan[:, 4], plan[:, 3]))
    contact = np.interp(tc, t, plan[:, S.RFOOT_CONTACT]), np.interp(tc, t, plan[:, S.LFOOT_CONTACT])
    dof = np.clip(pchip(plan[:, S.DOF]), JOINT_LO, JOINT_HI)
    return dict(
        n=n,
        base_p=np.concatenate([pchip(plan[:, S.PELVIS_XY]), pchip(plan[:, S.PELVIS_Z])[:, None]], axis=1),
        yaw=pchip(yaw),
        rp=pchip(plan[:, S.BASE_RP]),
        dof=dof,
        ball=pchip(plan[:, S.BALL_POS]),
        rfoot=(contact[0] > 0.5).astype(np.float32),
        lfoot=(contact[1] > 0.5).astype(np.float32),
    )


def _phases(rfoot: np.ndarray) -> tuple[np.ndarray, int]:
    n = len(rfoot)
    phase = np.full(n, PHASE_APPROACH, dtype=np.int32)
    hits = np.flatnonzero(rfoot > 0.5)
    if len(hits) == 0:
        return phase, -1
    k0 = int(hits[0])
    run_end = k0
    while run_end + 1 < n and rfoot[run_end + 1] > 0.5:
        run_end += 1
    phase[max(0, k0 - BACKSWING_FRAMES):k0] = PHASE_BACKSWING
    phase[k0:run_end + 1] = PHASE_STRIKE
    phase[run_end + 1:] = PHASE_RECOVER
    return phase, k0


def plan_to_reference(
    plan: np.ndarray,
    plan_hz: float,
    *,
    pelvis_pos: np.ndarray,
    ball_pos: np.ndarray,
    ball_quat: np.ndarray,
    goal_pos: np.ndarray,
    task: str = "kickball",
    require_kick: bool = True,
    max_start_err: float = 0.3,
    max_ball_start_err: float = 0.5,
    time_offset_frames: int = 0,
    ball_vel: np.ndarray | None = None,
    max_ball_drift: float = 0.25,
):
    """Returns (traj_data, target_yaw, info) or (None, None, info) if the plan is unusable.

    time_offset_frames: control ticks that passed since the plan's start state (replanning
    runs in the background), dropped from the front of the reference.
    ball_vel / max_ball_drift: if the real ball lies still (|v| < 0.2 m/s), reject a plan whose
    ball moves more than max_ball_drift before the kick: the foot would kick where the ball is not.
    """
    plan = np.asarray(plan, dtype=np.float32)
    info: dict = dict(ok=False, mode="direct")
    if plan.ndim != 2 or plan.shape[1] != S.FULL_STATE_DIM or len(plan) < 4:
        info["reason"] = f"plan shape {plan.shape}, expected (H>=4, {S.FULL_STATE_DIM})"
        return None, None, info
    if not np.all(np.isfinite(plan)):
        info["reason"] = "plan has NaN/inf"
        return None, None, info
    r = resample(plan, plan_hz)
    k = int(max(0, time_offset_frames))
    if k >= r["n"] - 10:
        info["reason"] = f"plan ({r['n']} frames) shorter than the time already spent ({k})"
        return None, None, info
    # Align the plan with *now*: k control ticks passed since its start state. The plan's own
    # timing can differ (e.g. it pauses before walking), so search +-1 s around k for the frame
    # whose pelvis is closest to where the robot actually is.
    if k > 0:
        lo, hi = max(0, k - 50), min(r["n"] - 10, k + 50)
        d = np.linalg.norm(r["base_p"][lo:hi, :2] - np.asarray(pelvis_pos, dtype=np.float32)[:2], axis=1)
        k = int(lo + np.argmin(d))
    start_err = float(np.linalg.norm(r["base_p"][k, :2] - np.asarray(pelvis_pos, dtype=np.float32)[:2]))
    ball_err = float(np.linalg.norm(r["ball"][k, :2] - np.asarray(ball_pos, dtype=np.float32)[:2]))
    info.update(start_err=start_err, ball_start_err=ball_err)
    if start_err > max_start_err:
        info["reason"] = f"plan is {start_err:.2f} m from the robot at frame {k}"
        return None, None, info
    if ball_err > max_ball_start_err:
        info["reason"] = f"plan's ball is {ball_err:.2f} m from the real ball at frame {k}"
        return None, None, info
    for key in ("base_p", "yaw", "rp", "dof", "ball", "rfoot", "lfoot"):
        r[key] = r[key][k:]
    n = r["n"] - k

    zmin, zmax = float(r["base_p"][:, 2].min()), float(r["base_p"][:, 2].max())
    if zmin < 0.45 or zmax > 1.1:
        info["reason"] = f"pelvis height {zmin:.2f}..{zmax:.2f} m outside 0.45..1.10"
        return None, None, info

    # the kick is the first ball contact of either foot (human data has left-foot kicks too)
    phase, strike = _phases(np.maximum(r["rfoot"], r["lfoot"]))
    if require_kick and task == "kickball" and strike < 0:
        info["reason"] = "plan has no foot-ball contact"
        return None, None, info

    if task == "kickball" and strike > 0 and ball_vel is not None \
            and float(np.linalg.norm(np.asarray(ball_vel, dtype=np.float32).reshape(-1)[:2])) < 0.2:
        drift = float(np.linalg.norm(r["ball"][:strike, :2] - np.asarray(ball_pos, dtype=np.float32)[:2], axis=1).max())
        info["ball_drift_before_kick"] = drift
        if drift > max_ball_drift:
            info["reason"] = f"plan's ball moves {drift:.2f} m before the kick (ball is lying still)"
            return None, None, info

    base_q = S.quat_from_yaw_rp(r["yaw"], r["rp"][:, 0], r["rp"][:, 1])
    contact = np.zeros((n, 4), dtype=np.float32)
    contact[:, 0] = r["lfoot"]
    contact[:, 1] = r["rfoot"]
    obj_p = np.asarray(plan[0, S.BALL_POS], dtype=np.float32)
    obj_q = np.asarray(ball_quat, dtype=np.float32).reshape(4)

    b = _TrajBuilder()
    edges = np.flatnonzero(np.diff(phase)) + 1
    for s0, s1 in zip(np.r_[0, edges], np.r_[edges, n]):
        m = int(s1 - s0)
        b.append(
            int(phase[s0]),
            lw_p=np.zeros((m, 3)), lw_q=np.tile([1, 0, 0, 0], (m, 1)),
            rw_p=np.zeros((m, 3)), rw_q=np.tile([1, 0, 0, 0], (m, 1)),
            obj_p=obj_p, obj_q=obj_q,
            torso_p=np.zeros((m, 3)), torso_yaw_q=base_q[s0:s1], torso_pitch_deg=np.zeros(m),
            la_p=np.zeros((m, 3)), ra_p=np.zeros((m, 3)),
            dof_pos=r["dof"][s0:s1], base_p=r["base_p"][s0:s1], base_q=base_q[s0:s1],
            contact=contact[s0:s1],
        )
    b.pad(PHASE_PAD, contact=np.zeros(4, dtype=np.float32), count=END_PAD)
    traj = b.finalize()

    yaw_at = float(_wrap(r["yaw"][strike if strike >= 0 else -1]))
    g = np.asarray(goal_pos, dtype=np.float32)[:2] - obj_p[:2]
    aim_err = float(np.degrees(abs(_wrap(yaw_at - np.arctan2(g[1], g[0])))))
    info.update(ok=True, reason="", n_frames=int(n + END_PAD), strike_frame_50hz=int(strike),
                aim_err_deg=aim_err, plan_steps=int(len(plan)), plan_hz=float(plan_hz),
                time_offset_frames=k)
    # the plan's ball per reference frame: the replanner compares the real ball with it
    info["_ref_ball"] = np.asarray(r["ball"], dtype=np.float32)
    return traj, yaw_at, info
