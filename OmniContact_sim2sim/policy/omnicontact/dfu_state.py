"""State format shared by the diffusion planner (comp_diffuser) and OmniContact.

One planner state is a 22D vector in world coordinates (metres, m/s):

    idx    name                      source when recording
    0-1    pelvis x, y               reference ref_base_pos
    2      pelvis z                  reference ref_base_pos
    3-4    pelvis yaw (cos, sin)     reference ref_base_quat
    5-7    left ankle x, y, z        reference ref_left_ankle_future_pos
    8-10   right ankle x, y, z       reference ref_right_ankle_future_pos
    11-13  ball x, y, z              simulation (d.xpos of the ball)
    14-15  ball vx, vy               simulation (d.qvel of the ball)
    16     left foot contact flag    reference ref_contact[:, 0]
    17     right foot contact flag   reference ref_contact[:, 1]
    18-19  right ankle vx, vy        finite difference of the reference
    20-21  left ankle vx, vy         finite difference of the reference

Robot channels come from the reference that CFtrack was fed, so a plan in this
space can be decoded back into a reference. Ball channels come from the
simulation, because the ball's motion is a consequence of the kick.

Recordings are stored at the 50 Hz control rate; the planner works at
50 / FRAME_SKIP = 10 Hz.
"""
from __future__ import annotations

import numpy as np

STATE_DIM = 22
CONTROL_HZ = 50.0
FRAME_SKIP = 5
PLAN_HZ = CONTROL_HZ / FRAME_SKIP

STATE_NAMES = (
    "pelvis_x", "pelvis_y", "pelvis_z", "yaw_cos", "yaw_sin",
    "lankle_x", "lankle_y", "lankle_z",
    "rankle_x", "rankle_y", "rankle_z",
    "ball_x", "ball_y", "ball_z", "ball_vx", "ball_vy",
    "lfoot_contact", "rfoot_contact",
    "rankle_vx", "rankle_vy", "lankle_vx", "lankle_vy",
)
assert len(STATE_NAMES) == STATE_DIM

PELVIS_XY = slice(0, 2)
PELVIS_Z = 2
YAW_CS = slice(3, 5)
LANKLE = slice(5, 8)
RANKLE = slice(8, 11)
BALL_POS = slice(11, 14)
BALL_VEL = slice(14, 16)
LFOOT_CONTACT = 16
RFOOT_CONTACT = 17
RANKLE_VEL = slice(18, 20)
LANKLE_VEL = slice(20, 22)

LANKLE_BODY = "left_ankle_pitch_link"
RANKLE_BODY = "right_ankle_pitch_link"


def yaw_from_quat_wxyz(q: np.ndarray) -> np.ndarray:
    """Heading angle of quaternion(s) in MuJoCo (w, x, y, z) order."""
    q = np.asarray(q, dtype=np.float64)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _finite_diff(pos: np.ndarray, hz: float) -> np.ndarray:
    vel = np.zeros_like(pos)
    if len(pos) > 1:
        vel[1:] = (pos[1:] - pos[:-1]) * hz
        vel[0] = vel[1]
    return vel


def states_from_reference(
    traj: dict,
    frame_idx: np.ndarray,
    ball_pos: np.ndarray,
    ball_vel: np.ndarray,
) -> np.ndarray:
    """Build (T, 22) states at the control rate.

    traj: CFgen/finalize-style reference dict (needs ref_base_pos/quat, ankles, contact).
    frame_idx: (T,) reference frame used at each recorded control tick.
    ball_pos, ball_vel: (T, 3) simulated ball state at each tick.
    """
    idx = np.asarray(frame_idx, dtype=np.int64)
    base_p = np.asarray(traj["ref_base_pos"], dtype=np.float32)[idx]
    yaw = yaw_from_quat_wxyz(np.asarray(traj["ref_base_quat"])[idx])
    la = np.asarray(traj["ref_left_ankle_future_pos"], dtype=np.float32)[idx]
    ra = np.asarray(traj["ref_right_ankle_future_pos"], dtype=np.float32)[idx]
    contact = np.asarray(traj["ref_contact"], dtype=np.float32)[idx]

    s = np.zeros((len(idx), STATE_DIM), dtype=np.float32)
    s[:, PELVIS_XY] = base_p[:, :2]
    s[:, PELVIS_Z] = base_p[:, 2]
    s[:, 3] = np.cos(yaw)
    s[:, 4] = np.sin(yaw)
    s[:, LANKLE] = la
    s[:, RANKLE] = ra
    s[:, BALL_POS] = np.asarray(ball_pos, dtype=np.float32)[:, :3]
    s[:, BALL_VEL] = np.asarray(ball_vel, dtype=np.float32)[:, :2]
    s[:, LFOOT_CONTACT] = contact[:, 0]
    s[:, RFOOT_CONTACT] = contact[:, 1]
    s[:, RANKLE_VEL] = _finite_diff(ra, CONTROL_HZ)[:, :2]
    s[:, LANKLE_VEL] = _finite_diff(la, CONTROL_HZ)[:, :2]
    return s


def state_from_sim(state_cmd, fk_info: dict) -> np.ndarray:
    """Current 22D state from the live simulation (used as the planner's start state).

    Contacts and ankle velocities are set to 0: the robot is assumed to be
    standing when a plan is requested.
    """
    s = np.zeros(STATE_DIM, dtype=np.float32)
    base_p = np.asarray(state_cmd.base_pos, dtype=np.float32).reshape(3)
    yaw = float(yaw_from_quat_wxyz(np.asarray(state_cmd.base_quat).reshape(4)))
    s[PELVIS_XY] = base_p[:2]
    s[PELVIS_Z] = base_p[2]
    s[3], s[4] = np.cos(yaw), np.sin(yaw)
    s[LANKLE] = np.asarray(fk_info[LANKLE_BODY]["pos"], dtype=np.float32).reshape(3)
    s[RANKLE] = np.asarray(fk_info[RANKLE_BODY]["pos"], dtype=np.float32).reshape(3)
    s[BALL_POS] = np.asarray(state_cmd.ball_pos, dtype=np.float32).reshape(3)
    s[BALL_VEL] = np.asarray(getattr(state_cmd, "ball_lin_vel", np.zeros(3)), dtype=np.float32).reshape(-1)[:2]
    return s


def decimate(states: np.ndarray, frame_skip: int = FRAME_SKIP, offset: int = 0) -> np.ndarray:
    """50 Hz → planner rate."""
    return np.asarray(states)[offset::frame_skip]


# ----------------------------------------------------------------------------------------
# Full-body state (53D): the 22D state above + pelvis roll/pitch + 29 joint angles.
#
#    idx    name                      source when recording
#    0-21   the 22D state above
#    22-23  pelvis roll, pitch (rad)  reference ref_base_quat
#    24-52  29 joint angles (rad)     reference dof_pos (MuJoCo joint order)
#
# Base pose + joint angles determine every body link by forward kinematics, so a plan in
# this space is a complete whole-body motion: DFgen_direct turns each plan step into the
# reference CFtrack tracks, with no scripted generator in between.
# ----------------------------------------------------------------------------------------
N_DOF = 29
FULL_STATE_DIM = STATE_DIM + 2 + N_DOF
BASE_RP = slice(22, 24)
DOF = slice(24, 24 + N_DOF)


def rp_from_quat_wxyz(q: np.ndarray) -> np.ndarray:
    """(N, 4) wxyz -> (N, 2) roll, pitch (ZYX Euler)."""
    q = np.asarray(q, dtype=np.float64).reshape(-1, 4)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1.0, 1.0))
    return np.stack([roll, pitch], axis=-1).astype(np.float32)


def quat_from_yaw_rp(yaw: np.ndarray, roll: np.ndarray, pitch: np.ndarray) -> np.ndarray:
    """ZYX Euler (yaw, pitch, roll) -> (N, 4) wxyz."""
    cy, sy = np.cos(0.5 * yaw), np.sin(0.5 * yaw)
    cp, sp = np.cos(0.5 * pitch), np.sin(0.5 * pitch)
    cr, sr = np.cos(0.5 * roll), np.sin(0.5 * roll)
    q = np.stack([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], axis=-1)
    return (q / np.linalg.norm(q, axis=-1, keepdims=True)).astype(np.float32)


def full_states_from_reference(traj: dict, frame_idx: np.ndarray, ball_pos: np.ndarray,
                               ball_vel: np.ndarray) -> np.ndarray:
    """(T, 53) full-body states at the control rate (see states_from_reference)."""
    idx = np.asarray(frame_idx, dtype=np.int64)
    s22 = states_from_reference(traj, idx, ball_pos, ball_vel)
    rp = rp_from_quat_wxyz(np.asarray(traj["ref_base_quat"])[idx])
    dof = np.asarray(traj["dof_pos"], dtype=np.float32)[idx]
    return np.concatenate([s22, rp, dof], axis=-1).astype(np.float32)


def full_state_from_sim(state_cmd, fk_info: dict, ref_dof: np.ndarray | None = None) -> np.ndarray:
    """Current 53D state (planner start state).

    Pelvis, ankles and ball come from the simulation. The joint angles are reference-space,
    like the recordings: pass ref_dof = the joint angles of the reference frame CFtrack is
    tracking now, or None at episode start for the standing pose CFgen references start from
    (the simulator itself starts with all joints at 0, a pose that never occurs in the data).
    """
    s22 = state_from_sim(state_cmd, fk_info)
    rp = rp_from_quat_wxyz(np.asarray(state_cmd.base_quat).reshape(4))[0]
    if ref_dof is None:
        from policy.omnicontact.CFgen_meta1_loco import DEFAULT_JOINT_POS_MJ
        ref_dof = DEFAULT_JOINT_POS_MJ
    dof = np.asarray(ref_dof, dtype=np.float32).reshape(-1)[:N_DOF]
    return np.concatenate([s22, rp, dof]).astype(np.float32)


def state_for_dim(dim: int):
    """The sim-state builder that matches a planner's state dimension."""
    if int(dim) == STATE_DIM:
        return state_from_sim
    if int(dim) == FULL_STATE_DIM:
        return full_state_from_sim
    raise ValueError(f"unknown planner state dim {dim}")
