"""Shared layout and helpers for the 4D planner + MLP pipeline (design A).

The planner (diffusion) works on 4D rows at PLAN_HZ = 10 Hz:

    z[t] = [pelvis_x, pelvis_y, ball_x, ball_y]          (world frame, metres)

The MLP turns a 4D plan into the 53D whole-body plan that the existing decoder
(OmniContact_sim2sim/policy/omnicontact/DFgen_direct.py) turns into the CF-Track
reference. The 53D layout is defined in OmniContact_sim2sim/policy/omnicontact/dfu_state.py;
the indices are repeated here so this module has no OmniContact import.

The MLP predicts, per future step, the "rest" of the state (REST_* below) in the
egocentric frame of the current step (origin = current pelvis xy, x axis = current heading).
"""
from __future__ import annotations

import numpy as np

CONTROL_HZ = 50.0
FRAME_SKIP = 5
PLAN_HZ = CONTROL_HZ / FRAME_SKIP

# ---- 53D layout (dfu_state.py) ----
FULL_DIM = 53
PELVIS_XY = slice(0, 2)
PELVIS_Z = 2
YAW_CS = slice(3, 5)
LANKLE = slice(5, 8)
RANKLE = slice(8, 11)
BALL_POS = slice(11, 14)
BALL_VEL = slice(14, 16)
LFOOT_CONTACT, RFOOT_CONTACT = 16, 17
BASE_RP = slice(22, 24)
DOF = slice(24, 53)
N_DOF = 29

# ---- 4D layout ----
IDX_4D = (0, 1, 11, 12)          # columns of the 53D state that form the 4D plan
Z_PELVIS = slice(0, 2)
Z_BALL = slice(2, 4)

# ---- what the MLP predicts per step ("rest"), egocentric ----
#   pelvis z (1), dyaw cos/sin relative to current heading (2), roll/pitch (2),
#   29 joint angles, 2 contact logits (left, right foot-ball contact)
REST_NAMES = (["pelvis_z", "dyaw_cos", "dyaw_sin", "roll", "pitch"]
              + [f"dof{i}" for i in range(N_DOF)] + ["lfoot_contact", "rfoot_contact"])
REST_DIM = len(REST_NAMES)       # 36
R_PZ, R_DYAW, R_RP, R_DOF, R_CONTACT = 0, slice(1, 3), slice(3, 5), slice(5, 34), slice(34, 36)
R_CONT_DIMS = 34                 # first 34 dims are continuous (regression); last 2 are logits

# robot proprio part of the current state that the MLP sees (no world position)
#   pelvis z, roll, pitch, 29 joint angles, 2 contact flags  -> 34
PROPRIO_DIM = 1 + 2 + N_DOF + 2


def yaw_of(full: np.ndarray) -> np.ndarray:
    full = np.asarray(full)
    return np.arctan2(full[..., 4], full[..., 3])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rot2(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]], dtype=np.float32)


def to_ego_xy(xy: np.ndarray, origin: np.ndarray, yaw: float) -> np.ndarray:
    """World xy (..., 2) -> frame at origin with x along heading yaw."""
    return (np.asarray(xy, np.float32) - np.asarray(origin, np.float32)[:2]) @ rot2(yaw)  # = R(-yaw) applied


def from_ego_xy(xy: np.ndarray, origin: np.ndarray, yaw: float) -> np.ndarray:
    return np.asarray(xy, np.float32) @ rot2(yaw).T + np.asarray(origin, np.float32)[:2]


def proprio_of(full: np.ndarray) -> np.ndarray:
    """(…, 53) -> (…, 34) robot proprio features (frame-free)."""
    full = np.asarray(full, np.float32)
    return np.concatenate([full[..., PELVIS_Z:PELVIS_Z + 1], full[..., BASE_RP], full[..., DOF],
                           full[..., LFOOT_CONTACT:RFOOT_CONTACT + 1]], axis=-1)


def rest_of(full_future: np.ndarray, yaw0: float) -> np.ndarray:
    """(K, 53) future states -> (K, 36) MLP targets, heading relative to yaw0."""
    f = np.asarray(full_future, np.float32)
    dyaw = wrap(yaw_of(f) - yaw0)
    out = np.zeros((len(f), REST_DIM), np.float32)
    out[:, R_PZ] = f[:, PELVIS_Z]
    out[:, R_DYAW] = np.stack([np.cos(dyaw), np.sin(dyaw)], -1)
    out[:, R_RP] = f[:, BASE_RP]
    out[:, R_DOF] = f[:, DOF]
    out[:, R_CONTACT] = f[:, [LFOOT_CONTACT, RFOOT_CONTACT]]
    return out


def first_contact_foot(full: np.ndarray) -> int:
    """0 = left foot touches the ball first, 1 = right, -1 = no contact."""
    c = np.asarray(full)[:, [LFOOT_CONTACT, RFOOT_CONTACT]] > 0.5
    hits = np.flatnonzero(c.any(1))
    if len(hits) == 0:
        return -1
    row = c[hits[0]]
    return 1 if row[1] and not row[0] else 0 if row[0] and not row[1] else 1


def episodes(npz) -> list[tuple[int, int]]:
    L = np.asarray(npz["ep_length"], np.int64)
    s = np.concatenate([[0], np.cumsum(L)[:-1]])
    return list(zip(s.tolist(), (s + L).tolist()))
