"""Exact left/right mirror and rigid moves of 53D episodes (dfu_state layout, joints in MuJoCo order).

mirror53(x)          reflect across the world x-z plane (y -> -y) and swap left/right:
                     a left-foot kick becomes the same kick with the right foot.
move53(x, xy, yaw)   rotate about z by yaw, then translate by xy (world frame): puts an episode
                     where the robot starts in the simulator.
canon_right(x, foot) mirror if foot == 0, so every kick is a right-foot kick.

    python g1_4d/mirror53.py      # self-checks on recorded episodes
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_PERM = None
_SIGN = None


def _joint_mirror():
    global _PERM, _SIGN
    if _PERM is None:
        from g1_4d.clip_tools import _FK
        fk = _FK.get()
        _PERM, _SIGN = fk.mirror_perm.copy(), fk.mirror_sign.copy()
    return _PERM, _SIGN


def mirror53(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    y = x.copy()
    perm, sign = _joint_mirror()
    y[..., 1] = -x[..., 1]                      # pelvis y
    y[..., 4] = -x[..., 4]                      # yaw sin  (yaw -> -yaw)
    y[..., 5:8], y[..., 8:11] = x[..., 8:11], x[..., 5:8]      # swap ankles
    y[..., 6], y[..., 9] = -y[..., 6], -y[..., 9]
    y[..., 12] = -x[..., 12]                    # ball y
    y[..., 15] = -x[..., 15]                    # ball vy
    y[..., 16], y[..., 17] = x[..., 17], x[..., 16]           # foot-ball contacts
    y[..., 18:20], y[..., 20:22] = x[..., 20:22], x[..., 18:20]  # ankle velocities (r, l) swapped
    y[..., 19], y[..., 21] = -y[..., 19], -y[..., 21]
    y[..., 22] = -x[..., 22]                    # roll (ZYX euler); pitch unchanged
    y[..., 24:53] = x[..., 24:53][..., perm] * sign
    return y


def move53(x: np.ndarray, xy, yaw: float) -> np.ndarray:
    x = np.asarray(x)
    y = x.copy()
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s], [s, c]], x.dtype)
    t = np.asarray(xy, x.dtype)
    for sl in ((0, 1), (5, 6), (8, 9), (11, 12)):          # positions
        y[..., list(sl)] = x[..., list(sl)] @ R.T + t
    for sl in ((14, 15), (18, 19), (20, 21)):              # velocities
        y[..., list(sl)] = x[..., list(sl)] @ R.T
    yw = np.arctan2(x[..., 4], x[..., 3]) + yaw
    y[..., 3], y[..., 4] = np.cos(yw), np.sin(yw)
    return y


def canon_right(x: np.ndarray, foot: int) -> np.ndarray:
    return mirror53(x) if int(foot) == 0 else x


def _check():
    from g1_4d.expander import AnkleFK
    d = np.load(os.path.expanduser("~/g1_diffusion/data/g1soccer_kick_big.npz"))
    L = d["ep_length"]
    st = np.concatenate([[0], np.cumsum(L)[:-1]])
    fk = AnkleFK()
    worst = 0.0
    for i in (0, 7, len(L) - 1):
        x = d["observations"][st[i]:st[i] + L[i]].astype(np.float64)
        assert np.allclose(mirror53(mirror53(x)), x), "mirror twice must be identity"
        m = mirror53(x)
        ref = np.abs(np.concatenate(fk(x), 1) - x[:, 5:11]).max()   # FK error of the recording itself
        for y in (m, move53(x, (1.0, -2.0), 0.7), move53(m, (-3.0, 0.5), -2.0)):
            a = np.concatenate(fk(y), 1)       # ankles recomputed from the mirrored / moved pelvis + joints
            worst = max(worst, float(np.abs(a - y[:, 5:11]).max()) - float(ref))
    print(f"[mirror53] mirror twice = identity; FK ankles vs mirrored/moved ankle columns: extra err over the recording {worst:.2e} m")


if __name__ == "__main__":
    _check()
