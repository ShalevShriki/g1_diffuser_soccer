"""Rigid ground-plane transforms (x, y, yaw) of 53D states, and the ball-goal planning frame.

A transform T = (a, t) maps world -> frame: p' = R(-a) (p - t), yaw' = yaw - a.
"""
import numpy as np

XY = ((0, 1), (5, 6), (8, 9), (11, 12))     # pelvis, left ankle, right ankle, ball
VEC = ((3, 4), (14, 15), (18, 19), (20, 21))  # heading (cos, sin), ball velocity, ankle velocities


def _rot(v, a):
    c, s = np.cos(a), np.sin(a)
    return np.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]], -1)


def to_frame(x, T, cols=None, inverse=False):
    """x: (..., 53), or a plan whose columns are the 53D columns `cols`."""
    cols = list(range(x.shape[-1])) if cols is None else list(cols)
    a, t = T
    y = np.array(x, copy=True)
    for pair, is_pos in [(p, True) for p in XY] + [(p, False) for p in VEC]:
        if pair[0] not in cols:
            continue
        k = [cols.index(pair[0]), cols.index(pair[1])]
        v = np.asarray(x[..., k], np.float64)
        if inverse:
            v = _rot(v, a) + (np.asarray(t) if is_pos else 0.0)
        else:
            v = _rot(v - (np.asarray(t) if is_pos else 0.0), -a)
        y[..., k] = v
    return y


def ballgoal_T(ball_xy, goal_xy):
    """Origin at the start ball, +x toward the goal."""
    u = np.asarray(goal_xy, np.float64)[:2] - np.asarray(ball_xy, np.float64)[:2]
    return float(np.arctan2(u[1], u[0])), np.asarray(ball_xy, np.float64)[:2].copy()


def pose_T(state):
    """Origin at the pelvis, +x along its heading (the frame all recordings start in)."""
    return float(np.arctan2(state[4], state[3])), np.asarray(state[:2], np.float64).copy()


def stable_heading(x):
    """(cos, sin) of the heading from the pelvis' left axis. x: (..., 53).

    The stored heading is the yaw of a yaw-pitch-roll split, which flips by 180 deg when the robot bends ~90 deg
    forward (picking a ball up): the split is singular there, the body does not turn. The left axis stays
    horizontal while bending, so its direction - 90 deg is the same heading without the singularity."""
    cy, sy, r, p = x[..., 3], x[..., 4], x[..., 22], x[..., 23]
    lx, ly = np.sin(p) * np.sin(r), np.cos(r)           # left axis before the yaw rotation (Ry(p) Rx(r) e_y)
    wx, wy = cy * lx - sy * ly, sy * lx + cy * ly
    n = np.maximum(np.hypot(wx, wy), 1e-6)
    return np.stack([wy / n, -wx / n], -1)
