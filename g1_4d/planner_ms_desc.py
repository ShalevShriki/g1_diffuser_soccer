"""Columns of a multi-stage plan and a description of what one plan does (no torch, see planner_ms.py)."""
import numpy as np

COLS = (0, 1, 11, 12, 53, 54, 58, 55, 56, 57)
COLS_H = (0, 1, 11, 12, 3, 4, 53, 54, 58, 55, 56, 57)         # + heading cos, sin
COLS_R = COLS_H + (59, 60)                                    # + pelvis relative to the ball, squashed (see squash)
PEL, BALL, GOAL, THR, ACT = slice(0, 2), slice(2, 4), slice(4, 6), 6, slice(7, 10)
WALK, DRIBBLE, KICK = 0, 1, 2


SQUASH = 0.4


def squash(r):
    """Pelvis - ball in metres -> (-1, 1), steep near the ball: 10 cm at 0.3 m from the ball is 0.08-0.14 here, but only
    0.015 in the normalised field coordinates, where the plans miss the tap stance by 0.1-0.2 m (PROGRESS.md 2026-12-12)."""
    return r / (SQUASH + np.linalg.norm(r, axis=-1, keepdims=True))


def unsquash(s, limit=0.95):
    n = np.linalg.norm(s, axis=-1, keepdims=True)
    m = np.minimum(n, limit)
    return s / np.maximum(n, 1e-9) * SQUASH * m / (1.0 - m)


def near_pelvis(pel, ball, s, lo=0.8, hi=1.5):
    """Pelvis path from the relative columns near the ball, from the field coordinates far from it (smooth in between)."""
    r = unsquash(s)
    d = np.linalg.norm(r, axis=-1, keepdims=True)
    w = np.clip((hi - d) / (hi - lo), 0.0, 1.0)
    w = w * w * (3 - 2 * w)
    return pel + w * (ball + r - pel)


def describe(x, hz=10.0):
    """What one plan (H, 10) does: is the switch where it should be, and is the motion possible? Distances in metres."""
    act, g, thr = x[:, ACT].argmax(1), x[0, GOAL], float(np.median(x[:, THR]))
    db = np.linalg.norm(x[:, BALL] - g, axis=1)
    step = np.linalg.norm(np.diff(x[:, BALL], axis=0), axis=1)
    sp = np.convolve(step, np.ones(2) / 2, "same") * hz
    k = np.flatnonzero(act == KICK)
    s = int(k[0]) if len(k) else -1
    order = act[np.r_[True, np.diff(act) != 0]]
    move = np.flatnonzero(np.linalg.norm(x[:, BALL] - x[0, BALL], axis=1) > 0.1)
    return dict(thr=thr, start_dist=float(db[0]), switch=s, switch_dist=float(db[s]) if s >= 0 else np.nan,
                order="".join("wdk"[a] for a in order), kick_speed=float(sp[s:].max()) if s >= 0 else 0.0,
                dribble_speed=float(sp[:s].max()) if s > 1 else 0.0, end_dist=float(db[-1]), min_dist=float(db.min()),
                jump_ball=float(step.max()), jump_pelvis=float(np.linalg.norm(np.diff(x[:, PEL], axis=0), axis=1).max()),
                robot_to_ball=float(np.linalg.norm(x[move[0], PEL] - x[move[0], BALL])) if len(move) else np.nan)
