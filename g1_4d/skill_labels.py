"""Per-step skill labels for every 53D episode file (for a future multi-skill planner).

One label per 50 Hz step, aligned with `observations`:
    0 STAND   robot (reference) not moving
    1 WALK    reference pelvis translating or turning
    2 KICK    a full kick: from 0.8 s before the kick tick to 0.6 s after (backswing, strike, recover)
    3 TAP     a dribble tap: CFgen phases 13-15 (backswing, strike, recover)
    4 TRAP    stopping a rolling ball (reserved, not produced yet)

Generated files (gen_dribble.py, gen_walk.py) store `skill` themselves, from the CFgen phase of every frame.
Recorded / older files get it from this module:
    python g1_4d/skill_labels.py ~/g1_diffusion/data/g1soccer_kick_big.npz ...   -> data/skills_<name>.npz
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

STAND, WALK, KICK, TAP, TRAP = 0, 1, 2, 3, 4
NAMES = ("stand", "walk", "kick", "tap", "trap")
HZ = 50.0
WALK_SPEED = 0.06        # m/s of the reference pelvis (0.25 s smoothing)
TURN_RATE = 0.20         # rad/s
KICK_BEFORE, KICK_AFTER = 0.8, 0.6   # s around the kick tick


def _smooth(v, w):
    if len(v) < w:
        return v
    k = np.ones(w) / w
    return np.convolve(np.pad(v, (w // 2, w - 1 - w // 2), mode="edge"), k, mode="valid")


def motion_labels(x50: np.ndarray) -> np.ndarray:
    """STAND / WALK from the reference pelvis of one 50 Hz episode (T, 53)."""
    x = np.asarray(x50, np.float64)
    if len(x) < 2:
        return np.zeros(len(x), np.uint8)
    v = np.r_[0.0, np.linalg.norm(np.diff(x[:, 0:2], axis=0), axis=1)] * HZ
    yaw = np.unwrap(np.arctan2(x[:, 4], x[:, 3]))
    w = np.abs(np.r_[0.0, np.diff(yaw)]) * HZ
    win = int(0.25 * HZ)
    moving = (_smooth(v, win) > WALK_SPEED) | (_smooth(w, win) > TURN_RATE)
    return np.where(moving, WALK, STAND).astype(np.uint8)


def with_action(labels: np.ndarray, tick: int, label: int, before: float = KICK_BEFORE,
                after: float = KICK_AFTER) -> np.ndarray:
    out = labels.copy()
    if tick >= 0:
        out[max(0, tick - int(before * HZ)):min(len(out), tick + int(after * HZ))] = label
    return out


def from_phases(x50: np.ndarray, phase: np.ndarray, swing_phases=(13, 14, 15), swing_label: int = TAP) -> np.ndarray:
    """CFgen-generated episodes: swing phases -> the action, everything else -> walk / stand by motion."""
    lab = motion_labels(x50)
    lab[np.isin(np.asarray(phase), swing_phases)] = swing_label
    return lab


def label_file(path: str) -> np.ndarray:
    """Recorded kick files: motion labels + KICK around the strict-kick tick (kick_outcome labels)."""
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from g1_4d.build_mlp_data import kick_labels_full
    d = np.load(path)
    L = d["ep_length"]
    st = np.concatenate([[0], np.cumsum(L)[:-1]])
    obs = d["observations"]
    lab = kick_labels_full(path, d)
    if lab is None and "ep_kick_tick" in d:          # kick-only files (build_kick_only_data): every episode kicks
        lab = (np.array(["kick"] * len(L)), d["ep_kick_tick"])
    out = np.zeros(int(L.sum()), np.uint8)
    for i, (s, n) in enumerate(zip(st, L)):
        x = obs[s:s + n]
        y = motion_labels(x)
        if lab is not None and str(lab[0][i]) == "kick":
            y = with_action(y, int(lab[1][i]), KICK)
        out[s:s + n] = y
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
    a = ap.parse_args()
    for p in a.files:
        p = os.path.expanduser(p)
        sk = label_file(p)
        out = os.path.join(a.out_dir, "skills_" + os.path.basename(p))
        np.savez_compressed(out, skill=sk, ep_length=np.load(p)["ep_length"])
        frac = {NAMES[k]: round(float(np.mean(sk == k)), 3) for k in range(len(NAMES)) if np.any(sk == k)}
        print(f"[skills] {os.path.basename(p)}: {frac} -> {out}", flush=True)


if __name__ == "__main__":
    main()
