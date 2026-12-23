"""Library of recorded human kicks at a still ball, to continue from any robot + ball state.

Every clip is stored in the ball-goal frame (se2.py: start ball at (0, 0), kick along +x), with the frames where the
robot is slow enough to enter it (`entries`, >= 1.5 s before the kick). `pick` returns the clip + entry whose
robot-ball-goal geometry is closest to the current one.

    python g1_4d/kick_library.py        builds ~/g1_diffusion/data/kick_library.npz
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from g1_4d.se2 import ballgoal_T, to_frame  # noqa: E402

PATH = os.path.expanduser("~/g1_diffusion/data/kick_library.npz")


def build(src=os.path.expanduser("~/g1_diffusion/data/g1soccer_kicks_joined_clean.npz"), out=PATH):
    d = np.load(src)
    O, L, K, G, S, C = (d[k] for k in ("observations", "ep_length", "ep_kick_tick", "ep_goal", "ep_source", "ep_clip"))
    st = np.r_[0, np.cumsum(L)[:-1]]
    xs, ent, kt, clip = [], [], [], []
    for i in np.flatnonzero(S == "hf"):
        x, k = O[st[i]:st[i] + L[i]], int(K[i])
        if (np.linalg.norm(x[0, 14:16]) > 0.2
                or np.linalg.norm(x[:max(1, k - 10), 11:13] - x[0, 11:13], axis=1).max() > 0.1):
            continue
        # the decoder times the strike by the first contact flag: keep only the one at the kick, mark it if missing
        x = x.copy()
        near = np.zeros(len(x), bool)
        near[max(0, k - 15):k + 16] = True
        x[~near, 16:18] = 0.0
        if x[near, 16:18].max() < 0.5:
            w = slice(max(0, k - 5), k + 6)
            foot = int(np.argmin([np.linalg.norm(x[w, c:c + 2] - x[w, 11:13], axis=1).min() for c in (5, 8)]))
            x[max(0, k - 3):k + 12, 16 + foot] = 1.0
        x = to_frame(x, ballgoal_T(x[0, 11:13], G[i])).astype(np.float32)
        v = np.linalg.norm(np.diff(x[:max(2, k - 75), :2], axis=0), axis=1) * 50
        for c in np.flatnonzero(v < 0.15)[::10]:
            ent.append((len(xs), int(c)))
        xs.append(x)
        kt.append(k)
        clip.append(str(C[i]))
    np.savez(out, states=np.concatenate(xs), length=np.array([len(x) for x in xs]), kick=np.array(kt),
             entry=np.array(ent), clip=np.array(clip))
    print(f"[library] {len(xs)} clips, {len(ent)} entry points -> {out}")


STATS = os.path.splitext(PATH)[0] + "_stats.npz"


def build_stats(files, out=STATS, prior=6.0):
    """Per clip: how often it gave a strict kick within 45 deg of the goal in gen_dribble_kick runs (shrunk to the mean)."""
    n_clip = len(np.load(PATH)["length"])
    ok, n = np.zeros(n_clip), np.zeros(n_clip)
    for f in files:
        d = np.load(f)
        c, use = d["ep_clip_idx"], (d["ep_clip_idx"] >= 0) & (d["ep_outcome"] != "none")
        np.add.at(n, c[use], 1)
        np.add.at(ok, c[use], ((d["ep_outcome"] == "kick") & (d["ep_goal_err"] <= 45))[use])
    m = ok.sum() / n.sum()
    np.savez(out, rate=(ok + prior * m) / (n + prior), n=n, ok=ok)
    print(f"[library] {int((n > 0).sum())} clips tried, mean rate {m:.2f} -> {out}")


class KickLibrary:
    def __init__(self, path=PATH, stats=None):
        self.rate = np.load(stats)["rate"] if stats else None
        d = np.load(path)
        self.x, self.L, self.kick, self.entry = d["states"], d["length"], d["kick"], d["entry"]
        self.clip = d["clip"]
        self.st = np.r_[0, np.cumsum(self.L)[:-1]]
        p = self.x[self.st[self.entry[:, 0]] + self.entry[:, 1]]
        self.pose = np.c_[p[:, :2], np.arctan2(p[:, 4], p[:, 3])]

    def pick(self, robot_xy, robot_yaw, ball_xy, goal_xy, rng, top=8):
        """-> states (n, 53) in the world from the entry on, kick index in them, position / yaw error of the entry."""
        T = ballgoal_T(ball_xy, goal_xy)
        s = np.zeros(53)
        s[:2], s[3], s[4], s[11:13] = robot_xy, np.cos(robot_yaw), np.sin(robot_yaw), ball_xy
        f = to_frame(s, T)
        dp = np.linalg.norm(self.pose[:, :2] - f[:2], axis=1)
        dy = np.abs(np.angle(np.exp(1j * (self.pose[:, 2] - np.arctan2(f[4], f[3])))))
        near = np.argsort(dp + 0.3 * dy)[:top]
        w = None
        if self.rate is not None:                            # clips that gave kicks before are drawn more often
            w = self.rate[self.entry[near, 0]] ** 2
            w = w / w.sum()
        j = int(rng.choice(near, p=w))
        c, e = self.entry[j]
        x = to_frame(self.x[self.st[c] + e:self.st[c] + self.L[c]], T, inverse=True)
        return x.astype(np.float32), int(self.kick[c] - e), float(dp[j]), float(dy[j]), int(c)


def blend_in(x, robot_xy, robot_yaw, n=40):
    """Start the clip exactly at the robot's pose and let the offset fade over n frames (the ball is not moved)."""
    y = x.copy()
    w = 0.5 * (1 + np.cos(np.pi * np.clip(np.arange(len(x)) / n, 0, 1)))
    yaw = np.arctan2(x[:, 4], x[:, 3])
    dyaw = np.angle(np.exp(1j * (robot_yaw - yaw[0]))) * w
    e = (np.asarray(robot_xy) - x[0, :2])[None] * w[:, None]
    c, s = np.cos(dyaw), np.sin(dyaw)
    for a, b in ((5, 6), (8, 9)):                        # ankles turn with the pelvis
        r = x[:, [a, b]] - x[:, :2]
        y[:, a], y[:, b] = c * r[:, 0] - s * r[:, 1] + x[:, 0] + e[:, 0], s * r[:, 0] + c * r[:, 1] + x[:, 1] + e[:, 1]
    y[:, :2] = x[:, :2] + e
    y[:, 3], y[:, 4] = np.cos(yaw + dyaw), np.sin(yaw + dyaw)
    return y


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 2 and sys.argv[1] == "stats":         # python g1_4d/kick_library.py stats dk_*.npz
        build_stats(sys.argv[2:])
    else:
        build()
