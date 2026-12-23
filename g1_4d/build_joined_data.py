"""More kick situations for the diffusion: a recorded walk (gen_walk.py) joined to the start of a real kick clip.

The kick-only file has 1,252 still-ball starts and only 379 with the ball >= 0.9 m away, while the planner is asked
for 0.8-2.5 m in any direction. Here each still-ball kick clip gets new starts: one walking leg is moved rigidly so
that it ends exactly in the clip's first pose (x, y, heading), the ball lies still at the clip's ball for the whole
walk, and the result is moved so that the robot starts at (0, 0) facing +x.
  - ball distance at the start is balanced over 0.4-2.8 m, the ball direction over 8 sectors
  - the walk may not come within 0.35 m of the ball or jump at the seam; the whole episode fits in one plan (12.4 s)
Only the plan columns (pelvis, heading, ball) are meant to be used: joints jump at the seam, do not train the MLP on it.

    python g1_4d/build_joined_data.py --n 6000 --out ~/g1_diffusion/data/g1soccer_kicks_joined.npz
    ... --frame ballgoal      additionally (or with --n 0: only) store everything in the ball-goal frame (se2.py)
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from g1_4d.se2 import ballgoal_T, pose_T, stable_heading, to_frame  # noqa: E402

D = os.path.expanduser("~/g1_diffusion/data")


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def walking_legs(paths, keep_still=15):
    """Single walking legs (stand -> walk -> stand) of good episodes, standing trimmed to keep_still frames."""
    out = []
    for p in paths:
        d = np.load(p)
        obs, leg = d["observations"], d["leg"]
        st = np.r_[0, np.cumsum(d["ep_length"])[:-1]]
        for i in np.flatnonzero(d["ep_good"]):
            x, g = obs[st[i]:st[i] + d["ep_length"][i]], leg[st[i]:st[i] + d["ep_length"][i]]
            for k in np.unique(g[g >= 0]):
                w = x[g == k]
                if len(w) < 30:
                    continue
                v = np.linalg.norm(np.diff(w[:, :2], axis=0), axis=1) * 50
                yaw = np.unwrap(np.arctan2(w[:, 4], w[:, 3]))
                act = np.flatnonzero((np.convolve(v, np.ones(13) / 13, "same") > 0.06)
                                     | (np.abs(np.convolve(np.diff(yaw), np.ones(13) / 13, "same")) * 50 > 0.2))
                if len(act) < 20:
                    continue
                w = w[max(0, act[0] - keep_still):act[-1] + keep_still]
                if np.linalg.norm(w[-1, :2] - w[0, :2]) > 0.2:
                    out.append(w.astype(np.float32))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kicks", default=f"{D}/g1soccer_kicks_right.npz")
    ap.add_argument("--walks", nargs="*", default=[f"{D}/walk/walk_0.npz", f"{D}/walk/walk_1.npz"])
    ap.add_argument("--n", type=int, default=6000, help="joined episodes to add to the original ones")
    ap.add_argument("--max-seconds", type=float, default=12.4)
    ap.add_argument("--max-tries", type=int, default=60, help="tries per wanted episode (far bins may stay short)")
    ap.add_argument("--clearance", type=float, default=0.35)
    ap.add_argument("--frame", default="robot", choices=("robot", "ballgoal"))
    ap.add_argument("--clean", action="store_true", help="repair heading flips (se2.stable_heading) and drop clips "
                    "that bend down before the kick (picking the ball up)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    K = np.load(a.kicks)
    L = K["ep_length"]
    st = np.r_[0, np.cumsum(L)[:-1]]
    O = K["observations"]                  # load once: K[...] re-reads the file on every access
    eps = [O[s:s + n].astype(np.float32) for s, n in zip(st, L)]
    if a.clean:
        for e in eps:
            e[:, 3:5] = stable_heading(e)
    goals = [g.astype(np.float32) for g in K["ep_goal"]]
    kick = list(K["ep_kick_tick"].astype(int))
    src, clip = [f"{s}" for s in K["ep_source"]], [f"{c}" for c in K["ep_clip"]]
    if a.clean:
        keep = [i for i, e in enumerate(eps) if e[:max(1, kick[i] - 15), 23].max() < 1.0]
        print(f"[join] clean: heading from the left axis; dropped {len(eps) - len(keep)} clips that bend down before the kick")
        eps, goals, kick, src, clip = ([v[i] for i in keep] for v in (eps, goals, kick, src, clip))
    if a.n:
        legs = walking_legs(a.walks)
        if a.clean:
            for w in legs:
                w[:, 3:5] = stable_heading(w)
        llen = np.array([len(w) for w in legs])
        still = [i for i in range(len(eps)) if np.linalg.norm(eps[i][0, 14:16]) < 0.2
                 and np.linalg.norm(eps[i][:max(1, kick[i] - 10), 11:13] - eps[i][0, 11:13], axis=1).max() < 0.1]
        print(f"[join] {len(legs)} walking legs, median {np.median(llen) / 50:.1f} s; {len(still)} still-ball clips")
        bins = np.zeros((6, 8), int)                    # ball distance 0.4..2.8 m x direction
        cap = int(np.ceil(a.n / bins.size))
        why, added, tries = Counter(), 0, 0
        while added < a.n and tries < a.max_tries * a.n:
            tries += 1
            i = still[rng.integers(len(still))]
            x, k = eps[i], kick[i]
            # enter the clip at a slow moment, at least 1.5 s before the kick
            v = np.linalg.norm(np.diff(x[:max(2, k - 75), :2], axis=0), axis=1) * 50
            slow = np.flatnonzero(v < 0.15)
            c0 = int(rng.choice(slow)) if len(slow) else 0
            w = legs[rng.integers(len(legs))]
            if (len(w) + len(x) - c0) / 50 > a.max_seconds:
                why["too long"] += 1
                continue
            x = x[c0:]
            b = x[0, 11:13]
            # cheap test first: only the walk's first pose, seen from which the ball distance / direction follow
            y0 = to_frame(to_frame(w[0], pose_T(w[-1])), pose_T(x[0]), inverse=True)
            rel = to_frame(x[0], pose_T(y0))[11:13]
            dist, ang = np.linalg.norm(rel), np.arctan2(rel[1], rel[0])
            if not 0.4 <= dist < 2.8:
                why["ball distance"] += 1
                continue
            bi = int((dist - 0.4) / 0.4), int((ang + np.pi) / (2 * np.pi) * 8) % 8
            if bins[bi] >= cap:
                why["bin full"] += 1
                continue
            y = to_frame(to_frame(w, pose_T(w[-1])), pose_T(x[0]), inverse=True)   # walk ends in the clip's first pose
            if np.linalg.norm(y[:, :2] - b, axis=1).min() < min(a.clearance, np.linalg.norm(x[0, :2] - b) - 0.02):
                why["walks through the ball"] += 1
                continue
            bins[bi] += 1
            y[:, 11:14], y[:, 14:18] = x[0, 11:14], 0.0
            e = np.concatenate([y, x[1:]]).astype(np.float32)
            T = pose_T(e[0])
            eps.append(to_frame(e, T).astype(np.float32))
            g = goals[i].copy()
            q = np.zeros(53)
            q[11:13] = g[:2]
            g[:2] = to_frame(q, T)[11:13]
            goals.append(g)
            kick.append(len(y) + k - c0 - 1)
            src.append("joined")
            clip.append(clip[i])
            added += 1
        print(f"[join] added {added} in {tries} tries, rejected {dict(why)}\n[join] per distance bin {bins.sum(1).tolist()}"
              f" | per direction {bins.sum(0).tolist()}")
    if a.frame == "ballgoal":
        for i, e in enumerate(eps):
            eps[i] = to_frame(e, ballgoal_T(e[0, 11:13], goals[i])).astype(np.float32)
            goals[i] = np.array([np.linalg.norm(goals[i][:2] - e[0, 11:13]), 0.0, goals[i][2]], np.float32)
    n = np.array([len(e) for e in eps], np.int64)
    term = np.zeros(int(n.sum()), bool)
    term[np.cumsum(n) - 1] = True
    obs = np.concatenate(eps)
    np.savez(os.path.expanduser(a.out), observations=obs, actions=obs[:, 24:53], terminals=term,
             frame_skip=K["frame_skip"], control_hz=K["control_hz"], state_names=K["state_names"], ep_length=n,
             ep_goal=np.stack(goals), ep_kick_tick=np.array(kick), ep_source=np.array(src), ep_clip=np.array(clip),
             ep_fell=np.zeros(len(n), bool), ep_touched=np.ones(len(n), bool), ep_outcome=np.array(["kick"] * len(n)),
             plan_frame=np.array(a.frame))
    print(f"[join] {len(n)} episodes, {n.sum() / 50 / 3600:.1f} h, frame {a.frame} -> {a.out}")


if __name__ == "__main__":
    main()
