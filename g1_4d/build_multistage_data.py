"""Diffusion training file for walk / dribble / kick with a goal and a per-step action (MULTISTAGE_PLAN.md).

Columns = the 53D state + 6 more:  53-54 goal x, y (constant over the episode) | 55 walk or stand | 56 dribble | 57 kick
| 58 the switching distance of the episode (constant), so ONE model can be told at planning time to switch at 2, 3 or 4 m
| 59-60 pelvis - ball, squashed so that it is precise near the ball (planner_ms_desc.squash)
Sources (right-foot kicks, headings from the pelvis' left axis, robot starts at (0, 0) facing +x):
  kick          g1soccer_kicks_joined_clean.npz   walk -> kick            goal: on the kick line, <= its threshold away
  dribble_kick  dribble_kick/*.npz, ep_good       walk -> dribble -> kick goal: the simulated one
The action is dribble from the first tap's approach until the switch and kick from the switch on (the decision the
planner has to make), walk / stand before. The file keeps ep_switch_thr, so one threshold can be selected with --thr.

--salvage also uses the usable part of dribble->kick episodes that are not "good" (read from <file>.parts, which has
the simulated pelvis). Training windows end where the episode ends, so a cut tail is never shown as "stand still".
  dk_cut_end    good dribble, strict kick within 45 deg, then a fall: 90% of the falls happen while the robot holds the
                clip's frozen last frame, so the episode ends there (and good episodes lose the same frozen tail)
  dribble_only  good dribble, bad kick: ends at the switch. Every step still obeys the switching rule (ball farther
                than --thr -> dribble); at most --dribble-ratio of them per episode with a kick.

--neutral-actions  the action is walk unless the robot is about to touch the ball: dribble from 0.5 s before a tap to 0.8 s
                after it, kick from 0.5 s before the kick (use --kick-approach 0.5). Every place where we plan again is then
                "walk", wherever the last tap left the robot, and the start never tells the model what to do next.
--recover       runs with a bad tap (missed, or ball not toward the goal) that still ended in a good kick: only the part
                AFTER the last bad tap, so the data shows how to come back to the ball, not how to miss it.

    python g1_4d/build_multistage_data.py --thr 3 --out ~/g1_diffusion/data/multistage_thr3.npz
    python g1_4d/build_multistage_data.py --salvage --out ~/g1_diffusion/data/multistage_thr234_salv.npz
"""
from __future__ import annotations

import argparse
import glob
import os
import pickle
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from g1_4d.kick_outcome import outcome  # noqa: E402
from g1_4d.planner_ms_desc import squash  # noqa: E402
from g1_4d.se2 import pose_T, stable_heading, to_frame  # noqa: E402

D = os.path.expanduser("~/g1_diffusion/data")
WALK, DRIBBLE, KICK = 0, 1, 2
BODY = list(range(11)) + list(range(24, 53))          # reference columns that stop changing when the clip is over


def freeze_start(x):
    """First step of the frozen last pose (the clip is over, the reference repeats its last frame)."""
    i = np.flatnonzero(np.abs(np.diff(x[:, BODY], axis=0)).max(1) > 1e-3)
    return int(i[-1]) + 1 if len(i) else 0


def heal_resets(x, phase, piece, min_ramp=50):
    """Remove the teleports of the simulated dribble -> kick reference. Every new piece (tap, walk, kick) starts from the
    REAL robot, so the reference jumps by the tracking error collected so far (0.16 m median, 3-5 times an episode).
    The jump is spread over the end of the piece before it: from its last ball contact (at least 1 s) to its last step,
    so the command up to the contact stays as it was executed. Height, lean, joints and the feet relative to the pelvis
    are blended over the same steps."""
    x = x.copy()
    cut = np.flatnonzero((np.diff(phase.astype(int)) < 0) | (np.diff(piece.astype(int)) != 0)) + 1
    start = 0
    for k in cut:
        c = np.flatnonzero(x[start:k, 16:18].max(1) > 0.5)
        a = max(start, min(start + int(c[-1]) if len(c) else k - 75, k - min_ramp))
        n = k - a
        if n < 2:
            start = k
            continue
        w = np.arange(1, n + 1) / n
        w = (w * w * (3 - 2 * w))[:, None]
        d = x[k, :2] - x[k - 1, :2]
        dy = np.arctan2(x[k, 4], x[k, 3]) - np.arctan2(x[k - 1, 4], x[k - 1, 3])
        dy = (dy + np.pi) % (2 * np.pi) - np.pi
        yaw = w[:, 0] * dy
        co, si = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
        rot = lambda v: np.c_[co * v[:, :1] - si * v[:, 1:], si * v[:, :1] + co * v[:, 1:]]  # noqa: E731
        pel = x[a:k, :2].copy()
        for i, j in ((5, 7), (8, 10)):
            x[a:k, i:j] = pel + rot(x[a:k, i:j] - pel) + w * d
        for i, j in ((3, 5), (18, 20), (20, 22)):
            x[a:k, i:j] = rot(x[a:k, i:j])
        x[a:k, :2] = pel + w * d
        for i, j in ((5, 8), (8, 11)):                              # what is left of the feet's jump
            x[a:k, i:j] += w * (x[k, i:j] - x[k - 1, i:j])
        for c in (2, *range(22, 53)):
            x[a:k, c] += w[:, 0] * (x[k, c] - x[k - 1, c])
        start = k
    return x


def usable_part(r, min_after=50, min_len=400):
    """(source, end step) of a gen_dribble_kick result, or (None, reason)."""
    if "error" in r:
        return None, "error"
    if not np.any(r["piece"] > 0) or not r["taps"] or r["lost"]:
        return None, "never reached the switch"
    if not r["good"] and not all(t["touched"] and t["along"] > 0.1 for t in r["taps"]):
        return None, "bad dribble"
    x, sw = r["states"], int(np.flatnonzero(r["piece"] > 0)[0])
    if r["outcome"] == "kick" and r["goal_err"] <= 45.0:
        n0 = int(r["switch_tick"])
        hit = n0 + outcome(x[n0:], True, 0)["kick_tick"]
        end = min(len(x), freeze_start(x) + 10)
        if r["fell"]:
            low = x[:, 2] - r["pelvis_sim"][:, 2]                  # how far the real pelvis is below the reference
            up = np.flatnonzero(low <= 0.1)
            end = min(end, (int(up[-1]) if len(up) else 0) - 15)
        if r["good"]:                                              # never dropped; only the frozen tail goes
            return "dribble_kick", min(len(x), max(end, hit + min_after))
        if hit >= n0 and end - hit >= min_after:
            return ("dk_cut_end" if r["fell"] else "dribble_kick"), end
    return ("dribble_only", sw) if sw >= min_len else (None, "dribble too short")


def tap_pieces(phase, piece):
    """First steps of the pieces (taps, walk, kick, stand) of a gen_dribble_kick run."""
    return np.r_[0, np.flatnonzero((np.diff(phase.astype(int)) < 0) | (np.diff(piece.astype(int)) != 0)) + 1]


def recovery_start(r):
    """First step after the last bad tap of a run that still ended in a good kick, or None."""
    if "error" in r or r["good"] or r["fell"] or r["lost"] or r["outcome"] != "kick" or r["goal_err"] > 45.0:
        return None
    bad = [i for i, t in enumerate(r["taps"]) if not (t["touched"] and t["along"] > 0.1)]
    cut = tap_pieces(r["phase"], r["piece"])
    if not bad or len(cut) <= len(r["taps"]) or (r["piece"][cut[:len(r["taps"])]] > 0).any():
        return None
    return int(cut[bad[-1] + 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kicks", default=f"{D}/g1soccer_kicks_joined_clean.npz")
    ap.add_argument("--dribble-kicks", nargs="*", default=sorted(glob.glob(f"{D}/dribble_kick/dk_*.npz")))
    ap.add_argument("--thr", type=float, nargs="*", default=None, help="keep only dribble->kick episodes made with these")
    ap.add_argument("--kick-approach", type=float, default=1.5, help="s before the kick that count as the kick action")
    ap.add_argument("--max-kicks", type=int, default=0, help="limit the plain kick episodes (0 = all)")
    ap.add_argument("--salvage", action="store_true", help="also use the usable part of episodes that are not good")
    ap.add_argument("--neutral-actions", action="store_true", help="walk between the taps and before the kick's approach")
    ap.add_argument("--recover", action="store_true", help="also the part after the last bad tap of runs that ended well")
    ap.add_argument("--dribble-ratio", type=float, default=1.0, help="dribble_only episodes per dribble->kick episode")
    ap.add_argument("--slim-actions", action="store_true", help="store one action column (the diffusion uses none): smaller file")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    thrs = a.thr or [2.0, 3.0, 4.0]
    X, meta, why = [], [], Counter()

    def add(x, goal, act, src, thr, switch, kick):
        T = pose_T(x[0])
        x = to_frame(x, T)
        q = np.zeros(53)
        q[11:13] = goal[:2]
        g = to_frame(q, T)[11:13]
        X.append(np.c_[x, np.tile(g, (len(x), 1)), np.eye(3)[act], np.full(len(x), thr), squash(x[:, :2] - x[:, 11:13])].astype(np.float32))
        meta.append((src, thr, switch, kick, [g[0], g[1], 0.1]))
        why[src] += 1

    def add_dk(x, goal, phase, skill, piece, thr, switch_tick, src):
        x = x.copy()
        x[:, 3:5] = stable_heading(x)
        x = heal_resets(x, phase, piece)
        act = np.full(len(x), DRIBBLE)
        first = np.flatnonzero(skill == 3)                           # walking up to the first tap is walking
        act[:max(0, (first[0] if len(first) else 0) - 50)] = WALK
        sw = np.flatnonzero(piece > 0)
        act[sw[0] if len(sw) else len(x):] = KICK
        act[piece == 3] = WALK                                       # back to a stand after the kick
        if a.neutral_actions:
            act[:] = WALK
            cut = np.r_[tap_pieces(phase, piece), len(x)]
            for b, e in zip(cut[:-1], cut[1:]):
                c = np.flatnonzero(skill[b:e] == 3)
                if piece[b] == 0 and len(c):
                    act[max(b, b + c[0] + 10):min(e, b + c[-1] + 1)] = DRIBBLE      # the ball moves ~35 steps later
            if len(sw):
                hit = int(switch_tick) + max(0, outcome(x[int(switch_tick):], True, 0)["kick_tick"])
                act[max(sw[0], hit - int(a.kick_approach * 50)):] = KICK                 # as in the plain kicks: to the end
        add(x, goal, act, src, thr, int(sw[0]) if len(sw) else -1, int(switch_tick) if len(sw) else -1)

    use = lambda thr: not a.thr or np.isclose(a.thr, thr).any()  # noqa: E731
    for p in a.dribble_kicks:
        if a.salvage:
            extra, n_kick = [], 0
            for f in sorted(glob.glob(p + ".parts/*.pkl")):
                with open(f, "rb") as fh:
                    r = pickle.load(fh)
                if "thr" in r and not use(r["thr"]):
                    continue
                src, end = usable_part(r)
                if src is None:
                    why["not used: " + end] += 1
                    continue
                ep = (r["states"][:end], r["target"], r["phase"][:end], r["skill"][:end], r["piece"][:end], float(r["thr"]),
                      r["switch_tick"], src)
                if src == "dribble_only":
                    extra.append(ep)
                else:
                    add_dk(*ep)
                    n_kick += 1
            keep = rng.permutation(len(extra))[:int(a.dribble_ratio * n_kick)]
            why["not used: dribble_only over --dribble-ratio"] += len(extra) - len(keep)
            for i in keep:
                add_dk(*extra[i])
            continue
        if a.recover:
            for f in sorted(glob.glob(p + ".parts/*.pkl")):
                with open(f, "rb") as fh:
                    r = pickle.load(fh)
                b = recovery_start(r)
                if b is not None and use(r["thr"]):
                    add_dk(r["states"][b:], r["target"], r["phase"][b:], r["skill"][b:], r["piece"][b:], float(r["thr"]),
                           r["switch_tick"] - b, "recover")
        d = np.load(p)
        O, L, F, P, S = d["observations"], d["ep_length"], d["phase"], d["piece"], d["skill"]
        st = np.r_[0, np.cumsum(L)[:-1]]
        for i in np.flatnonzero(d["ep_good"]):
            thr = float(d["ep_switch_thr"][i])
            if use(thr):
                s = slice(st[i], st[i] + L[i])
                add_dk(O[s], d["ep_goal"][i], F[s], S[s], P[s], thr, d["ep_switch_tick"][i], "dribble_kick")
    K = np.load(a.kicks)
    O, L, kt, G = K["observations"], K["ep_length"], K["ep_kick_tick"], K["ep_goal"]
    st = np.r_[0, np.cumsum(L)[:-1]]
    idx = rng.permutation(len(L))[:a.max_kicks or None]
    for i in idx:
        x = O[st[i]:st[i] + L[i]]
        if np.linalg.norm(x[0, 14:16]) > 0.2:
            why["skipped: rolling ball"] += 1
            continue
        thr = float(rng.choice(thrs))
        u = G[i, :2] - x[0, 11:13]
        goal = x[0, 11:13] + u / np.linalg.norm(u) * rng.uniform(1.0, thr)      # close enough to kick at once
        act = np.full(len(x), WALK)
        act[max(0, int(kt[i] - a.kick_approach * 50)):] = KICK
        add(x, goal, act, "kick", thr, max(0, int(kt[i] - a.kick_approach * 50)), int(kt[i]))
    n = np.array([len(x) for x in X], np.int64)
    term = np.zeros(int(n.sum()), bool)
    term[np.cumsum(n) - 1] = True
    obs = np.concatenate(X)
    X.clear()
    src, thr, sw, kick, goal = zip(*meta)
    np.savez(os.path.expanduser(a.out), observations=obs, actions=obs[:, 24:25 if a.slim_actions else 53], terminals=term, ep_length=n,
             frame_skip=K["frame_skip"], control_hz=K["control_hz"],
             state_names=np.r_[K["state_names"].astype(str), ["goal_x", "goal_y", "act_walk", "act_dribble", "act_kick", "switch_dist",
                                                              "near_x", "near_y"]],
             ep_goal=np.array(goal, np.float32), ep_source=np.array(src), ep_switch_thr=np.array(thr, np.float32),
             ep_switch_tick=np.array(sw), ep_kick_tick=np.array(kick), ep_fell=np.zeros(len(n), bool),
             ep_touched=np.ones(len(n), bool), plan_frame=np.array("robot"))
    for s in sorted(set(src)):
        q = np.array(src) == s
        print(f"[multistage] {s:13s} {q.sum():5d} episodes, {n[q].sum() / 50 / 3600:.1f} h, length p50 {np.median(n[q]) / 50:.1f} s")
    print(f"[multistage] {dict(why)} | steps walk/dribble/kick {(obs[:, 55:58].mean(0)).round(2).tolist()} -> {a.out}")


if __name__ == "__main__":
    main()
