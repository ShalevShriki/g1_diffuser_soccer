"""What actually happened to the ball in a simulated episode: miss / touch / kick, and kick labels.

Measured from the *simulated* ball (53D states 11-15: ball position and velocity at 50 Hz) and the
first simulated robot-ball contact, never from the clip's folder name:

    miss   the robot never touched the ball
    touch  it touched the ball, but the ball did not leave: within 0.3 s of the first touch the ball
           never reached KICK_MIN_SPEED or never gained KICK_MIN_GAIN (a trap, push or graze)
    kick   at some moment t at or after the first touch, the ball's max speed in the next 0.3 s is
           >= KICK_MIN_SPEED (m/s) and >= its speed just before t + KICK_MIN_GAIN. The kick moment is
           the first such t; kick_after_trap = it came > 0.3 s after the first touch (receive, then kick).
           The ball only speeds up when the robot hits it (nothing else in the scene pushes it).

Only kicks get a direction / foot / speed label; everything else is labelled "none".
    dir_deg  ball direction from the kick moment to 1.0 s later, relative to the robot heading at the
             kick (+ = to the robot's left): forward |a| < 30, left 30..150, right -150..-30, back otherwise
    foot     0 left / 1 right: the foot the reference marks in contact with the ball within 0.2 s of the
             kick; if it marks none, the ankle closest to the ball at the kick (foot_from = contact / nearest)
"""
from __future__ import annotations

import numpy as np

KICK_MIN_SPEED = 1.5
KICK_MIN_GAIN = 1.0
HZ = 50.0


def outcome(states: np.ndarray, touched: bool, first_touch: int) -> dict:
    from g1_4d.state4d import BALL_POS, BALL_VEL, LFOOT_CONTACT, RFOOT_CONTACT, wrap, yaw_of
    x = np.asarray(states)
    out = dict(outcome="miss", kick_label="none", kick_dir_deg=np.nan, kick_speed=0.0, kick_foot=-1,
               kick_tick=-1, kick_after_trap=False, foot_from="")
    k0 = int(first_touch)
    if not touched or k0 < 0 or k0 >= len(x) - 1:
        return out
    v = np.linalg.norm(x[:, BALL_VEL], axis=1)
    w = int(0.3 * HZ)
    T = len(v)
    ts = np.arange(k0, T - 1)
    before = np.array([v[max(0, t - 3):t + 1].min() for t in ts])
    after = np.array([v[t:min(T, t + w)].max() for t in ts])
    ok = (after >= KICK_MIN_SPEED) & (after >= before + KICK_MIN_GAIN)
    out["kick_speed"] = float(after.max()) if len(after) else 0.0
    if not ok.any():
        out["outcome"] = "touch"
        return out
    k = int(ts[np.argmax(ok)])
    out.update(outcome="kick", kick_tick=k, kick_after_trap=bool(k - k0 > w),
               kick_speed=float(after[k - k0]))
    k1 = min(k + int(1.0 * HZ), len(x) - 1)
    d = x[k1, BALL_POS][:2] - x[k, BALL_POS][:2]
    a = float(np.degrees(wrap(np.arctan2(d[1], d[0]) - yaw_of(x[k]))))
    out["kick_dir_deg"] = a
    out["kick_label"] = ("forward" if abs(a) < 30 else "left" if 30 <= a < 150 else
                         "right" if -150 < a <= -30 else "back")
    c = x[max(0, k - 10):k + 10, [LFOOT_CONTACT, RFOOT_CONTACT]]   # reference foot contact near the kick
    if c.size and c.max() > 0.5:
        out["kick_foot"], out["foot_from"] = int(np.argmax(c.max(0))), "contact"
    else:
        from g1_4d.state4d import LANKLE, RANKLE
        sl = slice(max(0, k - 3), k + 2)
        dl = np.linalg.norm(x[sl, LANKLE][:, :2] - x[sl, BALL_POS][:, :2], axis=1).min()
        dr = np.linalg.norm(x[sl, RANKLE][:, :2] - x[sl, BALL_POS][:, :2], axis=1).min()
        out["kick_foot"], out["foot_from"] = int(dr < dl), "nearest"
    return out


def relabel_file(path: str, out_path: str | None = None, labels_only: bool = False) -> dict:
    """Recompute ep_outcome / ep_kick_* for a recorded npz (gen_kicks.py or record_*.py output)."""
    from collections import Counter
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    L = d["ep_length"].astype(np.int64)
    st = np.concatenate([[0], np.cumsum(L)[:-1]])
    rows = [outcome(d["observations"][s:s + n], bool(t), int(f))
            for s, n, t, f in zip(st, L, d["ep_touched"], d["ep_first_contact_tick"])]
    d["ep_outcome"] = np.array([r["outcome"] for r in rows])
    d["ep_kick_label"] = np.array([r["kick_label"] for r in rows])
    d["ep_kick_dir_deg"] = np.array([r["kick_dir_deg"] for r in rows], np.float32)
    d["ep_kick_speed"] = np.array([r["kick_speed"] for r in rows], np.float32)
    d["ep_kick_foot"] = np.array([r["kick_foot"] for r in rows], np.int8)
    d["ep_kick_tick"] = np.array([r["kick_tick"] for r in rows], np.int32)
    d["ep_kick_after_trap"] = np.array([r["kick_after_trap"] for r in rows])
    d["ep_kick_foot_from"] = np.array([r["foot_from"] for r in rows])
    if labels_only:   # write only the ep_* labels (for files we must not rewrite, e.g. the shared training file)
        d = {k: v for k, v in d.items() if k.startswith("ep_outcome") or k.startswith("ep_kick")}
        d["ep_length"] = L
    np.savez_compressed(out_path or path, **d)
    return dict(outcome=dict(Counter(d["ep_outcome"])), labels=dict(Counter(d["ep_kick_label"])))


if __name__ == "__main__":
    import json
    import sys
    for p in sys.argv[1:]:
        print(p, json.dumps(relabel_file(p)))
