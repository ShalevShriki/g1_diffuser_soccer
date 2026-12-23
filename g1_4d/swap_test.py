"""Which part of the plan gets worse from one checkpoint to another? One tap per layout (recorded episodes the models never
saw); the plans of two checkpoints A and B and mixtures of them, aligned at the moment of the touch:

  A, B           the plans as they are
  A_ball+B       robot (path and heading) of B, ball of A         B_ball+A   the other way round
  A+B_head       plan of A with the heading of B                   B+A_head   the other way round
  B_strong       B, but only candidates whose tap moves the ball >= --strong m in 0.5 s are allowed

    python g1_4d/swap_test.py --run RUN_DIR --a 40000 --b 160000 --n 120 --out runs/tap_test/swap14.npz       (compdfu env)
    python g1_4d/tap_test.py sim --plans runs/tap_test/swap14.npz --workers 6                                  (omnicontact env)
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def shift(src, t_src, t_dst, n):
    """Rows of src moved in time so that its row t_src lands on t_dst; the ends are held."""
    return src[np.clip(np.arange(n) - t_dst + t_src, 0, len(src) - 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--a", default="40000")
    ap.add_argument("--b", default="160000")
    ap.add_argument("--mlp", default="runs/mlp6d_taps_aug8/mlp.npz")
    ap.add_argument("--data", default="~/g1_diffusion/data/dribble_kick/held_plain.npz")
    ap.add_argument("--strong", type=float, default=0.55)
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from g1_4d import tap_test
    from g1_4d.features import touch_steps
    from g1_4d.ms_server import ClosedLoop
    from g1_4d.planner4d_server import torch
    tap_test.DK = os.path.expanduser(a.data)
    R = list(tap_test.recorded(a.n))
    run = os.path.abspath(a.run)
    cl = ClosedLoop(run, os.path.abspath(a.mlp), a.a, 32)
    expand, seen = cl.ex.expand, {}

    def spy(z, start):
        seen["z"] = np.array(z)
        return expand(z, start)
    cl.ex.expand = spy
    Z = {}
    for name, ep, strong in (("A", a.a, 0), ("B", a.b, 0), ("B_strong", a.b, a.strong), ("A_strong", a.a, a.strong)):
        d = torch.load(f"{run}/state_{ep}.pt", map_location="cpu", weights_only=False)
        cl.pl.dfu.load_state_dict(d["ema"])
        cl.strong = strong
        torch.manual_seed(0)
        Z[name] = []
        for _, thr, g, x in R:
            try:
                cl.step(x[0], g, thr, 0, x[0, 11:13])
                Z[name].append(seen["z"])
            except ValueError:
                Z[name].append(None)
        print(name, "step", int(d["step"]), "plans", sum(z is not None for z in Z[name]), flush=True)
    arms = {k: [] for k in ("rec_mlp", "A", "B", "A_ball+B", "B_ball+A", "A+B_head", "B+A_head", "B_strong", "A_strong")}
    none = np.zeros((0, 53), np.float32)
    for i, (_, _, g, x) in enumerate(R):
        s = x[0]
        z0 = x[:, list(cl.ex.cfg_plan_cols)]
        ts = touch_steps(z0[:, 2:4], z0[:, :2])
        from g1_4d.ms_server import cut_point
        arms["rec_mlp"].append(expand(z0[:cut_point(np.c_[z0[:, :4], np.zeros((len(z0), 6))], ts[0], ts[1] if len(ts) > 1 else -1, True)], s))
        for k in ("A", "B", "B_strong", "A_strong"):
            arms[k].append(none if Z[k][i] is None else expand(Z[k][i], s))
        A, B = Z["A"][i], Z["B"][i]
        t = [None if z is None else touch_steps(z[:, 2:4], z[:, :2])[:1] for z in (A, B)]
        if not t[0] or not t[1]:
            for k in ("A_ball+B", "B_ball+A", "A+B_head", "B+A_head"):
                arms[k].append(none)
            continue
        ta, tb = t[0][0], t[1][0]
        for k, host, don, th, td, cols in (("A_ball+B", B, A, tb, ta, (2, 3)), ("B_ball+A", A, B, ta, tb, (2, 3)),
                                           ("A+B_head", A, B, ta, tb, (4, 5)), ("B+A_head", B, A, tb, ta, (4, 5))):
            z = host.copy()
            z[:, list(cols)] = shift(don, td, th, len(host))[:, list(cols)]
            arms[k].append(expand(z, s))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez(a.out, seed=[r[0] for r in R], thr=[r[1] for r in R], goal=np.array([r[2] for r in R]), arms=list(arms),
             **{f"plan_{k}": np.array(v + [None], dtype=object)[:-1] for k, v in arms.items()},
             **{f"z_{k}": np.array(v + [None], dtype=object)[:-1] for k, v in Z.items()})
    print(f"[swap_test] {len(R)} layouts -> {a.out}")


if __name__ == "__main__":
    main()
