"""Measure what one call of the learned multi-stage planner does to the ball: the numbers the tree's model resamples.

Source: the 960 stored closed-loop runs of the relay's model (14D v4, 80k weights = file state_40000.pt, MLP
mlp6d_taps_aug8, default ms_server.py), `g1_4d_mlp/runs/ms_eval/h14v4_80k{,_s78..s86}.json` + their `.npz.parts/*.pkl`
(ball path at 50 Hz). Read only; nothing is simulated. One record per planner call ("touch"):

    thr, dist0 (ball -> target when the call is made), act (1 tap / 2 kick), robot_ball (robot -> ball at the call),
    along / lateral (ball displacement in the frame "ball -> target", m), dur (s until the next call / the end),
    touched, strict (kick only: g1_4d.kick_outcome rule >= 1.5 m/s and gain >= 1 m/s), fell (the episode ended by a fall
    during this call), refused (only per episode in the stored rows).

Also (default): the planner calls of the three-player trial runs (`--trials`), read from their npz: the ball where it
would stop when the call was made (decision log) -> where it would stop at the next decision (or where it lies at the
end). These are the real three-player situations (the robot often reaches the ball from the side); their kicks roll
shorter (~0.8 m) than in the single-robot evals (1.2 m).

    python -m g1multi.tree.fit_outcomes            # -> runs/tree/outcomes.json + a printed table
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle

import numpy as np

from g1multi import paths

FILES = ["h14v4_80k"] + [f"h14v4_80k_s{s}" for s in range(78, 87)]      # seeds 77-86, default server


def records(tag):
    from g1_4d.gen_dribble_kick import rest_point
    from g1_4d.sim_multistage import layout
    meta = json.load(open(os.path.join(paths.BASE, "runs/ms_eval", tag + ".json")))
    out, eps = [], []
    for f in sorted(glob.glob(os.path.join(paths.BASE, "runs/ms_eval", tag + ".npz.parts", "*.pkl"))):
        r = pickle.load(open(f, "rb"))
        if "plans" not in r:
            continue
        _, target, _ = layout(dict(seed=r["seed"], thr=r["thr"], extra=meta["args"]["extra"], near=False))
        X = r["_arrays"]["states"]
        end = rest_point(X[-1, 11:13], X[-1, 14:16])
        P = r["plans"]
        eps.append(dict(thr=r["thr"], fell=bool(r["fell"]), lost=bool(r["lost"]), refused=bool(r["why"]), n=len(P),
                        outcome=r["outcome"], seconds=r["seconds"]))
        kicks = iter(r.get("kicks", []))
        taps = iter(r["taps"])
        for i, p in enumerate(P):
            b0 = np.asarray(p["ball"], float)
            b1 = np.asarray(P[i + 1]["ball"], float) if i + 1 < len(P) else end
            u = (target - b0) / max(np.linalg.norm(target - b0), 1e-6)
            dv = b1 - b0
            t1 = P[i + 1]["tick"] if i + 1 < len(P) else len(X)
            rec = dict(thr=float(r["thr"]), dist0=float(p["dist"]), act=int(p["act"]), robot_ball=float(p["robot_ball"]),
                       along=float(dv @ u), lateral=float(u[0] * dv[1] - u[1] * dv[0]), dur=(t1 - p["tick"]) / 50.0,
                       fell=bool(r["fell"] and i == len(P) - 1), last=i == len(P) - 1)
            if p["act"] == 2:
                k = next(kicks, None) or dict(outcome=r["outcome"])    # older runs: one kick, outcome in the row
                rec.update(strict=k["outcome"] == "kick", touched=k["outcome"] in ("kick", "touch"))
            else:
                t = next(taps, dict(touched=False))
                rec.update(touched=bool(t["touched"]), strict=False)
            out.append(rec)
    return out, eps


_BQ = {}


def trial_records(dirs):
    """Planner calls of tree/run.py runs (only decisions that logged the call's goal point)."""
    out, eps = [], []
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, "run_*.npz"))):
            z = np.load(f)
            dec, res = json.loads(str(z["decisions"])), json.loads(str(z["result"]))
            calls = [e for e in json.loads(str(z["events"])) if "-> planner" in e["msg"]]
            if not dec or len(calls) != len(dec):
                continue
            Q = z["qpos"]
            job = json.loads(str(z["job"]))
            bq = int(job.get("ball_qpos", -1))
            if bq < 0:                            # older runs: the ball's place in qpos of this world
                from g1multi.tree.run import build
                key = (job["keeper"], job["n_attackers"])
                if key not in _BQ:
                    _BQ[key] = build(0, job["keeper"], job["n_attackers"], None)[2].ball_qpos
                bq = _BQ[key]
            end = Q[-1, bq:bq + 2] if bq >= 0 else None
            eps.append(dict(thr=0.0, fell=bool(res.get("fell")), lost=False, refused=False, n=len(dec), outcome=res["result"],
                            seconds=res["seconds"]))
            for i, (dd, c) in enumerate(zip(dec, calls)):
                if "goal_xy" not in dd or c["msg"].endswith("refused"):
                    continue
                b0, g = np.array(dd["ball"]), np.array(dd["goal_xy"])
                if i + 1 < len(dec):
                    b1, t1 = np.array(dec[i + 1]["ball"]), dec[i + 1]["t"]
                elif end is not None and not res["result"].startswith(("GOAL", "SAVED", "MISS")):
                    b1, t1 = end, res["seconds"]
                else:
                    continue                      # the last call ended the run (goal / save / miss): its roll is cut
                u = (g - b0) / max(np.linalg.norm(g - b0), 1e-6)
                dv = b1 - b0
                lab = dd["action"]
                thr = float(lab.split("thr ")[1]) if "thr " in lab else 2.0
                kick = c["msg"].endswith("kick")
                out.append(dict(thr=thr, dist0=float(np.linalg.norm(g - b0)), act=2 if kick else 1, robot_ball=float("nan"),
                                along=float(dv @ u), lateral=float(u[0] * dv[1] - u[1] * dv[0]), dur=float(t1 - dd["t"]),
                                fell=bool(res.get("fell")) and i == len(dec) - 1, last=i == len(dec) - 1, touched=True,
                                strict=False, source="trial"))
    return out, eps


def table(R, E):
    R = {k: np.array([r[k] for r in R]) for k in R[0]}
    tap, kick = R["act"] == 1, R["act"] == 2
    q = lambda v: "%.2f [%.2f, %.2f]" % (np.median(v), *np.percentile(v, [10, 90])) if len(v) else "-"  # noqa: E731
    lines = [f"{len(E)} episodes, {len(R['act'])} planner calls ({tap.sum()} taps, {kick.sum()} kicks)",
             f"tap: along {q(R['along'][tap])} m, lateral {q(R['lateral'][tap])} m, touched {R['touched'][tap].mean():.0%}, "
             f"duration {q(R['dur'][tap])} s",
             f"kick: roll along {q(R['along'][kick])} m, lateral {q(R['lateral'][kick])} m, "
             f"angle {q(np.degrees(np.arctan2(R['lateral'][kick], np.maximum(R['along'][kick], 1e-3))))} deg, "
             f"strict {R['strict'][kick].mean():.0%}, touched {R['touched'][kick].mean():.0%}",
             f"falls {sum(e['fell'] for e in E)} / {len(E)} episodes = {R['fell'].sum() / len(R['act']):.3f} per call; "
             f"refused episodes {sum(e['refused'] for e in E)}; lost {sum(e['lost'] for e in E)}"]
    bins = [0, 1.5, 2.5, 3.5, 4.5, 99]
    for thr in (2.0, 3.0, 4.0):
        m = R["thr"] == thr
        cells = []
        for a, b in zip(bins[:-1], bins[1:]):
            s = m & (R["dist0"] >= a) & (R["dist0"] < b)
            cells.append(f"{a:g}-{b:g} m: {(R['act'][s] == 2).mean():.0%} of {s.sum()}" if s.sum() else f"{a:g}-{b:g} m: -")
        lines.append(f"P(kick | ball-target distance), thr {thr:g}: " + " | ".join(cells))
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="runs/tree/outcomes.json")
    ap.add_argument("--trials", nargs="*", default=["runs/tree/tree_box", "runs/tree/rule_box", "runs/tree/tree_box_v2",
                                                     "runs/tree/rule_box_v2"], help="three-player run folders to add")
    a = ap.parse_args()
    paths.setup()
    R, E = [], []
    for tag in FILES:
        r, e = records(tag)
        for x in r:
            x["source"] = "eval"
        R += r
        E += e
    lines = table(R, E)
    if a.trials:
        r, e = trial_records(a.trials)
        lines += ["--- three-player trial calls ---"] + table(r, e)[:3]
        R += r
        E += e
        lines += ["--- both (used by the model) ---"] + table(R, E)[:3]
    print("\n".join(lines))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(dict(source=[f"g1_4d_mlp/runs/ms_eval/{t}.json" for t in FILES], summary=lines, records=R), open(a.out, "w"))
    print("->", a.out)


if __name__ == "__main__":
    main()
