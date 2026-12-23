"""Compare reference MLPs in the simulator on the same problems, scored by REAL kicks (kick_outcome.py).

Problems (all canonical right-foot, the robot starts at (0, 0) facing +x):
  cfgen : new random CFgen walk-up kicks (ball lying still), like sim_eval.py
  human : held-out human still-ball kicks (gen shards, HF test-split clips only, outcome kick),
          mirrored to the right foot if needed (mirror53.py), cropped around the kick and moved to the robot

Arms per problem:
  B         the recorded 53D episode itself as the plan (what a perfect planner could get)
  <model>   only its 4D path (pelvis xy, ball xy) + start state -> MLP -> 53D plan
A plan the decoder rejects falls back to CFgen; that is counted as "fallback", never as a kick.

    python g1_4d/sim_compare.py --models both=runs/mlp_gen_both/mlp.npz right=runs/mlp_gen_right/mlp.npz \
        --n-cfgen 64 --n-human 96 --workers 30 --out runs/compare_foot/sim_compare.json
"""
from __future__ import annotations

import argparse
import glob
import json
import multiprocessing as mp
import os
import sys
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OC = os.path.join(ROOT, "OmniContact_sim2sim")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(OC, "deploy_omnicontact"))
sys.path.insert(0, OC)
os.environ.setdefault("OMNICONTACT_ORT_THREADS", "1")
GEN = os.path.expanduser("~/g1_diffusion/data/gen/gen_*.npz")
HUMAN_VARIANTS = ("hf_still", "hf_still_mirror", "hf_speed")


def _run(job):
    from record_kick_dataset import _safe_run
    r = _safe_run(job)
    if "error" in r:
        return dict(key=job["key"], error=r["error"])
    from g1_4d.kick_outcome import outcome
    oc = outcome(r["states"], r["touched"], r["first_contact_tick"])
    disp = r["ball_end"][:2] - r["ball_start"][:2]
    g = np.asarray(job["goal"], np.float64)[:2] - r["ball_start"][:2]
    herr = None
    if oc["outcome"] == "kick":
        a = np.arctan2(disp[1], disp[0]) - np.arctan2(g[1], g[0])
        herr = float(np.degrees((a + np.pi) % (2 * np.pi) - np.pi))
    return dict(key=job["key"], outcome=oc["outcome"], kick_speed=float(oc["kick_speed"]),
                kick_foot=int(oc.get("kick_foot", -1)), heading_err=herr, fell=bool(r["fell"]),
                touched=bool(r["touched"]), fallback=int(r.get("dfu_fallbacks", 0)) > 0,
                reason=str(dict(r.get("dfu_info", {}) or {}).get("reason", "")))


def human_problems(n, seed):
    from g1_4d.build_mlp_data import clip_split
    from g1_4d.mirror53 import canon_right, move53
    cands = []
    for p in sorted(glob.glob(GEN)):
        z = np.load(p)
        ok = (np.isin(z["ep_variant"], HUMAN_VARIANTS) & (z["ep_outcome"] == "kick") & ~z["ep_fell"].astype(bool))
        for i in np.flatnonzero(ok):
            if clip_split(str(z["ep_clip"][i])) == "test":
                cands.append((p, int(i)))
    rng = np.random.default_rng(seed)
    pick = [cands[j] for j in sorted(rng.permutation(len(cands))[:n])]
    probs, cache = [], {}
    for p, i in pick:
        if p not in cache:
            z = np.load(p)
            L = z["ep_length"]
            cache[p] = (z, np.concatenate([[0], np.cumsum(L)[:-1]]))
        z, st = cache[p]
        L = int(z["ep_length"][i])
        x = z["observations"][st[i]:st[i] + L].astype(np.float64)
        kt, ft = int(z["ep_kick_tick"][i]), int(z["ep_first_contact_tick"][i])
        s0 = max(0, min(kt - 250, ft - 100))
        s1 = min(L, kt + 150)
        x = canon_right(x[s0:s1], int(z["ep_kick_foot"][i]))
        yaw0 = float(np.arctan2(x[0, 4], x[0, 3]))
        c, s = np.cos(-yaw0), np.sin(-yaw0)
        t = -np.array([[c, -s], [s, c]]) @ x[0, :2]
        x = move53(x, t, -yaw0)
        after = min(kt - s0 + 25, len(x) - 1)
        d = x[after, 11:13] - x[0, 11:13]
        goal = x[0, 11:13] + 3.0 * d / max(np.linalg.norm(d), 1e-6)
        probs.append(dict(name=f"human:{os.path.basename(p)}:{i}", clip=str(z["ep_clip"][i]),
                          variant=str(z["ep_variant"][i]), x50=x.astype(np.float32), ball=x[0, 11:13], goal=goal))
    return probs, len(cands)


def summarize(rows):
    rs = [r for r in rows if "error" not in r]
    c = Counter(r["outcome"] for r in rs)
    kicks = [r for r in rs if r["outcome"] == "kick" and not r["fallback"]]
    herr = [abs(r["heading_err"]) for r in kicks if r["heading_err"] is not None]
    return dict(n=len(rs), errors=len(rows) - len(rs), kick=len(kicks),
                kick_rate=round(len(kicks) / max(len(rs), 1), 3),
                kick_within_30deg=int(sum(h <= 30 for h in herr)),
                touch=c["touch"], miss=c["miss"], fell=int(sum(r["fell"] for r in rs)),
                fallback=int(sum(r["fallback"] for r in rs)),
                median_kick_speed=round(float(np.median([r["kick_speed"] for r in kicks])), 2) if kicks else None,
                median_abs_heading_err=round(float(np.median(herr)), 1) if herr else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="name=path/to/mlp.npz[@plan]")
    ap.add_argument("--n-cfgen", type=int, default=64)
    ap.add_argument("--n-human", type=int, default=96)
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--seed", type=int, default=911)
    ap.add_argument("--rolling-friction", type=float, default=0.0175)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    from g1_4d.expander import Expander
    from g1_4d.state4d import FRAME_SKIP, IDX_4D, PLAN_HZ
    models = dict(m.split("=", 1) for m in args.models)
    base = dict(task="kickball", randomize_kick=True, max_seconds=25.0, xml_path=None, policy=None,
                state_format="full", rolling_friction=args.rolling_friction)
    ctx = mp.get_context("spawn")

    # problems
    probs = []
    if args.n_cfgen:
        jobs_a = [dict(base, ep_id=i, seed=args.seed * 100003 + i, key=("A", f"cfgen:{i}"), goal=None)
                  for i in range(args.n_cfgen)]
        from record_kick_dataset import _safe_run
        with ctx.Pool(args.workers) as pool:
            res_a = pool.map(_safe_run, [{k: v for k, v in j.items() if k not in ("key", "goal")} for j in jobs_a])
        for j, r in zip(jobs_a, res_a):
            if "error" in r:
                continue
            probs.append(dict(name=f"cfgen:{r['ep_id']}", clip="", variant="cfgen", x50=r["states"],
                              ball=r["ball_xy"], goal=r["goal"][:2], seed=r["seed"], ep_id=r["ep_id"]))
    n_cands = 0
    if args.n_human:
        hp, n_cands = human_problems(args.n_human, args.seed)
        probs += hp
    print(f"[compare] {len(probs)} problems ({args.n_cfgen} cfgen asked, {n_cands} held-out human kicks available)",
          flush=True)

    # plans
    # name=path.npz@plan -> touch time from the planned ball (Expander contact_mode="plan")
    exps = {name: Expander(path.split("@")[0], contact_mode=path.split("@")[1] if "@" in path else "mlp")
            for name, path in models.items()}
    jobs = []
    for k, pr in enumerate(probs):
        full = np.asarray(pr["x50"], np.float32)[::FRAME_SKIP]
        common = dict(base, ep_id=pr.get("ep_id", 10000 + k), seed=pr.get("seed", args.seed * 7 + k),
                      ball=np.asarray(pr["ball"], np.float64), goal=np.asarray(pr["goal"], np.float64),
                      dfu_mode="direct", plan_hz=PLAN_HZ)
        common["max_seconds"] = max(25.0, len(pr["x50"]) / 50.0 + 5.0)
        jobs.append(dict(common, plan=full, key=("B", pr["name"])))
        for name, ex in exps.items():
            plan = ex.expand(full[:, list(ex.cfg_plan_cols)], full[0], foot=1 if ex.cfg.use_foot else -1)
            jobs.append(dict(common, plan=plan, key=(name, pr["name"])))
    print(f"[compare] {len(jobs)} simulator runs", flush=True)
    with ctx.Pool(args.workers) as pool:
        res = pool.map(_run, jobs, chunksize=1)

    arms = ["B"] + list(models)
    groups = {"cfgen": lambda n: n.startswith("cfgen"), "human": lambda n: n.startswith("human"), "all": lambda n: True}
    table = {g: {a: summarize([r for r in res if r["key"][0] == a and f(r["key"][1])]) for a in arms}
             for g, f in groups.items()}
    for g in groups:
        for a in arms:
            print(f"[compare] {g:6s} {a:12s} {json.dumps(table[g][a])}", flush=True)
    json.dump(dict(args=vars(args), table=table, n_human_candidates=n_cands,
                   problems=[dict(name=p["name"], clip=p["clip"], variant=p["variant"]) for p in probs],
                   rows=[dict(r, key=list(r["key"])) for r in res]), open(args.out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
