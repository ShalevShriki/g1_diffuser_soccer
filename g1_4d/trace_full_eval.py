"""Trace single full_eval episodes: simulated pelvis/ball vs the planned ones.

python -m g1_4d.trace_full_eval --sim runs/full_eval/sim_ck80k_v2.json --arm 4d_plan_v2 --plans runs/full_eval/plans_4d_plan_ck80k_v2.npz --n 6
"""
import argparse, json, os, sys
import numpy as np
from g1_4d.full_eval import BASE, _oc_paths
from g1_4d.state4d import PLAN_HZ


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--plans", required=True)
    ap.add_argument("--problems", default="runs/full_eval/problems.npz")
    ap.add_argument("--outcome", default="miss")
    ap.add_argument("--n", type=int, default=5)
    a = ap.parse_args()
    _oc_paths()
    from record_kick_dataset import run_episode
    rows = json.load(open(a.sim))["rows"]
    pick = [int(r["key"][1][1:]) for r in rows
            if r["key"][0] == a.arm and r["outcome"] == a.outcome and not r["fallback"]][:a.n]
    P = np.load(a.problems)
    Z = np.load(a.plans, allow_pickle=True)
    for i in pick:
        plan = np.asarray(Z["plan"][i], np.float64)
        job = dict(BASE, ep_id=i, seed=int(P["seed"][i]), ball=P["ball"][i].astype(np.float64),
                   goal=P["goal_xy"][i].astype(np.float64), plan=plan, dfu_mode="direct", plan_hz=PLAN_HZ)
        r = run_episode(job)
        s = np.asarray(r["states"])          # 50 Hz 53D: robot = the REFERENCE, ball = real
        ps = np.asarray(r["pelvis_sim"])     # 50 Hz real pelvis
        c = np.flatnonzero(plan[:, 16:18].max(1) > 0.5)
        kp = int(c[0]) if len(c) else -1
        print(f"\n== problem {i}  outcome-touched={r['touched']} fell={r['fell']} sim_len={len(s)/50:.1f}s "
              f"plan_len={len(plan)/PLAN_HZ:.1f}s plan_contact_t={kp/PLAN_HZ:.1f}s info={r.get('dfu_info')}")
        print("   t[s] | plan pelvis   ref pelvis  REAL pelvis | plan ball     real ball | real pelvis-ball")
        for t in np.arange(0, min(len(plan) / PLAN_HZ, len(s) / 50), 1.0):
            k, j = int(t * PLAN_HZ), int(t * 50)
            pp, sp, pb, sb = plan[k, 0:2], s[j, 0:2], plan[k, 11:13], s[j, 11:13]
            rp = ps[j, 0:2]
            print(f"   {t:4.1f} | {pp[0]:5.2f},{pp[1]:5.2f}  {sp[0]:5.2f},{sp[1]:5.2f}  {rp[0]:5.2f},{rp[1]:5.2f} | "
                  f"{pb[0]:5.2f},{pb[1]:5.2f}  {sb[0]:5.2f},{sb[1]:5.2f} | {np.linalg.norm(rp-sb):.2f}")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
