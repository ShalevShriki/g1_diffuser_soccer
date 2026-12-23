"""Offline experiment: recorded 4D path -> MLP rollout -> 53D plan, compared with the recording.

No simulation. Answers "does the 4D path contain enough to rebuild the kick?" before the
simulator is involved. Per episode (10 Hz, offset 0):

    dof_rmse_deg         joint-angle error over the whole rollout
    heading_err_deg      |predicted - recorded heading|, mean and at the recorded contact
    contact_found        the rollout flags a foot-ball contact at all
    contact_dt_s         |predicted first contact - recorded first contact|
    foot_ok              the predicted first contact uses the recorded foot
    reach_m              at the recorded contact (+-1 step): min xy distance between the recorded
                         kicking foot's *predicted* ankle and the ball (recording itself: rec_reach_m)

    python g1_4d/eval_rollout.py runs/mlp_v1/mlp.npz --n 100 --out runs/mlp_v1/rollout.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from g1_4d.build_mlp_data import DEF_HELD, DEF_TRAIN, clip_group, split_of  # noqa: E402
from g1_4d.expander import Expander  # noqa: E402
from g1_4d.state4d import (BALL_POS, DOF, FRAME_SKIP, IDX_4D, LANKLE, LFOOT_CONTACT, PELVIS_Z, PLAN_HZ,  # noqa: E402
                           RANKLE, RFOOT_CONTACT, episodes, first_contact_foot, wrap, yaw_of)


def first_hit(x):
    c = x[:, [LFOOT_CONTACT, RFOOT_CONTACT]] > 0.5
    h = np.flatnonzero(c.any(1))
    return (int(h[0]), first_contact_foot(x)) if len(h) else (-1, -1)


def reach(x_ankles_src, x_ball_src, k0, foot):
    if k0 < 0 or foot < 0:
        return np.nan
    sl = slice(max(0, k0 - 1), k0 + 2)
    ank = x_ankles_src[sl, LANKLE if foot == 0 else RANKLE][:, :2]
    return float(np.linalg.norm(ank - x_ball_src[sl, BALL_POS][:, :2], axis=1).min())


def eval_episode(exp, x, use_foot):
    k0, foot = first_hit(x)
    pred, probs = exp.expand(x[:, list(exp.cfg_plan_cols)], x[0], foot=foot if use_foot else -1, return_probs=True)
    pk, pfoot = first_hit(pred)
    herr = np.degrees(np.abs(wrap(yaw_of(pred) - yaw_of(x))))
    return dict(
        steps=len(x),
        dof_rmse_deg=float(np.degrees(np.sqrt(((pred[:, DOF] - x[:, DOF]) ** 2).mean()))),
        pelvis_z_err=float(np.abs(pred[:, PELVIS_Z] - x[:, PELVIS_Z]).mean()),
        heading_err_deg=float(herr.mean()),
        heading_err_at_contact_deg=float(herr[k0]) if k0 >= 0 else np.nan,
        contact_found=pk >= 0,
        contact_dt_s=abs(pk - k0) / PLAN_HZ if (pk >= 0 and k0 >= 0) else np.nan,
        foot_ok=(pfoot == foot) if pk >= 0 else False,
        reach_m=reach(pred, x, k0, foot),
        rec_reach_m=reach(x, x, k0, foot),
        max_contact_prob_near=float(probs[max(0, k0 - 3):k0 + 4].max()) if k0 >= 0 else np.nan,
    )


def agg(rows):
    if not rows:
        return {}
    a = lambda k: np.array([r[k] for r in rows], dtype=float)
    out = dict(n=len(rows))
    for k in ("dof_rmse_deg", "pelvis_z_err", "heading_err_deg", "heading_err_at_contact_deg", "contact_dt_s",
              "reach_m", "rec_reach_m"):
        v = a(k)
        v = v[np.isfinite(v)]
        out[k + "_median"] = round(float(np.median(v)), 4) if len(v) else None
    ex = a("reach_m") - a("rec_reach_m")
    ex = ex[np.isfinite(ex)]
    out["reach_excess_m_median"] = round(float(np.median(ex)), 4) if len(ex) else None
    out["contact_found_frac"] = round(float(a("contact_found").mean()), 3)
    out["foot_ok_frac"] = round(float(a("foot_ok").mean()), 3)
    r = a("reach_m")
    out["reach_lt_0.15_frac"] = round(float(np.mean(r[np.isfinite(r)] < 0.15)), 3)
    out["reach_lt_0.22_frac"] = round(float(np.mean(r[np.isfinite(r)] < 0.22)), 3)
    # plausible = contact flagged within 0.3 s of the recording, right foot, and the kicking ankle
    # no more than 0.08 m farther from the ball than in the recording (or within 0.15 m)
    rr = a("rec_reach_m")
    near = (r < 0.15) | (r - rr < 0.08)
    ok = a("contact_found").astype(bool) & (a("contact_dt_s") <= 0.3) & a("foot_ok").astype(bool) & near
    out["plausible_kick_frac"] = round(float(ok.mean()), 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mlp")
    ap.add_argument("--n", type=int, default=100, help="episodes per group")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    exp = Expander(args.mlp)
    use_foot = bool(exp.cfg.use_foot)
    rng = np.random.default_rng(args.seed)
    groups = {"cfgen_val": [], "hf_val": [], "hf_test": []}
    d = np.load(DEF_TRAIN)
    obs_tr = d["observations"]          # npz access decompresses: read each array once
    src_, spl_, clip_ = d["ep_source"], d["ep_split"], d["ep_clip"]
    for ep, (s, e) in enumerate(episodes(d)):
        so = str(src_[ep])
        sp = split_of(so, str(spl_[ep]), clip_group(so, str(clip_[ep]), ep), 0.1)
        if sp == "val":
            groups["cfgen_val" if so == "cfgen" else "hf_val"].append((obs_tr, s, e))
    h = np.load(DEF_HELD)
    obs_h = h["observations"]
    groups["hf_test"] = [(obs_h, s, e) for s, e in episodes(h)]
    report = {}
    for g, items in groups.items():
        pick = rng.permutation(len(items))[: args.n]
        rows = []
        for i in pick:
            src, s, e = items[i]
            x = src[s:e][::FRAME_SKIP]
            rows.append(eval_episode(exp, x, use_foot))
        report[g] = agg(rows)
        print(g, json.dumps(report[g]), flush=True)
    if args.out:
        json.dump(report, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
