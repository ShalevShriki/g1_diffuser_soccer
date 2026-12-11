"""What is in the recorded kick data, from the point of view of the 4D planner + MLP.

Usage:
    python g1_4d/data_report.py [train.npz] [heldout.npz] --out data/data_report.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from g1_4d.state4d import (BALL_POS, BALL_VEL, DOF, FRAME_SKIP, CONTROL_HZ, PELVIS_XY, LFOOT_CONTACT,
                           RFOOT_CONTACT, episodes, first_contact_foot, wrap, yaw_of)

DEF_TRAIN = os.path.expanduser("~/g1_diffusion/data/g1soccer_kick_big.npz")
DEF_HELD = os.path.expanduser("~/g1_diffusion/data/g1soccer_kick_big_heldout.npz")


def capture_of(clip: str) -> str:
    """HF clip name -> original capture (drop the _segNN_augNN suffix)."""
    c = str(clip).rsplit("/", 1)[-1].removesuffix(".npz")
    return c.rsplit("_", 1)[0]       # kick_ball_22_214317_003 -> kick_ball_22_214317


def describe(npz, name):
    obs = npz["observations"]
    src = npz["ep_source"] if "ep_source" in npz else np.array(["?"] * len(npz["ep_length"]))
    clips = npz["ep_clip"] if "ep_clip" in npz else np.array([""] * len(src))
    splits = npz["ep_split"] if "ep_split" in npz else np.array(["-"] * len(src))
    rows = []
    for (s, e), so, cl, sp in zip(episodes(npz), src, clips, splits):
        x = obs[s:e]
        foot = first_contact_foot(x)
        hits = np.flatnonzero((x[:, [LFOOT_CONTACT, RFOOT_CONTACT]] > 0.5).any(1))
        k0 = int(hits[0]) if len(hits) else -1
        b0 = x[0, BALL_POS][:2]
        rel_dir = np.nan
        disp = np.nan
        if k0 >= 0:
            k1 = min(k0 + int(1.5 * CONTROL_HZ), len(x) - 1)
            d = x[k1, BALL_POS][:2] - x[k0, BALL_POS][:2]
            disp = float(np.linalg.norm(d))
            if disp > 0.05:
                rel_dir = float(np.degrees(wrap(np.arctan2(d[1], d[0]) - yaw_of(x[k0]))))
        rows.append(dict(
            source=str(so), split=str(sp), capture=capture_of(cl) if str(so) == "hf" else "",
            clip=str(cl), seconds=len(x) / CONTROL_HZ, foot=foot,
            contact_s=k0 / CONTROL_HZ if k0 >= 0 else np.nan,
            rolling=float(np.linalg.norm(x[0, BALL_VEL])) > 0.2,
            start_dist=float(np.linalg.norm(b0 - x[0, PELVIS_XY])),
            kick_disp_1p5s=disp, kick_dir_rel_heading_deg=rel_dir,
            dof_std=float(x[:, DOF].std(0).mean()),
        ))
    return name, rows


def summarize(rows, label):
    out = {"label": label, "episodes": len(rows)}
    if not rows:
        return out
    a = lambda k: np.array([r[k] for r in rows], dtype=float)
    out["hours"] = round(float(a("seconds").sum()) / 3600, 2)
    out["windows_10hz"] = int(sum(int(r["seconds"] * CONTROL_HZ) // FRAME_SKIP for r in rows))
    feet = Counter(r["foot"] for r in rows)
    out["kick_foot"] = {"left": feet.get(0, 0), "right": feet.get(1, 0), "none": feet.get(-1, 0)}
    out["ball_rolling_at_start_frac"] = round(float(a("rolling").mean()), 3)
    out["captures"] = len({r["capture"] for r in rows if r["capture"]})
    out["clips"] = len({r["clip"] for r in rows if r["clip"]})
    for k in ("seconds", "contact_s", "start_dist", "kick_disp_1p5s", "dof_std"):
        v = a(k)
        v = v[np.isfinite(v)]
        if len(v):
            out[k] = {"p10": round(float(np.percentile(v, 10)), 3), "median": round(float(np.median(v)), 3),
                      "p90": round(float(np.percentile(v, 90)), 3)}
    v = a("kick_dir_rel_heading_deg")
    v = v[np.isfinite(v)]
    if len(v):
        out["kick_dir_rel_heading"] = {"forward(|a|<30)": int((np.abs(v) < 30).sum()),
                                       "left(30..150)": int(((v >= 30) & (v < 150)).sum()),
                                       "right(-150..-30)": int(((v <= -30) & (v > -150)).sum()),
                                       "back": int((np.abs(v) >= 150).sum())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train", nargs="?", default=DEF_TRAIN)
    ap.add_argument("heldout", nargs="?", default=DEF_HELD)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    report = []
    for path, name in ((args.train, "train_file"), (args.heldout, "heldout_file")):
        if not os.path.exists(path):
            continue
        _, rows = describe(np.load(path), name)
        report.append(summarize(rows, f"{name}: all"))
        for so in sorted({r["source"] for r in rows}):
            for sp in sorted({r["split"] for r in rows if r["source"] == so}):
                sub = [r for r in rows if r["source"] == so and r["split"] == sp]
                report.append(summarize(sub, f"{name}: source={so} split={sp}"))
    txt = json.dumps(report, indent=1)
    print(txt)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            f.write(txt)


if __name__ == "__main__":
    main()
