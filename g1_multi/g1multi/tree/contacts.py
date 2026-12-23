"""Did the players touch each other? Replays the saved poses of three-player runs (25 frames/s, nothing simulated again)
and counts, per run, the frames with a MuJoCo contact between attacker 1 and attacker 2, and between a robot and the keeper.

    python -m g1multi.tree.contacts runs/tree/tree_box_v4 runs/tree/rule_box_v4
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from g1multi import paths


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+")
    a = ap.parse_args()
    paths.setup()
    import mujoco
    from g1multi.tree.run import build
    for d in a.dirs:
        rows = []
        for f in sorted(glob.glob(os.path.join(d, "run_*.npz"))):
            z = np.load(f)
            job = json.loads(str(z["job"]))
            L, specs, w, model, k = build(int(z["seed"]), job["keeper"], job["n_attackers"], None,
                                          job.get("goal_width", 0.9), job.get("goal_height", 0.75))
            m, dd = w.m, w.d
            root = {m.body(s.prefix + "pelvis").id: i for i, s in enumerate(specs)}
            kg = m.geom("keeper_geom").id if job["keeper"] == "box" else -1
            kid = int(m.body_mocapid[m.body("keeper").id]) if kg >= 0 else None
            n_aa = n_ak = 0
            first = None
            for i, q in enumerate(z["qpos"].astype(np.float64)):
                dd.qpos[:] = q
                if kid is not None:
                    dd.mocap_pos[kid][:2] = z["keeper_xy"][i]
                mujoco.mj_forward(m, dd)
                aa = ak = False
                for c in dd.contact[:dd.ncon]:
                    r1, r2 = (root.get(int(m.body_rootid[m.geom_bodyid[g]])) for g in (c.geom1, c.geom2))
                    if r1 is not None and r2 is not None and r1 != r2:
                        aa = True
                    if kg in (c.geom1, c.geom2) and (r1 is not None or r2 is not None):
                        ak = True
                n_aa += aa
                n_ak += ak
                if aa and first is None:
                    first = round(i / 25, 2)
            res = json.loads(str(z["result"]))
            rows.append(dict(seed=int(z["seed"]), robots_touch_s=round(n_aa / 25, 2), first_touch_s=first,
                             robot_keeper_s=round(n_ak / 25, 2), result=res["result"], fell=res.get("fell")))
        touch = [r for r in rows if r["robots_touch_s"] > 0]
        keep = [r for r in rows if r["robot_keeper_s"] > 0]
        print(f"{d}: {len(rows)} runs | robots touched each other in {len(touch)} "
              f"(total {sum(r['robots_touch_s'] for r in rows):.1f} s; of them a fall: {sum(bool(r['fell']) for r in touch)}) | "
              f"a robot touched the keeper in {len(keep)}")
        for r in touch + [r for r in keep if r not in touch]:
            print("   ", r)
        json.dump(rows, open(os.path.join(d, "contacts.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
