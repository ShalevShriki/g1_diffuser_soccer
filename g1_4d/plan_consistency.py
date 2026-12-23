"""Count picked plans whose still ball leaves before the robot reaches it (no simulator).

    python g1_4d/plan_consistency.py runs/full_eval/plans_a.npz runs/full_eval/plans_b.npz

early   the planned ball has moved > 5 cm before step 20 (2 s)
bad     at the first ball motion the ball jumps > 0.35 m, or the planned pelvis is > 0.5 m from it
drift   the 53D plan's ball is > 0.25 m from its start before the first foot contact (decoder rejects these)
"""
import sys

import numpy as np

P = np.load("runs/full_eval/problems.npz")
for f in sys.argv[1:]:
    d = np.load(f, allow_pickle=True)
    early = bad = drift = 0
    for i in range(len(P["seed"])):
        z, p, b0 = np.asarray(d["plan4d"][i], float), np.asarray(d["plan"][i], float), P["start"][i][11:13]
        mv = np.linalg.norm(z[:, 2:4] - b0, axis=1)
        r = np.flatnonzero(mv > 0.05)
        if len(r):
            early += r[0] < 20
            bad += mv[r[0]] > 0.35 or np.linalg.norm(z[r[0], :2] - b0) > 0.5
        c = np.flatnonzero(p[:, 16:18].max(1) > 0.5)
        if len(c) and c[0] > 0:
            drift += np.linalg.norm(p[:c[0], 11:13] - b0, axis=1).max() > 0.25
    print(f"{f.split('/')[-1]:32s} early {early:3d} | bad {bad:3d} | drift {drift:3d}  / {len(P['seed'])}")
