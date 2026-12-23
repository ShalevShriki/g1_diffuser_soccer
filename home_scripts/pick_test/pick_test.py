"""Does the direction score of the walk + kick planner matter? The same 32 candidates per problem, three ways to choose:
old   ball direction at min(kick + 15, LAST row); the last row is the end state we imposed
fix   ball direction at min(kick + 15, the row BEFORE it)
none  only the penalties (no contact, foot too far, ball moves early, inconsistent); the first candidate without one
"""
import json, os, sys
import numpy as np
ROOT = os.environ["G1_4D_ROOT"]; W = sys.argv[1]
sys.path[:0] = [ROOT, os.path.join(ROOT, "comp_diffuser_release"), os.path.join(ROOT, "comp_diffuser_release/diffuser/g1_soccer")]
import torch
from g1_4d.planner4d_server import Planner4D
import diffuser.utils.config as _cfg
_call = _cfg.Config.__call__
def _no_write(self, *x, **k):                       # the loader rewrites model_config.txt in the run folder; the project folder is over its quota
    vars(self).pop("savepath", None); return _call(self, *x, **k)
_cfg.Config.__call__ = _no_write
M = json.loads(str(np.load(f"{ROOT}/runs/full_eval/plans_80k_6d_joined_hw05.npz", allow_pickle=True)["meta"]))
torch.manual_seed(0); np.random.seed(0)
pl = Planner4D(M["run_dir"], M["mlp"], epoch=M["epoch"], n_samples=M["n_samples"], weights=M["weights"], contact_mode=M["contact_mode"],
               pin_ball=M["pin_ball"], pin_reach=M["pin_reach"], pick_consistent=M["pick_consistent"])
P = np.load(f"{ROOT}/runs/full_eval/problems.npz"); box = {}; orig = Planner4D.pick
def pick(trajs, start, goal):
    box["c"] = np.asarray(trajs, np.float32); return orig(trajs, start, goal)
pl.pick = pick
def ang(t, g, last):
    h = np.flatnonzero((t[:, 16:18] > .5).any(1))
    if not len(h): return 180.0
    d = t[min(h[0] + 15, last), 11:13] - t[h[0], 11:13]
    if np.linalg.norm(d) <= .05: return 180.0
    return float(np.degrees(abs(np.angle(np.exp(1j * (np.arctan2(d[1], d[0]) - np.arctan2(g[1], g[0])))))))
out = {k: ([], []) for k in ("old", "fix", "none")}; st = []
for i in range(len(P["seed"])):
    _, info = pl.plan(P["start"][i], P["goal"][i]); c, c4 = box["c"], info["cands4"]; g = P["goal"][i][:2] - P["start"][i][11:13]
    a0, a1 = (np.array([ang(t, g, len(t) - j) for t in c]) for j in (1, 2)); pen = np.round(info["scores"] - a0)
    assert (np.abs(info["scores"] - a0 - pen) < .01).all(), (i, info["scores"] - a0)
    sel = dict(old=int(np.argmin(pen + a0)), fix=int(np.argmin(pen + a1)), none=int(np.argmin(pen))); ok = pen < 1
    assert sel["old"] == info["picked"]
    for k, j in sel.items(): out[k][0].append(c[j]); out[k][1].append(c4[j])
    st.append(dict(sel, ok=int(ok.sum()), a0=a0.tolist(), a1=a1.tolist(), pen=pen.tolist()))
    print(i, sel, "clean", int(ok.sum()), flush=True)
for k, (a, b) in out.items():
    A, B = np.empty(len(a), object), np.empty(len(a), object); A[:], B[:] = a, b
    np.savez(f"{W}/plans_{k}.npz", seed=P["seed"], plan=A, plan4d=B, error=np.array([""] * len(a)), plan_time=np.zeros(len(a)), meta=np.array(json.dumps(dict(M, pick=k))))
json.dump(st, open(f"{W}/pick_stats.json", "w")); print("done")
