"""Why does the MLP make no kick swing on diffusion plans? Offline expander tests.

Swing = max kicking-ankle speed (m/s) in the 1.5 s before the plan's kick step (expander.kick_step).
  A  recorded human plan (5 s before the kick .. 3 s after), as in sim_compare
  B  A with 6 s of standing still put in front (long rollout like the diffusion plans)
  C  A with the ball after the kick slowed to 30 % (diffusion plans move the ball ~0.7 m/s)
  D  diffusion plans (pinned 4D)
  E  D with the ball after the kick sped up x3
"""
import sys
import numpy as np
from g1_4d.expander import Expander, kick_step
from g1_4d.state4d import IDX_4D, FRAME_SKIP

MLP = sys.argv[1] if len(sys.argv) > 1 else "runs/mlp_gen_right/mlp.npz"
E = Expander(MLP, contact_mode="plan")


def swing(out, plan4d):
    k = kick_step(plan4d[:, 2:4], plan4d[:, 0:2])
    if k < 0:
        return np.nan, k
    sp = 0.0
    for ank in (slice(5, 7), slice(8, 10)):
        a = out[max(0, k - 15):k + 3, ank]
        sp = max(sp, np.linalg.norm(np.diff(a, axis=0), axis=1).max() * 10)
    return sp, k


def scale_after(z, factor):
    z = z.copy()
    k = kick_step(z[:, 2:4], z[:, 0:2])
    if k >= 0:
        z[k:, 2:4] = z[k, 2:4] + factor * (z[k:, 2:4] - z[k, 2:4])
    return z


def main():
    sys.path.insert(0, ".")
    from g1_4d.sim_compare import human_problems
    probs, _ = human_problems(40, 1)
    res = {k: [] for k in "ABCDE"}
    rec = []
    for p in probs:
        x10 = p["x50"][::FRAME_SKIP].astype(np.float32)
        z = x10[:, list(IDX_4D)]
        rec.append(swing(x10, z)[0])                          # the recorded (human) reference itself
        res["A"].append(swing(E.expand(z, x10[0]), z)[0])
        zb = np.concatenate([np.repeat(z[:1], 60, 0), z])
        res["B"].append(swing(E.expand(zb, x10[0]), zb)[0])
        zc = scale_after(z, 0.3)
        res["C"].append(swing(E.expand(zc, x10[0]), zc)[0])
    P = np.load("runs/full_eval/problems.npz")
    Z = np.load("runs/full_eval/plans_4d_plan_ck120k_pin.npz", allow_pickle=True)
    for i in range(40):
        z = np.asarray(Z["plan4d"][i], np.float32)
        s = P["start"][i]
        res["D"].append(swing(E.expand(z, s), z)[0])
        ze = scale_after(z, 3.0)
        res["E"].append(swing(E.expand(ze, s), ze)[0])
    print(f"MLP {MLP}")
    print(f"  recorded human reference   swing median {np.nanmedian(rec):.2f} m/s")
    for k, doc in zip("ABCDE", ["human plan", "human + 6 s standing in front", "human, slow ball after kick",
                                 "diffusion plan (pinned)", "diffusion, ball x3 after kick"]):
        v = np.array(res[k])
        print(f"  {k} {doc:32s} swing median {np.nanmedian(v):.2f}  p25/p75 {np.nanpercentile(v, 25):.2f}/"
              f"{np.nanpercentile(v, 75):.2f}  >1 m/s {np.mean(v > 1):.2f}  no kick step {np.isnan(v).sum()}")


if __name__ == "__main__":
    main()
