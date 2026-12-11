"""Is the reference MLP really learning? Compare it with trivial baselines on held-out samples.

Baselines (same inputs, no learning):
  mean       always predict the training average
  copy       next pose = current pose (pelvis z, roll/pitch, joints, contacts), no turning
  extrap     current pose + k * (current - previous): constant joint velocity
  untrained  the same network with random initial weights (+ the same normalisation)
Then the trained model (mlp.npz). Errors per predicted step k = 1 (0.1 s ahead) and k = 5 (0.5 s ahead).

    python g1_4d/debug_mlp.py --data data/mlp_gen_right --mlp runs/mlp_gen_right/mlp.npz --split val --n 200000
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from g1_4d.mlp_model import NumpyMLP  # noqa: E402
from g1_4d.state4d import PROPRIO_DIM, R_CONTACT, R_DOF, R_DYAW, R_PZ, R_RP, REST_DIM  # noqa: E402

# proprio block layout: 0 pelvis z, 1-2 roll/pitch, 3-31 joints, 32-33 contact flags
P_PZ, P_RP, P_DOF, P_CON = 0, slice(1, 3), slice(3, 32), slice(32, 34)


def metrics(pred, Y, k_out):
    P, T = pred.reshape(len(pred), k_out, REST_DIM), Y.reshape(len(Y), k_out, REST_DIM)
    out = {}
    for k in (1, k_out):
        p, t = P[:, k - 1], T[:, k - 1]
        dof = np.degrees(np.sqrt(((p[:, R_DOF] - t[:, R_DOF]) ** 2).mean()))
        yaw = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(p[:, R_DYAW.start + 1], p[:, R_DYAW.start])
                                                       - np.arctan2(t[:, R_DYAW.start + 1], t[:, R_DYAW.start])))))).mean()
        pc, tc = p[:, R_CONTACT] > 0.5, t[:, R_CONTACT] > 0.5
        tp, fp, fn = (pc & tc).sum(), (pc & ~tc).sum(), (~pc & tc).sum()
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        out[f"k{k}"] = dict(joint_rmse_deg=round(float(dof), 2), turn_err_deg=round(float(yaw), 2),
                            pelvis_z_err_cm=round(float(np.abs(p[:, R_PZ] - t[:, R_PZ]).mean() * 100), 2),
                            contact_f1=round(float(f1), 3))
    return out


def baseline_copy(X, k_out, extrap=False):
    cur, prev = X[:, :PROPRIO_DIM], X[:, PROPRIO_DIM:2 * PROPRIO_DIM]
    out = np.zeros((len(X), k_out, REST_DIM), np.float32)
    for k in range(k_out):
        s = cur + (k + 1) * (cur - prev) if extrap else cur
        out[:, k, R_PZ] = s[:, P_PZ]
        out[:, k, R_DYAW.start] = 1.0
        out[:, k, R_RP] = s[:, P_RP]
        out[:, k, R_DOF] = s[:, P_DOF]
        out[:, k, R_CONTACT] = cur[:, P_CON]
    return out.reshape(len(X), -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--mlp", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=200000)
    args = ap.parse_args()
    k_out = int(json.load(open(os.path.join(args.data, "feat_cfg.json")))["feat"]["k_out"])
    X = np.load(os.path.join(args.data, f"X_{args.split}.npy"), mmap_mode="r")
    Y = np.load(os.path.join(args.data, f"Y_{args.split}.npy"), mmap_mode="r")
    idx = np.sort(np.random.default_rng(0).choice(len(X), min(args.n, len(X)), replace=False))
    X, Y = np.asarray(X[idx]), np.asarray(Y[idx])
    net = NumpyMLP(args.mlp)
    rows = {}
    # contact columns in y_mean are 0 (logits); the mean baseline predicts "no contact"
    rows["mean (no learning)"] = metrics(np.tile(net.y_mean, (len(X), 1)), Y, k_out)
    rows["copy current pose"] = metrics(baseline_copy(X, k_out), Y, k_out)
    rows["constant joint speed"] = metrics(baseline_copy(X, k_out, extrap=True), Y, k_out)
    try:
        import torch
        from g1_4d.mlp_model import RefMLP
        torch.manual_seed(0)
        n_lin = sum(1 for k in np.load(args.mlp).files if k.endswith("_W"))
        hidden = np.load(args.mlp)["L0_W"].shape[1]
        m = RefMLP(X.shape[1], Y.shape[1], hidden=hidden, layers=n_lin - 1).eval()
        for k in ("x_mean", "x_std", "y_mean", "y_std"):
            getattr(m, k).copy_(torch.from_numpy(getattr(net, k)))
        with torch.no_grad():
            pr = m.denorm(m(torch.from_numpy(X))).numpy()
        kc = np.concatenate([np.arange(k * REST_DIM + 34, (k + 1) * REST_DIM) for k in range(k_out)])
        pr[:, kc] = 1 / (1 + np.exp(-pr[:, kc]))
        rows["untrained network"] = metrics(pr, Y, k_out)
    except ImportError:
        pass
    p = net(X)
    kc = np.concatenate([np.arange(k * REST_DIM + 34, (k + 1) * REST_DIM) for k in range(k_out)])
    p[:, kc] = 1 / (1 + np.exp(-p[:, kc]))                       # logits -> probabilities
    rows["TRAINED MLP"] = metrics(p, Y, k_out)
    print(f"{args.split}: {len(X)} samples  |  k1 = 0.1 s ahead, k{k_out} = {k_out / 10:.1f} s ahead")
    print(f"{'':24s} {'joints k1':>10s} {'joints k5':>10s} {'turn k1':>8s} {'turn k5':>8s} {'z k5 cm':>8s} {'contact F1 k1':>14s}")
    for name, r in rows.items():
        a, b = r["k1"], r[f"k{k_out}"]
        print(f"{name:24s} {a['joint_rmse_deg']:9.2f}° {b['joint_rmse_deg']:9.2f}° {a['turn_err_deg']:7.2f}° "
              f"{b['turn_err_deg']:7.2f}° {b['pelvis_z_err_cm']:8.2f} {a['contact_f1']:14.3f}")
    json.dump(rows, open(os.path.join(os.path.dirname(args.mlp), f"debug_baselines_{args.split}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
