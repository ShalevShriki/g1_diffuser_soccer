"""Train the reference MLP (4D plan window + robot proprio -> next K steps of the 53D "rest").

    python g1_4d/train_mlp.py --data data/mlp_v1 --out runs/mlp_v1 [--steps 60000]

Writes <out>/best.pt, <out>/mlp.npz (numpy inference), <out>/log.jsonl, <out>/summary.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from g1_4d.mlp_model import RefMLP, cont_cols, contact_cols, export_npz  # noqa: E402
from g1_4d.state4d import PROPRIO_DIM, R_DOF, R_DYAW, REST_DIM  # noqa: E402


def load_split(d, split, device):
    X = torch.from_numpy(np.load(os.path.join(d, f"X_{split}.npy"), mmap_mode="r")[:]).to(device)
    Y = torch.from_numpy(np.load(os.path.join(d, f"Y_{split}.npy"), mmap_mode="r")[:]).to(device)
    meta = dict(np.load(os.path.join(d, f"meta_{split}.npz")))
    return X, Y, meta


def proprio_noise_std(device, scale):
    """Std of the input noise on one proprio block (34): pelvis z, roll, pitch, 29 joints, 2 contacts."""
    s = torch.tensor([0.01, 0.02, 0.02] + [0.03] * 29 + [0.0, 0.0], device=device)
    return s * scale


@torch.no_grad()
def evaluate(model, X, Y, k_out, cc, kc, bs=65536):
    model.eval()
    tot, n = 0.0, 0
    dof_se = torch.zeros((), device=X.device)
    dofk_se = torch.zeros((), device=X.device)
    yaw_err = torch.zeros((), device=X.device)
    tp = fp = fn = 0
    for i in range(0, len(X), bs):
        x, y = X[i:i + bs], Y[i:i + bs]
        p = model(x)
        yn = (y - model.y_mean) / model.y_std
        tot += F.mse_loss(p[:, cc], yn[:, cc], reduction="sum").item() / len(cc)
        n += len(x)
        pr = model.denorm(p)
        s0 = slice(R_DOF.start, R_DOF.stop)                       # first predicted step
        dof_se += ((pr[:, s0] - y[:, s0]) ** 2).mean(1).sum()
        sk = slice((k_out - 1) * REST_DIM + R_DOF.start, (k_out - 1) * REST_DIM + R_DOF.stop)   # last step
        dofk_se += ((pr[:, sk] - y[:, sk]) ** 2).mean(1).sum()
        a_p = torch.atan2(pr[:, R_DYAW.start + 1], pr[:, R_DYAW.start])
        a_t = torch.atan2(y[:, R_DYAW.start + 1], y[:, R_DYAW.start])
        yaw_err += torch.abs(torch.remainder(a_p - a_t + math.pi, 2 * math.pi) - math.pi).sum()
        pc = p[:, kc[:2]] > 0
        tc = y[:, kc[:2]] > 0.5
        tp += (pc & tc).sum().item()
        fp += (pc & ~tc).sum().item()
        fn += (~pc & tc).sum().item()
    model.train()
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    return dict(mse_n=tot / max(1, n), dof_rmse_deg=math.degrees(math.sqrt(dof_se.item() / max(1, n))),
                dof_last_rmse_deg=math.degrees(math.sqrt(dofk_se.item() / max(1, n))),   # k_out steps ahead
                dyaw_mae_deg=math.degrees(yaw_err.item() / max(1, n)),
                contact_prec=round(prec, 4), contact_rec=round(rec, 4),
                contact_f1=round(2 * prec * rec / max(1e-9, prec + rec), 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--noise", type=float, default=1.0, help="scale of proprio input noise (0 = off)")
    ap.add_argument("--win-ball-shift", type=float, default=0.0,
                    help="augment: std (m) of a per-sample shift of all planned ball rows in the 4D window")
    ap.add_argument("--win-pelvis-jitter", type=float, default=0.0,
                    help="augment: std (m) of per-row noise on the planned pelvis rows in the 4D window")
    ap.add_argument("--kick-frac", type=float, default=0.0,
                    help="share of every batch drawn from samples with the kick 0.5 s ago .. 1 s ahead (needs --kick-marker data)")
    ap.add_argument("--contact-w", type=float, default=0.2)
    ap.add_argument("--contact-pos-w", type=float, default=10.0)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--eval-at-start", action="store_true", help="debug: also evaluate the untrained model (step 0)")
    ap.add_argument("--shuffle-targets", action="store_true",
                    help="debug control: pair each input with a random other target; must NOT learn")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    fc = json.load(open(os.path.join(args.data, "feat_cfg.json")))
    k_out = int(fc["feat"]["k_out"])
    dev = torch.device(args.device)

    t0 = time.time()
    Xtr, Ytr, _ = load_split(args.data, "train", dev)
    Xva, Yva, _ = load_split(args.data, "val", dev)
    Xte, Yte, _ = load_split(args.data, "test", dev) if os.path.exists(os.path.join(args.data, "X_test.npy")) else (None, None, None)
    print(f"[train] loaded train {tuple(Xtr.shape)} val {tuple(Xva.shape)} in {time.time() - t0:.0f}s", flush=True)
    if args.shuffle_targets:
        Ytr = Ytr[torch.randperm(len(Ytr), device=dev)]
        print("[train] CONTROL: training targets shuffled (input-target pairs broken)", flush=True)
    if dev.type == "cuda":
        print(f"[train] GPU {torch.cuda.get_device_name(dev)}, data on GPU: "
              f"{torch.cuda.memory_allocated(dev) / 2**30:.1f} GiB", flush=True)

    cc = torch.as_tensor(cont_cols(k_out), device=dev)
    kc = torch.as_tensor(contact_cols(k_out), device=dev)
    model = RefMLP(Xtr.shape[1], Ytr.shape[1], args.hidden, args.layers, args.dropout).to(dev)
    with torch.no_grad():
        model.x_mean.copy_(Xtr.mean(0))
        model.x_std.copy_(Xtr.std(0).clamp_min(1e-3))
        ym, ys = Ytr.mean(0), Ytr.std(0).clamp_min(1e-3)
        ym[kc], ys[kc] = 0.0, 1.0
        model.y_mean.copy_(ym)
        model.y_std.copy_(ys)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    nstd = proprio_noise_std(dev, args.noise)
    n_win = int(fc["feat"]["past"]) + 1 + int(fc["feat"]["future"])
    pdim = int(fc["feat"].get("plan_dim", 4))
    pos_w = torch.tensor(args.contact_pos_w, device=dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[train] model {n_params / 1e6:.2f}M params, in {Xtr.shape[1]} out {Ytr.shape[1]}", flush=True)

    kick_idx = None
    if args.kick_frac > 0:
        assert fc["feat"].get("kick_marker"), "--kick-frac finds the kick samples by the marker input"
        m0 = 2 * PROPRIO_DIM + pdim * n_win
        past = int(fc["feat"]["past"])
        kick_idx = torch.nonzero(Xtr[:, m0:m0 + past + 11].sum(1) > 0.5)[:, 0]
        print(f"[train] kick samples {len(kick_idx)} = {len(kick_idx) / len(Xtr):.1%} of the data, "
              f"{args.kick_frac:.0%} of every batch", flush=True)

    best, log = float("inf"), open(os.path.join(args.out, "log.jsonl"), "w")
    meta = dict(feat=fc["feat"], args=vars(args), data=os.path.abspath(args.data))
    t0 = time.time()
    if args.eval_at_start:
        va = evaluate(model, Xva, Yva, k_out, cc, kc)
        row = dict(step=0, sec=0, **{f"val_{k}": (round(v, 5) if isinstance(v, float) else v) for k, v in va.items()})
        print(json.dumps(row), flush=True)
        log.write(json.dumps(row) + "\n")
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, len(Xtr), (args.batch,), device=dev)
        if kick_idx is not None:
            nk = int(round(args.kick_frac * args.batch))
            idx[:nk] = kick_idx[torch.randint(0, len(kick_idx), (nk,), device=dev)]
        x, y = Xtr[idx], Ytr[idx]
        if args.noise > 0:
            x = x.clone()
            x[:, :PROPRIO_DIM] += torch.randn_like(x[:, :PROPRIO_DIM]) * nstd
            x[:, PROPRIO_DIM:2 * PROPRIO_DIM] += torch.randn_like(x[:, :PROPRIO_DIM]) * nstd
        if args.win_ball_shift > 0 or args.win_pelvis_jitter > 0:
            # a planner is only roughly right: shift the whole planned ball by a few cm and jitter the
            # planned pelvis rows, so the swing cannot hinge on the exact CFgen stance (PROGRESS.md)
            x = x.clone()
            w = x[:, 2 * PROPRIO_DIM:2 * PROPRIO_DIM + pdim * n_win].view(len(x), n_win, pdim)
            w[:, :, 2:4] += torch.randn(len(x), 1, 2, device=dev) * args.win_ball_shift
            w[:, :, 0:2] += torch.randn(len(x), n_win, 2, device=dev) * args.win_pelvis_jitter
        p = model(x)
        yn = (y - model.y_mean) / model.y_std
        l_cont = F.mse_loss(p[:, cc], yn[:, cc])
        l_con = F.binary_cross_entropy_with_logits(p[:, kc], y[:, kc], pos_weight=pos_w)
        loss = l_cont + args.contact_w * l_con
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % args.eval_every == 0 or step == args.steps:
            va = evaluate(model, Xva, Yva, k_out, cc, kc)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            row = dict(step=step, sec=round(time.time() - t0, 1), steps_per_s=round(step / max(1e-6, time.time() - t0)),
                       samples_seen=step * args.batch, loss=round(loss.item(), 5),
                       l_cont=round(l_cont.item(), 5), l_con=round(l_con.item(), 5),
                       **{f"val_{k}": (round(v, 5) if isinstance(v, float) else v) for k, v in va.items()})
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
            if va["mse_n"] < best:
                best = va["mse_n"]
                torch.save(dict(model=model.state_dict(), meta=meta, step=step, val=va), os.path.join(args.out, "best.pt"))
                export_npz(model, os.path.join(args.out, "mlp.npz"), dict(meta, step=step))
    ck = torch.load(os.path.join(args.out, "best.pt"), map_location=dev, weights_only=False)
    model.load_state_dict(ck["model"])
    summary = dict(best_step=ck["step"], val=ck["val"], params_M=round(n_params / 1e6, 2),
                   train_samples=int(len(Xtr)), minutes=round((time.time() - t0) / 60, 1))
    if Xte is not None:
        summary["test"] = evaluate(model, Xte, Yte, k_out, cc, kc)
    print("[train] summary " + json.dumps(summary), flush=True)
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
