"""Why does a multi-stage diffusion get worse in the simulator while it keeps training? All tests for every checkpoint, on
episodes it trained on ("train") and on new ones from the same generator with other seeds ("new"):

  loss     the training loss (same windows, noise, noise levels and masks for all checkpoints), by noise level and by skill,
           and as rms metres of pelvis and ball; averaged (EMA) and raw weights
           "_root" = the same windows moved and turned into the planner's frame (robot at (0, 0) facing +x at the start)
  redraw   only the first and last state of a plan are given: distance of the sampled path to the true one
  nearest  distance of a plan sampled for a NEW episode to the nearest training plan, against the same for the true episode
  spread   how different the samples for the same two states are
  stance   first plan of the closed-loop planner for new layouts: error of the robot's place at the first tap
  grads    (raw weights) gradient norm, agreement of the gradients of tap and kick windows and of train and new windows
           (cosine; "ceiling" = two independent halves of the same set), gradient / weight per part of the network
  sharp    (EMA) loss increase for random weight changes, scaled per layer; largest Hessian eigenvalue (raw, power iteration)

    python g1_4d/diag_overfit.py --run runs/diffusion14d_ms_v4 --held ~/g1_diffusion/data/heldout_v4.npz --skip-train 1324 \
        --out runs/overfit/h14v4.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from g1_4d.features import touch_steps  # noqa: E402
from g1_4d.ms_server import TAP_STANCE, ClosedLoop  # noqa: E402
from g1_4d.planner_ms import MultiStagePlanner  # noqa: E402
from g1_4d.planner_ms_desc import BALL, PEL  # noqa: E402

PAD, H, DS, BS = 16, 128, 5, int(os.environ.get("BS", 128))
BINS = ((0, 64), (64, 128), (128, 256), (256, 384), (384, 512))


def windows(path, cols, src, skip=0, seed=0, n=0, per_ep=1):
    """first: plan from the start of the episode, (n, H, D); rnd: random training windows; kind: 0 tap, 1 kick, 2 both, 3 none."""
    with np.load(path) as d:
        O, L, S = d["observations"], d["ep_length"], d["ep_source"]
    st = np.r_[0, np.cumsum(L)[:-1]]
    idx = np.flatnonzero(np.isin(S, src) & (L // DS >= 60))
    idx = idx[idx >= skip]
    rng = np.random.default_rng(seed)
    if n:
        idx = rng.permutation(idx)[:n]
    first, rnd, kind = [], [], []
    for i in idx:
        x = O[st[i]:st[i] + L[i]]
        act = x[:, 55:58].argmax(1)
        o = rng.integers(0, DS)
        p = np.concatenate([np.repeat(x[o:o + 1], 4, 0), x[o::DS]])[:, cols]
        first.append(np.concatenate([np.repeat(p[:1], max(0, H - len(p)), 0), p])[:H])
        for _ in range(per_ep):
            o = rng.integers(0, DS)
            y, a = x[o::DS][:, cols], act[o::DS]
            m = PAD + max(0, H - len(y))                                         # exactly as the training class
            y, a = np.concatenate([np.repeat(y[:1], m, 0), y]), np.r_[np.repeat(a[:1], m), a]
            k = rng.integers(0, len(y) - H + 1)
            rnd.append(y[k:k + H])
            t, q = (a[k:k + H] == 1).any(), (a[k:k + H] == 2).any()
            kind.append(2 if t and q else 0 if t else 1 if q else 3)
    return dict(first=np.stack(first).astype(np.float32), rnd=np.stack(rnd).astype(np.float32), kind=np.array(kind), ep=idx)


def skill_windows(path, cols, src, skip, n, seed=0):
    """(tap windows, kick windows): n windows each, from different episodes, that contain only that one skill."""
    with np.load(path) as d:
        O, L, S = d["observations"], d["ep_length"], d["ep_source"]
    st = np.r_[0, np.cumsum(L)[:-1]]
    idx = np.flatnonzero(np.isin(S, src))
    rng = np.random.default_rng(seed)
    out = [[], []]
    for i in rng.permutation(idx[idx >= skip]):
        x = O[st[i]:st[i] + L[i]][rng.integers(0, DS)::DS]
        m = PAD + max(0, H - len(x))
        x = np.concatenate([np.repeat(x[:1], m, 0), x])
        a = x[:, 55:58].argmax(1)
        c = np.cumsum(np.r_[[[0, 0]], np.c_[a == 1, a == 2]], 0)
        tap, kick = ((c[H:, j] - c[:-H, j]) > 0 for j in (0, 1))
        for j, ok in enumerate((tap & ~kick, kick & ~tap)):
            if len(out[j]) < n and ok.any():
                k = rng.choice(np.flatnonzero(ok))
                out[j].append(x[k:k + H][:, cols])
    return [np.stack(v).astype(np.float32) for v in out]


def rooted(W, h=4):
    """The same windows as the planner sees them when it plans again: robot at (0, 0) facing +x in the first step."""
    W = W.copy()
    a = np.arctan2(W[:, 0, h + 1], W[:, 0, h])
    c, s, p = np.cos(a)[:, None], np.sin(a)[:, None], W[:, :1, :2].copy()
    pairs = [((0, 1), 1), ((2, 3), 1), ((4, 5), 0), ((6, 7), 1)] + ([((12, 13), 0)] if W.shape[-1] == 14 else [])
    for k, is_pos in pairs:
        v = W[..., list(k)] - (p if is_pos else 0.0)
        W[..., k[0]], W[..., k[1]] = c * v[..., 0] + s * v[..., 1], c * v[..., 1] - s * v[..., 0]
    return W


class Diag:
    def __init__(self, a):
        self.a = a
        self.rd = os.path.abspath(glob.glob(f"{a.run}/g1soccer-kick-v0/diffusion/*/")[0].rstrip("/"))
        self.pl = MultiStagePlanner(self.rd, a.epochs[0], n_samples=16)
        self.dfu = self.pl.policy.diffusion_model
        nm = self.pl.normalizer.normalizers["observations"]
        self.lo, self.rng = nm.mins.astype(np.float32), (nm.maxs - nm.mins).astype(np.float32)
        cfg = self.pl.dataset.dataset_config
        cols, train = [int(c) for c in cfg["obs_select_dim"]], os.path.expanduser(str(cfg["data_path"]))
        self.sets = dict(train=windows(train, cols, a.src, a.skip_train, 0, a.n, 4), new=windows(a.held, cols, a.src, 0, 0, a.n, 4))
        self.skill = skill_windows(train, cols, a.src, a.skip_train, a.n_grad)
        self.bank = windows(train, cols, a.src, 0, 1)                             # every training plan
        self.cl = ClosedLoop.__new__(ClosedLoop)
        self.cl.check_path, self.cl.stance = True, False
        print({k: (len(v["first"]), np.bincount(v["kind"], minlength=4).tolist()) for k, v in self.sets.items()},
              "bank", len(self.bank["first"]), "tap / kick windows", [len(v) for v in self.skill], flush=True)

    def norm(self, x):
        return torch.tensor(2 * (x - self.lo) / self.rng - 1, dtype=torch.float32)

    def load(self, ep, weights):
        d = torch.load(f"{self.rd}/state_{ep}.pt", map_location="cpu", weights_only=False)
        if d[weights] is None:                              # runs with G1SOCCER_SAVERAW=0 keep only the averaged weights
            weights = "ema"
        self.dfu.load_state_dict(d[weights])
        self.dfu.eval()
        self.loaded = weights
        return int(d["step"])

    def one_loss(self, x, seed):
        torch.manual_seed(seed)
        np.random.seed(seed)
        return self.dfu.loss(x_clean=x, cond_st_gl={0: x[:, 0], H - 1: x[:, -1]})[0]

    @torch.no_grad()
    def loss(self, W, reps=4):
        """(loss per window, noise level, rms metres of pelvis + ball per window), reps draws of the noise."""
        rec, ts, old, oldq = [], [], self.dfu.loss_fn.forward, self.dfu.q_sample
        w = torch.tensor([float(v) for v in self.dfu.diff_config.get("dim_loss_w") or [1.0] * W.shape[-1]])

        def spy(pred, targ, ext_loss_w=None):
            rec.append(((pred - targ) ** 2).detach().mean(1).cpu())
            return old(pred, targ, ext_loss_w=ext_loss_w)

        def spyq(x_start, t_2d, noise=None, mask_no_noise=None):
            if x_start.shape[1] == H:
                ts.append(t_2d[:, 0].cpu())
            return oldq(x_start=x_start, t_2d=t_2d, noise=noise, mask_no_noise=mask_no_noise)
        self.dfu.loss_fn.forward, self.dfu.q_sample = spy, spyq
        z = self.norm(W)
        try:
            for r in range(reps):
                for i in range(0, len(z), BS):
                    n0 = len(ts)
                    self.one_loss(z[i:i + BS].cuda(), 1000 * r + i)
                    del ts[n0 + 1:]                                              # the first call noises the whole plan
        finally:
            self.dfu.loss_fn.forward, self.dfu.q_sample = old, oldq
        e, t = torch.cat(rec), torch.cat(ts)
        assert len(e) == len(t) == reps * len(z), (len(e), len(t), len(z))
        m = (e[:, :4] * torch.tensor(self.rng[:4] / 2) ** 2).sum(1) / 2
        return (e * w).mean(1).numpy(), t.numpy(), m.numpy()

    def loss_row(self, row):
        sets = {**self.sets, **{f"{k}_root": dict(s, rnd=rooted(s["rnd"])) for k, s in self.sets.items()}}
        for k, s in sets.items():
            W, kd = s["rnd"], s["kind"]
            L, t, m = self.loss(W)
            row[f"loss_{k}"], row[f"rms_{k}"] = float(L.mean()), float(np.sqrt(m.mean()))
            per = L.reshape(4, -1).mean(0).reshape(len(s["ep"]), -1).mean(1)     # per episode, for the confidence interval
            row[f"loss_sem_{k}"] = float(per.std() / np.sqrt(len(per)))
            row[f"loss_per_{k}"] = [round(float(v), 7) for v in per]                 # same episodes, windows and noise for every checkpoint
            fine = np.array([L[q::len(W)][t[q::len(W)] < 256].mean() if (t[q::len(W)] < 256).any() else np.nan for q in range(len(W))])
            row[f"fine_per_{k}"] = [round(float(v), 8) for v in np.nanmean(fine.reshape(len(s["ep"]), -1), 1)]      # noise < 256
            row[f"loss_bins_{k}"] = [float(L[(t >= a) & (t < b)].mean()) for a, b in BINS]
            row[f"rms_bins_{k}"] = [float(np.sqrt(m[(t >= a) & (t < b)].mean())) for a, b in BINS]
            kk = np.tile(kd, 4)
            row[f"loss_kinds_{k}"] = [float(L[kk == q].mean()) if (kk == q).any() else None for q in range(3)]

    @torch.no_grad()
    def draw(self, z):
        out = []
        for i in range(0, len(z), BS):
            c = {0: z[i:i + BS, 0].cuda(), H - 1: z[i:i + BS, -1].cuda()}
            x = self.dfu.conditional_sample(g_cond=dict(do_cond="both_stgl", stgl_cond=c, t_type="0", traj_full=np.zeros(len(c[0]))))
            x[:, 0], x[:, -1] = c[0], c[H - 1]
            out.append(x.cpu().numpy())
        return (np.concatenate(out) + 1) / 2 * self.rng + self.lo

    def sample_row(self, row):
        Q = torch.tensor(self.bank["first"][:, 1:-1, :4]).flatten(1).cuda()
        pos = {int(e): j for j, e in enumerate(self.bank["ep"])}
        for k, s in self.sets.items():
            F = s["first"][:self.a.n_sample]
            torch.manual_seed(0)
            G = np.stack([self.draw(self.norm(F)) for _ in range(self.a.samples)], 1)[..., :4]
            d = np.sqrt(((G - F[:, None, :, :4]) ** 2).sum(-1).mean(-1) / 2)
            row[f"redraw_{k}"], row[f"redraw_best_{k}"] = float(np.median(d)), float(np.median(d.min(1)))
            row[f"redraw_exact_{k}"] = float((d.min(1) < 0.10).mean())
            row[f"spread_{k}"] = float(np.median([np.sqrt(((g[:, None] - g[None]) ** 2).sum(-1).mean(-1) / 2)[np.triu_indices(len(g), 1)].mean()
                                                  for g in G]))

            def near(P):                                                       # nearest training plan, never the episode itself
                D = torch.cdist(torch.tensor(P[:, 1:-1], dtype=torch.float32).flatten(1).cuda(), Q).cpu()
                if k == "train":
                    D[torch.arange(len(P)), torch.tensor([pos[int(e)] for e in s["ep"][:len(P)]])] = 1e9
                return D.min(1).values.numpy() / np.sqrt(2 * (H - 2))
            g = np.stack([near(G[:, j]) for j in range(G.shape[1])], 1)
            r = near(F[..., :4])
            row[f"nn_real_{k}"], row[f"nn_gen_{k}"], row[f"nn_rel_{k}"] = float(np.median(r)), float(np.median(g)), float(np.median(g.mean(1) / r))

    def stance_row(self, row):
        off, sp, ok, hop = [], [], [], []
        torch.manual_seed(0)
        for x in self.sets["new"]["first"][:self.a.n_layouts]:
            h = self.pl.h
            b, g, thr = x[0, 2:4].astype(float), x[0, 4 + h:6 + h].astype(float), float(x[0, 6 + h])
            if np.linalg.norm(g - b) <= thr:
                continue
            c, _ = self.pl.plan10(x[0, :2], 0.0, b, g, thr)
            u = (g - b) / np.linalg.norm(g - b)
            o = []
            for q in c:
                ts = touch_steps(q[:, BALL], q[:, PEL])
                if ts:
                    r = b - q[max(0, ts[0] - 3):ts[0] + 1, PEL]
                    o.append(np.c_[r @ u, r @ np.array([-u[1], u[0]])].mean(0) - TAP_STANCE)
                    hop.append(np.linalg.norm(np.diff(q[:ts[0] + 2, BALL], axis=0), axis=1).max())
                ok.append(self.cl.rate(q, b, g - b)[0] < 60)
            if len(o) > 2:
                off.append(np.linalg.norm(np.median(o, 0)))
                sp.append(np.linalg.norm(np.std(o, 0)))
        row.update(stance_err=float(np.median(off)), stance_spread=float(np.median(sp)), plans_ok=float(np.mean(ok)), n_layouts=len(off))

    def grad(self, W, seed=0):
        """Mean gradient over the windows (list of tensors) and the norms of the single batches."""
        ps = [p for p in self.dfu.parameters() if p.requires_grad]
        tot, norms, z = [torch.zeros_like(p) for p in ps], [], self.norm(W)
        nb = len(z) // BS
        for i in range(nb):
            g = torch.autograd.grad(self.one_loss(z[i * BS:(i + 1) * BS].cuda(), seed + i), ps, allow_unused=True)
            norms.append(float(torch.sqrt(sum((q ** 2).sum() for q in g if q is not None))))
            for t, q in zip(tot, g):
                if q is not None:
                    t += q / nb
        return tot, norms

    def grad_row(self, row):
        for p in self.dfu.model.parameters():
            p.requires_grad_(True)
        dot = lambda a, b: float(sum((x * y).sum(dtype=torch.float64) for x, y in zip(a, b)))  # noqa: E731
        cos = lambda a, b: dot(a, b) / max(1e-12, np.sqrt(dot(a, a) * dot(b, b)))  # noqa: E731
        for k, s in self.sets.items():
            W = s["rnd"]
            n = min(self.a.n_grad, len(W) // 2)
            j = 0 if k == "train" else 10000                                      # every gradient gets its own noise: the same
            A, na = self.grad(W[:n], j)                                          # noise in two of them alone makes them agree
            B, nb = self.grad(W[n:2 * n], j + 1000)
            row[f"gnorm_{k}"], row[f"gnorm_cv_{k}"] = float(np.mean(na + nb)), float(np.std(na + nb) / np.mean(na + nb))
            row[f"cos_half_{k}"] = cos(A, B)
            if k == "train":
                T = A
                names = [m for m, p in self.dfu.named_parameters() if p.requires_grad]
                ps = [p for p in self.dfu.parameters() if p.requires_grad]
                part = {}
                for m, p, q in zip(names, ps, A):
                    key = m.split("blocks.")[0].strip(".").split(".")[-1] + (f".blocks{int(m.split('blocks.')[1].split('.')[0]) // 4 * 4}+" if "blocks." in m else "")
                    v = part.setdefault(key, [0.0, 0.0])
                    v[0] += float((q ** 2).sum())
                    v[1] += float((p ** 2).sum())
                row["grad_over_weight"] = {k2: np.sqrt(v[0]) / max(1e-9, np.sqrt(v[1])) for k2, v in part.items()}
                row["weight_norm"] = float(np.sqrt(sum(v[1] for v in part.values())))
            else:
                row["cos_train_new"] = cos(T, A)
            del B
            m = min(len(v) // 2 // BS * BS for v in self.skill)
            if k == "train" and m >= BS:
                tap, kick = self.skill
                g1, _ = self.grad(tap[:m], j + 2000)
                g2, _ = self.grad(kick[:m], j + 3000)
                row["cos_tap_kick_train"], row["gnorm_ratio_tap_kick_train"] = cos(g1, g2), float(np.sqrt(dot(g1, g1) / dot(g2, g2)))
                g3, _ = self.grad(tap[m:2 * m], j + 4000)
                row["cos_tap_tap_train"] = cos(g1, g3)
                g3, _ = self.grad(kick[m:2 * m], j + 5000)
                row["cos_kick_kick_train"] = cos(g2, g3)
                row["n_tap_kick_train"] = m
                del g1, g2, g3
            torch.cuda.empty_cache()

    def hessian_row(self, row, iters=12):
        ps = [p for p in self.dfu.parameters() if p.requires_grad]
        W = self.sets["train"]["rnd"][:2 * BS]
        torch.manual_seed(0)
        v = [torch.randn_like(p) for p in ps]
        unit = lambda a: [x / torch.sqrt(sum((y ** 2).sum() for y in a)) for x in a]  # noqa: E731
        v, eps, eig = unit(v), 1e-3 * row["weight_norm"], 0.0
        for _ in range(iters):
            g = []
            for s in (1, -1):
                with torch.no_grad():
                    for p, x in zip(ps, v):
                        p += s * eps * x
                g.append(self.grad(W)[0])
                with torch.no_grad():
                    for p, x in zip(ps, v):
                        p -= s * eps * x
            hv = [(a - b) / (2 * eps) for a, b in zip(*g)]
            eig = float(sum((x * y).sum() for x, y in zip(v, hv)))
            v = unit(hv)
        row["hessian_top"] = eig

    @torch.no_grad()
    def sharp_row(self, row):
        ps = [p for p in self.dfu.model.parameters()]
        base, keep = {k: self.loss(s["rnd"][:512], 2)[0].mean() for k, s in self.sets.items()}, [p.clone() for p in ps]
        for al in self.a.alphas:
            r = {k: [] for k in self.sets}
            for seed in range(3):
                torch.manual_seed(100 + seed)
                for p, q in zip(ps, keep):
                    d = torch.randn_like(q)
                    p.copy_(q + al * d * q.norm() / d.norm().clamp_min(1e-12))
                for k, s in self.sets.items():
                    r[k].append(self.loss(s["rnd"][:512], 2)[0].mean() / base[k])
            for k in r:
                row[f"sharp_{k}_{al}"] = float(np.mean(r[k]))
        for p, q in zip(ps, keep):
            p.copy_(q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--held", required=True)
    ap.add_argument("--src", nargs="+", default=["dribble_kick"])
    ap.add_argument("--skip-train", type=int, default=0, help="leave out training episodes before this index (other generator settings)")
    ap.add_argument("--n", type=int, default=1024, help="episodes per set (4 random windows each)")
    ap.add_argument("--n-sample", type=int, default=256)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--n-layouts", type=int, default=48)
    ap.add_argument("--n-grad", type=int, default=2048, help="windows per gradient")
    ap.add_argument("--alphas", type=float, nargs="*", default=[0.03, 0.1, 0.2])
    ap.add_argument("--epochs", nargs="*", default=["0", "40000", "80000", "120000", "160000"])
    ap.add_argument("--skip", nargs="*", default=[], help="loss raw sample stance grad hessian sharp")
    ap.add_argument("--grad-weights", choices=("model", "ema"), default="model", help="weights for the gradient tests (runs without raw weights: always ema)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    a.held, a.out = os.path.abspath(os.path.expanduser(a.held)), os.path.abspath(a.out)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    D, out = Diag(a), []
    for ep in a.epochs:
        t0, row = time.time(), dict(run=os.path.basename(a.run), epoch=ep)
        row["step"] = D.load(ep, "ema")
        for name, f in (("loss", D.loss_row), ("sample", D.sample_row), ("stance", D.stance_row), ("sharp", D.sharp_row)):
            if name not in a.skip:
                f(row)
        D.load(ep, a.grad_weights)                                              # raw weights: what the optimiser moves
        row["grad_weights"] = D.loaded                                          # compare gradients only between runs with the same value
        if "raw" not in a.skip:
            r = {}
            D.loss_row(r)
            row.update({f"raw_{k}": v for k, v in r.items()})
        if "grad" not in a.skip:
            D.grad_row(row)
            if "hessian" not in a.skip:
                D.hessian_row(row)
        out.append(row)
        json.dump(dict(args=vars(a), rows=out), open(a.out, "w"), indent=1, default=float)
        print(f"[overfit] {json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items() if not isinstance(v, dict) and '_per_' not in k})} "
              f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
