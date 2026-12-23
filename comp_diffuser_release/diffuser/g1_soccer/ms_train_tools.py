"""g1_4d: training options for the multi-stage diffusion (all off by default), used by OgB_Stgl_Sml_Trainer_v1.

SE2Augment   the world has no preferred place or direction: every training window may be moved and turned as a whole.
             A share p_root of the windows is put into the frame the planner uses when it replans (robot at (0, 0) facing
             +x at the first step), the others get a random turn and a small shift. Without it every window of an episode
             sits in the frame of the episode's start, so the start / goal coordinates identify the episode.
Probe        loss on fixed windows (same noise every time) of training episodes and of episodes that are not trained on,
             per noise level: a growing gap between the two = overfitting.
"""
import numpy as np
import torch

NOISE_BINS = ((0, 64), (64, 128), (128, 256), (256, 384), (384, 512))


def _turn(v, c, s):
    """Rotate the 2D vectors v (B, H, 2) by the angle with cos c and sin s, (B, 1) each."""
    return torch.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]], -1)


class SE2Augment:
    def __init__(self, mins, maxs, pos=((0, 1), (2, 3), (6, 7)), vec=((4, 5), (12, 13)), heading=(4, 5), pelvis=(0, 1),
                 p_root=0.5, shift=0.5, device='cuda'):
        self.lo = torch.tensor(np.asarray(mins), dtype=torch.float32, device=device)
        self.rng = torch.tensor(np.asarray(maxs) - np.asarray(mins), dtype=torch.float32, device=device)
        self.pos, self.vec = [list(p) for p in pos], [list(p) for p in vec]
        self.heading, self.pelvis, self.p_root, self.shift = list(heading), list(pelvis), float(p_root), float(shift)

    def __call__(self, z):
        """z: normalised windows (B, H, D) -> the same windows, moved and turned."""
        x = (z + 1) / 2 * self.rng + self.lo
        B = len(x)
        h = x[:, 0, self.heading]
        h = h / h.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        root = torch.rand(B, device=x.device) < self.p_root
        a = torch.rand(B, device=x.device) * 2 * np.pi
        c = torch.where(root, h[:, 0], torch.cos(a))[:, None]               # root: turn by minus the first heading
        s = torch.where(root, -h[:, 1], torch.sin(a))[:, None]
        p0 = torch.where(root[:, None], x[:, 0, self.pelvis], torch.zeros_like(h))[:, None]
        d = torch.where(root[:, None], torch.zeros_like(h), (torch.rand(B, 2, device=x.device) * 2 - 1) * self.shift)[:, None]
        y = x.clone()
        for k in self.pos:
            y[..., k] = _turn(x[..., k] - p0, c, s) + d
        for k in self.vec:
            y[..., k] = _turn(x[..., k], c, s)
        return 2 * (y - self.lo) / self.rng - 1


def probe_windows(path, cols, n_ep, horizon=128, frame_skip=5, extra_pad=16, source='dribble_kick', skip=0, seed=0, per_ep=4):
    """Fixed windows (n, H, D) in metres, cut exactly as the training class does."""
    with np.load(path) as d:
        O, L, S = d['observations'], d['ep_length'], d['ep_source']
    st = np.r_[0, np.cumsum(L)[:-1]]
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(S == source)
    idx = rng.permutation(idx[idx >= skip])[:n_ep]
    out = []
    for i in idx:
        x = O[st[i]:st[i] + L[i]][:, list(cols)]
        for _ in range(per_ep):
            y = x[rng.integers(0, frame_skip)::frame_skip]
            y = np.concatenate([np.repeat(y[:1], extra_pad + max(0, horizon - len(y)), 0), y])
            k = rng.integers(0, len(y) - horizon + 1)
            out.append(y[k:k + horizon])
    return np.stack(out).astype(np.float32)


class Probe:
    def __init__(self, sets, mins, maxs, augment=None, reps=2, bs=256):
        """sets: {name: windows in metres}; with `augment` also every set in the planner's frame ("_root")."""
        lo, rng = np.asarray(mins, np.float32), np.asarray(maxs - mins, np.float32)
        self.sets = {k: torch.tensor(2 * (v - lo) / rng - 1, dtype=torch.float32) for k, v in sets.items()}
        if augment is not None:
            p, augment.p_root = augment.p_root, 1.1
            self.sets.update({k + '_root': torch.cat([augment(b.to(augment.lo.device)).cpu() for b in v.split(bs)])
                              for k, v in list(self.sets.items())})
            augment.p_root = p
        self.reps, self.bs = reps, bs

    @torch.no_grad()
    def __call__(self, dfu):
        """{set: [loss over everything, loss per noise bin ...]}: the training loss, with the same noise in every call."""
        was, rec, ts = dfu.training, [], []
        old, oldq, w = dfu.loss_fn.forward, dfu.q_sample, torch.tensor([float(v) for v in dfu.diff_config['dim_loss_w']])

        def spy(pred, targ, ext_loss_w=None):
            rec.append((((pred - targ) ** 2).mean(1).cpu() * w).mean(1))
            return old(pred, targ, ext_loss_w=ext_loss_w)

        def spyq(x_start, t_2d, noise=None, mask_no_noise=None):
            if x_start.shape[1] == dfu.horizon and len(ts) == len(rec):
                ts.append(t_2d[:, 0].cpu())
            return oldq(x_start=x_start, t_2d=t_2d, noise=noise, mask_no_noise=mask_no_noise)
        out, cpu, cuda = {}, torch.get_rng_state(), torch.cuda.get_rng_state()
        dfu.eval()
        dfu.loss_fn.forward, dfu.q_sample = spy, spyq
        try:
            for k, z in self.sets.items():
                rec.clear()
                ts.clear()
                for r in range(self.reps):
                    for i in range(0, len(z), self.bs):
                        x = z[i:i + self.bs].cuda()
                        torch.manual_seed(1000 * r + i)
                        dfu.loss(x_clean=x, cond_st_gl={0: x[:, 0], dfu.horizon - 1: x[:, -1]})
                e, t = torch.cat(rec), torch.cat(ts)
                assert len(e) == len(t)
                out[k] = [float(e.mean())] + [float(e[(t >= a) & (t < b)].mean()) for a, b in NOISE_BINS]
        finally:
            dfu.loss_fn.forward, dfu.q_sample = old, oldq
            dfu.train(was)
            torch.set_rng_state(cpu)
            torch.cuda.set_rng_state(cuda)
        return out
