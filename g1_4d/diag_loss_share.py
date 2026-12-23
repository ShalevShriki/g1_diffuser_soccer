"""How the training loss splits over the plan dims of a trained diffusion, and what one unit means in metres / degrees.

    python g1_4d/diag_loss_share.py RUN_NAME EPOCH
"""
import glob
import os

os.environ["G1SOCCER_NORM_ONLY"] = "0"      # needs the training windows
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from g1_4d.planner4d_server import CD, Planner4D  # noqa: E402

run, ep = sys.argv[1], sys.argv[2]
os.chdir(CD)
rd = glob.glob(f"{ROOT}/runs/{run}/g1soccer-kick-v0/diffusion/*/")[0].rstrip("/")
mlp = f"{ROOT}/runs/{'mlp_kmt_aug8' if '_o4d_' in rd else 'mlp6d_kmt_aug8'}/mlp.npz"
pl = Planner4D(rd, mlp, epoch=ep, weights="ema", contact_mode="plan")
names = ["pelvis x", "pelvis y", "ball x", "ball y", "cos yaw", "sin yaw", "ball vx", "ball vy"][:pl.obs_dim]
nm = pl.normalizer.normalizers["observations"]
half = (nm.maxs - nm.mins) / 2
dfu, rec = pl.policy.diffusion_model if hasattr(pl.policy, "diffusion_model") else pl.policy.ema_model, []
old = dfu.loss_fn.forward


def spy(pred, targ, ext_loss_w=None):
    rec.append(((pred - targ) ** 2).detach().mean(1).cpu().numpy())
    return old(pred, targ, ext_loss_w=ext_loss_w)


dfu.loss_fn.forward = spy
dl = torch.utils.data.DataLoader(pl.dataset, batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(0))
torch.manual_seed(0)
with torch.no_grad():
    for i, (x, _, c) in enumerate(dl):
        dfu.loss(x_clean=x.cuda(), cond_st_gl={k: v.cuda() for k, v in c.items()})
        if i == 30:
            break
m = np.concatenate(rec).mean(0)
for n, v, h in zip(names, m, half):
    print(f"[share] {run:18s} {n:9s} {v / m.sum():5.1%} of the loss | 1 normalised unit = {h:.2f} | rms error {np.sqrt(v) * h:.3f}")
