"""4D planner server: 4D CompDiffuser + reference MLP, same socket protocol as the 53D server.

OmniContact runs unchanged with `--reference-source Diffusion --dfu-mode direct`:
    request : start (53,) current whole-body state, goal (3,), task, optional n_comp
    reply   : plan (H, 53) world-frame whole-body plan, plan_hz, scores

Inside:
  1. the 4D diffusion model samples n candidates (H, 4) = pelvis xy, ball xy, conditioned on
     the start (4D of the measured state) and a terminal state (TerminalTemplate: ball moved
     toward the goal, robot behind the ball's start); K>1 = CompDiffuser stitching
  2. the MLP expands every candidate to 53D, starting from the measured pose (Expander)
  3. the 53D candidates are scored like the 53D server (kick present, ball direction,
     no ball drift before the kick, kicking ankle reaches the ball) and the best is returned

Run in the compdfu_ogb_release env, from anywhere:
    python g1_4d/planner4d_server.py --run-dir runs/diffusion4d/g1soccer-kick-v0/diffusion/g1Soc_o4d_DiTd768_PadBuf_ts512_fs4_h128_ovlp48_T512 \
        --mlp runs/mlp_v1/mlp.npz --port 5555
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from multiprocessing.connection import Listener

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CD = os.path.join(ROOT, "comp_diffuser_release")
sys.path.insert(0, ROOT)
sys.path.insert(0, CD)
sys.path.insert(0, os.path.join(CD, "diffuser", "g1_soccer"))
os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np  # noqa: E402
import torch  # noqa: E402

import diffuser.utils as utils  # noqa: E402
from g1_planner_server import (BALL_STATIC_SPEED, EMA_MIN_STEPS, G1Planner, OUT_OF_RANGE_TOL,  # noqa: E402
                               pack, unpack)

from g1_4d.expander import Expander  # noqa: E402
from g1_4d.state4d import FULL_DIM, IDX_4D  # noqa: E402


class Planner4D(G1Planner):
    """G1Planner's model loading, stitching and terminal template; 4D sampling + MLP expansion."""

    def __init__(self, run_dir, mlp_path, epoch="latest", untrained=False, n_samples=8, ddim_steps=30,
                 n_comp=0, max_comp=4, weights="auto", contact_mode="mlp", pin_ball=True, pin_move=0.3):
        # pin_ball: the 4D plan has no contact channel, so the pinned span ends where the planned ball
        # first moves pin_move metres from its start (see _apply_pin). Without it the planned ball drifts
        # ~0.2 m while it should lie still and the robot walks to the wrong spot (PROGRESS.md).
        super().__init__(run_dir, epoch, untrained, n_samples, ddim_steps, n_comp, max_comp,
                         weights=weights, pin_ball=pin_ball)
        self.pin_move = float(pin_move)
        assert self.obs_dim == 4, f"expected a 4D model, got {self.obs_dim}D"
        self.expander = Expander(mlp_path, contact_mode=contact_mode)   # "plan": touch time from the 4D ball
        self.mlp_path = mlp_path

    def _apply_pin(self, x):
        """Hold the still ball at its measured start until the planned ball first leaves it by pin_move m."""
        if self._pin_target is None or not torch.is_tensor(x) or x.ndim != 3:
            return x
        b, h, _ = x.shape
        nm = self.normalizer.normalizers["observations"]
        half = torch.tensor((nm.maxs - nm.mins)[2:4] / 2, dtype=x.dtype, device=x.device)
        tgt = self._pin_target.to(x.device, x.dtype)
        dist = torch.linalg.norm((x[..., 2:4] - tgt) * half, dim=-1)          # metres from the start ball
        moved = dist > self.pin_move
        first = torch.where(moved.any(1), moved.float().argmax(1), torch.full((b,), h, device=x.device))
        before = torch.arange(h, device=x.device)[None, :] < first[:, None]
        x[..., 2:4] = torch.where(before[..., None], tgt, x[..., 2:4])
        return x

    @torch.no_grad()
    def plan(self, start, goal, n_comp=None):
        start53 = np.asarray(start, np.float32).reshape(-1)
        if len(start53) != FULL_DIM:
            raise ValueError(f"start state has {len(start53)} dims; the 4D+MLP planner needs the 53D state "
                             f"(--dfu-mode direct)")
        k = self.default_n_comp if n_comp is None else int(n_comp)
        if k <= 0:
            k = self.auto_n_comp(start53)
        k = int(np.clip(k, 1, self.max_comp))
        end53 = self.template.end_state(start53, goal)
        s4, e4 = start53[list(IDX_4D)], end53[list(IDX_4D)]
        nm = self.normalizer.normalizers["observations"]
        for name, st in (("start", s4), ("terminal", e4)):
            z = 2 * (st - nm.mins) / (nm.maxs - nm.mins) - 1
            bad = np.where(np.abs(z) > 1.0 + OUT_OF_RANGE_TOL)[0]
            if len(bad):
                raise ValueError(f"{name} 4D state outside the training range in dims {bad.tolist()} "
                                 f"(values {np.round(st[bad], 2).tolist()})")
        self.policy.n_comp = k
        static = float(np.linalg.norm(start53[14:16])) < BALL_STATIC_SPEED
        pinned = self.pin_ball and static and k == 1        # the stitched sampler has no per-segment hook
        if pinned:
            self._pin_target = torch.tensor(((s4 - nm.mins) / (nm.maxs - nm.mins) * 2 - 1)[2:4], dtype=torch.float32)
        t0 = time.perf_counter()
        try:
            out = self.policy.gen_cond_stgl(dict(st_gl=np.stack([s4, e4])[:, None, :]), b_s=self.n_samples)
        finally:
            self._pin_target = None
        t_dfu = time.perf_counter() - t0
        cands4 = np.asarray(out.trajs_list_topn_bl, dtype=np.float32)
        if pinned:                                          # exact: no residual drift before the kick
            for c in cands4:
                far = np.flatnonzero(np.linalg.norm(c[:, 2:4] - s4[2:4], axis=1) > self.pin_move)
                c[:far[0] if len(far) else len(c), 2:4] = s4[2:4]
        t0 = time.perf_counter()
        cands53 = np.stack([self.expander.expand(c, start53) for c in cands4])
        t_mlp = time.perf_counter() - t0
        idx, scores = self.pick(cands53, start53, goal)
        return cands53[idx], dict(scores=scores, picked=idx, n_comp=k, steps=int(cands53.shape[1]),
                                  pinned=pinned, t_dfu=t_dfu, t_mlp=t_mlp, plan4d=cands4[idx])


def serve(planner, host, port, authkey):
    with Listener((host, port), backlog=64, authkey=authkey) as listener:
        utils.print_color(f"[Planner4D] listening on {host}:{port}", c="g")
        while True:
            with listener.accept() as conn:
                try:
                    req = unpack(conn.recv_bytes())
                    if "cmd" in req and str(req["cmd"]) == "ping":
                        conn.send_bytes(pack(ok=np.array(True), epoch=np.array(str(planner.epoch)),
                                             obs_dim=np.int64(FULL_DIM), plan_hz=np.float32(planner.plan_hz),
                                             planner=np.array("4d+mlp")))
                        continue
                    t0 = time.perf_counter()
                    n_comp = int(req["n_comp"]) if "n_comp" in req else None
                    plan, info = planner.plan(req["start"], req["goal"], n_comp=n_comp)
                    dt = time.perf_counter() - t0
                    print(f"[Planner4D] K={info['n_comp']} ({info['steps']} steps) in {dt:.2f}s "
                          f"(diffusion {info['t_dfu']:.2f}s, MLP {info['t_mlp']:.2f}s) | picked {info['picked']} "
                          f"| scores {np.round(info['scores'], 1)}", flush=True)
                    conn.send_bytes(pack(plan=plan, plan4d=info["plan4d"], scores=info["scores"],
                                         plan_time=np.float32(dt), plan_hz=np.float32(planner.plan_hz),
                                         n_comp=np.int64(info["n_comp"])))
                except Exception:
                    err = traceback.format_exc()
                    print(err, flush=True)
                    try:
                        conn.send_bytes(pack(error=np.array(err)))
                    except Exception:
                        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--mlp", required=True, help="mlp.npz from train_mlp.py")
    ap.add_argument("--epoch", default="latest")
    ap.add_argument("--untrained", action="store_true")
    ap.add_argument("--n-samples", type=int, default=8)
    ap.add_argument("--ddim-steps", type=int, default=30)
    ap.add_argument("--n-comp", type=int, default=0)
    ap.add_argument("--max-comp", type=int, default=4)
    ap.add_argument("--weights", default="auto", choices=["auto", "ema", "model"],
                    help=f"auto = ema from {EMA_MIN_STEPS} training steps on")
    ap.add_argument("--contact-mode", default="mlp", choices=("mlp", "plan"),
                    help="plan: foot-ball contact from the planned ball motion (expander.plan_contacts)")
    ap.add_argument("--no-pin-ball", action="store_true", help="let the planned still ball drift (old behaviour)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--authkey", default=os.environ.get("G1_PLANNER_AUTHKEY", "g1soccer"))
    args = ap.parse_args()
    run_dir = os.path.abspath(os.path.expanduser(args.run_dir))
    os.chdir(CD)  # comp_diffuser resolves some paths relative to its root
    planner = Planner4D(run_dir, os.path.abspath(os.path.join(ROOT, args.mlp)) if not os.path.isabs(args.mlp) else args.mlp,
                        args.epoch, args.untrained, args.n_samples, args.ddim_steps, args.n_comp, args.max_comp,
                        args.weights, contact_mode=args.contact_mode, pin_ball=not args.no_pin_ball)
    serve(planner, args.host, args.port, args.authkey.encode())


if __name__ == "__main__":
    main()
