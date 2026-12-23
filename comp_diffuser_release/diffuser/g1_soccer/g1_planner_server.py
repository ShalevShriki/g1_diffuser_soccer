"""Diffusion planner server for the OmniContact G1 soccer player.

Runs in the comp_diffuser env (Python 3.9, GPU). OmniContact (Python 3.11) connects with
OmniContact_sim2sim/policy/omnicontact/DFgen_client.py and asks for a plan:

    request : start (D,) current state, goal (3,) ball goal, task (str), optional n_comp
    reply   : plan (H, D) world-frame states, plan_hz   (or: error (str))

D is the model's state size: 53 = whole-body state (pelvis pose + 29 joint angles + ankles +
ball + contacts), which OmniContact executes step by step (DFgen_direct); 22 = the older
reduced state used by the parameter decoder (DFgen_decoder, Mode A).

The plan is conditioned on the start state (first step) and on a terminal state (last
step) built from the goal: ball moved toward the goal, robot standing behind the ball's
start position. The typical terminal pose comes from the training data (TerminalTemplate).

Long plans are made by CompDiffuser stitching: K segments of H=128 steps, neighbours
sharing an overlap of 48 steps, sampled jointly (Stgl_Sml_Policy_V1, 'interleave') and
blended. Total length = K*H - (K-1)*overlap  (K=1: 12.8 s, K=2: 20.8 s, K=3: 28.8 s at 10 Hz).
K comes from the request (n_comp); n_comp=0 picks K from the walking distance.

Of the candidates, the one whose ball moves closest to the goal direction and that
contains a right-foot contact is returned.

Replanning is driven by the client: OmniContact sends a new request with its current
state (DFgen_reference.DiffusionReplanner). The server keeps no per-episode state.

Usage (from comp_diffuser_release/):
    python diffuser/g1_soccer/g1_planner_server.py --run-dir ~/g1_diffusion/logs/g1soccer-kick-v0/diffusion/<exp>
    python diffuser/g1_soccer/g1_planner_server.py --run-dir <exp dir> --untrained   # random weights, plumbing test
"""
import argparse
import io
import os
import sys
import time
import traceback
from multiprocessing.connection import Listener

sys.path.append('./')
os.environ.setdefault('MUJOCO_GL', 'egl')

import numpy as np
import torch

import diffuser.utils as utils
from diffuser.models.cd_stgl_sml_dfu.stgl_sml_policy_v1 import Stgl_Sml_Policy_V1
from diffuser.utils.serialization import load_config, get_latest_epoch

# 22D layout, must match OmniContact_sim2sim/policy/omnicontact/dfu_state.py
PELVIS_XY, PELVIS_Z, YAW_CS = slice(0, 2), 2, slice(3, 5)
LANKLE, RANKLE = slice(5, 8), slice(8, 11)
BALL_POS, BALL_VEL = slice(11, 14), slice(14, 16)
RFOOT_CONTACT = 17
LFOOT_CONTACT = 16
STATE_DIM = 22


def pack(**arrays) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **{k: np.asarray(v) for k, v in arrays.items()})
    return buf.getvalue()


def unpack(data: bytes) -> dict:
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _rot(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], dtype=np.float32)


class TerminalTemplate:
    """Median end-of-episode geometry, in a frame aligned with the start-ball → goal direction."""

    def __init__(self, npz_path):
        d = np.load(npz_path)
        obs, L = d['observations'], d['ep_length']
        ends = np.cumsum(L) - 1
        starts = ends - L + 1
        keep = d['ep_touched'].astype(bool) & ~d['ep_fell'].astype(bool)
        rows = []
        for s, e, g, k in zip(starts, ends, d['ep_goal'], keep):
            if not k:
                continue
            b0 = obs[s, BALL_POS][:2]
            u = g[:2] - b0
            if np.linalg.norm(u) < 1e-3:
                continue
            a = float(np.arctan2(u[1], u[0]))
            R = _rot(-a)
            x = obs[e]
            yaw = float(np.arctan2(x[4], x[3]))
            rows.append(np.concatenate([
                R @ (x[PELVIS_XY] - b0), [x[PELVIS_Z], np.arctan2(np.sin(yaw - a), np.cos(yaw - a))],
                R @ (x[LANKLE][:2] - b0), [x[LANKLE][2]],
                R @ (x[RANKLE][:2] - b0), [x[RANKLE][2]],
                R @ (x[BALL_POS][:2] - b0), [x[BALL_POS][2]],
                R @ x[BALL_VEL],
                x[STATE_DIM:],  # 53D plans: pelvis roll/pitch + joint angles (frame-free)
            ]))
        if not rows:
            raise RuntimeError(f'no touched, non-fallen episodes in {npz_path} to build a terminal template')
        self.med = np.median(np.asarray(rows, dtype=np.float32), axis=0)
        self.n = len(rows)
        self.dim = int(obs.shape[1])

    def end_state(self, start, goal):
        b0 = start[BALL_POS][:2]
        u = np.asarray(goal, np.float32)[:2] - b0
        a = float(np.arctan2(u[1], u[0]))
        R = _rot(a)
        m = self.med
        s = np.zeros(self.dim, dtype=np.float32)
        s[STATE_DIM:] = m[15:]
        s[PELVIS_XY] = b0 + R @ m[0:2]
        s[PELVIS_Z] = m[2]
        yaw = a + m[3]
        s[3], s[4] = np.cos(yaw), np.sin(yaw)
        s[5:7], s[7] = b0 + R @ m[4:6], m[6]
        s[8:10], s[10] = b0 + R @ m[7:9], m[9]
        s[11:13], s[13] = b0 + R @ m[10:12], m[12]
        s[BALL_VEL] = R @ m[13:15]
        return s


# auto-K: rough episode-duration model measured from the recordings
EMA_MIN_STEPS = 50000   # --weights auto: use the EMA weights only from this many training steps
BALL_STATIC_SPEED = 0.2   # m/s: below this the real ball counts as lying still
BALL_DRIFT_TOL = 0.15     # m: a plan's ball may move this much before the kick
REACH_TOL = 0.22          # m: at the planned contact an ankle must come this close (xy) to the plan's ball
LANKLE_XY, RANKLE_XY = slice(5, 7), slice(8, 10)
OUT_OF_RANGE_TOL = 0.1  # normalised units beyond [-1, 1] accepted before refusing a request
WALK_SPEED = 0.5        # m/s, CFgen approach walk
KICK_SECONDS = 7.0      # settle + backswing + strike + recover


class G1Planner:
    def __init__(self, run_dir, epoch='latest', untrained=False, n_samples=8, ddim_steps=30,
                 n_comp=0, max_comp=4, device='cuda:0', weights='auto', pin_ball=True):
        run_dir = os.path.expanduser(run_dir)
        self.dataset = load_config(run_dir, 'dataset_config.pkl')()
        self.normalizer = self.dataset.normalizer
        model = load_config(run_dir, 'model_config.pkl')()
        dfu = load_config(run_dir, 'dfu_model.pkl')(model=model)
        if untrained:
            self.epoch = 'untrained'
            utils.print_color('[G1Planner] using RANDOM weights (--untrained)', c='r')
        else:
            self.epoch = get_latest_epoch([run_dir]) if epoch == 'latest' else int(epoch)
            data = torch.load(os.path.join(run_dir, f'state_{self.epoch}.pt'), map_location=device, weights_only=False)
            # EMA decay is 0.9999 (~10k-step average): in a short run the EMA is still mostly the
            # random initial weights and its plans ignore the start/end conditions.
            step = int(data.get('step', 0))
            if weights == 'auto':
                weights = 'ema' if step >= EMA_MIN_STEPS else 'model'
            self.weights = weights
            dfu.load_state_dict(data[weights])
            utils.print_color(f'[G1Planner] checkpoint step {step}, using {weights} weights', c='y')
        dfu = dfu.to(device).eval()
        dfu.use_ddim = True
        dfu.ddim_num_inference_steps = int(ddim_steps)
        self.dfu = dfu
        self.n_samples = int(n_samples)
        self.device = device
        from diffuser.datasets.ogb_dset.g1_soccer_dset import planner_file
        data_file = planner_file(self.dataset.dataset_config['data_path'])
        self.template = TerminalTemplate(data_file)
        self.default_n_comp = int(n_comp)
        # Ball pinning: a ball lying still does not move until it is kicked, so during
        # sampling the plan's ball channels are held at the real ball for every step before the
        # plan's first foot-ball contact (re-applied after each denoising step, like the
        # start/end inpainting). Only for single-segment plans: the stitched sampler does not
        # tell the step function which segment it is denoising.
        self.pin_ball = bool(pin_ball)
        self._pin_target = None
        orig_ddim, orig_p = dfu.ddim_p_sample, dfu.p_sample
        dfu.ddim_p_sample = lambda *a, **k: self._apply_pin(orig_ddim(*a, **k))
        dfu.p_sample = lambda *a, **k: self._apply_pin(orig_p(*a, **k))
        self.obs_dim = int(dfu.observation_dim)
        raw = np.load(data_file)
        fs = int(self.dataset.dataset_config.get('frame_skip', raw['frame_skip']))
        self.plan_hz = float(raw['control_hz']) / fs
        self.max_comp = int(max_comp)
        self.len_ovlp = int(dfu.len_ovlp_cd)
        pol_config = dict(ev_n_comp=1, ev_top_n=max(1, self.n_samples // 2), ev_pick_type='first',
                          ev_cp_infer_t_type='interleave',
                          obs_select_dim=tuple(self.dataset.dataset_config['obs_select_dim']))
        self.policy = Stgl_Sml_Policy_V1(dfu, self.normalizer, pol_config,
                                         dict(blend_type='exp', exp_beta=2))
        utils.print_color(f'[G1Planner] epoch={self.epoch} horizon={dfu.horizon} overlap={self.len_ovlp} '
                          f'terminal template from {self.template.n} episodes', c='y')

    def _apply_pin(self, x):
        if self._pin_target is None or not torch.is_tensor(x) or x.ndim != 3:
            return x
        b, h, _ = x.shape
        contact = torch.maximum(x[..., LFOOT_CONTACT], x[..., RFOOT_CONTACT]) > 0   # normalised 0 = raw 0.5
        first = torch.where(contact.any(1), contact.float().argmax(1), torch.full((b,), h // 2, device=x.device))
        before = torch.arange(h, device=x.device)[None, :] < first[:, None]
        tgt = self._pin_target.to(x.device, x.dtype)
        x[..., BALL_POS.start:BALL_VEL.stop] = torch.where(before[..., None], tgt, x[..., BALL_POS.start:BALL_VEL.stop])
        return x

    def total_steps(self, k):
        return k * self.dfu.horizon - (k - 1) * self.len_ovlp

    def auto_n_comp(self, start):
        walk = float(np.linalg.norm(start[BALL_POS][:2] - start[PELVIS_XY]))
        need_s = walk / WALK_SPEED + KICK_SECONDS
        hz = 10.0
        k = 1
        while k < self.max_comp and self.total_steps(k) / hz < need_s:
            k += 1
        return k

    @torch.no_grad()
    def plan(self, start, goal, n_comp=None):
        start = np.asarray(start, np.float32).reshape(-1)
        if len(start) < self.obs_dim:
            raise ValueError(f'start state has {len(start)} dims, this model plans {self.obs_dim}D states '
                             f'(use --dfu-mode direct for 53D models, --dfu-mode params for 22D)')
        start = start[:self.obs_dim]
        k = self.default_n_comp if n_comp is None else int(n_comp)
        if k <= 0:
            k = self.auto_n_comp(start)
        k = int(np.clip(k, 1, self.max_comp))
        end = self.template.end_state(start, goal)
        # The LimitsNormalizer clips to the training range, which would silently move the
        # start/end states. Refuse instead, so the client falls back to CFgen.
        nm = self.normalizer.normalizers['observations']
        for name, st in (('start', start), ('terminal', end)):
            z = 2 * (st - nm.mins) / (nm.maxs - nm.mins) - 1
            bad = np.where(np.abs(z) > 1.0 + OUT_OF_RANGE_TOL)[0]
            if len(bad):
                raise ValueError(f'{name} state outside the training data range in dims {bad.tolist()} '
                                 f'(values {np.round(st[bad], 2).tolist()}, '
                                 f'range {np.round(nm.mins[bad], 2).tolist()}..{np.round(nm.maxs[bad], 2).tolist()})')
        self.policy.n_comp = k
        static = float(np.linalg.norm(start[BALL_VEL])) < BALL_STATIC_SPEED
        pinned = self.pin_ball and static and k == 1
        if pinned:
            tgt = start.copy()
            tgt[BALL_VEL] = 0.0
            tgt_n = self.normalizer.normalize(tgt[None], 'observations')[0]
            self._pin_target = torch.tensor(tgt_n[BALL_POS.start:BALL_VEL.stop], dtype=torch.float32)
        try:
            out = self.policy.gen_cond_stgl(dict(st_gl=np.stack([start, end])[:, None, :]),
                                            b_s=self.n_samples)
        finally:
            self._pin_target = None
        cands = np.asarray(out.trajs_list_topn_bl, dtype=np.float32)
        idx, scores = self.pick(cands, start, goal)
        return cands[idx], dict(scores=scores, picked=idx, n_comp=k, steps=int(cands.shape[1]), pinned=pinned)

    @staticmethod
    def pick(trajs, start, goal):
        """Score = direction error (deg) of the ball 1.5 s after the planned kick
        + 1000 if the plan has no foot-ball contact
        + 500 if the ball was lying still and the plan moves it > BALL_DRIFT_TOL before the kick
        + 300 if no ankle comes within REACH_TOL of the plan's ball around the planned contact
          (the contact flag alone is not enough: early models flag contact with the foot 0.3-0.5 m away).
        (The last step cannot be used for the direction: it is fixed by the end condition.)"""
        b0 = start[BALL_POS][:2]
        static = float(np.linalg.norm(start[BALL_VEL])) < BALL_STATIC_SPEED
        g = np.asarray(goal, np.float32)[:2] - b0
        ga = np.arctan2(g[1], g[0])
        scores = []
        for t in trajs:
            hits = np.flatnonzero((t[:, [LFOOT_CONTACT, RFOOT_CONTACT]] > 0.5).any(1))
            if len(hits) == 0:
                scores.append(1000.0 + 180.0)
                continue
            k0 = int(hits[0])
            d = t[min(k0 + 15, len(t) - 1), BALL_POS][:2] - t[k0, BALL_POS][:2]
            ang = abs(np.arctan2(np.sin(np.arctan2(d[1], d[0]) - ga), np.cos(np.arctan2(d[1], d[0]) - ga)))
            score = float(np.degrees(ang)) if np.linalg.norm(d) > 0.05 else 180.0
            w = t[max(0, k0 - 2):k0 + 4]
            reach = float(min(np.linalg.norm(w[:, LANKLE_XY] - w[:, BALL_POS][:, :2], axis=1).min(),
                              np.linalg.norm(w[:, RANKLE_XY] - w[:, BALL_POS][:, :2], axis=1).min()))
            if reach > REACH_TOL:
                score += 300.0
            if static and k0 > 0:
                drift = float(np.linalg.norm(t[:k0, BALL_POS][:, :2] - b0, axis=1).max())
                if drift > BALL_DRIFT_TOL:
                    score += 500.0
            scores.append(score)
        return int(np.argmin(scores)), np.asarray(scores, np.float32)


def serve(planner, host, port, authkey):
    # backlog: several OmniContact processes may connect at once; with the default (1) an
    # overflowing accept queue can leave a client "connected" to a socket the server never sees.
    with Listener((host, port), backlog=64, authkey=authkey) as listener:
        utils.print_color(f'[G1Planner] listening on {host}:{port}', c='g')
        while True:
            with listener.accept() as conn:
                try:
                    req = unpack(conn.recv_bytes())
                    if 'cmd' in req and str(req['cmd']) == 'ping':
                        conn.send_bytes(pack(ok=np.array(True), epoch=np.array(str(planner.epoch)),
                                             obs_dim=np.int64(planner.obs_dim), plan_hz=np.float32(planner.plan_hz)))
                        continue
                    t0 = time.perf_counter()
                    n_comp = int(req['n_comp']) if 'n_comp' in req else None
                    plan, info = planner.plan(req['start'], req['goal'], n_comp=n_comp)
                    dt = time.perf_counter() - t0
                    print(f'[G1Planner] plan for task={req.get("task")} K={info["n_comp"]} '
                          f'({info["steps"]} steps) in {dt:.2f}s | ball pinned {info["pinned"]} | picked {info["picked"]} | '
                          f'scores {np.round(info["scores"], 1)}', flush=True)
                    conn.send_bytes(pack(plan=plan, scores=info['scores'], plan_time=np.float32(dt),
                                         plan_hz=np.float32(planner.plan_hz),
                                         n_comp=np.int64(info['n_comp'])))
                except Exception:
                    err = traceback.format_exc()
                    print(err, flush=True)
                    try:
                        conn.send_bytes(pack(error=np.array(err)))
                    except Exception:
                        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True, help='training savepath (holds *_config.pkl and state_*.pt)')
    ap.add_argument('--epoch', default='latest')
    ap.add_argument('--untrained', action='store_true', help='random weights, for plumbing tests')
    ap.add_argument('--n-samples', type=int, default=8)
    ap.add_argument('--ddim-steps', type=int, default=30)
    ap.add_argument('--n-comp', type=int, default=0, help='segments K to stitch; 0 = choose from walking distance')
    ap.add_argument('--max-comp', type=int, default=4)
    ap.add_argument('--no-pin-ball', action='store_true', help='do not hold the plan ball at the real ball before the kick')
    ap.add_argument('--weights', default='auto', choices=['auto', 'ema', 'model'],
                    help=f'auto = ema from {EMA_MIN_STEPS} training steps on, raw model weights before')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=5555)
    ap.add_argument('--authkey', default=os.environ.get('G1_PLANNER_AUTHKEY', 'g1soccer'))
    args = ap.parse_args()
    planner = G1Planner(args.run_dir, args.epoch, args.untrained, args.n_samples, args.ddim_steps,
                        args.n_comp, args.max_comp, weights=args.weights, pin_ball=not args.no_pin_ball)
    serve(planner, args.host, args.port, args.authkey.encode())


if __name__ == '__main__':
    main()
