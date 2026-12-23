"""Planner for the multi-stage diffusion (walk -> dribble -> kick; config g1Soc_o10d_*, data build_multistage_data.py).

Plan columns: 0-1 pelvis xy | 2-3 ball xy | 4-5 goal xy | 6 switching distance | 7-9 walk / dribble / kick.
The 12-dim model (g1Soc_o12d_*) also plans the pelvis heading; it is returned separately (info["heading"]).
Given by us: the start, the goal, the switching distance (held constant in every denoising step) and a typical end
state. Decided by the model: the paths and the action at every step, so also when to stop dribbling and kick.

Only the plan so far: the MLP was trained on kicks alone and cannot expand several taps yet.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from g1_4d.planner4d_server import OUT_OF_RANGE_TOL, G1Planner, Planner4D, torch  # noqa: E402
from g1_4d.se2 import _rot  # noqa: E402
from g1_4d.planner_ms_desc import (BALL, COLS, COLS_H, COLS_R, GOAL, PEL, describe, near_pelvis,  # noqa: E402,F401
                                  squash)  # noqa: E402,F401


class MultiStagePlanner(G1Planner):
    def __init__(self, run_dir, epoch="latest", n_samples=16, ddim_steps=30, weights="ema", max_comp=4,
                 pin_ball=True, pin_move=0.3, pin_reach=0.6, pin_last=0, pin_move_last=0.1, pin_reach_last=0.45):
        super().__init__(run_dir, epoch, False, n_samples, ddim_steps, 0, max_comp, weights=weights, pin_ball=pin_ball)
        got = tuple(int(c) for c in self.dataset.dataset_config["obs_select_dim"])
        assert got in (COLS, COLS_H, COLS_R), f"not a multi-stage model: it plans columns {got}"
        self.h = 0 if got == COLS else 2                           # extra heading columns 4-5 in the network
        self.rel = got == COLS_R                                     # pelvis - ball, squashed, as the last two columns
        self.pin_move, self.pin_reach = float(pin_move), float(pin_reach)
        # in the last pin_last denoising steps the ball is released after pin_move_last m: a tap moves it ~0.1 m per
        # step, so with 0.3 m to the end the planned touch comes 0.2-0.3 s late and the ball jumps 0.3 m
        self.pin_last, self.pin_move_last, self.pin_reach_last = int(pin_last), float(pin_move_last), float(pin_reach_last)
        self.n_denoise, self._calls = int(ddim_steps), 0
        self._const = None
        self._pin_k, self._pin_calls = 1, 0
        self._end_templates(os.path.expanduser(str(self.dataset.dataset_config["data_path"])))

    def _end_templates(self, path):
        """Median last ball / pelvis per switching distance, relative to the goal (dribble -> kick) or the start ball
        (kick only), in the start ball -> goal direction; and the episode length against the dribbling distance."""
        from diffuser.datasets.ogb_dset.g1_soccer_dset import planner_file
        with np.load(planner_file(path)) as d:
            O, L, G = d["observations"], d["ep_length"], d["ep_goal"]
            src, thr, true_len = d["ep_source"], d["ep_switch_thr"], d["ep_length_true"]
        st = np.r_[0, np.cumsum(L)[:-1]]
        self.ends, rows, secs, lk = {}, {}, [], []
        for i in range(len(L)):
            x0, x1, g = O[st[i]], O[st[i] + L[i] - 1], G[i, :2]
            a = np.arctan2(*(g - x0[11:13])[::-1])
            dk = src[i] != "kick"
            ref = g if dk else x0[11:13]
            rows.setdefault(float(thr[i]) if dk else "kick", []).append(
                np.r_[_rot(x1[:2] - ref, -a), _rot(x1[11:13] - ref, -a), _rot(x1[3:5], -a), x1[55:58]])
            if dk:
                secs.append((np.linalg.norm(g - x0[11:13]) - thr[i], true_len[i] / 50))
            else:
                lk.append(true_len[i] / 50)
        self.ends = {k: np.median(v, 0) for k, v in rows.items()}                 # [6:9] = the last action in the data
        e, s = np.array(secs).T
        self.len_fit, self.kick_s = np.polyfit(e, s, 1), float(np.median(lk))

    def _apply_pin(self, x):
        if not torch.is_tensor(x) or x.ndim != 3:
            return x
        if self._const is not None:                                  # goal and switching distance are given, not planned
            x[..., 4 + self.h:7 + self.h] = self._const.to(x.device, x.dtype)
        late = self._calls // max(1, self._pin_k) >= self.n_denoise - self.pin_last
        self._calls += 1
        keep = self.pin_move, self.pin_reach
        if late:
            self.pin_move, self.pin_reach = self.pin_move_last, self.pin_reach_last
        Planner4D._apply_pin(self, x[..., :4])                       # in place on the pelvis / ball columns
        self.pin_move, self.pin_reach = keep
        return x

    def n_parts(self, dist, thr):
        s = self.kick_s if dist <= thr else float(np.polyval(self.len_fit, dist - thr))
        k = 1
        while k < self.max_comp and self.total_steps(k) / self.plan_hz < s:
            k += 1
        return k

    @torch.no_grad()
    def plan10(self, pelvis_xy, yaw, ball_xy, goal_xy, thr, ball_still=True, n_comp=0, act0=0):
        """World-frame candidates (n, H, 10) + info. thr: kick once the ball is this close to the goal (2..4 m);
        act0: the action running now (0 walk, 1 dribble, 2 kick), part of the start state."""
        p, b, g = (np.asarray(v, np.float64)[:2] for v in (pelvis_xy, ball_xy, goal_xy))
        b1, g1 = _rot(b - p, -yaw), _rot(g - p, -yaw)                # the model's frame: robot at (0, 0) facing +x
        dist = float(np.linalg.norm(g1 - b1))
        a = np.arctan2(*(g1 - b1)[::-1])
        far = dist > thr
        key = min((k for k in self.ends if k != "kick"), key=lambda k: abs(k - thr)) if far else "kick"
        e, ref = self.ends[key], (g1 if far else b1)
        h0, h1 = ([1.0, 0.0], _rot(e[4:6] / np.linalg.norm(e[4:6]), a)) if self.h else ([], [])
        s = np.r_[0, 0, b1, h0, g1, thr, np.eye(3)[act0]].astype(np.float32)
        end = np.r_[ref + _rot(e[:2], a), ref + _rot(e[2:4], a), h1, g1, thr, e[6:9]].astype(np.float32)
        if self.rel:
            s, end = (np.r_[v, squash(v[0:2] - v[2:4])].astype(np.float32) for v in (s, end))
        nm = self.normalizer.normalizers["observations"]
        z = 2 * (np.stack([s, end]) - nm.mins) / (nm.maxs - nm.mins) - 1
        if np.abs(z).max() > 1 + OUT_OF_RANGE_TOL:
            raise ValueError(f"start / end outside the training range: columns {np.unique(np.where(np.abs(z) > 1.1)[1])}")
        k = int(n_comp) or self.n_parts(dist, thr)
        self.policy.n_comp = k
        self._pin_k, self._pin_calls, self._calls = k, 0, 0
        self._const = torch.tensor(z[0, 4 + self.h:7 + self.h], dtype=torch.float32)
        self._pin_target = torch.tensor(z[0, 2:4], dtype=torch.float32) if self.pin_ball and ball_still else None
        try:
            out = self.policy.gen_cond_stgl(dict(st_gl=np.stack([s, end])[:, None, :]), b_s=self.n_samples)
        finally:
            self._pin_target = self._const = None
        # the last step is the end state we imposed, not a prediction: at 40k steps the ball jumps 0.65 m to reach it
        c = np.array(out.trajs_list_topn_bl, dtype=np.float32)[:, :-1]
        if self.rel:                                                 # near the ball the relative columns are the precise ones
            c[..., :2] = near_pelvis(c[..., :2], c[..., 2:4], c[..., -2:])
            c = c[..., :-2]
        head = None
        if self.h:
            head = _rot(c[..., 4:6], yaw).astype(np.float32)
            head /= np.maximum(np.linalg.norm(head, axis=-1, keepdims=True), 1e-6)
            c = np.delete(c, (4, 5), axis=-1)
        for q in (PEL, BALL, GOAL):
            c[..., q] = _rot(c[..., q], yaw) + p
        return c, dict(n_comp=k, dist=dist, heading=head)
