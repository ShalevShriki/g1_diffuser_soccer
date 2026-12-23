"""4D plan -> 53D whole-body plan, by rolling the reference MLP forward at 10 Hz.

Runs with numpy only (+ mujoco for the ankle channels), so it works in the OmniContact env
and in the planner server.

    exp = Expander("runs/mlp_v1/mlp.npz")
    plan53 = exp.expand(plan4d, start53)        # plan4d (H, 4) world, start53 (53,)

The output feeds OmniContact_sim2sim/policy/omnicontact/DFgen_direct.plan_to_reference
exactly like a 53D diffusion plan. Channels:
    pelvis xy, ball xy  <- the 4D plan (unchanged)
    heading             <- start heading + the MLP's predicted heading changes
    pelvis z, roll, pitch, 29 joints, contacts <- MLP
    ankles              <- forward kinematics of the predicted pose (needs mujoco; zeros otherwise)
    ball z              <- start ball z;  ball vx, vy <- finite difference of the planned ball

contact_mode (Expander(..., contact_mode=...)):
    "mlp"   contact flags from the MLP (probability > contact_thresh)
    "plan"  contact flags from the 4D plan itself: the foot touches the ball at the first step where
            the planned ball gains speed (a kick); the foot is the ankle nearest the ball then. The MLP
            often never crosses 0.5 at the touch, and DFgen_direct rejects a plan without a touch
            (PROGRESS.md, "Result: right-foot-only vs both feet"). If the planned ball never gains speed
            (soft CFgen-style push), the MLP's flags are kept.
"""
from __future__ import annotations

import os

import numpy as np

from g1_4d.features import FeatCfg, kick_step, marker_step, marker_steps, plan_cols, step_input, touch_step, touch_steps  # noqa: F401
from g1_4d.mlp_model import NumpyMLP
from g1_4d.state4d import (BALL_POS, BALL_VEL, BASE_RP, DOF, FULL_DIM, IDX_4D, LANKLE, LFOOT_CONTACT,
                           PELVIS_XY, PELVIS_Z, PLAN_HZ, R_CONTACT, R_DOF, R_DYAW, R_PZ, R_RP, RANKLE,
                           REST_DIM, RFOOT_CONTACT, yaw_of)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G1_XML = os.path.join(HERE, "OmniContact_sim2sim", "g1_description", "g1_29dof.xml")


def quat_from_yaw_rp(yaw, roll, pitch):
    cy, sy = np.cos(0.5 * yaw), np.sin(0.5 * yaw)
    cp, sp = np.cos(0.5 * pitch), np.sin(0.5 * pitch)
    cr, sr = np.cos(0.5 * roll), np.sin(0.5 * roll)
    q = np.stack([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                  cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy], axis=-1)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


class AnkleFK:
    def __init__(self, xml=G1_XML):
        import mujoco
        self.mj = mujoco
        self.m = mujoco.MjModel.from_xml_path(xml)
        self.d = mujoco.MjData(self.m)
        self.la = self.m.body("left_ankle_pitch_link").id
        self.ra = self.m.body("right_ankle_pitch_link").id

    def __call__(self, full: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(T, 53) -> left, right ankle world positions (T, 3)."""
        full = np.asarray(full, np.float64)
        q = quat_from_yaw_rp(yaw_of(full), full[:, BASE_RP.start], full[:, BASE_RP.start + 1])
        la, ra = np.zeros((len(full), 3)), np.zeros((len(full), 3))
        for i, row in enumerate(full):
            self.d.qpos[:3] = [row[0], row[1], row[PELVIS_Z]]
            self.d.qpos[3:7] = q[i]
            self.d.qpos[7:36] = row[DOF]
            self.mj.mj_kinematics(self.m, self.d)
            la[i], ra[i] = self.d.xpos[self.la], self.d.xpos[self.ra]
        return la.astype(np.float32), ra.astype(np.float32)


class Expander:
    def __init__(self, npz_path: str, fk: bool = True, contact_thresh: float = 0.5, contact_mode: str = "mlp"):
        assert contact_mode in ("mlp", "plan"), contact_mode
        self.contact_mode = contact_mode
        self.net = NumpyMLP(npz_path)
        self.cfg = FeatCfg(**self.net.meta["feat"])
        self.cfg_plan_cols = plan_cols(self.cfg)   # 53D columns this MLP's plans have (4D or 6D)
        self.thr = float(contact_thresh)
        self.fk = None
        if fk:
            try:
                self.fk = AnkleFK()
            except Exception as e:  # noqa: BLE001
                print(f"[Expander] no ankle FK ({e}); ankle channels left at 0")

    def expand(self, plan4d: np.ndarray, start53: np.ndarray, prev53: np.ndarray | None = None,
               foot: int = -1, return_probs: bool = False):
        cfg = self.cfg
        z = np.asarray(plan4d, np.float32)
        assert z.shape[1] == cfg.plan_dim, f"plan has {z.shape[1]} columns, this MLP takes {cfg.plan_dim}D plans"
        H = len(z)
        heading_from_plan = cfg.plan_dim == 6
        if heading_from_plan:                     # unit-normalise the planned heading (diffusion output)
            z = z.copy()
            z[:, 4:6] /= np.maximum(np.linalg.norm(z[:, 4:6], axis=1, keepdims=True), 1e-6)
        s0 = np.asarray(start53, np.float32).copy()
        s0[PELVIS_XY] = z[0, 0:2]                 # the plan's first row is the start
        s0[BALL_POS.start:BALL_POS.start + 2] = z[0, 2:4]
        if heading_from_plan:
            s0[3:5] = z[0, 4:6]
        prev = s0.copy() if prev53 is None else np.asarray(prev53, np.float32)
        # pad the 4D plan like training: front with the first row, end with the last row
        zp = np.concatenate([np.repeat(z[:1], cfg.past, 0), z, np.repeat(z[-1:], cfg.future + 1, 0)])
        out = np.zeros((H, FULL_DIM), np.float32)
        probs = np.zeros((H, 2), np.float32)
        out[0] = s0
        probs[0] = s0[[LFOOT_CONTACT, RFOOT_CONTACT]]
        cur = s0
        marks = np.array(marker_steps(cfg, z[:, 2:4], z[:, 0:2]) if cfg.kick_marker else [], int)
        for t in range(H - 1):
            win = zp[t:t + cfg.win]               # rows t-P .. t+F
            x = step_input(cur, prev, win, cfg, foot,
                           kick_row=marks - (t - cfg.past))
            y = self.net(x[None])[0].reshape(cfg.k_out, REST_DIM)[0]
            nxt = np.zeros(FULL_DIM, np.float32)
            nxt[PELVIS_XY] = z[t + 1, 0:2]
            nxt[BALL_POS.start:BALL_POS.start + 2] = z[t + 1, 2:4]
            nxt[BALL_POS.start + 2] = s0[BALL_POS.start + 2]
            if heading_from_plan:                 # 6D: the plan says where the robot faces
                nxt[3], nxt[4] = z[t + 1, 4], z[t + 1, 5]
            else:                                 # 4D: integrate the MLP's own heading change
                yaw = float(yaw_of(cur)) + float(np.arctan2(y[R_DYAW.start + 1], y[R_DYAW.start]))
                nxt[3], nxt[4] = np.cos(yaw), np.sin(yaw)
            nxt[PELVIS_Z] = y[R_PZ]
            nxt[BASE_RP] = y[R_RP]
            nxt[DOF] = y[R_DOF]
            p = 1.0 / (1.0 + np.exp(-y[R_CONTACT]))
            probs[t + 1] = p
            nxt[[LFOOT_CONTACT, RFOOT_CONTACT]] = (p > self.thr).astype(np.float32)
            prev, cur = cur, nxt
            out[t + 1] = nxt
        ball = out[:, BALL_POS.start:BALL_POS.start + 2]
        vel = np.zeros_like(ball)
        vel[1:] = (ball[1:] - ball[:-1]) * PLAN_HZ
        vel[0] = s0[BALL_VEL]
        out[:, BALL_VEL] = vel
        if self.fk is not None:
            la, ra = self.fk(out)
            out[:, LANKLE], out[:, RANKLE] = la, ra
        out[:, 18:22] = 0.0                       # ankle velocities: unused by DFgen_direct
        if self.contact_mode == "plan":
            pc = plan_contacts_all(out) if cfg.marker_at == "touches" else plan_contacts(out)
            if pc.any():                          # the planned ball shows a kick: touch there
                out[:, [LFOOT_CONTACT, RFOOT_CONTACT]] = pc
            # else (soft push, ball barely moves in the plan): keep the MLP's own flags
        return (out, probs) if return_probs else out


def plan_contacts(full: np.ndarray, steps: int = 3, start_move: float = 0.05) -> np.ndarray:
    """(H, 53) plan with ankles filled -> (H, 2) left/right foot-ball contact from the planned ball motion.

    Time: the step where the planned ball has moved start_move m from where it lay at kick_step (the touch
    itself; kick_step fires ~0.5 s earlier). Foot: the ankle that comes closest to the ball from kick_step
    to a few steps after the touch (the swinging foot). v2 took the ankle nearest the ball AT kick_step:
    that is the planted foot during the backswing, so 97% of 4D plans touched with the wrong foot."""
    c = np.zeros((len(full), 2), np.float32)
    bxy = full[:, BALL_POS.start:BALL_POS.start + 2]
    k = kick_step(bxy, full[:, PELVIS_XY])
    if k < 0:
        return c
    m = touch_step(bxy, full[:, PELVIS_XY], start_move)
    ball = full[k, BALL_POS.start:BALL_POS.start + 3]
    w = slice(k, min(len(full), m + 4))
    dl = np.linalg.norm(full[w, LANKLE] - ball, axis=1).min()
    dr = np.linalg.norm(full[w, RANKLE] - ball, axis=1).min()
    c[m:m + steps, 0 if dl < dr else 1] = 1.0
    return c


def plan_contacts_all(full: np.ndarray, steps: int = 3) -> np.ndarray:
    """plan_contacts for plans with several touches: at every touch_steps step, the foot whose ankle comes closest to
    the ball from 0.5 s before to 0.3 s after."""
    c = np.zeros((len(full), 2), np.float32)
    for m in touch_steps(full[:, BALL_POS.start:BALL_POS.start + 2], full[:, PELVIS_XY]):
        k = max(0, m - 5)
        ball = full[max(0, m - 1), BALL_POS.start:BALL_POS.start + 3]
        w = slice(k, min(len(full), m + 4))
        dl = np.linalg.norm(full[w, LANKLE] - ball, axis=1).min()
        dr = np.linalg.norm(full[w, RANKLE] - ball, axis=1).min()
        c[m:m + steps, 0 if dl < dr else 1] = 1.0
    return c


__all__ = ["Expander", "AnkleFK", "IDX_4D", "kick_step", "plan_contacts"]
