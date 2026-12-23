"""MLP input/target construction. One numpy implementation, used for training (vectorised
over millions of samples) and at inference (one sample per step), so the two cannot drift.

Per 10 Hz step t of a sequence x (T, 53):

  inputs
    proprio(x[t])            34   pelvis z, roll, pitch, 29 joints, 2 contact flags
    proprio(x[t-1])          34   gives joint velocities
    4D window, egocentric    4*(P+1+F)   pelvis xy and ball xy at t-P .. t+F,
                                         frame: origin = pelvis xy at t, x axis = heading at t
                             (6D plans, plan_dim=6: + planned heading cos/sin of each row, relative to the
                              heading at t -> 6*(P+1+F); the rollout then takes its heading from the plan)
    [kick marker]            P+1+F  optional: 1 at the window row that is the plan's kick step
                                    (kick_step on the 4D ball, the same rule in training and inference)
    [foot one-hot]           2    optional: which foot kicks (left, right)
  targets
    rest(x[t+1 .. t+K])      36*K  see state4d.rest_of (heading relative to heading at t)

The current heading is not part of the 4D plan: during a rollout it comes from the MLP's own
previous dyaw predictions (and at t=0 from the measured start state).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from g1_4d.state4d import IDX_4D, PLAN_HZ, PROPRIO_DIM, REST_DIM, proprio_of, rest_of, rot2, yaw_of  # noqa: F401


@dataclass
class FeatCfg:
    past: int = 5          # P
    future: int = 20       # F (2 s at 10 Hz: backswing starts ~0.5-1 s before contact)
    k_out: int = 5         # K predicted steps
    use_foot: bool = False
    front_pad: int = 10    # standing frames padded before each sequence
    kick_marker: bool = False  # add a one-hot "kick happens at this window row" input (P+1+F dims)
    # which step the marker marks: "kick_step", "touch" (ball moved 5 cm) or "touches" (every touch: dribble -> kick)
    marker_at: str = "kick_step"
    plan_dim: int = 4      # 4 = pelvis xy + ball xy; 6 = + pelvis heading cos, sin (53D columns 3, 4)

    def to_dict(self):
        return asdict(self)

    @property
    def win(self):
        return self.past + 1 + self.future

    @property
    def in_dim(self):
        return (2 * PROPRIO_DIM + self.plan_dim * self.win + (self.win if self.kick_marker else 0)
                + (2 if self.use_foot else 0))

    @property
    def out_dim(self):
        return REST_DIM * self.k_out


def kick_step(ball_xy: np.ndarray, pelvis_xy: np.ndarray | None = None, hz: float = PLAN_HZ,
              min_move: float = 0.20, ahead_s: float = 0.5, still_before: float = 0.15, near: float = 0.8) -> int:
    """First step t where the planned ball starts a sustained move (a kick), robust to planner jitter:
      - it moves >= min_move m over the next ahead_s seconds,
      - it moved < still_before m over the 0.3 s before t,
      - the robot's pelvis is within `near` m of the ball (a foot can reach it).
    -1 if the plan never kicks. (A diffusion plan's ball wobbles by a few cm per step, so a one-step
    speed test fires on noise: the first version of this rule put the touch at step 0.)"""
    b = np.asarray(ball_xy, np.float64)
    n, k_ahead = len(b), max(1, int(round(ahead_s * hz)))
    for t in range(3, n - 1):
        fwd = np.linalg.norm(b[min(n - 1, t + k_ahead)] - b[t])
        back = np.linalg.norm(b[t] - b[t - 3])
        close = pelvis_xy is None or np.linalg.norm(np.asarray(pelvis_xy)[t] - b[t]) <= near
        if fwd >= min_move and back < still_before and close:
            return t
    return -1


def touch_step(ball_xy: np.ndarray, pelvis_xy: np.ndarray | None = None, start_move: float = 0.05) -> int:
    """The touch of a kick: first step at/after kick_step where the ball has moved start_move m from where it
    lay. kick_step fires ~0.3-0.5 s earlier and that lead depends on how the ball starts moving (gradual in
    the recordings, sudden in pinned diffusion plans), so the touch is the better anchor. -1 if no kick."""
    b = np.asarray(ball_xy, np.float64)
    k = kick_step(b, pelvis_xy)
    if k < 0:
        return -1
    moved = np.flatnonzero(np.linalg.norm(b[k:] - b[k], axis=1) > start_move)
    return k + int(moved[0]) if len(moved) else k


def touch_steps(ball_xy: np.ndarray, pelvis_xy: np.ndarray, hz: float = PLAN_HZ, gain: float = 0.25, near: float = 0.8,
                gap: int = 6, w: int = 2) -> list[int]:
    """Every touch of a plan: the ball gains >= gain m/s (mean over w steps after against before) while the pelvis is
    within near m; one touch (the largest gain) per burst of gap steps. On recorded episodes it finds 96% of the hits
    (dribbling; 92% in single kicks), 96% of what it finds is one, and it is 0.1 s late (0.06-0.16 s)."""
    b, p = np.asarray(ball_xy, np.float64), np.asarray(pelvis_xy, np.float64)
    n, cand = len(b), []
    for t in range(1, n - 1):
        t1, t0 = min(n - 1, t + w), max(0, t - w)
        g = (np.linalg.norm(b[t1] - b[t]) / (t1 - t) - np.linalg.norm(b[t] - b[t0]) / (t - t0)) * hz
        if g >= gain and np.linalg.norm(p[t] - b[t]) <= near:
            cand.append((t, g))
    out, i = [], 0
    while i < len(cand):
        j = i
        while j + 1 < len(cand) and cand[j + 1][0] - cand[i][0] < gap:
            j += 1
        out.append(max(cand[i:j + 1], key=lambda c: c[1])[0])
        i = j + 1
    return out


def marker_steps(cfg: "FeatCfg", ball_xy: np.ndarray, pelvis_xy: np.ndarray) -> list[int]:
    """Steps the marker marks: all touches, or the single kick step of the older models."""
    if cfg.marker_at == "touches":
        return touch_steps(ball_xy, pelvis_xy)
    k = marker_step(cfg, ball_xy, pelvis_xy)
    return [k] if k >= 0 else []


def marker_step(cfg: "FeatCfg", ball_xy: np.ndarray, pelvis_xy: np.ndarray) -> int:
    return touch_step(ball_xy, pelvis_xy) if cfg.marker_at == "touch" else kick_step(ball_xy, pelvis_xy)


def plan_cols(cfg: "FeatCfg") -> tuple:
    """53D columns that form the plan: IDX_4D, + heading cos/sin for 6D plans."""
    return tuple(IDX_4D) + ((3, 4) if cfg.plan_dim == 6 else ())


def ego_window(z_win: np.ndarray, origin: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    """z_win (N, W, 4|6) world -> (N, W*4|6) egocentric (pelvis xy, ball xy[, heading cos/sin relative to yaw])."""
    z_win = np.asarray(z_win, np.float32)
    c, s = np.cos(yaw).astype(np.float32), np.sin(yaw).astype(np.float32)
    # R(-yaw) applied to row vectors: [x, y] -> [c x + s y, -s x + c y]
    out = np.empty_like(z_win)
    for a in (0, 2):
        dx = z_win[..., a] - origin[:, None, 0]
        dy = z_win[..., a + 1] - origin[:, None, 1]
        out[..., a] = c[:, None] * dx + s[:, None] * dy
        out[..., a + 1] = -s[:, None] * dx + c[:, None] * dy
    if z_win.shape[-1] == 6:                        # planned heading, relative to the heading at t
        hc, hs = z_win[..., 4], z_win[..., 5]
        out[..., 4] = hc * c[:, None] + hs * s[:, None]     # cos(h - yaw)
        out[..., 5] = hs * c[:, None] - hc * s[:, None]     # sin(h - yaw)
    return out.reshape(len(z_win), -1)


def pad_sequence(x: np.ndarray, cfg: FeatCfg) -> np.ndarray:
    """Front pad with the first state (standing), end pad with the last one (F + K steps)."""
    x = np.asarray(x, np.float32)
    front = np.repeat(x[:1], cfg.front_pad, axis=0)
    back = np.repeat(x[-1:], cfg.future + cfg.k_out, axis=0)
    return np.concatenate([front, x, back])


def sequence_samples(x: np.ndarray, cfg: FeatCfg, foot: int = -1):
    """All (input, target) pairs of one 10 Hz sequence x (T, 53). Returns X (N, in), Y (N, out), t_index (N,).

    Steps t run over the real sequence and the front padding after the first `past` frames
    (so the model also learns to start from standing)."""
    xp = pad_sequence(x, cfg)
    T = len(x)
    t0 = max(1, cfg.past)
    ts = np.arange(t0, cfg.front_pad + T - 1)          # indices into xp, need t+1 inside real data or end pad
    z = xp[:, list(plan_cols(cfg))]
    win_idx = ts[:, None] + np.arange(-cfg.past, cfg.future + 1)[None, :]
    yaw = yaw_of(xp[ts])
    origin = xp[ts][:, :2]
    parts = [proprio_of(xp[ts]), proprio_of(xp[ts - 1]), ego_window(z[win_idx], origin, yaw)]
    if cfg.kick_marker:
        ks = np.array(marker_steps(cfg, x[:, 11:13], x[:, 0:2]), int) + cfg.front_pad
        parts.append(np.isin(win_idx, ks).astype(np.float32))
    if cfg.use_foot:
        oh = np.zeros((len(ts), 2), np.float32)
        if foot in (0, 1):
            oh[:, foot] = 1.0
        parts.append(oh)
    X = np.concatenate(parts, axis=1).astype(np.float32)
    fut_idx = ts[:, None] + np.arange(1, cfg.k_out + 1)[None, :]
    Y = _rest_batch(xp, fut_idx, yaw)
    return X, Y.reshape(len(ts), -1).astype(np.float32), ts - cfg.front_pad


def _rest_batch(xp, fut_idx, yaw0):
    f = xp[fut_idx]                                     # (N, K, 53)
    N, K, _ = f.shape
    flat = f.reshape(N * K, -1)
    y = np.repeat(yaw0, K)
    out = np.zeros((N * K, REST_DIM), np.float32)
    # vectorised rest_of
    from g1_4d.state4d import (BASE_RP, DOF, LFOOT_CONTACT, PELVIS_Z, R_CONTACT, R_DOF, R_DYAW, R_PZ,
                               R_RP, RFOOT_CONTACT, wrap)
    dyaw = wrap(yaw_of(flat) - y)
    out[:, R_PZ] = flat[:, PELVIS_Z]
    out[:, R_DYAW] = np.stack([np.cos(dyaw), np.sin(dyaw)], -1)
    out[:, R_RP] = flat[:, BASE_RP]
    out[:, R_DOF] = flat[:, DOF]
    out[:, R_CONTACT] = flat[:, [LFOOT_CONTACT, RFOOT_CONTACT]]
    return out.reshape(N, K, REST_DIM)


def step_input(cur: np.ndarray, prev: np.ndarray, z_world_win: np.ndarray, cfg: FeatCfg, foot: int = -1,
               kick_row=-1):
    """Single inference input. cur/prev (53,), z_world_win (W, 4); kick_row = window row(s) of the marker (int or list,
    rows outside the window are ignored)."""
    yaw = np.array([yaw_of(cur)], np.float32)
    parts = [proprio_of(cur)[None], proprio_of(prev)[None],
             ego_window(z_world_win[None], np.asarray(cur[:2], np.float32)[None], yaw)]
    if cfg.kick_marker:
        m = np.zeros((1, cfg.win), np.float32)
        for r in np.atleast_1d(kick_row).astype(int):
            if 0 <= r < cfg.win:
                m[0, r] = 1.0
        parts.append(m)
    if cfg.use_foot:
        oh = np.zeros((1, 2), np.float32)
        if foot in (0, 1):
            oh[0, foot] = 1.0
        parts.append(oh)
    return np.concatenate(parts, axis=1)[0]


__all__ = ["FeatCfg", "plan_cols", "kick_step", "touch_step", "touch_steps", "marker_step", "marker_steps", "sequence_samples", "step_input", "pad_sequence", "ego_window", "rot2"]
