"""
Soccer V7 kick guidance.

Training-free energy guidance that shapes the *last* CompDiffuser component into
an explicit kick instead of an escort:

    fixed contact time -> impulse -> ball travels to goal -> ant ends behind ball

The energy is a hand-written differentiable cost on the clean-trajectory
estimate x0. There is no classifier and no extra training; the only gradient is
the one taken through the energy itself (the denoiser output is detached). This
is distinct from the classifier-free guidance the model already uses for the
start/goal condition via `condition_guidance_w`.

Everything is opt-in through SOCCER_V7_* environment variables and is inert
unless SOCCER_V7_KICK_GUIDANCE=1.

Ball velocity
-------------
When the planning state includes the ball's xy velocity (obs dims 36,37 of the
42-D antsoccer observation), the energy additionally requires a real impulse:
the ball must be slow before contact, fast along the goal direction just after,
and must gain speed across contact. Those terms are skipped automatically when
the state has no velocity dimensions, so the same code runs on a 17-D model.
"""

import os

import numpy as np
import torch
import torch.nn.functional as F


## Index of the ball xy / ball xy-velocity inside the raw 42-D antsoccer obs.
ANTSOCCER_ANT_XY_OBS_DIMS = (0, 1)
ANTSOCCER_BALL_XY_OBS_DIMS = (15, 16)
ANTSOCCER_BALL_VEL_OBS_DIMS = (36, 37)


def _env_flag(name, default='0'):
    return os.environ.get(name, default) == '1'


def _env_float(name, default):
    return float(os.environ.get(name, str(default)))


def _env_int(name, default):
    return int(os.environ.get(name, str(default)))


class V7Config:
    """All SOCCER_V7_* knobs, read once at model construction time."""

    def __init__(self):
        self.enabled = _env_flag('SOCCER_V7_KICK_GUIDANCE')
        self.debug = _env_flag('SOCCER_V7_DEBUG', '1')
        self.rerank = _env_flag('SOCCER_V7_RERANK', '1')

        ## hard terminal geometry, handled by the planner
        self.terminal_geometry = _env_flag('SOCCER_V7_TERMINAL_GEOMETRY')
        self.final_ant_ball_dist = _env_float('SOCCER_V7_FINAL_ANT_BALL_DIST', 1.5)

        ## fixed kick timing, counted backwards from the end of the component
        self.kick_window = _env_int('SOCCER_V7_KICK_WINDOW', 30)
        self.impulse_window = _env_int('SOCCER_V7_IMPULSE_WINDOW', 10)
        self.contact_pre_window = _env_int('SOCCER_V7_CONTACT_PRE_WINDOW', 5)

        ## position-based energy terms, all in raw MuJoCo units
        self.contact_scale = _env_float('SOCCER_V7_CONTACT_SCALE', 0.5)
        self.early_kick_margin = _env_float('SOCCER_V7_EARLY_KICK_MARGIN', 0.25)
        self.early_kick_scale = _env_float('SOCCER_V7_EARLY_KICK_SCALE', 1.0)
        self.early_ball_min_progress = _env_float('SOCCER_V7_EARLY_BALL_MIN_PROGRESS', 0.30)
        self.early_ball_scale = _env_float('SOCCER_V7_EARLY_BALL_SCALE', 0.5)
        self.total_ball_min_progress = _env_float('SOCCER_V7_TOTAL_BALL_MIN_PROGRESS', 0.75)
        self.total_ball_scale = _env_float('SOCCER_V7_TOTAL_BALL_SCALE', 0.25)
        self.lateral_scale = _env_float('SOCCER_V7_LATERAL_SCALE', 0.10)

        ## separation window, ported from the V6 guidance: the terminal geometry
        ## only pins the *last* state, this keeps the ant off the ball
        ## throughout the post-contact window
        self.sep_min_dist = _env_float('SOCCER_V7_SEP_MIN_DIST', 1.0)
        self.sep_delay = _env_int('SOCCER_V7_SEP_DELAY', 3)
        self.sep_window = _env_int('SOCCER_V7_SEP_WINDOW', 0)  # 0 -> to the end of the kick
        self.sep_scale = _env_float('SOCCER_V7_SEP_SCALE', 0.25)

        ## velocity-based energy terms, active only when the state carries ball velocity
        self.vel_guidance = _env_flag('SOCCER_V7_VEL_GUIDANCE', '1')
        self.kick_speed_min = _env_float('SOCCER_V7_KICK_SPEED_MIN', 2.5)
        self.kick_speed_scale = _env_float('SOCCER_V7_KICK_SPEED_SCALE', 1.0)
        self.speed_gain_min = _env_float('SOCCER_V7_SPEED_GAIN_MIN', 2.0)
        self.speed_gain_scale = _env_float('SOCCER_V7_SPEED_GAIN_SCALE', 0.5)
        self.pre_ball_speed_max = _env_float('SOCCER_V7_PRE_BALL_SPEED_MAX', 0.5)
        self.pre_ball_speed_scale = _env_float('SOCCER_V7_PRE_BALL_SPEED_SCALE', 0.25)

        ## how the energy gradient is turned into a trajectory update
        ## 'const': fixed step in x0 space (guidance keeps its authority late in denoising)
        ## 'score': the original V7 schedule, step = beta_t / sqrt(alpha_bar_t)
        self.step_type = os.environ.get('SOCCER_V7_STEP_TYPE', 'const')
        self.step = _env_float('SOCCER_V7_STEP', 0.02)

        ## 'norm': per-sample L2 clip (default), 'elem': original element-wise clamp
        self.clip_type = os.environ.get('SOCCER_V7_CLIP_TYPE', 'norm')
        self.grad_max_norm = _env_float('SOCCER_V7_GRAD_MAX_NORM', 1.0)
        self.grad_clip = _env_float('SOCCER_V7_GRAD_CLIP', 0.10)

        if self.enabled:
            assert self.step_type in ('const', 'score'), self.step_type
            assert self.clip_type in ('norm', 'elem'), self.clip_type
            assert 1 <= self.impulse_window < self.kick_window
            assert 1 <= self.contact_pre_window <= self.kick_window

    def describe(self):
        keys = sorted(k for k in self.__dict__ if not k.startswith('_'))
        return ' '.join(f'{k}={getattr(self, k)}' for k in keys)


class V7Context:
    """Per-plan geometry and the affine map back to raw MuJoCo units.

    The diffusion model only ever sees normalized states, so the planner has to
    hand it `raw = offset + scale * normalized` together with the kick geometry
    for the episode.
    """

    def __init__(self, offset, scale, u, ball_goal, ant_goal,
                 ant_xy_idx, ball_xy_idx, ball_vel_idx):
        self.offset = offset              # (D,)   torch
        self.scale = scale                # (D,)   torch
        self.u = u                        # (B,2)  torch, unit ball->goal direction
        self.ball_goal = ball_goal        # (B,2)  torch, raw
        self.ant_goal = ant_goal          # (B,2)  torch, raw
        ## lists, so they index torch and numpy arrays the same way
        self.ant_xy_idx = list(ant_xy_idx)
        self.ball_xy_idx = list(ball_xy_idx)
        self.ball_vel_idx = list(ball_vel_idx) if ball_vel_idx is not None else None

    @property
    def has_velocity(self):
        return self.ball_vel_idx is not None

    def expand_to(self, batch_size):
        """Broadcast the per-problem vectors to the sampling batch size."""
        if self.u.shape[0] == batch_size:
            return self
        assert batch_size % self.u.shape[0] == 0, (batch_size, self.u.shape)
        n_rep = batch_size // self.u.shape[0]
        rep = lambda t: t.repeat_interleave(n_rep, dim=0)
        return V7Context(self.offset, self.scale, rep(self.u),
                         rep(self.ball_goal), rep(self.ant_goal),
                         self.ant_xy_idx, self.ball_xy_idx, self.ball_vel_idx)


def resolve_state_indices(obs_select_dim):
    """Locate ant xy / ball xy / ball velocity inside the planning state.

    `obs_select_dim` lists which of the 42 raw antsoccer obs dims the diffusion
    model plans over, so the planning-state index of e.g. ball x is just its
    position in that list. Returns None for ball velocity when it was not
    selected.
    """
    sel = list(obs_select_dim)

    def find(dims):
        if not all(d in sel for d in dims):
            return None
        return tuple(sel.index(d) for d in dims)

    ant_xy_idx = find(ANTSOCCER_ANT_XY_OBS_DIMS)
    ball_xy_idx = find(ANTSOCCER_BALL_XY_OBS_DIMS)
    ball_vel_idx = find(ANTSOCCER_BALL_VEL_OBS_DIMS)
    assert ant_xy_idx is not None and ball_xy_idx is not None, \
        f'V7 needs ant xy and ball xy in the planning state, got {obs_select_dim}'
    return ant_xy_idx, ball_xy_idx, ball_vel_idx


def normalizer_affine(normalizer, device):
    """`LimitsNormalizer` maps [min,max] to [-1,1], so raw = offset + scale * normed."""
    obs_nm = normalizer.normalizers['observations']
    mins = np.asarray(obs_nm.mins, dtype=np.float32)
    maxs = np.asarray(obs_nm.maxs, dtype=np.float32)
    offset = torch.tensor((maxs + mins) / 2.0, device=device)
    scale = torch.tensor((maxs - mins) / 2.0, device=device)
    return offset, scale


def kick_times(horizon, cfg):
    t_final = horizon - 1
    t_contact = t_final - cfg.kick_window
    t_impulse = t_contact + cfg.impulse_window
    assert 0 <= t_contact < t_impulse < t_final, (horizon, t_contact, t_impulse, t_final)
    return t_contact, t_impulse, t_final


class V7KickEnergy:
    """The V7 kick cost, shared by the sampler, the reranker and the metrics."""

    def __init__(self, cfg: V7Config):
        self.cfg = cfg

    def from_normalized(self, x0, ctx: V7Context):
        """x0: (B,H,D) normalized trajectory. Returns (scalar energy, diag)."""
        offset = ctx.offset.to(x0.dtype)
        scale = ctx.scale.to(x0.dtype)
        raw = offset[None, None, :] + scale[None, None, :] * x0

        ant = raw[:, :, ctx.ant_xy_idx]
        ball = raw[:, :, ctx.ball_xy_idx]
        ball_v = raw[:, :, ctx.ball_vel_idx] if ctx.has_velocity else None
        return self.from_raw(ant, ball, ball_v, ctx, ball_goal=ctx.ball_goal)

    def from_raw(self, ant, ball, ball_v, ctx: V7Context, ball_goal=None):
        """ant/ball: (B,H,2) raw MuJoCo xy. ball_v: (B,H,2) or None.

        `ball_goal` pins the end of the kick to the requested terminal instead
        of to the trajectory's own last state; the sampler passes it because the
        x0 estimate at t_final is unreliable early in denoising, the reranker
        leaves it None because it is scoring a finished trajectory.
        """
        cfg = self.cfg
        horizon = ant.shape[1]
        t_contact, t_impulse, t_final = kick_times(horizon, cfg)

        u = ctx.u.to(ant.dtype)                      # (B,2)
        ant_c, ball_c = ant[:, t_contact, :], ball[:, t_contact, :]
        ant_i, ball_i = ant[:, t_impulse, :], ball[:, t_impulse, :]
        ant_f = ant[:, t_final, :]
        ball_f = ball_goal.to(ant.dtype) if ball_goal is not None else ball[:, t_final, :]

        ## (1) the ant has to actually reach the ball by the fixed contact time,
        ## weighted so the pressure ramps up towards contact
        pre0 = max(0, t_contact - cfg.contact_pre_window + 1)
        n_pre = t_contact + 1 - pre0
        pre_dist2 = torch.sum((ant[:, pre0:t_contact + 1, :] - ball[:, pre0:t_contact + 1, :]) ** 2, dim=-1)
        w_pre = torch.linspace(1.0 / n_pre, 1.0, n_pre, device=ant.device, dtype=ant.dtype)[None, :]
        e_contact = (pre_dist2 * w_pre).sum(dim=1)

        ## (2) right after contact the ball must outrun the ant along u, and must
        ## move a minimum distance of its own so "ant walks backwards" cannot win
        ball_early_vec = ball_i - ball_c
        ant_early_vec = ant_i - ant_c
        ball_early = torch.sum(ball_early_vec * u, dim=-1)
        ant_early = torch.sum(ant_early_vec * u, dim=-1)
        early_kick_score = ball_early - ant_early

        e_early_kick = F.relu(cfg.early_kick_margin - early_kick_score) ** 2
        e_early_ball = F.relu(cfg.early_ball_min_progress - ball_early) ** 2

        ball_lateral_vec = ball_early_vec - ball_early[:, None] * u
        e_lateral = torch.sum(ball_lateral_vec ** 2, dim=-1)

        ## (3) over the whole post-contact window the ball must out-travel the ant
        ball_total = torch.sum((ball_f - ball_c) * u, dim=-1)
        ant_total = torch.sum((ant_f - ant_c) * u, dim=-1)
        total_kick_score = ball_total - ant_total
        e_total_ball = F.relu(cfg.total_ball_min_progress - ball_total) ** 2

        ## (3b) separation: the ant must stay off the ball for the whole
        ## post-contact window, not just at the pinned terminal state
        sep_start = min(t_contact + cfg.sep_delay, t_final)
        sep_end = t_final if cfg.sep_window <= 0 else min(sep_start + cfg.sep_window, t_final)
        if sep_end > sep_start and cfg.sep_scale > 0:
            sep_dist = torch.linalg.norm(
                ant[:, sep_start:sep_end, :] - ball[:, sep_start:sep_end, :], dim=-1)
            e_sep = (F.relu(cfg.sep_min_dist - sep_dist) ** 2).sum(dim=1)
            mean_sep_dist = sep_dist.mean(dim=1)
        else:
            e_sep = torch.zeros_like(e_contact)
            mean_sep_dist = torch.zeros_like(e_contact)

        total = (cfg.contact_scale * e_contact
                 + cfg.early_kick_scale * e_early_kick
                 + cfg.early_ball_scale * e_early_ball
                 + cfg.total_ball_scale * e_total_ball
                 + cfg.lateral_scale * e_lateral
                 + cfg.sep_scale * e_sep)

        diag = dict(
            mean_sep_dist=mean_sep_dist,
            e_sep=e_sep,
            contact_dist=torch.linalg.norm(ant_c - ball_c, dim=-1),
            ball_early=ball_early,
            ant_early=ant_early,
            early_kick_score=early_kick_score,
            ball_total=ball_total,
            ant_total=ant_total,
            total_kick_score=total_kick_score,
            ball_lateral=torch.linalg.norm(ball_lateral_vec, dim=-1),
            final_gap=torch.linalg.norm(ant_f - ball_f, dim=-1),
            e_contact=e_contact,
            e_early_kick=e_early_kick,
            e_early_ball=e_early_ball,
            e_total_ball=e_total_ball,
            e_lateral=e_lateral,
        )

        ## (4) velocity terms: a displacement-only objective is satisfied by the
        ## ant carrying the ball, an impulse is not
        if ball_v is not None and cfg.vel_guidance:
            v_c = ball_v[:, t_contact, :]
            v_i = ball_v[:, t_impulse, :]
            speed_c = torch.linalg.norm(v_c, dim=-1)
            speed_i = torch.linalg.norm(v_i, dim=-1)
            v_i_fwd = torch.sum(v_i * u, dim=-1)
            speed_gain = speed_i - speed_c

            e_kick_speed = F.relu(cfg.kick_speed_min - v_i_fwd) ** 2
            e_speed_gain = F.relu(cfg.speed_gain_min - speed_gain) ** 2
            e_pre_speed = F.relu(speed_c - cfg.pre_ball_speed_max) ** 2

            total = (total
                     + cfg.kick_speed_scale * e_kick_speed
                     + cfg.speed_gain_scale * e_speed_gain
                     + cfg.pre_ball_speed_scale * e_pre_speed)

            diag.update(
                ball_speed_contact=speed_c,
                ball_speed_impulse=speed_i,
                ball_vel_forward=v_i_fwd,
                ball_speed_gain=speed_gain,
                e_kick_speed=e_kick_speed,
                e_speed_gain=e_speed_gain,
                e_pre_speed=e_pre_speed,
            )

        diag['energy'] = total
        return total.sum(), diag

    def grad_wrt_x0(self, x0, ctx: V7Context):
        """Energy gradient w.r.t. the clean estimate, with the endpoints frozen."""
        cfg = self.cfg
        with torch.enable_grad():
            x0_leaf = x0.detach().clone().requires_grad_(True)
            energy, diag = self.from_normalized(x0_leaf, ctx)
            grad = torch.autograd.grad(energy, x0_leaf)[0]

        grad = grad.detach().clone()
        ## start and goal are hard inpainting conditions; never fight them
        grad[:, 0, :] = 0.0
        grad[:, -1, :] = 0.0

        raw_norm = torch.linalg.norm(grad.reshape(grad.shape[0], -1), dim=-1)
        if cfg.clip_type == 'elem':
            grad = torch.clamp(grad, -cfg.grad_clip, cfg.grad_clip)
        else:
            denom = torch.clamp(raw_norm / cfg.grad_max_norm, min=1.0)
            grad = grad / denom[:, None, None]

        diag = {k: v.detach() for k, v in diag.items()}
        diag['grad_raw_norm'] = raw_norm
        diag['grad_norm'] = torch.linalg.norm(grad.reshape(grad.shape[0], -1), dim=-1)
        return grad, diag


def format_diag(diag, sample_idx=0, prefix='[Soccer V7 Guidance]'):
    parts = [prefix]
    for k in sorted(diag.keys()):
        v = diag[k]
        parts.append(f'{k}={float(v[sample_idx]):.4f}')
    return ' '.join(parts)
