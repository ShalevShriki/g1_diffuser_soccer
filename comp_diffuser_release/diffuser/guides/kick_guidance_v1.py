"""
Training-free trajectory guidance for short AntSoccer release / kick experiments.

Losses are computed in world coordinates after a differentiable Limits-style
unnormalization. Intended first use (17D):

  J = λ_Y |b_H - Y|^2
    + λ_a Σ_{t >= t_s} ReLU(r_Y - |a_t - Y|)^2

Ball-target guidance is often redundant when the planner already inpaints the
terminal ball XY; ant exclusion is the main term that can create separation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def ball_xy_indices_in_selected(obs_select_dim: Sequence[int]) -> Tuple[int, int]:
    """Return diffusion-coordinate indices for full-obs ball XY (15, 16)."""
    obs_select_dim = tuple(int(i) for i in obs_select_dim)
    try:
        return obs_select_dim.index(15), obs_select_dim.index(16)
    except ValueError as exc:
        raise ValueError(
            f"obs_select_dim={obs_select_dim} does not contain ball XY indices 15/16"
        ) from exc


def ant_xy_indices_in_selected(obs_select_dim: Sequence[int]) -> Tuple[int, int]:
    obs_select_dim = tuple(int(i) for i in obs_select_dim)
    try:
        return obs_select_dim.index(0), obs_select_dim.index(1)
    except ValueError as exc:
        raise ValueError(
            f"obs_select_dim={obs_select_dim} does not contain ant XY indices 0/1"
        ) from exc


def unnormalize_obs_torch(
    x_norm: torch.Tensor,
    mins: torch.Tensor,
    maxs: torch.Tensor,
) -> torch.Tensor:
    """Differentiable LimitsNormalizer.unnormalize for observations in [-1, 1]."""
    x = x_norm.clamp(-1.0, 1.0)
    x01 = (x + 1.0) * 0.5
    return x01 * (maxs - mins) + mins


@dataclass
class TrajGuidanceConfig:
    enabled: bool = False
    # World-frame ball target Y.
    point_y: Optional[np.ndarray] = None
    # Loss weights.
    lambda_ball: float = 1.0
    lambda_exclude: float = 1.0
    # Ant exclusion radius around Y.
    exclusion_radius: float = 1.5
    # If enabled, project late ant XY positions onto/outside the exclusion
    # circle after every denoising step. This is a hard plan-space constraint.
    hard_exclusion: bool = False
    # Small margin avoids numerical re-entry at exactly exclusion_radius.
    hard_exclusion_margin: float = 0.05
    # Apply exclusion only on the last fraction of the horizon.
    late_start_frac: float = 0.5
    # Gradient step size applied to the denoised / current sample.
    guidance_scale: float = 1.0
    # Optional: only guide after diffusion timestep falls below this value.
    # None means guide at every denoising step.
    max_diffusion_t: Optional[int] = None
    # Clip gradient norm before the update (None disables clipping).
    grad_clip_norm: Optional[float] = 10.0
    # Cap how far any single coordinate may move per denoising step, in *world*
    # units. A global norm clip is not enough once several terms are active:
    # their gradients concentrate on the 4 ant/ball dims and the step overshoots.
    # Stated in world units because normalized coordinates span the whole arena,
    # so the same normalized cap means a different physical distance per env.
    # None keeps the original A1-A3 behaviour.
    max_step_world: Optional[float] = None
    # Selected-observation normalizer stats (length = dfu_ndim).
    obs_mins: Optional[np.ndarray] = None
    obs_maxs: Optional[np.ndarray] = None
    ant_xy_idxs: Tuple[int, int] = (0, 1)
    ball_xy_idxs: Tuple[int, int] = (15, 16)
    # If True, also penalize |b_H - Y|; useful when terminal ball is not inpainted.
    use_ball_target_loss: bool = True

    # ---- Time-staggered release (A4) ----
    # Sampling denoises every compositional component with the same config, so
    # terminal/temporal terms must be restricted to the component that actually
    # ends at Y. Left False so A1-A3 keep their original behaviour.
    last_comp_only: bool = False
    # Fraction of the component horizon at which the ant releases the ball.
    release_frac: float = 0.6
    # World-frame release point R = Y - X * kick_direction, i.e. where the ant
    # stops and from which the ball travels on alone.
    release_point: Optional[np.ndarray] = None
    # Ant-ball distance that still counts as contact.
    contact_radius: float = 1.0
    # Ant must be touching the ball at the release step.
    lambda_release_contact: float = 0.0
    # The release must happen at R, not after the ant has escorted the ball to Y.
    lambda_release_pos: float = 0.0
    # Ant must stay parked at R once it has released.
    lambda_ant_freeze: float = 0.0
    # Ball must keep advancing toward Y after release.
    lambda_ball_progress: float = 0.0
    # Ball must still be rolling at the end of the horizon. Expressed as a
    # displacement over the last speed_window steps so it is robust to jitter.
    lambda_ball_speed: float = 0.0
    min_ball_speed: float = 0.02
    speed_window: int = 10

    # Extra bookkeeping (not required for sampling).
    extra: Dict = field(default_factory=dict)

    def release_timestep(self, horizon: int) -> int:
        return min(max(int(self.release_frac * horizon), 1), horizon - 2)

    def has_soft_terms(self) -> bool:
        """Whether any gradient-based term is active."""
        soft = (
            self.lambda_ball if self.use_ball_target_loss else 0.0,
            self.lambda_exclude,
            self.lambda_release_contact,
            self.lambda_release_pos,
            self.lambda_ant_freeze,
            self.lambda_ball_progress,
            self.lambda_ball_speed,
        )
        return any(float(v) != 0.0 for v in soft)


def compute_short_release_loss(
    traj_world: torch.Tensor,
    cfg: TrajGuidanceConfig,
) -> torch.Tensor:
    """
    traj_world: [B, H, D] unnormalized observations.
    """
    assert cfg.point_y is not None
    device = traj_world.device
    dtype = traj_world.dtype
    B, H, _ = traj_world.shape

    point_y = torch.as_tensor(cfg.point_y, device=device, dtype=dtype).view(1, 1, 2)
    ax0, ax1 = cfg.ant_xy_idxs
    bx0, bx1 = cfg.ball_xy_idxs

    ant_xy = traj_world[..., [ax0, ax1]]
    ball_xy = traj_world[..., [bx0, bx1]]

    loss = traj_world.new_zeros(())

    if cfg.use_ball_target_loss and cfg.lambda_ball != 0:
        ball_err = ball_xy[:, -1, :] - point_y[:, 0, :]
        loss = loss + cfg.lambda_ball * (ball_err ** 2).sum(dim=-1).mean()

    if cfg.lambda_exclude != 0:
        t0 = int(cfg.late_start_frac * H)
        t0 = min(max(t0, 0), H - 1)
        ant_late = ant_xy[:, t0:, :]
        dist = torch.linalg.norm(ant_late - point_y, dim=-1)
        penet = F.relu(cfg.exclusion_radius - dist)
        # Extra weight on the terminal ant pose so the endpoint cannot sit on Y.
        loss = loss + cfg.lambda_exclude * (penet ** 2).mean()
        ant_end_dist = torch.linalg.norm(ant_xy[:, -1, :] - point_y[:, 0, :], dim=-1)
        end_penet = F.relu(cfg.exclusion_radius - ant_end_dist)
        loss = loss + (2.0 * cfg.lambda_exclude) * (end_penet ** 2).mean()

    return loss


def compute_temporal_release_loss(
    traj_world: torch.Tensor,
    cfg: TrajGuidanceConfig,
) -> torch.Tensor:
    """
    Time-staggered kick structure.

    A pair of endpoints X apart is satisfied by "escort the ball to Y, then walk
    away", which never requires the ball to move on its own. These terms add the
    missing ordering: contact at t_rel while the ball is still short of Y, then
    the ant parks at R while the ball covers the remaining X alone.

    traj_world: [B, H, D] unnormalized observations.
    """
    device = traj_world.device
    dtype = traj_world.dtype
    B, H, _ = traj_world.shape

    loss = traj_world.new_zeros(())
    if H < 4 or cfg.point_y is None:
        return loss

    ax0, ax1 = cfg.ant_xy_idxs
    bx0, bx1 = cfg.ball_xy_idxs
    ant_xy = traj_world[..., [ax0, ax1]]
    ball_xy = traj_world[..., [bx0, bx1]]

    point_y = torch.as_tensor(cfg.point_y, device=device, dtype=dtype).view(1, 2)
    if cfg.release_point is not None:
        rel_pt = torch.as_tensor(cfg.release_point, device=device, dtype=dtype).view(1, 2)
    else:
        rel_pt = point_y

    t_rel = cfg.release_timestep(H)

    if cfg.lambda_release_contact != 0:
        gap = torch.linalg.norm(ant_xy[:, t_rel, :] - ball_xy[:, t_rel, :], dim=-1)
        loss = loss + cfg.lambda_release_contact * (F.relu(gap - cfg.contact_radius) ** 2).mean()

    if cfg.lambda_release_pos != 0:
        loss = loss + cfg.lambda_release_pos * ((ball_xy[:, t_rel, :] - rel_pt) ** 2).sum(dim=-1).mean()

    if cfg.lambda_ant_freeze != 0:
        drift = ant_xy[:, t_rel:, :] - rel_pt.view(1, 1, 2)
        loss = loss + cfg.lambda_ant_freeze * (drift ** 2).sum(dim=-1).mean()

    if cfg.lambda_ball_progress != 0:
        kick_dir = point_y - rel_pt
        kick_dir = kick_dir / torch.linalg.vector_norm(kick_dir, dim=-1, keepdim=True).clamp_min(1e-8)
        step = ball_xy[:, t_rel + 1:, :] - ball_xy[:, t_rel:-1, :]
        progress = (step * kick_dir.view(1, 1, 2)).sum(dim=-1)
        loss = loss + cfg.lambda_ball_progress * (F.relu(-progress) ** 2).mean()

    if cfg.lambda_ball_speed != 0:
        win = min(max(int(cfg.speed_window), 1), H - 1)
        end_disp = torch.linalg.norm(ball_xy[:, -1, :] - ball_xy[:, -1 - win, :], dim=-1)
        min_disp = float(cfg.min_ball_speed) * win
        loss = loss + cfg.lambda_ball_speed * (F.relu(min_disp - end_disp) ** 2).mean()

    return loss


def project_hard_ant_exclusion(
    traj_norm: torch.Tensor,
    cfg: TrajGuidanceConfig,
) -> torch.Tensor:
    """Project late ant XY positions outside the world-frame exclusion circle."""
    if not cfg.hard_exclusion:
        return traj_norm
    if cfg.obs_mins is None or cfg.obs_maxs is None or cfg.point_y is None:
        return traj_norm

    mins = torch.as_tensor(cfg.obs_mins, device=traj_norm.device, dtype=traj_norm.dtype)
    maxs = torch.as_tensor(cfg.obs_maxs, device=traj_norm.device, dtype=traj_norm.dtype)
    world = unnormalize_obs_torch(traj_norm.detach(), mins, maxs)
    _, horizon, _ = world.shape
    t0 = min(max(int(cfg.late_start_frac * horizon), 0), horizon - 1)

    point_y = torch.as_tensor(
        cfg.point_y, device=world.device, dtype=world.dtype
    ).view(1, 1, 2)
    ant_idxs = list(cfg.ant_xy_idxs)
    ant_late = world[:, t0:, ant_idxs]
    delta = ant_late - point_y
    dist = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
    min_dist = float(cfg.exclusion_radius + cfg.hard_exclusion_margin)

    # An exactly centered ant has no radial direction. Use the direction from
    # the preceding pose when possible, then a deterministic +x fallback.
    fallback = torch.zeros_like(delta)
    fallback[..., 0] = 1.0
    if t0 > 0:
        prior = world[:, t0 - 1:t0, ant_idxs] - point_y
        prior_norm = torch.linalg.vector_norm(prior, dim=-1, keepdim=True)
        prior_dir = prior / prior_norm.clamp_min(1e-8)
        fallback = torch.where((prior_norm > 1e-8).expand_as(fallback), prior_dir.expand_as(fallback), fallback)

    direction = delta / dist.clamp_min(1e-8)
    direction = torch.where((dist > 1e-8).expand_as(delta), direction, fallback)
    projected = point_y + direction * min_dist
    ant_late = torch.where((dist < min_dist).expand_as(delta), projected, ant_late)
    world[:, t0:, ant_idxs] = ant_late

    # LimitsNormalizer world -> [-1, 1].
    denom = (maxs - mins).clamp_min(1e-8)
    return (2.0 * (world - mins) / denom - 1.0).clamp(-1.0, 1.0).detach()


def apply_traj_guidance(
    traj_norm: torch.Tensor,
    cfg: TrajGuidanceConfig,
    diffusion_t: Optional[int] = None,
    comp_idx: Optional[int] = None,
    n_comp: Optional[int] = None,
) -> torch.Tensor:
    """
    One gradient descent step on a normalized trajectory sample.

    traj_norm: [B, H, D] in normalized space, may be under @torch.no_grad parent.
    Returns a detached tensor of the same shape.
    """
    if cfg is None or not cfg.enabled:
        return traj_norm

    if diffusion_t is not None and cfg.max_diffusion_t is not None:
        if int(diffusion_t) > int(cfg.max_diffusion_t):
            return traj_norm

    if cfg.obs_mins is None or cfg.obs_maxs is None or cfg.point_y is None:
        return traj_norm

    if cfg.last_comp_only and comp_idx is not None and n_comp is not None:
        if int(comp_idx) != int(n_comp) - 1:
            return traj_norm

    # A hard-only run needs no gradient computation.
    if cfg.hard_exclusion and not cfg.has_soft_terms():
        return project_hard_ant_exclusion(traj_norm, cfg)

    mins = torch.as_tensor(cfg.obs_mins, device=traj_norm.device, dtype=traj_norm.dtype)
    maxs = torch.as_tensor(cfg.obs_maxs, device=traj_norm.device, dtype=traj_norm.dtype)

    # ddim_p_sample / p_sample run under @torch.no_grad(); re-enable grads only here.
    with torch.enable_grad():
        guided = traj_norm.detach().requires_grad_(True)
        traj_world = unnormalize_obs_torch(guided, mins, maxs)
        loss = compute_short_release_loss(traj_world, cfg) \
            + compute_temporal_release_loss(traj_world, cfg)

        if not torch.is_tensor(loss) or not loss.requires_grad:
            return traj_norm.detach()

        grad = torch.autograd.grad(
            loss,
            guided,
            retain_graph=False,
            create_graph=False,
            allow_unused=False,
        )[0]

    if grad is None:
        return traj_norm.detach()

    if cfg.grad_clip_norm is not None and cfg.grad_clip_norm > 0:
        grad_norm = torch.linalg.vector_norm(grad)
        if torch.isfinite(grad_norm) and grad_norm > cfg.grad_clip_norm:
            grad = grad * (cfg.grad_clip_norm / (grad_norm + 1e-8))

    step = cfg.guidance_scale * grad.detach()
    if cfg.max_step_world is not None and cfg.max_step_world > 0:
        half_range = ((maxs - mins) * 0.5).clamp_min(1e-8)
        world_step = (step.abs() * half_range).amax()
        if torch.isfinite(world_step) and world_step > cfg.max_step_world:
            step = step * (cfg.max_step_world / (world_step + 1e-8))

    out = (guided.detach() - step).detach()
    out = out.clamp(-1.0, 1.0)
    return project_hard_ant_exclusion(out, cfg)


def build_setup_goal_obs(
    start_obs: np.ndarray,
    ball_target_xy: np.ndarray,
    setup_radius: float = 2.5,
    obs_select_dim: Optional[Sequence[int]] = None,
    exclusion_radius: Optional[float] = None,
    zero_terminal_ball_vel: bool = True,
) -> np.ndarray:
    """
    Build a diffusion goal observation for a short release:

    - ball XY -> Y
    - ant XY -> behind the ball relative to the kick direction
    - remaining selected dims copied from start (or from start's selected slice)

    If exclusion_radius is given, setup_radius is raised so the setup ant pose
    lies strictly outside the exclusion zone around Y.
    """
    if exclusion_radius is not None:
        setup_radius = max(float(setup_radius), float(exclusion_radius) + 0.5)

    start_obs = np.asarray(start_obs, dtype=np.float32).copy()
    ball_target_xy = np.asarray(ball_target_xy, dtype=np.float32).reshape(2)

    if obs_select_dim is None:
        goal = start_obs.copy()
        ball_xy = start_obs[15:17]
        direction = ball_target_xy - ball_xy
        norm = float(np.linalg.norm(direction)) + 1e-8
        direction = direction / norm
        goal[15:17] = ball_target_xy
        goal[0:2] = ball_target_xy - setup_radius * direction
        # Prefer a stopped ball at the terminal target when velocity dims exist.
        # A time-staggered release wants the opposite, so it opts out.
        if goal.shape[-1] >= 38 and zero_terminal_ball_vel:
            goal[36:38] = 0.0
        return goal

    obs_select_dim = tuple(int(i) for i in obs_select_dim)
    if start_obs.shape[-1] == len(obs_select_dim):
        selected = start_obs.copy()
        # Need full indices for ball/ant only through selected mapping.
        ax0, ax1 = ant_xy_indices_in_selected(obs_select_dim)
        bx0, bx1 = ball_xy_indices_in_selected(obs_select_dim)
        ball_xy = selected[[bx0, bx1]]
        direction = ball_target_xy - ball_xy
        norm = float(np.linalg.norm(direction)) + 1e-8
        direction = direction / norm
        selected[[bx0, bx1]] = ball_target_xy
        selected[[ax0, ax1]] = ball_target_xy - setup_radius * direction
        # Zero planned terminal ball velocity if present in the selected state.
        if zero_terminal_ball_vel and 36 in obs_select_dim and 37 in obs_select_dim:
            selected[obs_select_dim.index(36)] = 0.0
            selected[obs_select_dim.index(37)] = 0.0
        return selected

    # Full observation -> selected goal.
    goal_full = build_setup_goal_obs(
        start_obs,
        ball_target_xy,
        setup_radius,
        obs_select_dim=None,
        exclusion_radius=exclusion_radius,
        zero_terminal_ball_vel=zero_terminal_ball_vel,
    )
    return goal_full[list(obs_select_dim)].astype(np.float32)


def last_contact_timestep(
    ant_xy: np.ndarray,
    ball_xy: np.ndarray,
    contact_radius: float = 1.0,
) -> int:
    """Last timestep where ant-ball distance <= contact_radius. -1 if never."""
    dists = np.linalg.norm(ant_xy - ball_xy, axis=-1)
    near = np.where(dists <= contact_radius)[0]
    if len(near) == 0:
        return -1
    return int(near[-1])


def evaluate_kick_success(
    metrics: Dict[str, float],
    *,
    ball_tol: float = 0.75,
    free_disp_min: float = 0.5,
    ant_excl_radius: float = 1.5,
) -> Dict[str, object]:
    """
    Kick/release success is independent of OGBench env success.

    Requires:
      1) ball *finishes* near Y
      2) ball closes on Y on its own after the last ant-ball contact
      3) ant finishes outside the exclusion radius around Y

    (1) and (2) are deliberately anchored to the end of the episode. Scoring the
    ball on its closest approach over the whole episode, or on raw displacement
    after contact, lets a ball that was merely scattered pass: the three tests
    then describe three unrelated moments.
    """
    ball_ok = float(metrics.get('ball_target_error', 1e9)) <= ball_tol
    free_ok = float(metrics.get('free_ball_progress', 0.0)) >= free_disp_min
    ant_ok = float(metrics.get('ant_target_dist', 0.0)) >= ant_excl_radius
    kick_success = bool(ball_ok and free_ok and ant_ok)
    return {
        'kick_success': kick_success,
        'kick_ball_ok': bool(ball_ok),
        'kick_free_ok': bool(free_ok),
        'kick_ant_ok': bool(ant_ok),
        'kick_criteria': {
            'ball_tol': float(ball_tol),
            'free_disp_min': float(free_disp_min),
            'ant_excl_radius': float(ant_excl_radius),
            ## distinguishes these runs from logs written by the older criteria
            'ball_metric': 'final_error',
            'free_metric': 'progress_toward_y',
        },
    }


def compute_release_metrics(
    ant_xy: np.ndarray,
    ball_xy: np.ndarray,
    point_y: np.ndarray,
    contact_radius: float = 1.0,
    exclusion_radius: float = 1.5,
    ball_tol: float = 0.75,
    free_disp_min: float = 0.5,
) -> Dict[str, float]:
    """
    Metrics for distinguishing release from continuous dribbling.

    ant_xy, ball_xy: [T, 2]
    """
    ant_xy = np.asarray(ant_xy, dtype=np.float64)
    ball_xy = np.asarray(ball_xy, dtype=np.float64)
    point_y = np.asarray(point_y, dtype=np.float64).reshape(2)

    ball_err_final = float(np.linalg.norm(ball_xy[-1] - point_y))
    ball_err_min = float(np.linalg.norm(ball_xy - point_y, axis=-1).min())
    ant_err_final = float(np.linalg.norm(ant_xy[-1] - point_y))

    t_last = last_contact_timestep(ant_xy, ball_xy, contact_radius=contact_radius)
    if t_last < 0:
        ## the ant never reached the ball, so there is no release to score
        free_disp = 0.0
        free_progress = 0.0
        sep_steps = float(len(ball_xy))
    else:
        free_disp = float(np.linalg.norm(ball_xy[-1] - ball_xy[t_last]))
        ## ground gained on Y after release; negative if the ball ended further away
        free_progress = float(
            np.linalg.norm(ball_xy[t_last] - point_y) - np.linalg.norm(ball_xy[-1] - point_y)
        )
        sep_steps = float(len(ball_xy) - 1 - t_last)

    step_moves = np.linalg.norm(np.diff(ball_xy, axis=0), axis=-1)
    max_step_move = float(step_moves.max()) if len(step_moves) else 0.0

    # Contact intervals: number of contiguous near-contact segments.
    dists = np.linalg.norm(ant_xy - ball_xy, axis=-1)
    near = dists <= contact_radius
    contact_count = 0
    prev = False
    for flag in near:
        if flag and not prev:
            contact_count += 1
        prev = bool(flag)

    ant_inside_excl = float(np.mean(np.linalg.norm(ant_xy - point_y, axis=-1) < exclusion_radius))

    out = {
        "ball_target_error": ball_err_final,
        "ball_target_error_min": ball_err_min,
        "ant_target_dist": ant_err_final,
        "free_ball_displacement": free_disp,
        "free_ball_progress": free_progress,
        "separation_steps": sep_steps,
        "max_ball_step_move": max_step_move,
        "contact_count": float(contact_count),
        "ant_inside_exclusion_frac": ant_inside_excl,
        "t_last_contact": float(t_last),
    }
    out.update(
        evaluate_kick_success(
            out,
            ball_tol=ball_tol,
            free_disp_min=free_disp_min,
            ant_excl_radius=exclusion_radius,
        )
    )
    return out
