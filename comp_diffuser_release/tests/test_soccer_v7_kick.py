"""Self-contained checks for the Soccer V7 kick energy.

Run with the V7 env vars set, e.g.

    SOCCER_V7_KICK_GUIDANCE=1 python comp_diffuser_release/tests/test_soccer_v7_kick.py
"""

import os
import sys

import numpy as np
import torch

os.environ.setdefault('SOCCER_V7_KICK_GUIDANCE', '1')
os.environ.setdefault('SOCCER_V7_DEBUG', '0')

## Load the module by path: importing the package would drag in the whole
## model stack, and the kick energy deliberately depends on nothing but torch.
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    'soccer_v7_kick',
    os.path.join(os.path.dirname(__file__), '..', 'diffuser', 'models',
                 'cd_stgl_sml_dfu', 'soccer_v7_kick.py'))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

V7Config = _mod.V7Config
V7Context = _mod.V7Context
V7KickEnergy = _mod.V7KickEnergy
kick_times = _mod.kick_times
resolve_state_indices = _mod.resolve_state_indices


HORIZON = 160


def make_ctx(ball_vel_idx, device='cpu', batch=1, dim=19):
    ## identity normalization so raw == normalized in these tests
    offset = torch.zeros(dim, device=device)
    scale = torch.ones(dim, device=device)
    u = torch.tensor([[1.0, 0.0]] * batch, device=device)
    ball_goal = torch.tensor([[3.0, 0.0]] * batch, device=device)
    ant_goal = torch.tensor([[1.5, 0.0]] * batch, device=device)
    return V7Context(offset, scale, u, ball_goal, ant_goal,
                     ant_xy_idx=(0, 1), ball_xy_idx=(15, 16),
                     ball_vel_idx=ball_vel_idx)


def make_traj(kick, cfg, dim=19, with_vel=True):
    """Build a trajectory that either kicks the ball or escorts it."""
    t_c, t_i, t_f = kick_times(HORIZON, cfg)
    x = torch.zeros(1, HORIZON, dim)

    ## ant and ball meet at the fixed contact time
    x[:, :t_c + 1, 0] = 0.0
    x[:, :t_c + 1, 15] = 0.0

    if kick:
        ball_early, ant_early, ball_final, ant_final = 0.8, 0.05, 3.0, 1.5
        v_impulse = 4.0
    else:
        ## escort: both move together, ball barely outruns the ant
        ball_early, ant_early, ball_final, ant_final = 0.3, 0.28, 3.0, 2.9
        v_impulse = 0.3

    x[:, t_i, 15] = ball_early
    x[:, t_i, 0] = ant_early
    x[:, t_f, 15] = ball_final
    x[:, t_f, 0] = ant_final

    if with_vel:
        x[:, t_c, 17] = 0.0
        x[:, t_i, 17] = v_impulse
    return x


def test_kick_scores_better_than_escort():
    cfg = V7Config()
    energy = V7KickEnergy(cfg)
    ctx = make_ctx(ball_vel_idx=(17, 18))

    e_kick, d_kick = energy.from_normalized(make_traj(True, cfg), ctx)
    e_escort, d_escort = energy.from_normalized(make_traj(False, cfg), ctx)

    assert e_kick < e_escort, (float(e_kick), float(e_escort))
    assert float(d_kick['early_kick_score'][0]) > float(d_escort['early_kick_score'][0])
    print(f'  kick={float(e_kick):.4f} escort={float(e_escort):.4f}')


def test_velocity_term_separates_carry_from_kick():
    """Positions alone cannot tell a fast kick from a fast carry; velocity can."""
    cfg = V7Config()
    energy = V7KickEnergy(cfg)

    traj = make_traj(True, cfg)
    t_c, t_i, _ = kick_times(HORIZON, cfg)

    ## same positions, but the ball never gains speed -> it was pushed, not kicked
    carried = traj.clone()
    carried[:, t_i, 17] = 0.2

    ctx_vel = make_ctx(ball_vel_idx=(17, 18))
    ctx_novel = make_ctx(ball_vel_idx=None)

    e_kick_v, _ = energy.from_normalized(traj, ctx_vel)
    e_carry_v, _ = energy.from_normalized(carried, ctx_vel)
    e_kick_p, _ = energy.from_normalized(traj, ctx_novel)
    e_carry_p, _ = energy.from_normalized(carried, ctx_novel)

    assert np.isclose(float(e_kick_p), float(e_carry_p)), 'positions should be identical'
    assert e_kick_v < e_carry_v, (float(e_kick_v), float(e_carry_v))
    print(f'  with velocity: kick={float(e_kick_v):.4f} carry={float(e_carry_v):.4f}')
    print(f'  positions only: kick={float(e_kick_p):.4f} carry={float(e_carry_p):.4f}')


def test_gradient_descends_and_respects_endpoints():
    cfg = V7Config()
    energy = V7KickEnergy(cfg)
    ctx = make_ctx(ball_vel_idx=(17, 18))

    x0 = make_traj(False, cfg)
    e0, _ = energy.from_normalized(x0, ctx)
    grad, diag = energy.grad_wrt_x0(x0, ctx)

    assert torch.isfinite(grad).all()
    assert torch.all(grad[:, 0, :] == 0) and torch.all(grad[:, -1, :] == 0), \
        'endpoints are hard conditions and must not be pushed'
    assert float(diag['grad_norm'][0]) <= cfg.grad_max_norm + 1e-5

    e1, _ = energy.from_normalized(x0 - 0.05 * grad, ctx)
    assert e1 < e0, (float(e0), float(e1))
    print(f'  energy {float(e0):.4f} -> {float(e1):.4f} after one step')


def make_dense_traj(ant_follows, cfg, dim=19):
    """Ball rolls away from contact at constant speed; the ant either stays
    glued to it (escort) or stops dead at the contact point (kick)."""
    t_c, _, t_f = kick_times(HORIZON, cfg)
    x = torch.zeros(1, HORIZON, dim)
    roll = torch.linspace(0.0, 3.0, t_f - t_c + 1)
    x[0, t_c:t_f + 1, 15] = roll
    if ant_follows:
        x[0, t_c:t_f + 1, 0] = roll
    return x


def test_separation_term_punishes_the_ant_following_the_ball():
    """Ported from the V6 separation guidance: the terminal geometry only pins
    the last state, this is what keeps the ant off the ball in between."""
    cfg = V7Config()
    energy = V7KickEnergy(cfg)
    ctx = make_ctx(ball_vel_idx=None)

    _, d_follow = energy.from_normalized(make_dense_traj(True, cfg), ctx)
    _, d_stop = energy.from_normalized(make_dense_traj(False, cfg), ctx)

    assert float(d_follow['e_sep'][0]) > float(d_stop['e_sep'][0])
    assert float(d_follow['mean_sep_dist'][0]) < cfg.sep_min_dist
    print(f"  e_sep follow={float(d_follow['e_sep'][0]):.4f} "
          f"stop={float(d_stop['e_sep'][0]):.4f} "
          f"(min_dist={cfg.sep_min_dist})")


def test_state_index_resolution():
    assert resolve_state_indices(tuple(range(17)) + (36, 37)) == ((0, 1), (15, 16), (17, 18))
    assert resolve_state_indices(tuple(range(17))) == ((0, 1), (15, 16), None)
    assert resolve_state_indices(tuple(range(42)))[2] == (36, 37)
    print('  index resolution ok for 17-D, 19-D and full 42-D states')


def test_context_expands_to_sampling_batch():
    ctx = make_ctx(ball_vel_idx=(17, 18), batch=2)
    expanded = ctx.expand_to(10)
    assert expanded.u.shape == (10, 2)
    ## problem-major ordering, matching einops 'n_p rr' in the policy
    assert torch.equal(expanded.u[:5], ctx.u[0].expand(5, 2))
    print('  context broadcast matches the policy batch layout')


if __name__ == '__main__':
    for fn in [test_state_index_resolution,
               test_context_expands_to_sampling_batch,
               test_kick_scores_better_than_escort,
               test_velocity_term_separates_carry_from_kick,
               test_separation_term_punishes_the_ant_following_the_ball,
               test_gradient_descends_and_respects_endpoints]:
        print(f'{fn.__name__}:')
        fn()
    print('\nall soccer v7 kick checks passed')
