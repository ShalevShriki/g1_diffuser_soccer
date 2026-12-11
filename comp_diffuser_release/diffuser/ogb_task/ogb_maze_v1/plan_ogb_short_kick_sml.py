import sys, os; sys.path.append('./')
os.environ['PYOPENGL_PLATFORM'] = 'egl'
os.environ['MUJOCO_GL'] = 'egl'
import copy
import json
import mujoco
import numpy as np
import torch
from datetime import datetime
import os.path as osp
from collections import OrderedDict

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
torch.use_deterministic_algorithms(True)

import diffuser.utils as utils
from diffuser.ogb_task.ogb_maze_v1.ogb_stgl_sml_planner_v1 import OgB_Stgl_Sml_MazeEnvPlanner_V1
from diffuser.guides.kick_guidance_v1 import build_setup_goal_obs


class Parser(utils.Parser):
    dataset: str = None
    config: str = None
    pl_seeds: str = '-1'
    plan_n_ep: int = -100
    ## Starting eval-problem index (problems[ep_st_idx : ep_st_idx+plan_n_ep]).
    ep_st_idx: int = 0
    ## Short-release specific
    ## Ball travel D. Raised so the ant makes forward progress: D >= X + advance.
    kick_distance: float = 3.5
    ## Ant/ball endpoint separation X. Must exceed exclusion_radius, otherwise
    ## the terminal pose fails the ant criterion by construction.
    kick_setup_radius: float = 2.5
    ## How far the ant itself advances before releasing, D - X.
    kick_min_advance: float = 1.0
    kick_exclusion_radius: float = 1.5
    kick_guidance_scale: float = 2.0
    kick_lambda_exclude: float = 5.0
    kick_lambda_ball: float = 0.0
    kick_late_start_frac: float = 0.35
    kick_hard_margin: float = 0.05
    ## A0=none, A1=ball, A2=soft exclusion, A3=hard, A4=time-staggered release
    kick_ablation: str = 'A3'
    ## A4: temporal structure so the ball covers the last X units unaided.
    kick_release_frac: float = 0.6
    kick_contact_radius: float = 1.0
    kick_lambda_release_contact: float = 5.0
    kick_lambda_release_pos: float = 2.0
    kick_lambda_ant_freeze: float = 5.0
    kick_lambda_ball_progress: float = 5.0
    kick_lambda_ball_speed: float = 25.0
    kick_min_ball_speed: float = 0.02
    kick_speed_window: int = 10
    ## Max world-unit coordinate change per denoising step (A4 stability).
    ## 50 DDIM steps, so this bounds total guidance drift at 50x this value.
    kick_max_step: float = 0.02
    ## Optionally stack the A3 hard projection on top of A4.
    kick_a4_hard: int = 0
    ## Kick-success criteria (independent of OGBench env success)
    kick_ball_tol: float = 0.75
    kick_free_disp_min: float = 0.5


class ShortKickPlanner(OgB_Stgl_Sml_MazeEnvPlanner_V1):
    """
    Isolated short-release experiment on top of the existing soccer planner.

    For each eval problem:
      Y = ball_start + kick_distance * unit(original_goal - ball_start)
      diffusion goal: ball at Y, ant behind ball (outside exclusion)
      guidance: soft late ant exclusion (A2) or hard projection (A3)

    Env success (ball near Y) and kick_success (release metrics) are separate.
    """

    def __init__(self, args_train, args):
        super().__init__(args_train, args)
        self.release_metrics = []
        self.kick_exclusion_radius = float(getattr(args, 'kick_exclusion_radius', 1.5))
        # Keep setup pose strictly outside exclusion.
        raw_setup = float(getattr(args, 'kick_setup_radius', 2.5))
        self.kick_setup_radius = max(raw_setup, self.kick_exclusion_radius + 0.5)
        # The ant endpoint sits X behind Y, so D <= X would park the ant at or
        # behind the ball's start and ask it to retreat rather than follow through.
        self.kick_min_advance = float(getattr(args, 'kick_min_advance', 1.0))
        raw_distance = float(getattr(args, 'kick_distance', 3.5))
        self.kick_distance = max(raw_distance, self.kick_setup_radius + self.kick_min_advance)
        self.kick_guidance_scale = float(getattr(args, 'kick_guidance_scale', 2.0))
        self.kick_lambda_exclude = float(getattr(args, 'kick_lambda_exclude', 5.0))
        self.kick_lambda_ball = float(getattr(args, 'kick_lambda_ball', 0.0))
        self.kick_late_start_frac = float(getattr(args, 'kick_late_start_frac', 0.35))
        self.kick_hard_margin = float(getattr(args, 'kick_hard_margin', 0.05))
        self.kick_ablation = str(getattr(args, 'kick_ablation', 'A3'))
        self.kick_ball_tol = float(getattr(args, 'kick_ball_tol', 0.75))
        self.kick_free_disp_min = float(getattr(args, 'kick_free_disp_min', 0.5))
        self.kick_release_frac = float(getattr(args, 'kick_release_frac', 0.6))
        self.kick_contact_radius = float(getattr(args, 'kick_contact_radius', 1.0))
        self.kick_lambda_release_contact = float(getattr(args, 'kick_lambda_release_contact', 5.0))
        self.kick_lambda_release_pos = float(getattr(args, 'kick_lambda_release_pos', 2.0))
        self.kick_lambda_ant_freeze = float(getattr(args, 'kick_lambda_ant_freeze', 5.0))
        self.kick_lambda_ball_progress = float(getattr(args, 'kick_lambda_ball_progress', 5.0))
        self.kick_lambda_ball_speed = float(getattr(args, 'kick_lambda_ball_speed', 25.0))
        self.kick_min_ball_speed = float(getattr(args, 'kick_min_ball_speed', 0.02))
        self.kick_speed_window = int(getattr(args, 'kick_speed_window', 10))
        self.kick_max_step = float(getattr(args, 'kick_max_step', 0.02))
        self.kick_a4_hard = bool(int(getattr(args, 'kick_a4_hard', 0)))

    def maybe_rewrite_st_gl_for_task(self, st_state, gl_pos, i_ep):
        assert 'antsoccer' in self.env.name
        st_state = np.asarray(st_state, dtype=np.float32).copy()
        gl_pos = np.asarray(gl_pos, dtype=np.float32).copy()

        ball_xy = st_state[15:17]
        orig_goal_xy = gl_pos[15:17]
        direction = orig_goal_xy - ball_xy
        norm = float(np.linalg.norm(direction))
        if norm < 1e-6:
            direction = np.array([1.0, 0.0], dtype=np.float32)
        else:
            direction = (direction / norm).astype(np.float32)

        point_y = ball_xy + self.kick_distance * direction
        # Release point: where the ant parks and the ball departs on its own.
        release_point = point_y - self.kick_setup_radius * direction
        self.short_release_point_r = release_point
        is_temporal = self.kick_ablation == 'A4'
        gl_new = build_setup_goal_obs(
            st_state,
            ball_target_xy=point_y,
            setup_radius=self.kick_setup_radius,
            obs_select_dim=None,
            exclusion_radius=self.kick_exclusion_radius,
            zero_terminal_ball_vel=not is_temporal,
        )

        # Ablation switches.
        if self.kick_ablation == 'A0':
            enabled = False
            lambda_exclude = 0.0
            lambda_ball = 0.0
            use_ball = False
            hard_exclusion = False
        elif self.kick_ablation == 'A1':
            enabled = True
            lambda_exclude = 0.0
            lambda_ball = max(self.kick_lambda_ball, 1.0)
            use_ball = True
            hard_exclusion = False
        elif self.kick_ablation == 'A2':
            enabled = True
            lambda_exclude = self.kick_lambda_exclude
            lambda_ball = self.kick_lambda_ball
            use_ball = bool(self.kick_lambda_ball > 0)
            hard_exclusion = False
        elif self.kick_ablation == 'A3':
            enabled = True
            lambda_exclude = 0.0
            lambda_ball = self.kick_lambda_ball
            use_ball = bool(self.kick_lambda_ball > 0)
            hard_exclusion = True
        elif self.kick_ablation == 'A4':
            enabled = True
            lambda_exclude = self.kick_lambda_exclude
            lambda_ball = self.kick_lambda_ball
            use_ball = bool(self.kick_lambda_ball > 0)
            hard_exclusion = self.kick_a4_hard
        else:
            raise ValueError(
                f'Unknown kick_ablation={self.kick_ablation}; expected A0/A1/A2/A3/A4')

        self.configure_short_release_guidance(
            point_y=point_y,
            enabled=enabled,
            lambda_ball=lambda_ball,
            lambda_exclude=lambda_exclude,
            exclusion_radius=self.kick_exclusion_radius,
            late_start_frac=self.kick_late_start_frac,
            guidance_scale=self.kick_guidance_scale,
            use_ball_target_loss=use_ball,
            hard_exclusion=hard_exclusion,
            hard_exclusion_margin=self.kick_hard_margin,
            ## Terminal/temporal terms belong to the component that ends at Y.
            last_comp_only=is_temporal,
            release_point=release_point if is_temporal else None,
            release_frac=self.kick_release_frac,
            contact_radius=self.kick_contact_radius,
            lambda_release_contact=self.kick_lambda_release_contact if is_temporal else 0.0,
            lambda_release_pos=self.kick_lambda_release_pos if is_temporal else 0.0,
            lambda_ant_freeze=self.kick_lambda_ant_freeze if is_temporal else 0.0,
            lambda_ball_progress=self.kick_lambda_ball_progress if is_temporal else 0.0,
            lambda_ball_speed=self.kick_lambda_ball_speed if is_temporal else 0.0,
            min_ball_speed=self.kick_min_ball_speed,
            speed_window=self.kick_speed_window,
            max_step_world=self.kick_max_step if is_temporal else None,
        )
        ant_setup = gl_new[0:2]
        ant_setup_dist = float(np.linalg.norm(ant_setup - point_y))
        utils.print_color(
            f'[ShortKick] ep={i_ep} ball={ball_xy} Y={point_y} R={release_point} '
            f'D={self.kick_distance:.2f} X={self.kick_setup_radius:.2f} '
            f'ant_advance={self.kick_distance - self.kick_setup_radius:.2f} '
            f'setup_ant_dist={ant_setup_dist:.2f} excl={self.kick_exclusion_radius:.2f} '
            f'ablation={self.kick_ablation} hard={hard_exclusion} '
            f'guid_scale={self.kick_guidance_scale}',
            c='c',
        )
        return st_state, gl_new

    def maybe_set_task_markers(self, st_state, gl_pos, i_ep):
        """Draw R, the ant's endpoint, using the otherwise unused subgoal geom.

        Only safe because the arena short-kick path keeps is_use_subgoal_marker
        off, so nothing repositions this geom during the rollout.
        """
        assert not self.is_use_subgoal_marker, \
            'subgoal marker would overwrite the release-point marker each step'
        self.env.set_subgoal_waypnt(np.asarray(gl_pos[0:2], dtype=float))
        ## The geom defaults to mid grey, which is invisible on the dark floor.
        gid = mujoco.mj_name2id(
            self.env.model, mujoco.mjtObj.mjOBJ_GEOM, 'subgoal_waypnt')
        self.env.model.geom_rgba[gid] = (0.10, 0.95, 0.95, 0.85)
        self.env.model.geom_size[gid][0] = 0.5
        ## geom_xpos only refreshes on mj_forward, and the planner's call to it
        ## has already happened by the time this hook runs.
        mujoco.mj_forward(self.env.model, self.env.data)

    def maybe_record_release_metrics(self, i_ep, rollout, fused_traj_ep):
        point_y = getattr(self, 'short_release_point_y', None)
        if point_y is None:
            return
        m_roll = self.compute_rollout_release_metrics(rollout, point_y=point_y)
        m_plan = None
        if fused_traj_ep is not None and np.asarray(fused_traj_ep).ndim == 2:
            try:
                m_plan = self.compute_rollout_release_metrics(fused_traj_ep, point_y=point_y)
            except Exception:
                m_plan = None
        point_r = getattr(self, 'short_release_point_r', None)
        rec = {
            'i_ep': int(i_ep),
            'point_y': np.asarray(point_y, dtype=float).tolist(),
            'release_point_r': None if point_r is None else
                np.asarray(point_r, dtype=float).tolist(),
            'rollout': m_roll,
            'planned': m_plan,
            'ablation': self.kick_ablation,
            'env_success': None,  # filled in update_j_data if available
        }
        self.release_metrics.append(rec)
        utils.print_color(
            f"[ShortKickMetrics] ep={i_ep} "
            f"kick_success={m_roll.get('kick_success')} "
            f"(ball_ok={m_roll.get('kick_ball_ok')} "
            f"free_ok={m_roll.get('kick_free_ok')} "
            f"ant_ok={m_roll.get('kick_ant_ok')}) "
            f"free={m_roll['free_ball_displacement']:.3f} "
            f"ball_err={m_roll['ball_target_error']:.3f} "
            f"ball_min={m_roll['ball_target_error_min']:.3f} "
            f"ant_dist={m_roll['ant_target_dist']:.3f} "
            f"contacts={m_roll['contact_count']:.0f}",
            c='y',
        )

    def update_j_data(self, json_data: OrderedDict):
        json_data = super().update_j_data(json_data)

        # Attach per-episode env_success if present on the JSON being built later;
        # release_metrics are written here so they survive the -sr* rename.
        kick_flags = []
        for rec in self.release_metrics:
            m = rec.get('rollout') or {}
            kick_flags.append(bool(m.get('kick_success', False)))

        kick_srate = 100.0 * float(np.mean(kick_flags)) if kick_flags else 0.0
        json_data.update([
            ('kick_srate', kick_srate),
            ('kick_success_flags', kick_flags),
            ('kick_ball_tol', self.kick_ball_tol),
            ('kick_free_disp_min', self.kick_free_disp_min),
            ('kick_exclusion_radius', self.kick_exclusion_radius),
            ('kick_setup_radius', self.kick_setup_radius),
            ('kick_distance', self.kick_distance),
            ('kick_ant_advance', self.kick_distance - self.kick_setup_radius),
            ('kick_hard_margin', self.kick_hard_margin),
            ('kick_ablation', self.kick_ablation),
            ('kick_release_frac', self.kick_release_frac),
            ('note_env_vs_kick',
             'ep_srate/env success = ball within goal_tol of Y; '
             'kick_srate = ball near Y + free displacement + ant outside exclusion'),
        ])

        metrics_path = osp.join(self.savepath, 'short_kick_release_metrics.json')
        summary = {
            'kick_srate': kick_srate,
            'n_ep': len(self.release_metrics),
            'criteria': {
                'ball_tol': self.kick_ball_tol,
                'free_disp_min': self.kick_free_disp_min,
                'ant_excl_radius': self.kick_exclusion_radius,
            },
            'episodes': self.release_metrics,
        }
        with open(metrics_path, 'w') as f:
            json.dump(summary, f, indent=2)
        utils.print_color(
            f'[ShortKick] wrote {metrics_path} | kick_srate={kick_srate:.1f}% '
            f'(env success is separate; see ep_srate)',
            c='y',
        )
        return json_data


def main(args_train, args):
    ld_config = dict()
    planner = ShortKickPlanner(args_train, args=args)
    planner.setup_load(ld_config=ld_config)

    pl_seeds = args.pl_seeds
    assert len(pl_seeds) == 1
    if pl_seeds[0] == -1:
        avg_result_dict = planner.ogb_plan_once(pl_seed=None)
    else:
        avg_result_dict = planner.ogb_plan_once(pl_seed=pl_seeds[0])

    # Metrics are already written before the -sr* rename; rewrite once more into
    # the final renamed folder using the updated planner.savepath.
    metrics_path = osp.join(planner.savepath, 'short_kick_release_metrics.json')
    if planner.release_metrics:
        kick_flags = [
            bool((rec.get('rollout') or {}).get('kick_success', False))
            for rec in planner.release_metrics
        ]
        summary = {
            'kick_srate': 100.0 * float(np.mean(kick_flags)) if kick_flags else 0.0,
            'n_ep': len(planner.release_metrics),
            'env_srate': avg_result_dict.get('ep_srate') if isinstance(avg_result_dict, dict) else None,
            'criteria': {
                'ball_tol': planner.kick_ball_tol,
                'free_disp_min': planner.kick_free_disp_min,
                'ant_excl_radius': planner.kick_exclusion_radius,
            },
            'episodes': planner.release_metrics,
        }
        # Merge env_success from rollout json if available.
        env_flags = None
        if isinstance(avg_result_dict, dict) and 'ep_is_suc' in avg_result_dict:
            env_flags = list(avg_result_dict['ep_is_suc'])
            for i, rec in enumerate(summary['episodes']):
                if i < len(env_flags):
                    rec['env_success'] = bool(env_flags[i])
        with open(metrics_path, 'w') as f:
            json.dump(summary, f, indent=2)
        utils.print_color(
            f'[ShortKick] final metrics at {metrics_path} | '
            f'kick_srate={summary["kick_srate"]:.1f}% env_srate={summary.get("env_srate")}',
            c='y',
        )

    planner.env.close()
    del planner.env
    del planner.renderer.env
    return avg_result_dict


if __name__ == '__main__':
    args_train = Parser().parse_args('diffusion')
    args = Parser().parse_args('plan')
    loadpath = args.logbase, args.dataset, args_train.exp_name

    args.pl_seeds = utils.parse_seeds_str(args.pl_seeds)
    args.n_batch_acc_probs = 4

    from diffuser.datasets.d4rl import Is_OgB_Robot_Env
    assert Is_OgB_Robot_Env

    args.is_replan = None
    args.n_act_per_waypnt = 2
    args.is_save_pkl = False
    args.is_rd_agv = False

    dfu_ndim = len(args_train.dataset_config['obs_select_dim'])
    assert 'antsoccer' in args.dataset
    assert dfu_ndim in [4, 17, 19], f'unexpected dfu_ndim={dfu_ndim}'
    if dfu_ndim == 19:
        args.inv_goal_dim = 17

    # Reuse the existing arena/medium soccer hyper-params from the main planner.
    if 'arena' in args.dataset:
        repl_wp_cfg = {}
        args.ev_n_comp = 5
        args.ev_cp_infer_t_type = 'interleave'
        args.is_use_subgoal_marker = False
        args.ep_st_idx = getattr(args, 'ep_st_idx', 0)
        args.is_replan = 'ada_dist'
        args.n_act_per_waypnt = 1
        args.repl_ada_dist_cfg = dict(
            max_n_repl=10,
            thres=4,
            type='m_2',
            ada_dist_minus_n_wp=50,
            cond_2_extra=50,
            n_max_steps=2000,
            used_idxs=(0, 1),
        )
        args.inv_epoch = 'latest'
        args.is_inv_train_mode = True
    elif 'medium' in args.dataset:
        repl_wp_cfg = {}
        args.ev_n_comp = 6
        ## the subgoal geom is reused to show the release point R
        args.is_use_subgoal_marker = False
        args.ep_st_idx = getattr(args, 'ep_st_idx', 0)
        args.is_replan = 'ada_dist'
        args.ev_cp_infer_t_type = 'interleave'
        args.n_act_per_waypnt = 1
        args.repl_ada_dist_cfg = dict(
            max_n_repl=10,
            thres=6,
            type='m_2',
            ada_dist_minus_n_wp=0,
            cond_2_extra=10,
            n_max_steps=2000,
            used_idxs=(0, 1),
        )
        args.inv_epoch = 'latest'
        args.is_inv_train_mode = True
    else:
        raise NotImplementedError

    args.b_size_per_prob = 40
    args.ev_top_n = 5
    args.ev_pick_type = 'first'
    args.tjb_blend_type = 'exp'
    args.tjb_exp_beta = 2

    args.var_temp = 1.0
    args.cond_w = 2.0
    args.use_ddim = True
    args.ddim_eta = 1.0
    args.ddim_steps = 50
    args.repl_wp_cfg = repl_wp_cfg

    latest_e = utils.get_latest_epoch(loadpath)
    depoch_list = [latest_e]

    if args.is_replan == 'ada_dist':
        args.env_n_max_steps = args.repl_ada_dist_cfg['n_max_steps']
    else:
        args.env_n_max_steps = None

    sub_dir = (
        f'{datetime.now().strftime("%y%m%d-%H%M%S-%f")[:-3]}'
        f'-shortkick-{args.kick_ablation}'
        f'-d{args.kick_distance:g}'
        f'-gs{args.kick_guidance_scale:g}'
        f'-nm{int(args.plan_n_ep)}'
        f'-ncp{args.ev_n_comp}'
        f'-evSd{",".join([str(sd) for sd in args.pl_seeds])}'
    )
    if hasattr(args, 'ep_st_idx'):
        sub_dir += f'-st{args.ep_st_idx}'
    args.savepath = osp.join(args.savepath, sub_dir)

    for i in range(len(depoch_list)):
        args_train.diffusion_epoch = depoch_list[i]
        args.diffusion_epoch = depoch_list[i]
        main(copy.deepcopy(args_train), copy.deepcopy(args))
