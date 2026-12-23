"""Multi-stage variant with heading and the pelvis relative to the ball (2026-12-12), 14 dims = the 12 dims below + pelvis -
ball in metres, squashed to (-1, 1) and steep near the ball (planner_ms_desc.squash; loss weight 0.3). In field coordinates
10 cm is 0.015 of the normalised range, the plans missed the tap stance by 0.1-0.2 m, and the taps missed the ball.

Walk -> dribble -> kick, 12 dims = the 10-dim variant + the pelvis heading
(cos, sin; loss weight 0.05). Without it the MLP guesses the heading, is > 60 deg off at 1 touch in 10, and the robot taps
the ball the wrong way. 10 dims = the 4D plan (pelvis xy, ball xy) + goal xy +
switching distance (both constant, given through the start state) + the action per step (walk / dribble / kick, what the
model has to decide). Data: build_multistage_data.py. The added dims get a small loss weight, because unweighted the two
heading dims took 90% of the 6D loss. Otherwise identical to the 4D config.

G1 humanoid soccer (OmniContact) planner config.

Copied from config/ogb_ant_soc/og_antSoc_Ar_o19d_DiTd768_PadBuf_Ft64_ts512_fs4_h160_ovlp56MditD384.py,
then copied from g1Soc_o53d_* and cut down to the 4D planar state (design A of
CompDiffuser_OmniContact_4D_Soccer.md): pelvis x, y and ball x, y at 10 Hz, i.e. columns
(0, 1, 11, 12) of the recorded 53D state. The reference MLP (g1_4d_mlp/g1_4d/expander.py) turns
a 4D plan into the 53D plan that DFgen_direct executes. Same network as the 53D model, so the two
planners can be compared directly.

Environment variables:
    G1SOCCER_DATA    path of the recorded .npz (record_kick_dataset.py)
    G1SOCCER_LOGBASE where checkpoints go (default ~/g1_diffusion/logs; the project folder is over quota)
    G1SOCCER_SMOKE=1 tiny run: a few hundred steps, small batch, no sampling, wandb off is up to the caller
    G1SOCCER_STEPS / G1SOCCER_BATCH / G1SOCCER_SAVES override steps, batch size and number of checkpoints
    Training options (2026-12-13, all off by default; see setup_options in ogb_stgl_sml_training_v1.py):
    G1SOCCER_AUG=0.5      turn and move every window at random, this share into the planner's frame (SE2Augment)
    G1SOCCER_COSINE=1     warm-up over 5,000 steps, then cosine decay of the learning rate 1e-4 -> 1e-6 at the last step
    G1SOCCER_CLIP=1.0     gradient clipping | G1SOCCER_WD=0.01 weight decay | G1SOCCER_DROPOUT=0.1
    G1SOCCER_PROBE=file   loss on fixed windows of unseen episodes (this file) and training episodes every 5,000 steps;
                          G1SOCCER_PROBE_SKIP = first training episode that comes from the same generator settings
    G1SOCCER_SAVERAW=0    checkpoints with the averaged weights only
"""
import os
import os.path as osp

from diffuser.utils import watch

config_fn = osp.splitext(osp.basename(__file__))[0]

diffusion_args_to_watch = [
    ('prefix', ''),
    ('config_fn', config_fn),
    ('horizon', 'H'),
    ('n_diffusion_steps', 'T'),
]

plan_args_to_watch = [
    ('prefix', ''),
    ('config_fn', config_fn),
    ('horizon', 'H'),
    ('n_diffusion_steps', 'T'),
    ('value_horizon', 'V'),
    ('discount', 'd'),
    ('normalizer', ''),
    ('batch_size', 'b'),
    ('conditional', 'cond'),
]

DATA_PATH = os.environ.get('G1SOCCER_DATA', osp.expanduser('~/g1_diffusion/data/g1soccer_kick_big.npz'))
LOGBASE = os.environ.get('G1SOCCER_LOGBASE', '/home/projects/crml-prj10844/g1_4d_mlp/runs/diffusion14d_ms')
SMOKE = os.environ.get('G1SOCCER_SMOKE', '0') == '1'
N_STEPS = int(float(os.environ.get('G1SOCCER_STEPS', 200 if SMOKE else 1e6)))  # total training steps
BATCH = int(os.environ.get('G1SOCCER_BATCH', 16 if SMOKE else 128))
N_SAVES = int(os.environ.get('G1SOCCER_SAVES', 2 if SMOKE else 10))         # checkpoints are ~1.7 GB each

obs_dim = 14
OBS_SELECT = (0, 1, 11, 12, 3, 4, 53, 54, 58, 55, 56, 57, 59, 60)   # pelvis xy, ball xy, heading cos sin, goal xy, switching distance, walk, dribble, kick, pelvis - ball squashed
DIM_W = '1,1,1,1,0.05,0.05,0.1,0.1,0.02,0.02,0.02,0.02,0.3,0.3'
sm_horizon = 128     # 12.8 s at 10 Hz; must be divisible by frame_stack (4)
len_ovlap = 48
tot_horizon = sm_horizon

AUG = float(os.environ.get('G1SOCCER_AUG') or 0)
# turned windows reach any corner: fixed ranges (metres) from the largest distances in multistage_v4
FIXED_RANGE = {**{i: (-6., 6.) for i in (0, 1)}, **{i: (-12., 12.) for i in (2, 3)}, **{i: (-8., 8.) for i in (6, 7)},
               **{i: (-1., 1.) for i in (4, 5, 12, 13)}} if AUG else {}
OPTIONS = {}
if AUG:
    OPTIONS['se2_aug'] = dict(p_root=AUG)
if os.environ.get('G1SOCCER_COSINE') == '1':
    OPTIONS.update(lr_warmup=min(5000, N_STEPS // 10), lr_min=1e-6, lr_total=N_STEPS)
if os.environ.get('G1SOCCER_CLIP'):
    OPTIONS['grad_clip'] = float(os.environ['G1SOCCER_CLIP'])
if os.environ.get('G1SOCCER_PROBE'):
    OPTIONS['probe'] = dict(train=DATA_PATH, new=osp.expanduser(os.environ['G1SOCCER_PROBE']), cols=OBS_SELECT,
                            n=32 if SMOKE else 512, skip_train=int(os.environ.get('G1SOCCER_PROBE_SKIP', 0)),
                            every=min(5000, max(1, N_STEPS // 4)))
if os.environ.get('G1SOCCER_SAVERAW') == '0':
    OPTIONS['save_raw'] = False

ovlp_o_dim = 384
ovlp_model_config = dict(
    c_traj_hzn=len_ovlap,
    in_dim=obs_dim,
    out_dim=ovlp_o_dim,
    hidden_size=ovlp_o_dim,
    depth=8, num_heads=6, mlp_ratio=4.0,
    tjti_enc_config=dict(frame_stack=4, w_init_type='no'),
)

di_tr_model_config = dict(
    hidden_size=768, depth=16, num_heads=12, mlp_ratio=4.0,
    ovlp_model_type='dit_enc',
    st_ovlp_model_config=ovlp_model_config, end_ovlp_model_config=ovlp_model_config,
    inpaint_token_dim=48,
    inpaint_token_type='const',
    t_cond_type='add',
    frame_stack=4,
    **(dict(dropout=float(os.environ['G1SOCCER_DROPOUT'])) if os.environ.get('G1SOCCER_DROPOUT') else {}),
)

base = {
    'dataset': "g1soccer-kick-v0",

    'diffusion': {
        'config_fn': '',
        'sm_horizon': sm_horizon,
        'tot_horizon': tot_horizon,

        'model': 'ogb_task.og_models.stgl_sml_dit_1d.DiT1D_TjTi_Stgl_Cond_V1',
        'network_config': di_tr_model_config,

        'dfu_model': 'models.cd_stgl_sml_dfu.stgl_sml_diffusion_v1.Stgl_Sml_GauDiffusion_InvDyn_V1',
        'n_diffusion_steps': 512,
        'action_weight': 1,
        'loss_weights': None,
        'loss_discount': 1,
        'predict_epsilon': False,
        'diff_config': dict(
            infer_deno_type='same',
            obs_manual_loss_weights={},
            w_loss_type='all',
            is_direct_train=True,
            len_ovlp_cd=len_ovlap,
            tr_1side_drop_prob=0.20,
            tr_inpat_prob=0.5,
            tr_ovlp_prob=0.5,
            tr_no_ovlp_none=False,
            ddim_steps=30,
            # G1SOCCER_DIMW = loss weight per plan dim; G1SOCCER_DIMDROP = prob of hiding dims 4+ in a sample
            dim_loss_w=[float(w) for w in (os.environ.get('G1SOCCER_DIMW') or DIM_W).split(',')],
            **(dict(dim_drop_prob=float(os.environ['G1SOCCER_DIMDROP']), dim_drop_dims=list(range(4, obs_dim)))
               if os.environ.get('G1SOCCER_DIMDROP') else {}),
        ),

        'trainer_cls': 'ogb_task.ogb_maze_v1.OgB_Stgl_Sml_Trainer_v1',
        'step_start_ema': 0,
        'update_ema_every': 1,
        # G1SOCCER_RESUME = checkpoint to continue from (model + ema + step; the optimizer state is not saved)
        'trainer_dict': dict(optim_type='adamw', weight_decay=float(os.environ.get('G1SOCCER_WD') or 0), **OPTIONS,
                             **(dict(do_train_resume=True, path_resume=os.environ['G1SOCCER_RESUME'])
                                if os.environ.get('G1SOCCER_RESUME') else {})),

        'renderer': 'guides.g1_soccer_render.G1SoccerRenderer_Stub',

        ## dataset
        'loader': 'datasets.ogb_dset.g1_soccer_dset.G1Soccer_SeqDataset_V1',
        'termination_penalty': None,
        'normalizer': 'LimitsNormalizer',
        'preprocess_fns': [],
        'clip_denoised': True,
        'use_padding': True,
        'max_path_length': 300,
        'max_n_episodes': 200000,
        'dataset_config': dict(
            data_path=DATA_PATH,
            frame_skip=5,
            use_all_offsets=True,
            extra_pad=16,
            drop_fell=True,
            drop_untouched=False,
            obs_select_dim=OBS_SELECT,
            contact_dims=(),
            dset_type='g1soccer',
            **(dict(fixed_range=FIXED_RANGE) if FIXED_RANGE else {}),
            n_act=1,
        ),

        ## serialization
        'logbase': LOGBASE,
        'prefix': 'diffusion/',
        'exp_name': watch(diffusion_args_to_watch),

        ## training
        'n_steps_per_epoch': min(100 if SMOKE else 10000, N_STEPS),
        'loss_type': 'l2_inv_v3',
        'n_train_steps': N_STEPS,

        'batch_size': BATCH,
        'learning_rate': 1e-4,
        'gradient_accumulate_every': 1,
        'ema_decay': 0.9999,
        'save_freq': max(1, (N_STEPS - 1) // N_SAVES),  # last step (N_STEPS-1) is a multiple, so it is saved
        'sample_freq': 0,          # no rendering for G1 (no OGBench env)
        'n_saves': N_SAVES,

        'n_reference': 40,
        'n_samples': 10,

        'device': 'cuda',
    },

    'plan': {
        'config_fn': '',
        'batch_size': 1,
        'device': 'cuda',

        'horizon': tot_horizon,
        'n_diffusion_steps': 512,
        'normalizer': 'LimitsNormalizer',

        'vis_freq': 10,
        'logbase': LOGBASE,
        'prefix': 'plans/release',
        'exp_name': watch(plan_args_to_watch),
        'suffix': '0',

        'conditional': False,

        'diffusion_loadpath': 'f:diffusion/H{horizon}_T{n_diffusion_steps}',
        'diffusion_epoch': 'latest',
    },
}
