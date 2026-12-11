#!/bin/bash

#SBATCH --job-name=short-kick
#SBATCH --output=trash/slurm/plan_OG_ShortKick/slurm-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --exclude="clippy,voltron,claptrap,alexa,bmo,olivaw,oppy"
#SBATCH --gres=gpu:a40:1
#SBATCH --qos="debug"
#SBATCH --time=16:00:00

echo $(hostname)

source ~/.bashrc
source activate compdfu_ogb_release

## Existing 17D arena checkpoint / config.
config="config/ogb_ant_soc/og_antSoc_Ar_o17d_DiTd768_PadBuf_Ft64_ts512_fs4_h160_ovlp56MditD384.py"

## A0=none, A1=ball soft loss, A2=soft exclusion, A3=hard projection,
## A4=time-staggered release (contact, then ant parks while the ball runs).
ablation=${4:-A3}
exclusion_radius=${5:-1.5}
ep_st_idx=${6:-0}
## X = ant/ball endpoint separation; D = ball travel, forced to X + advance.
setup_radius=${7:-2.5}
kick_distance=${8:-3.5}

{

PYTHONDONTWRITEBYTECODE=1 \
CUDA_VISIBLE_DEVICES=${1:-0} \
MUJOCO_EGL_DEVICE_ID=${1:-0} \
python diffuser/ogb_task/ogb_maze_v1/plan_ogb_short_kick_sml.py \
    --config $config \
    --plan_n_ep $2 \
    --pl_seeds ${3:--1} \
    --ep_st_idx $ep_st_idx \
    --kick_ablation $ablation \
    --kick_distance $kick_distance \
    --kick_min_advance 1.0 \
    --kick_guidance_scale 2.0 \
    --kick_exclusion_radius $exclusion_radius \
    --kick_hard_margin 0.05 \
    --kick_setup_radius $setup_radius \
    --kick_lambda_exclude 5.0 \
    --kick_late_start_frac 0.35 \
    --kick_release_frac 0.6 \
    --kick_contact_radius 1.0 \
    --kick_lambda_release_contact 5.0 \
    --kick_lambda_release_pos 2.0 \
    --kick_lambda_ant_freeze 5.0 \
    --kick_lambda_ball_progress 5.0 \
    --kick_lambda_ball_speed 25.0 \
    --kick_min_ball_speed 0.02 \
    --kick_speed_window 10 \
    --kick_max_step 0.02 \
    --kick_a4_hard 0 \
    --kick_ball_tol 0.75 \
    --kick_free_disp_min 0.5

exit 0

}
