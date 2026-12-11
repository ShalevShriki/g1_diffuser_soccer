#!/bin/bash
#SBATCH -J g4dfu
#SBATCH -p part-ugproj
#SBATCH --qos=qos-ugproj
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 3-00:00:00
#SBATCH -o /home/projects/crml-prj10844/g1_4d_mlp/slurm/logs/%x_%j.out
# Train the 4D (pelvis xy + ball xy) CompDiffuser planner. Default data = the 53D model's; override DATA / LOGBASE:
#   DATA=~/g1_diffusion/data/g1soccer_kicks_right.npz LOGBASE=$PWD/runs/diffusion4d_kicks sbatch slurm/diffusion4d.sbatch
set -e
source /home/projects/crml-prj10844/miniforge3/etc/profile.d/conda.sh
conda activate compdfu_ogb_release
cd /home/projects/crml-prj10844/g1_4d_mlp/comp_diffuser_release
nvidia-smi --query-gpu=name,memory.total --format=csv
WANDB_MODE=disabled G1SOCCER_DATA=${DATA:-$HOME/g1_diffusion/data/g1soccer_kick_big.npz} \
G1SOCCER_LOGBASE=${LOGBASE:-/home/projects/crml-prj10844/g1_4d_mlp/runs/diffusion4d} \
G1SOCCER_STEPS=${STEPS:-200000} G1SOCCER_BATCH=${BATCH:-128} G1SOCCER_SAVES=${SAVES:-5} \
python diffuser/ogb_task/ogb_maze_v1/train_ogb_stgl_sml.py \
    --config config/g1_soccer/g1Soc_o4d_DiTd768_PadBuf_ts512_fs4_h128_ovlp48.py
