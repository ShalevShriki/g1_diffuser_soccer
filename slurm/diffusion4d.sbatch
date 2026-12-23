#!/bin/bash
#SBATCH -J g4dfu
#SBATCH -p part-ugproj
#SBATCH --qos=qos-ugproj
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=40G
#SBATCH -t 3-00:00:00
#SBATCH --no-requeue
#SBATCH -o /home/projects/crml-prj10844/g1_4d_mlp/slurm/logs/%x_%j.out
# Train the 4D (pelvis xy + ball xy) CompDiffuser planner. Default data = the 53D model's; override DATA / LOGBASE:
#   DATA=~/g1_diffusion/data/g1soccer_kicks_right.npz LOGBASE=$PWD/runs/diffusion4d_kicks sbatch slurm/diffusion4d.sbatch
#   6D (+ heading): CONFIG=g1Soc_o6d_DiTd768_PadBuf_ts512_fs4_h128_ovlp48 LOGBASE=$PWD/runs/diffusion6d_kicks ...
#   8D (+ heading + ball vxy): CONFIG=g1Soc_o8d_DiTd768_PadBuf_ts512_fs4_h128_ovlp48 LOGBASE=$PWD/runs/diffusion8d_kicks ...
#   stopped by the cluster (preemption)? It is not restarted (a restart begins at step 0 and overwrites the checkpoints):
#   submit again with G1SOCCER_RESUME=<last state_*.pt>
#   loss tests: G1SOCCER_DIMW=1,1,1,1,0.05,0.05 (loss weight per dim) or G1SOCCER_DIMDROP=0.5 (hide dims 4+); exported env is passed on
#   14D training options (2026-12-13; see the config): G1SOCCER_AUG=0.5 G1SOCCER_COSINE=1 G1SOCCER_CLIP=1.0 G1SOCCER_WD=0.01
#   G1SOCCER_DROPOUT=0.1 G1SOCCER_PROBE=<unseen episodes.npz> G1SOCCER_PROBE_SKIP=1324 G1SOCCER_SAVERAW=0 SAVES=10
set -e
source /home/projects/crml-prj10844/miniforge3/etc/profile.d/conda.sh
conda activate compdfu_ogb_release
cd /home/projects/crml-prj10844/g1_4d_mlp/comp_diffuser_release
nvidia-smi --query-gpu=name,memory.total --format=csv
WANDB_MODE=disabled G1SOCCER_DATA=${DATA:-$HOME/g1_diffusion/data/g1soccer_kick_big.npz} \
G1SOCCER_LOGBASE=${LOGBASE:-/home/projects/crml-prj10844/g1_4d_mlp/runs/diffusion4d} \
G1SOCCER_STEPS=${STEPS:-200000} G1SOCCER_BATCH=${BATCH:-128} G1SOCCER_SAVES=${SAVES:-5} \
python diffuser/ogb_task/ogb_maze_v1/train_ogb_stgl_sml.py \
    --config config/g1_soccer/${CONFIG:-g1Soc_o4d_DiTd768_PadBuf_ts512_fs4_h128_ovlp48}.py
