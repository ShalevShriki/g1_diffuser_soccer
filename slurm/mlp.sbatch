#!/bin/bash
#SBATCH -J g4mlp
#SBATCH -p part-ugproj
#SBATCH --qos=qos-ugproj
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -o /home/projects/crml-prj10844/g1_4d_mlp/slurm/logs/%x_%j.out
# Build the MLP dataset (if missing), train the reference MLP, run the offline rollout eval.
#   NAME=mlp_v1 BUILD_ARGS="" TRAIN_ARGS="" sbatch slurm/mlp.sbatch
set -e
ROOT=/home/projects/crml-prj10844/g1_4d_mlp
source /home/projects/crml-prj10844/miniforge3/etc/profile.d/conda.sh
conda activate compdfu_ogb_release
cd $ROOT
export OMP_NUM_THREADS=4
NAME=${NAME:-mlp_v1}
DATA=${DATA:-$ROOT/data/$NAME}
OUT=$ROOT/runs/$NAME
nvidia-smi --query-gpu=name,memory.total --format=csv
[ -e $DATA/feat_cfg.json ] || python g1_4d/build_mlp_data.py --out $DATA $BUILD_ARGS
python g1_4d/train_mlp.py --data $DATA --out $OUT ${TRAIN_ARGS:-}
python g1_4d/eval_rollout.py $OUT/mlp.npz --n ${EVAL_N:-200} --out $OUT/rollout.json
