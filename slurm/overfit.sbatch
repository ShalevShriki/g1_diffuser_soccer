#!/bin/bash
#SBATCH -J g4of
#SBATCH -p part-ugproj
#SBATCH --qos=qos-ugproj
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=40G
#SBATCH -t 12:00:00
#SBATCH --no-requeue
#SBATCH -o /home/projects/crml-prj10844/g1_4d_mlp/slurm/logs/%x_%j.out
# Overfitting tests of one diffusion run, all checkpoints:  ARGS="--run runs/... --held ... --out runs/overfit/x.json" sbatch ...
source /home/projects/crml-prj10844/miniforge3/etc/profile.d/conda.sh; conda activate compdfu_ogb_release
cd /home/projects/crml-prj10844/g1_4d_mlp
python g1_4d/diag_overfit.py $ARGS 2>&1 | grep --line-buffered -a -v "ddim steps\|it/s\]\|i_c=\|tmp_idx"
