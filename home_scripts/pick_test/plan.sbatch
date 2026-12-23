#!/bin/bash
#SBATCH -J g4pickP
#SBATCH -p part-ugproj
#SBATCH --qos=qos-ugproj
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 2:00:00
#SBATCH -o /home/shalevshriki/g1_diffusion/pick_test/logs/%x_%j.out
set -e
source /home/projects/crml-prj10844/miniforge3/etc/profile.d/conda.sh; conda activate compdfu_ogb_release
cd /home/projects/crml-prj10844/g1_4d_mlp; export G1_4D_ROOT=$PWD PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl WANDB_MODE=disabled
python /home/shalevshriki/g1_diffusion/pick_test/pick_test.py /home/shalevshriki/g1_diffusion/pick_test
