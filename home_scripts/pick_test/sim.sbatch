#!/bin/bash
#SBATCH -J g4pickS
#SBATCH -p part-ugproj
#SBATCH --qos=qos-ugproj
#SBATCH -c 32
#SBATCH --mem=96G
#SBATCH -t 4:00:00
#SBATCH -a 1-5
#SBATCH -o /home/shalevshriki/g1_diffusion/pick_test/logs/%x_%A_%a.out
set -e
source /home/projects/crml-prj10844/miniforge3/etc/profile.d/conda.sh; conda activate omnicontact
cd /home/projects/crml-prj10844/g1_4d_mlp; export OMNICONTACT_ORT_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python g1_4d/full_eval.py sim --problems runs/full_eval/problems.npz --plans old=/home/shalevshriki/g1_diffusion/pick_test/plans_old.npz fix=/home/shalevshriki/g1_diffusion/pick_test/plans_fix.npz none=/home/shalevshriki/g1_diffusion/pick_test/plans_none.npz --workers 30 --jitter-mm 2 --jitter-seed $SLURM_ARRAY_TASK_ID --out /home/shalevshriki/g1_diffusion/pick_test/sim_r$SLURM_ARRAY_TASK_ID.json
