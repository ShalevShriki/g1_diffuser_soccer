#!/bin/bash
#SBATCH -J g4fsim
#SBATCH -p part-ugproj
#SBATCH --qos=qos-ugproj
#SBATCH -c 32
#SBATCH --mem=96G
#SBATCH -t 6:00:00
#SBATCH -o /home/projects/crml-prj10844/g1_4d_mlp/slurm/logs/%x_%j.out
# Full pipeline test, stage 3: simulate the plan files (+ scripted CFgen) on runs/full_eval/problems.npz
#   PLANS="a=runs/full_eval/x.npz b=..." OUT=runs/full_eval/sim_x.json sbatch slurm/full_eval_sim.sbatch
set -e
source /home/projects/crml-prj10844/miniforge3/etc/profile.d/conda.sh
conda activate omnicontact
cd /home/projects/crml-prj10844/g1_4d_mlp
export OMNICONTACT_ORT_THREADS=1 OMP_NUM_THREADS=1
python g1_4d/full_eval.py sim --problems runs/full_eval/problems.npz --plans $PLANS --workers 30 --out $OUT 2>&1 \
  | grep "full_eval\|Error\|Traceback"
