#!/bin/bash
#SBATCH -J g4cmp
#SBATCH -p part-ugproj
#SBATCH --qos=qos-ugproj
#SBATCH -c 32
#SBATCH --mem=96G
#SBATCH -t 12:00:00
#SBATCH -o /home/projects/crml-prj10844/g1_4d_mlp/slurm/logs/%x_%j.out
# Simulator comparison of reference MLPs, scored by real kicks.
#   OUT=runs/compare_foot MODELS="a=runs/x/mlp.npz b=..." sbatch slurm/sim_compare.sbatch
set -e
source /home/projects/crml-prj10844/miniforge3/etc/profile.d/conda.sh
conda activate omnicontact
cd /home/projects/crml-prj10844/g1_4d_mlp
export OMNICONTACT_ORT_THREADS=1 OMP_NUM_THREADS=1
python g1_4d/sim_compare.py --models $MODELS --n-cfgen ${NCF:-64} --n-human ${NHU:-160} --workers 30 \
    --out $OUT/sim_compare.json 2>&1 | grep "^\[compare\]\|Error\|Traceback"
