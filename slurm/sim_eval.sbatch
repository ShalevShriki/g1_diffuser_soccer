#!/bin/bash
#SBATCH -J g4sim
#SBATCH -p part-ugproj
#SBATCH --qos=qos-ugproj
#SBATCH -c 16
#SBATCH --mem=48G
#SBATCH -t 08:00:00
#SBATCH -o /home/projects/crml-prj10844/g1_4d_mlp/slurm/logs/%x_%j.out
# Simulator test of a trained MLP: CFgen vs perfect 53D plan vs recorded 4D -> MLP.
#   NAME=mlp_v1 sbatch slurm/sim_eval.sbatch
set -e
source /home/projects/crml-prj10844/miniforge3/etc/profile.d/conda.sh
conda activate omnicontact
cd /home/projects/crml-prj10844/g1_4d_mlp
export OMNICONTACT_ORT_THREADS=1 OMP_NUM_THREADS=1
python g1_4d/sim_eval.py runs/$NAME/mlp.npz --n ${N:-64} --workers 14 --out runs/$NAME/sim_eval.json 2>&1 \
  | grep -v "^\[omnicontact\]\|^\[Diffusion\]"
