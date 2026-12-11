#!/bin/bash
#SBATCH -J g4gen
#SBATCH -p part-ugproj
#SBATCH --qos=qos-ugproj
#SBATCH -c 32
#SBATCH --mem=80G
#SBATCH -t 12:00:00
#SBATCH -o /home/projects/crml-prj10844/g1_4d_mlp/slurm/logs/%x_%j.out
# New kick episodes (mirrored / still-ball / time-warped human kicks, left-foot CFgen walk-ups).
#   SHARD=0 NSHARD=4 sbatch slurm/gen_kicks.sbatch   (rerun = resume)
set -e
source /home/projects/crml-prj10844/miniforge3/etc/profile.d/conda.sh
conda activate omnicontact
cd /home/projects/crml-prj10844/g1_4d_mlp
export OMNICONTACT_ORT_THREADS=1 OMP_NUM_THREADS=1
python g1_4d/gen_kicks.py --augment ${AUGMENT:-3} --workers ${WORKERS:-24} --shard $SHARD $NSHARD \
    --out $HOME/g1_diffusion/data/gen/gen_${SHARD}.npz 2>&1 | grep -v "^\[omnicontact\]\|^\[runner\]"
