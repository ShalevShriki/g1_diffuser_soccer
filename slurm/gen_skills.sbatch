#!/bin/bash
#SBATCH -J g4skill
#SBATCH -p part-ugproj
#SBATCH --qos=qos-ugproj
#SBATCH -c 32
#SBATCH --mem=80G
#SBATCH -t 12:00:00
#SBATCH -o /home/projects/crml-prj10844/g1_4d_mlp/slurm/logs/%x_%j.out
# Skill data for a multi-skill planner (CFgen blocks tracked by CF-Track in MuJoCo).
#   KIND=walk    N=4000 SEED=31 SHARD="0 2" OUT=walk/walk_0.npz sbatch slurm/gen_skills.sbatch
#   KIND=dribble N=2000 SEED=21 SHARD="0 1" ARGS="--n-taps-range 4 10 --turn-prob 0.3 --fast" OUT=dribble/dribble_v2_fast.npz sbatch ...
#   KIND=dribble_kick N=6000 SEED=41 SHARD="0 1" WORKERS=20 ARGS="--thr 2 3 4" OUT=dribble_kick/dk_thr234.npz sbatch ...
set -e
source /home/projects/crml-prj10844/miniforge3/etc/profile.d/conda.sh
conda activate omnicontact
cd /home/projects/crml-prj10844/g1_4d_mlp
export OMNICONTACT_ORT_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
python g1_4d/gen_${KIND}.py --n $N --seed $SEED --shard $SHARD --workers ${WORKERS:-30} ${ARGS:-} \
    --out $HOME/g1_diffusion/data/$OUT 2>&1 | grep -v "^\[omnicontact\]\|^\[runner\]" | grep -v "^\[$KIND\] ep "
