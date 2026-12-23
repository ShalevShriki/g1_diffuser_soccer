#!/bin/bash
#SBATCH -J g4v5
#SBATCH -p part-ugproj
#SBATCH --qos=qos-ugproj
#SBATCH -c 4
#SBATCH --mem=90G
#SBATCH -t 3:00:00
#SBATCH -o /home/projects/crml-prj10844/g1_4d_mlp/slurm/logs/%x_%j.out
# multistage_v5.npz = multistage_v4.npz (same episodes, same order) + dk5_0..2 + bump5_0..2 (36,000 more simulated runs)
set -e
source /home/projects/crml-prj10844/miniforge3/etc/profile.d/conda.sh; conda activate compdfu_ogb_release
cd /home/projects/crml-prj10844/g1_4d_mlp; K=$HOME/g1_diffusion/data/dribble_kick
python -u g1_4d/build_multistage_data.py --recover --neutral-actions --kick-approach 0.5 --slim-actions \
    --dribble-kicks $K/dk_thr234.npz $K/dk2_0.npz $K/dk2_1.npz $K/bump_0.npz $K/bump_1.npz \
                    $K/dk5_0.npz $K/dk5_1.npz $K/dk5_2.npz $K/bump5_0.npz $K/bump5_1.npz $K/bump5_2.npz \
    --out $HOME/g1_diffusion/data/multistage_v5.npz
