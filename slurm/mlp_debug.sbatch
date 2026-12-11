#!/bin/bash
#SBATCH -J g4dbg
#SBATCH -p part-ugproj
#SBATCH --qos=qos-ugproj
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 2:00:00
#SBATCH -o /home/projects/crml-prj10844/g1_4d_mlp/slurm/logs/%x_%j.out
# Debug: is the MLP really training? Real run and shuffled-target control, evaluated from step 0.
set -e
source /home/projects/crml-prj10844/miniforge3/etc/profile.d/conda.sh
conda activate compdfu_ogb_release
cd /home/projects/crml-prj10844/g1_4d_mlp
nvidia-smi --query-gpu=name,memory.total --format=csv
(while true; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader | sed 's/^/[gpu] /'; sleep 5; done) &
MON=$!
TR="--hidden 512 --layers 3 --dropout 0.2 --noise 2 --wd 1e-2 --steps 20000 --eval-every 500 --eval-at-start"
echo "===== REAL ====="
python g1_4d/train_mlp.py --data data/mlp_gen_right --out runs/debug_real $TR
echo "===== CONTROL: shuffled targets ====="
python g1_4d/train_mlp.py --data data/mlp_gen_right --out runs/debug_shuffled $TR --shuffle-targets
kill $MON
