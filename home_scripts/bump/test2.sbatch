#!/bin/bash
#SBATCH -J g4goal
#SBATCH -p part-ugproj
#SBATCH --qos=qos-ugproj
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH --mem=32G
#SBATCH -t 3:00:00
#SBATCH --no-requeue
#SBATCH -o /home/shalevshriki/g1_diffusion/bump/logs/%x_%j.out
# TAG=.. SEED=.. [N=96 SERVER_ARGS= SIM_ARGS= RUN= EPOCH= WORKERS=8]
W=$HOME/g1_diffusion/bump; export G1_4D_ROOT=/home/projects/crml-prj10844/g1_4d_mlp PYTHONDONTWRITEBYTECODE=1
cd $G1_4D_ROOT; source /home/projects/crml-prj10844/miniforge3/etc/profile.d/conda.sh; conda activate compdfu_ogb_release
R=$(ls -d ${RUN:-runs/diffusion14d_ms_v4}/g1soccer-kick-v0/diffusion/*/ | head -1); PORT=$((20000 + RANDOM % 20000)); L=$W/logs/server_$TAG.log
python $W/server_ms.py --run-dir $G1_4D_ROOT/${R%/} --epoch ${EPOCH:-40000} --mlp $G1_4D_ROOT/runs/mlp6d_taps_aug8/mlp.npz --port $PORT ${SERVER_ARGS:-} > $L 2>&1 &
P=$!; trap "kill $P 2>/dev/null" EXIT
for i in $(seq 200); do grep -q "ready on" $L && break; kill -0 $P || { tail -20 $L; exit 1; }; sleep 3; done
conda activate omnicontact; export OMNICONTACT_ORT_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
python $W/sim_ms2.py --n ${N:-96} --seed $SEED --workers ${WORKERS:-8} --shadow 24 --port $PORT ${SIM_ARGS:-} --out $W/out/$TAG.npz 2>&1 | grep "ms_sim\|Error\|line "
