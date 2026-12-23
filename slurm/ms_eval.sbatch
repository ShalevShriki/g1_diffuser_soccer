#!/bin/bash
#SBATCH -J g4ms
#SBATCH -p part-ugproj
#SBATCH --qos=qos-ugproj
#SBATCH --gres=gpu:1
#SBATCH -c 12
#SBATCH --mem=32G
#SBATCH -t 4:00:00
#SBATCH --no-requeue
#SBATCH -o /home/projects/crml-prj10844/g1_4d_mlp/slurm/logs/%x_%j.out
# Closed-loop test of a walk -> dribble -> kick diffusion (ms_server.py + sim_multistage.py on one node), 96 fixed layouts.
#   TAG=h12v3_200k RUN=runs/diffusion12d_ms_v3 EPOCH=160000 [MLP=runs/mlp6d_taps_aug8/mlp.npz N=96 VIDEO=12 SEED=77 SERVER_ARGS="" SIM_ARGS=""] \
#       sbatch --exclude=ece-ugproj1 slurm/ms_eval.sbatch          (EPOCH = file label: state_160000.pt = 200k steps)
cd /home/projects/crml-prj10844/g1_4d_mlp
source /home/projects/crml-prj10844/miniforge3/etc/profile.d/conda.sh
set -e
R=$(ls -d $RUN/g1soccer-kick-v0/diffusion/*/ | head -1); R=${R%/}
PORT=$((20000 + SLURM_JOB_ID % 20000)); L=slurm/logs/ms_server_$SLURM_JOB_ID.log
conda activate compdfu_ogb_release
python g1_4d/ms_server.py --run-dir $R --epoch $EPOCH --mlp ${MLP:-runs/mlp6d_taps_aug8/mlp.npz} --port $PORT ${SERVER_ARGS:-} > $L 2>&1 &
P=$!; trap "kill $P 2>/dev/null" EXIT
for i in $(seq 200); do grep -q "ready on" $L && break; kill -0 $P || { tail -20 $L; exit 1; }; sleep 3; done
conda activate omnicontact
export OMNICONTACT_ORT_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
python g1_4d/sim_multistage.py --n ${N:-96} --seed ${SEED:-77} --workers 8 --video ${VIDEO:-0} --port $PORT ${SIM_ARGS:-} --out runs/ms_eval/$TAG.npz 2>&1 | grep "ms_sim\|Error"
