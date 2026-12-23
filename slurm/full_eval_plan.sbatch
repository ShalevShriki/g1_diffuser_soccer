#!/bin/bash
#SBATCH -J g4plan
#SBATCH -p part-ugproj
#SBATCH --qos=qos-ugproj
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 6:00:00
#SBATCH -o /home/projects/crml-prj10844/g1_4d_mlp/slurm/logs/%x_%j.out
# Full pipeline test, stage 2: plans from the 4D (+MLP) and the 53D planner for runs/full_eval/problems.npz
#   TAG=ck80k EPOCH4D=40000 W4D=ema MLP=runs/mlp_gen_right/mlp.npz sbatch slurm/full_eval_plan.sbatch
set -e
source /home/projects/crml-prj10844/miniforge3/etc/profile.d/conda.sh
conda activate compdfu_ogb_release
cd /home/projects/crml-prj10844/g1_4d_mlp
R4=${R4:-runs/diffusion4d/g1soccer-kick-v0/diffusion/g1Soc_o4d_DiTd768_PadBuf_ts512_fs4_h128_ovlp48_T512}
R53=$HOME/g1_diffusion/logs_big/g1soccer-kick-v0/diffusion/g1Soc_o53d_DiTd768_PadBuf_ts512_fs4_h128_ovlp48_T512
D=runs/full_eval
TAG=${TAG:-run}
for CM in ${CMS:-plan mlp}; do
  python g1_4d/full_eval.py plan --problems $D/problems.npz --planner 4d --run-dir $R4 --epoch ${EPOCH4D:-latest} \
      --weights ${W4D:-auto} --mlp ${MLP:-runs/mlp_gen_right/mlp.npz} --contact-mode $CM --pin-reach ${PIN_REACH:-0} --out $D/plans_4d_${CM}_$TAG.npz \
      2>&1 | grep "full_eval\|Error\|Traceback\|G1Planner"
done
if [ "${SKIP53:-0}" != "1" ]; then
  python g1_4d/full_eval.py plan --problems $D/problems.npz --planner 53d --run-dir $R53 \
      --out $D/plans_53d.npz 2>&1 | grep "full_eval\|Error\|Traceback\|G1Planner"
fi
