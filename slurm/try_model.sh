#!/bin/bash
#SBATCH -J g4try
#SBATCH -p part-ugproj
#SBATCH --qos=qos-ugproj
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 1:00:00
#SBATCH --exclude=ece-ugproj1
#SBATCH -o /home/shalevshriki/g1_diffusion/try/slurm_%j.log
# Run one diffusion model in the simulator and get videos (real robot + the planner's light blue shadow + map).
#
#   bash   ~/g1_diffusion/try/try_model.sh [MODEL] [TASK] [N] [SEED]      on this computer
#   sbatch ~/g1_diffusion/try/try_model.sh [MODEL] [TASK] [N] [SEED]      on the cluster
#
#   MODEL  trained on dribble + kick:  14dim (best, default) | 4dim | 14dim_again | 14dim_moredata | 14dim_reg | 12dim | 12dim_recover
#   MODEL  trained on kicks only:      4dim_kick | 6dim_kick | 14dim_kick      (TASK must be kick)
#   TASK   dribble (walk, dribble, kick; default) | kick (walk and kick, goal close to the ball)
#   N      number of episodes = number of videos (default 3)
#   SEED   which start positions (default 500); another number gives other positions
# Extra settings, written before the command, for example:  DIST=6 bash ~/g1_diffusion/try/try_model.sh 14dim dribble 3 500
#   DIST=6         distance from the ball to the goal in m: farther goal = longer dribble (2.5 to about 10; default: 2.3 to 6, different per episode)
#   KICK_AT=2      kick when the ball is this close to the goal (2, 3 or 4 m; default 2: from farther away the ball does not reach the goal)
#   UNTIL_GOAL=0   stop after one kick (TRIES=2: two); 1: go on until the ball is at the goal. Default: 1 for dribble, 0 for kick
#   VIDEOS=4       make only this many videos of the N episodes
#
# Videos: ~/g1_diffusion/try/<MODEL>_<TASK>_s<SEED>/   (with _dist6 or _untilgoal at the end when set; the same command again replaces the folder)
MODEL=${1:-14dim}; TASK=${2:-dribble}; N=${3:-3}; SEED=${4:-500}; DIST=${DIST:-0}; KICK_AT=${KICK_AT:-2}; UG=$UNTIL_GOAL; UNTIL_GOAL=${UNTIL_GOAL:-1}
export G1_4D_ROOT=/home/projects/crml-prj10844/g1_4d_mlp PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl OMNICONTACT_ORT_THREADS=1 OMP_NUM_THREADS=2
T=$HOME/g1_diffusion/try; OUT=$T/${MODEL}_${TASK}_s${SEED}; [ "$DIST" != 0 ] && OUT=${OUT}_dist$DIST
[ "$UG" = 1 ] && [[ $TASK = kick || $MODEL = *_kick ]] && OUT=${OUT}_untilgoal
MLP=mlp6d_taps_aug8; S=""; KICKONLY=0
case $MODEL in                                        # run folder, checkpoint label (old runs: state_40000 = 80k steps; new runs: state_60000 = 80k)
  14dim)          R=diffusion14d_ms_v4;   E=40000 ;;
  14dim_again)    R=diffusion14d_v4_rep2; E=60000 ;;
  14dim_moredata) R=diffusion14d_v5;      E=180000 ;;
  14dim_reg)      R=diffusion14d_v4_reg;  E=60000 ;;
  12dim)          R=diffusion12d_ms_v3;   E=40000 ;;
  12dim_recover)  R=diffusion12d_ms_v4;   E=40000 ;;
  4dim)           R=diffusion10d_ms;      E=40000; MLP=mlp_taps_aug8 ;;            # 4D path + goal, switching distance and stage
  4dim_kick)      R=diffusion14d_ms_v4;   E=40000; KICKONLY=1               # the 14D is only loaded, the kick model plans everything
                  S="--switch rule --kick-run runs/diffusion4d_joined --kick-epoch 40000 --kick-mlp runs/mlp_kmt_aug8/mlp.npz" ;;
  6dim_kick)      R=diffusion14d_ms_v4;   E=40000; KICKONLY=1
                  S="--switch rule --kick-run runs/diffusion6d_joined_hw05 --kick-epoch 40000 --kick-mlp runs/mlp6d_kmt_aug8/mlp.npz" ;;
  14dim_kick)     R=$HOME/g1_diffusion/kickonly/diffusion14d_kickonly; E=40000; KICKONLY=1 ;;
  *) echo "unknown MODEL '$MODEL'"; grep -E '^#   (MODEL|TASK)' "$0"; exit 1 ;;
esac
[ $KICKONLY = 1 ] && TASK=kick
case $TASK in
  dribble) A="--tell-thr $KICK_AT --dist $DIST --carrot 4" ;;
  kick)    A="--near --thr 2.6 --tell-thr 3"; UNTIL_GOAL=${UG:-0} ;;            # ball 1.5 to 2.5 m from the goal, one kick
  *) echo "unknown TASK '$TASK': dribble or kick"; exit 1 ;;
esac
[ "$UNTIL_GOAL" = 1 ] && A="$A --until-goal --max-plans 30" || A="$A --kick-tries ${TRIES:-1}"
cd $G1_4D_ROOT || exit 1
ls $R/g1soccer-kick-v0/diffusion/*/state_$E.pt runs/$R/g1soccer-kick-v0/diffusion/*/state_$E.pt 2>/dev/null | grep -q . || { echo "$MODEL has no checkpoint state_$E yet"; exit 1; }
rm -rf "$OUT"; mkdir -p "$OUT"
source /home/projects/crml-prj10844/miniforge3/etc/profile.d/conda.sh
PORT=$((20000 + RANDOM % 20000)); L=$OUT/planner.log
case $R in /*) ;; *) R=runs/$R ;; esac
RUN=$(ls -d $R/g1soccer-kick-v0/diffusion/*/ | head -1)
K=${S#*--kick-run }; echo "1/3 loading $MODEL ($([ -n "$S" ] && echo "${K%% *}" || echo "$R"), state_$E) ..."
conda activate compdfu_ogb_release
python $HOME/g1_diffusion/bump/server_ms2.py $S --run-dir "${RUN%/}" --epoch $E --mlp "$G1_4D_ROOT/runs/$MLP/mlp.npz" --port $PORT > "$L" 2>&1 &
P=$!; trap 'kill $P 2>/dev/null' EXIT
for i in $(seq 200); do
  grep -q "ready on" "$L" && break
  kill -0 $P 2>/dev/null || { echo "the planner did not start:"; tail -5 "$L"; exit 1; }
  sleep 2
done
echo "2/3 simulating $N episodes ..."
conda activate omnicontact
python $HOME/g1_diffusion/bump/sim_ms3.py --n $N --seed $SEED --workers $((N < 6 ? N : 6)) --shadow $N $A --port $PORT --out "$OUT/sim.npz" > "$OUT/sim.log" 2>&1
[ -s "$OUT/sim.json" ] || { echo "the simulation failed:"; tail -8 "$OUT/sim.log"; exit 1; }
kill $P 2>/dev/null
echo "3/3 making the videos ..."
python $HOME/g1_diffusion/shadow/render_shadow.py "$OUT/sim.npz" --eps $(seq 0 $((${VIDEOS:-$N} - 1))) --out "$OUT" --workers 3 > "$OUT/render.log" 2>&1
python - "$OUT" <<'P'
import json, os, sys
o = sys.argv[1]; rows = json.load(open(o + "/sim.json"))["rows"]
for r in rows:
    a, b = f"{o}/shadow_ep{r['ep_id']:03d}.mp4", f"{o}/episode_{r['ep_id'] + 1}_{'goal' if r['at_goal'] else 'NO_GOAL'}.mp4"
    k = ", then ".join(f"{'kick' if q['outcome'] == 'kick' else 'weak kick'} {q['speed']:.1f} m/s" for q in r.get("kicks", [])) or "no kick"
    e = " | robot fell" * bool(r.get("fell")) + " | ball lost" * bool(r.get("lost")) + " | a tap missed the ball" * (r.get("taps_touched", 0) < r.get("n_taps", 0))
    e += " | wrong direction" * (r["outcome"] == "kick" and r.get("goal_err", 0) > 45) + f" | {r['why']}" * bool(r.get("why"))
    e = "" if r["at_goal"] else e + f" | ball stopped {r['goal_gap']:.1f} m from the goal"
    if os.path.exists(a): os.replace(a, b)
    print(f"  {'goal   ' if r['at_goal'] else 'no goal'} {r['start_dist']:.1f} m to the goal, {r.get('n_taps', 0)} taps, {k}{e} -> {b if os.path.exists(b) else '(no video)'}")
print(f"{sum(r['at_goal'] for r in rows)} of {len(rows)}: ball at the goal, robot did not fall")
P
