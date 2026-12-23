# g1_4d_mlp: 4D CompDiffuser planner + reference MLP + frozen CF-Track (design A)

Mentor's proposal: the diffusion plans only **4D** (robot pelvis x, y and ball x, y) and an
**MLP does the rest**. We use design A from `../CompDiffuser_OmniContact_4D_Soccer.md`:
the MLP produces the *reference motion*, and the pretrained CF-Track tracker still does
balance and joint control.

```
start (robot, ball) + ball goal
        │
        ▼
4D CompDiffuser  ──►  plan (H, 4) at 10 Hz: pelvis xy, ball xy          (runs/diffusion4d)
        │
        ▼
reference MLP (rolled forward at 10 Hz)  ──►  53D whole-body plan      (g1_4d/expander.py)
        │   pelvis z, heading, roll/pitch, 29 joints, contacts; ankles by FK
        ▼
DFgen_direct (existing)  ──►  CF-Track reference (5 bodies × 11 offsets + contacts)
        ▼
CF-Track (frozen ONNX)  ──►  29 joint targets ──► MuJoCo
```

The MLP's output is the same 53D format the existing whole-body planner produces, so the
simulator side (OmniContact, DFgen_direct, CF-Track, socket client) is unchanged.

**Best result: walk → dribble → kick until the ball is in the goal (2026-12-16/17, layouts never used for choosing anything).**
`diffusion14d_ms_v4` at 80k steps (`--epoch 40000`) + `mlp6d_taps_aug8`. "At the goal" = the ball passes within 0.45 m of the goal point
(the goal is 0.9 m wide) and the robot does not fall. Older numbers below say "good" = a real kick roughly toward the goal, which is not a goal.

| setting (`home_scripts/bump/server_ms2.py` + `sim_ms3.py`) | layouts | ball at the goal |
|---|---|---|
| before: kick from 2 / 3 / 4 m, two tries | 192 (seeds 87, 88) | 51 (27%) |
| kick from 2 m (`--tell-thr 2`) | same | 100 (52%) |
| + plan again until the ball is at the goal (`--until-goal`) | same | 154 (80%) |
| **+ goal shown at most 4 m ahead (`--carrot 4`), walk to a ball that rolled away** | **192 new (seeds 90, 91)** | **167 (87%)**, 22 falls |
| same, the robot must still stand at the end | 96 (seed 94) | 87 (91%) |
| goal 6 m / 10 m from the ball | 48 each (seed 89) | 43 (90%) / 31 (65%) |
| 4D dribble + kick model (`diffusion10d_ms`), best setting | 192 (seeds 90, 91) | 79 (41%), 76 falls |
| one kick only, ball 1.5-2.5 m from the goal: 14D / 14D trained on kicks only / 6D kicks / 4D kicks | 192 (seeds 92, 93) | 19% / 15% / 21% / 13% |

So one kick rarely reaches the goal with any model; planning again after every touch and every kick is what helps.
Try it with videos (planner shadow + map): `bash slurm/try_model.sh 14dim dribble 3 700` (`DIST=6` for a longer dribble; models and options in its header).
The data behind this model, how each file was built, and its pitfalls: `data_clean/README.md`.

**Walk → kick (2026-12-12, 128 fixed problems, strict kicks, mean of 3 runs with a 2 mm random ball shift):**
6D diffusion (4D + heading, heading loss weight 0.05) on the walk + kick data (`g1soccer_kicks_joined_clean.npz`), run
`diffusion6d_joined_hw05`, at 80k of 200k steps, with `mlp6d_kmt_aug8`, planned with `--pin-reach 0.6 --pick-consistent
--n-samples 32`: **91 kicks** (92, 96, 84), 86 within 30 deg of the goal, 23 at >= 2 m/s, 0 rejected, 0.3 misses.
4D on the same data 79, 4D on kick clips only 48, scripted CFgen 6.
At 200k steps: 85 kicks, but 40 at >= 2 m/s.

**Walk -> dribble -> kick, closed loop (2026-12-14, new layouts not used for choosing anything):** the 14-dim diffusion `diffusion14d_ms_v4` at
**80k steps** (`--epoch 40000`) with `mlp6d_taps_aug8` plans again after every tap and decides itself when to kick.
"Good" = no fall, every tap touches, ball not lost, strict kick within 45 deg of the goal.

| | good |
|---|---|
| one kick allowed, 864 layouts | **57%** |
| a second kick allowed when the first was too weak (`sim_multistage.py --kick-tries 2`), 384 layouts | **71%** (first try in the same episodes: 60%) |
| best newer training (`diffusion14d_v5` at 200k, 2.3 times the dribble + kick data), one kick / two kicks | 53% / 68% |

Do not use the old model's 200k checkpoint, and more training or less overfitting did not give a better robot: see [OVERFITTING_REPORT.md](OVERFITTING_REPORT.md).
Tried without a gain, all off by default: choosing strong taps (`--strong`), kick position (`--kick-stance`), smoothed kick path (`--smooth-kick 10:4`), a walk + kick
specialist for the kick (`--kick-run`, "stage switch"), planning without holding the ball still (`--free-ball`).
Videos: `runs/videos/2026-12-13/`, second tries in `runs/videos/2026-12-14/`.

On one machine the simulator is deterministic: repeats need `JITTER=2 JSEED=1..3` (`slurm/full_eval_sim.sbatch`).

## Layout

| path | what |
|---|---|
| `comp_diffuser_release/` | copy of the team's comp_diffuser (code only; old checkpoints stay in `../comp_diffuser_release/logs`). New: `config/g1_soccer/g1Soc_o4d_*.py` |
| `OmniContact_sim2sim/` | copy of the team's OmniContact sim2sim (with DFgen_direct, recorders, robust_pool; no videos) |
| `g1_4d/state4d.py` | 4D / 53D layouts, what the MLP predicts |
| `g1_4d/features.py` | MLP inputs and targets (one numpy implementation for training and inference); `kick_step`, `touch_step`, optional kick marker |
| `g1_4d/data_report.py` | what is in the recorded data (→ `data/data_report.json`) |
| `g1_4d/build_mlp_data.py` | recorded 53D episodes → MLP training arrays, clip-level splits |
| `g1_4d/mlp_model.py` | torch model, `.npz` export, numpy forward |
| `g1_4d/train_mlp.py` | training |
| `g1_4d/expander.py` | 4D plan → 53D plan (numpy + mujoco only) |
| `g1_4d/eval_rollout.py` | offline: recorded 4D → MLP → compare with the recording |
| `g1_4d/sim_eval.py` | simulator: CFgen vs perfect 53D plan vs recorded 4D → MLP, through CF-Track |
| `g1_4d/sim_compare.py` | simulator: several MLPs on the same CFgen + held-out human problems, scored by real kicks |
| `g1_4d/planner4d_server.py` | 4D planner server: diffusion samples 4D → MLP expands to 53D → same reply as the 53D server |
| `g1_4d/kick_outcome.py` | strict labels from the simulated ball: miss / touch / kick (+ direction, foot, speed) |
| `g1_4d/clip_tools.py` | human clip ↔ pose sequence; mirror, still ball, time warp, CFgen states → clip |
| `g1_4d/gen_kicks.py` | new kick episodes: edited human clips + mirrored CFgen, simulated and labelled |
| `g1_4d/mirror53.py` | exact left/right mirror and rigid move of 53D episodes (right-foot-only training) |
| `g1_4d/gen_dribble.py` | dribbling episodes: chained small right-foot taps, optional direction changes (CFgen blocks), per-step labels |
| `g1_4d/debug_mlp.py` | sanity check: trained MLP vs trivial baselines (average, copy pose, untrained net) |
| `g1_4d/full_eval.py` | full pipeline test: `problems` → `plan` (4D+MLP or 53D diffusion) → `reexpand` (same 4D, other MLP) → `sim` |
| `g1_4d/render_full_eval.py` | videos of saved full-pipeline plans, with the plan drawn in the scene and the outcome measured |
| `g1_4d/trace_full_eval.py` | one simulated episode step by step: planned vs reference vs real pelvis, planned vs real ball |
| `g1_4d/diag_swing.py` | offline: does the MLP make a kick swing on human / diffusion 4D plans |
| `g1_4d/gen_walk.py` | walking episodes: walk to a pose / to the ball's kick stance and stop (CFgen blocks), per-step labels |
| `g1_4d/gen_dribble_kick.py`, `kick_library.py` | simulated dribble -> kick episodes with a switching distance (`--thr`); library of human kicks to continue from; `--bump` = recovery data (the ball is suddenly elsewhere) |
| `g1_4d/build_joined_data.py`, `se2.py` | walk joined to kick clips (more starts), `--clean` heading repair, ball-goal frame |
| `g1_4d/build_multistage_data.py` | diffusion file with goal, walk / dribble / kick and switching-distance columns; `--neutral-actions` ("walk" wherever we plan again) and `--recover` for v4; `--salvage` adds cut episodes (off, untested) |
| `comp_diffuser_release/config/g1_soccer/g1Soc_o10d_*.py` | first dribble + kick diffusion (4D plan + goal + switching distance + action), run `diffusion10d_ms`; `g1Soc_o12d_*` / `diffusion12d_ms` = + heading; data `multistage_thr234_first_v2.npz`; `g1Soc_o14d_*` / `diffusion14d_ms_v4` = + robot position relative to the ball; `*_v4` = trained on `multistage_v4.npz` with recoveries |
| `runs/mlp_taps_aug8` (4D plans), `runs/mlp6d_taps_aug8` (+ heading, better), `g1_4d/build_tap_data.py`, `g1_4d/eval_taps.py` | MLP for plans with several touches (dribble -> kick), its extra data and offline check |
| `g1_4d/ms_server.py`, `g1_4d/sim_multistage.py` | closed-loop test: plan, one touch, plan again, until the diffusion decides to kick; results in `runs/ms_eval/` |
| `OVERFITTING_REPORT.md`, `g1_4d/diag_overfit.py`, `slurm/overfit.sbatch`, `ckpt_table.py`, `train_curve.py`, `fig_overfit.py` | why 200k steps are worse than 80k: training against new episodes for every checkpoint, figures in `runs/figures/overfit/` |
| `g1_4d/weak_kicks.py` | what separates weak kicks from strict ones in the closed-loop results |
| `g1_4d/kick_test.py`, `kick_swap.py`, `kick_smooth.py` | one kick from 200 recorded starts: recording / recorded path + MLP / diffusion + MLP; paths with exchanged parts; smoothing, free ball and faster swing |
| `runs/diffusion14d_v4_aug`, `_v4_reg`, `_v5`, `_v5_aug` | trainings A-D of the report: moved and turned windows / lower learning rate + weight decay + dropout / more data / all; `diffusion14d_v4_rep2` = second training of the old recipe. Labels = steps - 20k (`180000` = 200k) |
| `g1_4d/weak_taps.py`, `g1_4d/swap_test.py` | planned tap strength against the real result; plans mixed from two checkpoints |
| `comp_diffuser_release/diffuser/g1_soccer/ms_train_tools.py` | training options for the 14-dim model: moved and turned windows, loss on unseen episodes (`probe.jsonl`) |
| `slurm/ms_eval.sbatch` | the same closed-loop test as a cluster job (96 layouts) |
| `g1_4d/tap_test.py` | one tap from a clean start: recording / + MLP / + diffusion, shows which part loses the tap |
| `g1_4d/planner_ms.py`, `g1_4d/diag_multistage.py` | planner for that model (path + action), and the check that it switches to the kick at the given distance |
| `g1_4d/skill_labels.py` | per-step skill label (stand / walk / kick / tap) for every episode file |
| `g1_4d/build_kick_only_data.py` | diffusion training file with strict kicks only, right-foot canonical, cut after the kick |
| `g1_4d/render_gen_kick.py`, `render_gallery.py` | videos of generated episodes, captioned with what happened |
| `g1_4d/compare_sims.py` | kicks over repeated sim runs + paired differences between arms with a bootstrap interval |
| `g1_4d/plan_consistency.py`, `diag_start_jump.py`, `diag_generalize.py`, `diag_jump_by_distance.py` | does the planned still ball stay at its real start: from plan files / raw samples per checkpoint, condition and distance |
| `slurm/*.sbatch` | `mlp.sbatch` (build+train+offline eval), `sim_eval.sbatch`, `sim_compare.sbatch`, `mlp_debug.sbatch` (step-0 eval + shuffled-target control), `gen_kicks.sbatch`, `diffusion4d.sbatch` |
| `data/`, `runs/` | MLP datasets, MLP runs, `runs/diffusion4d/` checkpoints |
| `g1_4d/render_shadow.py` | videos with the planner's "shadow" (see-through planned robot and ball) and a map of each plan |
| `slurm/try_model.sh` | one command: planner + simulator + shadow videos for any of our models (`MODEL TASK N SEED`) |
| `home_scripts/` | copies of the scripts in `~/g1_diffusion/` behind the newest results (project over its disk limit): `bump/` closed-loop server and simulator with `--until-goal --tell-thr --carrot`, result tables; `try/`, `shadow/`, `kickonly/`, `pick_test/`. They use absolute paths |
| `data_clean/` | docs, file lists and scripts for the data of the 14D model (the data itself stays on the cluster / OneDrive) |

Recorded data is reused, not re-recorded: `~/g1_diffusion/data/g1soccer_kick_big.npz`
(5016 episodes: 2847 CFgen + 2169 HF human-kick replays through CF-Track) and
`g1soccer_kick_big_heldout.npz` (642 HF test-split episodes). The 4D plan is columns
(0, 1, 11, 12) of these 53D states. The Hugging Face soccer subset (all five tasks) is in
`../data/OmniContact-Dataset/`.

## MLP

Per 10 Hz step t, in the frame of the robot at t (origin = pelvis xy, x axis = heading):

- input: proprio at t and t−1 (pelvis z, roll, pitch, 29 joints, 2 contact flags), the 4D plan
  from t−5 to t+20 (2 s ahead), optionally which foot kicks
- output: the next 5 steps of pelvis z, heading change, roll, pitch, 29 joints, 2 contact logits
- rollout: use the first predicted step, append, repeat. The heading comes only from the MLP
  (the 4D plan has none)

Default 4 × 1024 MLP with LayerNorm + SiLU (3.5M params), MSE on normalised continuous outputs
+ BCE on contacts, Gaussian noise on the proprio inputs against rollout drift.
Used since `mlp_v1_reg`: 3 × 512 (0.71M params), dropout 0.2, 2× input noise, weight decay 1e-2, 20k steps.

For diffusion plans (since 2026-12-10, `mlp_kmt_aug8`): the input also gets a **kick marker**, a one-hot over
the 26 window rows marking the step where the planned ball starts to move (`touch_step`, same rule in training
and in the expander; `build_mlp_data.py --kick-marker --marker-at touch`), and training shifts the planned ball
by N(0, 8 cm) per sample and jitters the planned pelvis rows by N(0, 2 cm) (`train_mlp.py --win-ball-shift 0.08
--win-pelvis-jitter 0.02`). Without both, the MLP only swings when the 4D looks exactly like a recorded CFgen
kick, which diffusion plans never do. The expander's contact flag (`plan_contacts`, contact mode "plan") is on
the swinging foot at that same touch step.

The MLP in the code, in the order data flows:

| step | where |
|---|---|
| what it predicts (36 numbers per step) | `g1_4d/state4d.py` (`REST_NAMES`, `rest_of`, `proprio_of`) |
| one training sample / one inference input | `g1_4d/features.py` (`sequence_samples` for training, `step_input` for inference: same code) |
| training arrays from recorded episodes | `g1_4d/build_mlp_data.py` (`build`) |
| the network | `g1_4d/mlp_model.py` (`RefMLP`; `NumpyMLP` runs the exported `.npz` without torch) |
| training loop | `g1_4d/train_mlp.py` (`main`) |
| using it: 4D plan → 53D plan, one 10 Hz step at a time | `g1_4d/expander.py` (`Expander.expand`) |

## What was done, step by step

Every step, with why, the numbers and where the outputs are, is in [PROGRESS.md](PROGRESS.md), in order:
setup and data report → first MLPs → learning curve (more data helps) → 4D planner server →
new kick data (mirrored / still ball / speed / left-foot CFgen) → strict kick labels (touched is not a kick)
→ generator bug found and data regenerated → right-foot-only vs both-feet comparison → dribbling generator
→ full pipeline test with the real diffusion planners (`full_eval.py`) → fixes found by tracing it: contact
timing, ball pinning in the 4D sampler, kick marker + 4D augmentation in the MLP, contact on the swinging foot
→ retraining the 4D diffusion on strict kicks only → data for a multi-skill planner (walking, dribbling with
turns, per-step skill labels) → 6D diffusion (+ heading) → ball-pin / candidate-consistency fix for plans that
roll the still ball away (a third of the kick clips start with a pass) → 8D diffusion (+ ball velocity)
→ walk + kick data joined from recordings (6D: 91 of 128 kicks) → dribble → kick data and planners that switch at a told distance
(10, 12, 14 dims) → planning again after every tap → recovery data → overfitting checks (`OVERFITTING_REPORT.md`)
→ "good" is not a goal → plan until the ball is at the goal, kick from 2 m, moving target: 87% of balls at the goal.

## How to run

```bash
# try a trained model, with videos (walk -> dribble -> kick until the goal; or `kick` for one kick)
bash slurm/try_model.sh 14dim dribble 3 700          # output: ~/g1_diffusion/try/14dim_dribble_s700/

source /home/projects/crml-prj10844/miniforge3/etc/profile.d/conda.sh
cd /home/projects/crml-prj10844/g1_4d_mlp

# MLP: build data, train, offline rollout eval (compdfu_ogb_release env, GPU)
NAME=mlp_v1 sbatch slurm/mlp.sbatch                                  # add BUILD_ARGS="--use-foot" etc.
# simulator test (omnicontact env, CPU)
NAME=mlp_v1 sbatch slurm/sim_eval.sbatch
# 4D diffusion planner
sbatch slurm/diffusion4d.sbatch

# locally
conda activate compdfu_ogb_release
python g1_4d/build_mlp_data.py --out data/mlp_dev_off0 --offsets 0   # 1 decimation offset, 18 s
python g1_4d/train_mlp.py --data data/mlp_dev_off0 --out runs/dev --steps 3000
python g1_4d/eval_rollout.py runs/dev/mlp.npz --n 40
conda activate omnicontact
python g1_4d/sim_eval.py runs/dev/mlp.npz --n 4 --workers 4
```

Progress and results: [PROGRESS.md](PROGRESS.md).
Multi-stage (walk / dribble / kick) design: [MULTISTAGE_PLAN.md](MULTISTAGE_PLAN.md).

## Repository

GitHub: https://github.com/ShalevShriki/g1_diffuser_soccer (renamed from G1_4d_mlp; the old address redirects). While the project folder
is over its disk limit, commits are made from a clone in the home folder. Git holds the code, configs, slurm scripts and
docs. `data/` (70 GB) and `runs/` (16 GB of checkpoints and videos) stay on the cluster and are listed in
`.gitignore`. `OmniContact_sim2sim/` is copied in as plain files, including our local changes, from
https://github.com/Ingrid789/OmniContact_sim2sim (its own `.git` is kept locally but not pushed).
