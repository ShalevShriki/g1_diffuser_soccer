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
| `g1_4d/trace_full_eval.py` | one simulated episode step by step: planned vs reference vs real pelvis, planned vs real ball |
| `g1_4d/diag_swing.py` | offline: does the MLP make a kick swing on human / diffusion 4D plans |
| `g1_4d/gen_walk.py` | walking episodes: walk to a pose / to the ball's kick stance and stop (CFgen blocks), per-step labels |
| `g1_4d/skill_labels.py` | per-step skill label (stand / walk / kick / tap) for every episode file |
| `g1_4d/build_kick_only_data.py` | diffusion training file with strict kicks only, right-foot canonical, cut after the kick |
| `g1_4d/render_gen_kick.py`, `render_gallery.py` | videos of generated episodes, captioned with what happened |
| `slurm/*.sbatch` | `mlp.sbatch` (build+train+offline eval), `sim_eval.sbatch`, `sim_compare.sbatch`, `mlp_debug.sbatch` (step-0 eval + shuffled-target control), `gen_kicks.sbatch`, `diffusion4d.sbatch` |
| `data/`, `runs/` | MLP datasets, MLP runs, `runs/diffusion4d/` checkpoints |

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
turns, per-step skill labels).

## How to run

```bash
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

## Repository

GitHub: https://github.com/ShalevShriki/G1_4d_mlp (private). Git holds the code, configs, slurm scripts and
docs. `data/` (70 GB) and `runs/` (16 GB of checkpoints and videos) stay on the cluster and are listed in
`.gitignore`. `OmniContact_sim2sim/` is copied in as plain files, including our local changes, from
https://github.com/Ingrid789/OmniContact_sim2sim (its own `.git` is kept locally but not pushed).
