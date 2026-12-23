# Progress log: 4D planner + reference MLP (design A)

Design and layout: [README.md](README.md). Background: `../CompDiffuser_OmniContact_4D_Soccer.md`.

## 2026-12-10: setup and first results

### Done
- New folder with code-only copies of comp_diffuser_release and OmniContact_sim2sim. The old folders are untouched.
- Data: the full Hugging Face soccer subset (5 tasks, 965 clips) was already in `../data/OmniContact-Dataset/`,
  so nothing new was downloaded. Box tasks are not needed. All training uses the existing CF-Track replays
  (`~/g1_diffusion/data/g1soccer_kick_big*.npz`).
- `g1_4d/` package: features (train = inference, verified identical), MLP training, numpy inference
  (matches torch to 7e-6), ankle FK (matches the recorded ankles to 6e-8), offline rollout eval, simulator eval.
- 4D CompDiffuser config `comp_diffuser_release/config/g1_soccer/g1Soc_o4d_*` (columns 0,1,11,12, same
  network as the 53D model). Smoke test trains; 200k-step run submitted (job 197320).

### What the data contains (`data/data_report.json`)

| | episodes | distinct clips | kick foot L / R | ball rolling at start | first contact (median) | joint motion (std) |
|---|---|---|---|---|---|---|
| CFgen | 2847 | (generator) | 0 / 2847 | 0% | 8.7 s (walk up, then kick) | 0.024 rad (legs only) |
| HF train | 1842 | 424 | 950 / 892 | 81% | 0.9 s (one-touch) | 0.18 rad |
| HF val | 327 | 74 | 156 / 171 | 77% | 1.2 s | 0.19 rad |
| HF test (held out) | 642 | 146 | 345 / 297 | 85% | 0.9 s | 0.18 rad |

Each HF clip appears with up to 6 rotations; splits are by clip.

### MLP results (job 197297 `mlp_v1`, 197298 `mlp_v1_foot`)
Teacher-forced (one step): val joint RMSE 3.0°, test 4.6°. Best val at step 4–6k of 60k: it overfits after that.

Offline rollout (recorded 4D + start pose → whole episode, 200 episodes per group):

| | joint err | heading err | contact found | right foot | plausible kick* |
|---|---|---|---|---|---|
| CFgen val | 0.8° | 6.5° | 100% | 100% | 86% |
| HF val | 20.4° | 32° | 79% | 59% | 33% |
| HF test | 19.7° | 32° | 75% | 62% | 33% |

\* contact within 0.3 s of the recording, right foot, ankle within 0.15 m of the ball or within 8 cm of the recording's own distance.
The foot input (`mlp_v1_foot`) did not change the offline numbers.

Simulator, 64 new CFgen-style problems (ball still, seed 911), CF-Track executes everything:

| | touched | falls | median ball direction err |
|---|---|---|---|
| A: CFgen | 50/64 | 0 | 15° |
| B: perfect recorded 53D plan | 48–50/64 | 1 | 19° |
| C: recorded 4D → MLP (`mlp_v1`) | 37/64 | 0 | 15° |
| C: recorded 4D → MLP + foot input (`mlp_v1_foot`) | 42/64 | 0 | 10.5° |

### Reading so far
- **Walk-up kicks at a still ball (CFgen-style): the 4D idea works.** The MLP rebuilds the motion
  almost exactly offline. In simulation it loses 8–13 touches out of 64 against a perfect plan,
  with no falls and no rejected plans. The misses look like foot placement (ankle ~4 cm farther from the ball).
- **Human kicks: the 4D path does not fix the motion.** Heading is off by ~30° and joints by ~20°.
  Only a third of the kicks are plausible, and the model overfits early.

### Is more data needed?
- The HF soccer data is all downloaded, so there is no more recorded human data to fetch.
- Some gaps can't be closed by adding more of the same:
  1. Our test task is a ball lying still, but 81% of the human clips start with the ball rolling.
  2. Only 498 distinct human kick clips (from ~90 captures per direction).
  3. The 4D plan has no heading, so different human kicks share the same 4D path.
- Learning curve (`mlp_v1_frac50`, `mlp_v1_frac25`) and regularised model (`mlp_v1_reg`): pending.
  If error keeps falling from 25% → 50% → 100% of the clips, more data helps. Cheapest source:
  left/right mirroring of the HF replays (doubles them and balances feet), then sim-generated
  still-ball kicks. If the curve is flat, the limit is what 4D can express, and the fix is
  conditioning (e.g. kick foot / approach heading), not data.

### Jobs
| job | what | status |
|---|---|---|
| 197297 / 197312 | mlp_v1 train + sim | done |
| 197298 / 197313 | mlp_v1_foot train + sim | done |
| 197321 / 197323 | mlp_v1_frac50 | running / queued |
| 197322 / 197324 | mlp_v1_frac25 | queued |
| 197341 / 197342 | mlp_v1_reg (512×3, dropout 0.2, more noise) | queued |
| 197320 | 4D diffusion, 200k steps → `runs/diffusion4d/` | running |

Cluster note: jobs landing on a node other than ece-ugproj2 died with `Cannot send after transport
endpoint shutdown` (broken /home/projects mount), so all jobs are pinned with `-w ece-ugproj2`.

### Next
1. Learning curve → data decision (above).
2. 4D planner server: wrap `G1Planner` for 4D (ball pinning and plan scoring use 4D indices) +
   `Expander` → reply with the 53D plan over the existing socket. OmniContact unchanged.
3. Simulator test on human-kick problems (needs the rolling-ball start of `record_hf_kicks.py`).
4. Foot-placement accuracy: weight the loss around contact, or inpaint the kicking ankle at the ball.

## 2026-12-10 (evening): learning curve, planner server, new data

### Learning curve and regularisation (HF held-out, offline rollout, 200 episodes)

| model | train clips | plausible kick | heading err | joint err |
|---|---|---|---|---|
| mlp_v1_frac25 | 25% | 25% | 40° | 19.5° |
| mlp_v1_frac50 | 50% | 22% | 42° | 19.1° |
| mlp_v1 | 100% | 33% | 32° | 19.7° |
| mlp_v1_reg (512×3, dropout 0.2, 2× noise, wd 1e-2) | 100% | **41%** | **21°** | **16.3°** |

±3% is noise at n=200. Going from 50% to 100% of the clips helped. Regularisation helped more.
**Verdict:** more data helps, but it doesn't fix everything. The best recipe so far is
the regularised model, and it is the default for the next runs.

### Simulator, all MLPs (64 CFgen-style problems, seed 911)
"good kick" = touched and ball direction within 30° of the goal. Identical CFgen reruns vary 32–38 (noise ±3).

| model | A CFgen | B perfect 53D plan | C recorded 4D → MLP |
|---|---|---|---|
| mlp_v1 | 36 | 30 | 29 |
| mlp_v1_foot | 34 | 29 | 27 |
| mlp_v1_frac50 | 37 | 33 | 38 |
| mlp_v1_frac25 | 38 | 31 | 45 |
| mlp_v1_reg | 32 | 30 | 38 |

**For walk-up kicks at a still ball, 4D → MLP is as good as the perfect 53D plan.** Plain "touched"
counts can mislead (one MLP touched 64/64, but with 28° direction error). Use good kicks.

### 4D planner server: `g1_4d/planner4d_server.py`
Subclass of the 53D `G1Planner`: samples 8 4D candidates (with K>1 stitching), expands each with the MLP
from the measured 53D start, and scores them with the 53D scoring (kick present, ball direction, no drift
before the kick, ankle reaches the ball). Replies with an (H, 53) plan over the same socket, so OmniContact
runs unchanged (`--reference-source Diffusion --dfu-mode direct`). Plumbing tested with random weights:
diffusion 1.4–2.7 s + MLP 0.4 s per request. Ball pinning is off (a 4D plan has no contact channel);
drift is penalised in scoring instead.

### New kick data: `g1_4d/gen_kicks.py` (+ `g1_4d/clip_tools.py`)
Clips are rebuilt from (base pose, joints, ball, contacts) by MuJoCo FK: exact for every body CF-Track reads.
Mirroring is verified exact. Variants:
- `hf_mirror`: human kicks mirrored left↔right (ball as recorded)
- `hf_still`, `hf_still_mirror`: human kicks with the ball lying still at the first foot contact
- `hf_speed`: human kicks at 0.8× / 1.25× speed, ball still, randomly mirrored
- `cfgen_mirror`: the 2847 CFgen walk-up kicks mirrored → **left-foot walk-up kicks** (not in the data before)

Labels come from the simulation, not folder names (mirroring would make those wrong): `ep_kick_foot`,
`ep_kick_dir_deg` (relative to robot heading), `ep_kick_label` (forward/left/right/back/none), `ep_kick_speed`,
plus `ep_variant`, `ep_mirrored`, `ep_speed_factor`, `ep_orig_ep`. `ep_clip` keeps the source clip, so test
captures stay held out. ~12k episodes, jobs 197420–197423 on ece-danielsoudry5 → `~/g1_diffusion/data/gen/gen_{0..3}.npz`.
A 20-episode test of all 5 variants: 0 errors, mirrored CFgen 4/4 touched (left foot).

Coordination: the other session (crml-prj10844-37) confirmed it is not generating data. It was told about these jobs.
Cluster: ece-ugproj1 still fails with the mount error; ece-danielsoudry5 and ece-ugproj2 work.

### Next
1. Generator done → merge (train/val/test by source clip, CFgen mirrors follow their source episode) →
   retrain mlp_reg on old + new data → offline + simulator eval (also left-foot problems).
2. 4D diffusion checkpoints (job 197320, ~01:00–02:00) → planner server → full simulator eval against the
   53D model (their numbers: 21/24 touched, 21° heading error).
3. Retrain the 4D diffusion on the enlarged data if the MLP benefits.

## 2026-12-10 (late): strict kick labels: most episodes are not kicks

"Touched" (any robot-ball contact) was too weak: it counts traps, pushes and grazes. New rule
(`g1_4d/kick_outcome.py`, from the simulated ball): **miss** = no contact; **touch** = contact, but
within 0.3 s the ball never reaches 1.5 m/s or never gains 1 m/s; **kick** = otherwise. Only kicks get
foot / direction / speed labels. The generated shards are relabelled (`ep_outcome`).

| data | episodes | miss | touch | **kick** |
|---|---|---|---|---|
| existing train file, CFgen | 2847 | 0% | 96% | **4%** |
| existing train file, HF | 2169 | 0% | 88% | **12%** |
| existing held-out, HF | 642 | 0% | 86% | **14%** |
| new cfgen_mirror (left foot) | 2847 | 5% | 91% | **1%** |
| new hf_mirror | 2271 | 40% | 45% | **9%** |
| new hf_still | 2271 | 40% | 45% | **10%** |
| new hf_still_mirror | 2271 | 43% | 44% | **10%** |
| new hf_speed | 2258 | 41% | 41% | **11%** |

(The existing files had misses and falls removed by the merge; the new shards still contain them, ~4% fell.)
CFgen "kicks" are soft by design: the ball leaves at ~1 m/s and rolls ~0.3 m. In most human "kick" clips the
first touch is a receive/trap of a rolling ball (strong first-touch kicks: 12–23% of the kick cases,
72% of pick-ball-and-kick). So "more data" means **more real kicks**, not more episodes.
The new data adds ~930 real kicks (both feet, all directions) to the ~370 in the existing training file.

Videos: `runs/videos/gen_demo_kick/all_variants.mp4` (captions show the strict outcome).

### Refinement (with the other session): kicks after a stop
Many human clips stop the ball first and kick it afterwards. The rule now looks for the kick at **any** moment
after the first touch (`ep_kick_tick`, `ep_kick_after_trap`). The foot comes from the reference contact flag
near the kick, or, when the reference marks none, from the ankle nearest the ball (`ep_kick_foot_from`).
Labels for the shared training files were written separately, not into them:
`data/labels_g1soccer_kick_big*.npz`.

| data | real kicks | foot L / R | directions (fwd / left / right / back) |
|---|---|---|---|
| existing train, CFgen | 123 / 2847 (4%) | 1 / 122 | 116 / 2 / 5 / 0 |
| existing train, HF | **626 / 2169 (29%)**, half after a stop | 294 / 332 | 344 / 147 / 116 / 19 |
| existing held-out, HF | 193 / 642 (30%) | | |
| new cfgen_mirror | 23 / 2847 (1%) | 23 / 0 | |
| new hf_mirror / hf_still / hf_still_mirror / hf_speed | 284 / 326 / 276 / 360 (12–16%) | ≈ balanced | all directions |

The new data adds **~1,250 real kicks** to ~750 in the existing training file.

## 2026-12-10 (night): bug in gen_kicks.py, new data regenerated

**The first generated shards were wrong; the numbers in the two tables above for the `new ...` rows are not valid.**
`run()` patched `record_hf_kicks.prepare_clip` to hand its clip to `run_job`, but `make_clip()` loaded the source clip
through the same function. So in every worker, each job after the first got **the previous job's finished clip**
(already mirrored / stilled / time-warped) instead of its own, and the changes stacked on top of each other.
Each episode is still a real simulation of the motion that was actually played, but its clip name, mirror flag,
speed factor and train/val/test split were wrong. Sign of it: simulated steps per clip-second ranged 22–157
(should be ~50 for every episode). The `cfgen_mirror` episodes were not affected.

This is also why the gallery re-runs "disagreed" with the dataset labels: the gallery rebuilt the correct clip.
The simulator itself is deterministic (same job, fresh process or after other jobs: identical result).
`record_hf_kicks.py` / `record_kick_dataset.py` (the other session's recorders) do not have this bug.

Fix: `make_clip` always uses the original `prepare_clip`; `run()` restores the patch after each job; new field
`ep_clip_len` (so the length can be checked against the named clip). Old shards kept in
`~/g1_diffusion/data/gen/buggy_chain_20261210/`, not to be used. Regenerated: jobs 198037–198040.

Regenerated shards (`~/g1_diffusion/data/gen/gen_{0..3}.npz`, 0 errors, labels via `kick_outcome.relabel_file`).
Check: every episode is exactly its own clip + 150 steps (3 s extra), so each played the right motion.

| variant | episodes | miss | touch | **kick** | foot L / R | fwd / left / right / back |
|---|---|---|---|---|---|---|
| hf_mirror | 2271 | 684 | 1105 | **482 (21%)** | 246 / 236 | 262 / 99 / 89 / 32 |
| hf_still | 2271 | 876 | 911 | **484 (21%)** | 227 / 257 | 260 / 127 / 87 / 10 |
| hf_still_mirror | 2271 | 876 | 896 | **499 (22%)** | 233 / 266 | 234 / 143 / 108 / 14 |
| hf_speed | 2271 | 849 | 930 | **492 (22%)** | 217 / 275 | 274 / 109 / 95 / 14 |
| cfgen_mirror | 2847 | 198 | 2625 | **24 (1%)** | 24 / 0 | 20 / 1 / 3 / 0 |

**~1,980 real kicks** (was ~1,250 with the bug), both feet, all directions.

Replays now reproduce the data exactly when the exact job is used. The shards stored `ep_angle` as float32, and
re-running with that rounded angle (~1e-8 rad off) flipped kick -> touch in several cases: many kicks are on the
edge. `ep_angle` is float64 from now on; `render_gallery.py` rebuilds the exact angle for older shards.
`runs/videos/gallery_v2/`: 12/12 outcomes match the dataset (one direction differs: the video measures it
against the robot's simulated heading, the dataset against the reference heading). Reference ghosts hidden.
Robust kicks (still a kick under small nudges) would be a better training / evaluation target.

## 2026-12-10 (night): right foot vs both feet; dribbling

### Right-foot-only vs both-feet MLP (`g1_4d/mirror53.py`, `build_mlp_data.py --foot-mode right`)
- `mirror53.py`: exact 53D left/right mirror and rigid move (checked: mirror twice = identity; FK ankles of
  mirrored / moved episodes match the ankle columns to 3e-7 m).
- Same 10,131 training episodes (existing + regenerated gen shards) in both; `right` mirrors every left-foot
  episode (kicking foot for real kicks, else the first foot to touch the ball): 6,145 mirrored.
  `mlp_gen_both` (198121), `mlp_gen_right` (198120), reg settings (512x3, dropout 0.2, noise 2, wd 1e-2, 20k).
  Offline test errors are nearly identical (dof RMSE 4.7 vs 4.9 deg).
- Note: DFgen_direct takes the first ball contact of either foot, so both feet are supported downstream.
- Simulator: `g1_4d/sim_compare.py` (job 198161): 64 CFgen + 160 held-out human still-ball kicks (test-split
  clips, mirrored to the right foot, cropped around the kick, moved to the robot's start), arms
  B (recorded 53D plan) / old (`mlp_v1_reg`) / both / right, scored by real kicks; decoder fallbacks never count.

### Dribbling (`g1_4d/gen_dribble.py`)
No dribbling exists in any data. Built from CFgen blocks: per tap walk straight to a stance behind the ball,
short settle, small slow swing (backswing 0.12–0.22 m vs 0.40, lift 0.06–0.09 vs 0.20, 22–30 frames), short
recover; the next tap is planned from where the ball will stop (decel 1 m/s^2), aimed at one far target.
Label `good`: no fall, every tap touched, ball within 1.5 m of the robot, >= 0.35 m per tap, within 30 deg.
Dev: 17/32 good (5 taps), 3/6 good (8 taps; the others missed one tap and still moved the ball 3.3–4.8 m),
0 falls. Videos: `runs/videos/dribble/`. Batch: 1,000 x 8 taps -> `~/g1_diffusion/data/dribble/dribble_0.npz`.

### Result: right-foot-only vs both feet (job 198161, `runs/compare_foot/sim_compare.json`)
Real kicks (strict rule; a plan the decoder rejects falls back to CFgen and never counts):

| problems | B: recorded 53D plan | old (`mlp_v1_reg`, old data) | both feet | right foot only |
|---|---|---|---|---|
| 160 held-out human still-ball kicks | 82 (51%) | 33 (21%), 76 rejected | **57 (36%)**, 30 rejected | **56 (35%)**, 32 rejected |
| ... of which within 30 deg | 50 | 20 | 26 | 28 |
| 64 CFgen walk-ups | 4 | 2 | 3 | 8 |
| all 224 | 86 (38%) | 35 (16%) | 60 (27%) | 64 (29%) |

- **The new data is what helped**: human kicks 21% -> 35–36%, rejected plans 76 -> ~31.
- **Right-only vs both is a tie.** Paired on the same problems: right-only kicks where both does not 29 times,
  the reverse 25 times (sign test p = 0.68). Right-only aims slightly better (35 vs 29 kicks within 30 deg,
  p = 0.46) and does better on CFgen problems (6 vs 1, p = 0.12): hints, not proof.
- Gap to the perfect plan: the MLP gets ~70% of B's kicks on human problems.
- Why plans are rejected: mostly "plan has no foot-ball contact" (14–18 per model), i.e. the MLP never
  switches the contact flag on; a few "plan's ball moves before the kick" (contact predicted too late).
  Next fix: take the contact time from the 4D plan itself (the step where the plan's ball starts to move).

### Dribble batch
`~/g1_diffusion/data/dribble/dribble_0.npz`: 1,000 episodes x 8 taps, 18 min on 14 local cores.
424 good (strict: every tap touched); 668 if one missed tap is allowed; 2 fell, 0 lost the ball.
Good ones: median 4.6 m along the chosen direction, 8.8 deg off. Episodes take ~27 s (8 taps, ~3.4 s per tap,
~0.17 m/s): slow, mostly the turn/settle pauses before each tap.
Correction: the first dribble videos played 2.5x too fast (frames assumed a 0.002 s physics step; the runner
uses 0.005 s). Fixed and re-rendered (`runs/videos/dribble/`, same episodes, now real time).

### Debug: is the MLP really training in ~1 minute? (yes) — `g1_4d/debug_mlp.py`, `slurm/mlp_debug.sbatch` (job 198349)
Question from the user: 1 minute seemed impossible (the old inverse dynamics took 4 days).
1. Baselines on 200k validation samples (`runs/mlp_gen_right/debug_baselines_val.json`):

   | | joints 0.1 s ahead | joints 0.5 s ahead | turn 0.5 s ahead | contact F1 (0.1 s) |
   |---|---|---|---|---|
   | predict the average | 15.8° | 15.8° | 10.7° | 0 |
   | copy current pose | 3.50° | 10.2° | 10.7° | 0.755 |
   | constant joint speed | 3.57° | 19.8° | 10.7° | 0.755 |
   | untrained network | 16.7° | 16.6° | 12.8° | 0.07 |
   | **trained MLP** | **3.37°** | **5.46°** | **5.46°** | 0.732 |

   0.1 s ahead is almost "copy the pose", which is why the old training log (first step only) looked flat.
   The learning shows 0.5 s ahead (2x better than copying). Contact at 0.1 s is no better than copying the flag.
2. Retrain with evaluation from step 0 (`train_mlp.py --eval-at-start`, now also logs `dof_last_rmse_deg`,
   steps/s, samples seen) and a control with shuffled targets (`--shuffle-targets`):
   - real: joints 0.5 s ahead 16.6° (step 0) -> 7.1° (step 500, 2 s) -> 5.9° (step 2000) -> 5.48° (step 20000);
     loss 0.34 -> 0.17
   - control (input-target pairs broken): stays at 15.8° = the "predict the average" baseline, loss ~1.1.
     So the real run learns the link from inputs to targets, not something trivial.
   - GPU at 100% the whole time, 11 GiB of data on the GPU, 357 steps/s, 82M samples seen = 13 passes over the
     6.4M training samples, 56 s.
   Most learning happens in the first ~2,000 steps (6 s); longer training would not help. Gains must come from
   data / targets (e.g. contact timing), not from training time.

## 2026-12-10 (late night): contact timing fix, crop after kick, full pipeline test

### Contact timing from the 4D plan (`expander.py`: `contact_mode="plan"`, `kick_step`, `plan_contacts`)
The MLP's contact flag is its weak spot (rejected plans: "no foot-ball contact"; debug: no better than copying
the flag). New option: the touch is put where the *planned* ball first gains speed (>= 0.3 m/s in one 10 Hz step
and >= 0.4 m/s), on the ankle nearest the ball, for 2 steps. Check on 200 recorded still-ball kicks: found in
200/200, median 0.04 s from the labelled kick, 74% within 0.2 s. Available in `sim_compare.py` (`name=mlp.npz@plan`)
and `planner4d_server.py --contact-mode plan`. Test: job 198443 (`runs/compare_contact/`), same 224 problems.

### Crop after the kick (`build_mlp_data.py --crop-after 1.5`)
Train/val episodes end 1.5 s after the kick (real kicks: labelled kick tick; otherwise the first reference foot-ball
contact), so the model stops learning "kick, then wander for 10 s". Test episodes stay whole.
Model: `mlp_gen_right_crop` (job 198442).

### Full pipeline test (`g1_4d/full_eval.py`): a real planner makes the plan
1. `problems`: 128 random kick problems (robot standing at the origin, ball 0.8–2.5 m, goal 1.5–4 m from the ball,
   seed 2024), with the exact 53D start state the simulator sends a planner -> `runs/full_eval/problems.npz`.
2. `plan` (GPU, `slurm/full_eval_plan.sbatch`, job 198446): 4D diffusion + `mlp_gen_right` (contact from MLP and
   from plan) and the other session's 53D diffusion (`state_160000`), same problems.
3. `sim`: every plan + the scripted CFgen kick, scored by real kicks toward the goal.
The 4D diffusion is still training (finishes ~01:25); this first pass uses the step-80k weights.
Note: checkpoint names lag one save: `state_40000.pt` holds the step ~80k weights, `state_0.pt` step ~40k.

### Contact rule v1 -> v2, first full-pipeline observations
- v1 on recorded plans (job 198443): human problems 51 -> 70 kicks, rejected plans 32 -> 4, kicks within 30 deg
  22 -> 38 (= the recorded-plan ceiling). But on CFgen problems it caused 25 rejections (soft pushes never "kick" the
  planned ball) -> keep the MLP's flags when the plan shows no kick.
- v1 on diffusion plans put the touch at step 0: the planned ball jitters a few cm per step. v2 (`kick_step`):
  the ball must move >= 0.2 m over the next 0.5 s, have moved < 0.15 m in the 0.3 s before, with the pelvis within
  0.8 m of it. On the 128 diffusion plans: no early false kicks; kick found in 103/128 (4D, step-80k weights) and
  128/128 (53D). Re-run: plans job 198467, recorded-plan comparison 198468.
- Both planners stand still ~4.2–4.5 s at the start and kick near the end of the 12.8 s plan (median 11.1–11.8 s).
- Figure `runs/figures/pipeline_example.png` (problem 3): the MLP's legs stay near the standing pose while the
  pelvis travels. That matches the data: CFgen walking references use the default joint pose
  (`CFgen_meta1_loco._append_loco_walk`, `dof_pos=DEFAULT_JOINT_POS_MJ`) and CF-Track makes the steps. The kick swing
  in this plan is small (right knee 25 -> 29 deg).

### Results: first full-pipeline sim (job 198465, step-80k 4D weights, 128 problems)
| arm | kicks | within 30° | touch only | miss | fell | rejected -> CFgen |
|---|---|---|---|---|---|---|
| CFgen scripted | 8 | 7 | 68 | 52 | 0 | – |
| 53D diffusion (other session) | 13 | 11 | 105 | 10 | 3 | 3 |
| 4D + MLP, contact from MLP | 0 | 0 | 94 | 34 | 2 | 127 |
| 4D + MLP, contact from plan (rule v1) | 0 | 0 | 17 | 111 | 0 | 0 |
Why the 4D arms got 0:
- MLP contact: the MLP never fires a contact on diffusion plans -> 125/128 "plan has no foot-ball contact" ->
  CFgen fallback (its touches are CFgen's, not the 4D pipeline's).
- Plan contact v1: all 128 contacts at step 0 (ball jitter), robot 1.6 m from the ball -> the strike was played
  from far away. With rule v2 the same plans give 104/128 contacts at ~92% of the plan, foot 0.36 m from the ball
  (53D: 0.34 m). Sim with v2 plans: job 198549 -> `runs/full_eval/sim_ck80k_v2.json`.

### Results: recorded-plan comparison with v2 contact (job 198468, `runs/compare_contact2`)
| model | human kicks /160 | within 30° | CFgen kicks /64 | rejected |
|---|---|---|---|---|
| B (recorded reference) | 76 | 38 | 2 | 3 |
| right (MLP contact) | 51 | 22 | 6 | 33 |
| right_plan | 57 | 26 | 3 | 2 |
| right_crop_plan | 52 | **32** | 0 | 1 |
| both_plan | 57 | 31 | 2 | 1 |
- Plan contact removes almost all rejections (33 -> 2) and adds kicks (+6 human).
- v2 is stricter than v1 (v1 gave right_plan 70 human kicks): its 0.8 m pelvis condition / 0.2 m move threshold
  miss some real kicks. Noise between runs is ~±5 kicks.
- Crop gives the best aim (median heading error 21° vs 32°) but not more kicks; right vs both is still a tie.

### Results: v2 contact on the 4D plans (job 198549) — still 0 kicks; cause found
| arm | kicks | touch | miss | rejected -> CFgen |
|---|---|---|---|---|
| CFgen scripted | 3 | 76 | 49 | – |
| 4D + MLP, plan contact v2 | 0 | 59 | 69 | 69 (44 "ball moves before the kick", 24 no contact) |
| 4D + MLP, MLP contact | 0 | 97 | 31 | 127 |
(CFgen gave 8 kicks in job 198465 and 3 here on the same problems: the scripted kick is right at the edge of
"kick" vs "touch", so its count is noisy.)

Trace (`g1_4d/trace_full_eval.py`). Note: `states` in `record_kick_dataset` stores the REFERENCE robot + the
real ball; the real robot is `pelvis_sim`. Cause of the misses:
- the planned ball wanders while it should be lying still: 1.26 m of pre-kick path, and at the planned kick it is
  0.23 m (median) from the real ball. The 53D planner has 0.00 m / 0.08 m because it pins the ball in denoising
  (`G1Planner._apply_pin`, up to its contact channel). The 4D planner had pinning switched off (no contact channel).
- the robot follows the plan, so it stands next to where the planned ball is, ~0.2 m off the real one.

Fix (`Planner4D._apply_pin`, on by default, `--no-pin-ball` for the old behaviour): in every denoising step the
ball is held at the measured start until the first step where the planned ball is > 0.3 m from it; after sampling
the pre-kick ball is snapped exactly. Only for a still ball and single-segment plans (like the 53D planner).
Also fixed: `planner4d_server.py` CLI did not pass `--contact-mode` to the planner.
Re-plan with the step-120k weights (`state_80000.pt`, labels lag one save), plan contact: job 198577 ->
sim job 198578 (`runs/full_eval/sim_ck120k_pin.json`).

### Results: pinned 4D plans (jobs 198577 plan, 198578 sim, step-120k weights) — 1 kick
| arm | kicks | within 30° | touch | miss | rejected |
|---|---|---|---|---|---|
| CFgen scripted | 2 | 2 | 81 | 45 | – |
| 53D diffusion | 14 | 11 | 96 | 18 | 3 |
| 4D + MLP (pinned, plan contact) | 1 | 1 | 13 | 114 | 0 |
Pinning works for placement: at the plan's kick the pelvis is 0.20 m from the REAL ball (53D: 0.18), no rejections.
But the MLP's reference has no kick swing: max kicking-ankle speed near the contact 0.24 m/s, lift 0.5 cm
(53D plans: 2.13 m/s, 19 cm). The robot walks up to the ball and stands there.

### Why the MLP makes no swing on diffusion plans (offline, `g1_4d/diag_swing.py` + scratch tests)
Swing = max ankle speed in the 1.5 s before the plan's kick step, MLP `mlp_gen_right`, 40 plans each:
| input | swing (median m/s) |
|---|---|
| recorded CFgen plan | 2.05 |
| recorded human plan | 1.88 |
| human plan + 6 s standing in front (long rollout) | 1.80 |
| diffusion plan (pinned) | 0.29 |
| diffusion, smoothed pelvis / smoothed ball / ball x3 after kick | 0.12–0.67 |
| diffusion, only the last 4 s / other start pose / other start yaw | 0.27–0.30 |
| diffusion, pelvis moved sideways to the CFgen offset | 0.28–0.33 |
| CFgen plan + pelvis jitter 3–6 mm / pinned-style ball jump | 1.98–2.17 |
| **diffusion plan with the last 1 s replaced by a real CFgen kick (rotated to fit)** | **2.01** |
Not the cause: rollout length, start state, heading (MLP yaw is ~7° off the kick direction in both), jitter.
The cause is the exact shape of the 4D around the kick: CFgen stands still ~0.25 m behind and 0.10 m beside
the ball for > 1 s, steps 7 cm forward, and the ball starts moving 2–3 steps later; the diffusion plans creep
forward, stand closer or nearer the kick line, and the ball jumps out. The MLP learned to trigger the swing
from those few-cm cues, so it is brittle to a planner that is only roughly right.

### Fix: tell the MLP when the kick is (`--kick-marker`)
`FeatCfg.kick_marker`: extra input of P+1+F = 26 dims, a one-hot of the window row that is the plan's kick step.
The kick step is `features.kick_step` on the 4D ball (moved here from expander.py, still importable from there),
the same rule in training (`sequence_samples`) and at run time (`Expander.expand`). Train/inference inputs
checked identical (max diff 0). Old models (no marker) load unchanged.
Model `mlp_gen_right_km` (job 198680): right-foot data + gen shards, reg settings, 20k steps.
New `full_eval.py reexpand`: expand the saved 4D plans with another MLP, so two MLPs are compared on the
exact same diffusion plans (checked: re-expanding with the planner's own MLP reproduces it, max diff 3e-5).

### Kick marker alone is not enough; + 4D-window augmentation works offline
`train_mlp.py --win-ball-shift S --win-pelvis-jitter J`: per training sample, shift all planned-ball rows of the
4D window by N(0, S) (one 2D offset per sample) and add N(0, J) per row to the planned pelvis rows (raw metres,
robot frame). Same data, 20k steps, ~1 min each. Swing (median m/s, 40 plans; share > 1 m/s):
| MLP | human plans | diffusion plans (pinned) | val dof RMSE |
|---|---|---|---|
| mlp_gen_right (old) | 1.88 (90%) | 0.29 (0%) | 3.38° |
| mlp_gen_right_km (marker) | 1.98 (93%) | 0.36 (7%) | 3.39° |
| mlp_aug5 (no marker, S 5 cm, J 1 cm) | 1.80 (90%) | 0.44 (10%) | 3.37° |
| mlp_km_aug5 (marker, 5 cm / 1 cm) | 1.82 (90%) | 0.65 (28%) | 3.37° |
| **mlp_km_aug8 (marker, 8 cm / 2 cm)** | 1.77 (82%) | **1.46 (88%)** | 3.37° |
Both parts are needed: the marker says when, the augmentation stops the swing from depending on the exact stance.
Validation accuracy is unchanged. Jobs 198680, 198712–198714; 12 cm / 3 cm variant: 198735.
Sim: same pinned 4D plans re-expanded with each MLP (`full_eval.py reexpand`), job 198739 -> `runs/full_eval/sim_km.json`.

### Results: swinging MLPs in sim (job 198739) — still 0 kicks; wrong foot flagged
| arm | kicks | touch | miss |
|---|---|---|---|
| CFgen scripted | 4 | 70 | 54 |
| 4D, old MLP (same plans, control) | 1 | 13 | 114 |
| 4D, mlp_km_aug8 | 0 | 12 | 116 |
| 4D, mlp_km_aug5 | 0 | 16 | 112 |
| 53D | 14 | 96 | 18 |
The planned reference now matches 53D (right ankle swing 2.02 vs 2.12 m/s, closest approach to the ball 0.13 m
in both), but `plan_contacts` flagged the LEFT foot in 97% of 4D plans (53D: right in 100%), ~5 steps before the
ball moves (53D: when it moves). It picked the ankle nearest the ball AT kick_step = the planted foot during the
backswing. CF-Track and the decoder were told to kick with the standing foot.
Fix (contact rule v3): touch at the step the planned ball has moved 5 cm from where it lay; foot = the ankle that
comes closest to the ball from kick_step to 3 steps after the touch; 3 steps (like 53D). Now right foot 128/128.
Sim with v3 contacts for mlp_km_aug5/8/12: job 198763 -> `runs/full_eval/sim_km_c3.json`.

### Results: v3 contacts (job 198763) — the foot reaches the ball, but pushes it
| arm | kicks | touch | miss | ball speed after touch (median / p90) |
|---|---|---|---|---|
| CFgen scripted | 7 | 76 | 45 | 1.06 / 1.48 |
| 4D + mlp_km_aug8 | 0 | 86 | 42 | 0.89 / 1.24 |
| 4D + mlp_km_aug5 | 1 | 80 | 47 | – |
| 4D + mlp_km_aug12 | 0 | 92 | 36 | 0.88 / 1.25 |
| 53D | 14 | 96 | 18 | 1.18 / 1.52 |
Touches 13 -> 86–92 (53D 96). The ball is pushed, not struck: the MLP's ankle speed peaks 2 steps BEFORE the
touch and is 0.16 m/s at the touch (53D: peak 1 step after, 0.69 m/s at the touch). The marker sat on
kick_step, whose lead before the ball moves differs between recordings (ball starts gradually) and pinned
diffusion plans (ball starts suddenly), so the swing came ~0.2–0.3 s early.
Fix: `FeatCfg.marker_at = "touch"` (`build_mlp_data.py --marker-at touch`): the marker marks `features.touch_step`
(ball moved 5 cm from rest), the same step the contact rule uses. Old models keep "kick_step".
Model `mlp_kmt_aug8` (job 198764).

### Results: touch-anchored marker (job 198789) — first real kicks from the 4D pipeline
| arm | kicks | within 30° | touch | miss | ball speed after touch (median / p90) |
|---|---|---|---|---|---|
| CFgen scripted | 1 | 1 | 75 | 52 | 1.12 / 1.37 |
| **4D + mlp_kmt_aug8** | **3** | 2 | **100** | 25 | 1.02 / 1.34 |
| 53D | 14 | 11 | 96 | 18 | 1.18 / 1.52 |
Ankle speed at the touch now 1.28 m/s (was 0.16; 53D 0.69). The 4D pipeline reaches the ball as often as
53D; what is left is a weaker strike. The CFgen scripted arm varies 1–8 kicks between runs on the same problems.
How far the 4D numbers moved tonight (same 128 problems): kicks 0 -> 3, touches 13 -> 100, misses 114 -> 25.
12 cm / 3 cm augmentation variant `mlp_kmt_aug12` (job 198785): sim job 198849 -> `runs/full_eval/sim_kmt12.json`.

### Retraining the 4D diffusion on real kicks only (job 198805, ~9 h)
Why: the current 4D diffusion learned from `g1soccer_kick_big.npz`, where 85% of episodes are touches, not kicks
(4,267 of 5,016) and the approach is CFgen's "stand next to the ball and push". Its plans can only describe
weak kicks.
`g1_4d/build_kick_only_data.py` -> `~/g1_diffusion/data/g1soccer_kicks_right.npz`: only strict kicks
(kick_outcome labels) from kick_big + the 4 gen shards; no falls; HF test-split clips excluded (they are the
sim_compare problems); left kicks mirrored to the right (884); cut 2 s after the kick; ep_goal = ball start + 3 m
along the ball's direction 0.5 s after the kick (the planner's terminal template uses it).
Result: 1,994 episodes (1,848 human-style, 146 CFgen), 4.5 h, median 6.8 s.
`slurm/diffusion4d.sbatch` now takes DATA / LOGBASE. Run: `runs/diffusion4d_kicks/`, 200k steps, ~6.4 steps/s
(ends ~09:00 2026-12-11). Same config as the first 4D run (DiT d768, H 128, overlap 48).
- `mlp_kmt_aug12` (job 198849): 3 kicks (0 within 30°), 108 touches, 17 misses (53D: 18), ball speed after the
  touch median 1.09 (aug8 1.02, 53D 1.18). aug8 repeated exactly (3 / 100 / 25): same plans give the same result.
  Keep aug8 as the default for now (its kicks go toward the goal); decide again on the retrained diffusion.

### Status at 23:55, 2026-12-10
- Pipeline fixes tonight: contact v2 → ball pinning in the 4D sampler → kick marker + 4D augmentation in the MLP →
  contact on the swinging foot (v3) → marker on the touch step. 4D pipeline on 128 problems: kicks 0 → 3,
  touches 13 → 100–108, misses 114 → 17–25. 53D: 14 / 96 / 18.
- Running: old-data 4D diffusion (197320, finishes ~01:25), kick-only 4D diffusion (198805, ~09:00).
- Next: plan the 128 problems with the kick-only diffusion + `mlp_kmt_aug8` (pinned, contact mode plan), simulate
  next to 53D; then the same with the final old-data checkpoint.

### 2026-12-11 07:10 — final-weights test queued
Old-data 4D diffusion finished (200k steps; final weights = `state_160000.pt`, labels lag one save).
`slurm/full_eval_plan.sbatch` now takes R4 (which 4D run). Queued, all with `mlp_kmt_aug8`, pinned, contact plan:
plan old final (200846), plan kick-only run after it finishes (200847, depends on 198805), sim of both + the
step-120k plans + 53D (200848) -> `runs/full_eval/sim_final.json`.
Note for comparison: the ant-soccer CompDiffuser runs were 2M steps (~10 h per 200k steps, ~100 h total);
the G1 4D / 53D runs are 200k steps at the same speed per step, i.e. 1/10 of the training.
- Old-data final weights planned: job 200846, 128/128 (`plans_4d_plan_final_old.npz`, step 199,995, EMA).

### Data for a multi-skill planner (2026-12-11)
Goal: later, one planner that knows several actions (walk to the ball, kick to (x, y), dribble, ...) and when
to switch between them. That needs (a) data with each action and the transitions between them, (b) a label of
which action is running at every step.
- `g1_4d/skill_labels.py`: one label per 50 Hz step, 0 stand / 1 walk / 2 kick / 3 tap / 4 trap (reserved).
  Generated data takes it from the CFgen phase of each reference frame (swing phases 13–15 = the action;
  otherwise walk/stand from the reference pelvis speed > 0.06 m/s or turn rate > 0.2 rad/s, 0.25 s smoothing).
  Recorded kick files: walk/stand from motion + KICK from 0.8 s before to 0.6 s after the strict-kick tick.
  Written for all kick files -> `data/skills_<file>.npz`: kick_big 31% stand / 68% walk / 1.8% kick;
  gen shards 34 / 64 / 1.7; kicks_right 18 / 65 / 17.
- `gen_dribble.py` v2: saves per-step `phase`, `skill`, `cmd_dir` (commanded direction); `--turn-prob` (30–90°
  direction change before a tap, from the 3rd tap), `--n-taps-range`, `--fast` (settle 4–12, recover 15–25
  frames), `--shard`. Quality now per tap against that tap's direction (good also needs >= 80% of taps moving
  the ball forward within 45°). Smoke test: 3/3 good, 2.2–4.6 m, turns present; labels 4% stand / 61% walk /
  35% tap.
- `g1_4d/gen_walk.py` (new): 1–3 legs per episode; each leg = walk to a random pose 0.5–3.5 m away (avoiding
  the ball) or walk to the right-foot kick stance behind the ball for a random kick direction (0.28 m behind,
  0.08 m left), then stand 0.5–2.5 s. CFgen walking blocks, tracked by CF-Track. Saves per-step `phase`,
  `skill`, `leg`, `cmd` (leg target x, y, yaw), `leg_mode`; per episode reached (REAL robot within 0.25 m /
  25° of every target), fell, touched, good. Smoke test: 6/6 good, end errors 3–24 cm, 2–21°.
- Cluster (`slurm/gen_skills.sbatch`): walk 4,000 episodes (200879, 200880 -> `~/g1_diffusion/data/walk/`),
  dribble v2 2,000 fast + 2,000 normal pauses, 4–10 taps, 30% turn chance (200881, 200882 ->
  `~/g1_diffusion/data/dribble/dribble_v2{_fast,}.npz`).
- Not covered yet: trapping a rolling ball (HF clips have receives: `ep_kick_after_trap`), passing to a moving
  target, turning with the ball at the feet.

### 2026-12-11 — pushed to GitHub

New git repo for this folder, pushed to https://github.com/ShalevShriki/G1_4d_mlp (588 files, 222 MB on
disk, 89 MB packed). Excluded via `.gitignore`: `data/` (70 GB), `runs/` (16 GB), Python caches.
`OmniContact_sim2sim/` is vendored as plain files with our uncommitted changes (222 files), not as a
submodule, so a clone has everything needed to run. Checkpoints still live only on the cluster.

### 6D test in parallel: plan = 4D + pelvis heading (2026-12-11)
Why: the MLP is weak on human-style motion (held-out human clips: 16–17° joint error, 25–34° heading error,
23–37% plausible kicks offline; CFgen: 1.3°, 4°, 92%). The 4D plan has no heading, so the MLP must guess it
from the pelvis path, which fails when humans step sideways/backwards or turn while walking.
6D = (pelvis x, y, ball x, y, heading cos, sin) = 53D columns (0, 1, 11, 12, 3, 4) (ball stays at 2:4, so pinning
and the contact rule are unchanged).
- Diffusion: `config/g1_soccer/g1Soc_o6d_DiTd768_PadBuf_ts512_fs4_h128_ovlp48.py` (4D config with obs_dim 6),
  same kick-only data as the new 4D run -> job 200930, `runs/diffusion6d_kicks/` (~9 h).
  `slurm/diffusion4d.sbatch` takes CONFIG.
- MLP: `FeatCfg.plan_dim` (4 default / 6). 6D: each window row also has the planned heading relative to the
  heading at t (cos, sin); the rollout's heading comes from the plan, not from the MLP's dyaw.
  `features.plan_cols`, `Expander.cfg_plan_cols`; eval_rollout / sim_compare / sim_eval / planner use them.
  Checks: 6D train/inference inputs identical (max diff 0); old 4D MLP output unchanged (7e-7).
  `build_mlp_data.py --plan-dim 6`; `mlp6d_kmt_aug8` = same settings as `mlp_kmt_aug8` (job 200937).
- MLP ceiling test (recorded human + CFgen plans, same 224 problems): 4D vs 6D MLP vs recorded reference,
  job 200939 -> `runs/compare_6d/`. Full pipeline with the 6D diffusion when it finishes (~17:00).
- Full pipeline 6D chained: plan job 200941 (after 200930 + 200937) -> sim (`runs/full_eval/sim_6d.json`, 6D vs 4D kick-only vs 53D).

### Results 2026-12-11 08:20 — kick-only 4D diffusion: 48 real kicks / 128 (53D: 13)
Full pipeline, same 128 problems, MLP `mlp_kmt_aug8`, pinned, contact mode plan (job 200848, `sim_final.json`):
| planner | kicks | within 30° | touch | miss | fell | rejected | ball speed after touch (median / p90) |
|---|---|---|---|---|---|---|---|
| CFgen scripted | 4 | 4 | 80 | 44 | 1 | – | 0.92 / 1.40 |
| 4D old data, step 120k | 3 | 1 | 95 | 30 | 0 | 0 | 1.10 / 1.36 |
| 4D old data, final (200k) | 2 | 1 | 108 | 18 | 0 | 0 | 1.00 / 1.32 |
| **4D kick-only data (200k)** | **48** | **26** | 74 | **6** | 3 | 11 | **1.34 / 1.84** |
| 53D (old data) | 13 | 11 | 105 | 10 | 3 | 3 | 1.17 / 1.51 |
- Training on strict kicks only was the missing piece: 37.5% real kicks (53D 10%), only 6 misses.
- Aim is looser than 53D: heading error of the kicks p25/50/75 = 8 / 26 / 48° (33 of 48 within 45°); 53D median 12°.
- 11 plans rejected by the decoder ("plan's ball moves 0.3–1.3 m before the kick"): the pinned span (ball within
  0.3 m of its start) and the decoder's kick time (first contact) disagree on those plans. To fix.
- The old-data final weights do not help (2 kicks): the data, not the training length, limited that model.

### Results: 4D vs 6D MLP (jobs 200937, 200939)
Offline rollout (recorded plans -> MLP; heading in 6D comes from the recorded plan, so 0 by construction):
| MLP | joint error CFgen / human val / human test | plausible kick human val / test |
|---|---|---|
| mlp_kmt_aug8 (4D) | 1.3 / 16.4 / 16.6° | 0.23 / 0.30 |
| mlp6d_kmt_aug8 (6D) | 1.3 / **11.5 / 13.8°** | **0.34 / 0.43** |
MLP ceiling in sim (recorded plans -> MLP -> CF-Track, `runs/compare_6d/`):
| | human kicks /160 | within 30° | CFgen kicks /64 |
|---|---|---|---|
| recorded reference (B) | 76 | 38 | 1 |
| 4D MLP | 73 | 40 | 3 |
| 6D MLP | 74 | 37 | 1 |
- With plan contacts + marker, the 4D MLP now keeps 96% of the recorded reference's kicks (old MLP: 57/76 = 75%).
- 6D is clearly better offline (human joint error -30%, plausible kicks +40%) but equal in sim on recorded plans:
  CF-Track absorbs the joint-level differences. The real test is the 6D diffusion (job 200930, ~16:30).

### Videos of the full 4D pipeline (`g1_4d/render_full_eval.py`)
Replays saved plans exactly like `full_eval.py sim` (FixedPlan, same runner args), draws the plan in the scene
(blue = planned pelvis, orange = planned ball, green = goal) and scores its own run with kick_outcome.
Kick-only 4D diffusion + `mlp_kmt_aug8` -> `runs/videos/full_4d/`: p081, p054, p103 = the three best-aimed kicks
(1.5–1.6 m/s, 1–2° off goal), p000 = touch (1.3 m/s), p009 = miss. All five reproduce the eval outcome.
- Kick strength (user: p081 is "super weak"): the 48 kicks have median ball speed 1.61 m/s (recorded human
  references in the same sim: ~2.0). The planned ball leaves at median 1.54 m/s (p90 1.90), but the MLP's ankle
  swing on these plans is weaker: median 1.38 m/s at 10 Hz vs ~2.1 for 53D plans / the MLP on the old-data plans.
  Swing speed predicts the real ball speed best (corr 0.43; planned ball speed 0.35). Strongest kicks mostly go
  the wrong way (p46 3.6 m/s at -117°). Strong and roughly on target: p127 (2.55 m/s, -21°), p91 (2.05, -7°)
  -> rendered to `runs/videos/full_4d/`. Ideas: 6D MLP (better on human motion), oversample kick windows in MLP
  training (kicks are ~2% of samples), report kicks >= 2 m/s separately.
- All 128 episodes rendered (`render_full_eval.py --pick all --workers 16`) -> `runs/videos/full_4d_all/` (48 kick, 66 touch, 3 miss, 8 touch_REJECTED, 3 miss_REJECTED; REJECTED = decoder refused the plan, scripted CFgen kick ran). All 128 reproduce the eval outcome; log `runs/videos/full_4d_all.log`.

### Plan agreed with the user (2026-12-11 ~08:45)
Wait for the 6D diffusion (job 200930, ~16:30; plan + sim chained: 200941 -> 200942). Then MLP work, one change
per trial, all on the same 128 problems: (1) 4D vs 6D MLP on their own diffusion plans, (2) oversample kick
windows in MLP training (kicks ~2% of samples), (3) report strong kicks (>= 2 m/s) as a separate number next to
the 1.5 m/s kick threshold, and further ideas from there.

### 2026-12-11 18:10 — 6D diffusion done; skill-data jobs hung and were rerun
- 6D diffusion finished (200k steps, last save 16:22). Planned 128/128 (job 200941, `plans_4d_plan_6d_kicks.npz`,
  terminal template from the 1,994 kick-only episodes). Sim job 200942 (6D vs 4D kick-only vs 53D) queued.
- The 4 skill-data jobs (200879–200882) printed nothing for 10.6 h: MaxRSS 85 GB on an 80 GB limit, CPU time far
  below wall time -> workers killed for memory and the plain `multiprocessing.Pool` waited forever. Cancelled.
  Fix: `g1_4d/pool_batches.py` = `robust_pool.run_jobs` (per-episode parts, resumable, restarts after a dead
  worker) in batches of workers x 8 episodes (fresh workers per batch, so per-episode memory cannot pile up);
  used by gen_walk.py and gen_dribble.py. Resubmitted with 20 workers: 203371–203374 (same seeds and outputs).

### 2026-12-11 18:40 — 6D full pipeline result (job 200942, `runs/full_eval/sim_6d.json`)
Same 128 problems, single plan, no replanning. "rejected" = the decoder refused the plan and the scripted CFgen kick ran.
| arm | kicks | within 30° | touch | miss | fell | rejected | median kick speed | aim p25/50/75 | kicks >= 2 m/s |
|---|---|---|---|---|---|---|---|---|---|
| CFgen (scripted) | 3 | 3 | 78 | 47 | 0 | – | 1.66 | 2/5/12° | 0 |
| **4D kicks-only + mlp_kmt_aug8 (rerun)** | **44** | **24** | 78 | 6 | 0 | 11 | 1.75 | 11/26/53° | **11** |
| 6D kicks-only + mlp6d_kmt_aug8 | 16 | 9 | 97 | 15 | 1 | **48** | 1.79 | 9/24/38° | 5 |
| 53D diffusion | 14 | 11 | 96 | 18 | 1 | 3 | 1.57 | 4/7/16° | 1 |
- 4D rerun: 44 kicks (first run 48; the difference is sim noise between runs, same plans pipeline).
- 6D loses because 48/128 plans are rejected, all with "plan's ball moves 0.35–0.97 m before the kick": the
  ball pin holds the ball until it is 0.3 m from its start, but the decoder's kick time (`touch_step`/`kick_step`)
  lands later, so the decoder sees ball motion before its own kick time. Accepted 6D plans aim slightly tighter
  (p75 38° vs 53°). This mismatch must be fixed before the 4D-vs-6D MLP comparison means anything.

### 2026-12-11 19:00 — why 6D plans get rejected: the diffusion plans a rolling ball
- 665/1,994 kick-only episodes (all HF) start with a pass rolling in (1.3–2.4 m/s): the ball moves 0.3 m while the
  pelvis is still > 1 m away. The diffusion conditions on positions only (no ball speed), so on our still-ball
  problems it sometimes plans the ball rolling or jumping away at step 1 (6D: 19/128 picked plans move the ball
  before step 20; 4D: 1/128). The motion-based pin (hold until 0.3 m from start) cannot catch a 0.6 m jump at
  step 1, and the robot then walks after the phantom ball.
- New option `--pin-reach R` (planner4d_server.py, full_eval.py plan, `PIN_REACH` in full_eval_plan.sbatch): the
  still ball is also held until the planned pelvis is within R m of it. Smoke test (6D, R=0.6, problems 0/1/12,
  all rejected before): drift before contact 0.00, but the ball is released exactly at the 0.6 m boundary and
  jumps to where the diffusion had it -> the pin hides the inconsistency instead of fixing it.
- Candidate consistency (first 32 problems, 8 candidates each; consistent = ball jump at release < 0.35 m and
  pelvis within 0.5 m of the ball then):
  | planner | problems with >= 1 consistent candidate | pelvis-ball at release p50/p90 |
  |---|---|---|
  | 6D, motion pin | 14/32 | 0.35 / 1.85 m |
  | 6D, reach pin 0.6 | 17/32 | 0.25 / 0.60 m |
  | 4D, motion pin | 21/32 | 0.15 / 0.30 m |
- Next: score consistency in the candidate picker and draw more candidates; longer term retrain on still-ball
  episodes only (or add ball speed to the conditioning).
- Videos of all 128 6D episodes -> `runs/videos/full_6d_all/` (log `runs/videos/full_6d_all.log`).
- 6D videos done: 128 in `runs/videos/full_6d_all/` (19 kick, 56 touch, 5 miss, 36 touch_REJECTED, 12 miss_REJECTED).
  Unlike the 4D set (128/128 same as the eval), only 100/128 reproduce the eval outcome; the 28 others flip
  between neighbouring outcomes (touch<->miss 15, touch<->kick 12, kick->miss 1), so the 6D runs sit closer to the
  thresholds and small sim differences decide them. Totals are close (render 19 kicks vs eval 16).

### 2026-12-11 19:40 — 8D diffusion (+ ball velocity) started; consistency-picked plans; skill data done
- User idea: add the ball velocity (vx, vy) to the plan so the diffusion knows the ball is still. Supporting
  evidence: the 53D diffusion has ball velocity in its state and only 3/128 of its plans are rejected.
  Data check (kicks_right): vx, vy in -6..5.5 m/s (no outliers that would squash the normaliser), stored velocity
  matches the finite-difference ball motion (corr 0.996), 742/1,994 episodes start with a moving ball (>= 0.2 m/s).
- Config `g1Soc_o8d_...` = 6D + columns (14, 15); same data, 200k steps -> job 203439, `runs/diffusion8d_kicks/` (~9 h).
- planner4d_server.py: accepts 8D models; diffusion columns come from the run's dataset config, the MLP reads the
  first plan_dim of them (8D plan -> 6D MLP, the velocity is only for the diffusion). The pin also sets the held
  ball's velocity to 0 (in the sampler and after). `reexpand` slices 8D plans the same way. 4D/6D re-tested.
- `--pick-consistent` (planner + full_eval plan): +400 for a candidate whose still ball first moves with a jump
  > 0.35 m or while the pelvis is > 0.5 m away. Plans with reach pin 0.6 + consistency pick + 32 candidates:
  `runs/full_eval/plans_6d_consist.npz` done, `plans_4d_consist.npz` running (local RTX 3090, ~1 s per plan).
- Skill data (rerun with pool_batches, 20 workers): walk_0 1,490/2,000 good (541 s), walk_1 1,447/2,000 (544 s),
  dribble_v2_fast 659/2,000 good (1,017 s); dribble_v2 (normal) still running (203374).
- Consistency-picked plans done (reach pin 0.6, `--pick-consistent`, 32 candidates). Picked plans whose ball leaves
  with a jump > 0.35 m or before the pelvis is within 0.5 m: 6D 80 -> 51/128, 4D 54 -> 25/128 (this strict count
  includes plans the decoder accepts). Sim job 203459 -> `runs/full_eval/sim_consist.json` (6d/4d consist vs old,
  same run). Stopped the idle planner socket server from the morning (10 h, 3 GB GPU).

### 2026-12-11 20:00 — consistency fix in sim (job 203459, `runs/full_eval/sim_consist.json`, all arms in one run)
| arm | kicks | within 30° | within 45° | kicks >= 2 m/s | touch | miss | fell | rejected | aim p25/50/75 |
|---|---|---|---|---|---|---|---|---|---|
| **4D consist** (reach pin 0.6 + consistency pick, 32 cands) | **57** | **30** | **43** | 12 | 68 | 3 | 0 | **0** | 14/27/44° |
| 4D old (8 cands, motion pin) | 44 | 24 | 30 | 11 | 78 | 6 | 0 | 11 | 11/26/53° |
| 6D consist | 29 | 19 | 23 | 8 | 93 | 6 | 2 | 4 | 9/23/36° |
| 6D old | 16 | 9 | 13 | 5 | 97 | 15 | 1 | 48 | 9/24/38° |
| CFgen (scripted) | 7 | 6 | 7 | 1 | 79 | 42 | 0 | – | 3/4/14° |
- The fix removes almost all decoder rejections (4D 11 -> 0, 6D 48 -> 4) and lifts kicks by +13 (4D) and +13 (6D).
  4D consist is the new best full pipeline: 57/128 kicks (45%), 43 within 45° of the goal.
- 6D still trails 4D (29 vs 57) even without rejections: it ends in a touch far more often (93 vs 68), so its
  plans reach the ball but rarely produce a strike. 6D has more inconsistent picks left (51 vs 25 of 128).
- CFgen scored 7 here vs 3 in the previous run: sim noise between runs is a few kicks.

### 2026-12-12 10:00 — 8D crashed at 187k, resumed; the "pass" explanation was wrong; sim noise is large
- Job 203439 (8D, ece-ugproj2) died 02:43 at step ~187,400 with SIGBUS ("Bus error"); no Python traceback, no OOM
  message, loss normal (~0.01). Cause not proven. Last checkpoint `state_120000.pt` = step 159,996.
  Resumed as job 206484 from a copy (`runs/diffusion8d_kicks/resume_from/`), new env `G1SOCCER_RESUME` in the 8D
  config. Adam state is not in the checkpoints, so the optimizer moments restart.
- 8D at 160k steps, sim job 206498 (`sim_8d160k.json`; plain = 8 cands + motion pin, consist = reach pin + pick + 32):
  | arm | kicks | within 30° | >= 2 m/s | touch | miss | rejected |
  |---|---|---|---|---|---|---|
  | 4D consist | 47 | 25 | 9 | 78 | 3 | 0 |
  | 6D consist | 33 | 19 | 9 | 90 | 5 | 4 |
  | 8D consist | 28 | 16 | 6 | 89 | 11 | 3 |
  | 8D plain | 16 | 14 | 2 | 97 | 15 | 54 |
- **Sim noise:** the same 4D-consist plan file scored 57 in job 203459 and 47 here (4D old: 48, then 44). Single
  runs differ by ~10 kicks, so "the consistency fix gives 4D +13 kicks" is NOT established. The drop in rejected
  plans (48 -> 4 for 6D) is far outside the noise. From now on: repeat each arm several times.
- **Correction:** the early ball motion is not a rolling pass. In the failing 8D plans the ball jumps 0.3-0.6 m at
  step 1 and then lies still (planned speed ~0) in the wrong place: the model does not respect the exact start
  ball. So ball velocity could not fix it. Also the 53D "only 3 rejected" evidence was confounded: that planner pins
  the ball with its contact channel.
- `g1_4d/plan_consistency.py` (counts from plan files) and `g1_4d/diag_start_jump.py` (raw samples without the pin:
  start jump per checkpoint, test problems vs training starts) added; diag running.

### 2026-12-12 10:45 — why more dims did not help, and where the rejections come from
All three nets have the same size (4D 223.45 M, 6D 223.47 M, 8D 223.49 M parameters; 53D 223.91 M).
**Rejections = the planned still ball sits in the wrong place.** Start jump of the raw samples (no pin):
| model | training starts | shifted 15 cm | unseen HF clips (n=10) | test problems | test problems with no good sample of 8 (<0.15 m) | rejected (no fix) |
|---|---|---|---|---|---|---|
| 4D kicks | 0.02 m | 0.03 | 0.04 | 0.08 | 16% | 11 |
| 6D kicks | 0.05 | 0.06 | 0.08 | 0.17 | 58% | 48 |
| 8D kicks (160k steps) | 0.05 | 0.08 | 0.09 | 0.23 | 67% | 54 |
| 4D old data (same net) | 0.11 (mirrored clips unseen) | 0.12 | 0.11 | **0.04** | **0%** | – |
- Rejected plans: the ball is off by 0.35 / 0.40 / 0.46 m (4D / 6D / 8D) until the kick, at ~0.1 m/s (not rolling).
  It leaves at step <= 2 in 0/11, 16/48, 43/54 of them.
- Coverage: kicks_right has 1,252 still-ball starts (384 unique clips in total), only 379 with the ball >= 0.9 m away
  (median 0.64 m; test median 1.77 m). The old data has 2,801 >= 0.9 m. 4D jump grows with distance: 0.03 m at
  0.4-0.7 m -> 0.14 m at 2.4 m. 6D/8D are off even near (0.12 / 0.18 m at 0.7 m), so distance is not the whole story:
  ball direction + kick direction + distance combinations are rare. Template end state on training starts: 6D 0.07,
  8D 0.09, so the end condition alone is a small part.
- Likely reason it grows with dims (not tested): the loss is a plain mean over dims, ball xy = 50% / 33% / 25% of it.
**Kicks with the fix, 3 repeats** (jobs 206588-206593, `sim_dims{A,B}_r*.json`; first try 206578-206580 ran out of
memory: 5 arms per job is too many for 96 GB):
| arm | kicks per run | mean | within 30° | >= 2 m/s | miss | rejected |
|---|---|---|---|---|---|---|
| 4D | 47, 47, 57 | **50.3** | 26.7 | 10.0 | 3.0 | 0 |
| 6D + 6D MLP | 33, 33, 29 | 31.7 | 19.0 | 8.7 | 5.3 | 4 |
| 8D + 6D MLP | 28, 28, 32 | 29.3 | 17.3 | 5.0 | 10.3 | 3 |
| 6D plans + 4D MLP | 34, 34, 34 | 34.0 | 23.7 | 5.7 | 6.0 | 4 |
| 8D plans + 4D MLP | 36, 34, 36 | 35.3 | 24.7 | 3.3 | 13.7 | 3 |
- 4D - 6D = +19 kicks, 95% CI [+7, +31]; 4D - 8D = +21 [+8, +35]. Swapping in the 4D MLP changes little
  (+2 [-8, +12], +6 [-2, +14]): the gap comes mainly from the diffusion plans, not from the MLP.
- 6D/8D plans stand > 0.3 m from the training kick stance in 33-34% of plans (4D 5-6%), BUT that does not explain the
  missing kicks: 6D kicks 23% with a good stance and 30% with a bad one. No single plan feature tested (stance, facing,
  ankle speed, planned ball direction/speed) predicts 6D/8D kicks (|rank corr| <= 0.26). Open question.

### 2026-12-12 11:30 — the heading takes over the loss; five training tests started; joined data
- `g1_4d/diag_loss_share.py`: share of the training loss on ball xy: 4D 42%, 6D **4.5%**, 8D **3.9%**; heading
  cos/sin: 6D **90%**, 8D 85%. Heading has unit range, positions are divided by 3.8-7.8 m. Much stronger than the
  "50/33/25%" guess from counting dims. Correlational so far: the running tests decide whether it causes the ball jump.
- 217/1,994 kick clips have a reference heading jump > 0.5 rad in one tick, 210 of them before the kick (HF clips).
  Only 6D/8D see the heading. Not repaired yet, origin not checked.
- Training options (off by default): `G1SOCCER_DIMW` (loss weight per dim), `G1SOCCER_DIMDROP` (hide dims 4+ in a
  share of samples; their loss is off there), `G1SOCCER_RESUME` now in the 4D/6D configs too.
- `g1_4d/build_joined_data.py`, `g1_4d/se2.py`: recorded walk joined to still-ball kick clips -> 6,000 new starts,
  1,000 per 0.4 m distance bin (0.4-2.8 m), 750 per direction sector; `g1soccer_kicks_joined.npz` (7,994 episodes,
  19.9 h). Ball-goal frame version of the original file: `g1soccer_kicks_right_bg.npz` (planner support still missing).
  First builder version re-read the npz per episode (> 10 min); now 9 s for 600.
- Trainings, 200k steps each (~9 h), checkpoints every 40k:
  | job | run | changes |
  |---|---|---|
  | 206781 | diffusion6d_hw05 | 6D, heading loss weight 0.05 |
  | 206782 | diffusion6d_drop | 6D, heading hidden in 50% of samples |
  | 206796 | diffusion4d_joined | 4D, joined data |
  | 206797 | diffusion6d_joined_hw05 | 6D, joined data + heading weight 0.05 |
  | 206798 | diffusion4d_bg | 4D in the ball-goal frame, original data |
  Compare at equal steps with diag_start_jump.py (test problems, 80k steps: 4D 0.10 m, 6D 0.18 m).
- Multi-stage design: MULTISTAGE_PLAN.md.

### 2026-12-12 11:45 — heading flips repaired, dribble -> kick data, planner support, kick-weighted MLP
- **Heading flips** (217/1,994 clips): the robot bends ~90 deg forward (174 are "pick the ball up, then kick" clips),
  where the yaw of a yaw-pitch-roll split is undefined and flips by 180 deg. `se2.stable_heading` takes the heading
  from the pelvis' left axis: 217 -> 0 clips with a jump > 0.5 rad, upright frames change by 0.4 deg (median).
  `build_joined_data.py --clean` repairs headings and drops the 260 clips that bend down before the kick ->
  `g1soccer_kicks_joined_clean.npz` (7,734 episodes). The combined 6D run was restarted on it: 206797 cancelled at
  ~10 min -> **206846** (`diffusion6d_joined_hw05`). 206781 / 206782 / 206796 / 206798 still use uncleaned data.
- **Planner** (`planner4d_server.py`): ball-goal frame (read from `plan_frame` in the training file; plan moved back to
  the world; not run with a trained model yet) and the ball pin for stitched plans. Same-seed check: K=1 identical to the
  old planner (max diff 0). Ball drift before contact with `--pin-reach 0.6`, K=2: 0.00 m on all 16 problems (without
  a pin 0.43 m median). With the motion-only pin K=3 still drifts 0.61 m; retest with the reach pin running.
  One K=2 plan has a 0.49 m pelvis step at 10 Hz (a bad seam): stitching quality itself is not solved.
- **Dribble -> kick** (`gen_dribble_kick.py`, `kick_library.py`): fully simulated. After every tap: ball farther than
  --thr from the goal -> tap again, else kick with the recorded human kick (699 clips, 5,886 entry points) that best fits
  the robot-ball-goal geometry, after a short walk if the entry pose is > 0.15 m / 25 deg away.
  Test, 96 episodes (thr 2 / 3 / 4 m, 32 each): strict kick 11 / 10 / 11, good 6 / 5 / 7 (no fall, all taps touched,
  kick within 45 deg of the goal), fell 3 / 7 / 6. Bugs fixed on the way: another clip was picked after the walk; the
  0.5 s after the kick overwrote the kick label; missing contact flags are now filled in.
  Big run: job 206860, 6,000 episodes, thr 2/3/4 -> `data/dribble_kick/dk_thr234.npz`.
  Videos: `runs/videos/dribble_kick/` (24, 5 good).
- `build_multistage_data.py`: kicks + good dribble->kick episodes with 5 extra columns (goal x, y; walk / dribble /
  kick); one file per threshold (2, 3, 4) and one mixed, built when 206860 ends. For `dribble_kick` rows
  `ep_kick_tick` is the start of the kick piece, not the ball strike.
- **MLP trial, kick oversampling** (`train_mlp.py --kick-frac`): samples with the kick 0.5 s ago..1 s ahead are 9.1% of
  the data (not ~2% as noted before); trained with 30% and 15% of every batch, all else as `mlp_kmt_aug8`.
  Val mse 0.218 (base) / 0.227 / 0.225. Sims: 3 repeats on the 4D-consist plans, `sim_kf_r*.json`.
- 8D diffusion finished (200k steps).
- Stitched pin retest (reach 0.6, 16 problems): ball drift before contact 0.00 m for K=2 and K=3. The pin sets this by
  construction (the ball is held until release), so it only shows the hook works across segments; pelvis steps up to
  0.49 m (K=2) / 0.41 m (K=3) per 0.1 s remain in the worst plan, so the seams still need work.
- Kick oversampling, offline on the 128 4D-consist plans: no stronger swing. Ankle speed p50 0.99 (base) / 0.97 (15%) /
  0.92 m/s (30%), p90 2.13 / 2.20 / 2.20; closest ankle-ball 0.08 / 0.07 / 0.07 m. Sims queued: 206896-206898.

### 2026-12-12 12:10 — can the "bad" dribble -> kick episodes be used? First dribble + kick training
Question (user): cut the fall off an episode with a good kick, and keep the dribbling of an episode with a bad kick.
Measured on the first ~2,300 episodes of 206860:
- **Why they fall**: 90% of the falls (99% of those after a strict kick) happen while the reference is frozen on the
  clip's last frame, ~2.8 s after the kick, never before it. That pose leans with the pelvis 0.13 m off the middle of
  the feet (0.06 m in episodes that stay up). So the fall comes from holding the end pose, not from the kick.
  Fix for the next generation run: blend the end of the clip into a stable stand (not done yet).
- (A first version of this check used a too sensitive fall detector, which also flagged 51% of the episodes that never
  fell; its "half of the falls start before the kick" was wrong.)
- **Dribbling before a failed kick** looks the same as before a good one (robot-ball distance, side offset, heading,
  ball speed, distance to the goal, length: medians within a few %).
- Cutting a tail is safe for training: windows end where the episode ends, padding is only in front.
- `build_multistage_data.py --salvage`: of 2,400 episodes 434 are good; +44 fallen kicks (cut), +1,037 dribbles without
  a kick (cut at the switch; limited to 1 per episode with a kick). The cut kicks are not stronger than the good ones
  (median 1.85 vs 1.93 m/s). **Off by default**; whether it helps is only known after training with and without it.
- **First dribble + kick diffusion** (`diffusion10d_ms`, config `g1Soc_o10d_*`): good episodes only + 3,000 walk -> kick
  episodes. Plan = pelvis xy, ball xy, goal xy, switching distance, walk / dribble / kick. The switching distance is an
  input, so one model covers 2, 3 and 4 m. Loss weights 1 (positions), 0.1 (goal), 0.02 (distance, action): a guess from
  the 6D result, to be checked with the loss share. Smoke test passed (223.5 M parameters). Starts when 206860 ends;
  the MLP sims 206896-206898 wait for it. The planner server cannot run this model yet.

### 2026-12-12 12:28 — dribble -> kick data complete, teleports repaired, training restarted, planner + switching check
- 206860 finished: 6,000 episodes, 1,061 good (349 / 353 / 359 for 2 / 3 / 4 m), strict kicks 1,990, falls 788.
- Training 207006 started 12:20 and was **cancelled after ~8 min** because of a defect in the data: every new piece
  (tap, walk, kick) starts from the REAL robot, so the recorded reference teleports by the tracking error (0.16 m median,
  0.3 m p90, 3-5 times per episode, all at piece boundaries). `heal_resets` in `build_multistage_data.py` spreads each
  jump over the end of the piece before it, after its last ball contact. Max pelvis move per 0.1 s: 0.22 -> 0.10 m
  (kick data 0.10); ball, switch points and kick episodes unchanged. The legs still change posture at a boundary
  (ankle-pelvis 0.07 m in one 50 Hz step): no effect on the path diffusion, but to be fixed before an MLP is trained on it.
- Restarted on `multistage_thr234_first_v2.npz` as `runs/diffusion10d_ms`. `multistage_thr{2,3,4,234}.npz` were built
  before the repair: do not use them.
- `g1_4d/planner_ms.py`: planner for the 10-dim model (goal and switching distance held constant in every denoising step,
  ball pin, end state from the data, number of stitched parts from the distance). Only plans; the MLP cannot expand
  several taps yet.
- `g1_4d/diag_multistage.py`: does the plan switch where it was told to? Training data: ball 1.77 / 2.78 / 3.75 m from the
  goal at the switch (median) for 2 / 3 / 4 m; order walk-dribble-kick 100%.

### 2026-12-12 12:46 — an MLP that can do several touches (`mlp_taps_aug8`)
- The old MLP marks one kick per plan, and its data had no dribbling. New marker type `marker_at = "touches"`
  (`features.touch_steps`): every touch in the planned ball path. On recordings it finds 96% of the dribble hits, 96% of
  what it finds is a hit, and it is a steady 0.1 s late. Contacts for all touches: `expander.plan_contacts_all`.
  Old models are unaffected (`mlp_kmt_aug8` on 16 stored plans: difference 0.0).
- `heal_resets` now also blends height, lean, joints and feet. `build_tap_data.py` -> `mlp_taps.npz`: 2,440 good
  episodes (1,061 dribble -> kick, 1,379 dribbles), 14.5 h. Training: old sources + this file, same settings, 1 min.
- `eval_taps.py`, 80 held-out episodes expanded from the RECORDED path (offline, no simulator), foot within 0.22 m of the
  ball at the touch: first touch 4% -> **98%**, later touches 18% -> **77%** (recordings 100% / 98%); joint error
  4.5 -> 3.1 deg. Why later touches are worse is not checked (guess: the heading, which a 4D plan does not give, drifts).
- Single kicks, plausible-kick share (offline): human clips val 23% -> 22%, test 30% -> 30%; CFgen val 92% -> 88%.
  So `mlp_kmt_aug8` stays the model for single kicks until a simulation says otherwise.
- Open: the same test in the simulator, planning again after every tap.

### 2026-12-12 13:52 — losses of the running trainings, and a number that can be compared
The logged loss = mean over batch, 128 steps and ALL plan dims of weight x (predicted clean path - true path)^2, in units
scaled to [-1, 1] (given start / end steps excluded). Dims and weights differ per run, so the logged numbers cannot be
compared between runs. Comparable: rms position error in metres at 40k steps (`diag_loss_share.py RUN 0`, EMA weights,
training data, all noise levels mixed):
| run | logged loss (~50k) | pelvis x / y | ball x / y |
|---|---|---|---|
| 4D kicks (baseline) | - | 0.28 / 0.29 | 0.41 / 0.42 |
| 6D kicks (baseline) | - | 0.23 / 0.24 | 0.35 / 0.39 |
| 6D heading weight 0.05 | 0.0025 | 0.21 / 0.21 | 0.32 / 0.35 |
| 6D heading hidden 50% | 0.0120 | 0.28 / 0.28 | 0.40 / 0.42 |
| 4D joined | 0.0053 | 0.35 / 0.35 | 0.46 / 0.48 |
| 6D joined + weight 0.05 | 0.0033 | 0.27 / 0.28 | 0.39 / 0.39 |
| 4D ball-goal frame | 0.0060 | 0.36 / 0.30 | 0.29 / 0.19 |
Only runs on the same data and frame compare directly (first four rows; joined with joined). Positions now carry ~66% of
the weighted loss at heading weight 0.05 (10% without). A lower error is not a better kick: the 6D baseline beats the 4D
one here, but made 32 kicks against 50 in the simulator. 10D dribble + kick: logged 0.0021 at 24.5k steps.

### 2026-12-12 14:30 — dribble + kick diffusion at 40k steps: it switches where it is told
`diag_multistage.py`, 24 new layouts x 8 candidates per distance, offline, EMA weights, 2-3 stitched parts. Median
ball-goal distance at the switch to the kick (p10..p90):
| told to switch at | model | training data |
|---|---|---|
| 2 m | 1.68 (1.26..2.05) | 1.77 (1.44..1.98) |
| 3 m | 2.60 (2.19..2.97) | 2.78 (2.41..2.99) |
| 4 m | 3.58 (3.16..3.99) | 3.75 (3.42..3.99) |
- Order walk -> dribble -> kick in 89% of plans; 11% skip the dribble, almost all when the goal is < 0.6 m beyond the
  switching distance (45% of those), where one tap would be enough. Every plan ends in a kick.
- 83% of the ball steps > 0.35 m per 0.1 s are the very last step of the plan: the end state we impose, which the ball
  jumps to (0.65 m median). Not a prediction, so `planner_ms.py` now drops that step. Without it 18% of plans still have
  such a step (training data: below 10%).
- Not good yet: the kick is too soft. Fastest ball after the switch 0.84 m/s (median, without the last step; data 1.8).
  Its direction is fine: 6 deg off the goal (p90 21 deg). The seams of the stitching are not a problem (6 of 621).
- Next check at 80k steps (automatic, ~16:25).

### 2026-12-12 15:20 — why more dims gave worse starts: the data, not the loss weights
Ball jump at the start of a raw plan (no ball pin), 64 test problems, all at 80k steps (`diag_start_jump.py RUN 40000`):
| run | jump p50 / p90 (m) | > 0.15 m |
|---|---|---|
| 4D kicks (baseline) | 0.10 / 0.21 | 25% |
| 6D kicks (baseline) | 0.18 / 0.42 | 56% |
| 6D heading weight 0.05 | 0.27 / 0.57 | 77% |
| 6D heading hidden 50% | 0.12 / 0.25 | 36% |
| **4D walk + kick (joined) data** | 0.07 / 0.10 | 0% |
| **6D joined data + heading weight 0.05** | 0.06 / 0.11 | 1% |
On training starts all runs are fine (0.04-0.07 m). So:
- The loss-share hypothesis is rejected: giving the positions 66% of the loss lowered the training error but made new
  starts worse. Fits memorising: 1,994 clips have few distinct start layouts, and a 6D model ties the start to a clip more.
- What fixes it is more varied starts (joined data): with it 6D is as good as 4D. Hiding the heading helps partly.
- 206781 (`hw05`) and 206782 (`drop`) stopped at ~82k steps (80k checkpoints kept) to free slots for simulations.
- Plans of all five + both baselines at 80k for the 128 problems: `plans_80k_*.npz`, then 3 sims per arm. (`4d_bg` is not in
  the table: the script assumes the robot frame.)

### 2026-12-12 15:30 — kick-weighted MLP rejected; first closed loop of the dribble + kick diffusion
- Oversampling kicks when training the MLP, 3 sims per arm on the same 4D plans: standard 57 / 57 / 47 = **53.7** kicks,
  30% kicks per batch 44.0 (-9.7, CI [-19, 0]), 15% 45.7 (-8.0, CI [-17, +1]). Worse or no better -> `mlp_kmt_aug8` stays.
- **Closed loop** (`g1_4d/ms_server.py` + `g1_4d/sim_multistage.py`): the diffusion plans from the real state, the robot
  makes ONE touch, then it plans again, until the diffusion decides to kick (majority of its candidates). MLP
  `mlp_taps_aug8`. Same layouts as gen_dribble_kick.py for a seed; seed 77 is in no training file.
  First 6 episodes with the 40k-step model: 1 good (2 taps, kick decided at 2.43 m when told 3, 1.76 m/s, 1 deg off),
  3 ended in a touch instead of a kick, 2 lost the ball. No falls. 48-episode run: `runs/ms_eval/ck40k.json`.

### 2026-12-12 15:50 — closed loop at 40k steps: 7 of 48 good; heading added to the multi-stage model
`runs/ms_eval/ck40k.json`, seed 77, 16 episodes per distance, diffusion at 40k of 200k steps (12 videos next to it):
| | reached the kick | strict kick | good | taps that touched | fell | lost |
|---|---|---|---|---|---|---|
| diffusion, closed loop | 18/48 | 9/48 (19%) | **7/48 (15%)** | 66% | 10 | 7 |
| scripted rule that made the data (other seeds, 6,000) | - | 33% | 18% | - | 13% | 1% |
- The 30 that never reached the kick: 10 used all 9 plans, 8 fell, 7 lost the ball, 5 had no candidate that touches the ball.
- **Heading**: expanding RECORDED 4D paths, the MLP is > 60 deg off the recorded heading at 1 touch in 10 (median 10-16).
  In the closed loop the ball goes within 45 deg of the goal in 59% of touches when the robot faces the goal (< 30 deg),
  16% otherwise (31% of touches). Missed later taps: ball 147 deg from the heading (behind the robot), tracking error 0.9 m.
- -> `g1Soc_o12d_*`: the 10-dim model + heading cos / sin (weight 0.05), same data: job 207708, `runs/diffusion12d_ms`.
  `planner_ms.py` / `ms_server.py` support both. A 6D multi-touch MLP (`mlp6d_taps_aug8`) is being built for it.

### 2026-12-12 16:20 — 80k-step checks
- Bad plans out of 128 (ball jumps or leaves before the robot is there), all runs at 80k with the ball pin
  (`plan_consistency.py`): **6D joined + heading weight 0.05: 0**, 4D joined 20, 4D kicks 22, 6D hidden 26, 6D kicks 29,
  4D ball-goal 40, 6D heading weight 0.05 alone 46. Sims 207793-207801 (3 repeats per arm) running.
- Dribble + kick (10 dims), plan check, 40k -> 80k steps: switch at 1.68 / 2.60 / 3.58 -> 1.54 / 2.60 / 3.41 m for
  2 / 3 / 4 m; order walk-dribble-kick 89% -> 89%; kick in the plan 0.84 -> 1.10 m/s (data 1.8), plans with a kick
  >= 1.5 m/s 13% -> 31%; direction error 6 -> 9 deg; ball steps > 0.35 m per 0.1 s 18% -> 28% of plans (worse).
- `mlp6d_taps_aug8` (plan with heading, several touches), same 80 held-out recorded episodes, foot within 0.22 m of the
  ball: first touch 100%, later touches **97%** (4D version 98% / 77%, recordings 100% / 98%), joint error 1.6 deg (3.1).
  So the weaker later taps of the 4D version came from the guessed heading.
- Queued: plan check + closed loop (same 48 layouts) of the 12-dim model at 40k and 80k steps.

### 2026-12-12 16:30 — closed loop, 10-dim model at 80k steps: more taps hit, not more good episodes
Same 48 layouts (`runs/ms_eval/ck80k.json`):
| 10-dim model | reached the kick | strict kick | good | taps that touched | fell | lost | plan refused |
|---|---|---|---|---|---|---|---|
| 40k steps | 18 | 9 | 7 | 66% | 10 | 7 | 5 |
| 80k steps | 22 | 7 | 4 | 81% | 5 | 11 | 5 |
Good 80k - 40k: -3, 95% CI [-9, +3]: no measurable difference; no layout was good in both, so single episodes are luck.
More training gives surer taps and fewer falls, but the taps still do not move the ball toward the goal (0.00 m median)
and kicks are soft (strict ones 1.6 m/s, 13 of 22 only a touch). The 12-dim model (heading) is tested the same way.

### 2026-12-12 16:45 — walk + kick data: 91 of 128 strict kicks (before: ~50)
All runs at 80k steps, same planner settings, 128 fixed problems.
| run | kicks, one run | kicks, 3 real repeats | within 30 deg | >= 2 m/s | miss |
|---|---|---|---|---|---|
| **6D joined + heading weight 0.05** | 86 | 92 / 96 / 84 = **90.7** | 85.7 | 23.3 | 0.3 |
| 4D joined | 75 | 76 / 78 / 83 = 79.0 | 60.0 | 26.0 | 4.0 |
| 4D ball-goal frame (kick clips) | 51 | - | 33 | 4 | 3 |
| 4D kick clips (baseline) | 43 | 47 / 54 / 44 = 48.3 | 29.3 | 10.3 | 2.3 |
| 6D kick clips, heading hidden 50% | 31 | - | 25 | 6 | 5 |
| 6D kick clips, heading weight 0.05 | 26 | - | 13 | 6 | 9 |
| 6D kick clips (baseline) | 23 | - | 18 | 3 | 13 |
| CFgen scripted | - | 7 / 4 / 7 = 6.0 | 5.0 | 0.7 | 38.7 |
(within 30 deg, >= 2 m/s and misses: mean of the 3 repeats where there are some, else the one run.)
Differences (bootstrap over problems, real repeats): 6D joined - 4D kicks +42 [31, 53]; 4D joined - 4D kicks +31 [20, 42];
6D joined - 4D joined +12 [2, 22].
- The joined data is what matters; with it the heading helps instead of hurting. Loss weight or dropout alone do not help.
  Not separated: joined data with the heading at full weight was not run, and 6D uses the cleaned joined file
  (`..._joined_clean`), 4D the uncleaned one.
- **Correction, repeats**: the simulator is bit-identical on one machine (all three repeats of 207793-207801 equal; also two
  of the three in the earlier comparisons, e.g. 47 / 47 / 57 and 57 / 57 / 47). So the earlier "3 repeats" were 2. New:
  `full_eval.py sim --jitter-mm 2 --jitter-seed N` shifts every start ball by ~2 mm. The earlier conclusions used a
  bootstrap over problems, but their run-to-run noise was underestimated.
- 206798 (ball-goal frame) stopped at ~88k steps: not clearly better than 4D (+8 [-6, 22]), worse than joined.
- Videos: `runs/videos/6d_joined_80k/` (8 kicks, 3 touches, 1 miss). Final weights (200k) ~21:00: evaluate the same way.

### 2026-12-12 16:55 — better dribble -> kick generation (good episodes 18% -> 38%), 12,000 episodes started
Found in the 6,000 episodes: success per clip 3%..56% (p10..p90, clips with >= 20 uses), and only 189 of the 699 clips
were ever used (64 of them 88% of the time). New options of `gen_dribble_kick.py`, 96 episodes each, same seeds:
| | good | strict kicks | fell | different clips in good | kick speed |
|---|---|---|---|---|---|
| before | 17 | 36 | 19 | 15 | 1.76 m/s |
| `--stand-end` (step to a stand after the kick) | 21 | 35 | 14 | 18 | 1.76 |
| + `--clip-stats --top 40` (prefer clips that gave kicks) | 36 | 51 | 11 | 18 | 2.01 |
| **+ `--clip-stats --top 150`** | **36** | 54 | **7** | 23 | 2.00 |
The stand removes fewer falls than expected (19 -> 14): some robots are already falling inside the kick piece or fall
while stepping. Clip statistics: `python g1_4d/kick_library.py stats dk_thr234.npz`.
Run: 2 x 6,000 episodes, seed 61 -> `dribble_kick/dk2_{0,1}.npz` (pieces: 3 = back to a stand, action "walk").

### 2026-12-12 17:40 — 5,372 good dribble -> kick episodes; second 12-dim training
- `dk2_0` / `dk2_1`: 4,311 good of 12,000 (36%; before 18%), strict kicks 6,769 (56%), falls 1,293 (11%).
- `multistage_v3.npz`: all 5,372 good dribble -> kick episodes (31.7 h) + 7,090 walk -> kick (17.7 h). Switch at 1.77 /
  2.76 / 3.76 m (median) for 2 / 3 / 4 m; max pelvis move per 0.1 s 0.10 m.
- Job 208237 (started 17:34), `runs/diffusion12d_ms_v3`: same 12-dim config, 5x the dribble -> kick data. Against
  `diffusion12d_ms` at equal steps this shows what more data gives. Closed-loop tests at 40k and 80k steps queued.

### 2026-12-12 18:50 — walk -> dribble -> kick in closed loop: why it failed, and a fix without training
12-dim model (heading) at 40k steps, same 48 layouts, before any change: 2 good, 8 strict kicks. The heading alone did
NOT help (10-dim 40k: 7 good; difference -5, 95% CI [-11, 0]).
1. Which part loses the tap? `g1_4d/tap_test.py`: one tap from a clean start, 60 recorded layouts (`runs/tap_test/a`).
   | plan from | touched | ball > 0.2 m toward the goal |
   |---|---|---|
   | the recording itself (decoder + tracker) | 95% | 90% |
   | recorded path + MLP | 93% | 82% |
   | 12-dim 40k + MLP | 78% | 68% |
   | 10-dim 80k + MLP | 88% | 78% |
   One tap mostly works, so the loss is in the chain: after a good tap the next one works in 42%, after a bad tap in 20%.
2. Why? In the data the robot stands 0.34 m straight behind the ball after a tap (ball 16 deg from its heading, medians).
   In the closed loop after a bad tap: 0.95 m away, ball 145 deg off (behind its back). Never in the data mid-dribble.
3. We told the model "you are dribbling" at every new plan. From those states only 7% of its plans are usable (toward
   the goal, not over the ball, from behind), with "you are walking" 26%; after a good tap 14% -> 46%. Recordings: 97%.
Fix in `ms_server.py`: every plan starts with "walk" (known from every angle, followed by taps and by kicks, so it does
not give the decision away) + plans that walk over the ball or touch it from the wrong side are marked down.
| same 48 layouts | reached the kick | strict kick | good | fell | lost | refused |
|---|---|---|---|---|---|---|
| 12-dim 40k before / after | 26 / 29 | 8 / 17 | 2 / **10** | 3 / 10 | 11 / 1 | 1 / 7 |
| 10-dim 80k before / after | 22 / 33 | 7 / 15 | 4 / **9** | 5 / 7 | 11 / 7 | 5 / 1 |
Good, after - before: 12-dim +8, 95% CI [+2, +14]; 10-dim +5 [-2, +12] (not certain). 21% good is the level of the first
scripted generator (18%, other layouts). What still fails (12-dim): 10 falls, 9 kicks only touch the ball, 7 plans refused
because the planned ball drifts off before the touch -> now such plans are dropped and up to 3 draws are made.
- `planner_ms.py`: the imposed last action now comes from the data (the v3 episodes end standing = "walk"; we imposed "kick").

### 2026-12-12 18:53 — recovery data
- The 1,237 scripted runs that missed a tap and still kicked well start 0.3 m behind the ball: not our failures.
- New `gen_dribble_kick.py --bump`: after 1-2 taps the ball is put 0.35-1.7 m from the robot in any direction (also behind
  it); the scripted expert must recover; only what follows is saved. Test: 17 of 60 good. Jobs 208545 / 208546: 12,000
  episodes -> `dribble_kick/bump_{0,1}.npz`.
- `build_multistage_data.py --neutral-actions --kick-approach 0.5`: "dribble" / "kick" only from 0.5 s before the touch,
  else "walk", so the label is "walk" wherever we plan again (before: dribble or kick). `--recover`: see above.

### 2026-12-12 19:05 — which of the two changes helps
12-dim 40k, same 48 layouts: before 2 good / 8 strict kicks; only "start each plan with walk" 8 / 13; with the path check
too 10 / 17. Most of the gain is the "walk" start; 8 vs 10 is within luck.

### 2026-12-12 19:20 — redraw test worse, and a mistake in my path check
- 12-dim 40k, redraw up to 3 times when every plan has a fault + drift check (`h12_40k_fix2`): 5 good, 9 strict kicks, 15
  plans refused (before: 10 / 17 / 7). Good -5, 95% CI [-12, +2].
- The check was wrong for kicks: on recordings it rejects 1% of the taps but **70% of the real kicks** (the robot may stand
  beside the ball in a kick clip: -0.47..0.55 m "behind", 1%..99%). So it also rejected most good kick plans of
  `h12_40k_fix` / `ck80k_fix` and of the redraw test. Fixed: "from behind" and "not over the ball" only for taps; kicks may
  be up to 0.75 m from the ball; plans with a drifting ball come last (the decoder refuses them). Recordings rejected now:
  taps 1%, kicks 1%. Rerun: `h12_40k_fix3`.
- About 1/3 of the plans still have a fault after 3 draws: from those states the model has no good plan; the recovery
  data (v4) is for that.
- 48 episodes are few: 2 / 8 / 10 / 5 good are compared per layout with a CI, small differences are luck.

### 2026-12-12 19:45 — corrected check: 10 of 48 good again, fewer refusals
12-dim 40k, same 48 layouts:
| version | reached the kick | strict kick | good | fell | lost | refused |
|---|---|---|---|---|---|---|
| before | 26 | 8 | 2 | 3 | 11 | 1 |
| plans start with "walk" | 24 | 13 | 8 | 8 | 1 | 9 |
| + first (wrong for kicks) check | 29 | 17 | 10 | 10 | 1 | 7 |
| + redraw, same wrong check | 27 | 9 | 5 | 1 | 2 | 15 |
| **+ corrected check, redraw (now the default)** | **34** | 17 | **10** | 7 | 4 | 4 |
Default - before: good +8 [+2, +15], strict kicks +9 [+1, +17]. The "walk" start alone: good +6 [+1, +11]; between the
later versions no measurable difference. Biggest loss now: 17 of 34 kicks only touch or miss the ball (the kick-only 6D
model gets 71% strict kicks on its own test).

### 2026-12-12 21:30 — what limits walk -> dribble -> kick now (several tests), recovery data ready, two new trainings
Closed loop, same 48 layouts, default server: 12-dim 40k **10** good, 12-dim 80k **8** (strict kicks 18), 12-dim v3 (5x the good
episodes) 40k **9**. More steps or more good episodes do not help: a shared cause.
- Ball pin: in the plans the ball jumps 0.3 m at the touch (recordings 0.12) because it is held until the planned ball is
  0.3 m away. Releasing after 0.1 m is worse in the simulator (one tap: 42% good against 73%), also when only used in the
  last denoising steps (touch 0.43 m behind the ball, recordings 0.28). Kept 0.3 m.
- Stance: recorded taps have the ball 0.28 m ahead, 0.09 m to the right, heading = goal +- 2 deg. The plans agree with each
  other within 1-5 cm, but on a spot 0.1-0.2 m off, different per layout. I expected this to lose the taps. **Tested and
  wrong**: plans moved exactly onto the stance give 68% good taps, without 65-73% (60 taps, +-6%).
- One part at a time replaced by the recorded pattern (same 60 plans, % good taps): as planned 72, ball 67, stop 0.8 s before
  the touch 70, heading 65, ball + stop 78, all 75. Recorded path through the MLP 78-82, raw recording 90. So for a FIRST
  tap the diffusion is about as good as the MLP allows; the losses are in later taps (45-50%) and in the MLP.
- Recovery data: `bump_0/1` 4,106 good of 12,000. `multistage_v4.npz` = 9,478 dribble -> kick + 2,262 recoveries + 7,090 walk ->
  kick, neutral action labels (at the places where we plan again: 938 walk, 17 dribble).
- Trainings (started ~21:14): `g4d12v4` 209114 (`diffusion12d_ms_v4`) and `g4d14v4` 209115 (`diffusion14d_ms_v4` = + pelvis - ball,
  squashed so that 10 cm at the ball counts 6-10x more; `planner_ms_desc.squash`, config `g1Soc_o14d_*`).
- MLP on 5x more tap episodes: `mlp6d_taps_v2` (without dk2_0, whose layouts are used by tap_test.py).

### 2026-12-12 21:05 — walk -> kick, final weights (200k steps), 128 problems, 3 real repeats
| run | strict kicks | within 30 deg | >= 2 m/s | miss |
|---|---|---|---|---|
| 6D joined 200k | 80 / 89 / 85 = 84.7 | 78.3 | **39.7** | 1.7 |
| 6D joined 80k (repeated) | 92 / 86 / 84 = 87.3 | 83.3 | 22.7 | 0.3 |
| 4D joined 200k | 76 / 78 / 70 = 74.7 | 48.0 | 29.7 | 5.0 |
| CFgen scripted | 1 / 6 / 7 = 4.7 | 4.0 | 0.3 | 41.0 |
200k - 80k: -2.7 [-13, +8] kicks: no more kicks from longer training, but harder ones. 6D - 4D: +10 [-1, +21].

### 2026-12-12 21:40 — v3 model (5x the good episodes) at 80k steps: 20 of 48 good. Correction
| same 48 layouts | reached the kick | strict kick | good | taps touched | fell | lost | refused |
|---|---|---|---|---|---|---|---|
| 12-dim 80k | 26 | 18 | 8 | 56% | 5 | 7 | 2 |
| 12-dim v3 40k | 30 | 13 | 9 | 73% | 9 | 2 | 4 |
| **12-dim v3 80k** | 35 | **24** | **20** | 87% | 6 | 6 | 0 |
v3 80k - v3 40k: good +11 [+2, +20]. So "more steps or more good episodes do not help" (21:30) was wrong: both together do.
Open: the v3 80k test is also the first with the stance scoring (the other two ran before it). Being separated:
`h12v3_80k_nost` and `h12_80k_st`.

### 2026-12-12 22:25 — the gain comes from the data, not from the stance scoring
Good episodes of 48 (strict kicks), 80k steps, default server with / without the stance scoring of the taps:
| model | with | without |
|---|---|---|
| 12-dim (1,061 dribble -> kick episodes) | 6 (12) | 8 (18) |
| 12-dim v3 (5,372 episodes) | **20** (24) | **18** (24) |
Data +12 good, 95% CI [+6, +18]; stance scoring 0 [-6, +6] (kept, harmless, but not needed).
So v3 at 80k: 38-42% good, level of the best scripted generator that made the data (36%, other layouts).
- New MLP `mlp6d_taps_v2` (6.0M samples, 8,718 tap episodes): joint error on val 2.7 deg (3.1), but one tap in the simulator is
  not better: recorded path 83% good (78-82 before), 12-dim 80k plan 67% (65-73), falls 5 / 8 (0-4 / 4-6). Closed-loop test running.
- **Cluster**: 207038 (10-dim) and 207708 (12-dim v2) were preempted on ece-danielsoudry5 at 21:47 and requeued from step 0.
  Cancelled both before they could overwrite more: the 10-dim final weights (200k) are lost (~2 min before the end; 160k =
  `state_120000.pt` kept, its 40k file `state_0.pt` was overwritten with untrained weights, do not use). 12-dim v2: 40k, 80k,
  120k kept. Running trainings set to no requeue, `slurm/diffusion4d.sbatch` too; resume with G1SOCCER_RESUME.

### 2026-12-12 22:30 — new MLP in closed loop: no measurable difference
12-dim 80k (the small-data model), same server settings, 48 layouts: `mlp6d_taps_aug8` 6 good / 12 strict kicks, `mlp6d_taps_v2`
9 / 14; good +3, 95% CI [-3, +9]. Keep `mlp6d_taps_aug8` as default, compare once more with the best diffusion.

### 2026-12-12 22:47 — diffusion 50 of 96 good, scripted expert 27 of 96 on the same layouts
`h12v3_80k_n96` (12-dim v3, 80k steps, `mlp6d_taps_aug8`, default server) and the scripted generator with its best settings
(`--stand-end --clip-stats --top 150`, seed 77 = the same ball, goal and distance; `runs/ms_eval/scripted_n96.npz`):
| 96 layouts, seed 77 | good | strict kick | taps touched | fell | lost | refused |
|---|---|---|---|---|---|---|
| scripted expert | 27 (28%) | 50 (52%) | 92% | 14 | 0 | 0 |
| **diffusion (decides when to kick)** | **50 (52%)** | 56 (58%) | 91% | 11 | 9 | 0 |
Good +23, 95% CI [+10, +36]; strict kicks +6 [-7, +19]. The data holds only the expert's good episodes. Diffusion by told
switching distance 2 / 3 / 4 m: 13 / 19 / 18 of 32. First 48 layouts in three runs: 20, 18, 22 good. What fails: 21 kicks only
touch the ball, 11 falls (8 while tapping), 9 balls lost, 4 missed a tap. After a good tap the next is good in 80%, after a
bad one in 55% (12-dim 40k at the start of the day: 42% / 20%).

### 2026-12-13 20:45 — v3 and v4 trainings done (200k steps); tests moved to the cluster
208237 (12-dim v3, 02:28), 209114 (12-dim v4, 06:08), 209115 (14-dim v4, 06:11) finished, all checkpoints saved. The local
closed-loop tests were killed when the session ended (23:17), so the 40k tests of v4 do not exist. New `slurm/ms_eval.sbatch`
(planner server + simulator in one job) -> 213789-213794: v3 / v4 / 14-dim at 200k, v4 and 14-dim at 80k, v3 200k with the new MLP;
96 layouts, seed 77 as before.

### 2026-12-13 21:25 — 80k steps are better than 200k for all three models; best so far: 14-dim v4 at 80k, 58 of 96
Same 96 layouts (seed 77), `mlp6d_taps_aug8`, default server, on the cluster (v3 80k: login node). Compare: `g1_4d/compare_ms.py`.
| model | good 80k | good 200k | strict kicks 80k / 200k |
|---|---|---|---|
| 12-dim v3 (5x data) | 50 | 28 (with the new MLP 31) | 56 / 38 |
| 12-dim v4 (+ recoveries, neutral labels) | 51 | 38 | 55 / 46 |
| **14-dim v4 (+ robot relative to the ball)** | **58** | 35 | **64** / 46 |
v3 200k - v3 80k: good -22, 95% CI [-35, -9]. 14-dim 80k - v3 80k: +8 [-5, +21], not certain. After a bad tap the next one is
good in 94% (14-dim 80k), 68% (v4 80k), 55% (v3 80k). Not the computer: v4 and 14-dim at 80k also ran on the cluster.
Running: v3 80k repeated on the cluster (213808), v3 and v4 at 120k (213809, 213810).

### 2026-12-13 22:05 — why is 200k worse than 80k? Evidence so far, and what is running
Question: all three walk -> dribble -> kick models are worse at 200k steps than at 80k. Is it overfitting?

**The drop is real** (`g1_4d/ckpt_table.py`, 96 fixed layouts, paired):

| model | good at 80k | 120k | 200k |
|---|---|---|---|
| 12D v3 | 50, 43 (two runs) | 34 | 28 |
| 12D v4 | 51 | 46 | 38 |
| 14D v4 | 58, **69** (two runs) | running | 35 |

All three together, 200k - 80k: -22% of the layouts [-29%, -15%]. The second 80k run of the 14D model (with videos) gave 69 of
96, 72 strict kicks: the mean of its two runs is 64 of 96 (66%), and two runs of the same model differ by up to 11.
What gets worse: ball touched at a tap 93-97% -> 88% (14D), kicks that work once the kick stage is reached 72-83% -> 58%, more
falls. What does not: the decision tap / kick agrees with the told distance in 99% of the plans at every checkpoint. So the model
keeps the rule and loses precision at the ball.

**Training loss (logs, `g1_4d/train_curve.py`)** keeps falling over the same steps: -10% (v3), -8% (v4), -9% (14D) from 80k to 200k.

**Tests for overfitting** (`g1_4d/diag_overfit.py`, `slurm/overfit.sbatch`): 1,625 new good episodes (822 plain + 803 bumped; seeds
101, 102, never trained on: `held_plain/bump.npz` -> `heldout_v3.npz`, `heldout_v4.npz`). Jobs 213921 (v3), 213922 (14D), 213925 (v4).
Small local trial (26 new episodes, 14D 200k): loss at the lowest noise levels 4.9e-5 on training windows, 1.3e-4 on new ones.

**Trainer**: until now lr 1e-4 constant, no weight decay, no dropout, no clipping. New options, all off by default (config
`g1Soc_o14d_*`, `setup_options` in the trainer, tools in `comp_diffuser_release/diffuser/g1_soccer/ms_train_tools.py`):
- `G1SOCCER_AUG=0.5`: every window is moved and turned at random, half of them into the frame the planner uses when it plans again
  (robot at (0, 0) facing +x). Reason: all windows of an episode sat in the frame of the episode's start, so the coordinates of
  ball and goal identify the episode, and a re-plan in the middle of an episode never looked like a training window. Checked:
  distances, bearings and the relative columns change by < 1e-4.
- `G1SOCCER_COSINE / CLIP / WD / DROPOUT`, and `G1SOCCER_PROBE`: loss on fixed windows of new and of training episodes every 5,000
  steps (`probe.jsonl`), 10 checkpoints per run. Clipping at 1.0 cannot matter: the gradient norm is ~0.01.

Running / queued: `diffusion14d_v4_aug` (213919; only the augmentation), `diffusion14d_v4_reg` (213920; cosine decay to 1e-6, weight
decay 0.01, dropout 0.1, clipping). Then the same on 3x more episodes (`dk5_*`, `bump5_*`: 36,000 runs, 213926-213931).

**Stage switch** (`ms_server.py --kick-run`): the multi-stage diffusion walks, dribbles and decides when to kick; the kick is planned by
the walk + kick specialist (`diffusion6d_joined_hw05`, 200k). `--switch rule` = kick as soon as the ball is within the told distance.
Test on the same 96 layouts: 213923.

(Replaced by the small copy below.) Planners now load only the normaliser of the training file (`G1SOCCER_NORM_ONLY`, identical values, seconds instead of 4 minutes).
Node ece-ugproj1: every read of /home fails (tested for 12 tries); excluded until it is repaired.
Videos: `runs/videos/2026-12-13/` (dribble + kick of the 14D 80k model, walk + kick of the 6D model, and three failures).

### 2026-12-13 22:25 — the best model over all checkpoints: 38, 64, 50, (160k running), 35 of 96
14D v4, 96 layouts: 40k 38 good (0 falls, but taps weak: 69% forward), 80k 58 and 69, 120k 50, 200k 35. Rises, then falls.
Stage switch, first 12 layouts on the login node: 8 good, 9 strict kicks of 10 that reached the kick; all 96 running twice (login node
`sw14v4_80k_login`, cluster 213923). Walk + kick problems (`sim_multistage.py --near --thr 4`: goal 1.5-3.9 m from the ball, no dribble
needed) for the merged model (213937) and the walk + kick specialist (213938).
Planners read a 12-29 MB copy of the training file (`planner_file` in `g1_soccer_dset.py`, made on first use): normaliser, end-state
templates and lengths identical, loading 4 min -> seconds. A rerun of `sim_multistage.py` now repeats episodes that ended in an error.

### 2026-12-13 22:40 — merged planner against stage switch, first full test: no gain from the kick specialist
Same 96 layouts, 14D v4 at 80k walks and dribbles in both; `runs/ms_eval/sw14v4_80k_login.json` (login node, one run so far).

| planner | good | strict kicks | kicks that work once reached | median speed | >= 2 m/s |
|---|---|---|---|---|---|
| merged (two runs) | 58, 69 | 64, 72 | 72%, 83% | 1.93, 1.85 m/s | 27, 23 |
| stage switch (6D walk + kick specialist kicks) | 53 | 63 | 73% | 1.98 m/s | 31 |

Good: switch - merged -11% [-22%, +1%]; strict kicks -5% [-16%, +5%]. Part of the "good" difference comes from the taps (92% against 93-97%
touched), which are planned by the same model in both, so that part is luck. Second run: cluster job 213923.
Repeat of the 12D v4 at 80k: 213943 (it had one run, the 14D two). 14D - 12D on the same data, 80k: +13% [+2%, +24%].

### 2026-12-13 23:45 — overfitting tests done for two models; weak taps found; merged beats stage switch
**14D v4 over all checkpoints** (good of 96): 40k 38, 80k 58 + 69, 120k 50, 160k 46, 200k 35.

**Overfitting** (`runs/overfit/h12v3.json`, `h14v4.json`; loss x 1000 on training / new episodes; last column: new / training loss at noise < 64)
| | 40k | 80k | 120k | 160k | 200k | fine ratio 40k -> 200k |
|---|---|---|---|---|---|---|
| 12D v3 | 1.89 / 1.93 | 1.63 / **1.73** | 1.55 / 1.75 | 1.49 / 1.78 | 1.43 / 1.83 | 1.10 -> 3.00 |
| 14D v4 | 2.18 / 2.13 | 1.89 / 1.88 | 1.83 / 1.85 | 1.78 / **1.85** | 1.74 / 1.86 | 1.01 -> 1.49 |

- 12D v3 overfits: the loss on new episodes is lowest at 80k and then rises. 14D v4: the gap grows, but the loss on new episodes stays
  flat, so the denoising loss does NOT explain why this model drops most in the simulator (66% -> 36%).
- Not copied: plans for new episodes are 4-5% FARTHER from the nearest training plan than real new episodes are.
- The advantage on training windows is tied to their coordinates: after moving and turning the same windows the ratio is 1.09 (12D v3)
  and 1.08 (14D v4) at 200k instead of 3.00 and 1.49.
- Planned place at the first tap: 7-8 cm off at 80k and at 200k. Plans without a fault: not fewer at 200k. Plans for one start: less varied (9.0 -> 8.3 cm,
  12D v3 8.2 -> 6.4).

**Weak taps** (`g1_4d/weak_taps.py`, 2,700 simulated taps of all models): planned ball movement in the first 0.5 s < 0.3 m -> 53% good taps,
0.3-0.45 64%, 0.45-0.6 80%, 0.6-0.75 84%. 17-47% of the taps are planned below 0.45 m. Not more at 200k than at 80k.

**Which part of the plan?** (`g1_4d/swap_test.py`, one tap, 120 recorded layouts no model has seen, 14D v4, > 0.2 m toward the goal):
recording + MLP 90%, 80k 91%, 200k 84%, 200k with the ball path of the 80k plan 90% (+8 -1, p = 0.04), 80k with the ball path of 200k 88%,
headings exchanged 86-89%. **Prefer strong taps** (`ms_server.py --strong 0.55`): 200k 84 -> 92% (+12 -2, p = 0.01), 80k 91 -> 93%.
Closed-loop tests with it: seed 77 on the login node (80k, 200k), new layouts with seed 78 on the cluster (213979-213982).

**Merged against stage switch**, second run of the stage switch: 53 good, 63 strict (first: the same numbers). Switch - merged: good -11% [-21%, -2%],
strict -5% [-15%, +4%]. Walk + kick problems (`--near --thr 4`, 96): merged 14D 80k 64 good / 65 strict, 6D specialist 49 / 53
(good -16% [-29%, -2%]). So one merged model is at least as good in both tasks.
My mistake: the new option broke the running v4 test (213925); fixed, again as 213987.

### 2026-12-13 23:58 — OVERFITTING_REPORT.md written; overfitting in the fine details is proven for all three models
Paired on the same new episodes, 80k -> 200k (`runs/overfit/*_paired.json`, loss below noise level 256): 12D v3 +34% [+29, +39], 12D v4 +6% [+4, +9],
14D v4 +6% [+4, +8], while on training episodes it falls by 30-40%. Total loss on new episodes: +5.4%, -1.8%, -0.7%. (Earlier entry: "14D flat" holds for
the total loss only.) Recall test: given start and end only, 12D v3 redraws the exact path (10 cm) of 51% of the training and 23% of the new
episodes at 200k, 19% / 18% at 80k: this model does memorise. 14D v4: 42% / 46%, no advantage for training episodes.
12D v4 at 80k repeated: 40 good (first 51). 200k - 80k over all models now -19% [-26, -12]; 12D v4 alone -8% [-20, +5], not significant.
`--strong 0.55` in full episodes, 14D 80k, seed 77: 53 good, 55 strict: no gain over 58 / 69, although single taps improved. 200k running.

### 2026-12-14 00:05 — new layouts confirm the best model; "strong taps" is no clear gain
14D v4 80k on 96 NEW layouts (seed 78): 58 good, 63 strict (seed 77: 58 and 69). `--strong 0.55`:
| | plain | strong | difference in good |
|---|---|---|---|
| 80k, seed 77 | 58, 69 | 53 | -11% [-23%, +1%] |
| 80k, seed 78 | 58 | 63 | +5% [-8%, +19%] |
| 200k, seed 77 | 35 | 44 | +9% [-4%, +23%] |
At 80k no effect (the two tests point in opposite directions); at 200k perhaps a little. Stays off. 200k on seed 78 with and without: 213981, 213982.
Chained: 214007 builds `multistage_v5.npz` (v4 + 36,000 runs) after the last two generation jobs, then trainings 214008 (`diffusion14d_v5`, only
more data) and 214009 (`diffusion14d_v5_aug`, moved and turned windows + cosine decay).

### 2026-12-14 01:00 — the drop is smaller on new layouts; tap and kick training become unrelated
**14D v4 200k on the new layouts (seed 78): 50 good, 56 strict**, against 58 / 63 at 80k: -8% [-22%, +5%], not significant. On seed 77 the same comparison
gave -30% [-42%, -18%]. 80k was chosen as the best checkpoint on seed 77, so that set flatters it. Fair test submitted: all three models, 80k and 200k,
seeds 78 and 79 (214075-214084); `ckpt_table.py` now reports these "new" layouts separately. Until then the -19 points of the report are an upper estimate.
`--strong 0.55` at 200k, seed 78: 46 good against 50. Both sets together: 80k -3% [-12%, +6%], 200k +3% [-7%, +13%]. No effect, stays off.
**Gradients with 768 windows per skill** (213941, 213987), noise-corrected cosine, 80k -> 200k: tap against kick 0.66 -> 0.16 (12D v4), 0.88 -> -0.03 (14D v4):
not opposite, but unrelated. Training against new episodes: 0.84 -> 0.65 (12D v3), 1.00 -> 0.93 (12D v4), 1.01 -> 0.97 (14D v4). The earlier report said that the 14D
gradients pull apart too (0.50 against 0.60); that was only the noise of the windows.
**12D v4 memorisation tests:** recall 43% training / 45% new at 200k, no advantage for training episodes, same as 14D v4. Figures 2-6 now show three models.

### 2026-12-14 19:40 — new layouts finished: the drop is real (-13 points), largest with the least data; four trainings done
**192 new layouts (seeds 78, 79), good 80k -> 200k:** 12D v3 49+61 -> 33+35 (-22% [-32, -12]), 12D v4 47+56 -> 46+39 (-9% [-19, 0]), 14D v4 58+59 -> 50+53 (-7%
[-17, +3]), all -13% [-19, -7]. The old -19% (and -30% for 14D) was inflated: 80k had been chosen on seed 77. 12D v3 drops 13 points more [2, 25] than the two
v4 models, so drop and overfitting have the same order. 12D models lose at the kick (79 -> 58%, 78 -> 65%), 14D at the taps (83 -> 74%).
**Trainings A-D (213919 aug, 213920 reg, 214008 v5, 214009 v5_aug) reached 200k.** Data v5: 22,092 dribble + kick, 5,191 recoveries, 7,090 walk + kick.
Probe, fine detail (noise < 256), new / training at 80k -> 200k, and loss on new episodes 80k -> 195k:
A 1.05 -> 1.06, 2.46 -> 2.11; B 1.17 -> 1.41, 2.75 -> 2.66 (best at 130k); C 1.08 -> 1.17, 2.43 -> 2.13; D 1.04 -> 1.04, 2.41 -> 2.03 (x 1e-4).
So moved and turned windows remove the gap, more data halves it, cosine + weight decay + dropout do not remove it.
Simulator tests 215860-215875 (A-D, 80k and 200k, seeds 78 and 79); memory and gradient tests 215877-215880, 215882 (14D v4 again with averaged weights;
new option `diag_overfit.py --grad-weights`, because A-D were saved without raw weights).

### 2026-12-14 20:20 — A-D in the simulator: no drop any more, but not better; the last kick is the bottleneck
192 new layouts (seeds 78, 79), good 80k -> 200k: old 14D v4 117 -> 103; A (moved + turned) 82 -> 79; B (cosine, weight decay, dropout) 108 -> 106; C (v5 data)
102 -> 107; D (v5 + A + cosine) 84 -> 102. 200k - 80k: A-D together +2% [-3, +7], old -7% [-17, +3].
- A overfits least (gap 1.06) and is the worst: -18% [-28, -9] against the old model at 80k. B still overfits (1.41) and does not drop. Nothing beats the old 80k.
  So the loss on new episodes does not predict success, and removing overfitting is not the way to a better robot.
- Failures of all ten 14D tests (1,920 episodes): good 52%, **kick only touches the ball 28%**, falls while dribbling 6%, ball lost 5%, a tap missed 4%, fall at the kick 4%.
- `g1_4d/weak_kicks.py`, 1,700 kicks: planned place 5-25 cm behind and 5-20 cm left of the ball 79% strict kicks, elsewhere 57%, same sign in all ten tests. Share of kicks
  planned at a good place: old 80k 60%, A 80k 28%, D 80k 17%. 30% of the failed kicks reach 1.3-1.5 m/s (limit 1.5).
- New option `ms_server.py --kick-stance` (choose among the candidates by that place). Tests on layouts not used so far (seeds 80-82), old 80k and C 200k, with and
  without: 216059-216070. Second training of the old recipe to see how much one training differs from the next: `runs/diffusion14d_v4_rep2`.

### 2026-12-14 21:05 — choosing plans by the kick position does not help; tap against kick gradients: no result
- `--kick-stance`, 288 new layouts (seeds 80-82), good (strict kicks): old 80k 156 -> 161 (181 -> 181), C 200k 150 -> 156 (168 -> 173); both +1.9% [-4.0, +7.8].
  Kicks planned at a good place 57 -> 78% and 50 -> 79%, kicks that succeed 71 -> 71% and 72 -> 74%. So the place goes together with good kicks but does not cause them. Stays off.
  Four of the tests were preempted on ece-danielsoudry5 and resumed from their saved episodes.
- Over all 480 layouts not used for choosing a checkpoint (seeds 78-82): old 14D v4 80k 273 good (57%), C 200k 257 (54%).
- **Correction**: "tap and kick gradients become unrelated" (01:00) holds only for the raw weights. With the averaged weights (what the planner uses) there is no common
  pattern: 12D v3 0.47 -> 0.65, 12D v4 -0.72 -> -0.77, 14D v4 -0.19 -> 0.04 (80k -> 200k). Removed from the report and the paper text.
  Training against new episodes, averaged weights: 0.91 -> 0.43 (12D v3), 1.03 -> 0.84 (12D v4), 0.98 -> 0.72 (14D v4).
- Gap with the test of section 3, 80k -> 200k: old 1.11 -> 1.68, A 0.99 -> 1.02, B 1.10 -> 1.35, C 1.04 -> 1.12, D 1.00 -> 1.00. Figure `7_fixes`.
- Next: one kick from recorded starts, one part at a time (recording / + MLP / + diffusion), to see which part loses the kick.

### 2026-12-14 21:21 — one kick, part by part: the diffusion's path loses kicks, and tracker + MLP set a ceiling of about 72%
`g1_4d/kick_test.py`: 200 recorded good kicks (`held_plain.npz`, in no training file), robot in the default pose at the recorded start, one kick (`runs/tap_test/kick_plans*`).
| plan | strict kick | ball speed p50 | good | fell |
|---|---|---|---|---|
| recording itself (decoder + tracker) | 60% (16 refused by the decoder: no foot-ball contact; 65% without them) | 1.60 | 55% | 6 |
| recorded path + `mlp6d_taps_aug8` | **72%** | 1.79 | 63% | 5 |
| recorded path + `mlp6d_taps_v2` / `mlp6d_kmt_aug8` | 74% / 70% | 1.73 / 1.77 | 66% / 64% | 4 / 3 |
| diffusion old 80k + MLP | **48%** | 1.50 | 40% | 21 |
| diffusion C 200k + MLP | 56% | 1.57 | 52% | 10 |
Paired: recorded path -> old 80k +30 -76 (p = 1e-5), -> C +29 -61 (p = 0.001); old 80k -> C +59 -45 (p = 0.20); the three MLPs do not differ.
- So both parts lose kicks: about 28% fail even with a recorded path, and the diffusion's path loses another 16-24 points.
- Careful: the recorded paths are those of kicks that worked, which favours them. In full episodes the old model kicks 71% from its own starts, so these starts are harder for it.
- Paths compared (`g1_4d/kick_swap.py`, medians, recorded / diffusion): robot speed in the 0.5 s before the touch 0.69 / 0.35 m/s, turn around the touch 10 / 3 deg,
  first ball step 1.4 / 3.4 m/s (the ball is held until it is 0.3 m away, then jumps). Exchange test (ball, heading, body) running.

### 2026-12-14 21:33 — the kick plans stop behind the ball and jump; smoothing the body path gives +8 to +11 points on single kicks
Exchange test (old 80k, 200 recorded starts, strict kicks): as planned 48%, with the recorded ball 41%, heading 54%, **body 60%** (+67 -44, p = 0.04); recorded path 72%, with the
diffusion's ball 72%, heading 64%, **body 56%** (+35 -66, p = 0.003). So the body path is what is worse. Note: the same plans expanded a second time (tiny differences) give 48% again, but
54 of 200 single kicks change their result: one kick is close to a coin toss.
Body path (medians, along the direction to the goal, 0 = ball): recorded -0.41 / -0.25 / -0.06 / +0.03 m at 0.6 / 0.3 / 0 s before and 0.3 s after the touch; diffusion -0.30 / -0.17 / -0.16 / +0.14.
It waits 0.16 m behind the ball and then jumps: largest body step around the touch 0.26 m per 0.1 s (recorded below 0.1). Same in full episodes (0.26 old 80k, 0.24 C), also at taps (0.21).
`g1_4d/kick_smooth.py` (cubic curve from 1.0 s before to 0.4 s after the touch), same 200 starts: old 80k 48 -> **59%** (p = 0.02), C 200k 56 -> **64%** (p = 0.06); from 0.7 s before: 52% and 58%.
The window was chosen on these starts. Real test: full episodes, new layouts (seeds 83-86), `ms_server.py --smooth-kick 10:4`, 216452-216467.

### 2026-12-14 21:45 — the jump comes from holding the ball; free planning helps one model of two
- 40 starts x 16 raw plans, largest body step around the touch (median; recorded 0.08 m per 0.1 s): ball held until 0.3 m (our default) 0.28, until 0.1 m 0.14 / 0.13, not held 0.06 / 0.07
  (old 80k / C 200k). So the jump is made by `_apply_pin`, not by the diffusion. Without holding, the planned ball rests 7 / 3 cm off the real one (median; 90%: 16 / 11 cm).
- New `ms_server.py --free-ball` (off by default): no holding; afterwards `kick_smooth.tidy_ball` puts the ball in its place and moves the robot's path with it. 200 recorded starts, strict kicks:
  old 80k 48 -> 60% (p = 0.02), C 200k 56 -> 56%. Recorded path + MLP: 72%.
- Full episodes, `--smooth-kick 10:4`, first of four sets (seed 83), good: old 80k 57 -> 53, C 200k 58 -> 42. No sign of a gain; waiting for the others.
- In full episodes the kick works in 71-72% of the tries, as often as with a recorded path here (72%). So the limit there is probably the MLP + tracker. 64% of the failed kicks leave at 1.0-1.5 m/s
  (limit 1.5). Testing: the swing played 1.2 and 1.4 times as fast (`kick_smooth.faster_swing`).

### 2026-12-14 21:49 — a faster swing does not help
`kick_smooth.faster_swing`, 200 recorded starts, the part from 0.6 s before to 0.3 s after the touch played faster: recorded path + MLP 72% -> 72% (x1.2), 72% (x1.4), ball speed
1.79 -> 1.80 / 1.85 m/s; old 80k 48 -> 52% / 52% (p = 0.3). The tracker does not turn a faster reference into a faster ball. About 50 of 200 kicks change their result with any
small change of the plan, so a single kick depends on centimetres at the contact.

### 2026-12-14 21:52 — a second try when the kick was too weak
Old 80k, 431 kick stages (seeds 78-82): 309 strict kicks (72%), 112 touches. After a touch the ball goes toward the goal in 92%, moves 0.6 m (median) and lies still 0.5 m from the robot: a weak kick is like
another tap. 73% of them left at 1.0-1.5 m/s. Until now the episode ended there.
New `sim_multistage.py --kick-tries 2` (default 1, as before): when the ball stayed below 1.5 m/s the planner plans again from the new state and kicks once more. `kicks` in the results holds every try, so
"good at the first try" stays comparable with all earlier tests. Trial, 12 episodes: 3 weak first kicks, 1 of them good at the second try. Full test: seeds 83-86, old 80k and C 200k (jobs after 216467).

### 2026-12-14 22:20 — smoothed kicks do not help in full episodes
`--smooth-kick 10:4`, 384 new layouts (seeds 83-86), good (strict kicks): old 80k 218 -> 226 (242 -> 253), C 200k 205 -> 198 (221 -> 229); both good +0.1% [-4.4, +4.7], strict +2.5% [-2.0, +7.0].
The gain on 200 recorded starts (+8 to +11 points) does not carry over: in full episodes the kick already works in 71% (old) and 67% (C) of the tries. Stays off.
All layouts that were not used for choosing (seeds 78-86, 864): old 80k 491 good (57%), C 200k 462 (53%).

### 2026-12-14 22:50 — a second try raises good episodes from 60% to 71%
`sim_multistage.py --kick-tries 2`, 384 new layouts (seeds 83-86), jobs 216505-216512. Good at the first try and within two tries, counted in the same episodes:
| model | good, first try | good, within two tries | gain | second tries | of them strict kicks | fell |
|---|---|---|---|---|---|---|
| old 14D v4, 80k | 230 (60%) | **274 (71%)** | +11.5 [8.3, 14.8] | 85 | 49 (58%) | 40 (4 in episodes with two tries) |
| C (`_v5`), 200k | 212 (55%) | **261 (68%)** | +12.8 [9.4, 16.1] | 85 | 59 (69%) | 51 (3) |
- Against the separate one-try runs on the same layouts (218 and 205 good): +14.6 [7.8, 21.4] and +14.6 [8.1, 21.1]. Old minus C with two tries: +3.4 [-2.9, +9.9], not settled.
- Nothing was trained: the same planner plans again from the new state. An episode with two tries takes 29 s (median) instead of 23 s.
- What still fails with two tries, old / C: fell 40 / 51, weak twice 35 / 25, lost the ball 22 / 20, a tap missed 12 / 24, other 1 / 3.
- **Do not compare 71% with older results**: those all allow one kick. The number to compare is the first try: 57% over all 864 layouts.
- Videos in `runs/videos/2026-12-14/`: `second_try_1..3.mp4` (first kick weak, second one good), `second_try_all3.mp4` (side by side), `second_try_FAIL_weak_twice_1..2.mp4`.
- Still running: second training of the old recipe (`g4rep2`, 216074). Afterwards 80k and 200k on seeds 78 and 79.
- Started 22:52: `--free-ball` with two tries in full episodes (old 80k, seeds 83-86, jobs 216570-216573; TAG `h14v4_80k_s83_free_try2` etc.). Queued behind the second training:
  80k and 200k on seeds 78, 79, 83, 84 (216574-216581, TAG `h14v4rep2_80k_s78` etc.).

### 2026-12-14 23:05 — planning without holding the ball does not help in full episodes
`--free-ball` with `--kick-tries 2`, old 14D v4 80k, 384 layouts (seeds 83-86), against the default (ball held) with two tries on the same layouts:
| | good, first try | good, within two tries | first kick strict | second kick strict | fell | lost |
|---|---|---|---|---|---|---|
| ball held (default) | 230 (60%) | 274 (71%) | 246 of 334 (74%) | 49 of 85 | 40 | 22 |
| free ball | 196 (51%) | 269 (70%) | 226 of 346 (65%) | 81 of 111 | 44 | 15 |
| difference in points | -8.9 [-15.4, -2.3] | -1.3 [-7.3, +4.9] | | | | |
- Against the separate one-try run (218 good) the first try is -5.7 [-13.0, +1.3]. So no better at the first try, probably worse, and the same with two. Stays off.
- Third time that a gain on single kicks from recorded starts does not carry over (smoothing twice, free ball): `kick_test.py` is not a good guide for what helps in full episodes.
- Second kicks work more often with the free ball (73% against 58%), but these are different situations and it was noticed afterwards: an idea, not a result.

### 2026-12-16 17:05 — the second training stopped at 135k of 200k: the project disk is full
- `g4rep2` (216074) died on 2026-12-15 at 03:05 while writing its log. `/home/projects/crml-prj10844` has 200 GB of 200 GB used. Its tests never started (dependency on the finished training); cancelled.
- Largest part: `runs/ms_eval/*.parts`, 161 GB, of which 221 files are raw video frames that `sim_multistage.py` keeps after the mp4 is written. Nothing deleted yet.
- Checkpoints up to 120k steps exist. The 80k one is being tested now on seeds 78, 79, 83, 84, results in `~/g1_diffusion/ms_eval_home/` because the project disk is full.

> The entries from 2026-12-16 17:25 on were first written to `~/g1_diffusion/shadow/PENDING_DOCS.md` because the project folder
> could not be written (over its disk limit); merged here on 2026-12-23. Scripts named `~/g1_diffusion/...` have copies in `home_scripts/` of the repo.

### 2026-12-16 17:25 — videos with the planner's shadow; the same recipe trained twice; project folder over its quota
- **Quota, correction**: the project uses 501.4 GB and its limit is 200 GB (`lfs quota -h -p 10844 /home`). A 0.9 GB checkpoint was still saved on 2026-12-15 at 02:13 with about the same usage,
  the training died at 03:05, so the limit was probably lowered or switched on in between. Removing the raw frames (158 GB) is not enough. New files get 0 bytes; today's work is in
  `~/g1_diffusion/shadow/` and `~/g1_diffusion/ms_eval_home/`, with links from `g1_4d/render_shadow.py` and `runs/videos/2026-12-16`.
- **Second training of the old 14D recipe at 80k** (`diffusion14d_v4_rep2`, label 60000), 384 layouts (seeds 78, 79, 83, 84), one kick: 198 good (52%) against 228 (59%) of the first training,
  -7.8 [-14.8, -0.5]; strict kicks 223 against 250. So two trainings of one recipe differ by about 8 points: the gaps of B and C to the old model (-5) are within that, those of A and D at 80k (-18, -17) are not.
  "Old 14D at 80k is the best" holds for that checkpoint, not for the recipe.
- **Shadow videos**: `sim_multistage.py --shadow N` records real pose + planned pose at 25 Hz (about 0.3-1 MB per episode, no raw frames), `render_shadow.py` draws the robot, the see-through planned robot and
  ball, and a map with the whole plan and the part that is thrown away. `ms_server.py` now also returns the whole chosen candidate (`full10`, `skip`). 24 episodes of seed 83 with two tries: 18 good.
  Robot to shadow 10 cm (median), 21 cm (90%). 39 taps: planned 0.90 m toward the goal, real 1.11 m (medians), but only 36% end within 30 cm of the plan. So planning again after each touch is needed.
- How planning works (old 14D 80k, 864 episodes): 2.6 plans per episode; next plan 10 s (6.7-14.3) after a dribble plan starts. Parts per plan: 1 in 34%, 2 in 41%, 3 in 24%, 4 in 0.5%.
  One answer takes 2.4 s (1.1-3.8) with 8 robots on one GPU; the simulator is paused meanwhile.
- `one_plan.png` (`fig_plan.py`): one plan explained (episode 22, first plan).

### 2026-12-16 18:15 — walk + kick planner: the direction score reads the row we impose; fixing it changes nothing
- Confirmed: `G1Planner.pick` (used by `Planner4D`) scores the ball at min(kick + 15, LAST row), although its own comment says the last row is fixed by the end condition. The kick is at step 109-123 of 128, so the last
  row is read in 128 of 128 plans (6D joined 80k), 127 (6D joined 200k), 128 (4D joined), 125 (4D kicks), 119 of 125 (53D). Between clean candidates of one problem the old score has no relation to the planned
  direction before that row (rank correlation -0.08, median over 104 problems).
- Test (`~/g1_diffusion/pick_test/pick_test.py`): 6D joined 80k, the same 32 candidates per problem, three ways to choose, 5 repeats (2 mm shifts, jobs 223261, 223262):
  | choice | strict kicks of 128, mean of 5 | within 30 deg | planned direction error p50 / p90 |
  |---|---|---|---|
  | old (last row) | 90.2 | 85.0 | 2.6 / 6.0 deg |
  | fix (row before the last) | 89.2 | 83.0 | 1.1 / 3.7 deg |
  | penalties only, first clean candidate | 85.0 | 76.6 | 2.5 / 6.2 deg |
  fix - old: kicks -1.0 [-8.4, +6.4], within 30 deg -2.0 [-9.6, +5.6]. Penalties only - old: -5.2 [-13.4, +2.8], within 30 deg -8.4 [-16.2, -0.6].
- Why no gain: all clean candidates already aim within 12 deg of the goal (p90 6 deg). The real kicks are 12 deg off (p50; p90 26) with almost no relation to the plan (rank correlation 0.06).
- The multi-stage planner does not have this fault: `planner_ms.py` drops the imposed row before scoring. `pick` is not changed yet (project folder over its quota).
- A failed load emptied `model_config.txt` in the 6D joined run folder (a printout of the network, rewritten at every load; `model_config.pkl` and the checkpoints are untouched).

### 2026-12-16 18:25 — one command to try a model: `~/g1_diffusion/try/try_model.sh` (link: `slurm/try_model.sh`)
`bash ~/g1_diffusion/try/try_model.sh MODEL TASK N SEED` (or `sbatch`): planner, simulator and shadow videos, output in `~/g1_diffusion/try/` (link: `runs/videos/try`). Models 14dim, 14dim_again, 14dim_moredata, 14dim_reg,
12dim, 12dim_recover; tasks dribble and kick. All six models and both tasks tested; 3 episodes take 2 minutes on the login node. `tools/server.py` = `ms_server.py` without the write to `model_config.txt`.

### 2026-12-16 18:31 — end distance of the ball in the plan: 1.35 m stays, no other distance is better
- Question: the last row of every plan puts the ball 1.35 m toward the goal (median of the training file), whatever the goal distance. Is another distance better?
- Test: 6D joined 80k + `mlp6d_kmt_aug8`, the 128 fixed problems x 3 runs (start ball moved by ~2 mm), same noise per problem. Only the end row changes; the robot end position is the one of the 500 training episodes with the most similar roll. `goal` = the ball ends at the goal itself (1.56-3.99 m). Jobs 223304-223306, no retraining.
| ball end | strict kicks of 384 | against now, points [95%] | within 30 deg | real ball roll (median of kicks) |
|---|---|---|---|---|
| **1.35 m (now)** | **70.8%** | - | 65.4% | 1.50 m |
| 1.0 m | 31.0% | -40 [-47, -32] | 26.8% | 1.05 m |
| 1.35 m, robot end matched | 70.6% | 0 [-8, +7] | 62.0% | 1.65 m |
| 1.5 m | 69.3% | -2 [-8, +5] | 64.6% | 1.53 m |
| 2.0 m | 65.6% | -5 [-12, +2] | 55.5% | 1.53 m |
| 2.5 m | 65.6% | -5 [-13, +3] | 58.9% | 1.54 m |
| 3.0 m | 57.0% | -14 [-22, -6] | 50.0% | 1.37 m |
| 3.5 m | 68.8% | -2 [-9, +6] | 58.9% | 1.72 m |
| at the goal | 61.7% | -9 [-17, -1] | 51.3% | 1.52 m |
- The plan follows the request (planned ball speed 0.2 s after the touch: 1.1 m/s now, 1.5 at 2 m, 1.9 at 3.5 m), the real ball does not (median speed over all runs 1.6-1.7 m/s in every version from 1.35 m up). So the limit is after the diffusion: MLP + CF-Track do not swing harder when the plan asks for it.
- The ball passes within 0.45 m of the goal point in only 4-9% of the runs (1.35 m and more): it stops about 1.3 m short (median).
- Not tested: a free last row (no ball end at all), and retraining with the real final ball position as the goal.
- Files: `~/g1_diffusion/end_distance/` (`end_distance.py`, `combine.py`, `stage1/`).

### 2026-12-16 18:50 — the told switching distance changes when the robot kicks, not how far the ball goes
- No new runs: 960 stored closed-loop runs (14D v4 80k, `runs/ms_eval/h14v4_80k*.json`, seeds 77-86, default server) and `multistage_v4.npz`.
| told distance | runs | "good" | strict-kick speed (median) | ball came within 0.45 m of the goal point |
|---|---|---|---|---|
| 2 m | 320 | 153 (48%) | 1.91 m/s | 148 (46%) |
| 3 m | 320 | 190 (59%) | 1.91 m/s | 37 (12%) |
| 4 m | 320 | 206 (64%) | 1.93 m/s | 7 (2%) |
- "Good" only asks for a strict kick within 45 deg of the goal direction, not that the ball arrives, so it favours 4 m.
- Training data agrees: median ball roll after the kick 1.56 / 1.60 / 1.58 m for 2 / 3 / 4 m (walk -> kick episodes: 1.35 m).
- Actions in the same file: exactly one of walk / dribble / kick is on in all 14.9 M steps.

### 2026-12-16 19:05 — "good" is not a goal; accidental bumps; longer dribbles
- Asked by the user after a video where the ball was hardly touched. 864 episodes of old 14D 80k, one kick (`~/g1_diffusion/bump/analyse.py`): 491 "good" (57%), but the ball comes within 0.5 m of the goal point (rolling on
  included) in only 22% of all and 29% of the good ones; by switching distance 2 / 3 / 4 m: 142 / 40 / 7 of 288. Reason: the ball slows by 1 m/s^2, so a 1.9 m/s kick rolls 1.8 m. **All earlier "good" numbers say
  "real kick, roughly the right way", not "goal".** New number from now on: `at_goal` = ball within 0.45 m of the goal point (the goal is 0.9 m wide) and no fall.
- Accidental bumps (ball moved > 8 cm more than 0.5 s before the planned touch): 9% of the tap plans, 19% of the kick plans, 30% of the episodes; good 50% with, 60% without a bump. With 0.2-0.3 m planned room 16% of the taps are bumped, above 0.4 m 2%.
- Training episodes dribble 1.0 m (median), at most 2.4 m; ball to goal at most 6.5 m. That is why dribbles are short.
- Copies `~/g1_diffusion/bump/sim_ms2.py`, `server_ms.py` (project not writable): `--until-goal` (plan again after a kick that stops short), `--tell-thr`, `--bump` (plan again 0.3 s after an early hit), `--dist` (start distance to the goal),
  `--carrot` (show the planner a goal at most this far away), server `--clear` (room around the ball). Tests 223415-223422, 223466-223470: seeds 87, 88 (96 each), long dribbles seed 89 (48).
- First result, default with two kicks, seeds 87 + 88: 122 of 192 good (64%), 51 at the goal (27%); by switching distance 38 / 11 / 2 of 64.
- `try_model.sh` now goes on until the goal, kicks from 2 m, and takes `DIST=`. DIST=6, 4 episodes: 3 at the goal (before the two fixes 1).

### 2026-12-16 20:10 — the ball reaches the goal in 87% (before: 27%), without training; examples of kick-only and dribble + kick models
At the goal = ball passes within 0.45 m of the goal point (from any side, rolling on included), robot did not fall. Old 14D 80k + `mlp6d_taps_aug8`.
| setting | layouts | at the goal | fell | refused |
|---|---|---|---|---|
| before: kick from 2 / 3 / 4 m, two tries | 192 (87, 88) | 51 (27%) | 26 | 0 |
| kick from 2 m (`--tell-thr 2`), two tries | same | 100 (52%) | 21 | 5 |
| + go on until the goal (`--until-goal`) | same | **154 (80%)** | 16 | 12 |
| + room 0.42 m and new plan after a bump (`--clear --bump`) | same | 144 (75%), -5 [-14, +3] against the line above: stays off | 24 | 8 |
| **final: until the goal, goal shown at most 4 m away (`--carrot 4`), walk to a ball that rolled away** | **192 new (90, 91)** | **167 (87%)** | 22 | 0 |
Differences, paired: 2 m +25.5 [17, 34], until the goal +28 [19, 37]. Final episodes: 4.5 plans, 2.5 taps, 2.0 kicks, 35 s (median).
Goal 6 m away (48 layouts, seed 89): 29 without, 43 with the moving target (90%); goal 10 m away: 31 (65%), 16 falls, 6.7 taps.
One kick, ball 1.5-2.5 m from the goal, 192 layouts (92, 93): 4D kicks only 25 at the goal (13%), 122 strict; 6D kicks only 41 (21%), 131; 14D dribble + kick 36 (19%), 128. 6D - 4D +8.3 [1.0, 15.6]; 14D - 6D -2.6 [-9.9, +4.7].
So one kick rarely reaches the goal with any model; trying again is what helps.
- The simulator switched the controller off 0.5 s before the end of each episode, so the robot sags in the last frames of older videos (upright in all goal episodes until then: height >= 0.69 m, tilt <= 28 deg). `sim_ms3.py` ends with a step into a stand.
- Training started: 14D on the 7,090 walk + kick episodes of v4 only (`~/g1_diffusion/kickonly/diffusion14d_kickonly`, data `multistage_v4_kickonly.npz`, 80k steps, job 223529). Tests 223562, 223566 follow by themselves. Still running: 4D with
  dribble + kick (= `diffusion10d_ms`) on seeds 90, 91 (`final4`), final setting with the stand at the end on seed 94 (`stand14`).
- `try_model.sh`: new models 4dim, 4dim_kick, 6dim_kick, 14dim_kick; `VIDEOS=`. Side-by-side videos: `~/g1_diffusion/try/compare/`, made by `tools/grid.py`.

### 2026-12-17 09:20 — 14D trained only on kicks: no better than the others at one kick
- One kick, ball 1.5-2.5 m from the goal, 192 layouts (92, 93): 14D kicks only 29 at the goal (15%), 121 strict, 15 falls. Against 14D dribble + kick: -3.6 [-10.9, +3.1]; against 4D kicks only +2.1 [-4.7, +8.9]. 12 example starts (seed 500): 0 at the goal.
- 4D dribble + kick (`diffusion10d_ms`), final setting, 192 layouts (90, 91): 79 at the goal (41%), 76 falls, 22 refused; 14D 167 (87%), 22 falls; paired +45.8 [37.5, 54.2].
- 14D final setting, robot must still stand after the last step (seed 94): 87 of 96 (91%), 9 falls.
- Kick again until the goal (`UNTIL_GOAL=1`, seed 600, 12 starts each): 14D kicks only 9, 6D kicks only 8, 4D kicks only 8. When the ball ends more than 3 m from the goal, 4dim_kick / 6dim_kick get taps from the 14D
  dribble + kick model (`--switch rule`); 14dim_kick stops there ("min() arg is an empty sequence": it has no dribble data).
- Side by side, four models: `~/g1_diffusion/try/compare/kick_all_four.mp4`. `try_model.sh`: `UNTIL_GOAL=1` on kick now writes to its own folder (`_untilgoal`).
- When a plan is replaced: it is followed past the touch to the calmest moment before the next planned touch (`cut_point`). Example 14dim_dribble_s500 episode 1: touch 6.0 s, new plan 12.3 s (the next touch was planned at 13.9 s), kick 15.7 s.

### 2026-12-20 08:40 — clean data folder for the 14D model
`~/g1_diffusion/data_clean/` (project symlink `g1_4d_mlp/data_clean`): every data file the current model (`diffusion14d_ms_v4` 80k + `mlp6d_taps_aug8`)
was trained on and the files they came from, sorted into 1_kick / 2_walk / 3_dribble (taps only, dribble -> kick, recovery, held-out) /
4_diffusion14d_train / 5_mlp_train / 6_models_symlinks / 9_not_for_14d (kick-only, uncleaned joined, v5). Hard links to `~/g1_diffusion/data/`
(0 bytes extra), symlinks for project files. README.md there: lineage, exact build commands, columns, seeds, pitfalls; MANIFEST.tsv: 48 files.
Found while tracing: `multistage_v4.npz` = dk_thr234 + dk2_0/1 + bump_0/1 (good + `--recover`) + joined_clean kicks; the checkpoint loads
`~/g1_diffusion/data/multistage_v4(.planner).npz` by absolute path, so the old folder must keep those names.

### 2026-12-23 — logs merged, scripts from the home folder copied into the repo
- PROGRESS.md, README.md and OVERFITTING_REPORT.md brought up to date from `~/g1_diffusion/shadow/PENDING_DOCS.md` (entries 2026-12-16 17:25 to 2026-12-20).
- The scripts behind the newest results live in `~/g1_diffusion/` (the project could not be written): `bump/` (`server_ms2.py`, `sim_ms3.py`: until the goal,
  `--tell-thr`, `--carrot`, kick specialists), `try/try_model.sh` + `try/tools/grid.py`, `shadow/render_shadow.py` + `fig_plan.py`, `kickonly/train.sbatch`, `pick_test/`.
  Copies are in `home_scripts/` (same subfolders); they use absolute paths and run from the home folder.
- The project disk is still over its limit (501 GB of 200 GB); git commits are made from a clone in the home folder.
