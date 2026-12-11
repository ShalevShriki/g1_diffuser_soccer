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
