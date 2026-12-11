# AntSoccer Kick / Release: Implementation Summary and Updated Plan

Last updated: 2026-07-18

## Objective

Generate an actual AntSoccer release/kick rather than continuous dribbling:

1. the ant contacts and accelerates the ball;
2. the ball moves toward a short target point `Y`;
3. the ball continues moving after the last ant-ball contact;
4. the ant separates from `Y` instead of remaining on top of the ball.

The immediate experiment is an isolated short release. Full carry-and-kick
planning should only be attempted after this primitive works reliably.

## State definitions

The full AntSoccer observation is 42D:

- ant qpos: `0:15`
- ball qpos: `15:22`
- ant qvel: `22:36`
- ball qvel: `36:42`
- ball XY: `15:17`
- ball XY velocity: `36:38`

The released checkpoint currently used for planning is 17D:

```python
obs_select_dim = tuple(range(17))
```

It contains ant qpos and ball XY, but no velocity. The new 19D state is:

```python
obs_select_dim = tuple(range(17)) + (36, 37)
```

It appends ball `vx, vy`. `range(19)` is incorrect because full-observation
indices 17 and 18 are other ball qpos values, not ball velocity.

## Work completed

### 1. Removed kick oversampling

The earlier kick-oversampling (`kickOS`) experiment and isolated kick-analysis
artifacts were removed. The new approach does not depend on dataset
oversampling. Unrelated multi-ant work was left untouched.

### 2. Training-free short-release guidance

Implemented in:

- `diffuser/guides/kick_guidance_v1.py`
- `diffuser/models/cd_stgl_sml_dfu/stgl_sml_diffusion_v1.py`

The diffusion model can now apply guidance after each DDPM/DDIM denoising step.
Losses and constraints are computed in world coordinates using differentiable
LimitsNormalizer conversion.

Available ablations:

- `A0`: no training-free guidance
- `A1`: soft terminal ball-target loss
- `A2`: soft late ant-exclusion loss
- `A3`: hard late ant-exclusion projection

The A2 loss is:

```text
lambda_ball * ||ball_H - Y||^2
+ lambda_exclude * mean(ReLU(exclusion_radius - ||ant_t - Y||)^2)
```

The exclusion term applies from `late_start_frac * horizon` onward and has an
extra terminal penalty.

For A3, every late ant XY point inside the exclusion circle is projected to:

```text
distance(ant_t, Y) = exclusion_radius + hard_margin
```

after every denoising step. The default margin is `0.05`.

Important: A3 is a hard constraint on the **diffusion plan**, not on MuJoCo.
The inverse-dynamics controller can still fail to track the constrained plan.

### 3. Short-kick task and terminal setup

Implemented in:

- `diffuser/ogb_task/ogb_maze_v1/plan_ogb_short_kick_sml.py`
- `diffuser/ogb_task/ogb_maze_v1/plan_ogb_short_kick_sml.sh`
- `diffuser/ogb_task/ogb_maze_v1/ogb_stgl_sml_planner_v1.py`

For each evaluation problem:

```text
direction = normalize(original_goal_xy - initial_ball_xy)
Y = initial_ball_xy + kick_distance * direction
```

The diffusion terminal goal places:

- the ball at `Y`;
- the ant behind `Y` along the kick direction;
- the ant at `kick_setup_radius` from `Y`.

The setup radius is automatically raised to at least:

```text
exclusion_radius + 0.5
```

The default setup radius is 2.5. This is a terminal target pose, not an
exclusion radius.

The shell runner now exposes:

```text
argument 1: GPU
argument 2: number of episodes
argument 3: planning seed (`pl_seeds`)
argument 4: ablation (`A0`/`A1`/`A2`/`A3`)
argument 5: exclusion radius
argument 6: starting evaluation-problem index (`ep_st_idx`)
```

Example:

```bash
cd /home/projects/crml-prj10844/comp_diffuser_release
bash diffuser/ogb_task/ogb_maze_v1/plan_ogb_short_kick_sml.sh \
  0 5 -1 A3 1.5 10
```

This runs evaluation problems 10 through 14. `ep_st_idx` selects problems; it
is not the random planning seed.

### 4. Release metrics and separate success definitions

Each run writes:

- `00_rollout.json`
- `short_kick_release_metrics.json`

The save path is updated after the planner appends `-sr<env_success_rate>`, so
metrics survive directory renaming.

OGBench environment success only requires the ball to be within its goal
tolerance. It does not require ant separation and is therefore not proof of a
kick.

`kick_success` is tracked separately and currently requires:

1. minimum or final ball error to `Y` <= `ball_tol` (default 0.75);
2. ball displacement after last ant contact >= `free_disp_min` (default 0.5);
3. final ant distance from `Y` >= `exclusion_radius` (default 1.5).

The JSON files report `ep_srate` for environment success and `kick_srate` for
release success.

### 5. 19D diffusion and inverse dynamics

Added:

- `config/ogb_ant_soc/og_antSoc_Ar_o19d_DiTd768_PadBuf_Ft64_ts512_fs4_h160_ovlp56MditD384.py`
- `config/ogb_invdyn/og_inv_ant_soc/og_antSoc_Ar_o42d_g19d_invdyn_h120_dout02.py`
- `/home/projects/crml-prj10844/train_ogb_diffusion_19d.sbatch`
- `/home/projects/crml-prj10844/train_ogb_invdyn_19d.sbatch`

The existing inverse-dynamics model consumes:

```text
42D current observation + 17D planned goal = 59D input
```

The new model consumes:

```text
42D current observation + 19D planned goal = 61D input
```

The two models can be trained in parallel because both train from the offline
dataset and do not depend on one another's checkpoints:

```bash
cd /home/projects/crml-prj10844
sbatch train_ogb_diffusion_19d.sbatch
sbatch train_ogb_invdyn_19d.sbatch
```

A 19D diffusion checkpoint can still be tested with the old inverse dynamics
by setting `inv_goal_dim = 17`; planned ball velocity is then discarded. To
make the controller use planned velocity, the 19D-goal inverse dynamics is
required.

## Experimental results so far

### A2 soft exclusion, evaluation problems 0-4

Run:

```text
260718-172939-400-shortkick-A2-d2-gs2-nm5-ncp5-evSd-1-st0-sr40
```

Results:

- environment success: 40%
- kick success: 0%
- all five final fused plans passed the current planned kick criteria
- executed rollouts failed because of continued contact, insufficient free
  displacement, or the ant ending inside the exclusion radius

### A3 hard projection, evaluation problems 10-14

Run:

```text
260718-180010-223-shortkick-A3-d2-gs2-nm5-ncp5-evSd-1-st10-sr80
```

Results:

- environment success: 80% (episodes 10-13)
- kick success: 0%
- all five final fused plans passed the current planned kick criteria
- episodes 10-13 had sufficient ball proximity and post-contact displacement,
  but the final ant distance was below 1.5
- episode 14 failed the free-displacement criterion

The A2 and A3 environment-success percentages are not a controlled comparison:
they use different evaluation problems (`0-4` versus `10-14`).

## Current conclusion

The guidance and hard projection successfully alter the **planned**
trajectories. They do not yet produce a physical release in the executed
rollout.

The main gap is plan-to-action tracking:

- 17D diffusion cannot represent ball velocity;
- the existing controller can follow position waypoints while continuing to
  dribble;
- the hard projection can introduce abrupt ant-position changes that are
  geometrically valid but difficult for inverse dynamics to execute;
- adaptive replanning can repeatedly pull the ant back toward the task instead
  of preserving a completed release;
- the 2000-step evaluation is much longer than the isolated kick event.

Planned metrics are also optimistic because `fused_traj_ep` is preallocated to
the full compositional horizon and its unused suffix is filled with the final
goal. Planned kick success should not be treated as physical success.

## Updated plan

### Phase 1: make the isolated evaluation trustworthy

1. Truncate planned metrics to the actually generated/executed trajectory
   rather than evaluating the padded fused trajectory.
2. Store the hard-constraint violation rate over the constrained portion of
   every sampled component.
3. Add a short post-contact evaluation window and report:
   - last contact timestep;
   - ball displacement after contact;
   - ant-ball separation after contact;
   - ant distance from `Y`;
   - ball velocity when available.
4. Stop using environment success as the primary kick result.

### Phase 2: controlled 17D ablation

Run A0, A2, and A3 on the same:

- `ep_st_idx`;
- episode count;
- planning seed;
- checkpoint;
- replanning settings.

Compare hard radii 1.5 and 2.5. The 2.5 test automatically moves the terminal
setup radius to at least 3.0.

Also test a short no-replan or low-replan protocol. This isolates whether
adaptive replanning is causing the ant to re-engage after release.

Suggested commands:

```bash
# Same problems and planning seed
bash diffuser/ogb_task/ogb_maze_v1/plan_ogb_short_kick_sml.sh 0 5 42 A0 1.5 10
bash diffuser/ogb_task/ogb_maze_v1/plan_ogb_short_kick_sml.sh 0 5 42 A2 1.5 10
bash diffuser/ogb_task/ogb_maze_v1/plan_ogb_short_kick_sml.sh 0 5 42 A3 1.5 10
bash diffuser/ogb_task/ogb_maze_v1/plan_ogb_short_kick_sml.sh 0 5 42 A3 2.5 10
```

### Phase 3: evaluate velocity-aware 19D planning

After the 19D checkpoint is usable:

1. verify planned ball `vx, vy` against finite differences of ball XY;
2. first test 19D diffusion with the existing 17D-goal inverse dynamics to
   isolate the effect of diffusion state representation;
3. then test the 19D-goal inverse dynamics so actions can depend on planned ball
   velocity;
4. condition or guide a positive ball velocity along the kick direction near
   release rather than relying only on a terminal position;
5. compare 17D and 19D on identical problems and seeds.

### Phase 4: carry-and-kick

Only after isolated `kick_srate` is consistently nonzero:

1. plan a carry segment to a release point;
2. switch to the validated short-release primitive;
3. prevent replanning from re-entering carry mode after release;
4. evaluate carry success and kick success separately.

## Immediate next implementation

The next highest-value code change is a dedicated short-kick execution mode:

- short horizon;
- no replanning or at most one replan before contact;
- terminate after a fixed post-contact observation window;
- correct non-padded planned metrics;
- identical-seed A0/A2/A3 comparison.

This should be completed before increasing guidance strength further. The
latest A3 result already shows that stronger geometric plan constraints alone
do not solve inverse-dynamics execution.
