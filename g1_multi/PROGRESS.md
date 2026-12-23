# g1_multi progress

### 2026-12-11 — setup, done in parallel with the g1_4d_mlp session, without touching it
- New folder; only imports from `g1_4d_mlp` (no file there edited, no cluster job used: the other session had
  5 running + 7 queued jobs). Local planner server on the login node GPU, port 5601.
- Design: one shared MuJoCo world (MjSpec: kick scene + `g1_29dof.xml` attached per extra robot, prefix
  `r1_`, ...); per robot an unchanged `OmniContactRunner` whose private scene is refreshed from the world every
  tick in a local frame anchored on the robot's pelvis at every new task (so every planner request looks like
  the training problems: robot at the origin facing +x).

### Bugs found and fixed while building
1. World timestep: the world used 0.002 s while the runner uses 0.005 s with control every 4 steps (50 Hz);
   control ran at 125 Hz and robot1 fell. Now the world takes `runner.simulation_dt`.
2. One-step pose lag: after `mj_step` MuJoCo's body poses (read by the policy) belong to the state before the
   step. The agent first recomputed fresh poses, so CF-Track saw slightly different inputs. Now it reproduces
   the lag (`RobotAgent.pull`).

### Test: is a robot in the world the same as the original single-robot run? (`tests/test_equivalence.py`)
| case | result |
|---|---|
| no frame shift, 600 ticks (12 s), CFgen kick | pelvis and ball difference **0.00e+00** (bit-exact) |
| shift (3, -1, 0) / (3, -1, 0.7 rad) | diverges after 15–33 ticks; ball moved 0.22 / 0.01 m vs 0.31 m |
| chaos baseline: original run with pelvis x + 1e-9 m | diverges after 57 ticks; ball moved 0.75 m vs 0.31 m |
The kick is chaotic (1e-9 m changes the outcome), so a shifted run can never match tick for tick; the shifted
outcomes are within that spread. The exact unshifted match shows the copy/sync code is correct.

### First games, 4D diffusion (epoch 160k, old data) + `mlp_kmt_aug8`, contact mode plan, 120 s sim
All kicks from the learned planner, 0 CFgen fallbacks, ~0.7 s per plan.
| game | result | video |
|---|---|---|
| duel 1v1 (turn-based) | 9 kicks, alternating; best ball speed 1.68 m/s (1 strict kick ≥ 1.5 m/s), 4 kicks never touched the ball; no goal; nobody fell | `runs/duel_4d_mlp.mp4` |
| pass, 2 robots | 7 kicks, 1 strict (2.12 m/s, 2.2 m), 0/5 good passes; both robots fell (walked into each other) | `runs/pass_4d_mlp.mp4` |
| pass, 3 robots | 7 kicks, best 0.95 m/s; 2 robots fell | `runs/pass3_4d_mlp.mp4` |
Earlier versions of the rules: "nearest robot kicks" made one robot keep the ball forever in both games (it
ends every kick next to the ball) -> pass: the receiver plays next; duel: the other team plays next.
Pass score was first counted when the ball merely lay near the receiver -> now it must travel >= 0.5 m
toward the receiver and stop within 1 m.

### Simple trial: robot0 passes, robot1 takes the ball and shoots (`--game pass_shoot`, `g1multi/trials.py`)
Kept apart from the games (user request): a first version edited the shared game code (goal check, tick),
which would have changed duel/pass; that was reverted and the trial moved to its own class
`PassShootTrial(SuperPlanner)` that only overrides decide / goal check / restart. Checks after the move:
equivalence test still 0.00e+00; duel and pass run (CFgen, 20 s, no errors); goal rule unit check (ball in the
mouth -> goal, beside the post / in front of the line -> no, behind the field -> out; goal counted once).
Layout: robot0 (0, 0) facing +x, ball (1.5, 0), robot1 (3.0, 1.4) facing the ball, goal at (5.5, 0).
3 trials, 4D diffusion + mlp_kmt_aug8, all kicks planned (0 fallbacks):
| seed | pass (ball moved) | robot1 shots (ball moved) | result | video |
|---|---|---|---|---|
| 0 | 0.15 m | 0.39 / 0 / 0.50 m (best 1.25 m/s) | no goal | `runs/pass_shoot_s0.mp4` |
| 1 | 0.31 m | 0.82 / 0.02 / 0 m (best 1.46 m/s) | no goal | `runs/pass_shoot_s1.mp4` |
| 2 | 0 m (missed) | 0.31 / 0 / 0 m | no goal | `runs/pass_shoot_s2.mp4` |
The hand-over works every time (robot0 walks away, robot1 walks to the ball and kicks toward the goal), but
the kicks are too weak to reach a goal 3+ m away: half the kicks never touch the ball (the robot ends ~0.2 m
from it) and the rest move it 0.15-0.82 m. That is the kick skill (4D planner + MLP), not the hand-over.

### Next
- Keep non-kicking robots out of the kicker's approach (clear zone around the ball / the kick line) — the
  falls in the pass games.
- Swap `walk_to` to the learned multi-skill planner when the other session has it; receive/trap skill would
  remove the wait-for-the-ball-to-stop rule.

## 2026-12-13: relay proof of concept (robot 1 passes, robot 2 scores)

### Model used
The peer session's multi-stage planner (14-dim v4, 80k steps, file label `state_40000.pt`, MLP `mlp6d_taps_aug8`), served by
its unmodified `g1_4d/ms_server.py` on my own port 5603. One server for both robots. Per touch it returns a plan up to the
next contact, and the diffusion itself decides dribble or kick. Told switching distance 2 m: at 2 m good kicks pass ~0.3 m
from the target, at 3-4 m 0.85-2 m (goal half-width 0.45 m).

### New files (the games and `pass_shoot` are untouched)
- `g1multi/multistage.py` `MultiStageAgent(RobotAgent)`: touch after touch, stand after a kick, calm waiting.
- `g1multi/relay.py`: the trial, its turn rule, a batch runner and the scoring (strict kick rule of `kick_outcome.py`).
- `g1multi/render_relay.py`: video of a saved run (replays poses, simulates nothing).

### Turn rule
Robot 1 plans until it kicked and the ball will stop within 1.3 m of the pass target or 1.8 m of robot 2; then robot 2 plans
at once with the predicted resting place while the pass still rolls. Robot 1 steps into a stand (scripted, CFgen).

### Problem: the waiting robot staggers
CF-Track sees the ball, so a robot that only stands reacts to the ball the other robot moves (lean 18-37 deg, up to 0.44 m of
drift; one fall while standing). Long standing was never trained (user, and our walking data: 0.5-2.5 s stands). Fix: the
tracker of a WAITING robot is shown a still ball at (3, -1.3) m in its own frame; planner and physics keep the real ball.
25 s idle test: lean median 11 -> 2 deg, max 24 -> 4 deg, shuffling 2.27 -> 0.04 m. Equivalence test still 0.00e+00.

### Bugs on the way
- `log()` got `t` twice at the hand-over (11 of 12 runs crashed) -> key renamed to `time`.
- A whole batch failed with connection errors: stopping an earlier batch cut a client off during its handshake, and
  `ms_server.py` exits on that `EOFError`. Restart the server after stopping a batch by hand.
- Loading the model rewrites `model_config.txt` in the peer's run folder (path stored in its config); same content (`cmp`).

### Results, 24 runs (`runs/relay_b`, seeds 0-23, thr 2 m, at most 8 touches per robot, calm waiting)
| what | runs |
|---|---|
| pass reached robot 2 | 20 / 24 |
| goal by robot 2 | **15 / 24** (2 of them: robot 2 fell within 1.5 s after the goal, seeds 4, 15) |
| goal's last touch is a strict kick (>= 1.5 m/s, gain >= 1 m/s; measured on the 25 fps recording) | 13 of 15 |
| goal shot from >= 0.6 m of the goal centre (the others are near tap-ins) | 7 of 15 |
| ended by a fall | 3 (robot 1: seeds 5, 7; robot 2: seed 14) |
| ended because the planner refused 3 plans in a row (robot 1) | 3 (seeds 18, 22, 23) |
| robot 2 used its 8 touches / time up | 2 (seeds 1, 8) / 1 (seed 19) |
| robots touched each other | 3 (seed 9: 0.04 s, 16: 1.1 s, 19: 6.1 s) |

Same seeds 0-11 with the old waiting: 9/12 goals, 11/12 passes, 1 fall; now 8/12, 11/12, 3 falls. So the calm waiting does not
raise the goal rate. It does what it was made for: robot 2's lean while it waits is 2.3-5.9 deg (95th percentile), before 18-37
deg (maximum, a different measure). Robot 1 after its pass still leans 4.5-15.6 deg, and it fell there once (seed 5).

Version: the batch ran 22:45-22:53 with `ms_server.py` as it was before the peer session's edit at 22:55 the same evening; a
rerun uses their newer file and may give different numbers. The 3 refusals all say "no candidate touches the ball".

### Video: `runs/videos/relay_pass_goal.mp4` (24.4 s, real time, seed 13; chosen out of the 24)
Robot 1 dribbles (4.8 s) and passes (8.2 s, 2.0 m/s, the ball rolls ~1.6 m and stops 0.65 m from the pass target); robot 2
dribbles (14.8 s) and scores with a strict kick (21.3 s, 2.2 m/s, 1.7 m from the goal centre). No falls, robots never closer
than 1.35 m. Seed 16 (one dribble + one kick each) looked best in the table but was rejected: the robots touch for > 1 s.

`summary.json` calls seed 13's last kick a "miss": the field scores the LAST kick plan, and one more plan was issued 0.08 s
before the ball crossed the line. For goals use the last touch before the goal, as in the table above.

### Next
- Keep the waiting robot out of the other one's way (robot 1 stands where it passed; seeds 16, 19).
- Train long stands / "stand while the ball moves" so the still-ball input and the scripted stand can go.
- Refused plans: let the robot re-plan from a small step instead of giving up after 3.

## 2026-12-23: plan for an optional tree planner (nothing built yet)
- Plan: [TREE_PLANNER_PLAN.md](TREE_PLANNER_PLAN.md), from `../Ball_Centric_Multi_Agent_Planning.md` (option E: ball-centric,
  event-driven tree, beam search, reactive goalkeeper).
- Optional: new files only in `g1multi/tree/`, switch `--planner rule|tree` (default `rule` = today's relay). Games, `relay.py`,
  `run_game.py` and `g1_4d_mlp` stay unedited; the equivalence test must stay 0.00e+00.
- The tree picks who plays, the target and the switching distance thr. The multi-stage diffusion + MLP still plans every step
  and still decides dribble or kick.
- Skill audit: Shoot and Pass (as a kick to a spot) exist. Relocate only partly (the diffusion may kick early). No receive,
  intercept or goalkeeper yet.
- Open decisions for the user: kinematic keeper first or a G1 keeper; 1 attacker first or straight to 2.
- First the plan was written to `~/g1_diffusion/work/` because the project folder was full (200G/200G); copied here once space
  was freed.

## 2026-12-23 (later): three-player trial with the tree planner, built and run
User's choice: build the full three-player version at once (2 attackers + a keeper; simple box keeper first, G1 keeper as
an option), instead of measurements -> one attacker -> two attackers. Plan file updated (TREE_PLANNER_PLAN.md, top).

### What was built (`g1multi/tree/`, README "Three players")
- `fit_outcomes.py`: 2,515 planner calls of the relay's model in 960 stored runs (`g1_4d_mlp/runs/ms_eval/h14v4_80k*`,
  seeds 77-86, default server) -> `runs/tree/outcomes.json`. Read only.
- `actions.py` macro-actions -> one planner call each (`touch(goal, thr)`): shoot (5 aims x thr 2/3/4), dribble (5
  directions), pass (3 spots). `model.py`: 32 particles, every call resampled from the measured ones. `keeper.py`: one
  keeper rule for simulator and model. `search.py`: beam search (depth 3, beam 8). `trial.py`, `run.py`, `render.py`.
- Outside `tree/`: `MultiWorld(spec_hook=None)` only (adds the keeper body). Equivalence test after it: 0.00e+00.
- `tests/test_tree_offline.py` passes: beam = exhaustive search (depth 2); keeper geometry with made-up exact kicks
  (through the keeper: saved, empty goal: goal, near post: goal); one decision 391 edges in ~150 ms.

### Measured planner calls (the model's data)
| | median [10%, 90%] |
|---|---|
| tap: ball moves along / sideways | 1.05 [0.02, 2.07] m / -0.22 [-0.77, 0.13] m (93% touch the ball) |
| kick: ball rolls along / sideways | 1.20 [0.41, 1.99] m / -0.18 [-0.60, 0.21] m; 71% strict kicks |
| duration of one call | ~10 s (tap) |
| falls | 95 of 960 episodes = 0.038 per call |
P(kick) by ball-target distance: below the told thr always kick, more than 1 m above it never; in between 43-49%. Both taps
and kicks drift right (-0.2 m, about -9 deg).

### Keeper choice (model, before any simulator run)
A keeper that also reacts to the shot (0.4-0.6 m/s) saves 95-99% of these slow kicks (about 1.5 m/s), so the tree had
nothing to choose between. Default now: radius 0.10 m, takes position at 0.6 m/s, does not move once the shot is on its
way. Then an empty goal gives 0.2-0.5 goals per shot from 1.1-1.4 m and the keeper 0.1-0.2, depending on the aim.

### Results, 24 seeds each (layout: attacker 1 (0, 0), ball (1.4, 0), attacker 2 (3.0, -1.6), goal at x = 5; seeds > 0 move
them a little), box keeper, server `ms_server.py` 14D v4 80k + mlp6d_taps_aug8 on 5603
| run | goals | saved | miss | a robot fell | calls / run |
|---|---|---|---|---|---|
| v1 tree (`runs/tree/tree_box`) | 2 (seeds 6, 13) | 18 | 3 | 1 | 3.8 |
| v1 rule (`runs/tree/rule_box`) | 1 (seed 11) | 9 | 12 | 2 | 3.9 |
| v2 tree (`runs/tree/tree_box_v2`) | 0 | 19 (14 stopped in the keeper's area) | 4 | 1 | 3.5 |
| v2 rule (`runs/tree/rule_box_v2`) | 0 | 15 (9 in the area) | 4 | 5 | 4.5 |
- v1 -> v2 change: in v1 the simulator ended at any ball-keeper contact, also a slow ball that rolled up to it, which the
  model counted as "still in play"; the tree then shot from far. v2 rule for both: a ball that stops in the keeper's area
  (0.8 m out, +-0.9 m) is saved. 2 vs 1 and 0 vs 0 goals: no difference between tree and rule can be claimed.
- The model is too optimistic: predicted P_goal at the last decision 0.48 (v1) / 0.24 (v2), measured 0.08 / 0.00.
  CORRECTED (same day): I first reported that kicks in the trial roll only 0.73-0.84 m; that read the ball at the next
  decision, often before it stopped. Measured with the predicted resting point instead, trial kicks roll 1.40 m [0.38,
  2.11] (131 kicks), single-robot evals 1.20 m. So short kicks are NOT the reason for the optimism; not found yet.
- The tree mostly shoots (55 of 84 calls in v2), rarely passes (5); the rule always passes first and falls more (5 vs 1).
- G1 keeper (one run, `runs/tree/smoke_g1`): works end to end, 6 calls, 2 passes, the G1 keeper saved the last shot.
- Videos: `runs/videos/tree3p_v1_seed13_goal.mp4` (tree, goal), `runs/videos/tree3p_v2_seed0.mp4` (two dribbles + a shot
  that stops in the keeper's area), `runs/videos/tree3p_g1keeper_seed0.mp4` (G1 keeper, x2 speed).

### Next
- Refit the model with the calls of these trial runs (plan step 6): they are from the real three-player situations.
- Condition the resampled calls on the robot-ball angle at the call (from behind / from the side).
- (A stronger kick is NOT wanted - user, 2026-12-23: chain short kicks instead, see the next entry.)

## 2026-12-23 (evening): chained kicks, bigger goal, the peer's 87% recipe -> v4
User: no stronger kick; chain short kicks like dribbling instead; videos of all runs; the goal net is tiny; do the robots
collide, is it physical; the kicks seen before were much better - ask the other session (a023eb04-...) which model is best.

### What the other session says (read from its transcript and the repo README in ~/g1_diffusion/G1_4d_mlp_repo, not asked)
- Best model = the one used here: 14D v4, file `state_40000.pt` = step 79,998 (~80k), + `mlp6d_taps_aug8`.
- Its 87% "ball at the goal" is NOT one kick: `server_ms2.py` + `sim_ms3.py` with kick told at 2 m (`--tell-thr 2`), plan
  again until the ball is at the goal (`--until-goal`), the goal shown at most 4 m ahead (`--carrot 4`), walk to a ball that
  rolled away. One kick alone from 1.5-2.5 m reaches the goal 19% of the time. Its "at the goal" = within 0.45 m of the goal
  point. `server_ms2.py` = `ms_server.py` with extras that are off by default, so the trial keeps `ms_server.py`.
- So the good kicks in the earlier videos are chains of touches; the trials here (v1, v2) told thr 3 and 4 m too.

### Changes for v4 (`g1multi/tree/`)
- New macro `kick-step(angle)`: one planner call toward a point 1.4 m ahead (thr 2 -> always a kick), at 0 / +-30 deg;
  the tree chains them (the user's "chain kicks like dribbling").
- Shots: told thr 2 only; aims at +-0.75, +-0.4, 0 of the half width; a goal farther than 4 m is shown 4 m ahead.
- Goal 1.8 m wide, 1.2 m high (`--goal-width`, `--goal-height`; the scene's goal was 0.9 x 0.75 m and stays in v1-v2).
- Keeper's area made smaller (0.4 m out, +-0.6 m) so a kick that stops 0.4-0.8 m out can be kicked again.
- New baseline `--planner chain`: pass, kick-steps straight at the goal until 1.6 m from the line, then a shot.
- `fit_outcomes.py` now also adds the 260 calls of the trial runs (v1, v2) to the model's data.
- Stopped and deleted: a v3 batch (thr 3/4 still allowed) started before the peer's recipe was known.
- CORRECTION found on the way: kicks in the trials roll 1.40 m (median, resting point at the next decision), not 0.8 m.

### Results v4, 24 seeds each, box keeper (`runs/tree/{tree,chain,rule}_box_v4`)
| planner | goals | saved | miss | a robot fell | calls / run | robots touched each other |
|---|---|---|---|---|---|---|
| tree | **8** (seeds 8, 11, 14, 16, 18, 21, 22, 23) | 13 | 3 | **0** | 3.9 | 0 runs |
| chain rule | 4 | 15 | 0 | 5 | 4.2 | 3 runs (20.1 s) |
| rule (pass, shots) | 3 | 11 | 4 | 6 | 4.8 | 6 runs (3.6 s), 1 fall |
- Same seeds: the tree scored in 5 runs where the rule did not and never the reverse (sign test p = 0.06); against the
  chain rule 7 vs 3 (p = 0.34). Unpaired, Fisher: 8 vs 3 p = 0.17. Suggestive, not proven with 24 seeds.
- The tree uses 36 kick-steps, 42 shots, 13 dribble taps, only 2 passes: it mostly lets the attacker who has the ball
  chain kicks; fewer passes = the robots never meet (0 contacts) and nobody fell.
- Its model still predicts too much: P_goal 0.59 at the first decision, 0.74 at the last, measured 0.33.

### Collisions (`python -m g1multi.tree.contacts <batch dirs>`, replay of the saved poses at 25 frames/s)
- Robot-robot: physical (40 of each G1's 75 geoms collide; both are simulated bodies). Seen in 0-6 of 24 runs per
  batch, 0.04-20 s; one fall after a contact (v2 tree seed 6) and one in v4 rule.
- Robot-box keeper: the box is a kinematic mocap body - it collides, but it moves along its rule and is never pushed back
  (infinite mass), so a robot that walks into it is pushed. 0-11 runs per batch; v1 tree seed 10: 2.2 s, then a fall.
- The goal frame does not collide with robots (only with the ball): goal geoms contype 2 / conaffinity 4.

### Videos (all runs)
`runs/videos/tree3p/<batch>/run_XXX.mp4` for v1, v2 and v4 (168 videos, 1 GB), list with results:
`runs/videos/tree3p/INDEX.md`; the tree's 8 v4 goals one after another: `runs/videos/tree3p/tree_box_v4_goals.mp4`
(231 s). Made with `runs/tree/render_all.sh <batch dirs>`.
