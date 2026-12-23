# Plan: optional ball-centric tree planner (g1_multi)

Status: built 2026-12-23 as a full three-player trial (user's choice: skip the one-attacker stage). Code: `g1multi/tree/`;
results: PROGRESS.md 2026-12-23. Changes from the plan below, found while building:
- thr choices are {2, 3, 4} m (the values the model was trained with), not {1.5, 2, 2.5}.
- Shot aims: 5 points (-0.4, -0.2, 0, +0.2, +0.4 m); with only +-0.25 the keeper covered every aim.
- Keeper: radius 0.10 m, takes position at 0.6 m/s but does not react once the shot is on its way (a reacting keeper
  saves 95-99% of the measured kicks in the model). A ball that stops in the keeper's area (0.8 m out, +-0.9 m) is
  saved, in the simulator and in the model.
- The "relocate" edge is a single dribble call toward one of 5 directions.
- Later the same day (user): no stronger kick; chained short kicks instead -> `kick-step` edge; shots told thr 2 only (the
  peer's 87% recipe); goal 1.8 x 1.2 m. v4: tree 8/24 goals, chain rule 4/24, rule 3/24 (PROGRESS.md).

Design source: `../Ball_Centric_Multi_Agent_Planning.md`
(option E: ball-centric, event-driven tree, beam search, reactive goalkeeper).

## 0. What "optional" means here

- New files only, under `g1multi/tree/`, plus one new CLI `python -m g1multi.tree.run --planner tree|rule ...`.
- With `--planner rule` (the default) the trial behaves exactly as `g1multi/relay.py` does now (same turn rule, same
  seeds). With `--planner tree` the tree picks the next macro-action. The games (`duel`, `pass`, `pass_shoot`), `relay.py`
  and `run_game.py` are not edited.
- Nothing in `g1_4d_mlp` is edited. Only imports from it, as in the rest of g1_multi.
- `tests/test_equivalence.py` must still print `0.00e+00`.
- Division of work (the project's main rule): the tree decides **what** (who plays, toward which target, with which
  switching distance). The multi-stage diffusion + MLP (`ms_server.py`) still plans **every step of the motion**, and it
  still decides dribble or kick for each touch. CF-Track tracks the plan. The tree never produces motion.

## 1. What the tree can call: an audit of the skills we have

| doc primitive | exists now? | how it would be executed |
|---|---|---|
| Kick / shoot (direction, distance) | yes | `MultiStageAgent.touch(target, thr)`, repeated until the diffusion kicks. `thr` = ball-target distance at which it switches to the kick (data: thr 2 m -> about 0.3 m from the target; 3-4 m -> 0.85-2 m) |
| Relocate (dribble to X) | partly | `touch(goal', thr)` with goal' past X, and the tree stops after the tap that brings the ball near X. **The diffusion may kick early**: the tree can only bias the decision, not force it |
| Pass (receiver, spot, time) | yes, as a kick | a kick to a spot in front of the receiver. The hand-over rule from `relay._pass_arriving` (rest_point near the receiver) |
| Receive / trap | **no** | the receiver waits until `rest_point` says where the ball stops, then plays from there (same as the relay) |
| Intercept / tackle | **no** | not in the action set |
| Move (support) | scripted only | `walk_to` = CFgen walk blocks. Off by default (support robot waits, `MultiStageAgent.wait`). Option for later, flagged as scripted |
| Wait | yes | `wait()` with the still-ball trick for the tracker |
| Goalkeeper | **no** | new: see section 4 |

The action set therefore has three edge types: **Shoot**, **Relocate** and **Pass**. Each edge is a macro-action that
runs until the next event: the ball stops, a goal, a save, out of the field, or a hand-over.

## 2. Tree state (abstract, world frame)

`TreeState(t, ball_xy, ball_v, attackers[(xy, yaw, fell)], keeper_xy, active, mode)`
- `active`: index of the attacker who plays next, or `None` = free ball (nearest attacker takes it).
- `mode`: `control` | `rolling` (pass on its way, the receiver is known) | `terminal(goal|save|miss|out|fail)`.
- `from_world(world, agents, keeper)` reads it at each decision point. The search only works on copies.

## 3. Edges and the fast transition model (no diffusion, no MuJoCo inside the search)

Candidates per node (goal-directed, about 15-20):
- **Shoot(aim, thr)**: aim at 3 points inside the posts (y = -0.3, 0, +0.3 m in the goal frame, 0.3 m behind the
  line, as the relay does) x thr in {1.5, 2.0, 2.5} m (only values we have data for; see step 1).
- **Relocate(X)**: X = ball + r(cos phi, sin phi), r in {0.6, 1.0} m, phi = ball->goal direction +- {0, 35, 70} deg,
  inside the field and not into the keeper's box.
- **Pass(receiver, spot)** (2 attackers): spot = 0.7 m in front of the receiver, and two spots 0.5 m left/right of it
  toward the goal. Kick distance must be in [1.5, 3.5] m (kick planner range).

`model.predict(state, action, rng, M)` returns M sampled successors (vectorised numpy, M = 32):
- **Ball**: the end point = the intended point + an error drawn from fitted distributions (along / lateral error as a
  function of the kick distance; tap step length and direction for dribble taps). P(no touch / weak kick) and
  P(planner refused) come from the same fit. A rolling ball stops after v^2 / (2 * 1.0 m/s^2) (`gen_dribble.BALL_DECEL`,
  the same law as `rest_point`).
- **Time**: walk to the ball (distance / fitted walk speed) + n_taps * tap duration + kick duration (fitted).
- **Keeper**: advanced over the same interval by the **same** keeper policy function as in the sim (section 4), with
  its speed limit. Save = the keeper's reach disc covers the ball's path at the moment the ball passes.
- **Receiver**: a pass succeeds if the ball stops within 1.8 m of the receiver (the relay's hand-over rule). Otherwise
  the ball is free and the nearer attacker is active, paying the walk time.
- **Falls**: P(fall per touch) from the data, counted as a failure outcome.

## 4. Goalkeeper (new, `g1multi/tree/keeper.py`)

Recommendation, in two stages:
1. **Kinematic keeper** (first): a mocap capsule (radius 0.25 m, height 1.2 m) added with MjSpec in a subclass of
   `MultiWorld` that only the tree trial uses. Policy: stand on the goal line and move toward where the line from the
   ball to the goal centre crosses it, at most 0.8 m/s, clamped between the posts. It is deterministic, cannot fall, and
   the search uses exactly the same function. It is enough to test whether the tree picks the open side.
2. **G1 keeper** (later): a third robot that follows the same policy with `walk_to` side steps (scripted CFgen, as an
   opponent, so this is not attacker planning). Much slower to react, and it can fall. Its reach would have to be
   measured before the model can use it.

Off by default (`--keeper none|box|g1`), so the no-keeper runs can be compared with `runs/relay_b`.

## 5. Search (`g1multi/tree/search.py`)

Beam search as in the doc's pseudocode, with these choices:
- Depth: 3 with one attacker (e.g. relocate, relocate, shoot). 4 with two (relocate, pass, relocate, shoot).
  Beam width 8. Budget: 2000 edge evaluations or 100 ms of wall time.
- Each edge is evaluated with M samples. A node keeps the samples that are still in play; terminal samples are counted.
  So P_goal of a plan is a Monte Carlo estimate under **our** model. It is called "predicted", never "probability of a
  goal", until step 6 calibrates it.
- Score: J = P_goal - 0.5 P_save - 0.3 P_fail - 0.02 T. Partial plans get a heuristic: open goal angle seen from the
  ball (keeper excluded), distance to the goal in the kick range, and a clear pass lane.
- Complete plans are kept apart from partial ones; the best complete plan wins. If there is none, the best partial plan
  is used.
- Logged per decision: nodes expanded, ms, the top 3 plans with their scores (json, to show and debug).

## 6. Execution and replanning (`g1multi/tree/trial.py`, `TreeTrial`, built like `RelayTrial`)

- Receding horizon. At each decision point (the active robot `finished()` its touch, a hand-over, or the ball stopped),
  read `TreeState`, search, and execute **only the first edge**:
  - Shoot(aim, thr) -> `touch(aim, thr)`, and on the next decision the tree may keep it or switch.
  - Relocate(X) -> `touch(X + 1.5 m * dir, thr = 1.0)` and stop once the predicted rest point is within 0.4 m of X.
    If the diffusion kicks instead, just replan from the new state.
  - Pass -> `touch(spot, thr = distance)`; the receiver `wait()`s. Hand-over as in the relay.
- Replanning after every touch also covers a keeper that moved and a tap that went wrong.
- Safety rules kept from the relay: 3 refused plans in a row -> fail; at most 8 touches per robot; fall -> end.
- Saved per run: the same npz as the relay (so `render_relay.py` works), plus the tree log. The video shows a
  top-view overlay of the chosen plan (drawn on the frames, nothing in the physics).

## 7. Files

| path | what |
|---|---|
| `g1multi/tree/state.py` | `TreeState`, `from_world` |
| `g1multi/tree/actions.py` | candidate generators (Shoot, Relocate, Pass) |
| `g1multi/tree/fit_outcomes.py` | builds `runs/tree/outcomes.json` from the data (step 1) |
| `g1multi/tree/model.py` | sampled transition model |
| `g1multi/tree/keeper.py` | keeper policy + `KeeperWorld(MultiWorld)` |
| `g1multi/tree/search.py` | beam search, budget, plan log |
| `g1multi/tree/trial.py` | `TreeTrial`: decisions -> `MultiStageAgent.touch` |
| `g1multi/tree/run.py` | batch CLI: `--planner tree|rule --keeper none|box|g1 --n-attackers 1|2` |
| `tests/test_tree_offline.py` | no sim: search vs exhaustive BFS on a tiny tree, keeper-side choice, budget |

## 8. Steps, each with a check before the next

1. **Audit + outcome fit** (no sim). Sources: `runs/relay_b/*.npz` (24 runs, every touch with ball before/after, act,
   outcome), the peer's generated shards `~/g1_diffusion/data/gen/gen_*.npz` (ep_switch_thr, ep_switch_dist, outcome,
   taps), and labelled kicks via `kick_outcome.py` (strict rule: >= 1.5 m/s, gain >= 1 m/s). Fit: tap step length and
   angle error, kick end-point error vs distance, P(strict kick), P(refused), P(fall), durations, walk speed, and the thr
   values that were trained. Check: a table in PROGRESS.md. If relocation taps are too scattered to aim, drop Relocate
   to "shoot with a larger thr" and say so.
2. **Offline tree**: state, actions, model, keeper policy, search + `test_tree_offline.py`. Checks: beam = BFS on a
   depth-2 tree with beam width >= the branching; with the keeper on one side the best shot goes to the other side;
   one decision < 100 ms.
3. **Keeper in the sim**: `KeeperWorld`. Checks: equivalence test still 0.00e+00; the keeper blocks a centre shot.
4. **1 attacker vs keeper**: `TreeTrial` on 24 seeds. Compare: direct shot (tree depth 1, centre aim only) vs the tree.
   Same seeds, server, checkpoint.
5. **2 attackers**: add Pass. Compare `--planner rule` (the relay, should reproduce about 15/24 goals without a
   keeper) vs `--planner tree`, without and with the keeper.
6. **Calibration**: predicted P_goal vs measured goal rate (binned), predicted vs measured ball end points. Refit the
   model with the new runs and repeat 4-5 once.
7. Later, only if the results ask for it: a few support moves for robot 2, the G1 keeper, MCTS instead of the beam.

Every step gets a PROGRESS.md entry and README rows for new files when it is done.

## 9. How it is judged

Per configuration, seeds 0-23: goal rate; goals with a strict last kick (not "touched"); pass completion; saves; falls;
refused plans; touches per goal; planning ms and nodes per decision; predicted vs measured P_goal. Batches use the local
`ms_server.py` (port 5603) with 8 workers, not cluster slots. The server version is recorded, because the peer session
edits `ms_server.py`.

## 10. Risks and open questions

- **The diffusion decides dribble vs kick.** The tree's Relocate and thr choices are requests, not commands. If the
  diffusion often ignores them, the tree's predictions will be off. Step 1 measures how often that happens.
- **Kick accuracy** at 3-4 m (0.85-2 m error vs 0.45 m goal half-width) may leave the tree only one good option: get
  close and shoot. That is still a valid result, but it would show that the extra branches do not help.
- **No receive skill**: passes are "kick to a spot, wait for the ball to stop". Timing coordination in the doc's
  sense (arrival time) is not possible yet.
- **Keeper realism**: a kinematic keeper is a test opponent, not a robot. Results against it must be labelled that way.
- Decision for the user: kinematic keeper first (recommended) or a G1 keeper from the start; 1 attacker first
  (recommended, as in the doc's phase 2) or go straight to 2.
