# g1_multi: two or more G1 robots, one ball, one super planner

The flag is `--n-robots` (default 1).

- **Flag off (`--n-robots 1`)**: nothing here runs. `run_game.py` hands its arguments after `--` to the original
  `g1_4d_mlp/OmniContact_sim2sim/deploy_omnicontact/run_skill_omnicontact.py`, so robot 0 is exactly the
  single-robot pipeline. Nothing in `g1_4d_mlp/` is edited: this folder only imports from it (`g1multi/paths.py`,
  override with `G1_BASE=...`).
- **Flag on (`--n-robots N`, N >= 2)**: N robots in one MuJoCo world. Every robot is the same `RobotAgent`
  class around its own unmodified `OmniContactRunner`, so each one has a planner client (4D diffusion + MLP
  server or 53D server), DFgen_direct, CF-Track and CFgen fallback. Robot k is `RobotSpec` 0 copied with a
  new name, prefix and home (`config.make_team`); there is no robot-1-specific code.
  A `SuperPlanner` decides who does what; the robots' own planners make the motion.

```
SuperPlanner (game rules: who kicks, where to, who guards/receives)
   │ kick(goal) / walk_to(pose)               world frame
   ▼
RobotAgent k  ── re-anchors a local frame on its own pelvis at each task
   │ copies robot k + ball  world → private scene (local frame) every 50 Hz tick
   ▼
OmniContactRunner (unchanged)  → PlannerClient → planner4d_server (4D diffusion + MLP) → DFgen_direct → CF-Track
   │ joint targets → its own _pd_control → torques
   ▼
MultiWorld: kick scene + N-1 more G1s attached with MjSpec (prefixes r1_, r2_, ...), 1 ball, 2 goals
```

**In the git repo `g1_diffuser_soccer`** (g1_multi/ next to g1_4d/, comp_diffuser_release/, OmniContact_sim2sim/ at the root):
set `export G1_BASE=<repo root>` before running, because `g1multi/paths.py` defaults to `/home/projects/crml-prj10844/g1_4d_mlp`.
`runs/models/o14d_v4_80k` is not in the repo (links into this project); point `ms_server.py --run-dir` at
`runs/diffusion14d_ms_v4/g1soccer-kick-v0/diffusion/g1Soc_o14d_DiTd768_PadBuf_ts512_fs4_h128_ovlp48_T512 --epoch 40000` instead.
Videos, run npz files and logs are not in the repo.

## Files

| path | what |
|---|---|
| `g1multi/paths.py` | where the single-robot code is (read-only import) |
| `g1multi/config.py` | `RobotSpec`, `make_team` (robot k = robot 0's spec with new name / prefix / home / team) |
| `g1multi/world.py` | `MultiWorld`: N robots + ball + goals built with MjSpec; who touched the ball |
| `g1multi/agent.py` | `RobotAgent`: one unchanged runner per robot, world↔local copies, `kick`, `walk_to`, `stand` |
| `g1multi/super_planner.py` | `SuperPlanner` + `GameCfg`: games `pass` and `duel`, approach rule, scoring |
| `g1multi/trials.py` | extra scripted trials, separate from the games: `PassShootTrial` (`--game pass_shoot`) |
| `g1multi/run_game.py` | CLI, video, summary json |
| `g1multi/multistage.py` | `MultiStageAgent(RobotAgent)`: plays touch after touch with the multi-stage planner; `wait()` for an idle robot |
| `g1multi/relay.py` | relay trial: robot 1 dribbles and passes, robot 2 dribbles and scores; batch runner and scoring |
| `g1multi/render_relay.py` | video of a saved relay run |
| `g1multi/tree/` | three-player trial (2 attackers + keeper) with the optional tree planner: see "Three players" below |
| `tests/test_equivalence.py` | a robot in the world vs the original single-robot run |
| `tests/test_tree_offline.py` | tree planner without MuJoCo: beam = exhaustive search, keeper geometry, speed |
| `runs/` | videos, logs, json summaries |

## Run

```bash
source /home/projects/crml-prj10844/miniforge3/etc/profile.d/conda.sh
cd /home/projects/crml-prj10844/g1_multi
# planner server (compdfu_ogb_release env, GPU), shared by all robots
(cd ../g1_4d_mlp && conda activate compdfu_ogb_release && python g1_4d/planner4d_server.py \
   --run-dir runs/diffusion4d/g1soccer-kick-v0/diffusion/g1Soc_o4d_DiTd768_PadBuf_ts512_fs4_h128_ovlp48_T512 \
   --mlp runs/mlp_kmt_aug8/mlp.npz --contact-mode plan --port 5601)
conda activate omnicontact
python -m g1multi.run_game --n-robots 2 --game duel --reference-source Diffusion --planner-addr 127.0.0.1:5601 \
    --seconds 120 --video runs/duel.mp4 --out runs/duel.json
python -m g1multi.run_game --n-robots 2 --game pass  ...           # cooperative passing
python -m g1multi.run_game --n-robots 3 --game pass  ...           # N robots
python -m g1multi.run_game --game pass_shoot ...                    # trial: robot0 passes, robot1 shoots
python -m g1multi.run_game --n-robots 2 --reference-source CFgen   # scripted kicks, no server
python -m g1multi.run_game -- --reference-source CFgen --task kickball --headless   # flag off = original runner
python tests/test_equivalence.py --shift 0 0 0                     # must print diff 0.00e+00
```
`--planner-addrs A B` gives each robot its own planner server (e.g. a different checkpoint per robot).

## Relay trial (robot 1 passes, robot 2 scores)
```bash
# multi-stage planner server (compdfu_ogb_release env, GPU); wait for "ready on 5603"
(cd ../g1_4d_mlp && conda activate compdfu_ogb_release && PYTHONDONTWRITEBYTECODE=1 python -u g1_4d/ms_server.py \
   --run-dir ../g1_multi/runs/models/o14d_v4_80k --epoch 40000 --mlp runs/mlp6d_taps_aug8/mlp.npz --port 5603)
conda activate omnicontact; export MUJOCO_GL=egl
python -m g1multi.relay --port 5603 --n 24 --workers 8 --out runs/relay_b
python -m g1multi.render_relay runs/relay_b/run_013.npz --out runs/videos/relay_pass_goal.mp4
```
Result: 15/24 goals, 20/24 passes (PROGRESS.md, 2026-12-13). Every touch is planned by the diffusion + MLP, which also decides
dribble or kick. Scripted: whose turn it is, the step into a stand after the pass, and the waiting stand; a waiting robot's
tracker is shown a still ball, because long stands were never trained. Stopping a batch by hand can kill the server.

## Three players: 2 attackers vs a goalkeeper, tree planner (optional)
Plan and design: [TREE_PLANNER_PLAN.md](TREE_PLANNER_PLAN.md), from `../Ball_Centric_Multi_Agent_Planning.md` (option E).
```bash
# same ms_server.py on 5603 as the relay
python -m g1multi.tree.fit_outcomes                  # once: measured planner calls -> runs/tree/outcomes.json
python tests/test_tree_offline.py
python -m g1multi.tree.run --planner tree --keeper box --n 24 --workers 6 --out runs/tree/tree_box_v2
python -m g1multi.tree.run --planner rule --keeper box --n 24 --workers 6 --out runs/tree/rule_box_v4   # pass, shots
python -m g1multi.tree.run --planner chain --keeper box --n 24 --workers 6 --out runs/tree/chain_box_v4 # pass, kick-steps, shot
python -m g1multi.tree.render runs/tree/tree_box_v4/run_008.npz     # one video
runs/tree/render_all.sh runs/tree/tree_box_v4                        # a video of every run -> runs/videos/tree3p/
python -m g1multi.tree.contacts runs/tree/tree_box_v4               # did the robots touch each other / the keeper?
```
Latest result (v4, 24 seeds, goal 1.8 m): tree 8 goals, chain rule 4, rule 3; the tree had 0 falls. Videos and their
list: `runs/videos/tree3p/INDEX.md`.
- `--planner tree`: at each decision a beam search (depth 3, beam 8, 32 particles, ~150 ms) over macro-actions of the
  attacker who plays the ball: shoot (5 aims, told thr 2), kick-step (a short kick 1.4 m ahead, 3 directions: chained
  kicks), dribble (5 directions), pass (3 spots). Only the first planner
  call is sent; the learned diffusion + MLP plans the motion and decides tap or kick; then the tree decides again.
  `--planner rule`: attacker 1 passes in front of attacker 2, who shoots at the middle (like the relay).
- The tree's model resamples 2,515 measured planner calls of the same model (`fit_outcomes.py`); the keeper rule is
  the same function in the simulator and in the model (`keeper.py`).
- `--keeper box` (default): a kinematic capsule (cannot fall); it takes position and does not react to the shot (a
  reacting one saves 95-99% of the slow learned kicks). `--keeper g1`: a third G1 with scripted side steps. `none`.
- Goal: 1.8 x 1.2 m by default (`--goal-width/--goal-height`; the scene's own goal, 0.9 x 0.75 m, in runs v1-v2).
- Files: `tree/fit_outcomes.py` (measurements), `contacts.py` (who touched whom), `actions.py` (macro-actions -> planner calls), `model.py` (particles),
  `keeper.py`, `search.py` (beam), `trial.py` (TreeTrial), `run.py` (batch), `render.py` (video).
- The only change outside `g1multi/tree/`: `MultiWorld(spec_hook=None)` to add the keeper body; equivalence test still
  0.00e+00.

## Who decides, and how the robots stay in sync
- One central `SuperPlanner`; the robots never decide anything and do not know about each other.
- One loop, lockstep at 50 Hz: every robot's CF-Track step (fixed order) -> `SuperPlanner.tick` -> one physics
  step for all robots and the ball. No messages, threads or locks between robots; a planner call blocks
  inside the tick (simulated time waits for it).
- Roles change only at a decision point: the current kicker's reference has ended (`RobotAgent.busy()` is
  False, or its approach walk is done) AND the ball has stopped (< 0.05 m/s for 0.4 s, or 12 s passed).
  Then `decide()` picks the next kicker (duel: the other team; pass: the last receiver; pass_shoot: its
  phase) and sends `kick(goal)` to it and `walk_to(...)` to the others.

## Limits (now)
- The kick skill starts from a still ball (no receive/trap yet), so play is turn-based: decisions wait for the
  ball to stop. The duel is turn-based too (no tackle / contest skill).
- Positioning walks (approach to a kick stance, guard, face the ball, go home) use CFgen walking blocks
  (same builder as `g1_4d/gen_walk.py`). Kicks use the robot's reference source (Diffusion = learned).
  When the multi-skill planner of the other session exists, `RobotAgent.walk_to` is the one place to swap.
- Kick strength = whatever the 4D planner + MLP gives (PROGRESS.md in g1_4d_mlp: 3/128 strict kicks).
- Robots collide physically; the super planner does not yet keep the non-kicking robots out of the
  kicker's path (pass game: falls seen when the kicker walked into the receiver).

Progress: [PROGRESS.md](PROGRESS.md). Planned next (optional tree planner): [TREE_PLANNER_PLAN.md](TREE_PLANNER_PLAN.md).
