"""Multi-robot soccer in MuJoCo. The flag is --n-robots.

  --n-robots 1 (default, flag off): nothing of g1_multi is used. The arguments after `--` go to the
      original single-robot runner (g1_4d_mlp/OmniContact_sim2sim/deploy_omnicontact/run_skill_omnicontact.py)
      unchanged, so robot 0 behaves exactly as before.
  --n-robots N >= 2: N robots, each a copy of robot 0's stack (same reference source, planner server, MLP,
      CF-Track), in one shared world, run by the SuperPlanner (super_planner.py).

    conda activate omnicontact
    cd /home/projects/crml-prj10844/g1_multi
    # flag off: the original single-robot run
    python -m g1multi.run_game -- --reference-source CFgen --task kickball --headless --stop-when-done
    # 2 robots, 1v1, scripted kicks
    python -m g1multi.run_game --n-robots 2 --game duel --seconds 60 --video runs/duel_cfgen.mp4
    # 2 robots, kicks planned by the 4D diffusion + MLP server (start planner4d_server.py first)
    python -m g1multi.run_game --n-robots 2 --game pass --reference-source Diffusion \
        --planner-addr 127.0.0.1:5555 --video runs/pass_4d.mp4
"""
from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
import time

import numpy as np


def run_single_robot(passthrough):
    """Flag off: exec the original single-robot runner with its own arguments, untouched."""
    from g1multi import paths
    paths.setup()
    sys.argv = [paths.ORIGINAL_RUNNER] + list(passthrough)
    os.chdir(paths.OC)
    runpy.run_path(paths.ORIGINAL_RUNNER, run_name="__main__")


class Video:
    def __init__(self, world, path, centre, w=960, h=540, fps=25):
        import imageio
        import mujoco
        self.mj, self.world = mujoco, world
        world.m.vis.global_.offwidth = max(int(world.m.vis.global_.offwidth), w)
        world.m.vis.global_.offheight = max(int(world.m.vis.global_.offheight), h)
        self.r = mujoco.Renderer(world.m, h, w)
        self.cam = mujoco.MjvCamera()
        self.cam.lookat[:] = [centre[0], centre[1], 0.4]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 9.0, 90.0, -35.0
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.out = imageio.get_writer(path, fps=fps, macro_block_size=8)
        self.path = path

    def frame(self):
        self.r.update_scene(self.world.d, self.cam)
        self.out.append_data(self.r.render())

    def close(self):
        self.out.close()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    passthrough = []
    if "--" in argv:
        i = argv.index("--")
        argv, passthrough = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-robots", type=int, default=1, help="1 = flag off (original single-robot runner)")
    ap.add_argument("--game", default="duel", choices=("duel", "pass", "pass_shoot"))
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--reference-source", default="CFgen", choices=("CFgen", "Diffusion"))
    ap.add_argument("--planner-addr", default="", help="planner server shared by all robots")
    ap.add_argument("--planner-addrs", nargs="*", default=None, help="one planner server per robot (optional)")
    ap.add_argument("--dfu-mode", default="direct")
    ap.add_argument("--spacing", type=float, default=4.0, help="distance between the two teams' homes (m)")
    ap.add_argument("--rolling-friction", type=float, default=0.0175)
    ap.add_argument("--max-shots", type=int, default=3, help="pass_shoot: shots robot1 may take")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video", default="")
    ap.add_argument("--out", default="", help="summary json")
    a = ap.parse_args(argv)

    if a.n_robots <= 1:
        return run_single_robot(passthrough)

    from g1multi.agent import RobotAgent
    from g1multi.config import RobotSpec, make_team
    from g1multi.super_planner import GameCfg, SuperPlanner
    from g1multi.world import MultiWorld

    np.random.seed(a.seed)
    base = RobotSpec(reference_source=a.reference_source, planner_addr=a.planner_addr, dfu_mode=a.dfu_mode)
    over = {k: dict(planner_addr=addr) for k, addr in enumerate(a.planner_addrs or [])}
    if a.game == "pass_shoot":
        # robot0 at the origin with the ball 1.5 m ahead; robot1 to the front-left, facing the ball;
        # goal ahead at x = 5.5. Both robots on team 0 (cooperative).
        a.n_robots = 2
        r1 = (3.0, 1.4)
        over.setdefault(1, {}).update(home_xy=r1, home_yaw=float(np.arctan2(0.0 - r1[1], 1.5 - r1[0])), team=0)
        specs = make_team(base, 2, overrides=over)
        ball0 = np.array([1.5, 0.0])
        centre = np.array([2.5, 0.5])
        cfg = GameCfg(game=a.game, field_half_len=3.6, field_half_wid=2.6)
        goals = [(5.5, 0.0, 0.0)]
    else:
        specs = make_team(base, a.n_robots, spacing=a.spacing, overrides=over)
        centre = np.array([a.spacing / 2.0, 0.0])
        ball0 = centre
        cfg = GameCfg(game=a.game, field_half_len=a.spacing / 2.0 + 1.5)
        goals = [(centre[0] + cfg.field_half_len, 0.0, 0.0), (centre[0] - cfg.field_half_len, 0.0, np.pi)] \
            if a.game == "duel" else [(0.0, 0.0, 0.0)]
    world = MultiWorld(specs, rolling_friction=a.rolling_friction, goals=goals)
    if a.game not in ("duel", "pass_shoot"):   # no goal in the pass game: hide the scene's goal
        world.d.mocap_pos[int(world.m.body_mocapid[world.m.body("plane_2_holder").id])] = [0, 0, -5]
    agents = [RobotAgent(s, world, seed=a.seed + 1000 * k, rolling_friction=a.rolling_friction)
              for k, s in enumerate(specs)]
    world.m.opt.timestep = float(agents[0].runner.simulation_dt)   # the single-robot runner's physics step
    for ag in agents:
        ag.place_home()
    world.place_ball(ball0)
    world.forward()
    for ag in agents:
        ag.start()
    if a.game == "pass_shoot":                 # separate trial class (trials.py); duel / pass unchanged
        from g1multi.trials import PassShootTrial
        sp = PassShootTrial(agents, world, cfg, centre, max_shots=a.max_shots)
    else:
        sp = SuperPlanner(agents, world, cfg, centre)
    video = Video(world, a.video, centre) if a.video else None
    decim = int(agents[0].runner.control_decimation)
    n_steps = int(a.seconds / world.m.opt.timestep)
    print(f"[run_game] {a.n_robots} robots, game {a.game}, source {a.reference_source}, "
          f"{a.seconds:.0f} s ({n_steps} physics steps, control every {decim})", flush=True)
    t0 = time.time()
    tick = 0
    for k in range(n_steps):
        if k % decim == 0:
            for ag in agents:
                ag.policy_tick()
            sp.tick(tick)
            if video is not None and tick % 2 == 0:
                video.frame()
            tick += 1
            if getattr(sp, "done", False) and world.ball_speed < 0.05:   # trials end; games run the clock
                break
            if all(ag.fell for ag in agents):
                sp.log(tick, "all robots fell; stop")
                break
        for ag in agents:
            ag.apply_pd()
        world.step()
    sp._close_kick(tick)
    summ = sp.summary()
    summ.update(n_robots=a.n_robots, reference_source=a.reference_source,
                sim_seconds=round(tick * decim * world.m.opt.timestep, 1),
                wall_seconds=round(time.time() - t0, 1),
                fallbacks={ag.name: int(getattr(ag.pol, "dfu_fallbacks", 0)) for ag in agents})
    if video is not None:
        video.close()
        summ["video"] = video.path
    print("[run_game] summary " + json.dumps(summ, default=str), flush=True)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(dict(summary=summ, events=sp.events, args=vars(a)), open(a.out, "w"), indent=1, default=str)
    return summ


if __name__ == "__main__":
    main()
