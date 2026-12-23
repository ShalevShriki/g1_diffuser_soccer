"""Two-robot relay: robot 1 walks to the ball, dribbles and passes it to robot 2; robot 2 dribbles and kicks it into the goal.

Both robots use the same learned planner (multi-stage diffusion + MLP, ms_server.py) and their own CF-Track. The only
difference is the goal they are given: robot 1's is a spot in front of robot 2, robot 2's is the goal. The diffusion
plans every step and decides when to stop dribbling and kick; this file only decides whose turn it is.

    top view      goal (4.2, 2.6)
                     ^
    robot 1  o -->   P (4.2, 0)     P = pass target
    (0, 0)  (1.4, 0)
                  robot 2 (4.3, -1.2), facing the goal

Turn rule (RelayTrial.tick, 50 Hz, one loop for both robots):
  - robot 1 plans touch after touch until it kicked and the ball will stop near P or robot 2 (rest_point);
  - then robot 2 plans at once, with the predicted resting place of the ball, while the pass is still rolling; robot 1
    finishes its motion and steps into a stand;
  - robot 2 plans touch after touch until the ball is in the goal.

    python -m g1multi.relay --port 5603 --n 12 --workers 6 --out runs/relay      # needs a running ms_server.py
    python -m g1multi.render_relay runs/relay/run_003.npz
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
import traceback

import numpy as np

from g1multi import paths

GOAL_HALF_WIDTH = 0.45                        # posts of the scene's goal
LAYOUT = dict(robot1=(0.0, 0.0, 0.0), robot2=(4.3, -1.2, np.pi / 2), ball=(1.4, 0.0), pass_to=(4.2, 0.0),
              goal=(4.2, 2.6, np.pi / 2), aim_inside=0.3)       # robot 2 aims 0.3 m behind the goal line


def make_layout(seed: int) -> dict:
    """The layout above with the robots' and the ball's start moved a little (seed 0: exactly the layout)."""
    L = {k: (np.array(v, float) if isinstance(v, tuple) else v) for k, v in LAYOUT.items()}
    if seed:
        rng = np.random.default_rng(seed)
        L["ball"] = L["ball"] + rng.uniform(-0.2, 0.2, 2)
        L["robot1"][:2] += rng.uniform(-0.1, 0.1, 2)
        L["robot2"][:2] += rng.uniform(-0.1, 0.1, 2)
    return L


class RelayTrial:
    def __init__(self, agents, world, layout, thr=2.0, max_plans=8):
        self.r1, self.r2 = agents
        self.world, self.thr, self.max_plans = world, float(thr), int(max_plans)
        self.P = np.asarray(layout["pass_to"][:2], float)
        g = np.asarray(layout["goal"], float)
        self.goal = g
        self.aim = g[:2] + layout["aim_inside"] * np.array([np.cos(g[2]), np.sin(g[2])])
        self.stage, self.done, self.result = 0, False, ""
        self.plans = {0: [], 1: []}
        self.events, self.settled = [], set()
        self.plan_step = 0                     # physics step at which the running plan of the ball carrier started
        self.touch_step = None                 # last contact of the carrier with the ball in this plan
        self.handover = None

    def log(self, tick, msg, **kw):
        self.events.append(dict(t=round(tick / 50, 2), msg=msg, **kw))
        print(f"[relay t={tick / 50:6.2f}] {msg} {kw if kw else ''}", flush=True)

    def finish(self, tick, why):
        if not self.done:
            self.done, self.result, self.end_tick = True, why, tick
            self.log(tick, f"over: {why}")

    def in_goal(self) -> bool:
        d = self.world.ball_xy - self.goal[:2]
        c, s = np.cos(self.goal[2]), np.sin(self.goal[2])
        x, y = c * d[0] + s * d[1], -s * d[0] + c * d[1]
        return 0.0 <= x <= 0.5 and abs(y) <= GOAL_HALF_WIDTH

    def _plan(self, tick, agent, target):
        n = len(self.plans[self.stage])
        if n >= self.max_plans:
            return self.finish(tick, f"{agent.label}: no success after {n} plans")
        r = agent.touch(target, self.thr)
        self.plans[self.stage].append(r)
        self.plan_step, self.touch_step = self.world.step_count, None
        self.log(tick, f"{agent.label} plans: {'refused' if not r['ok'] else ('kick' if r['act'] == 2 else 'dribble')}", **r)
        if not r["ok"]:
            self.refused = getattr(self, "refused", 0) + 1
            if self.refused >= 3:
                self.finish(tick, f"{agent.label}: plan refused ({r['why']})")

    def _pass_arriving(self):
        """Robot 1 kicked, its foot left the ball 0.3 s ago, and the ball will stop within reach of robot 2."""
        from g1_4d.gen_dribble_kick import rest_point
        w = self.world
        if self.r1.act != 2 or self.touch_step is None or w.step_count - self.touch_step < 0.3 / w.m.opt.timestep:
            return None
        rest = rest_point(w.ball_xy, w.d.qvel[w.ball_dof:w.ball_dof + 2])
        near = min(np.linalg.norm(rest - self.P) / 1.3, np.linalg.norm(rest - self.r2.pelvis_xy) / 1.8)
        return rest if near <= 1.0 else None

    def tick(self, tick):
        """Before every control step of the robots."""
        if self.done:
            return
        for a in (self.r1, self.r2):
            if a.fell:
                return self.finish(tick, f"{a.label} fell")
        me = self.r1 if self.stage == 0 else self.r2
        if self.world.last_touch == me.name and self.world._last_contact_step > self.plan_step:
            self.touch_step = self.world._last_contact_step
        if self.stage == 0:
            rest = self._pass_arriving()
            if rest is not None:
                self.handover = dict(time=round(tick / 50, 2), ball_stops=rest.round(2).tolist(), to_pass_target=
                                     round(float(np.linalg.norm(rest - self.P)), 2))
                self.log(tick, "hand-over: the pass is on its way, Robot 2 goes", **self.handover)
                self.stage = 1
                return self._plan(tick, self.r2, self.aim)
        else:
            if self.in_goal():
                return self.finish(tick, "GOAL")
            if self.r1.finished() and self.r1.name not in self.settled:
                self.r1.settle()
                self.r1.wait()
                self.settled.add(self.r1.name)
        if not self.plans[self.stage] or me.finished():
            self._plan(tick, me, self.P if self.stage == 0 else self.aim)


def ball_label(speed, xy, touch_tick):
    """kick / touch / miss by the same strict rule as everywhere (g1_4d.kick_outcome)."""
    from g1_4d.kick_outcome import outcome
    x = np.zeros((len(speed), 53))
    x[:, 3], x[:, 11:13], x[:, 14] = 1.0, xy, speed
    return outcome(x, touch_tick is not None, -1 if touch_tick is None else touch_tick)


def run_job(job):
    paths.setup()
    from g1multi.config import RobotSpec, make_team
    from g1multi.multistage import MultiStageAgent
    from g1multi.world import MultiWorld
    L = make_layout(job["seed"])
    specs = make_team(RobotSpec(home_xy=tuple(L["robot1"][:2]), home_yaw=float(L["robot1"][2])), 2,
                      overrides={1: dict(home_xy=tuple(L["robot2"][:2]), home_yaw=float(L["robot2"][2]), team=0)})
    world = MultiWorld(specs, goals=[tuple(L["goal"])])
    agents = [MultiStageAgent(s, world, job["port"], seed=job["seed"] + 1000 * k) for k, s in enumerate(specs)]
    for a, name in zip(agents, ("Robot 1", "Robot 2")):
        a.label = name
    dt = float(agents[0].runner.simulation_dt)
    decim = int(agents[0].runner.control_decimation)
    world.m.opt.timestep = dt
    for a in agents:
        a.place_home()
    world.place_ball(L["ball"])
    world.forward()
    for a in agents:
        a.start()
    agents[1].wait(at_once=True)
    tr = RelayTrial(agents, world, L, thr=job["thr"], max_plans=job["max_plans"])
    qpos, info, ball_v, ball_p, tick = [], [], [], [], 0
    lean, deepest = [[], []], -9.0                           # lean of each robot while it waits; robot 2 past the goal line
    for k in range(int(job["seconds"] / dt)):
        if k % decim == 0:
            tr.tick(tick)
            if tr.done and tick - tr.end_tick > 75:          # 1.5 s more, then stop
                break
            for a in agents:
                a.policy_tick()
            for i, a in enumerate(agents):
                q = world.d.qpos[a.w_root_q + 3:a.w_root_q + 7]
                if a.waiting:
                    lean[i].append(float(np.degrees(np.arccos(np.clip(1 - 2 * (q[1] ** 2 + q[2] ** 2), -1, 1)))))
            if not tr.done:
                deepest = max(deepest, float((agents[1].pelvis_xy - L["goal"][:2]) @ [np.cos(L["goal"][2]), np.sin(L["goal"][2])]))
            ball_v.append(world.ball_speed)
            ball_p.append(world.ball_xy)
            if tick % 2 == 0:                                # 25 frames per second for the video
                me = agents[tr.stage]
                qpos.append(world.d.qpos.copy().astype(np.float32))
                info.append([tr.stage, me.act, float(np.linalg.norm(me.pelvis_xy - world.ball_xy)),
                             float(tr.touch_step is not None), float(tr.result == "GOAL"), float(tr.done)])
            tick += 1
        for a in agents:
            a.apply_pd()
        world.step()
    tr.finish(tick, "time is up")
    v, p = np.array(ball_v), np.array(ball_p)
    tt = [int(s * dt * 50) for s, _ in world.touch_events]
    who = [n for _, n in world.touch_events]
    th = int(tr.handover["time"] * 50) if tr.handover else None
    kicks = {}
    for st, ag in enumerate(agents):                        # the last kick plan of each robot: was it a strict kick?
        ev = [e for e in tr.events if e["msg"] == f"{ag.label} plans: kick"]
        if ev:
            a0 = int(round(ev[-1]["t"] * 50))
            b0 = min(len(v), a0 + 900)
            t0 = next((t - a0 for t, n in zip(tt, who) if n == ag.name and a0 <= t < b0), None)
            o = ball_label(v[a0:b0], p[a0:b0], t0)
            kicks[ag.label] = dict(outcome=str(o["outcome"]), speed=round(float(o["kick_speed"]), 2),
                                   dist=round(ev[-1]["dist"], 2))
    res = dict(seed=job["seed"], result=tr.result, goal=tr.result == "GOAL", passed=tr.handover is not None,
               handover=tr.handover, seconds=round(tick / 50, 1), kicks=kicks,
               plans={("Robot 1", "Robot 2")[s]: [("kick" if q["act"] == 2 else "dribble") if q["ok"] else "refused"
                                                   for q in tr.plans[s]] for s in (0, 1)},
               wait_lean_deg={a.label: round(float(np.percentile(x[50:], 95)), 1) for a, x in zip(agents, lean) if len(x) > 60},
               robot2_to_goal_line=round(-deepest, 2), fell=[a.label for a in agents if a.fell], robot2_touched_before_pass=
               bool(th is not None and any(n == agents[1].name and t < th for t, n in zip(tt, who))))
    np.savez_compressed(job["out"], qpos=np.array(qpos), info=np.array(info, np.float32), result=json.dumps(res),
                        events=json.dumps(tr.events, default=float), seed=job["seed"])
    return res


def _safe(job):
    try:
        return run_job(job)
    except Exception:
        return dict(seed=job["seed"], result="ERROR", goal=False, passed=False, error=traceback.format_exc())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=12, help="seeds 0 .. n-1 (seed 0: the exact layout)")
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--port", type=int, default=5603, help="ms_server.py")
    ap.add_argument("--thr", type=float, default=2.0, help="told switching distance: kick at about this far from the target")
    ap.add_argument("--max-plans", type=int, default=8, help="touches per robot")
    ap.add_argument("--seconds", type=float, default=110.0)
    ap.add_argument("--out", default="runs/relay")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    jobs = [dict(seed=s, port=a.port, thr=a.thr, max_plans=a.max_plans, seconds=a.seconds,
                 out=os.path.join(out, f"run_{s:03d}.npz")) for s in range(a.first_seed, a.first_seed + a.n)]
    t0 = time.time()
    if a.workers <= 1:
        res = [_safe(j) for j in jobs]
    else:
        with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=1) as pool:
            res = list(pool.imap(_safe, jobs))
    for r in res:
        print("[relay] " + json.dumps(r, default=str), flush=True)
    print(f"[relay] {len(res)} runs: pass reached robot 2 {sum(r['passed'] for r in res)}, GOAL {sum(r['goal'] for r in res)}, "
          f"falls {sum(bool(r.get('fell')) for r in res)}, errors {sum('error' in r for r in res)} | {time.time() - t0:.0f} s", flush=True)
    json.dump(dict(args=vars(a), runs=res), open(os.path.join(out, "summary.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
