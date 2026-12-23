"""Three players in MuJoCo: two attackers (G1, the learned multi-stage planner) against a goalkeeper; the tree decides.

    top view                                     goal (5.0, 0), net toward +x
    attacker 1  o -->  ball                          |K|   K = keeper (box: yellow capsule; or a third G1)
    (0, 0)            (1.4, 0)                       |
                                attacker 2 (3.0, -1.6), facing the goal

At every decision (the playing attacker finished its planner call, or a kick of it is rolling toward the other
attacker), TreeTrial reads the state (ball where it will stop, both attackers, keeper rule) and asks the planner:
  --planner tree : beam search over the ball-centric tree (search.py) -> the first macro-action of the best plan;
  --planner rule : fixed baseline like the relay: attacker 1 passes in front of attacker 2, who then shoots at the middle;
  --planner chain: fixed baseline with chained kicks: the pass, then kick-steps straight at the goal until the ball is
                   within 1.6 m of the goal line, then a shot at the middle.
Only the FIRST planner call of that macro is sent (`MultiStageAgent.touch(goal, thr)`); the robot's diffusion + MLP plans
the motion and decides tap or kick; then the tree decides again from the real state (receding horizon).

End: goal / saved (ball touched the keeper) / miss (over the goal line beside the goal, or out) / a robot fell /
3 refused plans in a row / too many planner calls / time.
"""
from __future__ import annotations

import time

import numpy as np

from g1multi.tree.actions import RECEIVE_R, Action, candidates, request
from g1multi.tree.keeper import GoalFrame, in_claim
from g1multi.tree.model import Particles
from g1multi.tree.search import beam

LAYOUT = dict(robot1=(0.0, 0.0, 0.0), robot2=(3.0, -1.6, float(np.arctan2(1.6, 2.0))), ball=(1.4, 0.0), goal=(5.0, 0.0, 0.0))


def make_layout(seed: int, n_attackers: int = 2) -> dict:
    """The layout above, moved a little for seed > 0 (as relay.make_layout)."""
    L = {k: np.array(v, float) for k, v in LAYOUT.items()}
    if seed:
        rng = np.random.default_rng(seed)
        L["ball"] = L["ball"] + rng.uniform(-0.2, 0.2, 2)
        L["robot1"][:2] += rng.uniform(-0.1, 0.1, 2)
        L["robot2"][:2] += rng.uniform(-0.2, 0.2, 2)
    if n_attackers == 1:
        del L["robot2"]
    return L


class TreeTrial:
    def __init__(self, atk, keeper, world, layout, model, planner="tree", depth=3, width=8, particles=32,
                 max_calls=16, seed=0):
        self.atk, self.keeper, self.world, self.model = atk, keeper, world, model
        self.planner, self.depth, self.width, self.M, self.seed = planner, int(depth), int(width), int(particles), int(seed)
        self.max_calls = int(max_calls)
        self.gf = GoalFrame(layout["goal"])
        self.cands = candidates(len(atk), half_w=model.f.half_w)
        self.active, self.cur, self.rec = 0, None, -1
        self.calls, self.decisions, self.events = [], [], []
        self.done, self.result, self.saved, self.refused = False, "", False, 0
        self.passed = False                    # rule planner: the pass was kicked
        self.plan_step, self.touch_step = 0, None
        self.settled = set()

    # ----- bookkeeping -----
    def log(self, tick, msg, **kw):
        self.events.append(dict(t=round(tick / 50, 2), msg=msg, **kw))
        print(f"[tree t={tick / 50:6.2f}] {msg} {kw if kw else ''}", flush=True)

    def finish(self, tick, why):
        if not self.done:
            self.done, self.result, self.end_tick = True, why, tick
            self.log(tick, f"over: {why}")

    def ball_local(self):
        return self.gf.local(self.world.ball_xy)

    def in_goal(self):
        x, y = self.ball_local()
        return 0.0 <= x <= 0.5 and abs(y) <= self.model.f.half_w

    def out(self):
        x, y = self.ball_local()
        f = self.model.f
        return (x >= 0.0 and abs(y) > f.half_w) or x > 0.5 or abs(y) > f.half_y or x < -f.back

    def rest(self):
        from g1_4d.gen_dribble_kick import rest_point
        w = self.world
        return rest_point(w.ball_xy, w.d.qvel[w.ball_dof:w.ball_dof + 2])

    def next_actor(self, rest):
        d = np.array([np.linalg.norm(a.pelvis_xy - rest) for a in self.atk])
        if self.rec >= 0 and d[self.rec] < RECEIVE_R:
            return self.rec
        return int(d.argmin())

    # ----- decisions -----
    def choose(self, rest):
        if self.planner == "rule":
            if len(self.atk) >= 2 and self.active == 0 and not self.passed:
                return Action("pass", 0.0), dict(rule="pass to attacker 2")
            return Action("shoot", 0.0, 2.0), dict(rule="shoot at the middle")
        if self.planner == "chain":
            if len(self.atk) >= 2 and self.active == 0 and not self.passed:
                return Action("pass", 0.0), dict(rule="pass to attacker 2")
            if -self.gf.local(rest)[0] > 1.6:
                return Action("kick", 0.0), dict(rule="kick-step toward the goal")
            return Action("shoot", 0.0, 2.0), dict(rule="shoot at the middle")
        root = Particles.single(rest, [a.pelvis_xy for a in self.atk], self.active, self.M)
        best, log = beam(self.model, root, self.cands, depth=self.depth, width=self.width,
                         seed=self.seed * 1000 + len(self.decisions))
        return self.cands[best.seq[0]], log

    def decide(self, tick):
        if len(self.calls) >= self.max_calls:
            return self.finish(tick, f"no goal after {len(self.calls)} planner calls")
        rest = self.rest()
        nxt = self.next_actor(rest)
        if nxt != self.active:
            self.log(tick, f"{self.atk[nxt].label} plays now", ball_stops=rest.round(2).tolist())
            self.active = nxt
            self.settled.discard(self.atk[nxt].name)
        t0 = time.time()
        act, info = self.choose(rest)
        me = self.atk[self.active]
        goal, thr, rec = request(act, rest[None], np.array([[a.pelvis_xy for a in self.atk]]), np.array([self.active]), self.gf)
        self.decisions.append(dict(t=round(tick / 50, 2), robot=me.label, action=act.label(), ms=round(1000 * (time.time() - t0), 1),
                                   ball=rest.round(2).tolist(), goal_xy=goal[0].round(2).tolist(), tree=info))
        r = me.touch(goal[0], float(thr[0]))
        self.calls.append(dict(r, robot=me.label, action=act.label()))
        self.plan_step, self.touch_step = self.world.step_count, None
        self.cur, self.rec = act, (int(rec[0]) if act.kind == "pass" else -1)
        p = info.get("top", [{}])[0].get("p_goal") if isinstance(info, dict) else None
        self.log(tick, f"{me.label}: {act.label()} -> planner {'refused' if not r['ok'] else ('kick' if r['act'] == 2 else 'tap')}",
                 predicted_p_goal=p, ms=self.decisions[-1]["ms"])
        if not r["ok"]:
            self.refused += 1
            if self.refused >= 3:
                self.finish(tick, f"{me.label}: plan refused 3 times ({r['why']})")
        else:
            self.refused = 0
            if act.kind == "pass" and r["act"] == 2:
                self.passed = True

    # ----- every control tick, before the robots' policy step -----
    def tick(self, tick):
        if self.done:
            return
        for a in self.atk:
            if a.fell:
                return self.finish(tick, f"{a.label} fell")
        if getattr(self.keeper, "agent", None) is not None and self.keeper.agent.fell:
            return self.finish(tick, "keeper fell")
        if self.saved:
            return self.finish(tick, "SAVED")
        kc = self.model.f.keeper
        if kc is not None and self.world.ball_speed < 0.05 and in_claim(kc, self.ball_local()):
            return self.finish(tick, "SAVED (stopped in the keeper's area)")
        if self.in_goal():
            return self.finish(tick, "GOAL")
        if self.out():
            return self.finish(tick, "MISS")
        me = self.atk[self.active]
        w = self.world
        if w.last_touch == me.name and w._last_contact_step > self.plan_step:
            self.touch_step = w._last_contact_step
        for a in self.atk:                                     # an attacker that is not playing: stand, then wait calmly
            if a is not me and a.finished() and a.name not in self.settled:
                a.settle()
                a.wait()
                self.settled.add(a.name)
        if not self.calls or me.finished():
            return self.decide(tick)
        # a kick is rolling and will stop at the OTHER attacker: that one may start now (as the relay's hand-over)
        if me.act == 2 and self.touch_step is not None and w.step_count - self.touch_step > 0.3 / w.m.opt.timestep:
            if self.next_actor(self.rest()) != self.active:
                self.decide(tick)

    def summary(self):
        ok = [d for d in self.decisions if "ms" in d]
        return dict(result=self.result, goal=self.result == "GOAL", saved=self.result.startswith("SAVED"), passed=self.passed or any(
            e["msg"].endswith("plays now") for e in self.events), calls=len(self.calls),
            plans=[f"{c['robot']}: {c['action']} -> {('kick' if c['act'] == 2 else 'tap') if c['ok'] else 'refused'}" for c in self.calls],
            decide_ms=round(float(np.mean([d["ms"] for d in ok])), 1) if ok else 0.0,
            first_p_goal=(self.decisions[0]["tree"].get("top") or [{}])[0].get("p_goal") if self.decisions else None)
