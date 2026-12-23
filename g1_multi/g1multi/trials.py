"""Extra scripted trials, kept apart from the games in super_planner.py (duel / pass are not changed by them).

PassShootTrial (--game pass_shoot), the simple 2-robot trial:
    phase 0  robot0 has the ball and passes it to robot1 (aims pass_short m in front of it); robot1 faces the ball
    phase 1  hand-over: robot0 walks away (home), robot1 goes to the ball and shoots at the goal
    phase 2+ robot1 shoots again (up to max_shots shots) until the ball is in the goal; then the trial ends
Hand-over / next shot happen at the same decision points as the games: the current kick reference has ended
and the ball has stopped (SuperPlanner.tick).
"""
from __future__ import annotations

import numpy as np

from g1multi.super_planner import GOAL_HALF_WIDTH, SuperPlanner


class PassShootTrial(SuperPlanner):
    def __init__(self, agents, world, cfg, centre_xy, max_shots: int = 3):
        super().__init__(agents, world, cfg, centre_xy)
        self.max_shots = int(max_shots)
        self.phase = 0
        self.done, self.result = False, ""

    def ball_out_or_goal(self):
        """('goal', 0) when the ball crosses the goal mouth (world.goals[0] = (x, y, yaw); net on the goal
        frame's +x side, posts at +-0.45 m); ('out', None) when it leaves the field."""
        b = self.world.ball_xy
        gx, gy, gyaw = self.world.goals[0]
        c, s = np.cos(-gyaw), np.sin(-gyaw)
        d = b - np.array([gx, gy])
        x, y = c * d[0] - s * d[1], s * d[0] + c * d[1]
        if 0.0 <= x <= 0.5 and abs(y) <= GOAL_HALF_WIDTH:
            return "goal", 0
        r = b - self.centre
        if abs(r[0]) >= self.cfg.field_half_len or abs(r[1]) >= self.cfg.field_half_wid:
            return "out", None
        return None, None

    def restart(self, tick, why):               # no restart in a trial: it ends
        self.finish(tick, "GOAL" if why == "goal" else f"ball {why}")

    def finish(self, tick, why):
        if not self.done:
            self.done, self.result = True, why
            self.log(tick, f"trial over: {why}")

    def tick(self, tick):
        if self.done:
            return
        super().tick(tick)       # goal (scored by the parent) / out -> restart() -> finish(); else the decision rule

    def decide(self, tick):
        if self.pending_kick is not None:        # approach walk done -> kick
            agent, goal = self.pending_kick
            return self._start_kick(tick, agent, goal)
        a0, a1 = self.agents[0], self.agents[1]
        ball = self.world.ball_xy
        if self.phase == 0:
            u = (a1.pelvis_xy - ball) / max(np.linalg.norm(a1.pelvis_xy - ball), 1e-6)
            target = a1.pelvis_xy - self.cfg.pass_short * u
            self.receiver = a1
            self.passes["tried"] += 1
            self.log(tick, "phase 0: robot0 has the ball -> pass to robot1")
            self._start_kick(tick, a0, self._clip_kick_goal(ball, target))
            a1.walk_to(a1.pelvis_xy, self._face(a1.pelvis_xy, ball), stand_s=0.5)
            self.phase = 1
            return
        if a1.fell:
            return self.finish(tick, "robot1 fell")
        if self.phase - 1 >= self.max_shots:
            return self.finish(tick, f"no goal after {self.max_shots} shots")
        if self.phase == 1:
            self.log(tick, "phase 1: hand-over -> robot1 takes the ball, robot0 clears out")
            if not a0.fell:
                a0.walk_to(a0.spec.home_xy, self._face(a0.spec.home_xy, ball), stand_s=0.5)
        else:
            self.log(tick, f"shot {self.phase - 1} missed -> robot1 shoots again")
        self.receiver = None
        self._start_kick(tick, a1, self._clip_kick_goal(ball, np.array(self.world.goals[0][:2])))
        self.phase += 1

    def summary(self):
        out = super().summary()
        out.update(result=self.result, shots=max(0, self.phase - 1))
        return out
