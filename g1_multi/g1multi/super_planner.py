"""Super planner: decides, for every robot, what to do next. The robots' own planners do the motion.

    n_robots == 1 : not used at all. The single robot runs the original single-robot code (run_game.py
                    forwards to run_skill_omnicontact.py), so it is not affected by anything here.
    n_robots >= 2 : one SuperPlanner over N RobotAgents, each with its own full single-robot stack
                    (planner client -> 4D diffusion + MLP or 53D diffusion, DFgen_direct, CF-Track).

Decisions are made only when the play is settled (ball at rest, the kicker's reference finished), because
the learned kick skill starts from a still ball (no receive / trap skill yet, see g1_4d_mlp/PROGRESS.md).

Games
  pass : cooperative. The receiver of the last pass plays next (the first kick: the robot nearest the
         ball); it kicks to the next robot (round robin), aiming
         `pass_short` m in front of the receiver so the ball stops before reaching it. The others turn to
         face the ball. Pass ok = the ball ends >= 0.5 m closer to the receiver and within `pass_ok` m.
  duel : 1 v 1 (or team v team: even robots = team 0, odd = team 1). Team 0 attacks the goal at +x,
         team 1 the goal at -x. Turn-based: the team that did not kick last plays; its robot nearest the
         ball kicks
         toward the goal it attacks; a long shot is split into kicks of at most `max_kick` m (the kick
         planner's goal range is 1.5-4 m from the ball). Defenders stand between the ball and their own
         goal, `guard_dist` m from the ball, facing it. Goal = the ball crosses a goal line between the posts;
         out = leaves the field. Both restart with the ball in the centre and everyone back home.

Per kick the planner first checks the kick planner's start range (ball 0.8-2.5 m from the robot in the
training problems). Out of range -> walk to a stance `approach_dist` m behind the ball on the kick line,
then kick.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GOAL_HALF_WIDTH = 0.45          # scene goal posts at y = +-0.45


@dataclass
class GameCfg:
    game: str = "duel"                 # duel | pass
    field_half_len: float = 3.5        # goal lines at centre.x +- this
    field_half_wid: float = 2.5
    max_kick: float = 3.5              # kick goal at most this far from the ball
    min_kick: float = 1.5
    kick_range: tuple = (0.8, 2.3)     # robot-ball distance the kick planner was trained on (0.8-2.5)
    approach_dist: float = 1.3
    guard_dist: float = 1.3
    pass_short: float = 0.7
    pass_ok: float = 1.0
    settle_speed: float = 0.05         # ball "at rest" below this (m/s)
    settle_s: float = 0.4
    max_wait_s: float = 12.0           # give up waiting for a rolling ball after this long


class SuperPlanner:
    def __init__(self, agents, world, cfg: GameCfg, centre_xy):
        self.agents, self.world, self.cfg = agents, world, cfg
        self.centre = np.asarray(centre_xy, float)
        self.events = []
        self.score = {0: 0, 1: 0}
        self.passes = dict(tried=0, ok=0)
        self.kicker = None
        self.receiver = None
        self.last_kick_team = None
        self.pass_turn = 0
        self.pending_kick = None           # (agent, goal) after an approach walk
        self.next_kicker = None            # pass game: whose turn it is
        self.rest_ticks = 0
        self.wait_ticks = 0
        self.kick_speed = 0.0              # max ball speed during the current kick (strict kick: >= 1.5 m/s)
        self.kick_log = []

    # ---------- helpers ----------
    def log(self, tick, msg, **kw):
        e = dict(t=round(tick / 50.0, 2), msg=msg, **kw)
        self.events.append(e)
        print(f"[super t={e['t']:6.2f}s] {msg} {kw if kw else ''}", flush=True)

    def active(self):
        return [a for a in self.agents if not a.fell]

    def goal_attacked(self, team):
        sx = 1.0 if team == 0 else -1.0
        return self.centre + np.array([sx * self.cfg.field_half_len, 0.0])

    def own_goal(self, team):
        return self.goal_attacked(1 - team)

    @staticmethod
    def _face(frm, to):
        d = np.asarray(to, float) - np.asarray(frm, float)
        return float(np.arctan2(d[1], d[0]))

    def _clip_kick_goal(self, ball, target):
        d = target - ball
        n = float(np.linalg.norm(d))
        if n < 1e-6:
            d, n = np.array([1.0, 0.0]), 1.0
        n2 = float(np.clip(n, self.cfg.min_kick, self.cfg.max_kick))
        return ball + d / n * n2

    # ---------- state checks ----------
    def ball_out_or_goal(self):
        b = self.world.ball_xy - self.centre
        if abs(b[0]) >= self.cfg.field_half_len:
            if self.cfg.game == "duel" and abs(b[1]) <= GOAL_HALF_WIDTH:
                return "goal", (0 if b[0] > 0 else 1)
            return "out", None
        if abs(b[1]) >= self.cfg.field_half_wid:
            return "out", None
        return None, None

    def settled(self):
        if self.world.ball_speed < self.cfg.settle_speed:
            self.rest_ticks += 1
        else:
            self.rest_ticks = 0
        return self.rest_ticks >= int(self.cfg.settle_s * 50)

    # ---------- decisions ----------
    def restart(self, tick, why):
        self.log(tick, f"restart ({why}): ball to the centre, robots home")
        self.world.place_ball(self.centre)
        for a in self.active():
            a.walk_to(a.spec.home_xy, a.spec.home_yaw, stand_s=0.5)
        self.kicker, self.pending_kick, self.receiver = None, None, None

    def _start_kick(self, tick, agent, goal):
        """Kick now if the ball is in the kick planner's range, else walk to a stance first."""
        ball = self.world.ball_xy
        d = float(np.linalg.norm(ball - agent.pelvis_xy))
        lo, hi = self.cfg.kick_range
        if lo <= d <= hi:
            info = agent.kick(goal)
            self.kicker, self.pending_kick, self.kick_speed = agent, None, 0.0
            self.kick_ball0 = ball.copy()
            self.log(tick, f"{agent.name} kicks", **info, ball=ball.round(2).tolist(), dist=round(d, 2))
        else:
            u = (goal - ball) / max(np.linalg.norm(goal - ball), 1e-6)
            stance = ball - self.cfg.approach_dist * u
            agent.walk_to(stance, self._face(stance, ball), stand_s=0.3)
            self.pending_kick, self.kicker = (agent, goal), None
            self.log(tick, f"{agent.name} approaches (ball {d:.2f} m, kick range {lo}-{hi} m)",
                     stance=stance.round(2).tolist())

    def _support(self, tick, kicker, goal):
        ball = self.world.ball_xy
        for a in self.active():
            if a is kicker:
                continue
            if self.cfg.game == "duel" and a.spec.team != kicker.spec.team:
                g = self.own_goal(a.spec.team)
                u = (g - ball) / max(np.linalg.norm(g - ball), 1e-6)
                spot = ball + self.cfg.guard_dist * u
                if np.linalg.norm(spot - a.pelvis_xy) > 0.3:
                    a.walk_to(spot, self._face(spot, ball), stand_s=0.5)
                    self.log(tick, f"{a.name} guards its goal", spot=spot.round(2).tolist())
            else:                                           # team-mate / receiver: face the ball
                yaw = self._face(a.pelvis_xy, ball)
                if abs(np.angle(np.exp(1j * (yaw - a.yaw)))) > np.radians(20) and not a.busy():
                    a.walk_to(a.pelvis_xy, yaw, stand_s=0.5)

    def decide(self, tick):
        if self.pending_kick is not None:                   # approach walk done -> kick
            agent, goal = self.pending_kick
            self._start_kick(tick, agent, goal)
            return
        ball = self.world.ball_xy
        act = self.active()
        if not act:
            return
        dist = {a.name: float(np.linalg.norm(a.pelvis_xy - ball)) for a in act}
        if self.cfg.game == "pass" and len(act) >= 2:
            # the receiver of the last pass plays next, even if the pass fell short (it walks to the ball);
            # the first kick: the robot nearest the ball
            nxt = self.next_kicker if (self.next_kicker is not None and not self.next_kicker.fell) else None
            kicker = nxt or min(act, key=lambda a: dist[a.name])
            others = [a for a in act if a is not kicker]
            self.pass_turn = (self.pass_turn + 1) % len(others)
            recv = others[self.pass_turn]
            self.next_kicker = recv
            u = (recv.pelvis_xy - ball) / max(np.linalg.norm(recv.pelvis_xy - ball), 1e-6)
            target = recv.pelvis_xy - self.cfg.pass_short * u
            goal = self._clip_kick_goal(ball, target)
            self.receiver = recv
            self.passes["tried"] += 1
        else:
            # turn-based: after a kick the other team plays (the robots have no tackle / contest skill, and
            # the kicker always ends next to the ball, so "nearest robot" would let one robot keep it forever)
            pool = [a for a in act if a.spec.team != self.last_kick_team] or act
            kicker = min(pool, key=lambda a: dist[a.name])
            goal = self._clip_kick_goal(ball, self.goal_attacked(kicker.spec.team))
            self.receiver = None
        self.last_kick_team = kicker.spec.team
        self._start_kick(tick, kicker, goal)
        self._support(tick, kicker, goal)

    # ---------- called every control tick ----------
    def tick(self, tick):
        if self.kicker is not None:
            self.kick_speed = max(self.kick_speed, self.world.ball_speed)
        what, team = self.ball_out_or_goal()
        if what is not None:
            if what == "goal":
                self.score[team] += 1
                self.log(tick, f"GOAL for team {team}", score=dict(self.score))
            self._close_kick(tick)
            self.restart(tick, what)
            self.rest_ticks = 0
            return
        busy = (self.kicker is not None and self.kicker.busy()) or \
               (self.pending_kick is not None and self.pending_kick[0].busy())
        if busy:
            self.wait_ticks = 0
            return
        if not self.settled():
            self.wait_ticks += 1
            if self.wait_ticks < int(self.cfg.max_wait_s * 50):
                return
        self.wait_ticks = 0
        self._close_kick(tick)
        self.decide(tick)

    def _close_kick(self, tick):
        if self.kicker is None:
            return
        rec = dict(robot=self.kicker.name, source=self.kicker.task_info.get("source"),
                   max_ball_speed=round(self.kick_speed, 2), strict_kick=bool(self.kick_speed >= 1.5),
                   ball_end=self.world.ball_xy.round(2).tolist())
        b0 = getattr(self, "kick_ball0", self.world.ball_xy)
        rec["ball_moved"] = round(float(np.linalg.norm(self.world.ball_xy - b0)), 2)
        if self.receiver is not None:
            # ok = the ball travelled toward the receiver (>= 0.5 m closer) and stopped within pass_ok of it
            d0 = float(np.linalg.norm(b0 - self.receiver.pelvis_xy))
            d1 = float(np.linalg.norm(self.world.ball_xy - self.receiver.pelvis_xy))
            ok = d1 <= self.cfg.pass_ok and d0 - d1 >= 0.5
            self.passes["ok"] += int(ok)
            rec.update(receiver=self.receiver.name, pass_ok=ok, dist_to_receiver=[round(d0, 2), round(d1, 2)])
        self.kick_log.append(rec)
        self.log(tick, "kick result", **rec)
        self.kicker, self.receiver = None, None

    def summary(self):
        return dict(game=self.cfg.game, score=self.score, passes=self.passes, kicks=self.kick_log,
                    fell=[a.name for a in self.agents if a.fell],
                    touches=[(round(s * self.world.m.opt.timestep, 2), n) for s, n in self.world.touch_events])
