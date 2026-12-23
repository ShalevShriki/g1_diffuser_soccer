"""Fast transition model of the tree: what one macro-action does, as M sampled outcomes (particles). No diffusion and no
MuJoCo: every planner call is drawn from the 2515 MEASURED calls of the same planner (fit_outcomes.py, resampling):

  - tap or kick: P(kick | ball-target distance, thr), measured table;
  - ball displacement: a measured (along, lateral) pair of that kind, turned into the direction ball -> call goal
    (so the measured right-hand bias of taps and kicks is kept);
  - duration, fall: measured (per call, tap / kick);
  - the ball rolls straight with 1.0 m/s^2 deceleration (gen_dribble.BALL_DECEL); keeper (keeper.py, same rule as the
    simulator), goal line, posts and field edge are checked on that straight path.

Particle status: 0 in play, 1 goal, 2 saved, 3 miss / out, 4 a robot fell.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace

import numpy as np

from g1multi.tree.actions import RECEIVE_R, Action, request
from g1multi.tree.keeper import GOAL_HALF_WIDTH, GoalFrame, KeeperCfg, in_claim, keeper_target

DECEL = 1.0
BALL_R = 0.10
IN_PLAY, GOAL, SAVED, MISS, FELL = range(5)
NAMES = ["in play", "goal", "saved", "miss", "fell"]


@dataclass
class Particles:
    ball: np.ndarray               # (M, 2) world, ball at rest (or where it will stop)
    atk: np.ndarray                # (M, K, 2) attackers' pelvis
    active: np.ndarray             # (M,) who plays the ball next
    status: np.ndarray             # (M,) see above
    t: np.ndarray                  # (M,) seconds used

    @classmethod
    def single(cls, ball, atk, active, M):
        return cls(np.repeat(np.asarray(ball, float)[None], M, 0), np.repeat(np.asarray(atk, float)[None], M, 0),
                   np.full(M, int(active)), np.zeros(M, np.int8), np.zeros(M))

    def copy(self):
        return Particles(self.ball.copy(), self.atk.copy(), self.active.copy(), self.status.copy(), self.t.copy())

    @property
    def alive(self):
        return self.status == IN_PLAY


@dataclass
class Field:
    goal: tuple                    # (x, y, yaw) goal frame, +x into the net
    back: float = 6.5              # field: goal-frame x in [-back, 0], |y| <= half_y
    half_y: float = 3.0
    keeper: KeeperCfg | None = field(default_factory=KeeperCfg)
    half_w: float = GOAL_HALF_WIDTH  # half the goal mouth (m)

    def __post_init__(self):
        self.gf = GoalFrame(self.goal)


class Outcomes:
    BINS = np.array([0.0, 1.5, 2.5, 3.5, 4.5, np.inf])
    THRS = np.array([2.0, 3.0, 4.0])

    def __init__(self, path="runs/tree/outcomes.json"):
        R = json.load(open(path))["records"]                      # single-robot evals + the trial runs (fit_outcomes.py)
        g = lambda k, m: np.array([r[k] for r in R if r["act"] == m], float)  # noqa: E731
        self.tap = {k: g(k, 1) for k in ("along", "lateral", "dur", "fell")}
        self.kick = {k: g(k, 2) for k in ("along", "lateral", "dur", "fell")}
        dist, thr, kick = (np.array([r[k] for r in R], float) for k in ("dist0", "thr", "act"))
        kick = kick == 2
        self.pk = np.zeros((len(self.THRS), len(self.BINS) - 1))
        for i, t in enumerate(self.THRS):
            for j in range(len(self.BINS) - 1):
                m = (thr == t) & (dist >= self.BINS[j]) & (dist < self.BINS[j + 1])
                # no data in a bin: closer than the told distance -> kick, farther -> tap
                self.pk[i, j] = kick[m].mean() if m.sum() >= 10 else float(self.BINS[j + 1] <= t)
        self.p_fall = dict(tap=float(self.tap["fell"].mean()), kick=float(self.kick["fell"].mean()))

    def p_kick(self, dist, thr):
        i = np.abs(self.THRS[None] - np.asarray(thr)[:, None]).argmin(1)
        j = np.clip(np.searchsorted(self.BINS, dist, side="right") - 1, 0, len(self.BINS) - 2)
        return self.pk[i, j]


class Model:
    def __init__(self, fld: Field, out: Outcomes, max_calls: int = 4):
        self.f, self.o, self.max_calls = fld, out, int(max_calls)

    # ----- one planner call by the active attacker of every particle in `m` -----
    def call(self, P: Particles, goal, thr, m, rng):
        M = len(P.ball)
        b0 = P.ball
        d = goal - b0
        dist = np.linalg.norm(d, axis=1)
        u = d / np.maximum(dist, 1e-6)[:, None]
        perp = np.stack([-u[:, 1], u[:, 0]], -1)
        is_kick = rng.random(M) < self.o.p_kick(dist, thr)
        it, ik = rng.integers(len(self.o.tap["along"]), size=M), rng.integers(len(self.o.kick["along"]), size=M)
        along = np.where(is_kick, self.o.kick["along"][ik], self.o.tap["along"][it])
        lat = np.where(is_kick, self.o.kick["lateral"][ik], self.o.tap["lateral"][it])
        dur = np.where(is_kick, self.o.kick["dur"][ik], self.o.tap["dur"][it])
        fell = rng.random(M) < np.where(is_kick, self.o.p_fall["kick"], self.o.p_fall["tap"])
        disp = along[:, None] * u + lat[:, None] * perp
        status, end = self.roll(b0, disp)
        status = np.where(fell & (status == IN_PLAY), FELL, status)
        idx = np.arange(M)
        robot = np.where(is_kick[:, None], b0 - 0.3 * u, end - 0.5 * u)          # where the active robot ends up
        P.atk[idx[m], P.active[m]] = robot[m]
        P.ball[m] = end[m]
        P.status[m] = status[m]
        P.t[m] += dur[m]
        return is_kick

    def roll(self, b0, disp):
        """Straight roll from b0 by disp (decelerating): status and end point. Keeper first, then goal line, field."""
        gf, k = self.f.gf, self.f.keeper
        p0, p1 = gf.local(b0), gf.local(b0 + disp)
        L = np.linalg.norm(disp, axis=1)
        dl = gf.local_v(disp) / np.maximum(L, 1e-6)[:, None]
        v0 = np.sqrt(2 * DECEL * L)
        fwd = dl[:, 0] > 1e-6
        status = np.full(len(b0), IN_PLAY, np.int8)
        saved = np.zeros(len(b0), bool)
        if k is not None:
            xl = -k.line_off
            lam = (xl - p0[:, 0]) / np.where(fwd, dl[:, 0], 1.0)
            cross = fwd & (p0[:, 0] < xl) & (p1[:, 0] >= xl)
            tc = (v0 - np.sqrt(np.maximum(v0 ** 2 - 2 * DECEL * lam, 0.0))) / DECEL
            sc = p0[:, 1] + dl[:, 1] * lam
            s0 = keeper_target(k, p0)                                             # where it stands before the touch
            reach_k = k.shot_speed * np.maximum(tc - k.delay, 0)
            sk = s0 + np.clip(np.clip(sc, -k.max_s, k.max_s) - s0, -reach_k, reach_k)
            saved = cross & (np.abs(sc - sk) < k.radius + BALL_R)
            saved |= ~(fwd & (p1[:, 0] >= 0)) & in_claim(k, p1)                     # stops in the keeper's area
        lam_g = -p0[:, 0] / np.where(fwd, dl[:, 0], 1.0)
        reach = fwd & (p0[:, 0] < 0) & (p1[:, 0] >= 0)
        yg = p0[:, 1] + dl[:, 1] * lam_g
        goal = reach & (np.abs(yg) <= self.f.half_w) & ~saved
        out = (reach & ~goal & ~saved) | (np.abs(p1[:, 1]) > self.f.half_y) | (p1[:, 0] < -self.f.back)
        status[out & ~saved] = MISS
        status[goal] = GOAL
        status[saved] = SAVED
        return status, b0 + disp

    # ----- a macro-action -----
    def apply(self, P: Particles, act: Action, rng) -> Particles:
        P = P.copy()
        go = P.alive.copy()
        rec = None
        for _ in range(1 if act.kind in ("dribble", "kick") else self.max_calls):
            if not go.any():
                break
            goal, thr, r = request(act, P.ball, P.atk, P.active, self.f.gf)
            if rec is None:
                rec = r
            k = self.call(P, goal, thr, go, rng)
            go &= ~k & P.alive
        # who plays next: the receiver of a pass if the ball stops near it, else the attacker nearest the ball
        a = P.alive
        dist = np.linalg.norm(P.atk - P.ball[:, None], axis=2)
        nxt = dist.argmin(1)
        if act.kind == "pass" and rec is not None:
            near = dist[np.arange(len(rec)), rec] < RECEIVE_R
            nxt = np.where(near, rec, nxt)
        P.active[a] = nxt[a]
        return P

    def heuristic(self, P: Particles):
        """Value of a particle still in play (a guess, not a probability): close to the goal and in front of it."""
        q = self.f.gf.local(P.ball)
        return 0.5 * np.exp(-np.maximum(0.0, -q[:, 0] - 1.0) / 0.8) * np.exp(-np.maximum(0.0, np.abs(q[:, 1]) - 0.5) / 0.5)


def with_keeper(fld: Field, cfg: KeeperCfg | None) -> Field:
    return replace(fld, keeper=cfg)
