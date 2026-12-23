"""The goalkeeper: one rule, used both by the simulator and by the tree's model, so the tree predicts the keeper it plays.

Goal frame: origin = middle of the goal mouth, +x = into the net, y along the goal line. The field is x < 0. The keeper
moves on the line x = -line_off (a little in front of the goal line), between -max_s and +max_s:
  - ball rolling toward the goal (faster than react_speed): go to where the ball's path crosses the keeper line;
  - otherwise: stand on the line from the ball to the middle of the goal (narrows the angle).
It moves at most `speed` m/s while it takes position and at most `shot_speed` m/s once a shot is on its way, and it sees
the ball `delay` s late (reaction time). Default shot_speed 0 = it only takes position: the measured learned kicks are slow
(about 1.5 m/s), and a keeper that also reacts to the shot (0.4-0.6 m/s) saves 95-99% of them in the model (PROGRESS.md
2026-12-23), so the tree would have nothing to choose between.

Two bodies follow the rule:
  box : KeeperBox, a capsule moved kinematically (MuJoCo mocap body, `KeeperWorld`). It cannot fall and stops the ball
        like a wall. A test opponent, not a robot.
  g1  : KeeperG1, a third G1 that walks to the rule's spot with scripted CFgen side steps (walk_to). Much slower.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

GOAL_HALF_WIDTH = 0.45            # the scene's goal; the three-player trial makes it bigger (goal_resize_hook, --goal-width)


@dataclass(frozen=True)
class KeeperCfg:
    line_off: float = 0.25        # keeper line this far in front of the goal line (m)
    radius: float = 0.10          # capsule radius (m): blocks 2 * (radius + ball radius) = 0.40 m of the 0.9 m mouth
    height: float = 1.2
    speed: float = 0.6            # m/s along its line while it takes position
    shot_speed: float = 0.0       # m/s once a shot is on its way
    delay: float = 0.25           # s
    max_s: float = 0.40           # stays within this of the goal middle
    react_speed: float = 0.3      # ball speed toward the goal (m/s) that counts as a shot
    claim_x: float = 0.4          # keeper's area: a ball that stops within claim_x of the goal line and claim_y of the goal
    claim_y: float = 0.6          #   middle is the keeper's (saved) - in the simulator and in the tree's model alike.
    #                               (v2 runs: 0.8 / 0.9; made smaller so a short kick that stops 0.4-0.8 m out can be
    #                               kicked again - chained kicks)


G1_KEEPER = KeeperCfg(radius=0.20, speed=0.25, delay=0.8)   # a G1 body is wider and its CFgen steps are slow (estimate)


def in_claim(cfg: KeeperCfg, ball_l):
    ball_l = np.asarray(ball_l, float)
    return (ball_l[..., 0] >= -cfg.claim_x) & (ball_l[..., 0] < 0.0) & (np.abs(ball_l[..., 1]) <= cfg.claim_y)


def is_shot(cfg: KeeperCfg, ball_l, v_l):
    return bool(v_l[0] > cfg.react_speed and ball_l[0] < -cfg.line_off)


class GoalFrame:
    def __init__(self, goal):
        self.g = np.asarray(goal[:2], float)
        self.yaw = float(goal[2])
        self.n = np.array([np.cos(self.yaw), np.sin(self.yaw)])       # into the net
        self.t = np.array([-self.n[1], self.n[0]])                    # along the goal line

    def local(self, p):
        d = np.asarray(p, float) - self.g
        return np.stack([d @ self.n, d @ self.t], -1)

    def local_v(self, v):
        v = np.asarray(v, float)
        return np.stack([v @ self.n, v @ self.t], -1)

    def world(self, xy):
        xy = np.asarray(xy, float)
        return self.g + xy[..., :1] * self.n + xy[..., 1:2] * self.t


def keeper_target(cfg: KeeperCfg, ball_l, v_l=None):
    """Where on its line (s) the keeper wants to be. ball_l, v_l: goal-frame (..., 2). Vectorised."""
    ball_l = np.asarray(ball_l, float)
    bx, by = ball_l[..., 0], ball_l[..., 1]
    xl = -cfg.line_off
    mu = xl / np.where(bx < xl - 1e-3, bx, -1e-3)                     # point of the ball -> goal-middle line at x = xl
    s = np.where(bx < xl - 1e-3, mu * by, by)
    if v_l is not None:
        v_l = np.asarray(v_l, float)
        vx, vy = v_l[..., 0], v_l[..., 1]
        shot = (vx > cfg.react_speed) & (bx < xl)
        s = np.where(shot, by + vy * (xl - bx) / np.where(shot, vx, 1.0), s)
    return np.clip(s, -cfg.max_s, cfg.max_s)


class KeeperBox:
    """Kinematic keeper: moves the mocap capsule of KeeperWorld every control tick."""
    kind = "box"

    def __init__(self, world, goal, cfg: KeeperCfg = KeeperCfg(), dt: float = 0.02):
        self.world, self.cfg, self.dt = world, cfg, float(dt)
        self.f = GoalFrame(goal)
        self.mid = int(world.m.body_mocapid[world.m.body("keeper").id])
        self.hist = deque(maxlen=max(1, int(round(cfg.delay / dt))) + 1)
        self.s = float(keeper_target(cfg, self.f.local(world.ball_xy)))
        self._place()

    def _place(self):
        p = self.f.world(np.array([-self.cfg.line_off, self.s]))
        self.world.d.mocap_pos[self.mid] = [p[0], p[1], self.cfg.height / 2]

    @property
    def xy(self):
        return self.world.d.mocap_pos[self.mid][:2].copy()

    def update(self):
        w = self.world
        self.hist.append((w.ball_xy, w.d.qvel[w.ball_dof:w.ball_dof + 2].copy()))
        b, v = self.hist[0]                                           # what it saw `delay` s ago
        bl, vl = self.f.local(b), self.f.local_v(v)
        tgt = float(keeper_target(self.cfg, bl, vl))
        step = (self.cfg.shot_speed if is_shot(self.cfg, bl, vl) else self.cfg.speed) * self.dt
        self.s += float(np.clip(tgt - self.s, -step, step))
        self._place()


class KeeperG1:
    """A third G1 in the goal: walks (scripted CFgen side steps) to the rule's spot when it is > 0.2 m away."""
    kind = "g1"

    def __init__(self, agent, goal, cfg: KeeperCfg = G1_KEEPER):
        self.agent, self.cfg = agent, cfg
        self.f = GoalFrame(goal)
        self.face = float(np.arctan2(-self.f.n[1], -self.f.n[0]))     # faces the field

    @property
    def xy(self):
        return self.agent.pelvis_xy

    @property
    def s(self):
        return float(self.f.local(self.xy)[1])

    def update(self):
        a, w = self.agent, self.agent.world
        if a.fell or a.busy():
            return
        tgt = float(keeper_target(self.cfg, self.f.local(w.ball_xy), self.f.local_v(w.d.qvel[w.ball_dof:w.ball_dof + 2])))
        if abs(tgt - self.s) > 0.2:
            a.walk_to(self.f.world(np.array([-self.cfg.line_off, tgt])), self.face, stand_s=0.3)


def goal_resize_hook(width: float = 1.8, height: float = 1.2):
    """MultiWorld spec_hook: scale the scene's goal (0.9 m wide, 0.75 m high) to width x height; posts stay as thick."""
    sw, sh = width / (2 * GOAL_HALF_WIDTH), height / 0.75

    def hook(spec):
        for g in spec.body("plane_2_holder").geoms:
            g.pos = [g.pos[0], g.pos[1] * sw, g.pos[2] * sh]
            g.size = [g.size[0], g.size[1] * sw if g.size[1] > 0.1 else g.size[1], g.size[2] * sh if g.size[2] > 0.1 else g.size[2]]
    return hook


def keeper_world_hook(goal, cfg: KeeperCfg = KeeperCfg()):
    """MultiWorld spec_hook: adds the mocap capsule 'keeper' (collides with ball and robots)."""
    import mujoco
    f = GoalFrame(goal)

    def hook(spec):
        p = f.world(np.array([-cfg.line_off, 0.0]))
        b = spec.worldbody.add_body(name="keeper", mocap=True, pos=[p[0], p[1], cfg.height / 2])
        b.add_geom(name="keeper_geom", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=[cfg.radius, cfg.height / 2 - cfg.radius, 0],
                   rgba=[0.95, 0.85, 0.1, 1.0], contype=1, conaffinity=1)
    return hook
