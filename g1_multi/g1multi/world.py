"""The shared physics: one MuJoCo model with N G1 robots and one ball.

Built from the unchanged single-robot kick scene (robot 0 + ball + goal + ghost visuals) by attaching
N-1 more copies of g1_29dof.xml with MjSpec, each with its own name prefix ("r1_", "r2_", ...). Robots
collide with each other and with the ball (the G1 collision geoms keep their default contype 1 /
conaffinity 1). Nothing on disk is modified.
"""
from __future__ import annotations

import numpy as np

from g1multi import paths

paths.setup()
import mujoco  # noqa: E402


class _M:
    """Minimal holder so OmniContactRunner._set_ball_rolling_friction can be reused on our model."""

    def __init__(self, m):
        self.m = m


class MultiWorld:
    def __init__(self, specs, scene_xml: str = paths.KICK_SCENE, timestep: float = 0.002,
                 rolling_friction: float | None = 0.0175, goals=(), spec_hook=None):
        """goals: [(x, y, yaw), ...] goal frames (mouth at x, y; net behind it along yaw). The scene's own
        goal (mocap body plane_2_holder) is the first; more are copies of its geoms.
        spec_hook: optional f(spec) called just before compiling, to add bodies (tree trial: the keeper). None = as before."""
        spec = mujoco.MjSpec.from_file(scene_xml)
        src = spec.body("plane_2_holder")
        self.goal_bodies = ["plane_2_holder"]
        for i in range(1, len(goals)):
            b = spec.worldbody.add_body(name=f"goal_{i}", mocap=True)
            for g in src.geoms:
                b.add_geom(type=g.type, size=g.size, pos=g.pos, quat=g.quat, rgba=g.rgba,
                           contype=g.contype, conaffinity=g.conaffinity)
            self.goal_bodies.append(f"goal_{i}")
        for s in specs:
            if s.prefix:
                spec.attach(mujoco.MjSpec.from_file(paths.G1_XML), prefix=s.prefix,
                            frame=spec.worldbody.add_frame())
        if spec_hook is not None:
            spec_hook(spec)
        self.m = spec.compile()
        self.m.opt.timestep = timestep
        if rolling_friction is not None:      # same ball contact model as the single-robot runs
            from run_skill_omnicontact import OmniContactRunner
            OmniContactRunner._set_ball_rolling_friction(_M(self.m), float(rolling_friction))
        self.d = mujoco.MjData(self.m)
        self.goals = [tuple(map(float, g)) for g in goals]
        for name, (gx, gy, gyaw) in zip(self.goal_bodies, self.goals):
            mid = int(self.m.body_mocapid[self.m.body(name).id])
            self.d.mocap_pos[mid] = [gx, gy, 0.0]
            self.d.mocap_quat[mid] = [np.cos(gyaw / 2), 0, 0, np.sin(gyaw / 2)]
        try:                                   # the kick scene's table plane (mocap at 0.6 m): out of the way
            self.d.mocap_pos[int(self.m.body_mocapid[self.m.body("plane_1_holder").id])] = [0, 0, -5]
        except KeyError:
            pass
        self.ball_jnt = self.m.joint("ball").id
        self.ball_qpos = int(self.m.jnt_qposadr[self.ball_jnt])
        self.ball_dof = int(self.m.jnt_dofadr[self.ball_jnt])
        self.ball_geom = self.m.geom("ball_geom").id
        self.roots = {s.name: self.m.body(s.prefix + "pelvis").id for s in specs}
        self._root_to_name = {v: k for k, v in self.roots.items()}
        self.last_touch = None                # name of the robot that touched the ball last
        self.touch_events = []                # (sim step, robot name)
        self.step_count = 0
        self._last_contact_step = -10**9

    # ----- ball -----
    @property
    def ball_xy(self) -> np.ndarray:
        return self.d.qpos[self.ball_qpos:self.ball_qpos + 2].copy()

    @property
    def ball_speed(self) -> float:
        return float(np.linalg.norm(self.d.qvel[self.ball_dof:self.ball_dof + 2]))

    def place_ball(self, xy) -> None:
        r = float(self.m.geom_size[self.ball_geom, 0])
        self.d.qpos[self.ball_qpos:self.ball_qpos + 7] = [xy[0], xy[1], r, 1, 0, 0, 0]
        self.d.qvel[self.ball_dof:self.ball_dof + 6] = 0.0

    # ----- physics -----
    def step(self) -> None:
        mujoco.mj_step(self.m, self.d)
        self.step_count += 1
        for c in self.d.contact[:self.d.ncon]:
            if self.ball_geom in (c.geom1, c.geom2):
                other = c.geom2 if c.geom1 == self.ball_geom else c.geom1
                who = self._root_to_name.get(int(self.m.body_rootid[self.m.geom_bodyid[other]]))
                if who is not None:                 # a new touch = other robot, or 0.1 s without contact
                    if who != self.last_touch or self.step_count - self._last_contact_step > 50:
                        self.touch_events.append((self.step_count, who))
                    self.last_touch = who
                    self._last_contact_step = self.step_count

    def forward(self) -> None:
        mujoco.mj_forward(self.m, self.d)
