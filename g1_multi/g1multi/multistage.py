"""A robot that can walk -> dribble -> kick with the learned multi-stage diffusion (g1_4d_mlp/g1_4d/ms_server.py).

MultiStageAgent is RobotAgent plus one skill, `touch(goal, thr)`: ask the planner for the motion up to the NEXT touch of
the ball, from the real state, and track it. The diffusion decides whether that touch is a dribble tap or the kick. This
is `replan()` of g1_4d/sim_multistage.py for a robot in the shared world; the request, the decoder, the stand after a
kick and the prediction where a rolling ball stops are imported from there, not copied.
"""
from __future__ import annotations

import numpy as np

from g1multi.agent import RobotAgent

DRIBBLE, KICK = 1, 2
IDLE_BALL = np.array([3.0, -1.3])             # where a waiting robot's tracker sees the ball (robot frame, m)
BLEND_TICKS = 25                              # 0.5 s between the real ball and the idle one


class MultiStageAgent(RobotAgent):
    def __init__(self, spec, world, port: int, **kw):
        super().__init__(spec, world, **kw)
        self.port = int(port)
        self.act = 0                          # what the planner decided last: 0 nothing yet, 1 dribble, 2 kick
        self._ref_dof = None                  # last joint reference (the planner's start pose), as in sim_multistage
        self.waiting, self._w = False, 0.0    # see wait()

    def policy_tick(self):
        f = min(int(self.pol.counter_step), len(self.pol.ref_left_wrist_pos) - 1)
        self._ref_dof = np.asarray(self.pol.dof_pos, np.float32)[f]
        self._w = float(np.clip(self._w + (1 if self.waiting else -1) / BLEND_TICKS, 0.0, 1.0))
        super().policy_tick()

    def wait(self, at_once: bool = False):
        """This robot only stands until its next touch(). CF-Track sees the ball, and a robot that stands while ANOTHER
        robot moves the ball reacts to it: 24 deg lean and 2.3 m of shuffling in 25 s (our training data only has
        stands of 0.5-2.5 s). Shown a still ball at IDLE_BALL it stays within 4 deg. Only the tracker's view of a robot
        that is not playing is changed; the planner and the physics always use the real ball."""
        self.waiting = True
        if at_once:
            self._w = 1.0

    def _copy_from_world(self):
        super()._copy_from_world()
        if self._w > 0.0:
            q, v = self.runner.d.qpos, self.runner.d.qvel
            q[self.p_ball_q:self.p_ball_q + 2] += self._w * (IDLE_BALL - q[self.p_ball_q:self.p_ball_q + 2])
            v[self.p_ball_v:self.p_ball_v + 6] *= 1.0 - self._w

    def finished(self) -> bool:
        """The motion to the last touch is over (same test as sim_multistage)."""
        return int(self.pol.counter_step) >= len(self.pol.ref_left_wrist_pos) - 2

    def touch(self, goal_xy_world, thr: float = 2.0) -> dict:
        """Plan and start the next touch toward goal_xy_world; kick once the ball is about thr m from it.
        Returns dict(ok, act, votes, dist, ball, why). On ok=False the current reference is kept."""
        from g1_4d.gen_dribble_kick import _commit, rest_point
        from g1_4d.sim_multistage import ask
        from policy.omnicontact import dfu_state
        from policy.omnicontact.DFgen_direct import plan_to_reference
        w, p = self.world, self.pol
        rest_w = rest_point(w.ball_xy, w.d.qvel[w.ball_dof:w.ball_dof + 2])    # a rolling ball: where it will stop
        old_frame = self.frame
        self._anchor_here()
        self.pull(forward=True)
        self.runner._sync_state_cmd_from_mj()
        rest, goal = self.frame.to_local_xy(rest_w), self.frame.to_local_xy(goal_xy_world)
        fk = p._get_fk_info()
        s = dfu_state.full_state_from_sim(p.state_cmd, fk, self._ref_dof)
        s[11:13], s[14:16] = rest, 0.0
        out = dict(ok=False, act=self.act, dist=float(np.linalg.norm(goal - rest)), ball=rest_w.round(3).tolist(), why="")
        q = ask(self.port, start=s, goal=goal, thr=float(thr), act0=self.act, ball=rest)
        if "error" in q:
            out["why"] = "planner: " + str(q["error"])
        else:
            obj = np.r_[rest, p.state_cmd.obj_pos[2]].astype(np.float32)
            traj, yaw, inf = plan_to_reference(
                q["plan"], 10.0, pelvis_pos=np.asarray(fk["pelvis"]["pos"], np.float64).reshape(3), ball_pos=obj,
                goal_pos=np.r_[goal, obj[2]].astype(np.float32), ball_quat=p.state_cmd.obj_quat.copy())
            if traj is None:
                out["why"] = "decoder: " + str(inf.get("reason"))
            else:
                p.goal_pos = np.r_[goal, obj[2]].astype(np.float32)
                _commit(p, traj, yaw)
                self.act, self.waiting = int(q["act"]), False
                out.update(ok=True, act=self.act, votes=round(float(q["votes"]), 2))
        if not out["ok"]:
            self.frame = old_frame            # the running reference lives in the old frame
            return out
        self.task = "kick" if self.act == KICK else "dribble"
        self.task_info = dict(goal=np.asarray(goal_xy_world, float).round(2).tolist(), source="multi-stage diffusion")
        return out

    def settle(self):
        """Step into a normal stand (scripted CFgen step, g1_4d.gen_dribble_kick.start_stand): holding the last pose of
        a kick makes the robot fall."""
        from g1_4d.gen_dribble_kick import start_stand
        self._anchor_here()
        self.pull(forward=True)
        self.runner._sync_state_cmd_from_mj()
        start_stand(self.pol)
        self.task, self.act = "stand", 0
