"""One robot in the shared world = one UNMODIFIED single-robot OmniContactRunner + an index map.

Each RobotAgent owns a full single-robot stack, exactly as robot 0 runs alone:
    OmniContactRunner (its own single-robot MuJoCo scene, used only as the policy's view of the world)
      -> OmniContact policy: CF-Track ONNX, CFgen, DFgen_direct, PlannerClient (4D diffusion + MLP server)
The shared MultiWorld does the real physics. Every control tick the agent copies its robot and the ball
from the world into its private scene, in the robot's LOCAL frame, and lets the unchanged runner
compute the action; every physics step it copies the robot's joints and lets the unchanged
_pd_control compute the torques, which go to that robot's motors in the world.

Local frame: anchored on the robot's own pelvis (x, y, yaw) when a task starts (kick / walk). The
planners and the MLP were trained on problems with the robot at the origin facing +x; re-anchoring
makes every request from every robot look like that. Joint angles, body angular velocities and all
robot-relative observations are frame-free, so re-anchoring between tasks changes nothing for CF-Track.
"""
from __future__ import annotations

import os
import sys

import numpy as np

from g1multi import paths

paths.setup()
import mujoco  # noqa: E402

CONTROL_HZ = 50.0
FALL_Z = 0.45


# ---------- 2D rigid frames ----------
def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _qyaw(yaw):
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def yaw_of_quat(q):
    w, x, y, z = q
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def _rot(v, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


class Frame:
    """local -> world: p_w = R(yaw) p_l + t."""

    def __init__(self, x=0.0, y=0.0, yaw=0.0):
        self.t = np.array([x, y], np.float64)
        self.yaw = float(yaw)

    def to_local_xy(self, p):
        return _rot(np.asarray(p, np.float64)[:2] - self.t, -self.yaw)

    def to_world_xy(self, p):
        return _rot(np.asarray(p, np.float64)[:2], self.yaw) + self.t

    def free_to_local(self, qpos7, qvel6):
        q, v = np.array(qpos7, np.float64), np.array(qvel6, np.float64)
        q[:2] = self.to_local_xy(q[:2])
        q[3:7] = _qmul(_qyaw(-self.yaw), q[3:7])
        v[:2] = _rot(v[:2], -self.yaw)          # free joint: linear velocity in world axes,
        return q, v                              # angular velocity in body axes (frame-free)

    def free_to_world(self, qpos7, qvel6):
        q, v = np.array(qpos7, np.float64), np.array(qvel6, np.float64)
        q[:2] = self.to_world_xy(q[:2])
        q[3:7] = _qmul(_qyaw(self.yaw), q[3:7])
        v[:2] = _rot(v[:2], self.yaw)
        return q, v


# ---------- the single-robot runner, unchanged ----------
def build_runner(spec, seed: int = 0, rolling_friction: float | None = 0.0175):
    """An OmniContactRunner exactly as record_kick_dataset.py builds one (argv parsed by its own parser)."""
    old_cwd, old_argv = os.getcwd(), sys.argv
    argv = ["g1multi", "--reference-source", spec.reference_source, "--task", "kickball",
            "--init-pos", "1.0", "0.0", "--goal-pos", "3.0", "0.0", "--headless", "--disable-replan",
            "--no-reset-env", "--seed", str(int(seed) % (2**31))]
    if spec.policy:
        argv += ["--policy", spec.policy]
    if spec.reference_source == "Diffusion":
        argv += ["--dfu-mode", spec.dfu_mode, "--dfu-n-comp", str(spec.dfu_n_comp)]
        if spec.planner_addr:
            argv += ["--planner-addr", spec.planner_addr, "--planner-timeout", str(spec.planner_timeout)]
    if rolling_friction is not None:
        argv += ["--ball-rolling-friction", str(rolling_friction)]
    argv += list(spec.extra_args)
    try:
        os.chdir(paths.OC)
        import run_skill_omnicontact as rs
        sys.argv = argv
        return rs.OmniContactRunner(rs.parse_args())
    finally:
        sys.argv = old_argv
        os.chdir(old_cwd)


class RobotAgent:
    def __init__(self, spec, world, seed: int = 0, rolling_friction: float | None = 0.0175, runner=None):
        self.spec, self.world, self.name = spec, world, spec.name
        self.runner = runner if runner is not None else build_runner(spec, seed, rolling_friction)
        self.pol = self.runner.policy
        self.frame = Frame(spec.home_xy[0], spec.home_xy[1], spec.home_yaw)
        self._build_maps()
        self.task = "none"
        self.task_info = {}
        self.fell = False
        self.n_kicks = 0
        self._prev = None                     # world (qpos, qvel) before the last physics step

    # ----- index maps: private single-robot model <-> world -----
    def _build_maps(self):
        pm, wm, pre = self.runner.m, self.world.m, self.spec.prefix
        proot = pm.body("pelvis").id
        pq, wq, pv, wv = [], [], [], []
        for j in range(pm.njnt):
            if pm.body_rootid[pm.jnt_bodyid[j]] != proot:
                continue                                   # ball, ghost visuals: not this robot
            wj = wm.joint(pre + pm.joint(j).name).id
            if pm.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                self.p_root_q, self.w_root_q = int(pm.jnt_qposadr[j]), int(wm.jnt_qposadr[wj])
                self.p_root_v, self.w_root_v = int(pm.jnt_dofadr[j]), int(wm.jnt_dofadr[wj])
            else:
                pq.append(pm.jnt_qposadr[j]); wq.append(wm.jnt_qposadr[wj])
                pv.append(pm.jnt_dofadr[j]); wv.append(wm.jnt_dofadr[wj])
        self.p_jq, self.w_jq = np.array(pq), np.array(wq)
        self.p_jv, self.w_jv = np.array(pv), np.array(wv)
        self.w_act = np.array([wm.actuator(pre + pm.actuator(i).name).id for i in range(pm.nu)])
        bj = pm.joint("ball").id
        self.p_ball_q, self.p_ball_v = int(pm.jnt_qposadr[bj]), int(pm.jnt_dofadr[bj])
        self.w_pelvis = wm.body(pre + "pelvis").id

    # ----- world <-> private copies -----
    def _pull_robot(self):
        wd, pd = self.world.d, self.runner.d
        q, v = self.frame.free_to_local(wd.qpos[self.w_root_q:self.w_root_q + 7],
                                        wd.qvel[self.w_root_v:self.w_root_v + 6])
        pd.qpos[self.p_root_q:self.p_root_q + 7] = q
        pd.qvel[self.p_root_v:self.p_root_v + 6] = v
        pd.qpos[self.p_jq] = wd.qpos[self.w_jq]
        pd.qvel[self.p_jv] = wd.qvel[self.w_jv]

    def pull(self, forward: bool = True):
        """World -> this robot's private scene (robot + ball, local frame).

        forward=True also recomputes body poses, exactly as the single-robot loop leaves them: after
        mj_step, MjData's body poses (xpos/xquat, read by the policy) still belong to the state BEFORE the
        last integration step, while qpos/qvel are the new state. So the poses are computed from the
        world state saved before the last world step, then qpos/qvel are set to the current state.
        tests/test_equivalence.py: with this, a robot in the world matches the original run bit for bit."""
        w = self.world
        if forward:
            if self._prev is not None:
                cur = (w.d.qpos.copy(), w.d.qvel.copy())
                w.d.qpos[:], w.d.qvel[:] = self._prev
                self._copy_from_world()
                w.d.qpos[:], w.d.qvel[:] = cur
            else:
                self._copy_from_world()
            mujoco.mj_forward(self.runner.m, self.runner.d)
        self._copy_from_world()

    def _copy_from_world(self):
        self._pull_robot()
        w = self.world
        q, v = self.frame.free_to_local(w.d.qpos[w.ball_qpos:w.ball_qpos + 7], w.d.qvel[w.ball_dof:w.ball_dof + 6])
        self.runner.d.qpos[self.p_ball_q:self.p_ball_q + 7] = q
        self.runner.d.qvel[self.p_ball_v:self.p_ball_v + 6] = v

    def place_home(self):
        """Put the robot in the world at its home pose, in the runner's own initial pose (qpos0)."""
        pd, wd = self.runner.d, self.world.d
        self.frame = Frame(self.spec.home_xy[0], self.spec.home_xy[1], self.spec.home_yaw)
        q, v = self.frame.free_to_world(pd.qpos[self.p_root_q:self.p_root_q + 7], np.zeros(6))
        wd.qpos[self.w_root_q:self.w_root_q + 7] = q
        wd.qvel[self.w_root_v:self.w_root_v + 6] = v
        wd.qpos[self.w_jq] = pd.qpos[self.p_jq]
        wd.qvel[self.w_jv] = 0.0

    # ----- control (unchanged single-robot code does the work) -----
    def policy_tick(self):
        self.pull(forward=True)
        self.runner._run_policy_tick()
        if self.pelvis_z < FALL_Z:
            self.fell = True

    def apply_pd(self):
        """Call right before world.step(): also saves the pre-step state for pull()."""
        self._prev = (self.world.d.qpos.copy(), self.world.d.qvel.copy())
        self._pull_robot()
        self.world.d.ctrl[self.w_act] = self.runner._pd_control()

    # ----- world-frame state -----
    @property
    def pelvis_xy(self):
        return self.world.d.xpos[self.w_pelvis][:2].copy()

    @property
    def pelvis_z(self):
        return float(self.world.d.qpos[self.w_root_q + 2])

    @property
    def yaw(self):
        return yaw_of_quat(self.world.d.qpos[self.w_root_q + 3:self.w_root_q + 7])

    def busy(self) -> bool:
        ref = getattr(self.pol, "ref_left_wrist_pos", None)
        return ref is not None and int(self.pol.counter_step) < len(ref) - 1

    # ----- tasks (world-frame arguments) -----
    def _anchor_here(self):
        root = self.world.d.qpos[self.w_root_q:self.w_root_q + 7]
        self.frame = Frame(root[0], root[1], yaw_of_quat(root[3:7]))

    def _new_reference_flags(self):
        p = self.pol
        p.counter_step = 0
        p.success, p.switch_to_loco = "", False
        p.policy_output.success, p.policy_output.switch_to_loco = "", False

    def start(self):
        """First reference, like the single-robot episode start (policy.enter with a CFgen kick, so every
        policy field is initialised exactly as in a normal run), then replaced at once by standing still."""
        self._anchor_here()
        self.pull(forward=True)
        src = self.pol.reference_source
        self.pol.reference_source = "CFgen"                 # no planner call for this throw-away reference
        self.pol.goal_pos_override = np.array([3.0, 0.0, 0.1], np.float32)
        try:
            self.runner._prepare_episode()                  # reset_env is off: sync + policy.enter()
        finally:
            self.pol.reference_source = src
        self.stand(0.5)

    def kick(self, goal_xy_world, anchor: bool = True) -> dict:
        """Kick the ball toward goal_xy_world with this robot's own reference source (CFgen or the diffusion
        planner). Same code path as policy.enter(), without wiping CF-Track's observation history."""
        from policy.omnicontact.CFgen_reference import initialize_cfgen_reference
        from policy.omnicontact.DFgen_reference import initialize_diffusion_reference
        if anchor:
            self._anchor_here()
        self.pull(forward=True)
        self.runner._sync_state_cmd_from_mj()
        p = self.pol
        g = self.frame.to_local_xy(goal_xy_world)
        p.goal_pos_override = np.array([g[0], g[1], float(p.box_dims[2])], np.float32)
        p.goal_pos = p.goal_pos_override.copy()
        self._new_reference_flags()
        fk = p.kinematics.forward(p.state_cmd.q, p.state_cmd.base_pos, p.state_cmd.base_quat)
        fb0 = int(getattr(p, "dfu_fallbacks", 0))
        if p.reference_source == "Diffusion":
            initialize_diffusion_reference(p, fk)
        else:
            initialize_cfgen_reference(p, fk)
        self.n_kicks += 1
        used = p.reference_source
        if used == "Diffusion" and int(getattr(p, "dfu_fallbacks", 0)) > fb0:
            used = "CFgen (diffusion fallback: %s)" % dict(getattr(p, "dfu_last_info", {}) or {}).get("reason", "?")
        self.task = "kick"
        self.task_info = dict(goal=np.asarray(goal_xy_world, float).round(2).tolist(), source=used)
        return self.task_info

    def walk_to(self, xy_world, yaw_world, stand_s: float = 1.0) -> dict:
        """Walk to a pose (avoiding the ball) and stand. CFgen walking blocks, the same builder the peer's
        gen_walk.py uses; to be replaced by the learned multi-skill planner when it exists."""
        from g1_4d.gen_walk import build_leg
        from policy.omnicontact.CFgen_meta6_kickball import CfGenKickBall
        from policy.omnicontact.CFgen_reference import commit_cfgen_reference
        self._anchor_here()
        self.pull(forward=True)
        self.runner._sync_state_cmd_from_mj()
        p = self.pol
        fk = p._get_fk_info()
        gen = CfGenKickBall(pad=5)
        p.traj_generator = gen
        yaw_l = float(yaw_world) - self.frame.yaw
        traj = build_leg(gen, pelvis_pos=fk["pelvis"]["pos"], pelvis_quat=fk["pelvis"]["quat"],
                         target_xy=self.frame.to_local_xy(xy_world), target_yaw=yaw_l,
                         obj_pos=p.state_cmd.obj_pos.copy(), obj_quat=p.state_cmd.obj_quat.copy(),
                         box_half_dims=p.box_dims, stand_frames=max(1, int(stand_s * CONTROL_HZ)))
        commit_cfgen_reference(p, traj, yaw_l, p.goal_pos.copy())
        self._new_reference_flags()
        self.task = "walk"
        self.task_info = dict(target=np.asarray(xy_world, float).round(2).tolist(),
                              yaw_deg=round(float(np.degrees(yaw_world)), 1))
        return self.task_info

    def stand(self, seconds: float = 1.0) -> dict:
        info = self.walk_to(self.pelvis_xy, self.yaw, stand_s=seconds)
        self.task = "stand"
        return info
