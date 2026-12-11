"""Build OmniContact NPZmotion clips from a pose sequence, and the transforms used to make new
kick data: left/right mirroring, ball lying still, time warping, CFgen recordings -> clips.

A clip is the dict NPZmotion_reference / record_hf_kicks.run_job read (50 Hz): joint_pos (lab
order), body_pos_w / body_quat_w (39 bodies), velocities, object_*, ee_*, contact_info (T,4,1)
[left ankle, right ankle, left wrist, right wrist], table*_pos_w.

The 39 clip bodies were matched to the MuJoCo G1 model by forward kinematics on HF clips
(CLIP_BODIES below: every body CF-Track uses, 0 pelvis, 11 torso, 25/26 ankle roll links,
37/38 palms, matches exactly; 1, 14, 15, 16, 18 are extra frames that nothing reads and get the
nearest model body). Rebuilding a clip from (base pose, joints) by FK is therefore exact for
CF-Track.

Pose sequence ("pose"): dict of arrays at 50 Hz
    base_p (T,3), base_q (T,4) wxyz, dof (T,29) MuJoCo joint order,
    ball_p (T,3), ball_q (T,4), contact (T,4) in [0,1]
"""
from __future__ import annotations

import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OC = os.path.join(ROOT, "OmniContact_sim2sim")
G1_XML = os.path.join(OC, "g1_description", "g1_29dof.xml")
CONTROL_HZ = 50.0
BALL_RADIUS = 0.1

LAB2MJ = np.array([0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18, 2, 5, 8, 11, 15, 19, 21, 23, 25, 27,
                   12, 16, 20, 22, 24, 26, 28])
MJ2LAB = np.array([0, 6, 12, 1, 7, 13, 2, 8, 14, 3, 9, 15, 22, 4, 10, 16, 23, 5, 11, 17, 24, 18,
                   25, 19, 26, 20, 27, 21, 28])

CLIP_BODIES = ["pelvis", "pelvis", "left_hip_pitch_link", "pelvis", "right_hip_pitch_link", "waist_yaw_link",
               "left_hip_roll_link", "right_hip_roll_link", "waist_roll_link", "left_hip_yaw_link",
               "right_hip_yaw_link", "torso_link", "left_knee_link", "right_knee_link", "mid360_link",
               "waist_yaw_link", "torso_link", "left_shoulder_pitch_link", "waist_yaw_link", "mid360_link",
               "right_shoulder_pitch_link", "left_ankle_pitch_link", "right_ankle_pitch_link",
               "left_shoulder_roll_link", "right_shoulder_roll_link", "left_ankle_roll_link",
               "right_ankle_roll_link", "left_shoulder_yaw_link", "right_shoulder_yaw_link", "left_elbow_link",
               "right_elbow_link", "left_wrist_roll_link", "right_wrist_roll_link", "left_wrist_pitch_link",
               "right_wrist_pitch_link", "left_wrist_yaw_link", "right_wrist_yaw_link", "left_palm_link",
               "right_palm_link"]
EE_FROM_CLIP_BODY = [37, 38, 25, 26, 19]       # ee_pos_w rows = these clip bodies (checked on HF clips)


class _FK:
    _inst = None

    def __init__(self):
        import mujoco
        self.mj = mujoco
        self.m = mujoco.MjModel.from_xml_path(G1_XML)
        self.d = mujoco.MjData(self.m)
        self.bid = np.array([self.m.body(n).id for n in CLIP_BODIES])
        jn = [self.m.joint(i).name for i in range(1, self.m.njnt)]
        self.joint_names = jn
        idx = {n: i for i, n in enumerate(jn)}
        self.mirror_perm = np.array([idx[n.replace("left_", "@").replace("right_", "left_").replace("@", "right_")]
                                     for n in jn])
        self.mirror_sign = np.array([-1.0 if ("roll" in n or "yaw" in n) else 1.0 for n in jn])

    @classmethod
    def get(cls):
        if cls._inst is None:
            cls._inst = _FK()
        return cls._inst

    def bodies(self, base_p, base_q, dof):
        T = len(dof)
        P = np.zeros((T, len(self.bid), 3))
        Q = np.zeros((T, len(self.bid), 4))
        for t in range(T):
            self.d.qpos[:3] = base_p[t]
            self.d.qpos[3:7] = base_q[t]
            self.d.qpos[7:36] = dof[t]
            self.mj.mj_kinematics(self.m, self.d)
            P[t] = self.d.xpos[self.bid]
            Q[t] = self.d.xquat[self.bid]
        return P, Q


def _hemi(q):
    q = np.array(q, np.float64)
    for i in range(1, len(q)):
        flip = np.sum(q[i] * q[i - 1], axis=-1) < 0
        q[i][flip] *= -1
    return q


def _ang_vel(q, hz):
    """World angular velocity (T, ..., 3) from wxyz quats by finite difference."""
    q = _hemi(q)
    dq = np.gradient(q, 1.0 / hz, axis=0)
    w, x, y, z = np.moveaxis(q, -1, 0)
    # omega_world = 2 * dq * conj(q)  (vector part)
    dw, dx, dy, dz = np.moveaxis(dq, -1, 0)
    ox = 2 * (-dw * x + dx * w - dy * z + dz * y)
    oy = 2 * (-dw * y + dx * z + dy * w - dz * x)
    oz = 2 * (-dw * z - dx * y + dy * x + dz * w)
    return np.stack([ox, oy, oz], -1)


def clip_from_pose(pose: dict, hz: float = CONTROL_HZ) -> dict:
    fk = _FK.get()
    base_p, base_q, dof = (np.asarray(pose[k], np.float64) for k in ("base_p", "base_q", "dof"))
    T = len(dof)
    P, Q = fk.bodies(base_p, base_q, dof)
    ball_p = np.asarray(pose["ball_p"], np.float64)
    ball_q = np.asarray(pose.get("ball_q", np.tile([1.0, 0, 0, 0], (T, 1))), np.float64)
    jp = dof[:, MJ2LAB]
    out = dict(
        fps=np.array([int(hz)]),
        joint_pos=jp, joint_vel=np.gradient(jp, 1.0 / hz, axis=0),
        body_pos_w=P, body_quat_w=Q,
        body_lin_vel_w=np.gradient(P, 1.0 / hz, axis=0), body_ang_vel_w=_ang_vel(Q, hz),
        object_pos_w=ball_p, object_quat_w=ball_q,
        object_lin_vel_w=np.asarray(pose["ball_v"], np.float64) if "ball_v" in pose else np.gradient(ball_p, 1.0 / hz, axis=0),
        object_ang_vel_w=_ang_vel(ball_q, hz),
        ee_pos_w=P[:, EE_FROM_CLIP_BODY], ee_quat_w=Q[:, EE_FROM_CLIP_BODY],
        contact_info=(np.asarray(pose["contact"]) > 0.5).astype(np.float32)[:, :, None],
    )
    far = np.tile([[0.0, 0.0, -10.0]], (T, 1))
    out["table1_pos_w"], out["table2_pos_w"] = far, far.copy()
    return {k: (np.asarray(v, np.float32) if k != "fps" else v) for k, v in out.items()}


def pose_from_clip(clip: dict) -> dict:
    """Inverse of clip_from_pose (keeps the clip's own ball velocity)."""
    return dict(base_p=clip["body_pos_w"][:, 0], base_q=clip["body_quat_w"][:, 0],
                dof=np.asarray(clip["joint_pos"])[:, LAB2MJ], ball_p=clip["object_pos_w"],
                ball_q=clip["object_quat_w"], ball_v=clip["object_lin_vel_w"],
                contact=np.asarray(clip["contact_info"]).reshape(len(clip["joint_pos"]), -1))


# ------------------------------------------------------------------------------- transforms
def mirror_pose(pose: dict) -> dict:
    """Reflect across the world x-z plane (y -> -y) and swap left/right."""
    fk = _FK.get()
    M = np.array([1.0, -1.0, 1.0])
    qm = lambda q: np.asarray(q) * np.array([1.0, -1.0, 1.0, -1.0])
    out = dict(base_p=np.asarray(pose["base_p"]) * M, base_q=qm(pose["base_q"]),
               dof=np.asarray(pose["dof"])[:, fk.mirror_perm] * fk.mirror_sign,
               ball_p=np.asarray(pose["ball_p"]) * M, ball_q=qm(pose["ball_q"]),
               contact=np.asarray(pose["contact"])[:, [1, 0, 3, 2]])
    if "ball_v" in pose:
        out["ball_v"] = np.asarray(pose["ball_v"]) * M
    return out


def first_foot_contact(pose: dict) -> int:
    h = np.flatnonzero(np.asarray(pose["contact"])[:, :2].max(1) > 0.5)
    return int(h[0]) if len(h) else -1


def still_ball_pose(pose: dict) -> dict:
    """Ball lying still where the foot first meets it, from the start until that contact."""
    k = first_foot_contact(pose)
    if k <= 0:
        return dict(pose)
    out = {k_: np.array(v, copy=True) for k_, v in pose.items()}
    out["ball_p"][:k] = out["ball_p"][k]
    out["ball_p"][:k, 2] = BALL_RADIUS
    out["ball_q"][:k] = out["ball_q"][k]
    v = out.get("ball_v", np.gradient(out["ball_p"], 1.0 / CONTROL_HZ, axis=0))
    v[:k] = 0.0
    out["ball_v"] = v
    return out


def time_warp_pose(pose: dict, speed: float, hz: float = CONTROL_HZ) -> dict:
    """Play the motion `speed` times faster (speed < 1 = slower). Contacts keep their 50 Hz grid."""
    T = len(pose["dof"])
    t_src = np.arange(T) / hz
    t_dst = np.arange(0.0, t_src[-1] / speed + 1e-9, 1.0 / hz) * speed
    lin = lambda x: np.stack([np.interp(t_dst, t_src, c) for c in np.asarray(x, np.float64).reshape(T, -1).T], 1)
    def quat(q):
        q = _hemi(np.asarray(q, np.float64))
        o = lin(q)
        return o / np.linalg.norm(o, axis=-1, keepdims=True)
    out = dict(base_p=lin(pose["base_p"]), base_q=quat(pose["base_q"]), dof=lin(pose["dof"]),
               ball_p=lin(pose["ball_p"]), ball_q=quat(pose["ball_q"]),
               contact=(lin(pose["contact"]) > 0.5).astype(np.float32))
    if "ball_v" in pose:
        out["ball_v"] = lin(pose["ball_v"]) * speed
    return out


def pose_from_states53(x: np.ndarray, hz: float = CONTROL_HZ) -> dict:
    """A recorded 53D episode (50 Hz, e.g. a CFgen kick) -> pose sequence."""
    from g1_4d.expander import quat_from_yaw_rp
    x = np.asarray(x, np.float64)
    T = len(x)
    yaw = np.arctan2(x[:, 4], x[:, 3])
    contact = np.zeros((T, 4))
    contact[:, 0], contact[:, 1] = x[:, 16], x[:, 17]
    return dict(base_p=x[:, [0, 1, 2]], base_q=quat_from_yaw_rp(yaw, x[:, 22], x[:, 23]), dof=x[:, 24:53],
                ball_p=x[:, 11:14], ball_q=np.tile([1.0, 0, 0, 0], (T, 1)),
                ball_v=np.c_[x[:, 14:16], np.zeros(T)], contact=contact)
