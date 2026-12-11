"""Record kick episodes (CFgen reference + CFtrack in MuJoCo) as a diffusion-planner dataset.

Each episode:
  * random ball position around the robot, random kick goal, random CFgen kick parameters;
  * CFtrack tracks the CFgen kick reference headless until the reference ends;
  * every 50 Hz control tick stores the 22D planner state (policy/omnicontact/dfu_state.py).

Output: one .npz in the OGBench-like layout comp_diffuser reads
(observations, actions, terminals) plus per-episode metadata (ep_*).

Example (small test set):
    python deploy_omnicontact/record_kick_dataset.py --n-episodes 20 --workers 8 \
        --out /path/to/g1soccer_kick_test.npz
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEPLOY = Path(__file__).resolve().parent

# CfGenKickBall.cfg entries randomised per episode: (default, relative spread)
KICK_PARAM_SPREAD = {
    "standoff": 0.30,
    "lateral": 0.30,
    "lift_z": 0.30,
    "strike_frames": 0.30,
    "follow_x": 0.30,
    "weight_shift": 0.30,
    "aim_degrees": 0.30,
}


KICK_SPREAD_SCALE = 1.0   # set by --kick-spread-scale (passed to workers through the job)


def _sample_episode(rng: np.random.Generator, robot_xy: np.ndarray, randomize_kick: bool, defaults: dict):
    r = rng.uniform(0.8, 2.5)
    th = rng.uniform(-np.pi, np.pi)
    ball = robot_xy + r * np.array([np.cos(th), np.sin(th)])
    dist = rng.uniform(1.5, 4.0)
    phi = rng.uniform(-np.pi, np.pi)
    goal = ball + dist * np.array([np.cos(phi), np.sin(phi)])
    kick = {}
    if randomize_kick:
        for key, spread in KICK_PARAM_SPREAD.items():
            base = float(defaults[key])
            spread = spread * KICK_SPREAD_SCALE
            val = base * rng.uniform(1.0 - spread, 1.0 + spread)
            kick[key] = int(round(val)) if isinstance(defaults[key], int) else float(val)
    return ball, goal, kick


class FixedPlan:
    """Planner stand-in that always returns the same plan (used by the decoder round-trip test)."""

    def __init__(self, plan, plan_hz=10.0):
        self._plan = np.asarray(plan, dtype=np.float32)
        self.last_plan_hz = float(plan_hz)

    def plan(self, start, goal, task):
        return self._plan


def run_episode(job: dict) -> dict:
    """job keys: ep_id, seed, task, randomize_kick, max_seconds, xml_path, policy,
    optional ball (2,), goal (2,), kick (dict), plan (H, 22) -> Diffusion reference source."""
    ep_id, seed, task = job["ep_id"], job["seed"], job["task"]
    randomize_kick, max_seconds = job["randomize_kick"], job["max_seconds"]
    xml_path, policy_name = job.get("xml_path"), job.get("policy")
    plan = job.get("plan")
    sys.path.insert(0, str(DEPLOY))
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    import mujoco
    import run_skill_omnicontact as rs
    from policy.omnicontact import CFgen_meta6_kickball as kickmod
    from policy.omnicontact import dfu_state

    global KICK_SPREAD_SCALE
    KICK_SPREAD_SCALE = float(job.get("kick_spread_scale", 1.0))
    rng = np.random.default_rng(seed)
    np.random.seed(seed % (2**32))

    # Probe the default robot position and kick parameters.
    defaults = dict(kickmod.CfGenKickBall(pad=30).cfg)
    robot_xy = np.zeros(2)
    ball, goal, kick = _sample_episode(rng, robot_xy, randomize_kick, defaults)
    if job.get("ball") is not None:
        ball = np.asarray(job["ball"], dtype=np.float64)
    if job.get("goal") is not None:
        goal = np.asarray(job["goal"], dtype=np.float64)
    if job.get("kick") is not None:
        kick = dict(job["kick"])
    if plan is not None:
        kick = {}  # the decoder must get its kick parameters from the plan only

    # Apply the sampled kick parameters to every CfGenKickBall created in this process.
    orig_init = kickmod.CfGenKickBall.__init__
    if not getattr(kickmod.CfGenKickBall, "_dfu_patched", False):
        def patched_init(self, *a, **kw):
            orig_init(self, *a, **kw)
            self.cfg.update(getattr(kickmod.CfGenKickBall, "_dfu_overrides", {}))
        kickmod.CfGenKickBall.__init__ = patched_init
        kickmod.CfGenKickBall._dfu_patched = True
    kickmod.CfGenKickBall._dfu_overrides = kick

    source = "Diffusion" if plan is not None else "CFgen"
    argv = ["record", "--reference-source", source, "--task", task,
            "--init-pos", f"{ball[0]:.4f}", f"{ball[1]:.4f}",
            "--goal-pos", f"{goal[0]:.4f}", f"{goal[1]:.4f}",
            "--headless", "--stop-when-done", "--disable-replan", "--seed", str(seed % (2**31))]
    if xml_path:
        argv += ["--xml-path", xml_path]
    if policy_name:
        argv += ["--policy", policy_name]
    if plan is not None:
        argv += ["--dfu-mode", job.get("dfu_mode", "direct")]
    if job.get("rolling_friction") is not None:
        argv += ["--ball-rolling-friction", str(job["rolling_friction"])]
    old_argv = sys.argv
    sys.argv = argv
    try:
        runner = rs.OmniContactRunner(rs.parse_args())
    finally:
        sys.argv = old_argv
    if plan is not None:
        runner.policy.dfu_planner = FixedPlan(plan, plan_hz=job.get("plan_hz", 10.0))
    runner._prepare_episode()
    m, d, pol = runner.m, runner.d, runner.policy
    dfu_info = {k: v for k, v in dict(getattr(pol, "dfu_last_info", {}) or {}).items() if k != "generator"}

    ball_bid = m.body("ball").id
    ball_gid = m.geom("ball_geom").id
    ball_dof = int(m.jnt_dofadr[m.body_jntadr[ball_bid]])
    robot_root = m.body("pelvis").rootid if m.body("pelvis") else 1

    n_ref = len(pol.ref_left_wrist_pos)
    frame_idx, ball_p, ball_v, pelvis_sim = [], [], [], []
    touched_by = set()
    first_contact_tick = -1
    max_steps = int(max_seconds / m.opt.timestep)
    tick = 0
    done = False
    for k in range(max_steps):
        if k % runner.control_decimation == 0:
            frame_idx.append(min(int(pol.counter_step), n_ref - 1))
            ball_p.append(d.xpos[ball_bid].copy())
            ball_v.append(d.qvel[ball_dof:ball_dof + 3].copy())
            pelvis_sim.append(d.qpos[:3].copy())
            runner._run_policy_tick()
            runner._handle_policy_tick_postprocess()
            tick += 1
            if runner._should_stop_when_done():
                done = True
                break
        d.ctrl[:] = runner._pd_control()
        mujoco.mj_step(m, d)
        for c in d.contact[:d.ncon]:
            if ball_gid in (c.geom1, c.geom2):
                other = c.geom2 if c.geom1 == ball_gid else c.geom1
                body = m.geom_bodyid[other]
                if m.body_rootid[body] == robot_root:
                    touched_by.add(m.body(body).name)
                    if first_contact_tick < 0:
                        first_contact_tick = tick

    traj = {k: getattr(pol, k) for k in (
        "ref_base_pos", "ref_base_quat", "ref_left_ankle_future_pos",
        "ref_right_ankle_future_pos", "ref_contact", "dof_pos", "ref_phase")}
    frame_idx = np.asarray(frame_idx)
    if job.get("state_format", "full") == "full":
        states = dfu_state.full_states_from_reference(traj, frame_idx, np.asarray(ball_p), np.asarray(ball_v))
    else:
        states = dfu_state.states_from_reference(traj, frame_idx, np.asarray(ball_p), np.asarray(ball_v))
    actions = np.asarray(traj["dof_pos"], dtype=np.float32)[frame_idx]
    pelvis_sim = np.asarray(pelvis_sim, dtype=np.float32)
    ball_start = np.asarray(ball_p[0], dtype=np.float32)
    ball_end = d.xpos[ball_bid].copy().astype(np.float32)
    return dict(
        ep_id=ep_id, seed=seed, states=states, actions=actions,
        ref_phase=np.asarray(traj["ref_phase"])[frame_idx].astype(np.int16),
        pelvis_sim=pelvis_sim,
        goal=np.asarray(goal, dtype=np.float32), ball_start=ball_start, ball_end=ball_end,
        ball_speed_end=float(np.linalg.norm(d.qvel[ball_dof:ball_dof + 2])),
        reference_done=done, fell=bool(pelvis_sim[:, 2].min() < 0.45),
        touched=bool(touched_by), touched_by=sorted(touched_by),
        first_contact_tick=first_contact_tick,
        kick_params=kick, ball_xy=np.asarray(ball, np.float32), dfu_info=dfu_info,
        dfu_fallbacks=int(getattr(pol, "dfu_fallbacks", 0)),
    )


def _safe_run(job):
    try:
        return run_episode(job)
    except Exception:
        return {"ep_id": job["ep_id"], "error": traceback.format_exc()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-episodes", type=int, default=20)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task", default="kickball", choices=["kickball"])
    ap.add_argument("--no-randomize-kick", action="store_true")
    ap.add_argument("--max-seconds", type=float, default=25.0)
    ap.add_argument("--xml-path", default=None)
    ap.add_argument("--policy", default=None, help="ONNX file name under policy/omnicontact/model/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--kick-spread-scale", type=float, default=1.0,
                    help="scale the random kick-parameter spreads (1.0 = +-30%%; 0.5 = +-15%%)")
    ap.add_argument("--rolling-friction", type=float, default=None,
                    help="ball rolling friction (0.0175 matches the human recordings); default: scene as is")
    ap.add_argument("--state-format", default="full", choices=["full", "22"],
                    help="full = 53D whole-body state (22D + pelvis roll/pitch + 29 joints); 22 = the old 22D state")
    args = ap.parse_args()

    jobs = [dict(ep_id=i, seed=args.seed * 100003 + i, task=args.task,
                 randomize_kick=not args.no_randomize_kick, max_seconds=args.max_seconds,
                 xml_path=args.xml_path, policy=args.policy, state_format=args.state_format,
                 kick_spread_scale=args.kick_spread_scale, rolling_friction=args.rolling_friction)
            for i in range(args.n_episodes)]
    t0 = time.time()
    from robust_pool import load_parts, run_jobs
    parts = os.path.expanduser(args.out) + ".parts"      # one file per finished episode; reruns resume
    keys = [f"{j['ep_id']:05d}" for j in jobs]
    for k, n_all, res in run_jobs(_safe_run, jobs, keys, parts, args.workers):
        if "error" in res:
            print(f"[record] episode {res['ep_id']} FAILED:\n{res['error']}", flush=True)
            continue
        print(f"[record] {k}/{n_all} ep {res['ep_id']:5d} | T={len(res['states']):4d} | touched={res['touched']} "
              f"| fell={res['fell']} | done={res['reference_done']} | {time.time() - t0:6.1f}s", flush=True)
    results = [r for r in load_parts(parts, keys) if "error" not in r]
    if not results:
        raise SystemExit("[record] no successful episodes")
    results.sort(key=lambda r: r["ep_id"])
    save_dataset(args.out, results)
    n = len(results)
    print(f"[record] saved {n} episodes to {args.out} | touched {sum(r['touched'] for r in results)}/{n} "
          f"| fell {sum(r['fell'] for r in results)}/{n} | {time.time() - t0:.1f}s")


def save_dataset(out_path: str, results: list) -> None:
    sys.path.insert(0, str(ROOT))
    from policy.omnicontact import dfu_state

    lengths = np.array([len(r["states"]) for r in results], dtype=np.int64)
    terminals = np.zeros(int(lengths.sum()), dtype=bool)
    terminals[np.cumsum(lengths) - 1] = True
    param_keys = sorted(KICK_PARAM_SPREAD)
    out = dict(
        observations=np.concatenate([r["states"] for r in results]).astype(np.float32),
        actions=np.concatenate([r["actions"] for r in results]).astype(np.float32),
        terminals=terminals,
        ref_phase=np.concatenate([r["ref_phase"] for r in results]),
        pelvis_sim=np.concatenate([r["pelvis_sim"] for r in results]),
        ep_length=lengths,
        ep_seed=np.array([r["seed"] for r in results], dtype=np.int64),
        ep_goal=np.stack([r["goal"] for r in results]),
        ep_ball_start=np.stack([r["ball_start"] for r in results]),
        ep_ball_end=np.stack([r["ball_end"] for r in results]),
        ep_ball_speed_end=np.array([r["ball_speed_end"] for r in results], dtype=np.float32),
        ep_reference_done=np.array([r["reference_done"] for r in results]),
        ep_fell=np.array([r["fell"] for r in results]),
        ep_touched=np.array([r["touched"] for r in results]),
        ep_first_contact_tick=np.array([r["first_contact_tick"] for r in results], dtype=np.int64),
        ep_kick_params=np.array([[r["kick_params"].get(k, np.nan) for k in param_keys] for r in results],
                                dtype=np.float32),
        kick_param_names=np.array(param_keys),
        state_names=np.array(list(dfu_state.STATE_NAMES) + (
            ["pelvis_roll", "pelvis_pitch"] + [f"dof_{i}" for i in range(dfu_state.N_DOF)]
            if results[0]["states"].shape[1] == dfu_state.FULL_STATE_DIM else [])),
        control_hz=np.float32(dfu_state.CONTROL_HZ),
        frame_skip=np.int64(dfu_state.FRAME_SKIP),
    )
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **out)


if __name__ == "__main__":
    main()
