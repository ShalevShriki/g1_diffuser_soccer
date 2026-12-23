"""Closed-loop simulation of the multi-stage diffusion: it plans, the robot makes ONE touch, it plans again from the real
state, until the diffusion itself decides to kick. Tracking: CF-Track in MuJoCo. Needs a running ms_server.py.

Layouts are those of gen_dribble_kick.py (same seeds -> same ball, goal and distance), so its scripted rule is the baseline.
good = no fall, every tap touched the ball, strict kick within 45 deg of the goal.

    python g1_4d/sim_multistage.py --n 48 --workers 6 --thr 2 3 4 --out runs/ms_eval/ck80k.npz --video 6
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from multiprocessing.connection import Client

import numpy as np

ROOT = os.environ["G1_4D_ROOT"]
OC = os.path.join(ROOT, "OmniContact_sim2sim")
sys.path.insert(0, ROOT)
from g1_4d.gen_dribble import CONTROL_HZ, FIXED, TAP_RANGES  # noqa: E402,F401
from g1_4d.gen_dribble_kick import _commit, rest_point, start_stand  # noqa: E402


def ask(port, **q):
    import io
    buf = io.BytesIO()
    np.savez(buf, **q)
    with Client(("127.0.0.1", port), authkey=b"g1ms") as c:
        c.send_bytes(buf.getvalue())
        with np.load(io.BytesIO(c.recv_bytes()), allow_pickle=False) as z:
            return {k: z[k] for k in z.files}


GOAL_R = 0.45                                          # the ball counts as "at the goal" within this many m of the goal point


def goal_gap(path, v, goal):
    """Smallest distance of the ball to the goal point: on its way so far and on the way it will still roll."""
    path = np.asarray(path, np.float64).reshape(-1, 2)
    a, b = path[-1], rest_point(path[-1], v)
    s = np.clip(((goal - a) @ (b - a)) / max(float((b - a) @ (b - a)), 1e-9), 0.0, 1.0)
    return float(min(np.linalg.norm(path - goal, axis=1).min(), np.linalg.norm(a + s * (b - a) - goal)))


def layout(job):
    """ball, goal, direction: the same random numbers in the same order as gen_dribble_kick.run_job."""
    rng = np.random.default_rng(job["seed"])
    for lo, hi in TAP_RANGES.values():
        rng.integers(lo, hi + 1) if isinstance(lo, int) else rng.uniform(lo, hi)
    r0, th = rng.uniform(0.8, 1.5), rng.uniform(-np.pi, np.pi)
    ball = np.array([r0 * np.cos(th), r0 * np.sin(th)])
    phi = float(rng.uniform(-np.pi, np.pi))
    dist = job["thr"] + rng.uniform(0.3, job["extra"])
    if job.get("dist"):                               # the same start distance of the ball to the goal in every episode
        dist = job["dist"]
    if job.get("near"):                               # walk + kick only: the goal is already within the switching distance
        dist = 1.5 + (dist - job["thr"] - 0.3) / (job["extra"] - 0.3) * (job["thr"] - 1.6)
    return ball, ball + dist * np.array([np.cos(phi), np.sin(phi)]), phi


def run_job(job):
    os.chdir(OC)
    import mujoco
    import run_skill_omnicontact as rs
    from policy.omnicontact import dfu_state
    from policy.omnicontact.DFgen_direct import plan_to_reference

    from g1_4d.kick_outcome import KICK_MIN_SPEED, outcome
    thr = float(job["thr"])
    ball, target, phi = layout(job)
    argv = ["ms", "--reference-source", "CFgen", "--task", "kickball",
            "--init-pos", f"{ball[0]:.4f}", f"{ball[1]:.4f}", "--goal-pos", f"{target[0]:.4f}", f"{target[1]:.4f}",
            "--headless", "--disable-replan", "--seed", str(job["seed"] % (2**31)), "--ball-rolling-friction", "0.0175"]
    old, sys.argv = sys.argv, argv
    try:
        r = rs.OmniContactRunner(rs.parse_args())
        r._prepare_episode()
    finally:
        sys.argv = old
    m, d, pol = r.m, r.d, r.policy
    bid = m.body("ball").id
    gid = m.geom("ball_geom").id
    root = m.body("pelvis").rootid
    vadr = m.jnt_dofadr[m.body_jntadr[bid]]
    rfoot_bodies = {m.body(n).id for n in ("right_ankle_roll_link", "right_ankle_pitch_link")}

    ren = frames = None
    if job.get("video"):
        m.vis.global_.offwidth, m.vis.global_.offheight = 640, 480
        for g in range(m.ngeom):
            if (m.geom(g).name or "").startswith("ref_"):
                m.geom_rgba[g, 3] = 0.0
        ren = mujoco.Renderer(m, 480, 640)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.distance, cam.elevation, cam.azimuth = 4.2, -20.0, np.degrees(phi) + 90.0
        frames = []
    every = max(1, int(round(1.0 / (25.0 * m.opt.timestep))))    # the runner's physics step (0.005 s), not the xml's
    shadow = dict(qpos=[], ref=[], ball=[], plan=[], step=[]) if job.get("shadow") else None      # 25 Hz, for render_shadow.py

    log = []                      # one entry per plan
    states, pelvis, seg_of, cur = [], [], [], dict(f=[], p=[], v=[])
    keys = ("ref_base_pos", "ref_base_quat", "ref_left_ankle_future_pos", "ref_right_ankle_future_pos",
            "ref_contact", "dof_pos", "ref_phase")

    def close_segment():
        if cur["f"]:
            traj = {q: np.asarray(getattr(pol, q)).copy() for q in keys}
            states.append(dfu_state.full_states_from_reference(traj, np.array(cur["f"]), np.array(cur["p"]), np.array(cur["v"])))
            seg_of.extend([len(log) - 1] * len(cur["f"]))
            for q in cur.values():
                q.clear()
    act, ref_dof, why = 0, None, ""
    bump_at, touch_tick, path, goal_tick, standing = None, 0, [], None, False
    tick, fell, lost, minz, end_tick = 0, False, False, 9.0, None

    def ball_state():
        return d.xpos[bid][:2].copy(), d.qvel[vadr:vadr + 2].copy()

    def replan():
        nonlocal act, why, bump_at, touch_tick
        r._sync_state_cmd_from_mj()
        b, v = ball_state()
        rest = rest_point(b, v)
        fk = pol._get_fk_info()
        s = dfu_state.full_state_from_sim(pol.state_cmd, fk, ref_dof)
        s[11:13], s[14:16] = rest, 0.0
        far, aim = float(np.linalg.norm(target - rest)), target
        if job.get("carrot") and far > job["carrot"]:         # long dribble: show the planner a goal on the line, as far as it knows
            aim = rest + (target - rest) / far * job["carrot"]
        q = ask(job["port"], start=s, goal=aim, thr=job.get("tell_thr") or thr, act0=act, ball=rest)
        if "error" in q:
            why = "planner: " + str(q["error"])
            return False
        obj = np.r_[rest, pol.state_cmd.obj_pos[2]].astype(np.float32)
        traj, ty, inf = plan_to_reference(q["plan"], 10.0, pelvis_pos=np.asarray(fk["pelvis"]["pos"], np.float64).reshape(3),
                                          ball_pos=obj, goal_pos=np.r_[target, obj[2]].astype(np.float32),
                                          ball_quat=pol.state_cmd.obj_quat.copy())
        if traj is None:
            why = "decoder: " + str(inf.get("reason"))
            return False
        _commit(pol, traj, ty)
        act = int(q["act"])
        bump_at, touch_tick = None, 5 * int(q["touch"])
        log.append(dict(act=act, votes=float(q["votes"]), dist=float(np.linalg.norm(target - rest)), tick=tick, touches=[],
                        ball=rest.tolist(), plan10=q["plan10"], robot_ball=float(np.linalg.norm(s[:2] - rest))))
        if shadow is not None:
            log[-1]["_full"] = {c: q[c] for c in ("full10", "skip", "n_comp", "touch") if c in q}
        return True

    if not replan():
        return dict(ep_id=job["ep_id"], seed=job["seed"], thr=thr, outcome="rejected", why=why, n_taps=0)
    for k in range(int(240.0 / m.opt.timestep)):
        if k % r.control_decimation == 0:
            n_ref = len(pol.ref_left_wrist_pos)
            b_now, v_now = ball_state()
            path.append(b_now)
            if goal_tick is None and goal_gap(b_now, v_now, target) < GOAL_R and np.linalg.norm(v_now) > 0.1:
                goal_tick = tick
            if job.get("bump") and not standing and end_tick is None and len(log) < job["max_plans"]:
                if bump_at is None and pol.counter_step < touch_tick - 50 and np.linalg.norm(b_now - log[-1]["ball"]) > 0.08:
                    bump_at = tick                                    # the robot hit the ball long before the planned touch
                if bump_at is not None and tick - bump_at == 15:      # 0.3 s later the ball is free: plan again from here
                    log[-1]["bumped"] = True
                    close_segment()
                    if not replan():
                        break
                    n_ref = len(pol.ref_left_wrist_pos)
            if end_tick is None and pol.counter_step >= n_ref - 2:
                weak = act == 2 and max((float(np.hypot(*v[:2])) for v in cur["v"]), default=0.0) < KICK_MIN_SPEED
                again = weak and sum(p["act"] == 2 and not p.get("bumped") for p in log) < job.get("kick_tries", 1)     # kick again
                if job.get("until_goal"):                             # go on until the ball is at the goal
                    again = goal_gap(path, v_now, target) >= GOAL_R
                there = job.get("until_goal") and goal_gap(path, v_now, target) < GOAL_R
                if standing:                                          # upright and still: done
                    break
                if there or (act == 2 and not again) or len(log) >= job["max_plans"]:
                    close_segment()                                   # finish with a step into a normal stand, the controller stays on
                    r._sync_state_cmd_from_mj()
                    start_stand(pol)
                    standing = True
                else:
                    close_segment()
                    if not replan():
                        break
            if end_tick is not None and tick - end_tick > 25:
                break
            f = min(int(pol.counter_step), len(pol.ref_left_wrist_pos) - 1)
            ref_dof = np.asarray(pol.dof_pos, np.float32)[f]
            cur["f"].append(f)
            cur["p"].append(d.xpos[bid].copy())
            cur["v"].append(d.qvel[vadr:vadr + 3].copy())
            pelvis.append(d.qpos[:3].copy())
            if end_tick is None:
                r._run_policy_tick()
            tick += 1
            if act != 2 and not standing and np.linalg.norm(d.xpos[bid][:2] - d.qpos[:2]) > (5.0 if job.get("until_goal") else max(2.5, log[-1]["robot_ball"] + 1.0)):      # until the goal: just walk to it
                lost = True
                break
        d.ctrl[:] = r._pd_control()
        mujoco.mj_step(m, d)
        minz = min(minz, float(d.qpos[2]))
        if minz < 0.45:
            fell = True
            break
        for c in d.contact[:d.ncon]:
            if gid in (c.geom1, c.geom2):
                o = c.geom2 if c.geom1 == gid else c.geom1
                if m.body_rootid[m.geom_bodyid[o]] == root:
                    if not log[-1]["touches"] or log[-1]["touches"][-1] != tick:
                        log[-1]["touches"].append(tick)
                    break
        if shadow is not None and k % every == 0:            # the real pose and what the plan wants at this moment
            f = min(int(pol.counter_step), len(pol.ref_left_wrist_pos) - 1)
            shadow["qpos"].append(d.qpos.copy())
            shadow["ref"].append(np.r_[np.asarray(pol.ref_base_pos)[f], np.asarray(pol.ref_base_quat)[f], np.asarray(pol.dof_pos)[f]])
            shadow["ball"].append(log[-1]["plan10"][min(10 ** 6 if standing else f // 5, len(log[-1]["plan10"]) - 1), 2:4].copy())
            shadow["plan"].append(len(log) - 1)
            shadow["step"].append(f / 5.0)
        if frames is not None and k % every == 0:
            cam.lookat[:] = 0.5 * (d.qpos[:3] + d.xpos[bid]) + np.array([0, 0, 0.1])
            ren.update_scene(d, camera=cam)
            frames.append(ren.render().copy())
    close_segment()
    X, seg = np.concatenate(states).astype(np.float32), np.array(seg_of)
    taps, kick, tries = [], dict(outcome="none", kick_speed=0.0), []
    for i, p in enumerate(log):
        b0, b1 = np.array(p["ball"]), np.array(log[i + 1]["ball"]) if i + 1 < len(log) else X[-1, 11:13]
        u = (target - b0) / max(np.linalg.norm(target - b0), 1e-6)
        if p.get("bumped"):
            continue
        if p["act"] != 2:
            taps.append(dict(touched=bool(p["touches"]), moved=float(np.linalg.norm(b1 - b0)), along=float((b1 - b0) @ u)))
        else:
            q = np.flatnonzero(seg == i)
            t = [c - q[0] for c in p["touches"] if q[0] <= c <= q[-1]]
            y = X[q]
            kick = outcome(y, bool(t), t[0] if t else -1)
            if kick.get("kick_tick", -1) >= 0:
                k0 = kick["kick_tick"]
                v = y[min(len(y) - 1, k0 + 50), 11:13] - y[k0, 11:13]
                g = target - y[0, 11:13]
                kick["goal_err"] = float(np.degrees(abs(np.arctan2(v[0] * g[1] - v[1] * g[0], v @ g))))
            tries.append(dict(outcome=kick["outcome"], speed=float(kick["kick_speed"]), goal_err=float(kick.get("goal_err", 180.0))))
    sw = next((p["dist"] for p in log if p["act"] == 2), np.nan)
    touched = sum(t["touched"] for t in taps)
    good = not fell and not lost and touched == len(taps) and kick["outcome"] == "kick" and kick.get("goal_err", 180) <= 45
    out = dict(ep_id=job["ep_id"], seed=job["seed"], thr=thr, why=why, start_dist=float(np.linalg.norm(target - ball)),
               n_taps=len(taps), taps_touched=int(touched), taps=taps, switch_dist=float(sw), outcome=kick["outcome"],
               kick_speed=float(kick["kick_speed"]), goal_err=float(kick.get("goal_err", 180.0)), fell=fell, lost=lost,
               good=bool(good), min_goal_dist=float(np.linalg.norm(X[:, 11:13] - target, axis=1).min()), seconds=len(X) / 50,
               plans=[{k: v for k, v in p.items() if k not in ("plan10", "touches", "_full")} for p in log])
    gap = goal_gap(path, d.qvel[vadr:vadr + 2], target)
    out.update(goal_gap=gap, at_goal=bool(gap < GOAL_R and not fell), bumps=sum(bool(p.get("bumped")) for p in log),
               goal_seconds=None if goal_tick is None else goal_tick / 50)
    out["kicks"] = tries                              # one entry per try; outcome, kick_speed, goal_err, good = the last one
    out["_arrays"] = dict(states=X, pelvis_sim=np.array(pelvis, np.float32), seg=seg, plan10=[p["plan10"] for p in log])
    if shadow is not None:
        out["_arrays"]["shadow"] = dict({q: np.asarray(v, np.float32) for q, v in shadow.items()}, ball0=ball, goal=target, phi=phi,
                                        plans=[dict(p.get("_full", {}), act=p["act"], tick=p["tick"], touches=p["touches"]) for p in log])
    if frames is not None:
        out["frames"] = frames
    return out


def _safe(job):
    try:
        return run_job(job)
    except Exception:
        return dict(ep_id=job["ep_id"], error=traceback.format_exc())


def summary(name, q):
    n = len(q)
    c = lambda f: sum(bool(f(r)) for r in q)  # noqa: E731
    taps = [t for r in q for t in r.get("taps", [])]
    sw = [r["switch_dist"] for r in q if np.isfinite(r.get("switch_dist", np.nan))]
    k = [r for r in q if r["outcome"] == "kick"]
    md = lambda v: f"{np.median(v):.2f}" if len(v) else "-"  # noqa: E731
    return (f"{name}: {n} eps | reached the kick {len(sw)} at {md(sw)} m | taps {len(taps)}, touched "
            f"{np.mean([t['touched'] for t in taps]) if taps else 0:.0%}, {md([t['along'] for t in taps])} m toward the goal each | "
            f"kick stage: strict kick {len(k)}, touch {c(lambda r: r['outcome'] == 'touch')}, miss {c(lambda r: r['outcome'] == 'miss')} | "
            f"kick speed {md([r['kick_speed'] for r in k])} m/s, {md([r['goal_err'] for r in k])} deg off | fell {c(lambda r: r.get('fell'))} | "
            f"lost {c(lambda r: r.get('lost'))} | plan refused {c(lambda r: r.get('why'))} | GOOD {c(lambda r: r.get('good'))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--thr", type=float, nargs="+", default=[2.0, 3.0, 4.0])
    ap.add_argument("--extra", type=float, default=2.0)
    ap.add_argument("--near", action="store_true", help="walk + kick problems: goal 1.5 m .. thr from the ball, no dribble needed")
    ap.add_argument("--seed", type=int, default=77, help="not used by any training data")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-plans", type=int, default=9)
    ap.add_argument("--kick-tries", type=int, default=1, help="2: plan and kick once more when the ball did not leave (< 1.5 m/s)")
    ap.add_argument("--until-goal", action="store_true", help="after a kick that stops short of the goal: plan again and go on")
    ap.add_argument("--bump", action="store_true", help="plan again at once when the robot hits the ball long before the planned touch")
    ap.add_argument("--dist", type=float, default=0.0, help="start distance of the ball to the goal (m), the same in every episode")
    ap.add_argument("--carrot", type=float, default=0.0, help="when the goal is farther than this (m), show the planner a point this far on the way")
    ap.add_argument("--tell-thr", type=float, default=0.0, help="tell the planner this switching distance; the layouts stay those of --thr")
    ap.add_argument("--port", type=int, default=5571)
    ap.add_argument("--video", type=int, default=0)
    ap.add_argument("--shadow", type=int, default=0, help="record real pose + planned pose of the first N episodes (small files) for render_shadow.py")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    jobs = [dict(ep_id=i, seed=a.seed * 1000003 + i, thr=a.thr[i % len(a.thr)], extra=a.extra, port=a.port,
                 max_plans=a.max_plans, video=i < a.video, shadow=i < a.shadow, near=a.near, kick_tries=a.kick_tries,
                 dist=a.dist, carrot=a.carrot, until_goal=a.until_goal, bump=a.bump, tell_thr=a.tell_thr) for i in range(a.n)]
    from g1_4d.pool_batches import run_batched
    t0, res = time.time(), run_batched(_safe, jobs, out + ".parts", a.workers)
    ok = [r for r in res if "error" not in r]
    for r in res:
        if "error" in r:
            print(f"[ms_sim] ep {r['ep_id']} ERROR\n{r['error']}")
            continue
        print(f"[ms_sim] ep {r['ep_id']:3d} thr {r['thr']:.0f} good={r.get('good', False)!s:5s} taps {r.get('taps_touched', 0)}/{r['n_taps']} "
              f"switch {r.get('switch_dist', np.nan):.2f} m -> {r['outcome']} {r.get('kick_speed', 0):.2f} m/s {r.get('goal_err', 180):.0f} deg "
              f"fell={r.get('fell')} lost={r.get('lost')} {r['why']}", flush=True)
        fr = r.pop("frames", None)
        if fr:
            import imageio.v2 as imageio
            from g1_4d.render_gen_kick import caption
            txt = f"diffusion: {r['n_taps']} taps, kick decided at {r['switch_dist']:.1f} m (told {r['thr']:.0f} m) -> {r['outcome']} {r['kick_speed']:.1f} m/s"
            imageio.mimsave(f"{os.path.splitext(out)[0]}_ep{r['ep_id']:03d}_{'good' if r['good'] else 'bad'}.mp4",
                            [caption(f, txt) for f in fr], fps=25, macro_block_size=1)
    lines = [summary(f"thr {t:.0f}", [r for r in ok if r["thr"] == t]) for t in a.thr] + [summary("all", ok)]
    print("\n".join("[ms_sim] " + s for s in lines) + f"\n[ms_sim] {len(res) - len(ok)} errors, {time.time() - t0:.0f} s", flush=True)
    json.dump(dict(args=vars(a), summary=lines, rows=[{k: v for k, v in r.items() if k != "_arrays"} for r in ok]),
              open(os.path.splitext(out)[0] + ".json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
