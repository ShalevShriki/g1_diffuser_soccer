"""Videos of the closed loop with the planner's shadow: the real robot and ball, and on top, see-through, where the plan
wants them at the same moment. Right: a map from above with the plan (coloured by walk / dribble / kick), the part of the
plan that is thrown away when we plan again, and the real paths.

The shadow body is what the tracker is told: path and heading from the diffusion, the rest of the body from the MLP.
At every new plan the shadow starts again at the real robot.

    python g1_4d/sim_multistage.py --n 24 --shadow 24 --kick-tries 2 --port ... --out X.npz     (records, small files)
    python g1_4d/render_shadow.py X.npz --eps 0 8 --out runs/videos/...                          (omnicontact env)
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np

ROOT = os.environ.get("G1_4D_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OC = os.path.join(ROOT, "OmniContact_sim2sim")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(OC, "deploy_omnicontact"))
sys.path.insert(0, OC)
os.environ.setdefault("OMNICONTACT_ORT_THREADS", "1")
os.environ.setdefault("MUJOCO_GL", "egl")

W3, H, WM, FPS = 800, 720, 480, 25                      # 3D view, map, frames per second
STAGE = {0: ("walk", (31, 119, 190)), 1: ("dribble", (224, 150, 0)), 2: ("kick", (200, 40, 130))}
SHADOW, INK, MUTED = (0.15, 0.95, 1.0), (25, 25, 25), (110, 110, 110)


def font(size, bold=False):
    from PIL import ImageFont
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


class Map:
    """The view from above: goal direction up, same scale in both directions."""

    def __init__(self, s):
        self.s, self.g, u = s, s["goal"][:2], np.asarray(s["goal"][:2]) - s["ball0"][:2]
        u = u / np.linalg.norm(u)
        self.R = np.array([[u[1], -u[0]], [u[0], u[1]]])                  # goal direction -> up
        pts = [s["qpos"][:, :2], s["ball_real"]] + [p["full10"][:, :4].reshape(-1, 2) for p in s["plans"] if "full10" in p]
        q = np.concatenate([np.asarray(v).reshape(-1, 2) for v in pts]) @ self.R.T
        lo, hi = q.min(0) - 0.4, q.max(0) + 0.4
        self.box = (30, 160, WM - 30, H - 150)
        self.k = min((self.box[2] - self.box[0]) / (hi[0] - lo[0]), (self.box[3] - self.box[1]) / (hi[1] - lo[1]))
        self.c = 0.5 * (lo + hi)

    def px(self, p):
        q = (np.asarray(p, float).reshape(-1, 2) @ self.R.T - self.c) * self.k
        return [(0.5 * (self.box[0] + self.box[2]) + a, 0.5 * (self.box[1] + self.box[3]) - b) for a, b in q]

    def draw(self, i):
        from PIL import Image, ImageDraw
        s, im = self.s, Image.new("RGB", (WM, H), (255, 255, 255))
        dr = ImageDraw.Draw(im)
        n = int(s["plan"][i])
        p, act = s["plans"][n], s["plans"][n]["act"]
        x = p.get("full10")
        if x is not None:
            a, b = int(p["skip"]), int(p["skip"]) + int(s["exec_len"][n])
            pel, ball, stage = self.px(x[:, :2]), self.px(x[:, 2:4]), x[:, 7:10].argmax(1)
            for j in range(len(x) - 1):
                col = STAGE[int(stage[j])][1]
                if a <= j < b - 1:
                    dr.line([pel[j], pel[j + 1]], fill=col, width=5)
                    dr.line([ball[j], ball[j + 1]], fill=col, width=2)
                elif j >= b - 1 and j % 2 == 0:                           # planned, but we plan again before it
                    light = tuple(int(255 - 0.55 * (255 - v)) for v in col)
                    dr.line([pel[j], pel[j + 1]], fill=light, width=4)
                    dr.line([ball[j], ball[j + 1]], fill=light, width=2)
            q = pel[b - 1]
            dr.line([(q[0] - 8, q[1] - 8), (q[0] + 8, q[1] + 8)], fill=INK, width=2)
            dr.line([(q[0] - 8, q[1] + 8), (q[0] + 8, q[1] - 8)], fill=INK, width=2)
        dr.line(self.px(s["qpos"][:i + 1, :2]) * (2 if i == 0 else 1), fill=INK, width=2)
        dr.line(self.px(s["ball_real"][:i + 1]) * (2 if i == 0 else 1), fill=MUTED, width=2)
        g = self.px(self.g)[0]
        gx = min(max(g[0], 40), WM - 220)
        if g[1] >= 130:
            dr.rectangle([g[0] - 16, g[1] - 5, g[0] + 16, g[1] + 5], outline=INK, width=2)
            dr.text((g[0] + 22, g[1] - 9), "goal", fill=INK, font=font(15))
        else:                                                             # farther up than the map shows
            dr.polygon([(gx, 126), (gx - 8, 140), (gx + 8, 140)], fill=INK)
            dr.text((gx + 14, 124), f"goal, {np.linalg.norm(s['goal'][:2] - s['ball_real'][i]):.1f} m from the ball", fill=INK, font=font(14))
        sh = tuple(int(255 * v * 0.8) for v in SHADOW)
        for c, r, fill in ((s["ref"][i, :2], 9, sh), (s["qpos"][i, :2], 7, INK), (s["ball"][i], 7, sh), (s["ball_real"][i], 5, MUTED)):
            q = self.px(c)[0]
            dr.ellipse([q[0] - r, q[1] - r, q[0] + r, q[1] + r], fill=fill, outline=(255, 255, 255))
        new = i - int(np.flatnonzero(s["plan"] == n)[0]) < 20
        dr.rectangle([0, 0, WM, 40], fill=STAGE[act][1] if new else (235, 235, 235))
        what = "tap the ball" if act != 2 else "kick" if not any(q["act"] == 2 for q in s["plans"][:n]) else "kick again"
        dr.text((12, 8), f"{'NEW PLAN' if new else 'Plan'} {n + 1} of {len(s['plans'])}: {what}", fill=(255, 255, 255) if new else INK, font=font(19, True))
        if x is not None:
            k = int(p["n_comp"])
            dr.text((12, 50), f"planned {len(x) / 10:.1f} s in {k} part{'s' * (k > 1)}, used {s['exec_len'][n] / 10:.1f} s, then plan again"
                    if n + 1 < len(s["plans"]) else f"planned {len(x) / 10:.1f} s in {k} part{'s' * (k > 1)}, used {s['exec_len'][n] / 10:.1f} s, then stop",
                    fill=INK, font=font(15))
        dr.text((12, 76), f"robot away from its shadow: {100 * np.linalg.norm(s['ref'][i, :2] - s['qpos'][i, :2]):3.0f} cm", fill=INK, font=font(15))
        dr.text((12, 98), f"ball away from its shadow:  {100 * np.linalg.norm(s['ball'][i] - s['ball_real'][i]):3.0f} cm", fill=INK, font=font(15))
        y = H - 138
        for j, (name, col) in STAGE.items():
            dr.line([(14 + 130 * j, y + 9), (44 + 130 * j, y + 9)], fill=col, width=6)
            dr.text((50 + 130 * j, y), name, fill=INK, font=font(15))
        for j, (txt, col, w) in enumerate((("planned robot path (thick), planned ball path (thin)", STAGE[0][1], 4), ("pale: planned, thrown away (x = plan again here)", (190, 190, 190), 3),
                                           ("real robot path", INK, 2), ("real ball path", MUTED, 2))):
            yy = y + 26 + 22 * j
            dr.line([(14, yy + 9), (44, yy + 9)], fill=col, width=w)
            dr.text((50, yy), txt, fill=INK, font=font(14))
        return np.asarray(im)


def load(part):
    with open(part, "rb") as f:
        r = pickle.load(f)
    s = r["_arrays"]["shadow"]
    s["plan"] = s["plan"].astype(int)
    s["exec_len"] = [len(p) for p in r["_arrays"]["plan10"]]
    return r, s


def render(part, out):
    import imageio.v2 as imageio
    import mujoco
    import run_skill_omnicontact as rs
    from PIL import Image, ImageDraw
    os.chdir(OC)
    r, s = load(part)
    ball, goal = s["ball0"], s["goal"]
    old, sys.argv = sys.argv, ["ms", "--reference-source", "CFgen", "--task", "kickball", "--init-pos", f"{ball[0]:.4f}", f"{ball[1]:.4f}",
                               "--goal-pos", f"{goal[0]:.4f}", f"{goal[1]:.4f}", "--headless", "--disable-replan", "--seed", str(r["seed"] % (2**31))]
    try:
        run = rs.OmniContactRunner(rs.parse_args())
        run._prepare_episode()
    finally:
        sys.argv = old
    m, d = run.m, run.d
    for g in range(m.ngeom):
        if (m.geom(g).name or "").startswith("ref_"):
            m.geom_rgba[g, 3] = 0.0
    bid, root = m.body("ball").id, m.body("pelvis").rootid
    badr = m.jnt_qposadr[m.body_jntadr[bid]]
    s["ball_real"] = s["qpos"][:, badr:badr + 2]
    m.vis.global_.offwidth, m.vis.global_.offheight = W3, H
    ren, d2, opt, pert = mujoco.Renderer(m, H, W3), mujoco.MjData(m), mujoco.MjvOption(), mujoco.MjvPerturb()
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation, cam.azimuth = 3.9, -18.0, np.degrees(float(s["phi"])) + 90.0
    mp, frames = Map(s), []
    won = bool(r.get("at_goal", r["good"]))              # newer tests say whether the ball came to the goal; older ones only "good kick"
    end = f"{('BALL IN THE GOAL' if won else 'NO GOAL') if 'at_goal' in r else 'GOOD' if won else 'FAILED'}: " + ("robot fell" if r["fell"] else "ball lost" if r["lost"] else "a tap missed the ball" if r["taps_touched"] < r["n_taps"] else ", then ".join(
        f"{'kick' if k['outcome'] == 'kick' else 'weak kick'} {k['speed']:.1f} m/s" for k in r["kicks"]) or "no kick")
    look = None
    for i in range(len(s["qpos"])):
        d.qpos[:] = s["qpos"][i]
        d2.qpos[:] = s["qpos"][i]
        d2.qpos[:36] = s["ref"][i]                       # pelvis position, orientation, 29 joints
        d2.qpos[badr:badr + 2] = s["ball"][i]
        mujoco.mj_forward(m, d)
        mujoco.mj_forward(m, d2)
        want = 0.5 * (d.qpos[:3] + d.xpos[bid]) + np.array([0, 0, 0.1])
        look = want if look is None else look + 0.15 * (want - look)
        cam.lookat[:] = look
        ren.update_scene(d, camera=cam)
        scn, n0 = ren.scene, ren.scene.ngeom
        mujoco.mjv_addGeoms(m, d2, opt, pert, int(mujoco.mjtCatBit.mjCAT_DYNAMIC), scn)
        for j in range(n0, scn.ngeom):
            g = scn.geoms[j]
            own = g.objtype == mujoco.mjtObj.mjOBJ_GEOM and (m.body_rootid[m.geom_bodyid[g.objid]] == root or m.geom_bodyid[g.objid] == bid)
            g.matid = -1
            g.rgba[:] = (*SHADOW, 0.30 if own and g.rgba[3] > 0 else 0.0)
            g.category = int(mujoco.mjtCatBit.mjCAT_DECOR)                # no shadow on the floor, no reflection
        im = Image.fromarray(ren.render().copy())
        dr = ImageDraw.Draw(im)
        dr.rectangle([0, 0, W3, 34], fill=(0, 0, 0))
        dr.text((10, 7), "solid = simulated robot and ball,  light blue = what the planner wants", fill=(255, 255, 255), font=font(17, True))
        if i > len(s["qpos"]) - 30:
            dr.rectangle([0, H - 36, W3, H], fill=(20, 110, 50) if won else (150, 30, 30))
            dr.text((10, H - 29), end, fill=(255, 255, 255), font=font(18, True))
        frames.append(np.hstack([np.asarray(im), mp.draw(i)]))
    frames += [frames[-1]] * FPS
    imageio.mimsave(out, frames, fps=FPS, macro_block_size=1, quality=5)
    e = np.linalg.norm(s["ref"][:, :2] - s["qpos"][:, :2], axis=1)
    return f"{os.path.basename(out)}: {len(frames) / FPS:.0f} s, {len(s['plans'])} plans, {end}; robot - shadow median {100 * np.median(e):.0f} cm, max {100 * e.max():.0f} cm"


def _job(j):
    import traceback
    try:
        return render(*j)
    except Exception:
        return f"{j[0]} ERROR {traceback.format_exc()}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", help="the --out of sim_multistage.py (its .parts folder is read)")
    ap.add_argument("--eps", type=int, nargs="+", required=True)
    ap.add_argument("--out", required=True, help="folder")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out, parts = os.path.abspath(a.out), os.path.abspath(a.npz) + ".parts"
    os.makedirs(out, exist_ok=True)
    jobs = [(os.path.join(parts, f"{e:06d}.pkl"), os.path.join(out, f"shadow_ep{e:03d}.mp4")) for e in a.eps]
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(min(a.workers, len(jobs))) as pool:
        for line in pool.imap(_job, jobs, chunksize=1):
            print(line, flush=True)


if __name__ == "__main__":
    main()
