"""Video of a saved three-player run (tree/run.py): replays the recorded poses (nothing is simulated again), with the
tree's decision as a caption and a small top view (robots, ball, keeper, goal, the point the playing robot was sent to).

    python -m g1multi.tree.render runs/tree/tree_box/run_003.npz [--out x.mp4] [--speed 1.5]
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from g1multi import paths

COLORS = [(0.15, 0.45, 0.95), (0.95, 0.40, 0.12), (0.95, 0.85, 0.10)]     # attacker 1 blue, attacker 2 orange, keeper yellow
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def paint(m, roots):
    for g in range(m.ngeom):
        body = m.body(m.geom_bodyid[g]).name or ""
        name = m.geom(g).name or ""
        if name.startswith("ref_") or "ghost" in name or "ghost" in body:
            m.geom_rgba[g, 3] = 0.0
            continue
        k = roots.get(m.body(m.body_rootid[m.geom_bodyid[g]]).name)
        if k is not None and m.geom_rgba[g, :3].mean() > 0.4:
            m.geom_rgba[g, :3] = 0.35 * m.geom_rgba[g, :3] + 0.65 * np.array(COLORS[k])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--out", default="")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--size", type=int, nargs=2, default=[1280, 720])
    a = ap.parse_args()
    paths.setup()
    import imageio.v2 as imageio
    import mujoco
    from PIL import Image, ImageDraw, ImageFont
    from g1multi.tree.actions import Action, request  # noqa: F401
    from g1multi.tree.run import build
    z = np.load(a.run)
    res, job = json.loads(str(z["result"])), json.loads(str(z["job"]))
    dec = json.loads(str(z["decisions"]))
    Q, K, info = z["qpos"].astype(np.float64), z["keeper_xy"], z["info"]
    L, specs, world, model, kcfg = build(int(z["seed"]), job["keeper"], job["n_attackers"], None,
                                         job.get("goal_width", 0.9), job.get("goal_height", 0.75))      # runs before v4: scene goal
    m, d = world.m, world.d
    roots = {s.prefix + "pelvis": k for k, s in enumerate(specs)}
    if job["keeper"] == "g1":
        roots[specs[-1].prefix + "pelvis"] = 2
    paint(m, roots)
    w, h = a.size
    m.vis.global_.offwidth, m.vis.global_.offheight = w, h
    ren = mujoco.Renderer(m, h, w)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation, cam.distance = 90.0, -30.0, 6.8
    cam.lookat[:] = [2.6, 0.0, 0.4]
    kid = int(m.body_mocapid[m.body("keeper").id]) if job["keeper"] == "box" else None
    rq = [int(m.jnt_qposadr[m.joint(s.prefix + "floating_base_joint").id]) for s in specs]
    b = world.ball_qpos
    big, small = ImageFont.truetype(FONT, h // 24), ImageFont.truetype(FONT, h // 42)
    gx, gy = L["goal"][:2]
    out = a.out or os.path.splitext(a.run)[0] + ".mp4"
    wr = imageio.get_writer(out, fps=25, macro_block_size=8, quality=8)
    idx = np.arange(0, len(Q), a.speed).astype(int)
    S, X0, Y0 = 34.0, 20, h // 7                                         # top view: pixels per metre, corner
    to_px = lambda p: (X0 + (p[0] + 1.0) * S, Y0 + (3.0 - p[1]) * S)    # noqa: E731
    for i in idx:
        t = i / 25.0
        d.qpos[:] = Q[i]
        if kid is not None:
            d.mocap_pos[kid][:2] = K[i]
        mujoco.mj_forward(m, d)
        ren.update_scene(d, camera=cam)
        im = Image.fromarray(ren.render())
        dr = ImageDraw.Draw(im, "RGBA")
        cur = [x for x in dec if x["t"] <= t + 1e-6]
        txt = res["result"] if info[i][4] else (f"{cur[-1]['robot']}: {cur[-1]['action']}" if cur else "")
        if info[i][4] and res["result"] == "GOAL":
            txt = "GOAL!"
        sub = ""
        if cur and not info[i][4] and cur[-1].get("tree", {}).get("top"):
            top = cur[-1]["tree"]["top"][0]
            sub = f"tree plan: {' > '.join(top['plan'])}   (model: P_goal {top['p_goal']:.2f}, {cur[-1]['tree']['edges']} edges, {cur[-1]['tree']['ms']:.0f} ms)"
        elif cur and cur[-1].get("tree", {}).get("rule"):
            sub = f"{dict(rule='fixed rule', chain='chain rule').get(job['planner'], 'rule')}: " + cur[-1]["tree"]["rule"]
        tw = dr.textlength(txt, font=big)
        dr.rounded_rectangle([w / 2 - tw / 2 - 20, 18, w / 2 + tw / 2 + 20, 18 + h // 14], 12, fill=(0, 0, 0, 165))
        dr.text((w / 2 - tw / 2, 24), txt, font=big, fill=(255, 215, 60) if txt == "GOAL!" else (240, 240, 240))
        if sub:
            sw = dr.textlength(sub, font=small)
            dr.rectangle([w / 2 - sw / 2 - 10, 26 + h // 14, w / 2 + sw / 2 + 10, 30 + h // 14 + h // 36], fill=(0, 0, 0, 140))
            dr.text((w / 2 - sw / 2, 27 + h // 14), sub, font=small, fill=(230, 230, 230))
        # top view
        dr.rectangle([*to_px((-1.0, 3.0)), *to_px((5.6, -3.0))], fill=(30, 90, 40, 170), outline=(255, 255, 255, 200))
        hw = model.f.half_w
        dr.line([to_px((gx, gy - hw)), to_px((gx, gy + hw))], fill=(255, 255, 255, 255), width=4)
        for k, q in enumerate(rq):
            c = tuple(int(255 * v) for v in COLORS[min(k, 2) if not (job["keeper"] == "g1" and k == len(rq) - 1) else 2])
            p = to_px(Q[i, q:q + 2])
            dr.ellipse([p[0] - 6, p[1] - 6, p[0] + 6, p[1] + 6], fill=c)
        if kid is not None:
            p = to_px(K[i])
            dr.rectangle([p[0] - 4, p[1] - 0.22 * S, p[0] + 4, p[1] + 0.22 * S], fill=(242, 217, 26))
        p = to_px(Q[i, b:b + 2])
        dr.ellipse([p[0] - 4, p[1] - 4, p[0] + 4, p[1] + 4], fill=(255, 255, 255))
        if cur and not info[i][4]:
            gl = np.array(cur[-1].get("goal_xy", [np.nan, np.nan]))
            if np.isfinite(gl).all():
                dr.line([p, to_px(gl)], fill=(255, 255, 255, 140), width=2)
        foot = (f"G1 x {len(specs)} + {'box keeper (kinematic)' if job['keeper'] == 'box' else job['keeper'] + ' keeper'}, MuJoCo | "
                f"{dict(tree='tree', rule='fixed rule', chain='chain rule')[job['planner']]} decides; every motion: learned diffusion + MLP | {t:4.1f} s")
        foot += f" | x{a.speed:g}" if a.speed != 1 else ""
        dr.rectangle([0, h - h // 22, w, h], fill=(0, 0, 0, 150))
        dr.text((12, h - h // 26), foot, font=small, fill=(230, 230, 230))
        wr.append_data(np.asarray(im))
    wr.close()
    print(f"[tree.render] {out}: {len(idx) / 25:.1f} s, result {res['result']}")


if __name__ == "__main__":
    main()
