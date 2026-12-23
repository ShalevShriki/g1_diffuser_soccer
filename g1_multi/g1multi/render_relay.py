"""Video of a saved relay run (relay.py): replays the recorded robot and ball poses, nothing is simulated again.

    python -m g1multi.render_relay runs/relay_a/run_003.npz --out runs/videos/relay.mp4 [--speed 1.5] [--still 12.8]
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from g1multi import paths

COLORS = {0: (0.15, 0.45, 0.95), 1: (0.95, 0.40, 0.12)}       # robot 1 blue, robot 2 orange
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def build_world(seed):
    from g1multi.config import RobotSpec, make_team
    from g1multi.relay import make_layout
    from g1multi.world import MultiWorld
    L = make_layout(seed)
    specs = make_team(RobotSpec(home_xy=tuple(L["robot1"][:2]), home_yaw=float(L["robot1"][2])), 2,
                      overrides={1: dict(home_xy=tuple(L["robot2"][:2]), home_yaw=float(L["robot2"][2]), team=0)})
    return MultiWorld(specs, goals=[tuple(L["goal"])]), L


def paint(m):
    """Team colours on the robots; hide the single-robot scene's reference markers and ghost."""
    for g in range(m.ngeom):
        body = m.body(m.geom_bodyid[g]).name or ""
        name = m.geom(g).name or ""
        if name.startswith("ref_") or "ghost" in name or "ghost" in body:
            m.geom_rgba[g, 3] = 0.0
            continue
        root = m.body(m.body_rootid[m.geom_bodyid[g]]).name
        k = {"pelvis": 0, "r1_pelvis": 1}.get(root)
        if k is not None and m.geom_rgba[g, :3].mean() > 0.4:           # the light body panels, not the dark joints
            m.geom_rgba[g, :3] = 0.35 * m.geom_rgba[g, :3] + 0.65 * np.array(COLORS[k])


def smooth(x, n):
    """Centred moving average with the ends held."""
    p = np.concatenate([np.repeat(x[:1], n, 0), x, np.repeat(x[-1:], n, 0)])
    c = np.cumsum(np.concatenate([np.zeros((1, x.shape[1])), p]), 0)
    return ((c[2 * n + 1:] - c[:-2 * n - 1]) / (2 * n + 1))[:len(x)]


def captions(info, events):
    """One line per frame from what the planner decided and what happened."""
    out = []
    for stage, act, dist, touched, goal, done in info:
        who, other = ("Robot 1", "passes to Robot 2") if stage == 0 else ("Robot 2", "shoots at the goal")
        if goal:
            txt = "GOAL!"
        elif touched:
            txt = f"{who} {other}" if act == 2 else f"{who} dribbles"
        elif dist > 0.6:
            txt = f"{who} walks to the ball"
        else:
            txt = f"{who} {other}" if act == 2 else f"{who} dribbles"
        out.append((int(stage), txt))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--out", default="")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed")
    ap.add_argument("--still", type=float, nargs="*", default=None, help="only save png frames at these times (s)")
    ap.add_argument("--size", type=int, nargs=2, default=[1280, 720])
    a = ap.parse_args()
    paths.setup()
    import mujoco
    from PIL import Image, ImageDraw, ImageFont
    z = np.load(a.run)
    res, events = json.loads(str(z["result"])), json.loads(str(z["events"]))
    Q, info = z["qpos"].astype(np.float64), z["info"]
    world, L = build_world(int(z["seed"]))
    m, d = world.m, world.d
    paint(m)
    w, h = a.size
    m.vis.global_.offwidth, m.vis.global_.offheight = w, h
    ren = mujoco.Renderer(m, h, w)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    # wide view from robot 2's side: robot 1 comes from the left, the goal is at the back; follows the play a little
    cam.azimuth, cam.elevation, cam.distance = 90.0, -26.0, 5.4
    b = world.ball_qpos
    roots = [int(m.jnt_qposadr[m.joint(n).id]) for n in ("floating_base_joint", "r1_floating_base_joint")]
    both = 0.5 * (Q[:, roots[0]:roots[0] + 2] + Q[:, roots[1]:roots[1] + 2])
    look = smooth(0.35 * Q[:, b:b + 2] + 0.35 * both + 0.3 * np.array([2.6, 0.9]), 40)
    lines = captions(info, events)
    big, small = ImageFont.truetype(FONT, h // 18), ImageFont.truetype(FONT, h // 40)
    idx = np.arange(0, len(Q), a.speed).astype(int) if a.still is None else [min(len(Q) - 1, int(t * 25)) for t in a.still]
    out = a.out or os.path.splitext(a.run)[0] + ".mp4"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    wr = None
    if a.still is None:
        import imageio.v2 as imageio
        wr = imageio.get_writer(out, fps=25, macro_block_size=8, quality=8)
    for i in idx:
        d.qpos[:] = Q[i]
        mujoco.mj_forward(m, d)
        cam.lookat[:] = [look[i, 0], look[i, 1], 0.45]
        ren.update_scene(d, camera=cam)
        im = Image.fromarray(ren.render())
        dr = ImageDraw.Draw(im, "RGBA")
        st, txt = lines[i]
        col = (255, 215, 60) if txt == "GOAL!" else tuple(int(255 * min(1.0, c + 0.15)) for c in COLORS[st])
        tw = dr.textlength(txt, font=big)
        y = int(h * 0.04)
        dr.rounded_rectangle([w / 2 - tw / 2 - 24, y, w / 2 + tw / 2 + 24, y + h // 11], 14, fill=(0, 0, 0, 165))
        dr.text((w / 2 - tw / 2, y + h // 110), txt, font=big, fill=col)
        foot = f"G1 x 2, MuJoCo | ball play: one learned planner (diffusion + MLP) for both robots; waiting stand: scripted | {i / 25:4.1f} s"
        foot += f" | x{a.speed:g}" if a.speed != 1 else ""
        dr.rectangle([0, h - h // 22, w, h], fill=(0, 0, 0, 150))
        dr.text((12, h - h // 26), foot, font=small, fill=(230, 230, 230))
        if wr is None:
            p = f"{os.path.splitext(out)[0]}_{i / 25:05.1f}s.png"
            im.save(p)
            print(p)
        else:
            wr.append_data(np.asarray(im))
    if wr is not None:
        wr.close()
        print(f"[render_relay] {out}: {len(idx) / 25:.1f} s video, result {res['result']}")


if __name__ == "__main__":
    main()
