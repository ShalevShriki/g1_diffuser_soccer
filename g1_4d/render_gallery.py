"""Render a gallery of generated episodes (gen_kicks.py output) so the labels can be checked by eye.

Picks episodes from ~/g1_diffusion/data/gen/gen_*.npz by their labels (kicks of each variant, both feet,
different directions, one kick after a trap, the left-foot CFgen walk-up kicks, some touches and misses),
rebuilds each episode's clip from its saved parameters, re-simulates it with CF-Track and renders it.
The simulation is not deterministic (the HF replay runner is not seeded), so a re-run of a recorded
episode can end differently. Each tile therefore shows, and is captioned with, what happens in the run
you see. If a re-run does not give the wanted outcome, the next candidate is tried (summary.json lists
how many tries each tile needed and the original dataset label).

    MUJOCO_GL=egl python g1_4d/render_gallery.py --out runs/videos/gallery
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from g1_4d.render_gen_kick import OC, caption, simulate_and_render  # noqa: E402,F401
from g1_4d.gen_kicks import CFGEN_SRC, HF_CLIPS, make_clip  # noqa: E402

GEN = os.path.expanduser("~/g1_diffusion/data/gen/gen_*.npz")

# (description, filter) — filled in order; each picks one episode at random among matches
WANTED = [
    ("still ball, LEFT foot, kick forward", dict(variant="hf_still", outcome="kick", foot=0, label="forward")),
    ("still ball, RIGHT foot, kick forward", dict(variant="hf_still", outcome="kick", foot=1, label="forward")),
    ("still ball, kick to the robot's left", dict(variant="hf_still", outcome="kick", label="left")),
    ("still ball, kick to the robot's right", dict(variant="hf_still", outcome="kick", label="right")),
    ("mirrored human kick", dict(variant="hf_mirror", outcome="kick", after_trap=False)),
    ("mirrored, stop then kick", dict(variant="hf_mirror", outcome="kick", after_trap=True)),
    ("still + mirrored kick", dict(variant="hf_still_mirror", outcome="kick")),
    ("1.25x speed kick", dict(variant="hf_speed", outcome="kick", speed=1.25)),
    ("NEW left-foot walk-up kick", dict(variant="cfgen_mirror", outcome="kick")),
    ("left-foot walk-up: touch only", dict(variant="cfgen_mirror", outcome="touch")),
    ("still ball: touch only", dict(variant="hf_still", outcome="touch")),
    ("miss: robot never reaches the ball", dict(variant="hf_mirror", outcome="miss")),
]


def load_index():
    rows = []
    for p in sorted(glob.glob(GEN)):
        z = np.load(p)
        keys = ("ep_variant", "ep_clip", "ep_angle", "ep_speed_factor", "ep_mirrored", "ep_orig_ep", "ep_outcome",
                "ep_kick_label", "ep_kick_foot", "ep_kick_speed", "ep_kick_after_trap", "ep_fell")
        cols = {k: z[k] for k in keys}
        shard = int(os.path.basename(p).split("_")[1].split(".")[0])
        for i in range(len(cols["ep_variant"])):
            row = {k[3:]: (v[i].item() if hasattr(v[i], "item") else v[i]) for k, v in cols.items()}
            row.update(shard=shard, index=i, angle_f64=cols["ep_angle"].dtype == np.float64)
            rows.append(row)
    return rows


def match(r, f):
    if r["fell"]:
        return False
    if r["variant"] != f["variant"] or r["outcome"] != f["outcome"]:
        return False
    if "foot" in f and int(r["kick_foot"]) != f["foot"]:
        return False
    if "label" in f and str(r["kick_label"]) != f["label"]:
        return False
    if "after_trap" in f and bool(r["kick_after_trap"]) != f["after_trap"]:
        return False
    if "speed" in f and abs(float(r["speed_factor"]) - f["speed"]) > 1e-3:
        return False
    return True


_JOBS = {}


def exact_angle(r):
    """Shards written before ep_angle was float64 only keep a rounded angle, and the rounding alone can turn a
    kick into a touch (contact is that sensitive). Rebuild the shard's job list (deterministic) to get it exactly."""
    if r.get("angle_f64"):
        return float(r["angle"])
    import argparse
    from g1_4d import gen_kicks as G
    s = int(r["shard"])
    if s not in _JOBS:
        a = argparse.Namespace(variants="hf_mirror,hf_still,hf_still_mirror,hf_speed,cfgen_mirror", augment=3,
                               limit=0, rolling_friction=0.0175, extra_seconds=3.0, seed=0)
        _JOBS[s] = G.build_jobs(a, os.path.expanduser("~/g1_diffusion/data/gen/tmp_gen"))[s::4]
    j = _JOBS[s][int(r["index"])]
    assert j["clip_name"] == r["clip"] and j["variant"] == r["variant"], "job list does not match the shard"
    assert abs(j["angle"] - float(r["angle"])) < 1e-5
    return float(j["angle"])


def job_of(r, tmp):
    v = r["variant"]
    if v == "cfgen_mirror":
        d = np.load(CFGEN_SRC)
        L = d["ep_length"]
        st = np.concatenate([[0], np.cumsum(L)[:-1]])
        i = int(r["orig_ep"])
        p = os.path.join(tmp, f"cfgen_{i}.npz")
        np.savez(p, x=d["observations"][st[i]:st[i] + L[i]])
        return dict(variant=v, cfgen_states=p, mirror=True)
    return dict(variant=v, src_clip=os.path.join(HF_CLIPS, str(r["clip"])), clip_name=str(r["clip"]),
                angle=exact_angle(r), mirror=bool(r["mirrored"]),
                still=v in ("hf_still", "hf_still_mirror", "hf_speed"), speed=float(r["speed_factor"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "videos", "gallery"))
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--max-tries", type=int, default=6)
    args = ap.parse_args()
    import imageio.v2 as imageio
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    rows = load_index()
    tiles, summary = [], []
    for n, (title, f) in enumerate(WANTED):
        cand = [r for r in rows if match(r, f)]
        if not cand:
            print(f"[gallery] no episode for: {title}")
            continue
        order = rng.permutation(len(cand))[:args.max_tries]
        for tries, ci in enumerate(order, 1):
            r = cand[int(ci)]
            frames, info = simulate_and_render(make_clip(job_of(r, args.out)), args.width, args.height, args.fps)
            ok = info["outcome"] == f["outcome"] and ("label" not in f or info["kick_label"] == f["label"])
            if ok:
                break
        if not ok:
            print(f"[gallery] {title}: no re-run with the wanted outcome in {tries} tries; showing the last one")
        ds = (f"{r['outcome']}" + (f" {r['kick_label']} {'LR'[int(r['kick_foot'])]}-foot {r['kick_speed']:.1f}m/s"
                                   if r["outcome"] == "kick" else ""))
        seen = {"kick": f"KICK {info['kick_label']} {info['kick_speed']} m/s", "touch": "touch only (ball barely moves)",
                "miss": "MISS (no contact)"}[info["outcome"]]
        name = f"{n:02d}_{r['variant']}_{info['outcome']}"
        imageio.mimsave(os.path.join(args.out, name + ".mp4"),
                        [caption(fr, f"{title}: {seen}") for fr in frames], fps=args.fps, macro_block_size=1)
        tiles.append((f"{n + 1}. {title}", f"this run: {seen}", frames))
        summary.append(dict(n=n + 1, title=title, clip=r["clip"], variant=r["variant"], dataset_label=ds,
                            this_run=seen, tries=tries, same_as_dataset=info["outcome"] == r["outcome"]))
        print(f"[gallery] {n + 1:2d} {title:40s} | this run: {seen:35s} | dataset: {ds} | tries {tries}", flush=True)

    def two_line(fr, a, b):
        fr = caption(fr, a)
        try:
            from PIL import Image, ImageDraw, ImageFont
            im = Image.fromarray(fr)
            dr = ImageDraw.Draw(im)
            try:
                font = ImageFont.truetype("DejaVuSans.ttf", 17)
            except OSError:
                font = ImageFont.load_default()
            dr.rectangle([0, 34, im.width, 58], fill=(30, 30, 30))
            dr.text((8, 37), b, fill=(255, 230, 120), font=font)
            return np.asarray(im)
        except ImportError:
            return fr

    cols = 4
    T = max(len(t[2]) for t in tiles)
    blank = np.zeros_like(tiles[0][2][0])
    grid = []
    for t in range(T):
        tl = [two_line(fr[min(t, len(fr) - 1)], a, b) for a, b, fr in tiles]
        tl += [blank] * ((-len(tl)) % cols)
        grid.append(np.concatenate([np.concatenate(tl[i:i + cols], 1) for i in range(0, len(tl), cols)], 0))
    imageio.mimsave(os.path.join(args.out, "gallery.mp4"), grid, fps=args.fps, macro_block_size=1)
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    print(f"[gallery] saved {args.out}/gallery.mp4 and {len(tiles)} single videos", flush=True)


if __name__ == "__main__":
    main()
