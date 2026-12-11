"""Generate new kick episodes by replaying modified motions through CF-Track in MuJoCo.

Variants (--variants, comma separated):
    hf_mirror        human kick clip, mirrored left<->right, ball as recorded (rolling in)
    hf_still         human kick clip, ball lying still where the foot first meets it
    hf_still_mirror  both
    hf_speed         human kick clip played 0.8x or 1.25x (random), randomly mirrored, ball still
    cfgen_mirror     a recorded CFgen walk-up kick (right foot) mirrored -> LEFT-foot walk-up kick,
                     which does not exist anywhere in the original data
Each human-clip variant is also rotated about z (--augment rotations per clip).

Every episode is labelled from what happened in the simulation (not from the clip's folder
name, which mirroring would make wrong), see kick_outcome.py:
    ep_outcome        miss (never touched) / touch (touched, ball did not leave) / kick
    ep_kick_label     forward / left / right / back for kicks, "none" otherwise
    ep_kick_dir_deg   kicks only: ball direction relative to the robot heading at the touch
    ep_kick_foot      kicks only: 0 left / 1 right
    ep_kick_speed     max ball speed in the 0.3 s after the first touch (m/s)
    ep_variant, ep_speed_factor, ep_mirrored, ep_orig_ep (CFgen source episode)

Output: the same 53D npz layout as record_hf_kicks.py (+ the fields above); ep_clip keeps the
source clip name so the train/val/test split follows the original capture.

    python g1_4d/gen_kicks.py --variants hf_mirror,hf_still --augment 3 --workers 30 \
        --out ~/g1_diffusion/data/gen/hf_a.npz [--shard 0 4] [--limit 10]
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time
import traceback

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OC = os.path.join(ROOT, "OmniContact_sim2sim")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(OC, "deploy_omnicontact"))
sys.path.insert(0, OC)
os.environ.setdefault("OMNICONTACT_ORT_THREADS", "1")

HF_CLIPS = "/home/projects/crml-prj10844/data/OmniContact-Dataset/npz_clips/soccer"
HF_CASES = ["case1_kick_forward", "case2_kick_left", "case3_kick_right", "case5_pickball_kick"]
CFGEN_SRC = os.path.expanduser("~/g1_diffusion/data/g1soccer_kick_big.npz")
CONTROL_HZ = 50.0


_ORIG_PREPARE = None


def _prepare_clip(path, angle):
    """The real record_hf_kicks.prepare_clip, even while run() has it patched for run_job."""
    global _ORIG_PREPARE
    import record_hf_kicks as R
    if _ORIG_PREPARE is None:
        _ORIG_PREPARE = getattr(R, "_g1_4d_orig_prepare", R.prepare_clip)
        R._g1_4d_orig_prepare = _ORIG_PREPARE
    return _ORIG_PREPARE(path, angle)


def make_clip(job):
    from g1_4d import clip_tools as C
    v = job["variant"]
    if v.startswith("cfgen"):
        x = np.load(job["cfgen_states"])["x"]
        pose = C.pose_from_states53(x)
    else:
        pose = C.pose_from_clip(_prepare_clip(job["src_clip"], job["angle"]))
    if job.get("speed", 1.0) != 1.0:
        pose = C.time_warp_pose(pose, job["speed"])
    if job.get("still"):
        pose = C.still_ball_pose(pose)
    if job.get("mirror"):
        pose = C.mirror_pose(pose)
    return C.clip_from_pose(pose)


def label(res):
    """miss / touch / kick from the simulated ball; only kicks get direction / foot labels (kick_outcome.py)."""
    from g1_4d.kick_outcome import outcome
    return outcome(res["states"], res["touched"], res["first_touch"])


def run(job):
    try:
        import record_hf_kicks as R
        clip = make_clip(job)
        orig = getattr(R, "_g1_4d_orig_prepare", R.prepare_clip)
        R._g1_4d_orig_prepare = orig
        R.prepare_clip = lambda *_a, **_k: clip          # run_job asks for the clip by path; hand it ours
        try:
            res = R.run_job(dict(job, clip=job["clip_name"], angle=job["angle"]))
        finally:
            R.prepare_clip = orig                        # never let the next job's make_clip see this clip
        res["clip_len"] = int(len(clip["joint_pos"]))
        res.update(label(res))
        res.update(variant=job["variant"], speed_factor=float(job.get("speed", 1.0)),
                   mirrored=bool(job.get("mirror")), orig_ep=int(job.get("orig_ep", -1)))
        return res
    except Exception:
        return dict(clip=job.get("clip_name"), angle=job.get("angle"), variant=job.get("variant"),
                    error=traceback.format_exc())


def save(results, path):
    from policy.omnicontact import dfu_state as S
    ok = [r for r in results if "error" not in r]
    L = np.array([len(r["states"]) for r in ok], np.int64)
    term = np.zeros(int(L.sum()), bool)
    term[np.cumsum(L) - 1] = True
    names = list(S.STATE_NAMES) + ["pelvis_roll", "pelvis_pitch"] + [f"dof_{i}" for i in range(S.N_DOF)]
    src = np.array(["cfgen" if r["variant"].startswith("cfgen") else "hf" for r in ok])
    np.savez_compressed(
        path,
        observations=np.concatenate([r["states"] for r in ok]),
        actions=np.concatenate([r["actions"] for r in ok]),
        terminals=term, ep_length=L,
        ep_goal=np.stack([r["goal"] for r in ok]), ep_ball_start=np.stack([r["ball_start"] for r in ok]),
        ep_ball_end=np.stack([r["ball_end"] for r in ok]),
        ep_touched=np.array([r["touched"] for r in ok]), ep_fell=np.array([r["fell"] for r in ok]),
        ep_first_contact_tick=np.array([r["first_touch"] for r in ok]),
        ep_release_frame=np.array([r["release_frame"] for r in ok]),
        ep_clip=np.array([r["clip"] for r in ok]), ep_angle=np.array([r["angle"] for r in ok], np.float64),
        ep_source=src, ep_variant=np.array([r["variant"] for r in ok]),
        ep_speed_factor=np.array([r["speed_factor"] for r in ok], np.float32),
        ep_mirrored=np.array([r["mirrored"] for r in ok]), ep_orig_ep=np.array([r["orig_ep"] for r in ok]),
        ep_outcome=np.array([r["outcome"] for r in ok]),
        ep_clip_len=np.array([r.get("clip_len", -1) for r in ok], np.int64),
        ep_kick_foot=np.array([r["kick_foot"] for r in ok], np.int8),
        ep_kick_dir_deg=np.array([r["kick_dir_deg"] for r in ok], np.float32),
        ep_kick_label=np.array([r["kick_label"] for r in ok]),
        ep_kick_speed=np.array([r["kick_speed"] for r in ok], np.float32),
        state_names=np.array(names), control_hz=np.array(CONTROL_HZ), frame_skip=np.array(S.FRAME_SKIP),
    )


def build_jobs(args, tmp):
    rng = np.random.default_rng(args.seed)
    variants = args.variants.split(",")
    jobs = []
    common = dict(rolling_friction=args.rolling_friction, extra_seconds=args.extra_seconds, tmp=tmp)
    hf_v = [v for v in variants if v.startswith("hf")]
    if hf_v:
        clips = []
        for case in HF_CASES:
            clips += sorted(glob.glob(os.path.join(HF_CLIPS, case, "*.npz")))
        keep = []
        for c in clips:
            with np.load(c) as z:
                if len(z["joint_pos"]) / float(np.ravel(z["fps"])[0]) <= 30.0:
                    keep.append(c)
        if args.limit:
            keep = keep[:args.limit]
        for c in keep:
            name = os.path.relpath(c, os.path.dirname(os.path.dirname(c)))
            for v in hf_v:
                for a in rng.uniform(-np.pi, np.pi, args.augment):
                    j = dict(common, variant=v, src_clip=c, clip_name=name, angle=float(a))
                    if v == "hf_mirror":
                        j["mirror"] = True
                    elif v == "hf_still":
                        j["still"] = True
                    elif v == "hf_still_mirror":
                        j.update(still=True, mirror=True)
                    elif v == "hf_speed":
                        j.update(still=True, mirror=bool(rng.random() < 0.5), speed=float(rng.choice([0.8, 1.25])))
                    else:
                        raise ValueError(v)
                    jobs.append(j)
    if "cfgen_mirror" in variants:
        d = np.load(CFGEN_SRC)
        obs, L = d["observations"], d["ep_length"]
        st = np.concatenate([[0], np.cumsum(L)[:-1]])
        src = d["ep_source"]
        cdir = os.path.join(tmp, "cfgen_src")
        os.makedirs(cdir, exist_ok=True)
        eps = [i for i in range(len(L)) if str(src[i]) == "cfgen"]
        if args.limit:
            eps = eps[:args.limit]
        for i in eps:
            p = os.path.join(cdir, f"ep{i:05d}.npz")
            if not os.path.exists(p):
                np.savez(p, x=obs[st[i]:st[i] + L[i]])
            jobs.append(dict(common, variant="cfgen_mirror", cfgen_states=p, clip_name="", angle=0.0,
                             mirror=True, orig_ep=i))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="hf_mirror,hf_still,hf_still_mirror,hf_speed,cfgen_mirror")
    ap.add_argument("--augment", type=int, default=3, help="random z rotations per HF clip and variant")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", type=int, nargs=2, default=(0, 1), metavar=("I", "N"))
    ap.add_argument("--rolling-friction", type=float, default=0.0175)
    ap.add_argument("--extra-seconds", type=float, default=3.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = os.path.expanduser(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = os.path.join(os.path.dirname(out), "tmp_gen")
    os.makedirs(tmp, exist_ok=True)
    jobs = build_jobs(args, tmp)
    i, n = args.shard
    jobs = jobs[i::n]
    print(f"[gen] {len(jobs)} jobs in this shard ({args.variants})", flush=True)
    from robust_pool import load_parts, run_jobs
    parts = out + ".parts"
    keys = [f"{k:05d}" for k in range(len(jobs))]
    t0 = time.time()
    for k, n_all, _ in run_jobs(run, jobs, keys, parts, args.workers):
        if k % 50 == 0 or k == n_all:
            print(f"[gen] {k}/{n_all} | {time.time() - t0:.0f}s", flush=True)
    results = load_parts(parts, keys)
    ok = [r for r in results if "error" not in r]
    errs = [r for r in results if "error" in r]
    for e in errs[:3]:
        print(f"[gen] ERROR {e.get('variant')} {e.get('clip')}:\n{e['error']}")
    from collections import Counter
    for v in sorted({r["variant"] for r in ok}):
        rs = [r for r in ok if r["variant"] == v]
        print(f"[gen] {v}: {len(rs)} eps | touched {sum(r['touched'] for r in rs)} | fell {sum(r['fell'] for r in rs)} "
              f"| outcome {dict(Counter(r['outcome'] for r in rs))} | kick labels {dict(Counter(r['kick_label'] for r in rs if r['outcome'] == 'kick'))}",
              flush=True)
    save(results, out)
    print(f"[gen] saved {out}: {len(ok)} episodes, {len(errs)} errors, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
