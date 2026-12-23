"""Build the MLP training set from the recorded 53D kick episodes (no new simulation needed).

Input : ~/g1_diffusion/data/g1soccer_kick_big.npz (+ _heldout.npz), 53D states at 50 Hz
Output: <out_dir>/{X,Y}_<split>.npy + meta_<split>.npz + feat_cfg.json

Splits (no clip appears in two splits; rotations of one HF clip stay together):
    train : CFgen episodes not in val + HF 'train' split
    val   : 10% of CFgen episodes (by episode id hash) + HF 'val' split
    test  : the held-out file (HF 'test' split captures), never used for model selection

Each episode is decimated to 10 Hz at the offsets given (default all 0..4: five copies).

    python g1_4d/build_mlp_data.py --out data/mlp_v1 [--offsets 0] [--use-foot] [--foot-mode right]

--foot-mode right: every left-foot episode is mirrored (exact, g1_4d/mirror53.py) so the MLP only ever
sees right-foot kicks. The foot is the kicking foot for real kicks (kick_outcome labels), otherwise the
foot that touches the ball first in the reference.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from g1_4d.features import FeatCfg, sequence_samples  # noqa: E402
from g1_4d.mirror53 import mirror53  # noqa: E402
from g1_4d.state4d import FRAME_SKIP, episodes, first_contact_foot  # noqa: E402

DEF_TRAIN = os.path.expanduser("~/g1_diffusion/data/g1soccer_kick_big.npz")
DEF_HELD = os.path.expanduser("~/g1_diffusion/data/g1soccer_kick_big_heldout.npz")
SOURCES = {"cfgen": 0, "hf": 1}


_CLIP_SPLIT = None


def clip_split(clip: str) -> str:
    """HF clip 'case/x.npz' -> train/val/test from the dataset's own split file ('?' if unknown)."""
    global _CLIP_SPLIT
    if _CLIP_SPLIT is None:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                        "OmniContact_sim2sim", "deploy_omnicontact"))
        from merge_kick_shards import HF_ROOT, hf_split_of_clip
        _CLIP_SPLIT = hf_split_of_clip(HF_ROOT)
    return _CLIP_SPLIT.get(str(clip), "?")


def clip_group(source: str, clip: str, ep: int) -> str:
    """Episodes that must stay in the same split. For CFgen, ep is the episode index in the
    original big file (generated mirrors pass their ep_orig_ep, so they follow their source)."""
    if source == "hf":
        return "hf:" + str(clip)
    return f"cfgen:{ep}"


def split_of(source: str, split: str, group: str, val_frac: float, clip: str = "") -> str:
    if source == "hf":
        if split not in ("train", "val", "test"):
            split = clip_split(clip)          # generated files carry no split: look it up, never guess
        return {"train": "train", "val": "val", "test": "test"}.get(split, "drop")
    h = zlib.crc32(group.encode()) / 2**32
    return "val" if h < val_frac else "train"


def kick_labels(path: str, d) -> tuple[np.ndarray, np.ndarray] | None:
    """(ep_outcome, ep_kick_foot) from the file itself or from data/labels_<name>.npz."""
    if "ep_outcome" in d and "ep_kick_foot" in d:
        return d["ep_outcome"], d["ep_kick_foot"]
    lab = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data",
                       "labels_" + os.path.basename(path))
    if os.path.exists(lab):
        z = np.load(lab)
        assert np.array_equal(z["ep_length"], d["ep_length"]), f"{lab} does not match {path}"
        return z["ep_outcome"], z["ep_kick_foot"]
    return None


def kick_labels_full(path, d):
    """(ep_outcome, ep_kick_tick) or None."""
    if "ep_outcome" in d and "ep_kick_tick" in d:
        return d["ep_outcome"], d["ep_kick_tick"]
    lab = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data",
                       "labels_" + os.path.basename(path))
    if os.path.exists(lab):
        z = np.load(lab)
        return z["ep_outcome"], z["ep_kick_tick"]
    return None


def crop_end(x50, ticks, ep, seconds) -> int:
    """End index: `seconds` after the kick (real kicks) or after the first reference foot-ball contact."""
    if ticks is not None and str(ticks[0][ep]) == "kick" and int(ticks[1][ep]) >= 0:
        t = int(ticks[1][ep])
    else:
        hit = np.flatnonzero(np.asarray(x50)[:, [16, 17]].max(1) > 0.5)
        if len(hit) == 0:
            return len(x50)
        t = int(hit[0])
    return min(len(x50), t + int(round(seconds * 50)))


def episode_foot(x50, labels, ep) -> int:
    if labels is not None and str(labels[0][ep]) == "kick":
        return int(labels[1][ep])
    return first_contact_foot(x50)


def build(paths_splits, cfg: FeatCfg, offsets, val_frac, out_dir, train_frac=1.0, seed=0, foot_mode="both",
          crop_after=0.0):
    os.makedirs(out_dir, exist_ok=True)
    buckets = {s: dict(X=[], Y=[], ep=[], t=[], src=[], foot=[], group=[], off=[]) for s in ("train", "val", "test")}
    rng = np.random.default_rng(seed)
    keep_groups = None
    for file_i, (path, forced) in enumerate(paths_splits):
        d = np.load(path)
        obs = d["observations"]
        n_ep = len(d["ep_length"])
        src = d["ep_source"] if "ep_source" in d else np.array(["cfgen"] * n_ep)
        clips = d["ep_clip"] if "ep_clip" in d else np.array([""] * n_ep)
        spl = d["ep_split"] if "ep_split" in d else np.array(["-"] * n_ep)
        orig = d["ep_orig_ep"] if "ep_orig_ep" in d else None
        labels = kick_labels(path, d)
        ticks = kick_labels_full(path, d) if crop_after > 0 else None
        n_mirrored = 0
        bad = np.zeros(n_ep, bool)                 # generated files are not merged: drop fell / untouched here
        if "ep_variant" in d:
            bad |= d["ep_fell"].astype(bool) | ~d["ep_touched"].astype(bool)
        if train_frac < 1.0 and forced is None:
            groups = sorted({clip_group(str(s), str(c), i) for i, (s, c) in enumerate(zip(src, clips))})
            keep_groups = set(rng.permutation(groups)[: int(round(train_frac * len(groups)))].tolist())
        for ep, (s, e) in enumerate(episodes(d)):
            if bad[ep]:
                continue
            so, cl = str(src[ep]), str(clips[ep])
            src_ep = int(orig[ep]) if (orig is not None and so == "cfgen" and int(orig[ep]) >= 0) else ep
            group = clip_group(so, cl, src_ep)
            split = forced or split_of(so, str(spl[ep]), group, val_frac, cl)
            if split == "drop":
                continue
            if split == "train" and keep_groups is not None and group not in keep_groups:
                continue
            x50 = obs[s:e]
            if crop_after > 0 and split != "test":       # test episodes stay whole (comparable across runs)
                x50 = x50[:crop_end(x50, ticks, ep, crop_after)]
            foot = episode_foot(x50, labels, ep)
            if foot_mode == "right" and foot == 0:
                x50 = mirror53(x50)
                foot = 1
                n_mirrored += 1
            b = buckets[split]
            for off in offsets:
                x = x50[off::FRAME_SKIP]
                if len(x) < 3:
                    continue
                X, Y, t = sequence_samples(x, cfg, foot)
                b["X"].append(X)
                b["Y"].append(Y)
                n = len(X)
                b["ep"].append(np.full(n, file_i * 100000 + ep, np.int32))
                b["t"].append(t.astype(np.int32))
                b["src"].append(np.full(n, SOURCES.get(so, 9), np.int8))
                b["foot"].append(np.full(n, foot, np.int8))
                b["off"].append(np.full(n, off, np.int8))
        print(f"[build] {path}: done (labels: {'yes' if labels is not None else 'no'}, mirrored to right foot: {n_mirrored})", flush=True)
    stats = {}
    for split, b in buckets.items():
        if not b["X"]:
            continue
        X = np.concatenate(b["X"])
        Y = np.concatenate(b["Y"])
        np.save(os.path.join(out_dir, f"X_{split}.npy"), X)
        np.save(os.path.join(out_dir, f"Y_{split}.npy"), Y)
        np.savez(os.path.join(out_dir, f"meta_{split}.npz"),
                 **{k: np.concatenate(b[k]) for k in ("ep", "t", "src", "foot", "off")})
        stats[split] = dict(samples=int(len(X)), episodes=int(len(np.unique(np.concatenate(b["ep"])))),
                            in_dim=int(X.shape[1]), out_dim=int(Y.shape[1]))
        print(f"[build] {split}: {stats[split]}", flush=True)
        del X, Y
    with open(os.path.join(out_dir, "feat_cfg.json"), "w") as f:
        json.dump(dict(feat=cfg.to_dict(), offsets=list(offsets), val_frac=val_frac, train_frac=train_frac, foot_mode=foot_mode, crop_after=crop_after,
                       stats=stats, sources=[p for p, _ in paths_splits]), f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-npz", default=DEF_TRAIN)
    ap.add_argument("--heldout-npz", default=DEF_HELD)
    ap.add_argument("--out", required=True)
    ap.add_argument("--offsets", default="0,1,2,3,4")
    ap.add_argument("--val-frac", type=float, default=0.1, help="fraction of CFgen episodes for val")
    ap.add_argument("--train-frac", type=float, default=1.0, help="learning-curve runs: keep this fraction of train clips")
    ap.add_argument("--past", type=int, default=5)
    ap.add_argument("--future", type=int, default=20)
    ap.add_argument("--k-out", type=int, default=5)
    ap.add_argument("--use-foot", action="store_true")
    ap.add_argument("--foot-mode", choices=("both", "right"), default="both")
    ap.add_argument("--crop-after", type=float, default=0.0,
                    help="cut train/val episodes this many seconds after the kick (0 = keep whole)")
    ap.add_argument("--kick-marker", action="store_true",
                    help="extra input: one-hot window row of the kick (features.kick_step on the 4D ball)")
    ap.add_argument("--plan-dim", type=int, choices=(4, 6), default=4,
                    help="6 = the plan also has the pelvis heading (cos, sin); the rollout takes it from the plan")
    ap.add_argument("--marker-at", choices=("kick_step", "touch", "touches"), default="kick_step",
                    help="the step the kick marker marks (touch = ball moved 5 cm, as the contact rule)")
    ap.add_argument("--extra-npz", nargs="*", default=[],
                    help="generated files (gen_kicks.py); HF test-split clips in them go to test, never train")
    args = ap.parse_args()
    cfg = FeatCfg(past=args.past, future=args.future, k_out=args.k_out, use_foot=args.use_foot,
                  kick_marker=args.kick_marker, marker_at=args.marker_at,
                  plan_dim=args.plan_dim)
    offsets = [int(o) for o in args.offsets.split(",")]
    files = [(args.train_npz, None)] + [(p, None) for p in args.extra_npz] + [(args.heldout_npz, "test")]
    build(files, cfg, offsets, args.val_frac, args.out, train_frac=args.train_frac, foot_mode=args.foot_mode,
          crop_after=args.crop_after)


if __name__ == "__main__":
    main()
