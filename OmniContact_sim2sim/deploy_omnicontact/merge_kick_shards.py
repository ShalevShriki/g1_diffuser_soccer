"""Merge recorded kick shards (CFgen recorder and HF human-clip replay) into one training file.

    python deploy_omnicontact/merge_kick_shards.py ~/g1_diffusion/data/shards/*.npz \
        --out ~/g1_diffusion/data/g1soccer_kick_big.npz

Writes
    <out>            training episodes (CFgen + HF captures in the train/val split)
    <out>_heldout    HF episodes whose capture is in the dataset's *test* split (never trained on;
                     use them for evaluation), only if there are any

Episodes that fell are dropped; untouched ones too unless --keep-untouched. Every episode keeps
ep_source ("cfgen" / "hf"), ep_clip ("" for CFgen) and ep_split ("train", "val", "test", "-").
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

HF_ROOT = "/home/projects/crml-prj10844/data/OmniContact-Dataset"
EP_KEYS = ("ep_goal", "ep_ball_start", "ep_ball_end", "ep_touched", "ep_fell", "ep_first_contact_tick")


def hf_split_of_clip(hf_root: str) -> dict:
    """'case1_kick_forward/kick_ball_22_214317_000.npz' -> 'train' / 'val' / 'test'."""
    split = {}
    with open(Path(hf_root) / "metadata" / "splits.csv") as f:
        for row in csv.DictReader(f):
            split[row["capture_id"]] = row["split"]
    out = {}
    for info in (Path(hf_root) / "npz_clips" / "soccer").glob("*/clip_info.json"):
        for c in json.load(open(info))["clips"]:
            cap = c["source"].replace("_with_contact.npz", "")
            out[f"{info.parent.name}/{c['clip']}"] = split.get(cap, "?")
    return out


def episodes(path: str, clip_split: dict):
    with np.load(path, allow_pickle=False) as z:   # read each array once (npz decompresses on every access)
        d = {k: z[k] for k in z.files}
    L = d["ep_length"].astype(np.int64)
    st = np.concatenate([[0], np.cumsum(L)[:-1]])
    n = len(L)
    src = d["ep_source"] if "ep_source" in d else np.array(["cfgen"] * n)
    clip = d["ep_clip"] if "ep_clip" in d else np.array([""] * n)
    for i in range(n):
        ep = dict(observations=d["observations"][st[i]:st[i] + L[i]].astype(np.float32),
                  actions=d["actions"][st[i]:st[i] + L[i]].astype(np.float32),
                  ep_source=str(src[i]), ep_clip=str(clip[i]), ep_file=os.path.basename(path))
        ep["ep_split"] = clip_split.get(ep["ep_clip"], "?") if ep["ep_source"] == "hf" else "-"
        for k in EP_KEYS:
            ep[k] = d[k][i] if k in d else (np.zeros(3, np.float32) if k.startswith("ep_ball") or k == "ep_goal" else -1)
        for k in ("ep_goal", "ep_ball_start", "ep_ball_end"):    # CFgen stores the goal as xy, HF as xyz
            v = np.asarray(ep[k], np.float32).reshape(-1)
            ep[k] = np.r_[v, np.zeros(3 - len(v), np.float32)][:3]
        yield ep, int(d["frame_skip"]), [str(s) for s in d["state_names"]] if "state_names" in d else None


def write(path: str, eps: list, frame_skip: int, names) -> None:
    L = np.array([len(e["observations"]) for e in eps], np.int64)
    term = np.zeros(int(L.sum()), bool)
    term[np.cumsum(L) - 1] = True
    out = dict(observations=np.concatenate([e["observations"] for e in eps]),
               actions=np.concatenate([e["actions"] for e in eps]),
               terminals=term, ep_length=L, frame_skip=np.int64(frame_skip), control_hz=np.float32(50.0))
    for k in EP_KEYS:
        out[k] = np.stack([np.asarray(e[k]) for e in eps])
    for k in ("ep_source", "ep_clip", "ep_split", "ep_file"):
        out[k] = np.array([e[k] for e in eps])
    if names:
        out["state_names"] = np.array(names)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shards", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep-untouched", action="store_true")
    ap.add_argument("--hf-root", default=HF_ROOT)
    args = ap.parse_args()

    clip_split = hf_split_of_clip(args.hf_root)
    train, held, dropped = [], [], {"fell": 0, "untouched": 0}
    frame_skip, names, dim = None, None, None
    for p in sorted(os.path.expanduser(s) for s in args.shards):
        n0 = len(train) + len(held)
        for ep, fs, nm in episodes(p, clip_split):
            frame_skip = frame_skip or fs
            names = names or nm
            assert fs == frame_skip, f"{p}: frame_skip {fs} != {frame_skip}"
            dim = dim or ep["observations"].shape[1]
            assert ep["observations"].shape[1] == dim, f"{p}: state dim {ep['observations'].shape[1]} != {dim}"
            if bool(ep["ep_fell"]):
                dropped["fell"] += 1
                continue
            if not args.keep_untouched and not bool(ep["ep_touched"]):
                dropped["untouched"] += 1
                continue
            (held if ep["ep_split"] == "test" else train).append(ep)
        print(f"[merge] {p}: kept {len(train) + len(held) - n0}", flush=True)
    out = os.path.expanduser(args.out)
    write(out, train, frame_skip, names)
    summary = dict(train=len(train), heldout=len(held), dropped=dropped, state_dim=dim,
                   train_by_source={s: sum(e["ep_source"] == s for e in train) for s in ("cfgen", "hf")},
                   train_seconds=round(sum(len(e["observations"]) for e in train) / 50.0))
    if held:
        hp = out.replace(".npz", "_heldout.npz")
        write(hp, held, frame_skip, names)
        summary["heldout_file"] = hp
    print("[merge]", json.dumps(summary))


if __name__ == "__main__":
    main()
