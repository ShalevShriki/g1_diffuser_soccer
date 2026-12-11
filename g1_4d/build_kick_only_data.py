"""Diffusion training file with real kicks only (for retraining the 4D planner).

The first 4D diffusion was trained on g1soccer_kick_big.npz: mostly scripted CFgen approaches ("stand next to
the ball, push it"), and most of those episodes are touches, not kicks (kick_outcome labels). Its plans make
weak kicks. This file keeps only episodes whose recorded outcome is a strict kick (kick_outcome.py), from the
original file and the generated shards, and
  - drops fallen episodes and HF clips of the held-out test split (sim_compare / full_eval problems use them),
  - mirrors left-foot kicks to the right foot (mirror53), so the planner and the right-foot MLP agree,
  - ends each episode `--after` seconds after the kick (no 10 s of walking away in the plans),
  - sets ep_goal = ball start + 3 m along the ball's direction 0.5 s after the kick (HF clips have no real
    goal; the planner's TerminalTemplate aligns end states with the start-ball -> goal direction).
Output has the same layout as g1soccer_kick_big.npz (G1SoccerDataset reads it as is).

python g1_4d/build_kick_only_data.py --out ~/g1_diffusion/data/g1soccer_kicks_right.npz
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from g1_4d.build_mlp_data import clip_split, kick_labels, kick_labels_full  # noqa: E402
from g1_4d.mirror53 import mirror53  # noqa: E402

D = os.path.expanduser("~/g1_diffusion/data")
DEF_IN = [f"{D}/g1soccer_kick_big.npz"] + [f"{D}/gen/gen_{i}.npz" for i in range(4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="*", default=DEF_IN)
    ap.add_argument("--out", required=True)
    ap.add_argument("--after", type=float, default=2.0, help="seconds kept after the kick tick")
    ap.add_argument("--min-before", type=float, default=1.0, help="drop episodes with less than this before the kick")
    a = ap.parse_args()

    obs_out, act_out, meta = [], [], dict(ep_length=[], ep_source=[], ep_clip=[], ep_variant=[], ep_mirrored=[],
                                         ep_kick_tick=[], ep_file=[], ep_fell=[], ep_touched=[], ep_goal=[])
    for path in a.inputs:
        d = np.load(path)
        n = len(d["ep_length"])
        out_lab = kick_labels(path, d)
        tick_lab = kick_labels_full(path, d)
        assert out_lab is not None and tick_lab is not None, f"no kick labels for {path}"
        outcome, foot = out_lab
        _, ktick = tick_lab
        fell = d["ep_fell"].astype(bool) if "ep_fell" in d else np.zeros(n, bool)
        src = d["ep_source"].astype(str) if "ep_source" in d else np.array(["cfgen"] * n)
        clips = d["ep_clip"].astype(str) if "ep_clip" in d else np.array([""] * n)
        var = d["ep_variant"].astype(str) if "ep_variant" in d else src
        st = np.concatenate([[0], np.cumsum(d["ep_length"])[:-1]])
        obs, act = d["observations"], d["actions"]
        why = Counter()
        for i in range(n):
            if str(outcome[i]) != "kick":
                why["not a kick"] += 1
                continue
            if fell[i]:
                why["fell"] += 1
                continue
            if src[i] == "hf" and clip_split(clips[i]) == "test":
                why["test clip"] += 1
                continue
            kt = int(ktick[i])
            if kt < a.min_before * 50:
                why["kick too early"] += 1
                continue
            L = int(d["ep_length"][i])
            e = min(L, kt + int(round(a.after * 50)))
            x = obs[st[i]:st[i] + e].astype(np.float32)
            u = act[st[i]:st[i] + e].astype(np.float32)
            mir = int(foot[i]) == 0
            if mir:
                x = mirror53(x).astype(np.float32)
                u = x[:, 24:53].copy()          # actions = joint targets; mirrored with the state
            k2 = min(len(x) - 1, kt + 25)            # goal = 3 m along the ball's direction 0.5 s after the kick
            dv = x[k2, 11:13] - x[kt, 11:13]
            goal = x[0, 11:13] + 3.0 * dv / max(float(np.linalg.norm(dv)), 1e-6)
            meta["ep_goal"].append(np.array([goal[0], goal[1], x[0, 13]], np.float32))
            obs_out.append(x)
            act_out.append(u)
            meta["ep_length"].append(len(x))
            meta["ep_source"].append(src[i])
            meta["ep_clip"].append(clips[i])
            meta["ep_variant"].append(var[i])
            meta["ep_mirrored"].append(mir)
            meta["ep_kick_tick"].append(kt)
            meta["ep_file"].append(os.path.basename(path))
            meta["ep_fell"].append(False)
            meta["ep_touched"].append(True)
            why["kept"] += 1
        print(f"[kick-only] {os.path.basename(path)}: {dict(why)}", flush=True)
    L = np.array(meta["ep_length"], np.int64)
    term = np.zeros(int(L.sum()), bool)
    term[np.cumsum(L) - 1] = True
    d0 = np.load(a.inputs[0])
    np.savez(os.path.expanduser(a.out), observations=np.concatenate(obs_out), actions=np.concatenate(act_out),
             terminals=term, frame_skip=d0["frame_skip"], control_hz=d0["control_hz"],
             state_names=d0["state_names"],
             **{k: np.array(v) for k, v in meta.items() if k != "ep_length"}, ep_length=L,
             ep_outcome=np.array(["kick"] * len(L)))
    c = Counter(meta["ep_source"])
    print(f"[kick-only] {len(L)} episodes ({dict(c)}), {L.sum() / 50 / 3600:.2f} h, "
          f"median {np.median(L) / 50:.1f} s, mirrored {int(np.sum(meta['ep_mirrored']))} -> {a.out}")


if __name__ == "__main__":
    main()
