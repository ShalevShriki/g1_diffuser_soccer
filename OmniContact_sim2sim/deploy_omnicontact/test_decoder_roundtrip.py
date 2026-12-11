"""Decoder round-trip test (no trained model needed).

For each problem:
  A) run a CFgen kick (random ball, goal and kick parameters) and record its 22D states;
  B) turn that recording into a "perfect plan" at 50/frame_skip Hz, feed it through
     --reference-source Diffusion with the same ball and goal, and run CFtrack on the
     decoded reference.
     --mode direct (default): every plan step becomes the reference (DFgen_direct, 53D plan).
     --mode params: Mode A, ~6 kick parameters read from the plan, CFgen builds the kick.
If the decoder is right, B kicks about as well as A.

    python deploy_omnicontact/test_decoder_roundtrip.py --n 16 --workers 8 --mode direct --frame-skip 5
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from record_kick_dataset import _safe_run  # noqa: E402
from policy.omnicontact import dfu_state as S  # noqa: E402


def ball_heading_err_deg(r: dict) -> float | None:
    disp = r["ball_end"][:2] - r["ball_start"][:2]
    if np.linalg.norm(disp) < 0.05:
        return None
    g = r["goal"][:2] - r["ball_start"][:2]
    a = np.arctan2(disp[1], disp[0]) - np.arctan2(g[1], g[0])
    return float(np.degrees((a + np.pi) % (2 * np.pi) - np.pi))


def summary(rs: list, name: str) -> dict:
    n = len(rs)
    errs = [e for e in (ball_heading_err_deg(r) for r in rs) if e is not None]
    out = dict(
        name=name, n=n,
        touched=sum(r["touched"] for r in rs), fell=sum(r["fell"] for r in rs),
        fallbacks=sum(r.get("dfu_fallbacks", 0) for r in rs),
        ball_moved=len(errs),
        median_abs_heading_err_deg=float(np.median(np.abs(errs))) if errs else None,
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--no-randomize-kick", action="store_true")
    ap.add_argument("--mode", default="direct", choices=["direct", "params"])
    ap.add_argument("--frame-skip", type=int, default=S.FRAME_SKIP, help="plan rate = 50 / frame_skip Hz")
    ap.add_argument("--out", default=str(Path.home() / "g1_diffusion" / "roundtrip_results.json"))
    args = ap.parse_args()

    base = dict(task="kickball", randomize_kick=not args.no_randomize_kick, max_seconds=25.0,
                xml_path=None, policy=None, state_format="full")
    jobs_a = [dict(base, ep_id=i, seed=args.seed * 100003 + i) for i in range(args.n)]
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers) as pool:
        res_a = [r for r in pool.map(_safe_run, jobs_a)]
    bad = [r for r in res_a if "error" in r]
    for r in bad:
        print(f"[A] ep {r['ep_id']} failed:\n{r['error']}")
    res_a = [r for r in res_a if "error" not in r]

    jobs_b = []
    for r in res_a:
        plan = S.decimate(r["states"], args.frame_skip)
        if args.mode == "params":
            plan = plan[:, :S.STATE_DIM]
        jobs_b.append(dict(base, ep_id=r["ep_id"], seed=r["seed"], ball=r["ball_xy"],
                           goal=r["goal"][:2], plan=plan, dfu_mode=args.mode,
                           plan_hz=S.CONTROL_HZ / args.frame_skip))
    with ctx.Pool(args.workers) as pool:
        res_b = [r for r in pool.map(_safe_run, jobs_b)]
    for r in res_b:
        if "error" in r:
            print(f"[B] ep {r['ep_id']} failed:\n{r['error']}")
    by_id_b = {r["ep_id"]: r for r in res_b if "error" not in r}

    rows = []
    for a in res_a:
        b = by_id_b.get(a["ep_id"])
        if b is None:
            continue
        info = b.get("dfu_info", {})
        used = info.get("params_raw", {})
        rows.append(dict(
            ep=a["ep_id"],
            A_touched=a["touched"], B_touched=b["touched"],
            A_heading=ball_heading_err_deg(a), B_heading=ball_heading_err_deg(b),
            A_contact_tick=a["first_contact_tick"], B_contact_tick=b["first_contact_tick"],
            fallback=b.get("dfu_fallbacks", 0), reason=info.get("reason"),
            true_params={k: a["kick_params"].get(k) for k in ("standoff", "lateral", "lift_z", "strike_frames")},
            read_params={k: (round(v, 3) if isinstance(v, float) else v) for k, v in used.items()},
        ))
    for row in rows:
        print(json.dumps(row))
    sa = summary(res_a, "A: CFgen")
    sb = summary([by_id_b[i] for i in by_id_b], f"B: plan ({args.mode}, {S.CONTROL_HZ / args.frame_skip:g} Hz) -> CFtrack")
    print(json.dumps(sa))
    print(json.dumps(sb))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(dict(args=vars(args), A=sa, B=sb, rows=rows), f, indent=1, default=str)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
