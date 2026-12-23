"""Crash-safe parallel episode generation: robust_pool.run_jobs in batches.

A plain multiprocessing.Pool hangs forever when a worker is killed by the Slurm memory limit (2026-12-11:
gen_walk / gen_dribble shards sat 10 h at 85 GB). robust_pool saves every result to <parts>/<key>.pkl as it
arrives (a rerun resumes) and restarts the pool if a worker dies; running it in batches of
workers * per_worker jobs also gives every batch fresh worker processes, so memory that a worker keeps
from one simulated episode to the next cannot pile up.
"""
from __future__ import annotations

import os
import pickle
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "OmniContact_sim2sim", "deploy_omnicontact"))


def run_batched(fn, jobs, parts_dir, workers, per_worker=8, key=lambda j: f"{j['ep_id']:06d}"):
    """Runs fn on every job (skipping ones already in parts_dir); returns all results in job order."""
    from robust_pool import load_parts, run_jobs
    keys = [key(j) for j in jobs]
    step = max(1, workers * per_worker)
    for k in keys:                                    # a rerun repeats the episodes that ended in an error
        f = os.path.join(parts_dir, f"{k}.pkl")
        if os.path.exists(f) and os.path.getsize(f) < 20000:
            with open(f, "rb") as fh:
                bad = "error" in pickle.load(fh)
            if bad:
                os.remove(f)
    for s in range(0, len(jobs), step):
        for n_done, _, res in run_jobs(fn, jobs[s:s + step], keys[s:s + step], parts_dir, workers):
            if "error" in res:
                print(f"[pool] ep {res.get('ep_id')} ERROR {res['error'].splitlines()[-1]}", flush=True)
        print(f"[pool] {min(s + step, len(jobs))}/{len(jobs)} episodes done", flush=True)
    return load_parts(parts_dir, keys)
