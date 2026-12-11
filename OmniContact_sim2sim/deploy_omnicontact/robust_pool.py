"""Run many simulation jobs in worker processes without losing work.

multiprocessing.Pool waits forever for the task of a worker that was killed (e.g. by the
Slurm memory limit). Here:
  * every result is pickled to <parts_dir>/<key>.pkl as soon as it arrives, and jobs whose
    file exists are skipped, so a rerun of the same command resumes;
  * a killed worker breaks the pool (BrokenProcessPool); the pool is restarted with fewer
    workers and the remaining jobs continue;
  * if no job finishes for stall_seconds, the pool is killed and restarted (a hang is never
    silent). max_tasks_per_child is NOT used: in Python 3.11 ProcessPoolExecutor stops
    replacing retired workers (seen 2026-12-07: every shard hung after workers x 10 jobs);
  * each worker uses one onnxruntime / BLAS thread (OMNICONTACT_ORT_THREADS=1, OMP_NUM_THREADS=1):
    by default every worker would start one thread per core of the node.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, TimeoutError as FutTimeout, as_completed
from concurrent.futures.process import BrokenProcessPool
from typing import Callable, Iterator


def _limit_threads() -> None:
    for k in ("OMNICONTACT_ORT_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")


def _kill(ex: ProcessPoolExecutor) -> None:
    for p in list((getattr(ex, "_processes", None) or {}).values()):
        try:
            p.kill()
        except Exception:  # noqa: BLE001
            pass
    ex.shutdown(wait=False, cancel_futures=True)


def run_jobs(fn: Callable, jobs: list, keys: list, parts_dir: str, workers: int,
             max_restarts: int = 6, stall_seconds: float = 900.0) -> Iterator[tuple[int, int, dict]]:
    """Yields (n_done, n_total, result) for every job that finishes in this call."""
    _limit_threads()
    os.makedirs(parts_dir, exist_ok=True)
    path = lambda k: os.path.join(parts_dir, f"{k}.pkl")  # noqa: E731
    todo = [(k, j) for k, j in zip(keys, jobs) if not os.path.exists(path(k))]
    n_total = len(jobs)
    n_done = n_total - len(todo)
    if n_done:
        print(f"[pool] resuming: {n_done}/{n_total} jobs already done in {parts_dir}", flush=True)
    for attempt in range(max_restarts + 1):
        if not todo:
            return
        ex = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"))
        futs = {ex.submit(fn, j): k for k, j in todo}
        pending = set(futs)
        try:
            while pending:
                # as_completed's timeout counts from its own start, so restart it after each result
                f = next(as_completed(pending, timeout=stall_seconds))
                pending.discard(f)
                res = f.result()
                tmp = path(futs[f]) + ".tmp"
                with open(tmp, "wb") as fh:
                    pickle.dump(res, fh)
                os.replace(tmp, path(futs[f]))
                n_done += 1
                yield n_done, n_total, res
            ex.shutdown(wait=True)
        except BrokenProcessPool:
            _kill(ex)
            workers = max(2, (workers * 2) // 3)
            print(f"[pool] a worker died (memory limit?); restarting with {workers} workers", flush=True)
            time.sleep(5)
        except FutTimeout:
            _kill(ex)
            print(f"[pool] no job finished for {stall_seconds:.0f}s; killing the pool and restarting", flush=True)
            time.sleep(5)
        todo = [(k, j) for k, j in todo if not os.path.exists(path(k))]
    if todo:
        print(f"[pool] giving up on {len(todo)} jobs after {max_restarts} restarts", flush=True)


def load_parts(parts_dir: str, keys: list) -> list:
    out = []
    for k in keys:
        p = os.path.join(parts_dir, f"{k}.pkl")
        if os.path.exists(p):
            with open(p, "rb") as fh:
                out.append(pickle.load(fh))
    return out
