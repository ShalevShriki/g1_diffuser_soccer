"""Client for the comp_diffuser G1 planner server.

The server (comp_diffuser_release/diffuser/g1_soccer/g1_planner_server.py) runs in the
comp_diffuser conda env (Python 3.9, GPU); OmniContact runs in Python 3.11. Messages are
plain .npz bytes over multiprocessing.connection, so no pickle crosses the two versions.

Request  npz: start (22,), goal (3,), task (str), optional n_comp (segments K; 0 = server chooses)
Response npz: plan (H, D) world-frame states (D = 22 or 53, see dfu_state), plan_hz, or error (str)
"""
from __future__ import annotations

import io
import os
import threading
from multiprocessing.connection import Client

import numpy as np

DEFAULT_AUTHKEY = os.environ.get("G1_PLANNER_AUTHKEY", "g1soccer").encode()


def pack(**arrays) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, **{k: np.asarray(v) for k, v in arrays.items()})
    return buf.getvalue()


def unpack(data: bytes) -> dict:
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def parse_addr(addr: str) -> tuple[str, int]:
    host, _, port = str(addr).rpartition(":")
    return (host or "127.0.0.1", int(port))


class PlannerClient:
    def __init__(self, addr: str, timeout: float = 30.0, authkey: bytes = DEFAULT_AUTHKEY, n_comp: int | None = None):
        self.addr = parse_addr(addr)
        self.timeout = float(timeout)
        self.authkey = authkey
        self.n_comp = n_comp
        self.last_plan_hz = 10.0

    def _call(self, fn):
        """Run fn in a thread and give up after the timeout. multiprocessing.connection has no
        timeout on connect/handshake, and a planner call must never block the robot."""
        box = {}

        def run():
            try:
                box["value"] = fn()
            except BaseException as exc:  # re-raised in the caller's thread
                box["error"] = exc

        t = threading.Thread(target=run, daemon=True)
        t.start()
        t.join(self.timeout + 5.0)
        if t.is_alive():
            raise TimeoutError(f"planner {self.addr} did not answer within {self.timeout + 5.0:.0f}s")
        if "error" in box:
            raise box["error"]
        return box["value"]

    def plan(self, start: np.ndarray, goal: np.ndarray, task: str) -> np.ndarray:
        return self._call(lambda: self._plan(start, goal, task))

    def _plan(self, start: np.ndarray, goal: np.ndarray, task: str) -> np.ndarray:
        req = dict(start=np.asarray(start, np.float32), goal=np.asarray(goal, np.float32), task=np.array(task))
        if self.n_comp is not None:
            req["n_comp"] = np.int64(self.n_comp)
        with Client(self.addr, authkey=self.authkey) as conn:
            conn.send_bytes(pack(**req))
            if not conn.poll(self.timeout):
                raise TimeoutError(f"no plan from {self.addr} within {self.timeout:.0f}s")
            reply = unpack(conn.recv_bytes())
        if "error" in reply:
            raise RuntimeError(f"planner server error: {reply['error']}")
        self.last_plan_hz = float(reply["plan_hz"]) if "plan_hz" in reply else 10.0
        return reply["plan"].astype(np.float32)

    def ping(self) -> dict:
        return self._call(self._ping)

    def _ping(self) -> dict:
        with Client(self.addr, authkey=self.authkey) as conn:
            conn.send_bytes(pack(cmd=np.array("ping")))
            if not conn.poll(self.timeout):
                raise TimeoutError("ping timed out")
            return unpack(conn.recv_bytes())
