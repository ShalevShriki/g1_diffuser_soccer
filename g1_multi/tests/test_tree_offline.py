"""Offline checks of the tree planner (no MuJoCo, no planner server).

    python tests/test_tree_offline.py
1. beam search with a beam wider than the tree == exhaustive search (same best sequence and score), depth 2;
2. keeper moved to one side of the goal -> the chosen shot aims at the other side;
3. one decision (depth 3, beam 8, 32 particles) is fast enough to replan after every touch;
4. without a keeper the model predicts more goals than with one.
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from g1multi.tree.actions import Action, candidates  # noqa: E402
from g1multi.tree.keeper import KeeperCfg  # noqa: E402
from g1multi.tree.model import Field, Model, Outcomes, Particles  # noqa: E402
from g1multi.tree.search import beam, exhaustive  # noqa: E402

OUT = Outcomes(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs/tree/outcomes.json"))
GOAL = (5.0, 0.0, 0.0)


def root(ball=(1.4, 0.0), atk=((0.0, 0.0), (3.2, -1.5)), M=32):
    return Particles.single(ball, atk, 0, M)


def test_beam_equals_exhaustive():
    m = Model(Field(GOAL), OUT)
    c = candidates(2)
    r = root(ball=(3.6, 0.3), atk=((3.0, 0.3), (3.4, -1.4)))
    b, _ = beam(m, r, c, depth=2, width=10 ** 6, seed=3, budget_s=1e9, max_edges=10 ** 9)
    e = exhaustive(m, r, c, depth=2, seed=3)
    assert b.seq == e.seq and abs(b.score - e.score) < 1e-12, (b.seq, b.score, e.seq, e.score)
    print(f"1. beam = exhaustive: {[c[i].label() for i in b.seq]} score {b.score:.3f}")


class ExactKicks(Outcomes):
    """Made-up outcomes without errors: a tap moves the ball 0.5 m, a kick 3 m, both exactly toward the call's goal."""

    def __init__(self):
        one = lambda v: np.array([v], float)  # noqa: E731
        self.tap = dict(along=one(0.5), lateral=one(0.0), dur=one(5.0), fell=one(0))
        self.kick = dict(along=one(3.0), lateral=one(0.0), dur=one(5.0), fell=one(0))
        self.pk = np.array([[float(b <= t) for b in self.BINS[1:]] for t in self.THRS])
        self.p_fall = dict(tap=0.0, kick=0.0)


def test_keeper_geometry():
    """Ball 1.1 m out and 0.8 m to the side; the keeper stands on the ball -> goal-middle line (s = +0.18)."""
    from g1multi.tree.keeper import keeper_target
    from g1multi.tree.model import GOAL as G, SAVED as S
    r = root(ball=(3.9, 0.8), atk=((3.4, 0.8), (2.0, -2.0)), M=1)
    kc = KeeperCfg()
    s_k = float(keeper_target(kc, Field(GOAL).gf.local(np.array([3.9, 0.8]))))
    res = {}
    for name, k in (("keeper", kc), ("no keeper", None)):
        m = Model(Field(GOAL, keeper=k), ExactKicks())
        res[name] = {a: int(m.apply(r, Action("shoot", a, 3.0), np.random.default_rng(0)).status[0]) for a in (-0.25, 0.0, 0.25)}
    assert res["keeper"][0.0] == S and res["no keeper"][0.0] == G, res          # through the keeper: saved; empty: goal
    assert res["keeper"][0.25] == G, res                                         # near post, outside its reach: goal
    print(f"2. keeper at s = {s_k:+.2f} m; exact shots by aim (1 goal, 2 saved, 3 miss): {res}")


def test_speed():
    m = Model(Field(GOAL), OUT)
    c = candidates(2)
    t = time.time()
    b, log = beam(m, root(), c, depth=3, width=8, seed=0)
    dt = time.time() - t
    assert dt < 2.0, dt
    print(f"3. one decision: {log['edges']} edges, {1000 * dt:.0f} ms; best {[c[i].label() for i in b.seq]} "
          f"(P_goal {b.p_goal:.2f}, score {b.score:.3f})")


def test_keeper_matters():
    c = candidates(2)
    pg = {}
    for name, k in (("no keeper", None), ("keeper", KeeperCfg())):
        m = Model(Field(GOAL, keeper=k), OUT)
        b, _ = beam(m, root(ball=(3.9, 0.0), atk=((3.4, 0.0), (3.0, -1.5)), M=256), c, depth=2, width=8, seed=0, budget_s=10)
        pg[name] = b.p_goal
    assert pg["no keeper"] > pg["keeper"], pg
    print(f"4. predicted P_goal of the best plan from 1.1 m: {pg}")


if __name__ == "__main__":
    test_beam_equals_exhaustive()
    test_keeper_geometry()
    test_speed()
    test_keeper_matters()
    print("all tree offline tests passed")
