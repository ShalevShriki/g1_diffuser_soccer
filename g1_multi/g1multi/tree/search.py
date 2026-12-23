"""Beam search over the ball-centric tree (Ball_Centric_Multi_Agent_Planning.md, option E + section 8).

A node = a sequence of macro-actions of whoever plays the ball, applied to M particles (model.py). Its score:

    J = P_goal - 0.1 P_saved - 0.3 P_fell + mean over particles still in play of heuristic - 0.004 * mean seconds

P_goal etc. are shares of particles, i.e. predictions of OUR model, not measured probabilities. Every edge uses its own
random numbers, fixed by (seed, action sequence) (common random numbers), so the beam and the exhaustive search score a
sequence identically (tests/test_tree_offline.py).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from g1multi.tree.model import FELL, GOAL, SAVED, Model, Particles

W_SAVED, W_FELL, W_TIME = 0.1, 0.3, 0.004


@dataclass
class Node:
    seq: tuple
    P: Particles
    score: float = -np.inf
    p_goal: float = 0.0


def score(model: Model, P: Particles):
    M = len(P.status)
    alive = P.alive
    h = model.heuristic(P)[alive].sum() / M if alive.any() else 0.0
    pg = float((P.status == GOAL).mean())
    return pg - W_SAVED * float((P.status == SAVED).mean()) - W_FELL * float((P.status == FELL).mean()) + h \
        - W_TIME * float(P.t.mean()), pg


def _expand(model, node, cands, i, seed):
    rng = np.random.default_rng([seed, *node.seq, i])
    P = model.apply(node.P, cands[i], rng)
    s, pg = score(model, P)
    return Node(node.seq + (i,), P, s, pg)


def valid_at_root(P: Particles, a, model: Model):
    if a.kind != "pass":
        return True
    K = P.atk.shape[1]
    if K < 2:
        return False
    r = P.atk[0, (P.active[0] + 1) % K]
    return float(np.linalg.norm(r - P.ball[0])) >= 1.5                        # a pass shorter than that is a tap


def beam(model: Model, root: Particles, cands, depth=3, width=8, seed=0, budget_s=1.0, max_edges=5000):
    t0 = time.time()
    rootn = Node((), root)
    rootn.score, rootn.p_goal = score(model, root)
    frontier, best, n = [rootn], None, 0
    first = [i for i, a in enumerate(cands) if valid_at_root(root, a, model)]
    for d in range(depth):
        kids = []
        for node in frontier:
            for i in (first if d == 0 else range(len(cands))):
                if n >= max_edges or time.time() - t0 > budget_s:
                    break
                c = _expand(model, node, cands, i, seed)
                n += 1
                if best is None or c.score > best.score:
                    best = c
                if c.P.alive.any():
                    kids.append(c)
        if not kids:
            break
        frontier = sorted(kids, key=lambda c: -c.score)[:width]
    top = sorted({id(c): c for c in [best] + frontier}.values(), key=lambda c: -c.score)[:3]
    log = dict(edges=n, ms=round(1000 * (time.time() - t0), 1),
               top=[dict(plan=[cands[i].label() for i in c.seq], score=round(c.score, 3), p_goal=round(c.p_goal, 3)) for c in top])
    return best, log


def exhaustive(model: Model, root: Particles, cands, depth=2, seed=0):
    """Every sequence up to `depth` (tests only)."""
    best = None
    level = [Node((), root)]
    first = [i for i, a in enumerate(cands) if valid_at_root(root, a, model)]
    for d in range(depth):
        nxt = []
        for node in level:
            for i in (first if d == 0 else range(len(cands))):
                c = _expand(model, node, cands, i, seed)
                if best is None or c.score > best.score:
                    best = c
                if c.P.alive.any():
                    nxt.append(c)
        level = nxt
    return best
