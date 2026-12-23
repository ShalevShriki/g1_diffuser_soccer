"""The tree's edges: macro-actions of the robot that plays the ball next (the active attacker). Role-relative, so the
same list works in every node and for every robot. Each macro is executed by the learned planner, one planner call
(`MultiStageAgent.touch(goal, thr)`) at a time; `request` gives that call's goal and thr. The diffusion still decides
for every call whether it is a tap (dribble) or the kick.

  shoot(aim, thr)  : calls toward a point 0.3 m inside the goal, `aim` m from its middle along the goal line, until the
                     diffusion kicks. thr = the switching distance told to the planner (trained: 2, 3, 4 m; default
                     only 2: the peer session measured 52% at the goal with 2 against 27% with 2/3/4). A goal farther
                     than CARROT m is shown CARROT m ahead on the way (peer's --carrot 4).
  dribble(angle)   : ONE call toward a point 4 m away in the direction ball->goal middle + angle, thr 2 (at 4 m the
                     measured P(kick) is 0, so it is a tap).
  kick(angle)      : ONE call toward a point 1.4 m away in the direction ball->goal middle + angle, thr 2: closer than
                     the told distance, so the measured P(kick) is 1. A short kick (~0.8-1.2 m) - several of them
                     chained = dribbling with kicks (the user's request: chain short kicks, no stronger kick).
  pass(side)       : calls toward a spot 0.7 m in front of the other attacker (side: 0, or 0.6 m to its left / right),
                     thr 2, until the kick. Afterwards the receiver plays if the ball stops within 1.8 m of it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

AIM_IN = 0.3                       # aim this far behind the goal line (as the relay)
PASS_FRONT, PASS_SIDE, RECEIVE_R = 0.7, 0.6, 1.8


@dataclass(frozen=True)
class Action:
    kind: str                      # shoot | dribble | kick | pass
    a: float = 0.0                 # shoot: aim offset (m); dribble: angle (deg); pass: side (-1, 0, +1)
    thr: float = 2.0

    def label(self) -> str:
        if self.kind == "shoot":
            return f"shoot aim {self.a:+.2f} m thr {self.thr:g}"
        if self.kind == "dribble":
            return f"dribble {self.a:+.0f} deg"
        if self.kind == "kick":
            return f"kick-step {self.a:+.0f} deg"
        return "pass " + {-1: "left", 0: "front", 1: "right"}[int(self.a)]


KICK_STEP = 1.4
CARROT = 4.0


def candidates(n_attackers: int, half_w: float = 0.45, aims=(-0.75, -0.4, 0.0, 0.4, 0.75), thrs=(2.0,),
               angles=(0, -40, 40, -80, 80), kick_angles=(0, -30, 30)):
    """aims: shares of the goal's half width."""
    c = [Action("shoot", round(a * half_w, 2), t) for a in aims for t in thrs] + [Action("dribble", float(g)) for g in angles]
    c += [Action("kick", float(g)) for g in kick_angles]
    if n_attackers >= 2:
        c += [Action("pass", float(s)) for s in (0, -1, 1)]
    return c


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)


def request(act: Action, ball, atk, active, gf):
    """Goal point and thr of the next planner call. ball (M, 2), atk (M, K, 2), active (M,) int, gf: GoalFrame.
    Returns goal (M, 2), thr (M,), receiver (M,) int (-1 if none)."""
    M = len(ball)
    thr = np.full(M, act.thr)
    rec = np.full(M, -1)
    if act.kind == "shoot":
        goal = np.repeat((gf.g + AIM_IN * gf.n + act.a * gf.t)[None], M, 0)
        d = np.linalg.norm(goal - ball, axis=1, keepdims=True)
        goal = np.where(d > CARROT, ball + (goal - ball) / np.maximum(d, 1e-6) * CARROT, goal)
    elif act.kind in ("dribble", "kick"):
        u = _unit(gf.g[None] - ball)
        c, s = np.cos(np.radians(act.a)), np.sin(np.radians(act.a))
        d = np.stack([c * u[:, 0] - s * u[:, 1], s * u[:, 0] + c * u[:, 1]], -1)
        goal, thr[:] = ball + (4.0 if act.kind == "dribble" else KICK_STEP) * d, 2.0
    else:
        rec = (active + 1) % atk.shape[1]
        r = atk[np.arange(M), rec]
        w = _unit(r - ball)
        perp = np.stack([-w[:, 1], w[:, 0]], -1)
        goal, thr[:] = r - PASS_FRONT * w + act.a * PASS_SIDE * perp, 2.0
    return goal, thr, rec
