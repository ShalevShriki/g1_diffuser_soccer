"""Where the single-robot code lives. g1_multi only IMPORTS it; it never writes there.

The single-robot stack (OmniContact runner, CF-Track, CFgen, DFgen_direct, planner client, 4D diffusion +
MLP planner server) is the other session's work in g1_4d_mlp. Point G1_BASE elsewhere to use another copy.
"""
from __future__ import annotations

import os
import sys

BASE = os.path.abspath(os.environ.get("G1_BASE", "/home/projects/crml-prj10844/g1_4d_mlp"))
OC = os.path.join(BASE, "OmniContact_sim2sim")
DEPLOY = os.path.join(OC, "deploy_omnicontact")
G1_XML = os.path.join(OC, "g1_description", "g1_29dof.xml")
KICK_SCENE = os.path.join(OC, "g1_description", "omnicontact_kick_ball.xml")
ORIGINAL_RUNNER = os.path.join(DEPLOY, "run_skill_omnicontact.py")


def setup() -> None:
    """Make the single-robot modules importable (same paths record_kick_dataset.py / gen_walk.py use)."""
    for p in (BASE, OC, DEPLOY):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ.setdefault("OMNICONTACT_ORT_THREADS", "1")   # one ORT thread per CF-Track (robust_pool.py)
    os.environ.setdefault("MUJOCO_GL", "egl")
