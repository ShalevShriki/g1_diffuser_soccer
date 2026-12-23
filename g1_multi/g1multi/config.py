"""Robot specs. Robot 0 is the base robot; every other robot is a copy of it with a new name and place.

    base = RobotSpec(reference_source="Diffusion", planner_addr="127.0.0.1:5555")
    team = make_team(base, n_robots=2)          # robot1 inherits planner, MLP, CF-Track, diffusion from base

Nothing here is robot-1-specific code: one RobotSpec type, one RobotAgent class, N instances.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class RobotSpec:
    name: str = "robot0"
    prefix: str = ""                  # MuJoCo name prefix in the shared world ("" = the scene's own robot)
    home_xy: tuple = (0.0, 0.0)
    home_yaw: float = 0.0
    team: int = 0
    # --- inherited by every robot unless overridden ---
    reference_source: str = "CFgen"   # CFgen (scripted) | Diffusion (planner server: 4D+MLP or 53D)
    planner_addr: str = ""            # host:port of planner4d_server.py / g1_planner_server.py
    planner_timeout: float = 120.0
    dfu_mode: str = "direct"
    dfu_n_comp: int = 0
    policy: str = ""                  # CF-Track ONNX override ("" = OmniContact default)
    extra_args: tuple = field(default_factory=tuple)   # passed to the single-robot runner argv as is


def make_team(base: RobotSpec, n_robots: int, spacing: float = 4.0, row_gap: float = 1.6,
              overrides: dict | None = None) -> list[RobotSpec]:
    """Robot 0 = base unchanged. Robot k >= 1 = base with name/prefix/home/team replaced.

    Layout: team 0 (even k) on the left at x = 0 facing +x, team 1 (odd k) at x = spacing facing -x;
    team-mates spread in y. overrides: {k: {field: value}} for a robot that should differ (e.g. its own
    planner_addr)."""
    assert n_robots >= 1
    overrides = overrides or {}
    team = []
    for k in range(n_robots):
        if k == 0:
            s = base
        else:
            side = k % 2
            row = k // 2
            y = 0.0 if row == 0 else row_gap * ((row + 1) // 2) * (1 if row % 2 else -1)
            s = replace(base, name=f"robot{k}", prefix=f"r{k}_", team=side,
                        home_xy=(base.home_xy[0] + spacing * side, base.home_xy[1] + y),
                        home_yaw=base.home_yaw + (math.pi if side else 0.0))
        if k in overrides:
            s = replace(s, **overrides[k])
        team.append(s)
    return team
