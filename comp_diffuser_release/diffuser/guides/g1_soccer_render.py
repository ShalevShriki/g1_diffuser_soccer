"""Placeholder renderer for the G1 soccer planner.

The OGBench renderers need an OGBench environment; the G1 data comes from
OmniContact/MuJoCo instead. Training runs with sample_freq=0, so nothing is
rendered; this class only satisfies the trainer's constructor.
"""
from types import SimpleNamespace


class G1SoccerRenderer_Stub:
    def __init__(self, env, observation_dim=None):
        self.env = SimpleNamespace(name=str(env))

    def composite(self, savepath, *args, **kwargs):
        return None

    def renders(self, *args, **kwargs):
        return None
