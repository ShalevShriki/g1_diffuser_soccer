"""The reference MLP: torch model for training + a numpy forward pass for inference.

The OmniContact env (Python 3.11) has no torch, so trained weights are also written as a
plain .npz (export_npz) and run by NumpyMLP.
"""
from __future__ import annotations

import json

import numpy as np

from g1_4d.state4d import R_CONT_DIMS, REST_DIM


def contact_cols(k_out: int) -> np.ndarray:
    """Columns of the flattened (K*36) target that are contact logits."""
    return np.concatenate([np.arange(k * REST_DIM + R_CONT_DIMS, (k + 1) * REST_DIM) for k in range(k_out)])


def cont_cols(k_out: int) -> np.ndarray:
    return np.concatenate([np.arange(k * REST_DIM, k * REST_DIM + R_CONT_DIMS) for k in range(k_out)])


try:
    import torch
    import torch.nn as nn

    class RefMLP(nn.Module):
        def __init__(self, in_dim, out_dim, hidden=1024, layers=4, dropout=0.0):
            super().__init__()
            mods, d = [], in_dim
            for _ in range(layers):
                mods += [nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.SiLU()]
                if dropout > 0:
                    mods.append(nn.Dropout(dropout))
                d = hidden
            mods.append(nn.Linear(d, out_dim))
            self.net = nn.Sequential(*mods)
            self.register_buffer("x_mean", torch.zeros(in_dim))
            self.register_buffer("x_std", torch.ones(in_dim))
            self.register_buffer("y_mean", torch.zeros(out_dim))
            self.register_buffer("y_std", torch.ones(out_dim))

        def forward(self, x_raw):
            """raw input -> normalised output (contact columns are logits, mean 0 / std 1)."""
            return self.net((x_raw - self.x_mean) / self.x_std)

        def denorm(self, y_n):
            return y_n * self.y_std + self.y_mean

    def export_npz(model: "RefMLP", path: str, meta: dict):
        arrs, li = {}, 0
        for m in model.net:
            if isinstance(m, nn.Linear):
                arrs[f"L{li}_W"] = m.weight.detach().cpu().numpy().T.astype(np.float32)
                arrs[f"L{li}_b"] = m.bias.detach().cpu().numpy().astype(np.float32)
            elif isinstance(m, nn.LayerNorm):
                arrs[f"L{li}_ln_g"] = m.weight.detach().cpu().numpy().astype(np.float32)
                arrs[f"L{li}_ln_b"] = m.bias.detach().cpu().numpy().astype(np.float32)
                li += 1
        for k in ("x_mean", "x_std", "y_mean", "y_std"):
            arrs[k] = getattr(model, k).detach().cpu().numpy().astype(np.float32)
        arrs["meta_json"] = np.array(json.dumps(meta))
        np.savez(path, **arrs)
except ImportError:  # numpy-only environments
    torch = None


class NumpyMLP:
    """Same forward pass as RefMLP (eval mode), from export_npz weights."""

    def __init__(self, path: str):
        z = np.load(path, allow_pickle=False)
        self.meta = json.loads(str(z["meta_json"]))
        self.layers = []
        i = 0
        while f"L{i}_W" in z:
            ln = (z[f"L{i}_ln_g"], z[f"L{i}_ln_b"]) if f"L{i}_ln_g" in z else None
            self.layers.append((z[f"L{i}_W"], z[f"L{i}_b"], ln))
            i += 1
        self.x_mean, self.x_std = z["x_mean"], z["x_std"]
        self.y_mean, self.y_std = z["y_mean"], z["y_std"]

    def __call__(self, x_raw: np.ndarray) -> np.ndarray:
        """raw input (N, in) -> raw output (N, out); contact columns stay logits."""
        h = (np.asarray(x_raw, np.float32) - self.x_mean) / self.x_std
        for W, b, ln in self.layers:
            h = h @ W + b
            if ln is not None:
                mu = h.mean(-1, keepdims=True)
                var = h.var(-1, keepdims=True)
                h = (h - mu) / np.sqrt(var + 1e-5) * ln[0] + ln[1]
                h = h / (1.0 + np.exp(-h))
        return h * self.y_std + self.y_mean
