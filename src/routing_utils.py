"""Small routing helpers shared by the memory branch: causal window mean
and the query normalisation wrapper (carried over from coe_peer v1)."""
from __future__ import annotations

import torch
import torch.nn as nn


def causal_window_mean(x: torch.Tensor, window: int) -> torch.Tensor:
    """x: [B, T, d] -> causal mean of the trailing `window` tokens at each position."""
    if window <= 1:
        return x
    B, T, D = x.shape
    cumsum = torch.cumsum(x, dim=1)
    zero = torch.zeros(B, 1, D, device=x.device, dtype=x.dtype)
    cumsum = torch.cat([zero, cumsum], dim=1)  # [B, T+1, D]
    idx = torch.arange(T, device=x.device)
    start = torch.clamp(idx - window + 1, min=0)
    window_sum = cumsum[:, idx + 1, :] - cumsum[:, start, :]
    denom = (idx - start + 1).clamp(min=1).to(x.dtype).view(1, T, 1)
    return window_sum / denom


class QueryNorm(nn.Module):
    def __init__(self, dim: int, kind: str):
        super().__init__()
        self.kind = kind
        if kind == "rmsnorm":
            self.norm = nn.RMSNorm(dim)
        elif kind == "layernorm":
            self.norm = nn.LayerNorm(dim)
        elif kind == "batchnorm":
            self.norm = nn.BatchNorm1d(dim)
        else:
            raise ValueError(kind)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.kind == "batchnorm":
            shape = x.shape
            return self.norm(x.reshape(-1, shape[-1])).reshape(shape)
        return self.norm(x)
