"""RMSNorm, computed in fp32.

Spec 3 puts an RMSNorm on the recurrent state h before the gated readout, and
spec 7 trains in bf16 (fp16 on Turing) with fp32 master weights. A norm whose
reduction runs in the autocast dtype loses the thing it exists to measure, so
the mean-square is accumulated in fp32 and the result cast back.

HeadRMSNorm is the v0.3 readout norm (M2 stage 2 R8): one RMS per decay head,
so a slow head carrying large writes cannot drown a fast head at readout.
"""

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)

    def extra_repr(self) -> str:
        return f"dim={self.weight.numel()}, eps={self.eps}"


class HeadRMSNorm(nn.Module):
    """Per-head RMSNorm over flattened [..., n_heads * head_dim] tensors.

    Keeps a 1-D weight [n_heads * head_dim] so trainer.py's ndim < 2 rule leaves
    it undecayed, and accepts only flattened [..., width] inputs so H = 1 cannot
    collide with T = 1.
    """

    def __init__(self, n_heads: int, head_dim: int, eps: float = 1e-6):
        super().__init__()
        if n_heads < 1 or head_dim < 1:
            raise ValueError(f"n_heads ({n_heads}) and head_dim ({head_dim}) must be >= 1")
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.width = n_heads * head_dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(self.width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.width:
            raise ValueError(
                f"expected last dimension {self.width} ({self.n_heads} x {self.head_dim}), "
                f"got {tuple(x.shape)}"
            )
        dtype = x.dtype
        grouped = x.float().reshape(*x.shape[:-1], self.n_heads, self.head_dim)
        normed = grouped * torch.rsqrt(grouped.pow(2).mean(-1, keepdim=True) + self.eps)
        flat = normed.reshape_as(x)
        return (flat * self.weight.float()).to(dtype)

    def extra_repr(self) -> str:
        return f"n_heads={self.n_heads}, head_dim={self.head_dim}, eps={self.eps}"
