import torch
from torch import nn
from . import fmha


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6, include_weight=True):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) if include_weight else None

    def forward(self, x):
        return _rms(x, self.weight, self.eps)


@torch.compile  # fused into one Triton kernel, like xformers' own RMSNorm
def _rms(x, w, eps: float):
    y = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)
    if w is not None:
        y = y * w.float()
    return y.to(x.dtype)


@torch.compile  # fused rotation of q and k (xformers does this in one Triton kernel)
def _rot2(xq, xk, c, s):
    T, D = xq.shape[1], xq.shape[-1]
    def rot(x):
        xf = x.float().view(*x.shape[:-1], D // 2, 2)
        cc = c.view(1, T, 1, 1, D // 2); ss = s.view(1, T, 1, 1, D // 2)
        o0 = xf[..., 0] * cc - xf[..., 1] * ss
        o1 = xf[..., 0] * ss + xf[..., 1] * cc
        return torch.stack([o0, o1], -1).view(x.shape).to(x.dtype)
    return rot(xq), rot(xk)


def rope_padded(xq, xk, xv, cache_k, cache_v, attn_bias, theta=10000.0, adjacents=True, **kw):
    """xq [1,T,KV,G,D], xk/xv [1,T,KV,1,D]. Rotate adjacent pairs (2i,2i+1) of q and k at positions
    seqlen-T .. seqlen-1, write k and v into the cache rows at those positions, return rotated q."""
    assert adjacents
    T, D = xq.shape[1], xq.shape[-1]
    kvlen = attn_bias.k_seqinfo.seqlen[0]
    pos = (kvlen - T + torch.arange(T, device=xq.device)).float()                    # [T]
    inv = theta ** (-torch.arange(0, D, 2, device=xq.device, dtype=torch.float32) / D)  # [D/2]
    ang = pos[:, None] * inv[None]                                                   # [T, D/2]
    c, s = ang.cos(), ang.sin()

    def rot(x):
        xf = x.float().view(*x.shape[:-1], D // 2, 2)
        cc = c.view(1, T, 1, 1, D // 2); ss = s.view(1, T, 1, 1, D // 2)
        o0 = xf[..., 0] * cc - xf[..., 1] * ss
        o1 = xf[..., 0] * ss + xf[..., 1] * cc
        return torch.stack([o0, o1], -1).view(x.shape).to(x.dtype)

    q, k = _rot2(xq, xk, c, s)
    idx = pos.long()
    cache_k[0, :, :, 0, :].index_copy_(0, idx, k[0, :, :, 0, :])
    cache_v[0, :, :, 0, :].index_copy_(0, idx, xv[0, :, :, 0, :])
    return q
