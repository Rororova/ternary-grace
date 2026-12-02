import torch
import torch.nn.functional as F
from . import attn_bias


class flash:  # noqa: N801  (only referenced as op=fmha.flash.FwOp)
    FwOp = None


def memory_efficient_attention_forward(xq, cache_k, cache_v, bias, op=None):
    """xq [1,T,KV,G,D]; cache [1,L,KV,G(expanded),D]. Causal over the first seqlen cache rows."""
    _, T, KV, G, D = xq.shape
    L = cache_k.shape[1]
    q = xq[0].reshape(T, KV * G, D).transpose(0, 1)[None]          # [1, H, T, D]
    k = cache_k[0, :, :, 0, :].transpose(0, 1)[None]               # [1, KV, L, D]
    v = cache_v[0, :, :, 0, :].transpose(0, 1)[None]
    kvlen = bias.k_seqinfo.seqlen[0]
    qpos = kvlen - T + torch.arange(T, device=xq.device)
    mask = torch.arange(L, device=xq.device)[None, :] <= qpos[:, None]   # [T, L]
    o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)  # [1, H, T, D]
    return o[0].transpose(0, 1).reshape(1, T, KV, G, D)
