"""ternary-grace reference forward pass for BitNet b1.58 2B4T (plain PyTorch, fp32, written from scratch).

This is the ground truth the CUDA engine is tested against. It follows the Hugging Face
`transformers` BitNet implementation (models/bitnet/modeling_bitnet.py, integrations/bitnet.py),
except that every BitLinear matmul is done *exactly* in integers:

    y = (sum_k  w_t[n,k] * x_q[k]) * weight_scale / act_scale

where w_t is in {-1,0,+1}, x_q = round(x * 127/absmax(x)) clipped to [-128,127] (int8), and the
integer dot product is exact. HF instead dequantizes to bf16 and calls F.linear, which rounds; so
tiny differences against HF are expected, and this file is the stricter of the two.

Usage:
    python ref.py MODEL_DIR --prompt "..." --n 32          # greedy generate
    python ref.py MODEL_DIR --dump OUT.pt --prompt "..."   # save per-layer activations for kernel tests
"""
import argparse
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open


def unpack_ternary(packed: torch.Tensor) -> torch.Tensor:
    """uint8 [R/4, K] -> int8 [R, K] in {-1,0,1}. Field i (bits 2i..2i+1) of packed row r is row i*R/4 + r."""
    r4 = packed.shape[0]
    out = torch.empty((4 * r4, packed.shape[1]), dtype=torch.int8, device=packed.device)
    for i in range(4):
        out[i * r4:(i + 1) * r4] = ((packed >> (2 * i)) & 3).to(torch.int8) - 1
    return out


class Weights:
    def __init__(self, model_dir, device="cuda"):
        d = Path(model_dir)
        self.cfg = json.loads((d / "config.json").read_text())
        self.t = {}
        with safe_open(str(d / "model.safetensors"), "pt", device=device) as f:
            for k in f.keys():
                v = f.get_tensor(k)
                if v.dtype == torch.uint8:
                    v = unpack_ternary(v)
                elif v.dtype == torch.bfloat16:
                    v = v.float()
                self.t[k] = v

    def __getitem__(self, k):
        return self.t[k]


def rmsnorm(x, w, eps):
    return w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))


def act_quant(x):
    """Per-token absmax int8 (BitNet b1.58 'absmax' activation quantization). Returns int values (as fp32) and scale."""
    s = 127.0 / x.abs().amax(-1, keepdim=True).clamp(min=1e-5)
    return (x * s).round().clamp(-128, 127), s


def bitlinear(x, w_t, w_scale):
    q, s = act_quant(x)
    # Exact integer dot: |q|<=128, K<=6912 -> |sum| < 2^20, exactly representable in fp32 if done in float64.
    acc = (q.double() @ w_t.double().T)
    return (acc.float() * w_scale) / s


def rope_tables(T, head_dim, theta, device):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float64) / head_dim))
    ang = torch.arange(T, device=device, dtype=torch.float64)[:, None] * inv[None]
    emb = torch.cat([ang, ang], -1)
    return emb.cos().float(), emb.sin().float()


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], -1)


def forward(W, ids, dump=None):
    """Full-sequence causal forward (no KV cache: simple and obviously right). ids: [T] -> logits [T, V]."""
    c = W.cfg
    D, H, KV, L = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], c["num_hidden_layers"]
    hd, eps = D // H, c["rms_norm_eps"]
    T = ids.shape[0]
    cos, sin = rope_tables(T, hd, c["rope_theta"], ids.device)
    x = W["model.embed_tokens.weight"][ids]
    mask = torch.full((T, T), float("-inf"), device=ids.device).triu(1)
    for l in range(L):
        p = f"model.layers.{l}."
        g = lambda n: (W[p + n + ".weight"], W[p + n + ".weight_scale"])
        h = rmsnorm(x, W[p + "input_layernorm.weight"], eps)
        q = bitlinear(h, *g("self_attn.q_proj")).view(T, H, hd).transpose(0, 1)
        k = bitlinear(h, *g("self_attn.k_proj")).view(T, KV, hd).transpose(0, 1)
        v = bitlinear(h, *g("self_attn.v_proj")).view(T, KV, hd).transpose(0, 1)
        q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
        k, v = k.repeat_interleave(H // KV, 0), v.repeat_interleave(H // KV, 0)
        a = torch.softmax(q @ k.transpose(1, 2) / math.sqrt(hd) + mask, -1) @ v
        a = a.transpose(0, 1).reshape(T, D)
        a = rmsnorm(a, W[p + "self_attn.attn_sub_norm.weight"], eps)
        x = x + bitlinear(a, *g("self_attn.o_proj"))
        h = rmsnorm(x, W[p + "post_attention_layernorm.weight"], eps)
        gt, up = bitlinear(h, *g("mlp.gate_proj")), bitlinear(h, *g("mlp.up_proj"))
        m = rmsnorm(torch.relu(gt).square() * up, W[p + "mlp.ffn_sub_norm.weight"], eps)
        x = x + bitlinear(m, *g("mlp.down_proj"))
        if dump is not None:
            dump[f"x{l}"] = x.detach().cpu()
    x = rmsnorm(x, W["model.norm.weight"], eps)
    return x @ W["model.embed_tokens.weight"].T  # tied embeddings


def greedy(W, ids, n):
    out = ids.tolist()
    for _ in range(n):
        nxt = int(forward(W, torch.tensor(out, device=ids.device))[-1].argmax())
        out.append(nxt)
        if nxt in (W.cfg["eos_token_id"], 128009):
            break
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--dump")
    a = ap.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(Path(a.model_dir) / "tokenizer.json"))
    W = Weights(a.model_dir)
    ids = torch.tensor(tok.encode(a.prompt).ids, device="cuda")
    if a.dump:
        d = {"ids": ids.cpu()}
        d["logits"] = forward(W, ids, d).cpu()
        torch.save(d, a.dump)
        print("saved", a.dump)
    out = greedy(W, ids, a.n)
    print(repr(tok.decode(out)))
