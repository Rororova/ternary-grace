"""Convert microsoft/bitnet-b1.58-2B-4T (HF safetensors) into a ternary-grace .tg file.

Layout choices (each one exists to make a GPU kernel simpler or faster):
  * Ternary matrices are stored row-major as 2-bit codes (value + 1), 16 weights per uint32.
    Element k of a row sits in word k // 16, byte b = k % 4, bit pair j = (k % 16) // 4, so one
    uint32 unpacks into four int8x4 words that line up with four consecutive int8x4 activation words
    for __dp4a (16 weights per word -> 4 dp4a instructions).
  * q, k, v are fused into one [3840, 2560] matrix (one kernel launch, one activation quantization).
  * q and k rows are permuted inside every 128-wide head so that rotate-half RoPE pairs (i, i+64) become
    adjacent rows (2i, 2i+1). The attention dot q.k is unchanged because both get the same permutation.
  * gate and up rows are interleaved (gate_i, up_i, gate_i+1, ...) so one warp computes both and applies
    relu(gate)^2 * up in its epilogue.
  * Every matrix gets a per-row fp32 scale array (all rows of one HF matrix share its weight_scale).

  * --base3 (file version 3): 5 ternary weights per byte instead of 4 (3^5 = 243 <= 256), 20 per uint32, 1.6 bits
    per weight: 20% fewer bytes. Byte j of word w holds weights 20w + 4i + j for digits i = 0..4 (most significant
    first), so digit i of all four bytes is one int8x4 that lines up with activation word 5w + i. A byte stores
    ceil(n * 256 / 243) for the base-3 number n, which lets the engine pull out each digit by multiplying by 3 and
    keeping the high bits, with no division (the trick llama.cpp uses for its TQ1_0 format). Rows are padded to a
    multiple of 80 weights (6912 -> 6960) with zero weights.

File: 64-byte header (magic 'TGRC', version, dims as int32), then arrays at 256-byte-aligned offsets in a
fixed order that the engine reads back.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

MAGIC = b"TGRC"
HEAD_G = 128  # int8 head: one fp32 scale per 128 values of each vocabulary row


def unpack_ternary(packed):  # uint8 [R/4, K] -> int8 [R, K]
    r4 = packed.shape[0]
    out = torch.empty((4 * r4, packed.shape[1]), dtype=torch.int8)
    for i in range(4):
        out[i * r4:(i + 1) * r4] = ((packed >> (2 * i)) & 3).to(torch.int8) - 1
    return out


def pack_rows(w):
    """int8 [N, K] in {-1,0,1} -> uint32 [N, K/16] with the dp4a-friendly bit order described above."""
    n, k = w.shape
    assert k % 16 == 0
    c = (w.to(torch.int32) + 1).reshape(n, k // 16, 4, 4)  # [.., j (bit pair), b (byte)]
    word = torch.zeros((n, k // 16), dtype=torch.int64)
    for j in range(4):
        for b in range(4):
            word |= c[:, :, j, b].to(torch.int64) << (8 * b + 2 * j)
    return word.to(torch.int64).numpy().astype(np.uint32)


def pack_rows_base3(w):
    """int8 [N, K] in {-1,0,1} -> uint32 [N, KP/20], KP = K rounded up to 80, in the base-3 layout described above."""
    n, k = w.shape
    kp = (k + 79) // 80 * 80
    c = torch.ones((n, kp), dtype=torch.int64)          # digit 1 = weight 0 (padding)
    c[:, :k] = w.to(torch.int64) + 1
    c = c.reshape(n, kp // 20, 5, 4)                      # [.., i (digit), j (byte)]
    val = sum(c[:, :, i, :] * 3 ** (4 - i) for i in range(5))   # [n, words, 4], 0..242
    q = (val * 256 + 242) // 243                          # ceil(val * 256 / 243) < 256
    word = sum(q[:, :, j] << (8 * j) for j in range(4))
    return word.numpy().astype(np.uint32)


def rope_perm(n_heads, hd=128):
    """New row r -> old row. Within a head: new 2i <- old i, new 2i+1 <- old i + hd/2."""
    idx = []
    for h in range(n_heads):
        for i in range(hd // 2):
            idx += [h * hd + i, h * hd + i + hd // 2]
    return torch.tensor(idx)


def main(model_dir, out_path, base3=False):
    VERSION = 3 if base3 else 2
    pack = pack_rows_base3 if base3 else pack_rows
    d = Path(model_dir)
    cfg = json.loads((d / "config.json").read_text())
    D, F, H, KV, L, V = (cfg[k] for k in ("hidden_size", "intermediate_size", "num_attention_heads",
                                         "num_key_value_heads", "num_hidden_layers", "vocab_size"))
    hd = D // H
    f = safe_open(str(d / "model.safetensors"), "pt")
    T = lambda k: f.get_tensor(k)

    arrays = []
    def add(a):
        arrays.append(np.ascontiguousarray(a))

    for l in range(L):
        p = f"model.layers.{l}."
        tern = lambda n: unpack_ternary(T(p + n + ".weight"))
        sc = lambda n: float(T(p + n + ".weight_scale").float())
        add(T(p + "input_layernorm.weight").float().numpy())
        add(T(p + "self_attn.attn_sub_norm.weight").float().numpy())
        add(T(p + "post_attention_layernorm.weight").float().numpy())
        add(T(p + "mlp.ffn_sub_norm.weight").float().numpy())
        q = tern("self_attn.q_proj")[rope_perm(H, hd)]
        k = tern("self_attn.k_proj")[rope_perm(KV, hd)]
        v = tern("self_attn.v_proj")
        add(pack(torch.cat([q, k, v])))
        add(np.concatenate([np.full(D, sc("self_attn.q_proj")), np.full(KV * hd, sc("self_attn.k_proj")),
                            np.full(KV * hd, sc("self_attn.v_proj"))]).astype(np.float32))
        add(pack(tern("self_attn.o_proj")))
        add(np.full(D, sc("self_attn.o_proj"), np.float32))
        g, u = tern("mlp.gate_proj"), tern("mlp.up_proj")
        gu = torch.stack([g, u], 1).reshape(2 * F, D)  # interleave rows
        add(pack(gu))
        add(np.tile(np.array([sc("mlp.gate_proj"), sc("mlp.up_proj")], np.float32), F))
        add(pack(tern("mlp.down_proj")))
        add(np.full(D, sc("mlp.down_proj"), np.float32))
        print(f"layer {l} packed", end="\r", flush=True)

    add(T("model.norm.weight").float().numpy())
    emb = T("model.embed_tokens.weight")  # bf16 [V, D]; tied lm_head
    add(emb.view(torch.int16).numpy())
    # v2: int8 copy of the tied head for the guaranteed-exact candidate search (see engine head8 / tools/head_bound_study.py)
    e = emb.float().view(V, D // HEAD_G, HEAD_G)
    sc = e.abs().amax(-1, keepdim=True).clamp(min=1e-12) / 127.0
    add((e / sc).round().clamp(-127, 127).to(torch.int8).view(V, D).numpy())
    add(sc.view(V, D // HEAD_G).numpy().astype(np.float32))

    hdr = struct.pack("<4s15i", MAGIC, VERSION, D, F, H, KV, L, V, hd,
                      int(cfg["bos_token_id"]), int(cfg["eos_token_id"]), 128009, 0, 0, 0, 0)
    hdr = hdr.ljust(256, b"\0")
    with open(out_path, "wb") as fo:
        fo.write(hdr)
        for a in arrays:
            fo.write(a.tobytes())
            pad = (-fo.tell()) % 256
            fo.write(b"\0" * pad)
        size = fo.tell()
    # rope tables are computed by the engine (theta from cfg is stored in a side json for transparency)
    (Path(out_path).with_suffix(".json")).write_text(json.dumps(
        {"source": str(d), "rope_theta": cfg["rope_theta"], "rms_norm_eps": cfg["rms_norm_eps"], "bytes": size}, indent=1))
    print(f"\nwrote {out_path}: {size / 1e6:.1f} MB")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--base3"]
    main(args[0], args[1], base3="--base3" in sys.argv)
