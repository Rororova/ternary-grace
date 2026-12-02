# ternary-grace

A from-scratch CUDA inference engine for **BitNet b1.58 2B4T** (weights are only −1, 0, +1) on the
**NVIDIA GB10** (DGX Spark, sm_121). One `.cu` file, no frameworks.

**~200 tok/s single-stream decode** (190–220 depending on the session), against **117 tok/s** for
Microsoft's own BitNet GPU pipeline on the same machine.

## Why it's fast

At batch 1, decoding is limited by memory bandwidth (GB10: 273 GB/s), not arithmetic. Every token has to
read every weight once, so speed comes from reading fewer bytes and reading them at full speed:

| per-token bytes | size |
|---|---|
| ternary layers (2-bit packed, 2.08 B weights) | 521 MB |
| output layer, bf16 (what Microsoft's pipeline reads) | 657 MB |
| output layer, **int8 group-128 + exact rescoring** (ours) | 333 MB + a few rows |

- **Exact int8 output layer.** The tied 128256×2560 head is scored in int8 with a per-row error bound
  `Σ_g (s_g/2)·‖x_g‖₁`. Every row whose upper bound reaches the best lower bound is rescored in bf16, so the
  chosen token is **guaranteed identical** to the bf16 head (verified 736/736 positions; ~5 candidates on
  average, 58 at most). int4 can't work this way: the bound is too loose and every row survives
  (`tools/head_bound_study.py`).
- **Fused matrices.** q/k/v are one matrix and gate/up are interleaved into one, so each launch is large
  enough to run near peak bandwidth. RoPE, the KV-cache write, relu²·up and the residual add are done in the
  matmul epilogues.
- **dp4a-friendly packing.** 16 ternary weights per `uint32`, laid out so that one word unpacks into four
  int8x4 operands that line up with the int8 activations.
- **CUDA graph + programmatic dependent launch** on every kernel, so each kernel's weight loads overlap the
  tail of the previous kernel.

## Results (GB10, batch 1, greedy, 128 tokens)

| engine | decode |
|---|---|
| **ternary-grace** | **190–220 tok/s** (4.5–5.3 ms/token) |
| Microsoft BitNet GPU pipeline (`gpu/generate.py`, CUDA graphs) | 117 tok/s (8.55 ms/token) |
| Microsoft bitnet.cpp, CPU, 20 cores | 9.3 tok/s |

Where Microsoft's time goes, from a clean profile: W2A8 matmuls 2.55 ms, bf16 head (cuBLAS) 3.92 ms,
attention + activation quantisation 0.53 ms, other small ops 1.50 ms. Even if every small op cost nothing,
it would reach ~143 tok/s.

Kernel against kernel, the matmuls are at parity with Microsoft's `bitlinear_int8xint2`
(`engine/kbench.cu`, µs):

| shape | ternary-grace | Microsoft |
|---|---|---|
| qkv 3840×2560 | 12.9–13.6 | 13.1–14.4 |
| o 2560×2560 | 10.4–10.7 | 10.0–12.2 |
| gate+up 13824×2560 | 36.6–42.2 | 39.1–43.9 |
| down 2560×6912 | 22.3–25.7 | 21.9–22.7 |

The difference end to end is the output layer. `down` is currently our weakest kernel.

**Comparison notes.** Microsoft's pipeline needs xformers ops that the only aarch64 build (0.0.36) no
longer ships, so `compare/xf_shim` provides graph-capturable PyTorch versions, with norm and RoPE fused by
`torch.compile`; their kernel and model code are unchanged. Their kernel was rebuilt for sm_121, and
bitnet.cpp needed a one-line compile fix (both in `compare/patches/`). The Spark's CPU and GPU share one memory
system, so desktop activity shifts results by ~10% between sessions: compare numbers within one session.

## Correctness

- `ref/ref.py`: an independent PyTorch reference with exact integer matmuls. It matches Hugging Face
  transformers on 96% of top-1 tokens (`ref/check_hf.py`); the rest are int8 rounding-boundary flips.
- `ref/check_engine.py`: engine vs reference logits, 98% top-1 agreement, mean |Δlogit| 0.099.
- "The capital of France is" → " Paris. Paris is a city that is known for its rich history, culture, and
  architecture…"

## Build and run

Requires CUDA 13 and an sm_121 GPU (other architectures need `-arch` changed and are untested).

```bash
# 1. weights (packed ternary checkpoint)
hf download microsoft/bitnet-b1.58-2B-4T --local-dir models/bitnet-2b4t
python tools/convert.py models/bitnet-2b4t models/bitnet-2b4t.tg      # -> 1.52 GB .tg file

# 2. engine
nvcc -O3 -std=c++17 -arch=sm_121 -o engine/tg engine/tg.cu

# 3. generate 128 tokens after a prompt given as Llama-3 token ids ("The capital of France is")
engine/tg models/bitnet-2b4t.tg gen 128 128000 791 6864 315 9822 374
```

`TG_HEAD=bf16` switches to the plain bf16 head; `TG_PDL=0` disables programmatic dependent launch.

## Layout

| path | what |
|---|---|
| `engine/tg.cu` | the engine (v4). `tg_v2.cu`: without PDL. `tg_v3.cu`: norm fused into every matmul, measured slower |
| `engine/kbench.cu` | kernel benchmark against Microsoft's W2A8 kernel |
| `tools/convert.py` | HF checkpoint → `.tg` (packing, fusion, RoPE row permutation, int8 head) |
| `ref/` | reference implementation and checks |
| `compare/` | driver, xformers shim and patches for running Microsoft's pipelines |
| `bench/` | clean benchmark sessions and their logs |

## Next

Base-3 packing of the layer weights (~20% fewer bytes), a faster `down` kernel, cheaper norms and attention,
batch > 1, tensor-core prefill.
