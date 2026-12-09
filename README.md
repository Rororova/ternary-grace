# ternary-grace

A from-scratch CUDA inference engine for **BitNet b1.58 2B4T** (weights are only −1, 0, +1) on the
**NVIDIA GB10** (DGX Spark, sm_121). One `.cu` file, no frameworks.

**v5: 240 tok/s single-stream decode**, 2.1–2.3× more with optional speculative decoding on repetitive
text, and ~2,850 tok/s prompt processing on tensor cores. Microsoft's own BitNet GPU pipeline measured
117 tok/s on the same machine.

## Why it's fast

At batch 1, decoding is limited by memory bandwidth (GB10: 273 GB/s), not arithmetic. Every token has to
read every weight once, so speed comes from reading fewer bytes and reading them at full speed:

| per-token bytes | size |
|---|---|
| ternary layers, 2-bit packed (2.08 B weights) | 521 MB |
| ternary layers, **base-3 packed** (v5 default file) | 417 MB |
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
- **Base-3 packing (v5).** 5 ternary weights per byte (3⁵ = 243 ≤ 256), 20 per `uint32`, 1.6 bits per
  weight. Each byte stores ⌈n·256/243⌉, so every digit comes out by multiplying by 3 and keeping the high bits
  (the trick of llama.cpp's TQ1_0), two bytes per multiply. The integer sums equal the 2-bit kernel's, so the
  tokens are identical. The 2-bit format (`tools/convert.py` without `--base3`) still loads.
- **No waiting in small kernels (v5).** RMSNorm + quantisation reads its row into registers once with every
  load in flight (bit-identical to v4). Attention is split over the context (flash-decoding) with an online
  softmax: one block serves the 4 query heads that share a KV head, up to 16 blocks per KV head, merged in a
  fixed order. It no longer slows down as the context grows (2.2× faster than v4 at 260 tokens).
- **CUDA graph + programmatic dependent launch** on every kernel, so each kernel's weight loads overlap the
  tail of the previous kernel.
- **Speculative decoding, `sgen` (v5).** Drafts come from the text itself (prompt lookup: the tokens that
  followed the last earlier occurrence of the last 2–4 tokens). Up to 8 rows go through the model in one pass
  and through a batched exact head (`head8m`, one pass over the int8 table for all rows), so the output is
  exactly what greedy decoding gives.
- **Tensor-core prefill (v5).** Prompt chunks of 256 tokens use `mma.m16n8k32` int8 tiles with the ternary
  weights unpacked in shared memory; logits are bit-identical to the dp4a path.

## Results (GB10, batch 1, greedy)

Decode, median of interleaved runs on an idle GPU (`tools/bench_med.sh`, 512 tokens, 9 Dec 2026):

| build | decode |
|---|---|
| **ternary-grace v5, base-3** | **240 tok/s** (4.2 ms/token) |
| ternary-grace v5, 2-bit | 231 tok/s |
| ternary-grace v4 | 196 tok/s |

Speculative decoding (`sgen`, 256 tokens, same tokens as `gen` on every prompt):

| prompt | tokens per step | `gen` | `sgen` |
|---|---|---|---|
| The capital of France is | 2.66 | 222 | 506 tok/s |
| Q: What is 17 * 23? | 3.45 | 238 | 553 tok/s |
| The three laws of thermodynamics are | 1.36 | 233 | 269 tok/s |
| def quicksort(arr): | 1.14 | 229 | 249 tok/s |
| Once upon a time… | 1.03 | 236 | 225 tok/s |

Text that repeats itself gains 2.1–2.3×; text that never repeats loses ~5% (a host round trip per step), so
`gen` stays the default. Prompt processing, 378 tokens: v4 620 tok/s, **v5 ~2,850 tok/s**.

Against Microsoft (measured 2 Dec 2026, with v4 at 190–220 tok/s in the same session):

| engine | decode |
|---|---|
| Microsoft BitNet GPU pipeline (`gpu/generate.py`, CUDA graphs) | 117 tok/s (8.55 ms/token) |
| Microsoft bitnet.cpp, CPU, 20 cores | 9.3 tok/s |

Where Microsoft's time goes, from a clean profile: W2A8 matmuls 2.55 ms, bf16 head (cuBLAS) 3.92 ms,
attention + activation quantisation 0.53 ms, other small ops 1.50 ms. Even if every small op cost nothing,
it would reach ~143 tok/s.

Kernel against kernel, v4's 2-bit matmuls are at parity with Microsoft's `bitlinear_int8xint2`
(`engine/kbench.cu`, µs):

| shape | ternary-grace | Microsoft |
|---|---|---|
| qkv 3840×2560 | 12.9–13.6 | 13.1–14.4 |
| o 2560×2560 | 10.4–10.7 | 10.0–12.2 |
| gate+up 13824×2560 | 36.6–42.2 | 39.1–43.9 |
| down 2560×6912 | 22.3–25.7 | 21.9–22.7 |

The difference end to end is the output layer. `down` is still our weakest kernel: base-3 made it 19% smaller
but not faster (~165 GB/s), so something other than bytes limits it.

**Comparison notes.** Microsoft's pipeline needs xformers ops that the only aarch64 build (0.0.36) no
longer ships, so `compare/xf_shim` provides graph-capturable PyTorch versions, with norm and RoPE fused by
`torch.compile`; their kernel and model code are unchanged. Their kernel was rebuilt for sm_121, and
bitnet.cpp needed a one-line compile fix (both in `compare/patches/`). The Spark's CPU and GPU share one memory
system, so desktop activity shifts results by ~10% between sessions: compare numbers within one session.

## Correctness

- `ref/ref.py`: an independent PyTorch reference with exact integer matmuls. It matches Hugging Face
  transformers on 96% of top-1 tokens (`ref/check_hf.py`); the rest are int8 rounding-boundary flips.
- `ref/check_engine.py`: engine vs reference logits. v5 on 378 tokens of prose and code: 98.1% top-1
  agreement (v4: 98.1%), mean |Δlogit| 0.112 (v4: 0.116). The new attention adds in a different order, so v5
  is not bit-identical to v4; every other v5 change is.
- `tools/regress.py OLD NEW`: two builds token by token on 5 prompts (`BIN@FILE.tg` for another model file,
  `sgen:` prefix for speculative decoding). Base-3 vs 2-bit, `sgen` vs `gen`: identical.
- "The capital of France is" → " Paris. Paris is a city that is known for its rich history, culture, and
  architecture…"

## Build and run

Requires CUDA 13 and an sm_121 GPU (other architectures need `-arch` changed and are untested).

```bash
# 1. weights (packed ternary checkpoint)
hf download microsoft/bitnet-b1.58-2B-4T --local-dir models/bitnet-2b4t
python tools/convert.py models/bitnet-2b4t models/bitnet-2b4t-b3.tg --base3   # -> 1.42 GB .tg file
# (without --base3: 2-bit layers, 1.52 GB)

# 2. engine
nvcc -O3 -std=c++17 -arch=sm_121 -o engine/tg engine/tg.cu

# 3. generate 128 tokens after a prompt given as Llama-3 token ids ("The capital of France is")
engine/tg models/bitnet-2b4t-b3.tg gen 128 128000 791 6864 315 9822 374

# 4. the same with speculative decoding
engine/tg models/bitnet-2b4t-b3.tg sgen 128 128000 791 6864 315 9822 374
```

`TG_HEAD=bf16` switches to the plain bf16 head; `TG_PDL=0` disables programmatic dependent launch;
`TG_ATTN=old` uses the v4 attention. For `sgen`: `TG_NGMIN` / `TG_NGMAX` (n-gram match length, default 2..4) and
`TG_DRAFT` (most drafted tokens, default 7).

## Layout

| path | what |
|---|---|
| `engine/tg.cu` | the engine (v5). `tg_v4.cu`: v4. `tg_v2.cu`: without PDL. `tg_v3.cu`: norm fused into every matmul, measured slower |
| `engine/kbench.cu` | kernel benchmark against Microsoft's W2A8 kernel |
| `engine/kbench3.cu` | v5 matmul kernel: 2-bit vs base-3 and K split, all four shapes |
| `tools/convert.py` | HF checkpoint → `.tg` (packing, fusion, RoPE row permutation, int8 head; `--base3`) |
| `tools/regress.py`, `tools/bench_med.sh` | token-by-token comparison of builds; median speed of interleaved runs |
| `ref/` | reference implementation and checks |
| `compare/` | driver, xformers shim and patches for running Microsoft's pipelines |
| `bench/` | clean benchmark sessions and their logs |

## Next

The output layer is now the largest cost (~1.6 ms of 4.2 ms per token). The `down` kernel needs hardware
counters to see what limits it. The KV cache is fp32, which will matter at long contexts.
