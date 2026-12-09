// ternary-grace v4: BitNet b1.58 2B4T inference engine for NVIDIA GB10 (sm_121).
// v4 = v2 (separate norm+quant kernels, exact int8 head) + programmatic dependent launch on every kernel, so each
// kernel's weight reads and launch overlap the tail of the previous one. (v3, fused norm+quant in every matmul
// block, measured slower: see engine/tg_v3.cu.)
//
// v1 is deliberately plain: one kernel per step of the model, no fusion, checked against ref/ref.py.
// Later versions fuse kernels and shrink bytes; this one is the correctness baseline.
//
//   tg MODEL.tg gen N id id id ...      greedy-generate N tokens after the prompt ids; prints ids + speed
//   tg MODEL.tg logits OUT.f32 id ...   write logits for every prompt position (float32 [T][V]) for testing
//   tg MODEL.tg sgen N id id id ...     like gen, with n-gram speculative decoding (TG_NGMAX, TG_NGMIN, TG_DRAFT)
//
// Data flow for one block (M rows = tokens processed together):
//   x --norm_quant--> xq,xs --bitlinear<QKV>--> q (+RoPE), k/v into cache --attention--> a
//   a --norm_quant(sub)--> --bitlinear<RESID> o--> x += ;  x --norm_quant--> --bitlinear<RELU2> gate|up--> h
//   h --norm_quant(sub)--> --bitlinear<RESID> down--> x +=
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <chrono>
#include <climits>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

constexpr int D = 2560, F = 6912, H = 20, KVH = 5, HD = 128, L = 30, V = 128256;
constexpr int KVD = KVH * HD, NQKV = D + 2 * KVD;
constexpr int MAXT = 4096;      // context length
constexpr int MT = 8;           // most rows through the dp4a kernels (decode, speculative verify)
constexpr int PT = 256;         // rows per prefill chunk (tensor-core matmuls when a chunk has more than MT rows)
constexpr float EPS = 1e-5f;
constexpr double THETA = 500000.0;
constexpr int HG = 128, NG = D / HG;
// int8 activation rows are stored with stride KS(K): K rounded up to 80 (6912 -> 6960) so base-3 words (20 weights)
// never cross a row; the padding is zero.
__host__ __device__ constexpr int KS(int K) { return (K + 79) / 80 * 80; }   // int8 head: one scale per 128 values of a vocabulary row

struct Layer { const float *in_norm, *attn_sub, *post_norm, *ffn_sub; const uint32_t *wqkv, *wo, *wgu, *wd; const float *sqkv, *so, *sgu, *sd; };

// ---------------------------------------------------------------- small helpers
__device__ __forceinline__ float warp_sum(float v) { for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o); return v; }
__device__ __forceinline__ float warp_max(float v) { for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, o)); return v; }
__device__ __forceinline__ int warp_isum(int v) { for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o); return v; }

template <class Op> __device__ float block_reduce(float v, float* sh, Op op) {  // 256 threads
  int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  for (int o = 16; o; o >>= 1) v = op(v, __shfl_xor_sync(~0u, v, o));
  __syncthreads();
  if (lane == 0) sh[w] = v;
  __syncthreads();
  v = sh[0];
  for (int i = 1; i < 8; i++) v = op(v, sh[i]);
  return v;
}

// Programmatic dependent launch (PDL): a kernel launched with the PDL attribute may start before its
// predecessor finishes. It must call pdl_wait() before reading anything the predecessor wrote; reads of
// constant data (weights) can go first. Data written by earlier kernels is read with __ldcg (L2), never
// __ldg: the non-coherent path can return stale lines under PDL (found in the Nantiro engine).
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
#define PDL_ENTER() do { pdl_trigger(); pdl_wait(); } while (0)

// ---------------------------------------------------------------- kernels
__global__ void embed(const int* tok, const uint16_t* emb, float* x) {
  PDL_ENTER();
  const int m = blockIdx.x;
  const uint16_t* e = emb + (size_t)__ldcg(tok + m) * D;
  for (int i = threadIdx.x; i < D; i += blockDim.x) x[(size_t)m * D + i] = __uint_as_float((uint32_t)e[i] << 16);
}

// RMSNorm then per-row absmax int8 quantization (BitLinear's input). One block per row.
// Writes xq [M][K] int8 and xs[m] = 127 / absmax. With QUANT=false writes the normalized floats instead.
// v5: the row is read into registers once (v4 read it three times, one dependent load after another) and every
// load is issued before any math. The arithmetic and its order are unchanged, so the output is bit-identical to v4.
template <int K, bool QUANT>
__global__ void __launch_bounds__(256) norm_quant(const float* x, const float* w, int8_t* xq, float* xs, float* xn) {
  __shared__ float sh[8];
  constexpr int NI = (K / 4 + 255) / 256;   // float4s per thread (3 for K=2560, 7 for K=6912)
  const int m = blockIdx.x;
  const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)m * K);
  const float4* w4 = reinterpret_cast<const float4*>(w);
  float4 g[NI], v[NI];
#pragma unroll
  for (int j = 0; j < NI; j++) { const int i = threadIdx.x + 256 * j; if (i < K / 4) g[j] = __ldg(w4 + i); }  // weights: before the wait
  PDL_ENTER();
#pragma unroll
  for (int j = 0; j < NI; j++) { const int i = threadIdx.x + 256 * j; if (i < K / 4) v[j] = __ldcg(x4 + i); }
  float ss = 0;
#pragma unroll
  for (int j = 0; j < NI; j++) if (threadIdx.x + 256 * j < K / 4) ss += v[j].x * v[j].x + v[j].y * v[j].y + v[j].z * v[j].z + v[j].w * v[j].w;
  ss = block_reduce(ss, sh, [](float a, float b) { return a + b; });
  const float c = rsqrtf(ss / K + EPS);
  if (!QUANT) {
#pragma unroll
    for (int j = 0; j < NI; j++) {
      const int i = threadIdx.x + 256 * j;
      if (i < K / 4) reinterpret_cast<float4*>(xn + (size_t)m * K)[i] =
          make_float4(g[j].x * (v[j].x * c), g[j].y * (v[j].y * c), g[j].z * (v[j].z * c), g[j].w * (v[j].w * c));
    }
    return;
  }
  float mx = 0;
#pragma unroll
  for (int j = 0; j < NI; j++) {
    if (threadIdx.x + 256 * j >= K / 4) continue;
    v[j] = make_float4(g[j].x * (v[j].x * c), g[j].y * (v[j].y * c), g[j].z * (v[j].z * c), g[j].w * (v[j].w * c));  // v becomes h
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v[j].x), fabsf(v[j].y)), fmaxf(fabsf(v[j].z), fabsf(v[j].w))));
  }
  mx = block_reduce(mx, sh, [](float a, float b) { return fmaxf(a, b); });
  const float s = 127.0f / fmaxf(mx, 1e-5f);
#pragma unroll
  for (int j = 0; j < NI; j++) {
    const int i = threadIdx.x + 256 * j;
    if (i >= K / 4) continue;
    const float h[4] = {v[j].x, v[j].y, v[j].z, v[j].w};
    uint32_t pk = 0;
    for (int b = 0; b < 4; b++) pk |= (uint32_t)((int)fminf(fmaxf(rintf(h[b] * s), -128.f), 127.f) & 0xff) << (8 * b);
    reinterpret_cast<uint32_t*>(xq + (size_t)m * KS(K))[i] = pk;
  }
  for (int i = K / 4 + threadIdx.x; i < KS(K) / 4; i += 256) reinterpret_cast<uint32_t*>(xq + (size_t)m * KS(K))[i] = 0u;
  if (threadIdx.x == 0) xs[m] = s;
}

enum { EP_STORE, EP_QKV, EP_RESID, EP_RELU2 };
struct Epi {                // where a BitLinear's outputs go
  float* y;                 // STORE/RESID/RELU2 output (RESID: added in place); QKV: q
  float *kc, *vc;           // QKV: caches [slot][layer][kvh][MAXT][HD]
  const int *pos, *slot;    // per row
  const float2* rope;       // [MAXT][HD/2] (cos, sin)
  int layer;
};
__device__ __forceinline__ size_t kv_off(int slot, int layer, int kvh) { return (((size_t)slot * L + layer) * KVH + kvh) * MAXT * HD; }

// Scales the two rows' integer sums and sends them where the matrix's outputs go (shared by every matmul kernel).
template <int EP>
__device__ __forceinline__ void epi_pair(int m, int N, int r0, int s0, int s1, const float* __restrict__ rs,
                                         const float* __restrict__ xs, const Epi& ep) {
  const float sx = __ldcg(xs + m);
  float y0 = ((float)s0 * rs[r0]) / sx, y1 = ((float)s1 * rs[r0 + 1]) / sx;
  if (EP == EP_STORE) { ep.y[(size_t)m * N + r0] = y0; ep.y[(size_t)m * N + r0 + 1] = y1; }
  else if (EP == EP_RESID) { float* yp = ep.y + (size_t)m * N + r0; const float2 o = __ldcg(reinterpret_cast<const float2*>(yp)); yp[0] = o.x + y0; yp[1] = o.y + y1; }
  else if (EP == EP_RELU2) { float g = fmaxf(y0, 0.f); ep.y[(size_t)m * (N / 2) + r0 / 2] = g * g * y1; }
  else {  // EP_QKV
    const int p = __ldcg(ep.pos + m);
    if (r0 < D + KVD) {  // q or k: rows (r0, r0+1) are the rotate-half pair (i, i+64) after the converter's permutation
      const float2 cs = ep.rope[(size_t)p * (HD / 2) + (r0 % HD) / 2];
      const float t0 = y0 * cs.x - y1 * cs.y, t1 = y1 * cs.x + y0 * cs.y;
      y0 = t0; y1 = t1;
    }
    if (r0 < D) { ep.y[(size_t)m * D + r0] = y0; ep.y[(size_t)m * D + r0 + 1] = y1; }
    else {
      int r = r0 - D; float* c = ep.kc;
      if (r >= KVD) { r -= KVD; c = ep.vc; }
      float* dst = c + kv_off(__ldcg(ep.slot + m), ep.layer, r / HD) + (size_t)p * HD + (r % HD);
      dst[0] = y0; dst[1] = y1;
    }
  }
}
template <int MR, int EP>
__device__ __forceinline__ void bitlinear_epilogue(int M, int N, int r0, int lane, const int* acc0, const int* acc1,
                                                   const float* __restrict__ rs, const float* __restrict__ xs, const Epi& ep) {
#pragma unroll
  for (int m = 0; m < MR; m++) {
    if (m >= M) break;
    const int s0 = warp_isum(acc0[m]), s1 = warp_isum(acc1[m]);
    if (lane == (m & 31)) epi_pair<EP>(m, N, r0, s0, s1, rs, xs, ep);
  }
}

// y[m][n] = (sum_k W[n][k] * xq[m][k]) * rs[n] / xs[m].  One warp -> rows (r0, r0+1), 8 warps per block.
// W: uint32 [N][K/16] 2-bit codes; one word unpacks to four int8x4 that meet four int8x4 activation words in dp4a.
template <int K, int MR, int EP>
__global__ void __launch_bounds__(256) bitlinear(int M, const uint32_t* __restrict__ W, const float* __restrict__ rs, int N,
                                                 const int8_t* __restrict__ xq, const float* __restrict__ xs, Epi ep) {
  extern __shared__ __align__(16) int8_t xqs[];  // [M][KS(K)]
  constexpr int NW = K / 16, NWL = (NW + 31) / 32;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int r0 = (blockIdx.x * 8 + warp) * 2;
  const uint32_t* w0 = W + (size_t)r0 * NW;
  uint32_t wa[NWL], wb[NWL];   // this warp's two weight rows, fetched before waiting on the previous kernel
#pragma unroll
  for (int i = 0; i < NWL; i++) { const int w = lane + 32 * i; wa[i] = (w < NW) ? __ldg(w0 + w) : 0u; wb[i] = (w < NW) ? __ldg(w0 + NW + w) : 0u; }
  PDL_ENTER();
  for (int f = threadIdx.x; f < M * KS(K) / 16; f += 256) reinterpret_cast<int4*>(xqs)[f] = __ldcg(reinterpret_cast<const int4*>(xq) + f);
  __syncthreads();
  int acc0[MR], acc1[MR];
#pragma unroll
  for (int m = 0; m < MR; m++) acc0[m] = acc1[m] = 0;
#pragma unroll
  for (int i = 0; i < NWL; i++) {
    const int w = lane + 32 * i;
    if (NW % 32 == 0 || w < NW) {
      const uint32_t a = wa[i], b = wb[i];
      const int a0 = __vsub4(a & 0x03030303u, 0x01010101u), a1 = __vsub4((a >> 2) & 0x03030303u, 0x01010101u);
      const int a2 = __vsub4((a >> 4) & 0x03030303u, 0x01010101u), a3 = __vsub4((a >> 6) & 0x03030303u, 0x01010101u);
      const int b0 = __vsub4(b & 0x03030303u, 0x01010101u), b1 = __vsub4((b >> 2) & 0x03030303u, 0x01010101u);
      const int b2 = __vsub4((b >> 4) & 0x03030303u, 0x01010101u), b3 = __vsub4((b >> 6) & 0x03030303u, 0x01010101u);
#pragma unroll
      for (int m = 0; m < MR; m++) {
        if (m < M) {
          const int4 xv = *reinterpret_cast<const int4*>(xqs + (size_t)m * KS(K) + w * 16);
          acc0[m] = __dp4a(a3, xv.w, __dp4a(a2, xv.z, __dp4a(a1, xv.y, __dp4a(a0, xv.x, acc0[m]))));
          acc1[m] = __dp4a(b3, xv.w, __dp4a(b2, xv.z, __dp4a(b1, xv.y, __dp4a(b0, xv.x, acc1[m]))));
        }
      }
    }
  }
  bitlinear_epilogue<MR, EP>(M, N, r0, lane, acc0, acc1, rs, xs, ep);
}

// v5 matmul kernel for both weight formats. One warp computes two rows (a row pair, which the RELU2 and RoPE epilogues
// need) over 1/KSP of K; KSP warps share a row pair and add their integer sums through shared memory. Integer sums
// are exact in any order, so every KSP gives bit-identical results; KSP > 1 only means more, shorter blocks.
//   2-bit (file v2): 16 weights per uint32, unpacked as in bitlinear above.
//   base-3 (file v3, see tools/convert.py): 20 weights per uint32, byte j holds weights 4i + j for digits i = 0..4.
//   Bytes store ceil(n * 256 / 243), so multiplying by 3 moves the next digit into bits 8-9. Even and odd bytes sit
//   in 16-bit lanes (e, o) so one multiply serves two bytes and nothing overflows into a neighbour.
template <int K, int MR, int EP, bool B3, int KSP>
__global__ void __launch_bounds__(256) blin(int M, const uint32_t* __restrict__ W, const float* __restrict__ rs, int N,
                                            const int8_t* __restrict__ xq, const float* __restrict__ xs, Epi ep) {
  extern __shared__ __align__(16) int8_t xqs[];  // [M][KS(K)]
  __shared__ int part[KSP > 1 ? 8 : 1][2][MR];
  constexpr int NW = B3 ? KS(K) / 20 : K / 16, NWK = (NW + KSP - 1) / KSP, NWL = (NWK + 31) / 32;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, ks = warp % KSP;
  const int r0 = (blockIdx.x * (8 / KSP) + warp / KSP) * 2;
  const uint32_t* w0 = W + (size_t)r0 * NW;
  uint32_t wa[NWL], wb[NWL];   // this warp's slice of its two rows, fetched before waiting on the previous kernel
#pragma unroll
  for (int i = 0; i < NWL; i++) {
    const int wl = lane + 32 * i, w = ks * NWK + wl;
    const bool ok = (NWK % 32 == 0 || wl < NWK) && (NW % KSP == 0 || w < NW);
    wa[i] = ok ? __ldg(w0 + w) : 0u; wb[i] = ok ? __ldg(w0 + NW + w) : 0u;
  }
  PDL_ENTER();
  for (int f = threadIdx.x; f < M * KS(K) / 16; f += 256) reinterpret_cast<int4*>(xqs)[f] = __ldcg(reinterpret_cast<const int4*>(xq) + f);
  __syncthreads();
  int acc0[MR], acc1[MR];
#pragma unroll
  for (int m = 0; m < MR; m++) acc0[m] = acc1[m] = 0;
#pragma unroll
  for (int i = 0; i < NWL; i++) {
    const int wl = lane + 32 * i, w = ks * NWK + wl;
    if (!((NWK % 32 == 0 || wl < NWK) && (NW % KSP == 0 || w < NW))) continue;
    if (B3) {
      uint32_t ea = wa[i] & 0x00ff00ffu, oa = (wa[i] >> 8) & 0x00ff00ffu, eb = wb[i] & 0x00ff00ffu, ob = (wb[i] >> 8) & 0x00ff00ffu;
#pragma unroll
      for (int d = 0; d < 5; d++) {
        ea *= 3; oa *= 3; eb *= 3; ob *= 3;
        const int da = __vsub4(((ea >> 8) & 0x00030003u) | (oa & 0x03000300u), 0x01010101u);
        const int db = __vsub4(((eb >> 8) & 0x00030003u) | (ob & 0x03000300u), 0x01010101u);
        ea &= 0x00ff00ffu; oa &= 0x00ff00ffu; eb &= 0x00ff00ffu; ob &= 0x00ff00ffu;
#pragma unroll
        for (int m = 0; m < MR; m++) {
          if (m < M) {
            const int xv = *reinterpret_cast<const int*>(xqs + (size_t)m * KS(K) + w * 20 + d * 4);
            acc0[m] = __dp4a(da, xv, acc0[m]);
            acc1[m] = __dp4a(db, xv, acc1[m]);
          }
        }
      }
    } else {
      const uint32_t a = wa[i], b = wb[i];
      const int a0 = __vsub4(a & 0x03030303u, 0x01010101u), a1 = __vsub4((a >> 2) & 0x03030303u, 0x01010101u);
      const int a2 = __vsub4((a >> 4) & 0x03030303u, 0x01010101u), a3 = __vsub4((a >> 6) & 0x03030303u, 0x01010101u);
      const int b0 = __vsub4(b & 0x03030303u, 0x01010101u), b1 = __vsub4((b >> 2) & 0x03030303u, 0x01010101u);
      const int b2 = __vsub4((b >> 4) & 0x03030303u, 0x01010101u), b3 = __vsub4((b >> 6) & 0x03030303u, 0x01010101u);
#pragma unroll
      for (int m = 0; m < MR; m++) {
        if (m < M) {
          const int4 xv = *reinterpret_cast<const int4*>(xqs + (size_t)m * KS(K) + w * 16);
          acc0[m] = __dp4a(a3, xv.w, __dp4a(a2, xv.z, __dp4a(a1, xv.y, __dp4a(a0, xv.x, acc0[m]))));
          acc1[m] = __dp4a(b3, xv.w, __dp4a(b2, xv.z, __dp4a(b1, xv.y, __dp4a(b0, xv.x, acc1[m]))));
        }
      }
    }
  }
  if constexpr (KSP == 1) {
    bitlinear_epilogue<MR, EP>(M, N, r0, lane, acc0, acc1, rs, xs, ep);
  } else {
#pragma unroll
    for (int m = 0; m < MR; m++) {
      if (m >= M) break;
      const int s0 = warp_isum(acc0[m]), s1 = warp_isum(acc1[m]);
      if (lane == 0) { part[warp][0][m] = s0; part[warp][1][m] = s1; }
    }
    __syncthreads();
    if (ks != 0) return;
#pragma unroll
    for (int m = 0; m < MR; m++) {
      if (m >= M) break;
      if (lane != (m & 31)) continue;
      int s0 = 0, s1 = 0;
#pragma unroll
      for (int k = 0; k < KSP; k++) { s0 += part[warp + k][0][m]; s1 += part[warp + k][1][m]; }
      epi_pair<EP>(m, N, r0, s0, s1, rs, xs, ep);
    }
  }
}


// v5 tensor-core prefill matmul, used when a prompt chunk has more than MT rows. A block (4 warps) computes 64 weight
// rows x 64 tokens: it unpacks a 64 x 160 tile of ternary weights (either file format) to int8 in shared memory,
// stages the matching activations, and runs mma.m16n8k32 int8 -> int32; warp w owns tokens 16w..16w+15. In the
// accumulator layout each thread holds two adjacent output columns for a token, i.e. a weight row pair (r, r+1), which
// is what epi_pair needs. Integer sums are exact, so results equal the dp4a kernels' bit for bit.
constexpr int TCN = 64, TCM = 64, TCK = 160, TCP = TCK + 16;   // tile sizes; TCP: padded smem row (no bank conflicts)
__device__ __forceinline__ void mma_s8(int* c, const int* a, const int* b) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
template <int K, int EP, bool B3>
__global__ void __launch_bounds__(128) blin_tc(int M, const uint32_t* __restrict__ W, const float* __restrict__ rs, int N,
                                               const int8_t* __restrict__ xq, const float* __restrict__ xs, Epi ep) {
  __shared__ __align__(16) int8_t wt[TCN][TCP], at[TCM][TCP];
  constexpr int KP = KS(K), NW = B3 ? KP / 20 : K / 16, WPW = B3 ? 20 : 16;   // words per row, weights per word
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n0 = blockIdx.x * TCN, m0 = blockIdx.y * TCM;
  int acc[8][4] = {};
  PDL_ENTER();
  for (int k0 = 0; k0 < KP; k0 += TCK) {
    const int kc = min(TCK, KP - k0);                 // 160, or 80 for the last chunk of a 6960-wide row
    // weights: unpack 64 rows x kc into int8 (zeros past kc)
    const int wpr = kc / WPW;                         // words per row in this chunk (exact: 160 and 80 divide by 16 and 20)
    for (int t = threadIdx.x; t < TCN * wpr; t += 128) {
      const int r = t / wpr, wi = t % wpr;
      const int wglob = k0 / WPW + wi;
      const uint32_t w = (B3 || wglob < NW) ? __ldg(W + (size_t)(n0 + r) * NW + wglob) : 0x55555555u;
      int* dst = reinterpret_cast<int*>(&wt[r][wi * WPW]);
      if (B3) {
        uint32_t e = w & 0x00ff00ffu, o = (w >> 8) & 0x00ff00ffu;
#pragma unroll
        for (int d = 0; d < 5; d++) {
          e *= 3; o *= 3;
          dst[d] = __vsub4(((e >> 8) & 0x00030003u) | (o & 0x03000300u), 0x01010101u);
          e &= 0x00ff00ffu; o &= 0x00ff00ffu;
        }
      } else {
#pragma unroll
        for (int j = 0; j < 4; j++) dst[j] = __vsub4((w >> (2 * j)) & 0x03030303u, 0x01010101u);
      }
    }
    if (kc < TCK) for (int t = threadIdx.x; t < TCN * (TCK - kc) / 4; t += 128) {
      const int r = t / ((TCK - kc) / 4), c = kc + 4 * (t % ((TCK - kc) / 4));
      *reinterpret_cast<int*>(&wt[r][c]) = 0;
    }
    // activations: 64 tokens x 160 (zeros past kc and past M)
    for (int t = threadIdx.x; t < TCM * TCK / 16; t += 128) {
      const int r = t / (TCK / 16), c = 16 * (t % (TCK / 16));
      int4 v = make_int4(0, 0, 0, 0);
      if (m0 + r < M && c < kc) v = __ldcg(reinterpret_cast<const int4*>(xq + (size_t)(m0 + r) * KP + k0 + c));
      *reinterpret_cast<int4*>(&at[r][c]) = v;
    }
    __syncthreads();
#pragma unroll
    for (int ks = 0; ks < TCK / 32; ks++) {
      const int kk = ks * 32 + (lane % 4) * 4, ar = warp * 16 + lane / 4;
      const int a[4] = {*reinterpret_cast<const int*>(&at[ar][kk]), *reinterpret_cast<const int*>(&at[ar + 8][kk]),
                        *reinterpret_cast<const int*>(&at[ar][kk + 16]), *reinterpret_cast<const int*>(&at[ar + 8][kk + 16])};
#pragma unroll
      for (int nt = 0; nt < 8; nt++) {
        const int b[2] = {*reinterpret_cast<const int*>(&wt[nt * 8 + lane / 4][kk]), *reinterpret_cast<const int*>(&wt[nt * 8 + lane / 4][kk + 16])};
        mma_s8(acc[nt], a, b);
      }
    }
    __syncthreads();
  }
  const int mA = m0 + warp * 16 + lane / 4, mB = mA + 8;
#pragma unroll
  for (int nt = 0; nt < 8; nt++) {
    const int r0 = n0 + nt * 8 + 2 * (lane % 4);
    if (mA < M) epi_pair<EP>(mA, N, r0, acc[nt][0], acc[nt][1], rs, xs, ep);
    if (mB < M) epi_pair<EP>(mB, N, r0, acc[nt][2], acc[nt][3], rs, xs, ep);
  }
}

// Causal attention for one (head, row). q and cached k share the RoPE row permutation, so q.k is unchanged.
__global__ void __launch_bounds__(256) attention(const float* q, const float* kc, const float* vc, const int* pos, const int* slot,
                                                 int layer, float* out) {
  __shared__ float qs[HD], sc[MAXT], red[2][HD], sh[8];
  const int h = blockIdx.x, m = blockIdx.y, kvh = h / (H / KVH);
  PDL_ENTER();
  const int T = __ldcg(pos + m) + 1, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, sl = __ldcg(slot + m);
  if (threadIdx.x < HD) qs[threadIdx.x] = __ldcg(q + (size_t)m * D + h * HD + threadIdx.x);
  __syncthreads();
  const float* K = kc + kv_off(sl, layer, kvh);
  const float* Vv = vc + kv_off(sl, layer, kvh);
  const float scale = rsqrtf((float)HD);
  const float4 q4 = reinterpret_cast<const float4*>(qs)[lane];
  // v5: each warp issues the loads of 4 keys before reducing any of them (v4 waited for every key in turn).
  // Each score is computed exactly as before, so results are bit-identical to v4.
  constexpr int UK = 4;
  for (int t0 = warp; t0 < T; t0 += 8 * UK) {
    float4 k4[UK];
#pragma unroll
    for (int u = 0; u < UK; u++) { const int t = t0 + 8 * u; if (t < T) k4[u] = __ldcg(reinterpret_cast<const float4*>(K + (size_t)t * HD) + lane); }
#pragma unroll
    for (int u = 0; u < UK; u++) {
      const int t = t0 + 8 * u;
      if (t >= T) break;
      const float d = warp_sum(q4.x * k4[u].x + q4.y * k4[u].y + q4.z * k4[u].z + q4.w * k4[u].w);
      if (lane == 0) sc[t] = d * scale;
    }
  }
  __syncthreads();
  float mx = -INFINITY;
  for (int t = threadIdx.x; t < T; t += 256) mx = fmaxf(mx, sc[t]);
  mx = block_reduce(mx, sh, [](float a, float b) { return fmaxf(a, b); });
  float sum = 0;
  for (int t = threadIdx.x; t < T; t += 256) { float e = expf(sc[t] - mx); sc[t] = e; sum += e; }
  sum = block_reduce(sum, sh, [](float a, float b) { return a + b; });
  const int d = threadIdx.x & (HD - 1), half = threadIdx.x >> 7;
  float acc = 0;
  constexpr int UV = 8;   // 8 value loads in flight; the adds stay in the same order as v4
  for (int t0 = half; t0 < T; t0 += 2 * UV) {
    float vv[UV];
#pragma unroll
    for (int u = 0; u < UV; u++) { const int t = t0 + 2 * u; vv[u] = t < T ? __ldcg(Vv + (size_t)t * HD + d) : 0.f; }
#pragma unroll
    for (int u = 0; u < UV; u++) { const int t = t0 + 2 * u; if (t < T) acc += sc[t] * vv[u]; }
  }
  red[half][d] = acc;
  __syncthreads();
  if (threadIdx.x < HD) out[(size_t)m * D + h * HD + d] = (red[0][d] + red[1][d]) / sum;
}

// v5 split attention ("flash-decoding"). The kernel above runs one block per query head and walks the whole context
// in that block, so its time grows with the context (2.5 us at 7 tokens, 24 us at 261) while most SMs sit idle.
// Here a block serves one KV head for all G = 4 query heads that share it (K/V read once instead of 4 times), and the
// context is split between up to NSPL blocks per KV head. Each block walks its range 32 keys at a time with an online
// softmax (running max and sum, earlier output rescaled when the max grows) and writes its unnormalised output with
// its max and sum; the last block of a (row, KV head) merges the ranges in order, so results are deterministic.
// A context that needs only one block skips the merge.
constexpr int G = H / KVH, ACH = 32, NSPL = 16;
// K split per matmul (see blin). engine/kbench3.cu shows KSP 2 (qkv, o) and 4 (down) about 1 us faster per call in
// isolation, but end to end (median of 8 runs) it made no difference, since PDL already hides that time: kept at 1.
#ifndef KSP_QKV
#define KSP_QKV 1
#endif
#ifndef KSP_O
#define KSP_O 1
#endif
#ifndef KSP_GU
#define KSP_GU 1
#endif
#ifndef KSP_DOWN
#define KSP_DOWN 1
#endif
struct AttnWS { float* o; float2* ml; int* cnt; };  // o [MT][KVH][NSPL][G][HD], ml [MT][KVH][NSPL][G] (max, sum), cnt [MT][KVH]
__global__ void __launch_bounds__(256) attn_split(const float* q, const float* kc, const float* vc, const int* pos, const int* slot,
                                                  int layer, float* out, AttnWS ws) {
  __shared__ __align__(16) float sc[G][ACH];
  __shared__ __align__(16) float red[8][G][HD];   // per key group partial outputs (16 KB), reused by the merge
  __shared__ float runm[G], runl[G], alpha[G], wsh[G][NSPL];
  __shared__ int last;
  const int s = blockIdx.x, kvh = blockIdx.y, m = blockIdx.z, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  PDL_ENTER();
  const int T = __ldcg(pos + m) + 1;
  const int nch = (T + ACH - 1) / ACH, per = (nch + NSPL - 1) / NSPL;   // 32-key chunks in all, chunks per block
  const int ns = (nch + per - 1) / per;                                 // blocks that have work
  if (s >= ns) return;
  const int sl = __ldcg(slot + m), tb = s * per * ACH, te = min(T, tb + per * ACH);
  const float* K = kc + kv_off(sl, layer, kvh);
  const float* Vv = vc + kv_off(sl, layer, kvh);
  float4 q4[G];
#pragma unroll
  for (int j = 0; j < G; j++) q4[j] = __ldcg(reinterpret_cast<const float4*>(q + (size_t)m * D + (kvh * G + j) * HD) + lane);
  if (threadIdx.x < G) { runm[threadIdx.x] = -INFINITY; runl[threadIdx.x] = 0.f; }
  const float scale = rsqrtf((float)HD);
  constexpr int KPW = ACH / 8;   // keys per warp per chunk
  float4 acc[G];
#pragma unroll
  for (int j = 0; j < G; j++) acc[j] = make_float4(0, 0, 0, 0);
  for (int t0 = tb; t0 < te; t0 += ACH) {
    const int n = min(ACH, te - t0);
    float4 k4[KPW], v4[KPW];   // this chunk's keys and values for warp's key group: all loads issued up front
#pragma unroll
    for (int u = 0; u < KPW; u++) {
      const int t = warp + 8 * u;
      k4[u] = t < n ? __ldcg(reinterpret_cast<const float4*>(K + (size_t)(t0 + t) * HD) + lane) : make_float4(0, 0, 0, 0);
      v4[u] = t < n ? __ldcg(reinterpret_cast<const float4*>(Vv + (size_t)(t0 + t) * HD) + lane) : make_float4(0, 0, 0, 0);
    }
    {  // 16 dot products per warp (4 keys x 4 heads), reduced together: each butterfly step halves the set a lane
       // keeps, so 8+4+2+1+1 = 16 shuffles instead of 16 x 5 = 80
      static_assert(KPW * G == 16, "reduction below is written for 16 values");
      float x[16];
#pragma unroll
      for (int u = 0; u < KPW; u++)
#pragma unroll
        for (int j = 0; j < G; j++) x[u * G + j] = q4[j].x * k4[u].x + q4[j].y * k4[u].y + q4[j].z * k4[u].z + q4[j].w * k4[u].w;
#pragma unroll
      for (int w = 8; w >= 1; w >>= 1) {        // shuffle distance 2w: lanes with that bit set keep the upper half
        const bool up = lane & (2 * w);
#pragma unroll
        for (int i = 0; i < w; i++) {
          const float keep = up ? x[i + w] : x[i], send = up ? x[i] : x[i + w];
          x[i] = keep + __shfl_xor_sync(~0u, send, 2 * w);
        }
      }
      x[0] += __shfl_xor_sync(~0u, x[0], 1);
      // lane bits 4,3,2,1 give bits 3,2,1,0 of the value index this lane now holds
      const int idx = ((lane >> 4) & 1) << 3 | ((lane >> 3) & 1) << 2 | ((lane >> 2) & 1) << 1 | ((lane >> 1) & 1);
      if (!(lane & 1)) { const int u = idx / G, j = idx % G, t = warp + 8 * u; sc[j][t] = t < n ? x[0] * scale : -INFINITY; }
    }
    __syncthreads();
    if (warp < G) {   // warp j: online softmax update for head j, one key per lane
      const float v = sc[warp][lane], mo = runm[warp], mn = fmaxf(mo, warp_max(v));
      const float p = lane < n ? expf(v - mn) : 0.f;
      sc[warp][lane] = p;
      const float l = warp_sum(p);
      if (lane == 0) { const float al = expf(mo - mn); alpha[warp] = al; runl[warp] = runl[warp] * al + l; runm[warp] = mn; }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < G; j++) {
      const float al = alpha[j];
      acc[j].x *= al; acc[j].y *= al; acc[j].z *= al; acc[j].w *= al;
#pragma unroll
      for (int u = 0; u < KPW; u++) {
        const float p = sc[j][warp + 8 * u];
        acc[j].x += p * v4[u].x; acc[j].y += p * v4[u].y; acc[j].z += p * v4[u].z; acc[j].w += p * v4[u].w;
      }
    }
    __syncthreads();   // sc is rewritten by the next chunk
  }
#pragma unroll
  for (int j = 0; j < G; j++) reinterpret_cast<float4*>(red[warp][j])[lane] = acc[j];
  __syncthreads();
  float o[2];   // sum the 8 key groups in order: 256 threads x 2 outputs = G * HD
#pragma unroll
  for (int r = 0; r < 2; r++) {
    const int i = threadIdx.x + 256 * r, j = i / HD, d = i % HD;
    float a = 0;
#pragma unroll
    for (int g = 0; g < 8; g++) a += red[g][j][d];
    o[r] = a;
  }
  if (ns == 1) {
#pragma unroll
    for (int r = 0; r < 2; r++) { const int i = threadIdx.x + 256 * r, j = i / HD, d = i % HD; out[(size_t)m * D + (kvh * G + j) * HD + d] = o[r] / runl[j]; }
    return;
  }
  const size_t base = ((size_t)m * KVH + kvh) * NSPL;
  float* po = ws.o + (base + s) * G * HD;
#pragma unroll
  for (int r = 0; r < 2; r++) po[threadIdx.x + 256 * r] = o[r];
  if (threadIdx.x < G) ws.ml[(base + s) * G + threadIdx.x] = make_float2(runm[threadIdx.x], runl[threadIdx.x]);
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    int* c = ws.cnt + m * KVH + kvh;
    last = atomicAdd(c, 1) == ns - 1;
    if (last) *c = 0;   // ready for the next layer / step
  }
  __syncthreads();
  if (!last) return;
  __threadfence();
  // merge: block b's weight for head j is exp(max_b - M) / sum_b' exp(max_b' - M) * sum_b'
  if (warp < G) {
    const float2 v = lane < ns ? __ldcg(&ws.ml[(base + lane) * G + warp]) : make_float2(-INFINITY, 0.f);
    const float M = warp_max(v.x), e = lane < ns ? expf(v.x - M) : 0.f, den = warp_sum(e * v.y);
    if (lane < ns) wsh[warp][lane] = e / den;
  }
  __syncthreads();
#pragma unroll
  for (int r = 0; r < 2; r++) {
    const int i = threadIdx.x + 256 * r, j = i / HD;
    float pv[NSPL];
#pragma unroll
    for (int b = 0; b < NSPL; b++) pv[b] = b < ns ? __ldcg(ws.o + (base + b) * G * HD + i) : 0.f;
    float a = 0;
#pragma unroll
    for (int b = 0; b < NSPL; b++) if (b < ns) a += wsh[j][b] * pv[b];
    out[(size_t)m * D + (kvh * G + j) * HD + (i % HD)] = a;
  }
}

// logits[v] = xn . emb[v] (tied bf16 embeddings). One warp per vocab row, 8 bf16 per 16-byte load.
__global__ void __launch_bounds__(256) lm_head(const float* xn, const uint16_t* emb, float* logits) {
  __shared__ __align__(16) float xs[D];
  PDL_ENTER();
  for (int i = threadIdx.x; i < D; i += 256) xs[i] = __ldcg(xn + i);
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, v = blockIdx.x * 8 + warp;
  if (v >= V) return;
  const uint4* e = reinterpret_cast<const uint4*>(emb + (size_t)v * D);
  float acc = 0;
#pragma unroll
  for (int i = 0; i < D / 8 / 32; i++) {
    const int c = lane + 32 * i;
    const uint4 u = __ldg(e + c);
    const float4 xa = reinterpret_cast<const float4*>(xs)[2 * c], xb = reinterpret_cast<const float4*>(xs)[2 * c + 1];
    acc += __uint_as_float(u.x << 16) * xa.x + __uint_as_float(u.x & 0xffff0000u) * xa.y
         + __uint_as_float(u.y << 16) * xa.z + __uint_as_float(u.y & 0xffff0000u) * xa.w
         + __uint_as_float(u.z << 16) * xb.x + __uint_as_float(u.z & 0xffff0000u) * xb.y
         + __uint_as_float(u.w << 16) * xb.z + __uint_as_float(u.w & 0xffff0000u) * xb.w;
  }
  acc = warp_sum(acc);
  if (lane == 0) logits[v] = acc;
}

// argmax with ties -> lowest index (matches torch.argmax). Also records the token and advances the position.
__global__ void __launch_bounds__(1024) argmax_step(const float* logits, int* tok, int* pos, int* out, int* step) {
  __shared__ float bv[32]; __shared__ int bi[32];
  PDL_ENTER();
  float best = -INFINITY; int idx = 0x7fffffff;
  for (int v = threadIdx.x; v < V; v += 1024) { float l = __ldcg(logits + v); if (l > best) { best = l; idx = v; } }
  for (int o = 16; o; o >>= 1) {
    float ov = __shfl_xor_sync(~0u, best, o); int oi = __shfl_xor_sync(~0u, idx, o);
    if (ov > best || (ov == best && oi < idx)) { best = ov; idx = oi; }
  }
  if ((threadIdx.x & 31) == 0) { bv[threadIdx.x >> 5] = best; bi[threadIdx.x >> 5] = idx; }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int i = 1; i < 32; i++) if (bv[i] > best || (bv[i] == best && bi[i] < idx)) { best = bv[i]; idx = bi[i]; }
    if (pos) { tok[0] = idx; pos[0] += 1; out[step[0]++] = idx; } else tok[0] = idx;
  }
}

// ---------------------------------------------------------------- guaranteed-exact int8 head
// Stage 1 (head8): approximate every logit from the int8 copy and bound its error:
//   |exact - approx| <= sum_g (s_g / 2) * ||x_g||_1      (round-to-nearest error is at most half a step)
// and track lo = max_v (approx_v - bound_v), a value the true winner's logit is guaranteed to reach.
// Stage 2 (head_cand): only rows with approx + bound >= lo can be the argmax; rescore those from bf16.
// Stage 3 (head_pick): emit the best (ties -> lowest index), advance the position, reset the accumulators.
__device__ __forceinline__ int ord_f(float f) { int i = __float_as_int(f); return i >= 0 ? i : i ^ 0x7fffffff; }
__device__ __forceinline__ float unord_f(int k) { return __int_as_float(k >= 0 ? k : k ^ 0x7fffffff); }
__device__ __forceinline__ float dot4_i8(uint32_t w, const float* x) {
  return (float)((int)(w << 24) >> 24) * x[0] + (float)((int)(w << 16) >> 24) * x[1]
       + (float)((int)(w << 8) >> 24) * x[2] + (float)((int)w >> 24) * x[3];
}
__global__ void __launch_bounds__(256) head8(const float* __restrict__ xn, const int8_t* __restrict__ hq, const float* __restrict__ hs,
                                             float* approx, float* bound, int* lo_key) {
  __shared__ float xl1[NG];
  __shared__ int blo;
  constexpr int CPL = D / 16 / 32;      // 16-byte chunks per lane per row (5)
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) blo = INT_MIN;
  PDL_ENTER();
  if (threadIdx.x < NG) { float s = 0; for (int d = 0; d < HG; d++) s += fabsf(__ldcg(xn + threadIdx.x * HG + d)); xl1[threadIdx.x] = s; }
  float xr[CPL][16];                    // this lane's slice of x, kept in registers for every row
#pragma unroll
  for (int i = 0; i < CPL; i++)
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const float4 v = __ldcg(reinterpret_cast<const float4*>(xn) + (lane + 32 * i) * 4 + j);
      xr[i][4 * j] = v.x; xr[i][4 * j + 1] = v.y; xr[i][4 * j + 2] = v.z; xr[i][4 * j + 3] = v.w;
    }
  __syncthreads();
  const float hl = lane < NG ? 0.5f * xl1[lane] : 0.f;
  float wlo = -INFINITY;
  constexpr int RPI = 2;                // rows per iteration: both rows' loads are issued before any math
  const int nw = gridDim.x * 8;
  for (int v0 = blockIdx.x * 8 + warp; v0 < V; v0 += nw * RPI) {
    uint4 u[RPI][CPL]; float sg[RPI][CPL], sb[RPI];
#pragma unroll
    for (int r = 0; r < RPI; r++) {
      const int v = min(v0 + r * nw, V - 1);
      const uint4* row = reinterpret_cast<const uint4*>(hq + (size_t)v * D);
      const float* sc = hs + (size_t)v * NG;
#pragma unroll
      for (int i = 0; i < CPL; i++) { u[r][i] = __ldg(row + lane + 32 * i); sg[r][i] = __ldg(sc + ((lane + 32 * i) >> 3)); }
      sb[r] = lane < NG ? __ldg(sc + lane) : 0.f;
    }
#pragma unroll
    for (int r = 0; r < RPI; r++) {
      const int v = v0 + r * nw;
      float acc = 0;
#pragma unroll
      for (int i = 0; i < CPL; i++)
        acc += (dot4_i8(u[r][i].x, xr[i]) + dot4_i8(u[r][i].y, xr[i] + 4) + dot4_i8(u[r][i].z, xr[i] + 8) + dot4_i8(u[r][i].w, xr[i] + 12)) * sg[r][i];
      float b = sb[r] * hl;
      acc = warp_sum(acc); b = warp_sum(b);
      b = b * 1.001f + 1e-3f;           // margin for fp32 summation error
      if (v < V) {
        if (lane == 0) { approx[v] = acc; bound[v] = b; }
        wlo = fmaxf(wlo, acc - b);
      }
    }
  }
  if (lane == 0) atomicMax(&blo, ord_f(wlo));
  __syncthreads();
  if (threadIdx.x == 0) atomicMax(lo_key, blo);
}
__global__ void __launch_bounds__(256) head_cand(const float* __restrict__ xn, const uint16_t* __restrict__ emb, const float* approx,
                                                 const float* bound, const int* lo_key, unsigned long long* best, int* ncand) {
  // each warp checks 32 rows with one ballot, then rescores every candidate together (coalesced 5 KB reads)
  PDL_ENTER();
  const float lo = unord_f(__ldcg(lo_key));
  const int lane = threadIdx.x & 31, v0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 32;
  const int vl = v0 + lane;
  unsigned m = __ballot_sync(~0u, vl < V && __ldcg(approx + vl) + __ldcg(bound + vl) >= lo);
  const float4* x4 = reinterpret_cast<const float4*>(xn);
  while (m) {
    const int v = v0 + __ffs(m) - 1; m &= m - 1;
    const uint4* e = reinterpret_cast<const uint4*>(emb + (size_t)v * D);
    float acc = 0;
    for (int c = lane; c < D / 8; c += 32) {
      const uint4 u = __ldg(e + c); const float4 xa = __ldcg(x4 + 2 * c), xb = __ldcg(x4 + 2 * c + 1);
      acc += __uint_as_float(u.x << 16) * xa.x + __uint_as_float(u.x & 0xffff0000u) * xa.y
           + __uint_as_float(u.y << 16) * xa.z + __uint_as_float(u.y & 0xffff0000u) * xa.w
           + __uint_as_float(u.z << 16) * xb.x + __uint_as_float(u.z & 0xffff0000u) * xb.y
           + __uint_as_float(u.w << 16) * xb.z + __uint_as_float(u.w & 0xffff0000u) * xb.w;
    }
    acc = warp_sum(acc);
    if (lane == 0) {
      unsigned k = __float_as_uint(acc); k = (k & 0x80000000u) ? ~k : (k | 0x80000000u);
      atomicMax(best, ((unsigned long long)k << 32) | (0xffffffffu - (unsigned)v));
      atomicAdd(ncand, 1);
    }
  }
}
__global__ void head_pick(unsigned long long* best, int* lo_key, int* tok, int* pos, int* out, int* step) {
  PDL_ENTER();
  const int v = (int)(0xffffffffu - (unsigned)(__ldcg(best) & 0xffffffffull));
  tok[0] = v;
  if (pos) { pos[0] += 1; out[step[0]++] = v; }
  *best = 0ull; *lo_key = INT_MIN;
}
__global__ void set_int(int* p, int v) { *p = v; }

// ---------------------------------------------------------------- the same exact head for MR rows at once (v5)
// Used to verify speculative drafts: one pass over the 333 MB int8 table scores every row, so checking 8 tokens
// costs about what checking one does. x of all rows sits in shared memory as [row][chunk][quarter][lane] float4,
// so each lane reads consecutive float4s (no bank conflicts). Bounds and candidate rescoring are per row, exactly
// as in head8 / head_cand, so every row's pick is the bf16 head's argmax.
template <int MR>
__global__ void __launch_bounds__(256) head8m(const float* __restrict__ xn, const int8_t* __restrict__ hq, const float* __restrict__ hs,
                                              float* approx, float* bound, int* lo_key) {
  constexpr int CPL = D / 16 / 32;
  extern __shared__ float4 xsm[];       // [MR][CPL][4][32]
  __shared__ float xl1[MR][NG];
  __shared__ int blo[MR];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x < MR) blo[threadIdx.x] = INT_MIN;
  PDL_ENTER();
  for (int idx = threadIdx.x; idx < MR * CPL * 128; idx += 256) {
    const int m = idx / (CPL * 128), r = idx % (CPL * 128), i = r / 128, j = (r / 32) % 4, ln = r % 32;
    xsm[idx] = __ldcg(reinterpret_cast<const float4*>(xn + (size_t)m * D) + (ln + 32 * i) * 4 + j);
  }
  for (int t = threadIdx.x; t < MR * NG; t += 256) {
    const int m = t / NG, g = t % NG; float a = 0;
    for (int d = 0; d < HG; d++) a += fabsf(__ldcg(xn + (size_t)m * D + g * HG + d));
    xl1[m][g] = a;
  }
  __syncthreads();
  // one vocabulary row per warp iteration; nothing per row stays in registers except the MR running sums
  // (v5 first unrolled two rows like head8 and kept per-row bound terms in registers: 4 KB of spills at MR = 8)
  float wlo[MR];
#pragma unroll
  for (int m = 0; m < MR; m++) wlo[m] = -INFINITY;
  const int nw = gridDim.x * 8;
  for (int v = blockIdx.x * 8 + warp; v < V; v += nw) {
    const uint4* row = reinterpret_cast<const uint4*>(hq + (size_t)v * D);
    const float* sc = hs + (size_t)v * NG;
    uint4 u[CPL]; float sg[CPL];
#pragma unroll
    for (int i = 0; i < CPL; i++) { u[i] = __ldg(row + lane + 32 * i); sg[i] = __ldg(sc + ((lane + 32 * i) >> 3)); }
    const float sb = lane < NG ? __ldg(sc + lane) : 0.f;
    float acc[MR];
#pragma unroll
    for (int m = 0; m < MR; m++) acc[m] = 0.f;
#pragma unroll
    for (int i = 0; i < CPL; i++) {
      const uint32_t ww[4] = {u[i].x, u[i].y, u[i].z, u[i].w};
#pragma unroll
      for (int k = 0; k < 4; k++) {
        const float w0 = (float)((int)(ww[k] << 24) >> 24), w1 = (float)((int)(ww[k] << 16) >> 24);
        const float w2 = (float)((int)(ww[k] << 8) >> 24), w3 = (float)((int)ww[k] >> 24);
#pragma unroll
        for (int m = 0; m < MR; m++) {
          const float4 xv = xsm[(size_t)((m * CPL + i) * 4 + k) * 32 + lane];
          acc[m] += (w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w) * sg[i];
        }
      }
    }
#pragma unroll
    for (int m = 0; m < MR; m++) {
      const float a = warp_sum(acc[m]);
      const float b = warp_sum(lane < NG ? sb * 0.5f * xl1[m][lane] : 0.f) * 1.001f + 1e-3f;
      if (lane == 0) { approx[(size_t)m * V + v] = a; bound[(size_t)m * V + v] = b; }
      wlo[m] = fmaxf(wlo[m], a - b);
    }
  }
#pragma unroll
  for (int m = 0; m < MR; m++) if (lane == 0) atomicMax(&blo[m], ord_f(wlo[m]));
  __syncthreads();
  if (threadIdx.x < MR) atomicMax(lo_key + threadIdx.x, blo[threadIdx.x]);
}
// head_cand for row blockIdx.y (same code, row-offset pointers)
__global__ void __launch_bounds__(256) head_cand_m(const float* __restrict__ xn, const uint16_t* __restrict__ emb, const float* approx,
                                                   const float* bound, const int* lo_key, unsigned long long* best) {
  PDL_ENTER();
  const int m = blockIdx.y;
  xn += (size_t)m * D; approx += (size_t)m * V; bound += (size_t)m * V;
  const float lo = unord_f(__ldcg(lo_key + m));
  const int lane = threadIdx.x & 31, v0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 32;
  const int vl = v0 + lane;
  unsigned msk = __ballot_sync(~0u, vl < V && __ldcg(approx + vl) + __ldcg(bound + vl) >= lo);
  const float4* x4 = reinterpret_cast<const float4*>(xn);
  while (msk) {
    const int v = v0 + __ffs(msk) - 1; msk &= msk - 1;
    const uint4* e = reinterpret_cast<const uint4*>(emb + (size_t)v * D);
    float acc = 0;
    for (int c = lane; c < D / 8; c += 32) {
      const uint4 uu = __ldg(e + c); const float4 xa = __ldcg(x4 + 2 * c), xb = __ldcg(x4 + 2 * c + 1);
      acc += __uint_as_float(uu.x << 16) * xa.x + __uint_as_float(uu.x & 0xffff0000u) * xa.y
           + __uint_as_float(uu.y << 16) * xa.z + __uint_as_float(uu.y & 0xffff0000u) * xa.w
           + __uint_as_float(uu.z << 16) * xb.x + __uint_as_float(uu.z & 0xffff0000u) * xb.y
           + __uint_as_float(uu.w << 16) * xb.z + __uint_as_float(uu.w & 0xffff0000u) * xb.w;
    }
    acc = warp_sum(acc);
    if (lane == 0) {
      unsigned k = __float_as_uint(acc); k = (k & 0x80000000u) ? ~k : (k | 0x80000000u);
      atomicMax(best + m, ((unsigned long long)k << 32) | (0xffffffffu - (unsigned)v));
    }
  }
}
__global__ void head_pick_m(int M, unsigned long long* best, int* lo_key, int* res) {
  PDL_ENTER();
  const int m = threadIdx.x;
  if (m < M) { res[m] = (int)(0xffffffffu - (unsigned)(__ldcg(best + m) & 0xffffffffull)); best[m] = 0ull; lo_key[m] = INT_MIN; }
}
__global__ void set_ints(int* p, int n, int v) { for (int i = threadIdx.x; i < n; i += blockDim.x) p[i] = v; }


// ---------------------------------------------------------------- host side
struct Engine {
  std::vector<Layer> ly; const float* final_norm; const uint16_t* emb; const int8_t* hq = nullptr; const float* hs = nullptr;
  float *approx, *bound; int *lo_key, *ncand; unsigned long long* best; bool head_int8 = true;
  float *x, *q, *a, *hbuf, *xn, *logits, *kc, *vc; int8_t* xq; float* xs; float2* rope;
  int *tok, *pos, *slot, *out, *step, *res;   // res: speculative step outputs, one token per row
  cudaGraphExec_t gm[MT + 1] = {};             // speculative step graphs, one per row count
  bool base3 = false;   // file version 3: base-3 packed ternary matrices
  AttnWS aws; bool attn_old = getenv("TG_ATTN") && !strcmp(getenv("TG_ATTN"), "old");
  cudaStream_t st; cudaGraphExec_t g = nullptr; FILE* dumpf = nullptr; int last_row = 0;  // dumpf: debug, x after every layer

  void load(const char* path) {
    FILE* f = fopen(path, "rb"); if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END); size_t n = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<char> host(n);
    if (fread(host.data(), 1, n, f) != n) { fprintf(stderr, "short read\n"); exit(1); }
    fclose(f);
    int32_t hd[16]; memcpy(hd, host.data(), 64);
    base3 = hd[1] >= 3;
    if (memcmp(hd, "TGRC", 4) || hd[2] != D || hd[3] != F || hd[6] != L || hd[7] != V) { fprintf(stderr, "bad model file\n"); exit(1); }
    char* dev; CK(cudaMalloc(&dev, n)); CK(cudaMemcpy(dev, host.data(), n, cudaMemcpyHostToDevice));
    size_t off = 256;
    auto take = [&](size_t bytes) { char* p = dev + off; off += bytes; off = (off + 255) & ~(size_t)255; return (void*)p; };
    ly.resize(L);
    for (auto& l : ly) {
      l.in_norm = (float*)take(D * 4); l.attn_sub = (float*)take(D * 4); l.post_norm = (float*)take(D * 4); l.ffn_sub = (float*)take(F * 4);
      auto mat = [&](int rows, int K) { return (uint32_t*)take((size_t)rows * (base3 ? KS(K) / 20 : K / 16) * 4); };
      l.wqkv = mat(NQKV, D); l.sqkv = (float*)take(NQKV * 4);
      l.wo = mat(D, D); l.so = (float*)take(D * 4);
      l.wgu = mat(2 * F, D); l.sgu = (float*)take(2 * F * 4);
      l.wd = mat(D, F); l.sd = (float*)take(D * 4);
    }
    final_norm = (float*)take(D * 4); emb = (uint16_t*)take((size_t)V * D * 2);
    if (hd[1] >= 2) { hq = (int8_t*)take((size_t)V * D); hs = (float*)take((size_t)V * NG * 4); } else head_int8 = false;
    if (getenv("TG_HEAD") && !strcmp(getenv("TG_HEAD"), "bf16")) head_int8 = false;
    if (off != ((n + 255) & ~(size_t)255) && off != n) { fprintf(stderr, "layout mismatch: %zu vs %zu\n", off, n); exit(1); }

    CK(cudaMalloc(&x, PT * D * 4)); CK(cudaMalloc(&q, PT * D * 4)); CK(cudaMalloc(&a, PT * D * 4));
    CK(cudaMalloc(&hbuf, PT * F * 4)); CK(cudaMalloc(&xn, MT * D * 4)); CK(cudaMalloc(&logits, (size_t)V * 4));
    CK(cudaMalloc(&xq, PT * KS(F))); CK(cudaMalloc(&xs, PT * 4));
    size_t kvb = (size_t)L * KVH * MAXT * HD * 4;
    CK(cudaMalloc(&kc, kvb)); CK(cudaMalloc(&vc, kvb));
    CK(cudaMalloc(&tok, PT * 4)); CK(cudaMalloc(&pos, PT * 4)); CK(cudaMalloc(&slot, PT * 4));
    CK(cudaMalloc(&out, MAXT * 4)); CK(cudaMalloc(&step, 4));
    CK(cudaMemset(slot, 0, PT * 4));
    CK(cudaMalloc(&approx, (size_t)MT * V * 4)); CK(cudaMalloc(&bound, (size_t)MT * V * 4)); CK(cudaMalloc(&lo_key, MT * 4)); CK(cudaMalloc(&ncand, 4));
    CK(cudaMalloc(&res, MT * 4));
    CK(cudaMalloc(&aws.o, (size_t)PT * KVH * NSPL * G * HD * 4)); CK(cudaMalloc(&aws.ml, (size_t)PT * KVH * NSPL * G * 8));
    CK(cudaMalloc(&aws.cnt, PT * KVH * 4)); CK(cudaMemset(aws.cnt, 0, PT * KVH * 4));
    CK(cudaMalloc(&best, MT * 8)); CK(cudaMemset(best, 0, MT * 8)); CK(cudaMemset(ncand, 0, 4)); set_ints<<<1, 32>>>(lo_key, MT, INT_MIN);
    std::vector<float2> rt((size_t)MAXT * HD / 2);
    for (int p = 0; p < MAXT; p++) for (int i = 0; i < HD / 2; i++) {
      double inv = 1.0 / pow(THETA, (2.0 * i) / HD), ang = (double)p * inv;
      rt[(size_t)p * HD / 2 + i] = make_float2((float)cos(ang), (float)sin(ang));
    }
    CK(cudaMalloc(&rope, rt.size() * sizeof(float2)));
    CK(cudaMemcpy(rope, rt.data(), rt.size() * sizeof(float2), cudaMemcpyHostToDevice));
    CK(cudaStreamCreate(&st));
    CK(cudaFuncSetAttribute(bitlinear<D, MT, EP_QKV>, cudaFuncAttributeMaxDynamicSharedMemorySize, MT * KS(D)));
    CK(cudaFuncSetAttribute(bitlinear<D, MT, EP_RESID>, cudaFuncAttributeMaxDynamicSharedMemorySize, MT * KS(D)));
    CK(cudaFuncSetAttribute(bitlinear<D, MT, EP_RELU2>, cudaFuncAttributeMaxDynamicSharedMemorySize, MT * KS(D)));
    CK(cudaFuncSetAttribute(bitlinear<F, MT, EP_RESID>, cudaFuncAttributeMaxDynamicSharedMemorySize, MT * KS(F)));
    CK(cudaFuncSetAttribute(blin<D, MT, EP_QKV, true, KSP_QKV>, cudaFuncAttributeMaxDynamicSharedMemorySize, MT * KS(D)));
    CK(cudaFuncSetAttribute(blin<D, MT, EP_RESID, true, KSP_O>, cudaFuncAttributeMaxDynamicSharedMemorySize, MT * KS(D)));
    CK(cudaFuncSetAttribute(blin<D, MT, EP_RELU2, true, KSP_GU>, cudaFuncAttributeMaxDynamicSharedMemorySize, MT * KS(D)));
    CK(cudaFuncSetAttribute(blin<F, MT, EP_RESID, true, KSP_DOWN>, cudaFuncAttributeMaxDynamicSharedMemorySize, MT * KS(F)));
    CK(cudaFuncSetAttribute(blin<D, MT, EP_QKV, false, KSP_QKV>, cudaFuncAttributeMaxDynamicSharedMemorySize, MT * KS(D)));
    CK(cudaFuncSetAttribute(blin<D, MT, EP_RESID, false, KSP_O>, cudaFuncAttributeMaxDynamicSharedMemorySize, MT * KS(D)));
    CK(cudaFuncSetAttribute(blin<D, MT, EP_RELU2, false, KSP_GU>, cudaFuncAttributeMaxDynamicSharedMemorySize, MT * KS(D)));
    CK(cudaFuncSetAttribute(blin<F, MT, EP_RESID, false, KSP_DOWN>, cudaFuncAttributeMaxDynamicSharedMemorySize, MT * KS(F)));
    auto smem_attr = [](auto k, int b) { CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, b)); };
    smem_attr(blin<D, 2, EP_QKV, true, KSP_QKV>, 2 * KS(D)); smem_attr(blin<D, 2, EP_RESID, true, KSP_O>, 2 * KS(D));
    smem_attr(blin<D, 2, EP_RELU2, true, KSP_GU>, 2 * KS(D)); smem_attr(blin<F, 2, EP_RESID, true, KSP_DOWN>, 2 * KS(F));
    smem_attr(blin<D, 4, EP_QKV, true, KSP_QKV>, 4 * KS(D)); smem_attr(blin<D, 4, EP_RESID, true, KSP_O>, 4 * KS(D));
    smem_attr(blin<D, 4, EP_RELU2, true, KSP_GU>, 4 * KS(D)); smem_attr(blin<F, 4, EP_RESID, true, KSP_DOWN>, 4 * KS(F));
    smem_attr(blin<D, 2, EP_QKV, false, KSP_QKV>, 2 * KS(D)); smem_attr(blin<D, 2, EP_RESID, false, KSP_O>, 2 * KS(D));
    smem_attr(blin<D, 2, EP_RELU2, false, KSP_GU>, 2 * KS(D)); smem_attr(blin<F, 2, EP_RESID, false, KSP_DOWN>, 2 * KS(F));
    smem_attr(blin<D, 4, EP_QKV, false, KSP_QKV>, 4 * KS(D)); smem_attr(blin<D, 4, EP_RESID, false, KSP_O>, 4 * KS(D));
    smem_attr(blin<D, 4, EP_RELU2, false, KSP_GU>, 4 * KS(D)); smem_attr(blin<F, 4, EP_RESID, false, KSP_DOWN>, 4 * KS(F));
    CK(cudaFuncSetAttribute(head8m<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * D * 4));
    CK(cudaFuncSetAttribute(head8m<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, 3 * D * 4));
    CK(cudaFuncSetAttribute(head8m<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 4 * D * 4));
    CK(cudaFuncSetAttribute(head8m<5>, cudaFuncAttributeMaxDynamicSharedMemorySize, 5 * D * 4));
    CK(cudaFuncSetAttribute(head8m<6>, cudaFuncAttributeMaxDynamicSharedMemorySize, 6 * D * 4));
    CK(cudaFuncSetAttribute(head8m<7>, cudaFuncAttributeMaxDynamicSharedMemorySize, 7 * D * 4));
    CK(cudaFuncSetAttribute(head8m<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, 8 * D * 4));
    printf("loaded %s: %.1f MB on GPU (%s ternary weights)\n", path, n / 1e6, base3 ? "base-3" : "2-bit");
  }

  bool use_pdl = !(getenv("TG_PDL") && !strcmp(getenv("TG_PDL"), "0"));
  template <class... KA, class... A> void L_(void (*k)(KA...), dim3 grid, int block, int smem, A... args) {
    cudaLaunchConfig_t c{}; c.gridDim = grid; c.blockDim = block; c.dynamicSmemBytes = smem; c.stream = st;
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
    c.attrs = at; c.numAttrs = use_pdl ? 1 : 0;
    CK(cudaLaunchKernelEx(&c, k, (KA)args...));
  }
  template <int K, int MR, int EP, int KSP> void lin(int M, const uint32_t* W, const float* rs, int N, const Epi& e) {
    if (M > MT) {   // prefill chunk: tensor cores
      const dim3 g(N / TCN, (M + TCM - 1) / TCM);
      if (base3) L_(blin_tc<K, EP, true>, g, 128, 0, M, W, rs, N, (const int8_t*)xq, (const float*)xs, e);
      else L_(blin_tc<K, EP, false>, g, 128, 0, M, W, rs, N, (const int8_t*)xq, (const float*)xs, e);
      return;
    }
    const int grid = N / (16 / KSP);
    if (base3) L_(blin<K, MR, EP, true, KSP>, grid, 256, M * KS(K), M, W, rs, N, (const int8_t*)xq, (const float*)xs, e);
    else L_(blin<K, MR, EP, false, KSP>, grid, 256, M * KS(K), M, W, rs, N, (const int8_t*)xq, (const float*)xs, e);
  }
  template <int MR> void layers(int M) {
    Epi e{}; e.pos = pos; e.slot = slot; e.rope = rope; e.kc = kc; e.vc = vc;
    for (int l = 0; l < L; l++) {
      const Layer& w = ly[l]; e.layer = l;
      const float* nf = nullptr; float* nn = nullptr;
      L_(norm_quant<D, true>, M, 256, 0, (const float*)x, w.in_norm, xq, xs, nn);
      e.y = q;    lin<D, MR, EP_QKV, KSP_QKV>(M, w.wqkv, w.sqkv, NQKV, e);
      if (attn_old) L_(attention, dim3(H, M), 256, 0, (const float*)q, (const float*)kc, (const float*)vc, (const int*)pos, (const int*)slot, l, a);
      else L_(attn_split, dim3(NSPL, KVH, M), 256, 0, (const float*)q, (const float*)kc, (const float*)vc, (const int*)pos, (const int*)slot, l, a, aws);
      L_(norm_quant<D, true>, M, 256, 0, (const float*)a, w.attn_sub, xq, xs, nn);
      e.y = x;    lin<D, MR, EP_RESID, KSP_O>(M, w.wo, w.so, D, e);
      L_(norm_quant<D, true>, M, 256, 0, (const float*)x, w.post_norm, xq, xs, nn);
      e.y = hbuf; lin<D, MR, EP_RELU2, KSP_GU>(M, w.wgu, w.sgu, 2 * F, e);
      L_(norm_quant<F, true>, M, 256, 0, (const float*)hbuf, w.ffn_sub, xq, xs, nn);
      e.y = x;    lin<F, MR, EP_RESID, KSP_DOWN>(M, w.wd, w.sd, D, e);
      (void)nf;
      if (dumpf) { std::vector<float> hx((size_t)M * D); CK(cudaMemcpyAsync(hx.data(), x, M * D * 4, cudaMemcpyDeviceToHost, st));
                   CK(cudaStreamSynchronize(st)); fwrite(hx.data(), 4, hx.size(), dumpf); }
    }
  }
  void head_row(int m) {  // full bf16 logits for row m of x
    norm_quant<D, false><<<1, 256, 0, st>>>(x + (size_t)m * D, final_norm, nullptr, nullptr, xn);
    lm_head<<<(V + 7) / 8, 256, 0, st>>>(xn, emb, logits);
  }
  // next token from row m: greedy argmax; advances pos/out when adv
  void head_next(int m, bool adv) {
    if (!head_int8) { head_row(m); argmax_step<<<1, 1024, 0, st>>>(logits, tok, adv ? pos : nullptr, out, step); return; }
    int8_t* nq = nullptr; float* ns = nullptr;
    L_(norm_quant<D, false>, 1, 256, 0, (const float*)(x + (size_t)m * D), final_norm, nq, ns, xn);
    L_(head8, 48 * 8, 256, 0, (const float*)xn, hq, hs, approx, bound, lo_key);
    L_(head_cand, (V + 255) / 256, 256, 0, (const float*)xn, emb, (const float*)approx, (const float*)bound, (const int*)lo_key, best, ncand);
    L_(head_pick, 1, 1, 0, best, lo_key, tok, adv ? pos : (int*)nullptr, out, step);
  }
  // Process tokens ids[0..n) at positions p0.. through all layers in chunks of MT. Calls cb(row, chunk_start) per chunk.
  template <class CB> void prefill(const std::vector<int>& ids, int p0, CB cb) {
    for (size_t s = 0; s < ids.size(); s += PT) {
      int M = std::min<int>(PT, ids.size() - s);
      std::vector<int> ps(M); for (int i = 0; i < M; i++) ps[i] = p0 + s + i;
      CK(cudaMemcpyAsync(tok, ids.data() + s, M * 4, cudaMemcpyHostToDevice, st));
      CK(cudaMemcpyAsync(pos, ps.data(), M * 4, cudaMemcpyHostToDevice, st));
      embed<<<M, 256, 0, st>>>(tok, emb, x);
      layers<MT>(M);   // M > MT: the matmuls switch to blin_tc inside lin()
      cb(M, (int)s);
    }
  }
  void decode_step() {  // reads tok[0], pos[0]; writes next tok, pos+1, appends to out
    L_(embed, 1, 256, 0, (const int*)tok, emb, x);
    layers<1>(1);
    head_next(0, true);
  }
  // speculative step: rows tok[0..M) at pos[0..M) through the model; res[m] = greedy next token after row m
  template <int MR> void head_multi() {
    L_(head8m<MR>, 48 * 8, 256, MR * D * 4, (const float*)xn, hq, hs, approx, bound, lo_key);
  }
  void spec_rows(int M) {
    L_(embed, M, 256, 0, (const int*)tok, emb, x);
    if (M == 1) layers<1>(1); else if (M == 2) layers<2>(M); else if (M <= 4) layers<4>(M); else layers<MT>(M);
    int8_t* nq = nullptr; float* ns = nullptr;
    L_(norm_quant<D, false>, M, 256, 0, (const float*)x, final_norm, nq, ns, xn);
    if (M == 1) {
      L_(head8, 48 * 8, 256, 0, (const float*)xn, hq, hs, approx, bound, lo_key);
      L_(head_cand, (V + 255) / 256, 256, 0, (const float*)xn, emb, (const float*)approx, (const float*)bound, (const int*)lo_key, best, ncand);
      L_(head_pick, 1, 1, 0, best, lo_key, res, (int*)nullptr, out, step);
      return;
    }
    switch (M) {
      case 2: head_multi<2>(); break; case 3: head_multi<3>(); break; case 4: head_multi<4>(); break;
      case 5: head_multi<5>(); break; case 6: head_multi<6>(); break; case 7: head_multi<7>(); break; default: head_multi<8>(); break;
    }
    L_(head_cand_m, dim3((V + 255) / 256, M), 256, 0, (const float*)xn, emb, (const float*)approx, (const float*)bound, (const int*)lo_key, best);
    L_(head_pick_m, 1, 32, 0, M, best, lo_key, res);
  }
  void build_spec_graphs() {
    for (int M = 1; M <= MT; M++) {
      cudaGraph_t gr;
      CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
      spec_rows(M);
      CK(cudaStreamEndCapture(st, &gr));
      CK(cudaGraphInstantiate(&gm[M], gr, 0));
    }
  }
  void build_graph() {
    cudaGraph_t gr;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    decode_step();
    CK(cudaStreamEndCapture(st, &gr));
    CK(cudaGraphInstantiate(&g, gr, 0));
  }
};

#ifndef TG_NO_MAIN
int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: tg MODEL.tg gen N ids... | logits OUT ids...\n"); return 1; }
  Engine e; e.load(argv[1]);
  std::string mode = argv[2];
  if (mode == "xdump") {  // x after every layer, one chunk of <= MT tokens: float32 [L][M][D]
    std::vector<int> ids; for (int i = 4; i < argc; i++) ids.push_back(atoi(argv[i]));
    e.dumpf = fopen(argv[3], "wb");
    e.prefill(ids, 0, [](int, int) {});
    fclose(e.dumpf); return 0;
  }
  if (mode == "headcheck") {  // int8 exact head vs full bf16 argmax at every prompt position
    std::vector<int> ids; for (int i = 3; i < argc; i++) ids.push_back(atoi(argv[i]));
    std::vector<float> lg(V); int agree = 0, n = 0, cmax = 0; long csum = 0;
    e.prefill(ids, 0, [&](int M, int s) {
      for (int m = 0; m < M; m++) {
        e.head_row(m); CK(cudaMemcpyAsync(lg.data(), e.logits, V * 4, cudaMemcpyDeviceToHost, e.st));
        CK(cudaMemsetAsync(e.ncand, 0, 4, e.st));
        e.head_next(m, false);
        int t8, nc; CK(cudaMemcpyAsync(&t8, e.tok, 4, cudaMemcpyDeviceToHost, e.st)); CK(cudaMemcpyAsync(&nc, e.ncand, 4, cudaMemcpyDeviceToHost, e.st));
        CK(cudaStreamSynchronize(e.st));
        int tb = 0; for (int v = 1; v < V; v++) if (lg[v] > lg[tb]) tb = v;
        agree += (tb == t8); n++; csum += nc; cmax = std::max(cmax, nc);
        if (tb != t8) printf("pos %d: bf16 %d (%.5f) vs int8-exact %d (%.5f)\n", s + m, tb, lg[tb], t8, lg[t8]);
      }
    });
    printf("headcheck: %d/%d positions identical; candidates rescored mean %.1f max %d\n", agree, n, (double)csum / n, cmax);
    return 0;
  }
  if (mode == "logits") {
    std::vector<int> ids; for (int i = 4; i < argc; i++) ids.push_back(atoi(argv[i]));
    FILE* fo = fopen(argv[3], "wb");
    std::vector<float> lg(V);
    e.prefill(ids, 0, [&](int M, int s) {
      for (int m = 0; m < M; m++) {
        e.head_row(m);
        CK(cudaMemcpyAsync(lg.data(), e.logits, V * 4, cudaMemcpyDeviceToHost, e.st));
        CK(cudaStreamSynchronize(e.st));
        fwrite(lg.data(), 4, V, fo);
      }
    });
    fclose(fo);
    printf("wrote %zu x %d logits\n", ids.size(), V);
    return 0;
  }
  if (mode == "gen") {
    int n = atoi(argv[3]);
    std::vector<int> ids; for (int i = 4; i < argc; i++) ids.push_back(atoi(argv[i]));
    cudaEvent_t t0, t1, t2; cudaEventCreate(&t0); cudaEventCreate(&t1); cudaEventCreate(&t2);
    e.build_graph();
    for (int rep = 0; rep < 2; rep++) {  // rep 0 warms up (JIT, caches); rep 1 is timed
      CK(cudaMemsetAsync(e.step, 0, 4, e.st));
      cudaEventRecord(t0, e.st);
      e.prefill(ids, 0, [&](int M, int s) {
        if (s + M == (int)ids.size()) e.last_row = M - 1;
      });
      int pnext = ids.size();
      // first generated token comes from the prefill's last row; argmax_step then writes it to tok/pos/out
      int pm1 = pnext - 1;   // head_next advances pos to pnext and records the first generated token
      CK(cudaMemcpyAsync(e.pos, &pm1, 4, cudaMemcpyHostToDevice, e.st));
      e.head_next(e.last_row, true);
      cudaEventRecord(t1, e.st);
      for (int i = 0; i < n - 1; i++) CK(cudaGraphLaunch(e.g, e.st));
      cudaEventRecord(t2, e.st);
      CK(cudaStreamSynchronize(e.st));
      if (rep == 1) {
        float pf, dc; cudaEventElapsedTime(&pf, t0, t1); cudaEventElapsedTime(&dc, t1, t2);
        std::vector<int> out(n); CK(cudaMemcpy(out.data(), e.out, n * 4, cudaMemcpyDeviceToHost));
        printf("ids:"); for (int t : out) printf(" %d", t); printf("\n");
        printf("prefill %zu tok: %.2f ms (%.0f tok/s) | decode %d tok: %.2f ms/tok, %.1f tok/s\n",
               ids.size(), pf, ids.size() / pf * 1e3, n - 1, dc / (n - 1), (n - 1) / dc * 1e3);
      }
    }
    return 0;
  }
  if (mode == "sgen") {  // greedy generation with n-gram speculative decoding; same tokens as gen
    // Drafts come from the text itself ("prompt lookup"): find the latest earlier occurrence of the last NG_MAX..NG_MIN
    // tokens and propose the tokens that followed it. All rows run in one pass; drafts are kept while they match.
    // Tried and dropped (journal, 9 Dec): an adaptive draft length, and plain decode bursts without a host round trip
    // when there is no draft. Both lost more on repetitive text than they gained on prose.
    const int n = atoi(argv[3]);
    const int ngmax = getenv("TG_NGMAX") ? atoi(getenv("TG_NGMAX")) : 4, ngmin = getenv("TG_NGMIN") ? atoi(getenv("TG_NGMIN")) : 2;
    const int kmax = getenv("TG_DRAFT") ? atoi(getenv("TG_DRAFT")) : MT - 1;
    std::vector<int> ids; for (int i = 4; i < argc; i++) ids.push_back(atoi(argv[i]));
    e.build_spec_graphs();
    int *htok, *hpos, *hres; CK(cudaMallocHost(&htok, MT * 4)); CK(cudaMallocHost(&hpos, MT * 4)); CK(cudaMallocHost(&hres, MT * 4));
    for (int rep = 0; rep < 2; rep++) {
      std::vector<int> seq = ids, outv;
      e.prefill(ids, 0, [&](int M, int s) { if (s + M == (int)ids.size()) e.last_row = M - 1; });
      int pm1 = ids.size() - 1;
      CK(cudaMemcpyAsync(e.pos, &pm1, 4, cudaMemcpyHostToDevice, e.st));
      e.head_next(e.last_row, true);
      CK(cudaMemcpyAsync(hres, e.tok, 4, cudaMemcpyDeviceToHost, e.st)); CK(cudaStreamSynchronize(e.st));
      seq.push_back(hres[0]); outv.push_back(hres[0]);
      int steps = 0, drafted = 0, accepted = 0;
      auto t0 = std::chrono::steady_clock::now();
      while ((int)outv.size() < n) {
        // draft
        std::vector<int> dr;
        const int len = seq.size(), want = std::min(kmax, n - (int)outv.size() - 1);
        for (int g = ngmax; g >= ngmin && dr.empty() && want > 0; g--) {
          if (len <= g) continue;
          for (int st = len - g - 1; st >= 0; st--) {   // latest earlier occurrence of seq[len-g .. len)
            bool ok = true;
            for (int k = 0; k < g && ok; k++) ok = seq[st + k] == seq[len - g + k];
            if (!ok) continue;
            for (int k = st + g; k < len && (int)dr.size() < want; k++) dr.push_back(seq[k]);
            break;
          }
        }
        const int M = 1 + dr.size(), p = len - 1;
        htok[0] = seq.back(); for (int i = 0; i < M; i++) { if (i) htok[i] = dr[i - 1]; hpos[i] = p + i; }
        CK(cudaMemcpyAsync(e.tok, htok, M * 4, cudaMemcpyHostToDevice, e.st));
        CK(cudaMemcpyAsync(e.pos, hpos, M * 4, cudaMemcpyHostToDevice, e.st));
        CK(cudaGraphLaunch(e.gm[M], e.st));
        CK(cudaMemcpyAsync(hres, e.res, M * 4, cudaMemcpyDeviceToHost, e.st));
        CK(cudaStreamSynchronize(e.st));
        int acc = 1; while (acc < M && dr[acc - 1] == hres[acc - 1]) acc++;
        for (int i = 0; i < acc && (int)outv.size() < n; i++) { seq.push_back(hres[i]); outv.push_back(hres[i]); }
        steps++; drafted += M - 1; accepted += acc - 1;
      }
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      if (rep == 1) {
        printf("ids:"); for (int t : outv) printf(" %d", t); printf("\n");
        printf("speculative: %d steps, %.2f tokens/step, drafts accepted %d/%d | decode %d tok: %.2f ms/tok, %.1f tok/s\n",
               steps, (double)(n - 1) / steps, accepted, drafted, n - 1, ms / (n - 1), (n - 1) / ms * 1e3);
      }
    }
    return 0;
  }
  fprintf(stderr, "unknown mode\n");
  return 1;
}
#endif  // TG_NO_MAIN
