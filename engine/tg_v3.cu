// ternary-grace v1: BitNet b1.58 2B4T inference engine for NVIDIA GB10 (sm_121).
//
// v1 is deliberately plain: one kernel per step of the model, no fusion, checked against ref/ref.py.
// Later versions fuse kernels and shrink bytes; this one is the correctness baseline.
//
//   tg MODEL.tg gen N id id id ...      greedy-generate N tokens after the prompt ids; prints ids + speed
//   tg MODEL.tg logits OUT.f32 id ...   write logits for every prompt position (float32 [T][V]) for testing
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
constexpr int MT = 8;           // rows per prefill chunk
constexpr float EPS = 1e-5f;
constexpr double THETA = 500000.0;
constexpr int HG = 128, NG = D / HG;   // int8 head: one scale per 128 values of a vocabulary row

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
// constant data (weights) can go first. Data written by the predecessor is read with __ldcg (L2), never
// __ldg: the non-coherent path can return stale lines under PDL (found in the Nantiro engine).
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

// ---------------------------------------------------------------- kernels
__global__ void embed(const int* tok, const uint16_t* emb, float* x) {
  const int m = blockIdx.x;
  const uint16_t* e = emb + (size_t)tok[m] * D;
  for (int i = threadIdx.x; i < D; i += blockDim.x) x[(size_t)m * D + i] = __uint_as_float((uint32_t)e[i] << 16);
}

// RMSNorm then per-row absmax int8 quantization (BitLinear's input). One block per row.
// Writes xq [M][K] int8 and xs[m] = 127 / absmax. With QUANT=false writes the normalized floats instead.
template <int K, bool QUANT>
__global__ void __launch_bounds__(256) norm_quant(const float* x, const float* w, int8_t* xq, float* xs, float* xn) {
  __shared__ float sh[8];
  const int m = blockIdx.x;
  const float4* x4 = reinterpret_cast<const float4*>(x + (size_t)m * K);
  const float4* w4 = reinterpret_cast<const float4*>(w);
  float ss = 0;
  for (int i = threadIdx.x; i < K / 4; i += 256) { float4 v = x4[i]; ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w; }
  ss = block_reduce(ss, sh, [](float a, float b) { return a + b; });
  const float c = rsqrtf(ss / K + EPS);
  if (!QUANT) {
    for (int i = threadIdx.x; i < K / 4; i += 256) {
      float4 v = x4[i], g = w4[i];
      reinterpret_cast<float4*>(xn + (size_t)m * K)[i] = make_float4(g.x * (v.x * c), g.y * (v.y * c), g.z * (v.z * c), g.w * (v.w * c));
    }
    return;
  }
  float mx = 0;
  for (int i = threadIdx.x; i < K / 4; i += 256) {
    float4 v = x4[i], g = w4[i];
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(g.x * (v.x * c)), fabsf(g.y * (v.y * c))), fmaxf(fabsf(g.z * (v.z * c)), fabsf(g.w * (v.w * c)))));
  }
  mx = block_reduce(mx, sh, [](float a, float b) { return fmaxf(a, b); });
  const float s = 127.0f / fmaxf(mx, 1e-5f);
  for (int i = threadIdx.x; i < K / 4; i += 256) {
    float4 v = x4[i], g = w4[i];
    float h[4] = {g.x * (v.x * c), g.y * (v.y * c), g.z * (v.z * c), g.w * (v.w * c)};
    uint32_t pk = 0;
    for (int j = 0; j < 4; j++) pk |= (uint32_t)((int)fminf(fmaxf(rintf(h[j] * s), -128.f), 127.f) & 0xff) << (8 * j);
    reinterpret_cast<uint32_t*>(xq + (size_t)m * K)[i] = pk;
  }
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

// y[m][n] = (sum_k W[n][k] * xq[m][k]) * rs[n] / xs[m].  One warp -> rows (r0, r0+1), 8 warps per block.
// W: uint32 [N][K/16] 2-bit codes; one word unpacks to four int8x4 that meet four int8x4 activation words in dp4a.
// v3 (fused): the block first RMSNorms + int8-quantizes its input rows itself (no separate norm kernel),
// then each warp walks row pairs (r0, r0+1) with a grid-stride loop. The first pair's weights are loaded
// into registers before pdl_wait, so they stream in while the previous kernel is still finishing.
template <int K, int MR, int EP>
__global__ void __launch_bounds__(256) bitlinear(int M, const uint32_t* __restrict__ W, const float* __restrict__ rs, int N,
                                                 const float* xin, const float* __restrict__ nw, Epi ep) {
  extern __shared__ __align__(16) int8_t xqs[];  // [M][K]
  __shared__ float xsc[MR], sh[8];
  constexpr int NW = K / 16, NWL = (NW + 31) / 32;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int pair = blockIdx.x * 8 + warp;
  uint32_t wa[NWL], wb[NWL];
  {
    const uint32_t* w0 = W + (size_t)min(pair, N / 2 - 1) * 2 * NW;
#pragma unroll
    for (int i = 0; i < NWL; i++) { const int w = lane + 32 * i; wa[i] = (w < NW) ? __ldg(w0 + w) : 0u; wb[i] = (w < NW) ? __ldg(w0 + NW + w) : 0u; }
  }
  pdl_trigger();
  pdl_wait();
  for (int m = 0; m < M; m++) {   // RMSNorm(x) * nw, absmax int8 -- same arithmetic as norm_quant
    const float4* x4 = reinterpret_cast<const float4*>(xin + (size_t)m * K);
    const float4* w4 = reinterpret_cast<const float4*>(nw);
    float ss = 0;
    for (int i = threadIdx.x; i < K / 4; i += 256) { float4 v = __ldcg(x4 + i); ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w; }
    ss = block_reduce(ss, sh, [](float a, float b) { return a + b; });
    const float c = rsqrtf(ss / K + EPS);
    float mx = 0;
    for (int i = threadIdx.x; i < K / 4; i += 256) {
      float4 v = __ldcg(x4 + i), g = __ldg(w4 + i);
      mx = fmaxf(mx, fmaxf(fmaxf(fabsf(g.x * (v.x * c)), fabsf(g.y * (v.y * c))), fmaxf(fabsf(g.z * (v.z * c)), fabsf(g.w * (v.w * c)))));
    }
    mx = block_reduce(mx, sh, [](float a, float b) { return fmaxf(a, b); });
    const float s = 127.0f / fmaxf(mx, 1e-5f);
    for (int i = threadIdx.x; i < K / 4; i += 256) {
      float4 v = __ldcg(x4 + i), g = __ldg(w4 + i);
      float h[4] = {g.x * (v.x * c), g.y * (v.y * c), g.z * (v.z * c), g.w * (v.w * c)};
      uint32_t pk = 0;
#pragma unroll
      for (int j = 0; j < 4; j++) pk |= (uint32_t)((int)fminf(fmaxf(rintf(h[j] * s), -128.f), 127.f) & 0xff) << (8 * j);
      reinterpret_cast<uint32_t*>(xqs + (size_t)m * K)[i] = pk;
    }
    if (threadIdx.x == 0) xsc[m] = s;
  }
  __syncthreads();
  for (bool first = true; pair < N / 2; pair += gridDim.x * 8, first = false) {
  const int r0 = pair * 2;
  if (!first) {
    const uint32_t* w0 = W + (size_t)r0 * NW;
#pragma unroll
    for (int i = 0; i < NWL; i++) { const int w = lane + 32 * i; wa[i] = (w < NW) ? __ldg(w0 + w) : 0u; wb[i] = (w < NW) ? __ldg(w0 + NW + w) : 0u; }
  }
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
          const int4 xv = *reinterpret_cast<const int4*>(xqs + (size_t)m * K + w * 16);
          acc0[m] = __dp4a(a3, xv.w, __dp4a(a2, xv.z, __dp4a(a1, xv.y, __dp4a(a0, xv.x, acc0[m]))));
          acc1[m] = __dp4a(b3, xv.w, __dp4a(b2, xv.z, __dp4a(b1, xv.y, __dp4a(b0, xv.x, acc1[m]))));
        }
      }
    }
  }
  const float rs0 = rs[r0], rs1 = rs[r0 + 1];
#pragma unroll
  for (int m = 0; m < MR; m++) {
    if (m >= M) break;
    const int s0 = warp_isum(acc0[m]), s1 = warp_isum(acc1[m]);
    if (lane != (m & 31)) continue;
    const float sx = xsc[m];
    float y0 = ((float)s0 * rs0) / sx, y1 = ((float)s1 * rs1) / sx;
    if (EP == EP_STORE) { ep.y[(size_t)m * N + r0] = y0; ep.y[(size_t)m * N + r0 + 1] = y1; }
    else if (EP == EP_RESID) { float* yp = ep.y + (size_t)m * N + r0; const float2 o = __ldcg(reinterpret_cast<const float2*>(yp)); yp[0] = o.x + y0; yp[1] = o.y + y1; }
    else if (EP == EP_RELU2) { float g = fmaxf(y0, 0.f); ep.y[(size_t)m * (N / 2) + r0 / 2] = g * g * y1; }
    else {  // EP_QKV
      const int p = ep.pos[m];
      if (r0 < D + KVD) {  // q or k: rows (r0, r0+1) are the rotate-half pair (i, i+64) after the converter's permutation
        const float2 cs = ep.rope[(size_t)p * (HD / 2) + (r0 % HD) / 2];
        const float t0 = y0 * cs.x - y1 * cs.y, t1 = y1 * cs.x + y0 * cs.y;
        y0 = t0; y1 = t1;
      }
      if (r0 < D) { ep.y[(size_t)m * D + r0] = y0; ep.y[(size_t)m * D + r0 + 1] = y1; }
      else {
        int r = r0 - D; float* c = ep.kc;
        if (r >= KVD) { r -= KVD; c = ep.vc; }
        float* dst = c + kv_off(ep.slot[m], ep.layer, r / HD) + (size_t)p * HD + (r % HD);
        dst[0] = y0; dst[1] = y1;
      }
    }
  }
  }  // pair loop
}

// Causal attention for one (head, row). q and cached k share the RoPE row permutation, so q.k is unchanged.
__global__ void __launch_bounds__(256) attention(const float* q, const float* kc, const float* vc, const int* pos, const int* slot,
                                                 int layer, float* out) {
  __shared__ float qs[HD], sc[MAXT], red[2][HD], sh[8];
  const int h = blockIdx.x, m = blockIdx.y, kvh = h / (H / KVH);
  pdl_trigger();
  const int T = pos[m] + 1, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x < HD) qs[threadIdx.x] = q[(size_t)m * D + h * HD + threadIdx.x];
  __syncthreads();
  const float* K = kc + kv_off(slot[m], layer, kvh);
  const float* Vv = vc + kv_off(slot[m], layer, kvh);
  const float scale = rsqrtf((float)HD);
  const float4 q4 = reinterpret_cast<const float4*>(qs)[lane];
  for (int t = warp; t < T; t += 8) {
    const float4 k4 = reinterpret_cast<const float4*>(K + (size_t)t * HD)[lane];
    const float d = warp_sum(q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w);
    if (lane == 0) sc[t] = d * scale;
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
  for (int t = half; t < T; t += 2) acc += sc[t] * Vv[(size_t)t * HD + d];
  red[half][d] = acc;
  __syncthreads();
  if (threadIdx.x < HD) out[(size_t)m * D + h * HD + d] = (red[0][d] + red[1][d]) / sum;
}

// logits[v] = xn . emb[v] (tied bf16 embeddings). One warp per vocab row, 8 bf16 per 16-byte load.
__global__ void __launch_bounds__(256) lm_head(const float* xn, const uint16_t* emb, float* logits) {
  __shared__ __align__(16) float xs[D];
  for (int i = threadIdx.x; i < D; i += 256) xs[i] = xn[i];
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
  float best = -INFINITY; int idx = 0x7fffffff;
  for (int v = threadIdx.x; v < V; v += 1024) { float l = logits[v]; if (l > best) { best = l; idx = v; } }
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
  if (threadIdx.x < NG) { float s = 0; for (int d = 0; d < HG; d++) s += fabsf(xn[threadIdx.x * HG + d]); xl1[threadIdx.x] = s; }
  float xr[CPL][16];                    // this lane's slice of x, kept in registers for every row
#pragma unroll
  for (int i = 0; i < CPL; i++)
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const float4 v = reinterpret_cast<const float4*>(xn)[(lane + 32 * i) * 4 + j];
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
  const float lo = unord_f(*lo_key);
  const int lane = threadIdx.x & 31, v0 = (blockIdx.x * 8 + (threadIdx.x >> 5)) * 32;
  const int vl = v0 + lane;
  unsigned m = __ballot_sync(~0u, vl < V && approx[vl] + bound[vl] >= lo);
  const float4* x4 = reinterpret_cast<const float4*>(xn);
  while (m) {
    const int v = v0 + __ffs(m) - 1; m &= m - 1;
    const uint4* e = reinterpret_cast<const uint4*>(emb + (size_t)v * D);
    float acc = 0;
    for (int c = lane; c < D / 8; c += 32) {
      const uint4 u = __ldg(e + c); const float4 xa = x4[2 * c], xb = x4[2 * c + 1];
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
  const int v = (int)(0xffffffffu - (unsigned)(*best & 0xffffffffull));
  tok[0] = v;
  if (pos) { pos[0] += 1; out[step[0]++] = v; }
  *best = 0ull; *lo_key = INT_MIN;
}
__global__ void set_int(int* p, int v) { *p = v; }

// ---------------------------------------------------------------- host side
struct Engine {
  std::vector<Layer> ly; const float* final_norm; const uint16_t* emb; const int8_t* hq = nullptr; const float* hs = nullptr;
  float *approx, *bound; int *lo_key, *ncand; unsigned long long* best; bool head_int8 = true;
  float *x, *q, *a, *hbuf, *xn, *logits, *kc, *vc; int8_t* xq; float* xs; float2* rope;
  int *tok, *pos, *slot, *out, *step;
  cudaStream_t st; cudaGraphExec_t g = nullptr; FILE* dumpf = nullptr; int last_row = 0;  // dumpf: debug, x after every layer

  void load(const char* path) {
    FILE* f = fopen(path, "rb"); if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END); size_t n = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<char> host(n);
    if (fread(host.data(), 1, n, f) != n) { fprintf(stderr, "short read\n"); exit(1); }
    fclose(f);
    int32_t hd[16]; memcpy(hd, host.data(), 64);
    if (memcmp(hd, "TGRC", 4) || hd[2] != D || hd[3] != F || hd[6] != L || hd[7] != V) { fprintf(stderr, "bad model file\n"); exit(1); }
    char* dev; CK(cudaMalloc(&dev, n)); CK(cudaMemcpy(dev, host.data(), n, cudaMemcpyHostToDevice));
    size_t off = 256;
    auto take = [&](size_t bytes) { char* p = dev + off; off += bytes; off = (off + 255) & ~(size_t)255; return (void*)p; };
    ly.resize(L);
    for (auto& l : ly) {
      l.in_norm = (float*)take(D * 4); l.attn_sub = (float*)take(D * 4); l.post_norm = (float*)take(D * 4); l.ffn_sub = (float*)take(F * 4);
      l.wqkv = (uint32_t*)take((size_t)NQKV * D / 4); l.sqkv = (float*)take(NQKV * 4);
      l.wo = (uint32_t*)take((size_t)D * D / 4); l.so = (float*)take(D * 4);
      l.wgu = (uint32_t*)take((size_t)2 * F * D / 4); l.sgu = (float*)take(2 * F * 4);
      l.wd = (uint32_t*)take((size_t)D * F / 4); l.sd = (float*)take(D * 4);
    }
    final_norm = (float*)take(D * 4); emb = (uint16_t*)take((size_t)V * D * 2);
    if (hd[1] >= 2) { hq = (int8_t*)take((size_t)V * D); hs = (float*)take((size_t)V * NG * 4); } else head_int8 = false;
    if (getenv("TG_HEAD") && !strcmp(getenv("TG_HEAD"), "bf16")) head_int8 = false;
    if (off != ((n + 255) & ~(size_t)255) && off != n) { fprintf(stderr, "layout mismatch: %zu vs %zu\n", off, n); exit(1); }

    CK(cudaMalloc(&x, MT * D * 4)); CK(cudaMalloc(&q, MT * D * 4)); CK(cudaMalloc(&a, MT * D * 4));
    CK(cudaMalloc(&hbuf, MT * F * 4)); CK(cudaMalloc(&xn, D * 4)); CK(cudaMalloc(&logits, (size_t)V * 4));
    CK(cudaMalloc(&xq, MT * F)); CK(cudaMalloc(&xs, MT * 4));
    size_t kvb = (size_t)L * KVH * MAXT * HD * 4;
    CK(cudaMalloc(&kc, kvb)); CK(cudaMalloc(&vc, kvb));
    CK(cudaMalloc(&tok, MT * 4)); CK(cudaMalloc(&pos, MT * 4)); CK(cudaMalloc(&slot, MT * 4));
    CK(cudaMalloc(&out, MAXT * 4)); CK(cudaMalloc(&step, 4));
    CK(cudaMemset(slot, 0, MT * 4));
    CK(cudaMalloc(&approx, V * 4)); CK(cudaMalloc(&bound, V * 4)); CK(cudaMalloc(&lo_key, 4)); CK(cudaMalloc(&ncand, 4));
    CK(cudaMalloc(&best, 8)); CK(cudaMemset(best, 0, 8)); CK(cudaMemset(ncand, 0, 4)); set_int<<<1, 1>>>(lo_key, INT_MIN);
    std::vector<float2> rt((size_t)MAXT * HD / 2);
    for (int p = 0; p < MAXT; p++) for (int i = 0; i < HD / 2; i++) {
      double inv = 1.0 / pow(THETA, (2.0 * i) / HD), ang = (double)p * inv;
      rt[(size_t)p * HD / 2 + i] = make_float2((float)cos(ang), (float)sin(ang));
    }
    CK(cudaMalloc(&rope, rt.size() * sizeof(float2)));
    CK(cudaMemcpy(rope, rt.data(), rt.size() * sizeof(float2), cudaMemcpyHostToDevice));
    CK(cudaStreamCreate(&st));
    CK(cudaFuncSetAttribute(bitlinear<D, MT, EP_QKV>, cudaFuncAttributeMaxDynamicSharedMemorySize, MT * D));
    CK(cudaFuncSetAttribute(bitlinear<D, MT, EP_RESID>, cudaFuncAttributeMaxDynamicSharedMemorySize, MT * D));
    CK(cudaFuncSetAttribute(bitlinear<D, MT, EP_RELU2>, cudaFuncAttributeMaxDynamicSharedMemorySize, MT * D));
    CK(cudaFuncSetAttribute(bitlinear<F, MT, EP_RESID>, cudaFuncAttributeMaxDynamicSharedMemorySize, MT * F));
    printf("loaded %s: %.1f MB on GPU\n", path, n / 1e6);
  }

  template <class... KA, class... A> void pdl(void (*k)(KA...), int grid, int smem, A... args) {
    cudaLaunchConfig_t c{}; c.gridDim = grid; c.blockDim = 256; c.dynamicSmemBytes = smem; c.stream = st;
    cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1;
    c.attrs = at; c.numAttrs = 1;
    CK(cudaLaunchKernelEx(&c, k, (KA)args...));
  }
  int gcap = getenv("TG_GRID") ? atoi(getenv("TG_GRID")) : 0;   // 0: one row pair per warp (no grid-stride)
  int grid_for(int N) const { return gcap > 0 ? std::min(N / 16, gcap) : N / 16; }
  template <int MR> void layers(int M) {
    Epi e{}; e.pos = pos; e.slot = slot; e.rope = rope; e.kc = kc; e.vc = vc;
    for (int l = 0; l < L; l++) {
      const Layer& w = ly[l]; e.layer = l;
      e.y = q;    pdl(bitlinear<D, MR, EP_QKV>, grid_for(NQKV), M * D, M, w.wqkv, w.sqkv, NQKV, (const float*)x, w.in_norm, e);
      attention<<<dim3(H, M), 256, 0, st>>>(q, kc, vc, pos, slot, l, a);
      e.y = x;    pdl(bitlinear<D, MR, EP_RESID>, grid_for(D), M * D, M, w.wo, w.so, D, (const float*)a, w.attn_sub, e);
      e.y = hbuf; pdl(bitlinear<D, MR, EP_RELU2>, grid_for(2 * F), M * D, M, w.wgu, w.sgu, 2 * F, (const float*)x, w.post_norm, e);
      e.y = x;    pdl(bitlinear<F, MR, EP_RESID>, grid_for(D), M * F, M, w.wd, w.sd, D, (const float*)hbuf, w.ffn_sub, e);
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
    norm_quant<D, false><<<1, 256, 0, st>>>(x + (size_t)m * D, final_norm, nullptr, nullptr, xn);
    head8<<<48 * 8, 256, 0, st>>>(xn, hq, hs, approx, bound, lo_key);
    head_cand<<<(V + 255) / 256, 256, 0, st>>>(xn, emb, approx, bound, lo_key, best, ncand);
    head_pick<<<1, 1, 0, st>>>(best, lo_key, tok, adv ? pos : nullptr, out, step);
  }
  // Process tokens ids[0..n) at positions p0.. through all layers in chunks of MT. Calls cb(row, chunk_start) per chunk.
  template <class CB> void prefill(const std::vector<int>& ids, int p0, CB cb) {
    for (size_t s = 0; s < ids.size(); s += MT) {
      int M = std::min<int>(MT, ids.size() - s);
      std::vector<int> ps(M); for (int i = 0; i < M; i++) ps[i] = p0 + s + i;
      CK(cudaMemcpyAsync(tok, ids.data() + s, M * 4, cudaMemcpyHostToDevice, st));
      CK(cudaMemcpyAsync(pos, ps.data(), M * 4, cudaMemcpyHostToDevice, st));
      embed<<<M, 256, 0, st>>>(tok, emb, x);
      layers<MT>(M);
      cb(M, (int)s);
    }
  }
  void decode_step() {  // reads tok[0], pos[0]; writes next tok, pos+1, appends to out
    embed<<<1, 256, 0, st>>>(tok, emb, x);
    layers<1>(1);
    head_next(0, true);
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
  fprintf(stderr, "unknown mode\n");
  return 1;
}
#endif  // TG_NO_MAIN
