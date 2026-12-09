// Matmul kernel benchmark for v5: 2-bit vs base-3 weights and the K split (KSP) of blin, batch 1, on the four matrix
// shapes of BitNet b1.58 2B4T. Weights cycle through >= 3x the 24 MB L2 so every call streams from DRAM, as in a
// real decode step. Times are CUDA-event averages; GB/s counts weight bytes only.
//   nvcc -O3 -std=c++17 -arch=sm_121 -o engine/kbench3 engine/kbench3.cu && engine/kbench3
#define TG_NO_MAIN
#include "tg.cu"

template <int K, bool B3, int KSP> float run(int N, cudaStream_t st, cudaEvent_t a, cudaEvent_t b) {
  constexpr int NW = B3 ? KS(K) / 20 : K / 16;
  const size_t wb = (size_t)N * NW * 4;
  const int R = (int)((72u << 20) / wb) + 1, IT = 400;
  char* W; CK(cudaMalloc(&W, wb * R)); CK(cudaMemset(W, 0x55, wb * R));
  float *rs, *y, *xs; int8_t* xq;
  CK(cudaMalloc(&rs, N * 4)); CK(cudaMalloc(&y, N * 4)); CK(cudaMalloc(&xs, 4)); CK(cudaMalloc(&xq, KS(K)));
  CK(cudaMemset(rs, 0, N * 4)); CK(cudaMemset(xq, 1, KS(K))); CK(cudaMemset(xs, 0, 4));
  CK(cudaFuncSetAttribute(blin<K, 1, EP_STORE, B3, KSP>, cudaFuncAttributeMaxDynamicSharedMemorySize, KS(K)));
  Epi e{}; e.y = y;
  auto fn = [&](int r) { blin<K, 1, EP_STORE, B3, KSP><<<N / (16 / KSP), 256, KS(K), st>>>(1, (const uint32_t*)(W + wb * r), rs, N, xq, xs, e); };
  for (int i = 0; i < 2 * R; i++) fn(i % R);
  cudaEventRecord(a, st);
  for (int i = 0; i < IT; i++) fn(i % R);
  cudaEventRecord(b, st); CK(cudaEventSynchronize(b)); CK(cudaGetLastError());
  float ms; cudaEventElapsedTime(&ms, a, b);
  cudaFree(W); cudaFree(rs); cudaFree(y); cudaFree(xs); cudaFree(xq);
  const float us = ms * 1e3f / IT;
  printf(" %6.2f us %4.0f GB/s |", us, wb / us / 1e3);
  return us;
}
template <int K, bool B3> void row(const char* name, int N, cudaStream_t st, cudaEvent_t a, cudaEvent_t b) {
  printf("| %s %s |", name, B3 ? "base-3" : "2-bit ");
  run<K, B3, 1>(N, st, a, b); run<K, B3, 2>(N, st, a, b); run<K, B3, 4>(N, st, a, b); run<K, B3, 8>(N, st, a, b);
  printf("\n");
}
int main() {
  cudaStream_t st; CK(cudaStreamCreate(&st));
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  printf("| shape | KSP 1 | KSP 2 | KSP 4 | KSP 8 |\n|---|---|---|---|---|\n");
  row<D, false>("qkv 3840x2560    ", NQKV, st, a, b);  row<D, true>("qkv 3840x2560    ", NQKV, st, a, b);
  row<D, false>("o 2560x2560      ", D, st, a, b);     row<D, true>("o 2560x2560      ", D, st, a, b);
  row<D, false>("gate+up 13824x2560", 2 * F, st, a, b); row<D, true>("gate+up 13824x2560", 2 * F, st, a, b);
  row<F, false>("down 2560x6912   ", D, st, a, b);     row<F, true>("down 2560x6912   ", D, st, a, b);
  return 0;
}
