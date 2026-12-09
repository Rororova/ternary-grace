// Kernel benchmark: ternary-grace bitlinear vs Microsoft BitNet's W2A8 GEMV (gpu/bitnet_kernels), batch 1,
// on the four matrix shapes of BitNet b1.58 2B4T. Weights are cycled through >= 3x the 24 MB L2 so every call
// streams from DRAM, like a real decode step. Times are CUDA-event averages over many calls.
#define TG_NO_MAIN
#include "tg.cu"
#include "../compare/BitNet/gpu/bitnet_kernels/bitnet_kernels.cu"

int main() {
  const int shapes[4][2] = {{NQKV, D}, {D, D}, {2 * F, D}, {D, F}};
  const char* names[4] = {"qkv 3840x2560", "o 2560x2560", "gate+up 13824x2560", "down 2560x6912"};
  cudaStream_t st; CK(cudaStreamCreate(&st));
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
  printf("| shape | weight bytes | ternary-grace v4 GEMV | Microsoft W2A8 GEMV | ours GB/s | MS GB/s |\n|---|---|---|---|---|---|\n");
  for (int si = 0; si < 4; si++) {
    const int N = shapes[si][0], K = shapes[si][1];
    const size_t wb = (size_t)N * K / 4;
    const int R = (int)((72u << 20) / wb) + 1, IT = 400;
    char* W; CK(cudaMalloc(&W, wb * R)); CK(cudaMemset(W, 0x55, wb * R));   // code 1 = weight 0 everywhere: same bytes moved
    float *rs, *xin, *nw, *y; int8_t* xq; float* xs; __nv_bfloat16 *yo, *s, *ws;
    CK(cudaMalloc(&rs, N * 4)); CK(cudaMalloc(&xin, K * 4)); CK(cudaMalloc(&nw, K * 4)); CK(cudaMalloc(&y, N * 4));
    CK(cudaMalloc(&xq, KS(K))); CK(cudaMemset(xq, 0, KS(K))); CK(cudaMalloc(&xs, 4)); CK(cudaMalloc(&yo, N * 2)); CK(cudaMalloc(&s, 2)); CK(cudaMalloc(&ws, 16));
    std::vector<float> ones(K, 1.0f); CK(cudaMemcpy(xin, ones.data(), K * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(nw, ones.data(), K * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(rs, 0, N * 4)); CK(cudaMemset(xq, 1, K)); CK(cudaMemset(xs, 0, 4));
    auto time = [&](auto fn) {
      for (int i = 0; i < 2 * R; i++) fn(i % R);
      cudaEventRecord(a, st);
      for (int i = 0; i < IT; i++) fn(i % R);
      cudaEventRecord(b, st); CK(cudaEventSynchronize(b));
      float ms; cudaEventElapsedTime(&ms, a, b); return ms * 1e3f / IT;
    };
    Epi e{}; e.y = y;
    float tv3;  // ternary-grace GEMV, input pre-quantized like Microsoft's
    if (K == D) tv3 = time([&](int r) { bitlinear<D, 1, EP_STORE><<<N / 16, 256, KS(K), st>>>(1, (const uint32_t*)(W + wb * r), rs, N, xq, xs, e); });
    else        tv3 = time([&](int r) { bitlinear<F, 1, EP_STORE><<<N / 16, 256, KS(K), st>>>(1, (const uint32_t*)(W + wb * r), rs, N, xq, xs, e); });
    const float tms = time([&](int r) { bitlinear_int8xint2(xq, (int8_t*)(W + wb * r), yo, s, ws, 1, N, K, st); });
    printf("| %s | %.2f MB | %.2f us | %.2f us | %.0f | %.0f |\n", names[si], wb / 1e6, tv3, tms, wb / tv3 / 1e3, wb / tms / 1e3);
    CK(cudaGetLastError());
    cudaFree(W); cudaFree(rs); cudaFree(xin); cudaFree(nw); cudaFree(y); cudaFree(xq); cudaFree(xs); cudaFree(yo); cudaFree(s); cudaFree(ws);
  }
  return 0;
}
