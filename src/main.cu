#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>
#include "flash_attention.h"

// ─── Helpers ─────────────────────────────────────────────────────────────────

static void rand_fill(float* p, int n) {
    for (int i = 0; i < n; i++)
        p[i] = (float)rand() / RAND_MAX - 0.5f;
}

static float max_abs_diff(const float* a, const float* b, int n) {
    float err = 0.f;
    for (int i = 0; i < n; i++)
        err = fmaxf(err, fabsf(a[i] - b[i]));
    return err;
}

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error at %s:%d — %s\n",                     \
                    __FILE__, __LINE__, cudaGetErrorString(_e));               \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

// ─── Main ────────────────────────────────────────────────────────────────────

int main() {
    // Configuration — change these to stress-test different shapes
    const int B = 1;          // batch size
    const int H = 4;          // number of attention heads
    const int N = 512;        // sequence length  (keep ≤ 2048 for naive kernel)
    const int D = HEAD_DIM;   // head dimension   (set in flash_attention.h)
    const int total = B * H * N * D;

    printf("=== FlashAttention  B=%d  H=%d  N=%d  D=%d ===\n\n", B, H, N, D);

    // ── Host allocations ─────────────────────────────────────────────────────
    float* h_Q     = new float[total];
    float* h_K     = new float[total];
    float* h_V     = new float[total];
    float* h_O_ref = new float[total];
    float* h_O_fa  = new float[total];

    srand(42);
    rand_fill(h_Q, total);
    rand_fill(h_K, total);
    rand_fill(h_V, total);

    // ── Device allocations ───────────────────────────────────────────────────
    float *d_Q, *d_K, *d_V, *d_O;
    size_t bytes = total * sizeof(float);
    CUDA_CHECK(cudaMalloc(&d_Q, bytes));
    CUDA_CHECK(cudaMalloc(&d_K, bytes));
    CUDA_CHECK(cudaMalloc(&d_V, bytes));
    CUDA_CHECK(cudaMalloc(&d_O, bytes));
    CUDA_CHECK(cudaMemcpy(d_Q, h_Q, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_K, h_K, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_V, h_V, bytes, cudaMemcpyHostToDevice));

    // ── CUDA timing events ───────────────────────────────────────────────────
    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    float ms;

    // ── Run naive attention (reference) ──────────────────────────────────────
    CUDA_CHECK(cudaMemset(d_O, 0, bytes));
    CUDA_CHECK(cudaEventRecord(t0));
    naive_attention_forward(d_Q, d_K, d_V, d_O, B, H, N);
    CUDA_CHECK(cudaEventRecord(t1));
    CUDA_CHECK(cudaEventSynchronize(t1));
    CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(h_O_ref, d_O, bytes, cudaMemcpyDeviceToHost));
    printf("Naive attention :  %.3f ms\n", ms);

    // ── Run FlashAttention ───────────────────────────────────────────────────
    CUDA_CHECK(cudaMemset(d_O, 0, bytes));
    CUDA_CHECK(cudaEventRecord(t0));
    flash_attention_forward(d_Q, d_K, d_V, d_O, B, H, N);
    CUDA_CHECK(cudaEventRecord(t1));
    CUDA_CHECK(cudaEventSynchronize(t1));
    CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(h_O_fa, d_O, bytes, cudaMemcpyDeviceToHost));
    printf("Flash attention :  %.3f ms\n\n", ms);

    // ── Correctness check ─────────────────────────────────────────────────────
    float err = max_abs_diff(h_O_ref, h_O_fa, total);
    printf("Max absolute error: %.2e  %s\n", err, err < 1e-4f ? "[PASS]" : "[FAIL]");

    // ── Cleanup ───────────────────────────────────────────────────────────────
    cudaFree(d_Q); cudaFree(d_K); cudaFree(d_V); cudaFree(d_O);
    cudaEventDestroy(t0); cudaEventDestroy(t1);
    delete[] h_Q; delete[] h_K; delete[] h_V;
    delete[] h_O_ref; delete[] h_O_fa;
    return 0;
}
