#include "flash_attention.h"
#include <cfloat>
#include <cmath>
#include <cstdio>

// ═══════════════════════════════════════════════════════════════════════════════
// NAIVE ATTENTION KERNEL  (correctness reference — do not benchmark this)
// ═══════════════════════════════════════════════════════════════════════════════
//
// Each thread owns one query row and runs three sequential passes over the keys:
//   Pass 1 — find the row-max score  (for numerical stability in exp)
//   Pass 2 — sum exp(score - max)    (softmax denominator)
//   Pass 3 — weighted sum over V     (output)
//
// Recomputing QK^T three times avoids allocating N attention weights per thread.
// Keep N ≤ 2048 for the reference kernel; it is O(N² D) per query.
//
__global__ void naive_attention_kernel(
    const float* __restrict__ Q,   // [B, H, N, D]
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int N, float scale
) {
    int batch = blockIdx.z;
    int head  = blockIdx.y;
    int row   = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;

    int num_heads = gridDim.y;
    int bh_off    = (batch * num_heads + head) * N * HEAD_DIM;

    const float* q    = Q + bh_off + row * HEAD_DIM;
    const float* K_bh = K + bh_off;
    const float* V_bh = V + bh_off;
    float*       o    = O + bh_off + row * HEAD_DIM;

    // ── Pass 1: row max ──────────────────────────────────────────────────────
    float max_s = -FLT_MAX;
    for (int j = 0; j < N; j++) {
        float dot = 0.f;
        for (int d = 0; d < HEAD_DIM; d++)
            dot += q[d] * K_bh[j * HEAD_DIM + d];
        max_s = fmaxf(max_s, dot * scale);
    }

    // ── Pass 2: softmax denominator ──────────────────────────────────────────
    float denom = 0.f;
    for (int j = 0; j < N; j++) {
        float dot = 0.f;
        for (int d = 0; d < HEAD_DIM; d++)
            dot += q[d] * K_bh[j * HEAD_DIM + d];
        denom += expf(dot * scale - max_s);
    }

    // ── Pass 3: weighted sum over V ──────────────────────────────────────────
    for (int d = 0; d < HEAD_DIM; d++) {
        float val = 0.f;
        for (int j = 0; j < N; j++) {
            float dot = 0.f;
            for (int dd = 0; dd < HEAD_DIM; dd++)
                dot += q[dd] * K_bh[j * HEAD_DIM + dd];
            val += (expf(dot * scale - max_s) / denom) * V_bh[j * HEAD_DIM + d];
        }
        o[d] = val;
    }
}


// ═══════════════════════════════════════════════════════════════════════════════
// FLASH ATTENTION FORWARD KERNEL  (Dao et al., 2022 — Algorithm 1)
// ═══════════════════════════════════════════════════════════════════════════════
//
// The core idea: split Q into tiles of Br rows; for each tile, stream all K/V
// tiles through shared memory and maintain a (max, normalizer, output) triplet
// using the online-softmax recurrence.  The full N×N attention matrix is NEVER
// materialised in HBM — memory traffic is O(N·D) instead of O(N²).
//
// Grid:  dim3(ceil(N/Br), num_heads, batch)
// Block: dim3(Br)  — each thread owns one query position
//
// Shared memory layout (per block):
//   Ks[Bc][D]  —  current K tile   (8 KB for Bc=32, D=64)
//   Vs[Bc][D]  —  current V tile   (8 KB)
//   Total: 16 KB  (GTX 1650 has 64 KB shared mem per SM → fits 4 blocks/SM)
//
// Online softmax recurrence (per query row, per K/V tile j):
//   mij      = max(sij)
//   lij      = Σ exp(sij_k − mij)
//   mi_new   = max(mi_prev, mij)
//   li_new   = exp(mi_prev − mi_new)·li_prev + exp(mij − mi_new)·lij
//   oi_new   = exp(mi_prev − mi_new)·oi_prev + exp(mij − mi_new)·(Pij · Vj)
//              where Pij_k = exp(sij_k − mij)  (tile-local softmax numerator)
//
// After all tiles:  O_i = oi / li   (divide by the accumulated normalizer)
//
template <int Br, int Bc, int D>
__launch_bounds__(Br)
__global__ void flash_attention_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int N, float scale
) {
    int batch     = blockIdx.z;
    int head      = blockIdx.y;
    int q_tile    = blockIdx.x;
    int tid       = threadIdx.x;
    int num_heads = gridDim.y;
    int q_idx     = q_tile * Br + tid;   // global query position for this thread

    int bh_off    = (batch * num_heads + head) * N * D;
    const float* Q_bh = Q + bh_off;
    const float* K_bh = K + bh_off;
    const float* V_bh = V + bh_off;
    float*       O_bh = O + bh_off;

    // ── Shared memory: one K tile + one V tile ───────────────────────────────
    __shared__ float Ks[Bc][D];   // current key tile
    __shared__ float Vs[Bc][D];   // current value tile

    // ── Per-thread registers ─────────────────────────────────────────────────
    float qi[D] = {};    // this query's row vector
    float oi[D] = {};    // running (unnormalised) output
    float mi = -FLT_MAX; // running row-max
    float li = 0.f;      // running normalizer (Σ exp)

    if (q_idx < N) {
        for (int d = 0; d < D; d++)
            qi[d] = Q_bh[q_idx * D + d];
    }

    int Tc = (N + Bc - 1) / Bc;   // total number of K/V tiles

    for (int j = 0; j < Tc; j++) {

        // ── Cooperative load: Br threads load Bc*D elements of K and V ───────
        // Round-robin assignment (elem += Br) keeps consecutive threads on
        // consecutive global addresses → coalesced 128-byte memory transactions.
        for (int elem = tid; elem < Bc * D; elem += Br) {
            int row    = elem / D;
            int col    = elem % D;
            int kv_idx = j * Bc + row;
            Ks[row][col] = (kv_idx < N) ? K_bh[kv_idx * D + col] : 0.f;
            Vs[row][col] = (kv_idx < N) ? V_bh[kv_idx * D + col] : 0.f;
        }
        __syncthreads();

        if (q_idx < N) {
            // ── Compute attention scores for this tile ────────────────────────
            float sij[Bc];
            for (int k = 0; k < Bc; k++) {
                float dot = 0.f;
                for (int d = 0; d < D; d++)
                    dot += qi[d] * Ks[k][d];
                // Pad positions beyond N become -inf so their exp() → 0
                sij[k] = (j * Bc + k < N) ? dot * scale : -FLT_MAX;
            }

            // ── Online softmax update ─────────────────────────────────────────
            // Step 1: tile-local max
            float mij = sij[0];
            for (int k = 1; k < Bc; k++) mij = fmaxf(mij, sij[k]);

            // Step 2: tile-local normalizer
            float lij = 0.f;
            for (int k = 0; k < Bc; k++) lij += expf(sij[k] - mij);

            // Step 3: merge running stats with this tile
            //   alpha = rescale factor for the old (accumulated) state
            //   beta  = rescale factor for this tile's contribution
            float mi_new = fmaxf(mi, mij);
            float alpha  = expf(mi  - mi_new);
            float beta   = expf(mij - mi_new);

            float li_new = alpha * li + beta * lij;

            // Step 4: update running output
            //   For each output dimension d:
            //     oi[d] = alpha * oi[d]  +  beta * Σ_k Pij[k] * V[k][d]
            for (int d = 0; d < D; d++) {
                float pv = 0.f;
                for (int k = 0; k < Bc; k++)
                    pv += expf(sij[k] - mij) * Vs[k][d];
                oi[d] = alpha * oi[d] + beta * pv;
            }

            mi = mi_new;
            li = li_new;
        }

        __syncthreads();   // guard shared mem before next tile overwrites it
    }

    // ── Write normalised output ───────────────────────────────────────────────
    if (q_idx < N) {
        for (int d = 0; d < D; d++)
            O_bh[q_idx * D + d] = oi[d] / li;
    }
}


// ═══════════════════════════════════════════════════════════════════════════════
// HOST WRAPPERS
// ═══════════════════════════════════════════════════════════════════════════════

void flash_attention_forward(
    const float* Q, const float* K, const float* V,
    float* O,
    int B, int H, int N
) {
    float scale = 1.f / sqrtf((float)HEAD_DIM);
    dim3 grid((N + BLOCK_Br - 1) / BLOCK_Br, H, B);
    dim3 block(BLOCK_Br);
    flash_attention_kernel<BLOCK_Br, BLOCK_Bc, HEAD_DIM><<<grid, block>>>(
        Q, K, V, O, N, scale
    );
}

void naive_attention_forward(
    const float* Q, const float* K, const float* V,
    float* O,
    int B, int H, int N
) {
    float scale = 1.f / sqrtf((float)HEAD_DIM);
    int threads = (N < 128) ? N : 128;
    dim3 grid((N + threads - 1) / threads, H, B);
    dim3 block(threads);
    naive_attention_kernel<<<grid, block>>>(Q, K, V, O, N, scale);
}
