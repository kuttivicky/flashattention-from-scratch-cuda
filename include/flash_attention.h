#pragma once
#include <cuda_runtime.h>

// ─── Compile-time kernel hyperparameters ────────────────────────────────────
// Br: queries per thread block  |  Bc: keys/values per tile  |  HEAD_DIM: d_k
constexpr int BLOCK_Br = 32;
constexpr int BLOCK_Bc = 32;
constexpr int HEAD_DIM  = 64;

// ─── Public API ──────────────────────────────────────────────────────────────
// All tensors are device pointers with layout [batch, heads, seq_len, head_dim]

// FlashAttention forward pass — O(N) HBM memory, numerically identical to naive
void flash_attention_forward(
    const float* Q, const float* K, const float* V,
    float* O,
    int batch_size, int num_heads, int seq_len
);

// Standard O(N²) attention — used as correctness reference only
void naive_attention_forward(
    const float* Q, const float* K, const float* V,
    float* O,
    int batch_size, int num_heads, int seq_len
);
