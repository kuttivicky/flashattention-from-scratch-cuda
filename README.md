# FlashAttention from Scratch — CUDA

A clean, heavily-commented CUDA C++ implementation of the **FlashAttention** forward pass (Dao et al., 2022), written from scratch for learning purposes. Runs on an NVIDIA GTX 1650 (sm_75).

---

## Results

Benchmarked on **GTX 1650** — B=1, H=4, N=512, D=64:

| Kernel | Time | Speedup |
|--------|------|---------|
| Naive O(N²) attention | 531.991 ms | 1× |
| **FlashAttention** | **1.421 ms** | **🚀 374×** |

```
=== FlashAttention  B=1  H=4  N=512  D=64 ===

Naive attention :  531.991 ms
Flash attention :  1.421 ms

Max absolute error: 7.45e-08  [PASS]
```

Numerically identical to naive softmax attention — max absolute error of **7.45e-08** (float32 rounding noise).

### Nsight Systems Profile

```
 Time (%)  Total Time        Name
 --------  ----------------  ----------------------
     73.9  537 ms            cudaEventSynchronize (naive kernel dominates here)
      0.1  773 µs            cudaLaunchKernel (both kernels combined)

 Memory transfers: 1.57 MB H→D  |  1.05 MB D→H
```

The profiler confirms the naive kernel is almost entirely stalled waiting on HBM reads, while the FlashAttention kernel completes before the naive kernel even finishes its first softmax row.

---

## The Problem with Standard Attention

Standard scaled dot-product attention looks simple on paper:

```
Attention(Q, K, V) = softmax(Q Kᵀ / √d) · V
```

But naively, this requires materialising the full **N × N** attention matrix in GPU memory (HBM). For a sequence of length 4096 with 8 heads and float32, that's:

```
4096 × 4096 × 8 heads × 4 bytes = 537 MB  — just for attention weights
```

This blows up fast. The bottleneck isn't arithmetic — it's **memory bandwidth**.

---

## How FlashAttention Fixes It

FlashAttention never writes the N×N matrix to HBM at all. Instead, it:

1. **Tiles Q** into row-blocks of size `Br`
2. **Streams K and V** through shared memory one tile (`Bc` rows) at a time
3. **Accumulates the output incrementally** using an *online softmax* recurrence

```
┌────────────────────────────────────────────────────┐
│                    HBM (slow)                      │
│   Q ──────────────────────────────────► O          │
│   K ──► tile ──► tile ──► tile ──► ...             │
│   V ──► tile ──► tile ──► tile ──► ...             │
└───────────┬────────────────────────────────────────┘
            │ load one tile at a time
┌───────────▼────────────────────────────────────────┐
│              Shared Memory (fast, 64 KB)            │
│   Ks[Bc][D]   Vs[Bc][D]                            │
│   ← 8 KB  →   ← 8 KB  →   (16 KB total / block)   │
└───────────┬────────────────────────────────────────┘
            │ compute in registers
┌───────────▼────────────────────────────────────────┐
│              Registers (fastest)                    │
│   qi[D]   oi[D]   sij[Bc]   mi   li               │
└────────────────────────────────────────────────────┘
```

Memory traffic drops from **O(N²)** to **O(N·D)** — a massive win for long sequences.

---

## The Online Softmax Trick

The clever part: you can compute softmax *incrementally*, one tile at a time, without ever seeing all scores simultaneously.

For each K/V tile `j`, maintain a running triplet `(mi, li, oi)`:

```
mij    = max(sij)                          ← tile-local max
lij    = Σ exp(sij_k − mij)               ← tile-local normalizer

mi_new = max(mi_prev, mij)
α      = exp(mi_prev − mi_new)            ← rescale old state
β      = exp(mij    − mi_new)             ← rescale new tile

li_new = α · li_prev  +  β · lij
oi_new = α · oi_prev  +  β · (Pij · Vj)   where Pij_k = exp(sij_k − mij)
```

After all tiles:  **O = oi / li**

This is mathematically identical to computing the full softmax at once — the rescaling factors `α` and `β` ensure the numerics stay stable throughout.

---

## Project Structure

```
FlashAttention_projects/
├── include/
│   └── flash_attention.h        # Kernel hyperparameters + API declarations
├── src/
│   ├── flash_attention.cu       # Naive kernel + FlashAttention kernel + host wrappers
│   └── main.cu                  # Test harness: timing + correctness verification
├── flash_profile.nsys-rep       # Nsight Systems profile (open in Nsight Systems UI)
├── flash_profile.sqlite         # Profile database
└── CLAUDE.md                    # Guidance for Claude Code
```

---

## Kernel Design

| Parameter | Value | Notes |
|-----------|-------|-------|
| `BLOCK_Br` | 32 | Queries per thread block (= threads per block) |
| `BLOCK_Bc` | 32 | Keys/Values per shared-memory tile |
| `HEAD_DIM` | 64 | Attention head dimension |
| Grid | `(⌈N/Br⌉, H, B)` | One block per Q-tile per head per batch |
| Shared mem | 16 KB / block | `Ks[32][64]` + `Vs[32][64]` |
| Target GPU | GTX 1650 | Turing, sm_75, 64 KB shared mem / SM |

Each thread owns **one query row** and keeps `qi`, `oi`, `mi`, `li` in registers for the entire duration of its K/V tile loop.

The cooperative shared-memory load assigns elements round-robin across threads (`stride = Br`), keeping consecutive threads on consecutive global addresses for **coalesced 128-byte memory transactions**.

---

## Build & Run

No CMake needed — just `nvcc`:

```bash
mkdir -p build
nvcc -std=c++17 -O3 -arch=sm_75 -I./include -o build/flash_attention src/flash_attention.cu src/main.cu
./build/flash_attention
```

To profile with Nsight Systems:

```bash
nsys profile --trace=cuda --stats=true -o flash_profile .\build\flash_attention.exe
```

To change sequence length / heads / batch size, edit the constants at the top of `src/main.cu`.

---

## Files in Detail

### `src/flash_attention.cu`

Contains two kernels:

**`naive_attention_kernel`** — Standard 3-pass O(N²·D) attention. Used only for correctness verification. Three passes avoid storing N attention weights per thread: pass 1 finds the row-max, pass 2 computes the softmax denominator, pass 3 computes the V-weighted output.

**`flash_attention_kernel<Br, Bc, D>`** — The FlashAttention kernel. Templated on tile sizes so all inner loops are compile-time constants, letting the compiler fully unroll them and keep intermediate values in registers.

### `src/main.cu`

Allocates Q, K, V with reproducible random data (`srand(42)`), runs both kernels with CUDA event timing, copies results back and computes the max absolute error between them.

---

## Reference

> Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. (2022).
> **FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.**
> *NeurIPS 2022.* [arxiv.org/abs/2205.14135](https://arxiv.org/abs/2205.14135)
