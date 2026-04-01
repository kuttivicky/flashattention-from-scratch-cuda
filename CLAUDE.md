# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A CUDA C++ implementation of FlashAttention (Dao et al., 2022), targeting NVIDIA GTX 1650 (Turing / sm_75, 4 GB VRAM). Built with raw `nvcc` — no CMake required.

## Build & Run

```bash
# Compile (from project root)
nvcc -std=c++17 -O3 -arch=sm_75 -I./include -o build/flash_attention src/flash_attention.cu src/main.cu

# Run
./build/flash_attention
```

Create the `build/` directory first if it doesn't exist: `mkdir -p build`

## Architecture

### Algorithm — FlashAttention forward pass
The kernel (`flash_attention_kernel` in `src/flash_attention.cu`) implements Algorithm 1 from the FlashAttention paper:

1. **Tile Q** into blocks of `Br` rows. Each thread block processes one Q tile for one (batch, head) pair.
2. **Stream K/V** tiles (`Bc` rows each) through shared memory one at a time.
3. **Online softmax recurrence** — maintain `(mi, li, oi)` per query row:
   - `mi` = running row-max (for numerical stability)
   - `li` = running Σ exp (softmax denominator)
   - `oi` = running unnormalised output
4. After all K/V tiles, write `oi / li` to HBM.

This avoids ever materialising the N×N attention matrix, reducing HBM memory traffic from O(N²) to O(N·D).

### Thread/memory layout
- **Grid**: `(ceil(N/Br), num_heads, batch_size)`
- **Block**: `Br = 32` threads — each thread owns one query row
- **Shared memory**: `Ks[Bc][D]` + `Vs[Bc][D]` = 16 KB per block (fits 4 blocks/SM on GTX 1650)
- **Registers per thread**: `qi[D]` + `oi[D]` + `sij[Bc]` + scalars ≈ 160–170 floats (compiler may spill some)

### Key constants (in `include/flash_attention.h`)
| Constant | Value | Meaning |
|---|---|---|
| `BLOCK_Br` | 32 | Queries per thread block |
| `BLOCK_Bc` | 32 | Keys/Values per shared-memory tile |
| `HEAD_DIM` | 64 | Attention head dimension |

### Files
- `include/flash_attention.h` — constants and host-function declarations
- `src/flash_attention.cu` — `naive_attention_kernel`, `flash_attention_kernel<Br,Bc,D>`, host wrappers
- `src/main.cu` — test harness: allocates Q/K/V, runs both kernels, measures timing, checks correctness

### Naive kernel
`naive_attention_kernel` runs 3 sequential passes over K/V per query (find max → sum exp → weighted V sum). Intended only for correctness verification; keep `N ≤ 2048` when using it.
