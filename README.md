# tensor-compiler

A `torch.compile` (`TorchInductor`) + OpenAI Triton / `FlashAttention-2`-style **SSA Graph IR Tensor Compiler, Native C99 JIT Operator Fusion Engine, and Block-Tiled Attention Kernel Engine** built from scratch in Python, PyTorch, and C99 (`clang -O3`).

---

## Repository Structure

```text
tensor-compiler/
├── LICENSE                         # MIT License
├── README.md                       # Graph IR, C99 JIT & FlashAttention-2 architecture
├── pyproject.toml                  # Package metadata & pytest configuration
├── tensor_compiler/
│   ├── __init__.py                 # Public compiler, kernel & profiler exports
│   ├── ir.py                       # Static Single Assignment (SSA) IRGraph & TensorMeta
│   ├── tracer.py                   # SymTensor proxy tracer & eager HBM interpreter
│   ├── passes.py                   # Algebraic folding, CSE, and Dead Code Elimination
│   ├── fusion.py                   # Producer-consumer Pointwise + Reduction fusion pass
│   ├── codegen_c.py                # Zero-allocation C99 codegen & clang -O3 ctypes JIT
│   ├── fused_ops.py                # Fused Residual+RMSNorm & SwiGLU native kernels
│   ├── online_softmax.py           # Single-pass streaming Online Softmax recurrence
│   ├── flash_attn.py               # FlashAttention-2 tiled SRAM forward & recomputed bwd
│   ├── tiled_gemm.py               # Cache-blocked L1 (BM, BN, BK) C99 SIMD GEMM
│   ├── roofline.py                 # Hardware Roofline FLOP/Byte & ridge-point profiler
│   ├── autotuner.py                # Triton-style SRAM-constrained (Br, Bc) autotuner
│   └── cli.py                      # CLI (dump-ir, bench-fusion, bench-flash, autotune)
└── tests/
    ├── test_ir.py                  # SSA DAG strides, consumer counts & topological sort
    ├── test_tracer.py              # Symbolic broadcast shape inference & eager parity
    ├── test_passes.py              # Constant folding, commutative CSE & DCE verification
    ├── test_fusion.py              # 8-op RMSNorm+SiLU fusion & >3x HBM byte reduction
    ├── test_codegen_c.py           # clang -O3 shared-library compilation & ctypes parity
    ├── test_fused_ops.py           # Fused Residual+RMSNorm & SwiGLU accuracy & HBM cuts
    ├── test_online_softmax.py      # +1000 logit overflow immunity & 1-pass V streaming
    ├── test_flash_fwd.py           # Causal block skipping, O(Br*Bc) tile cap & SDPA parity
    ├── test_flash_bwd.py           # O(T) saved-tensor hook proof & exact dQ/dK/dV parity
    ├── test_tiled_gemm.py          # Odd-shape boundary handling & ikj tiled C99 speedup
    ├── test_roofline.py            # Memory-bound to compute-bound H100 Roofline proof
    ├── test_autotuner.py           # SRAM working-set pruning & median latency caching
    └── test_end_to_end_parity.py   # Full compiled C-JIT + FlashAttention-2 Transformer
```

---

## Compiler & `FlashAttention-2` Hardware Architecture

```text
  ┌───────────────────────────────────────────────────────────────────┐
  │ 1. Graph IR Compiler & Native C99 JIT Pipeline                    │
  │   Python Math ─► SymTensor Tracer ─► SSA IRGraph                  │
  │      ─► Simplify / CSE / DCE ─► Fusion Pass ─► clang -O3 .so JIT  │
  └─────────────────────────────────┬─────────────────────────────────┘
                                    │
                                    ▼
  ┌───────────────────────────────────────────────────────────────────┐
  │ 2. FlashAttention-2 Block-Tiled SRAM Execution (Zero O(T^2) HBM)  │
  │                                                                   │
  │   Slow Off-Chip HBM               Fast On-Chip SRAM (Br x Bc)     │
  │   ┌───────────────┐   Load Tile   ┌───────────────────────────┐   │
  │   │ Q, K, V: O(T) │ ────────────► │ S_ij = Q_i @ K_j^T / √d   │   │
  │   │               │               │ Online Rescale: exp(m-m') │   │
  │   │ O, lse : O(T) │ ◄──────────── │ O_i = α*O_i + P_ij @ V_j  │   │
  │   └───────────────┘   Write Once  └───────────────────────────┘   │
  └───────────────────────────────────────────────────────────────────┘
```

---

## Off-Chip HBM Traffic & Roofline Complexity

| Kernel / Execution Mode | Off-Chip HBM Read/Write Volume | Peak Intermediate Memory | Hardware Regime (`H100 bf16`, Ridge `295 FLOPs/B`) |
| :--- | :--- | :--- | :--- |
| **Eager `Residual + RMSNorm`** | `9 * N` elements (`7` separate launches) | `O(N)` temporary buffers | **Memory-Bound** (`~5.5 FLOPs/B`) |
| **Fused `clang -O3` C99 Kernel** | `3 * N` elements (`1` launch, **3.0x+ cut**) | **`0` HBM temporaries** (registers) | **3.3x Higher Attainable TFLOP/s** |
| **Standard Eager Attention** | `O(B * H * (T*D + T^2))` (`8.59 GB` at `T=8K`) | **`O(B * H * T^2)`** (`S` and `P`) | **Memory-Bound** (`62.0 FLOPs/B`, `207.8 TFLOP/s`) |
| **`FlashAttention-2` (Tiled)** | `O(B * H * T^2 * D / M_SRAM)` (**`0.56 GB`**, **15x cut**) | **`O(B * H * T)`** (`1D lse` only) | **Compute-Bound** (`475.1 FLOPs/B`, **`989.0 TFLOP/s`**) |
| **L1-Tiled C99 `ikj` GEMM** | `O(M*N + K*(M*N / B_tile))` | `3 * B^2` inside L1 Data Cache | **Contiguous SIMD Vectorized** |

---

## Quickstart

### 1. Run All 13 Compiler, Native C99 JIT & `FlashAttention-2` Test Suites

```bash
source .venv/bin/activate
pytest -v
```

### 2. Inspect IR Lowering, C99 Codegen, Roofline Profiles & Tile Autotuning

```bash
python3 -m tensor_compiler.cli dump-ir
python3 -m tensor_compiler.cli bench-fusion
python3 -m tensor_compiler.cli bench-flash
python3 -m tensor_compiler.cli autotune
```

---

## 15-Day Incremental Engineering Roadmap (Month 6, Days 166–180)

- [x] **Day 166:** Initialize `tensor_compiler` package, SSA `IRGraph` DAG, MIT license, and 15-day roadmap
- [x] **Day 167:** Implement symbolic `SymTensor` operator-overloading tracer & eager IR interpreter (`tensor_compiler/tracer.py`)
- [x] **Day 168:** Implement `DCE`, `CSE`, and algebraic simplification compiler passes (`tensor_compiler/passes.py`)
- [x] **Day 169:** Implement producer-consumer operator fusion pass (`Pointwise + Reduction`) (`tensor_compiler/fusion.py`)
- [x] **Day 170:** Implement C99 codegen & `clang -O3` shared-library JIT compiler (`tensor_compiler/codegen_c.py`)
- [x] **Day 171:** Compile fused `Residual + RMSNorm` and `SwiGLU` native kernels with HBM traffic accounting
- [x] **Day 172:** Implement single-pass streaming Online Softmax recurrence (`tensor_compiler/online_softmax.py`)
- [x] **Day 173:** Implement `FlashAttention-2` block-tiled SRAM forward engine (`tensor_compiler/flash_attn.py`)
- [x] **Day 174:** Implement `FlashAttention-2` recomputed tiled backward engine (`O(T)` memory)
- [x] **Day 175:** Implement cache-blocked L1/SRAM tiled GEMM in native C (`tensor_compiler/tiled_gemm.py`)
- [x] **Day 176:** Implement hardware Roofline arithmetic intensity & bandwidth profiler (`tensor_compiler/roofline.py`)
- [x] **Day 177:** Implement Triton-style `(Br, Bc)` tile block-size autotuner (`tensor_compiler/autotuner.py`)
- [x] **Day 178:** Add end-to-end compiler & `FlashAttention-2` parity suite against eager PyTorch
- [x] **Day 179:** Build `tensor-compiler` CLI (`dump-ir`, `bench-fusion`, `bench-flash`, `autotune`)
- [x] **Day 180:** Complete Graph IR, C JIT & `FlashAttention-2` architecture guide and 180-day capstone benchmarks
