# tensor-compiler

A `torch.compile` (`Inductor`) + OpenAI Triton / `FlashAttention-2`-style **SSA Graph IR Tensor Compiler, Native C JIT Operator Fusion Engine, and Block-Tiled Attention Kernel Engine** built from scratch in Python, PyTorch, and C99 (`clang -O3`).

## 15-Day Incremental Engineering Roadmap (Month 6, Days 166–180)

- [x] **Day 166:** Initialize `tensor_compiler` package, SSA `IRGraph` DAG, MIT license, and 15-day roadmap
- [ ] **Day 167:** Implement symbolic `SymTensor` operator-overloading tracer & eager IR interpreter (`tensor_compiler/tracer.py`)
- [ ] **Day 168:** Implement `DCE`, `CSE`, and algebraic simplification compiler passes (`tensor_compiler/passes.py`)
- [ ] **Day 169:** Implement producer-consumer operator fusion pass (`Pointwise + Reduction`) (`tensor_compiler/fusion.py`)
- [ ] **Day 170:** Implement C99 codegen & `clang -O3` shared-library JIT compiler (`tensor_compiler/codegen_c.py`)
- [ ] **Day 171:** Compile fused `Residual + RMSNorm` and `SwiGLU` native kernels with HBM traffic accounting
- [ ] **Day 172:** Implement single-pass streaming Online Softmax recurrence (`tensor_compiler/online_softmax.py`)
- [ ] **Day 173:** Implement `FlashAttention-2` block-tiled SRAM forward engine (`tensor_compiler/flash_attn.py`)
- [ ] **Day 174:** Implement `FlashAttention-2` recomputed tiled backward engine (`O(T)` memory)
- [ ] **Day 175:** Implement cache-blocked L1/SRAM tiled GEMM in native C (`tensor_compiler/tiled_gemm.py`)
- [ ] **Day 176:** Implement hardware Roofline arithmetic intensity & bandwidth profiler (`tensor_compiler/roofline.py`)
- [ ] **Day 177:** Implement Triton-style `(Br, Bc)` tile block-size autotuner (`tensor_compiler/autotuner.py`)
- [ ] **Day 178:** Add end-to-end compiler & `FlashAttention-2` parity suite against eager PyTorch
- [ ] **Day 179:** Build `tensor-compiler` CLI (`dump-ir`, `bench-fusion`, `bench-flash`, `autotune`)
- [ ] **Day 180:** Complete Graph IR, C JIT & `FlashAttention-2` architecture guide and 180-day capstone benchmarks
