import sys
import torch

from tensor_compiler.autotuner import FlashAutotuner
from tensor_compiler.codegen_c import jit_compile_fused_graph
from tensor_compiler.flash_attn import flash_attention2_forward
from tensor_compiler.fused_ops import profile_fused_residual_rmsnorm, profile_fused_swiglu
from tensor_compiler.fusion import fuse_operators
from tensor_compiler.passes import optimize_graph
from tensor_compiler.roofline import H100_BF16_SPEC, analyze_attention_roofline
from tensor_compiler.tiled_gemm import benchmark_tiled_vs_naive_gemm
from tensor_compiler.tracer import SymTensor, trace_function


def cmd_dump_ir() -> None:
    def block(x: SymTensor, res: SymTensor, w: SymTensor) -> SymTensor:
        dead = (x * 2.0).exp()
        _ = dead
        h = (x + 0.0) + res
        ms = (h * h).mean_last(keepdim=True)
        return (h * (ms + 1e-5).rsqrt() * w).silu()

    raw = trace_function(block, [("x", (64, 128)), ("res", (64, 128)), ("w", (128,))])
    opt = optimize_graph(raw)
    fused = fuse_operators(opt)
    runner = jit_compile_fused_graph(fused)

    print("=== 1. Raw Traced SSA IR (Includes Dead Code & +0 Identity) ===")
    print(raw.format_ir())
    print("\n=== 2. After Algebraic Simplify + CSE + DCE ===")
    print(opt.format_ir())
    print("\n=== 3. After Producer-Consumer Operator Fusion ===")
    print(fused.format_ir())
    print("\n=== 4. Generated Zero-Allocation C99 Kernel (Compiled via `cc -O3`) ===")
    print(runner.kernel.c_source)


def cmd_bench_fusion() -> None:
    r1 = profile_fused_residual_rmsnorm(rows=512, cols=1024)
    r2 = profile_fused_swiglu(rows=512, cols=2048)
    gemm = benchmark_tiled_vs_naive_gemm(size=384)

    print("=== tensor-compiler Operator Fusion & Cache-Blocked C99 GEMM Benchmark ===")
    print(
        f"{'Kernel':<24} | {'Launches':<10} | {'Eager HBM':>10} | {'Fused HBM':>10} | {'HBM Cut':>8} | {'Max Err':>9}"
    )
    print("-" * 86)
    for r in (r1, r2):
        print(
            f"{r.op_name:<24} | {r.unfused_kernel_launches} -> {r.fused_kernel_launches:<5} | "
            f"{r.eager_hbm_bytes / (1024**2):>8.2f}MB | {r.fused_hbm_bytes / (1024**2):>8.2f}MB | "
            f"{r.hbm_reduction_ratio:>7.2f}x | {r.max_abs_err:>9.2e}"
        )
    print(
        f"\n[L1-Tiled C99 GEMM ({gemm['size']}x{gemm['size']})] "
        f"Naive ijk: {gemm['naive_ms']:.2f} ms -> Tiled ikj (64x64x64): {gemm['tiled_ms']:.2f} ms "
        f"({gemm['speedup']:.2f}x speedup, {gemm['tiled_gflops']:.2f} GFLOP/s, max_err={gemm['max_err']:.2e})"
    )


def cmd_bench_flash() -> None:
    torch.manual_seed(2026)
    q = torch.randn(2, 4, 512, 64)
    k = torch.randn(2, 4, 512, 64)
    v = torch.randn(2, 4, 512, 64)
    _, _, stats = flash_attention2_forward(q, k, v, causal=True, block_r=64, block_c=64)

    full_matrix_elems = 512 * 512
    tile_cut = full_matrix_elems / float(stats.max_score_tile_elems)

    print("=== FlashAttention-2 Block-Tiled SRAM Execution & H100 Roofline Analysis ===")
    print(
        f"  Live Run (B=2, H=4, T=512, D=64, Br=64, Bc=64, Causal=True):\n"
        f"    • Peak Score Tile Buffer : {stats.max_score_tile_elems:,} elems vs {full_matrix_elems:,} eager ({tile_cut:.1f}x smaller!)\n"
        f"    • Causal Tiles Evaluated : {stats.tiles_evaluated} evaluated, {stats.causal_tiles_skipped} future tiles skipped\n"
    )

    reports = analyze_attention_roofline(seq_len=8192, head_dim=128, causal=True, hw=H100_BF16_SPEC)
    print(
        f"  Analytical Profile (B=1, H=32, T=8192, D=128 on {H100_BF16_SPEC.name}, Ridge={H100_BF16_SPEC.ridge_point_flops_per_byte:.1f} FLOPs/B):"
    )
    for rep in reports:
        print(
            f"    • {rep.kernel_name:<28} | HBM: {rep.hbm_bytes / (1024**3):>6.2f} GB | "
            f"Intensity: {rep.arithmetic_intensity:>6.1f} FLOPs/B | "
            f"Attainable: {rep.attainable_tflops:>6.1f} TFLOP/s ({rep.bottleneck})"
        )


def cmd_autotune() -> None:
    torch.manual_seed(179)
    q = torch.randn(1, 4, 256, 64)
    k = torch.randn(1, 4, 256, 64)
    v = torch.randn(1, 4, 256, 64)

    tuner = FlashAutotuner(sram_limit_kb=96, warmup_runs=1, timed_runs=3)
    res = tuner.tune(q, k, v, causal=True)

    print("=== Triton-Style FlashAttention-2 Tile Block-Size Autotuner (SRAM Cap = 96 KB) ===")
    for tr in res.trials:
        tag = " <-- WINNER" if (tr.block_r, tr.block_c) == (res.best_block_r, res.best_block_c) else ""
        print(
            f"  Tile (Br={tr.block_r:>3}, Bc={tr.block_c:>3}) | "
            f"SRAM Working Set: {tr.sram_bytes_required / 1024:>5.1f} KB | "
            f"Median Latency: {tr.median_ms:>6.2f} ms{tag}"
        )
    print(
        f"\nSelected Optimal Tile: (Br={res.best_block_r}, Bc={res.best_block_c}) "
        f"-> {res.speedup_vs_worst:.2f}x faster than worst valid tile!"
    )


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "help"
    if cmd == "dump-ir":
        cmd_dump_ir()
    elif cmd == "bench-fusion":
        cmd_bench_fusion()
    elif cmd == "bench-flash":
        cmd_bench_flash()
    elif cmd == "autotune":
        cmd_autotune()
    else:
        print("Usage: python3 -m tensor_compiler.cli <dump-ir | bench-fusion | bench-flash | autotune>")


if __name__ == "__main__":
    main()
