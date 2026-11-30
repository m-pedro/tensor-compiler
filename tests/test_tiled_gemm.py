import torch
from tensor_compiler.tiled_gemm import benchmark_tiled_vs_naive_gemm, c_tiled_matmul


def test_c99_cache_blocked_tiled_gemm_matches_torch_matmul_and_beats_naive_ijk():
    torch.manual_seed(175)
    # Test odd non-multiple dimensions (M=97, K=113, N=79) to verify tile boundary edge handling!
    a = torch.randn(97, 113)
    b = torch.randn(113, 79)

    out_tiled = c_tiled_matmul(a, b, tiles=(32, 32, 32))
    out_ref = torch.matmul(a, b)
    assert torch.allclose(out_tiled, out_ref, atol=1e-4)

    bench = benchmark_tiled_vs_naive_gemm(size=384)
    assert bench["max_err"] < 1e-3
    # Cache-blocked SIMD ikj loop beats column-strided naive ijk substantially!
    assert bench["speedup"] > 1.5
