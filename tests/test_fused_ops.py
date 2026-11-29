from tensor_compiler.fused_ops import profile_fused_residual_rmsnorm, profile_fused_swiglu


def test_fused_rmsnorm_and_swiglu_native_kernels_slash_hbm_traffic_with_exact_parity():
    rms_rep = profile_fused_residual_rmsnorm(rows=128, cols=256)
    assert rms_rep.unfused_kernel_launches == 7
    assert rms_rep.fused_kernel_launches == 1
    assert rms_rep.hbm_reduction_ratio > 3.0
    assert rms_rep.max_abs_err < 1e-5

    swiglu_rep = profile_fused_swiglu(rows=128, cols=512)
    assert swiglu_rep.unfused_kernel_launches == 2
    assert swiglu_rep.fused_kernel_launches == 1
    # Unfused: SiLU reads gate (1) + writes tmp (1), Mul reads tmp (1) + up (1) + writes out (1) = 5 passes
    # Fused: reads gate (1) + up (1) + writes out (1) = 3 passes -> exact 5/3 = 1.6667x HBM cut!
    assert abs(swiglu_rep.hbm_reduction_ratio - (5.0 / 3.0)) < 1e-4
    assert swiglu_rep.max_abs_err < 1e-5
