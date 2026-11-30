from tensor_compiler.roofline import (
    H100_BF16_SPEC,
    analyze_attention_roofline,
    analyze_rmsnorm_fusion_roofline,
)


def test_roofline_proves_fusion_boosts_intensity_and_flash_crosses_into_compute_bound():
    eager_rms, fused_rms = analyze_rmsnorm_fusion_roofline(hw=H100_BF16_SPEC)
    assert eager_rms.bottleneck == "memory-bound"
    assert fused_rms.bottleneck == "memory-bound"
    # Fusing cuts HBM traffic >3x, directly multiplying attainable TFLOP/s by >3x!
    assert fused_rms.arithmetic_intensity > eager_rms.arithmetic_intensity * 3.0
    assert fused_rms.attainable_tflops > eager_rms.attainable_tflops * 3.0

    eager_attn, flash_attn = analyze_attention_roofline(
        seq_len=8192, head_dim=128, causal=True, hw=H100_BF16_SPEC
    )
    # Standard Attention is choked by 4*T^2 HBM reads/writes (~62 FLOPs/B < 295 ridge point -> memory-bound!)
    assert eager_attn.bottleneck == "memory-bound"
    # FlashAttention-2 slashes HBM bytes by >8x, crossing the 295 FLOPs/B ridge into compute-bound!
    assert flash_attn.hbm_bytes < eager_attn.hbm_bytes / 8.0
    assert flash_attn.bottleneck == "compute-bound"
