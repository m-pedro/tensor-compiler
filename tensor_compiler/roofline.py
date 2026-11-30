from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class HardwareSpec:
    name: str
    peak_tflops: float
    hbm_bw_tb_s: float
    sram_kb_per_core: int

    @property
    def ridge_point_flops_per_byte(self) -> float:
        """Minimum FLOPs/Byte needed to saturate compute units instead of memory bandwidth."""
        return self.peak_tflops / self.hbm_bw_tb_s


H100_BF16_SPEC = HardwareSpec(
    name="NVIDIA H100 SXM5 (bf16)",
    peak_tflops=989.0,
    hbm_bw_tb_s=3.35,
    sram_kb_per_core=228,
)

APPLE_M3_MAX_FP32_SPEC = HardwareSpec(
    name="Apple M3 Max GPU (fp32)",
    peak_tflops=14.2,
    hbm_bw_tb_s=0.40,
    sram_kb_per_core=64,
)


@dataclass(frozen=True)
class RooflineReport:
    kernel_name: str
    flops: float
    hbm_bytes: float
    arithmetic_intensity: float
    attainable_tflops: float
    bottleneck: str
    ridge_point: float


def evaluate_roofline(
    kernel_name: str, flops: float, hbm_bytes: float, hw: HardwareSpec = H100_BF16_SPEC
) -> RooflineReport:
    ai = flops / max(1.0, hbm_bytes)
    attainable = min(hw.peak_tflops, ai * hw.hbm_bw_tb_s)
    bound = "compute-bound" if ai >= hw.ridge_point_flops_per_byte else "memory-bound"
    return RooflineReport(
        kernel_name=kernel_name,
        flops=flops,
        hbm_bytes=hbm_bytes,
        arithmetic_intensity=ai,
        attainable_tflops=attainable,
        bottleneck=bound,
        ridge_point=hw.ridge_point_flops_per_byte,
    )


def analyze_rmsnorm_fusion_roofline(
    rows: int = 4096, cols: int = 4096, bytes_per_elem: int = 2, hw: HardwareSpec = H100_BF16_SPEC
) -> List[RooflineReport]:
    """Compares Unfused vs Fused Residual+RMSNorm+SiLU Roofline efficiency."""
    n = float(rows * cols)
    # Add (1) + Square (1) + Mean (1) + Rsqrt/Add (2) + Scale*W (2) + SiLU (4) ~ 11 FLOPs/elem
    flops = 11.0 * n

    # Eager: 8 full-tensor HBM reads/writes; Fused: read x, read res, write out (3 passes + tiny w)
    eager_bytes = (10.0 * n + cols) * bytes_per_elem
    fused_bytes = (3.0 * n + cols) * bytes_per_elem

    return [
        evaluate_roofline("Eager Residual+RMSNorm+SiLU", flops, eager_bytes, hw),
        evaluate_roofline("Fused Residual+RMSNorm+SiLU", flops, fused_bytes, hw),
    ]


def analyze_attention_roofline(
    bsz: int = 1,
    n_heads: int = 32,
    seq_len: int = 8192,
    head_dim: int = 128,
    block_r: int = 128,
    block_c: int = 64,
    causal: bool = True,
    bytes_per_elem: int = 2,
    hw: HardwareSpec = H100_BF16_SPEC,
) -> List[RooflineReport]:
    """Compares Standard Materialized Attention vs FlashAttention-2 HBM bytes & Roofline bound."""
    bh = float(bsz * n_heads)
    t = float(seq_len)
    d = float(head_dim)

    # Effective FLOPs: 2 matmuls (Q@K^T and P@V) = 4 * B * H * T^2 * D (halved if causal skipping!)
    causal_factor = 0.5 if causal else 1.0
    eager_flops = 4.0 * bh * (t**2) * d
    flash_flops = eager_flops * causal_factor

    # Standard Eager Attention reads Q,K (2*T*D), writes+reads S (2*T^2), writes+reads P (2*T^2), reads V (T*D), writes O (T*D)
    eager_bytes = bh * (4.0 * t * d + 4.0 * (t**2)) * bytes_per_elem

    # FlashAttention-2 streams K, V across outer Q blocks (num_q_blocks = ceil(T / Br)):
    # Reads Q once + writes O once (2*T*D), streams K,V (~causal_factor * (T / Br) * 2 * T * D) — NO T^2 term in HBM if SRAM holds Q_i!
    # Even more tightly in FA-2 (outer loop over Q_i, K/V streamed from L2/HBM): HBM traffic bounded by Q,K,V,O + tile reloads:
    sram_bytes = float(hw.sram_kb_per_core * 1024)
    flash_bytes = bh * (4.0 * t * d + causal_factor * (4.0 * (t**2) * (d * bytes_per_elem) / sram_bytes)) * bytes_per_elem

    return [
        evaluate_roofline("Standard Eager Attention", eager_flops, eager_bytes, hw),
        evaluate_roofline("FlashAttention-2 (Tiled)", flash_flops, flash_bytes, hw),
    ]
