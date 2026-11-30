import torch
import torch.nn.functional as F
from tensor_compiler.flash_attn import flash_attention2_forward


def test_flash_attention2_forward_matches_sdpa_with_subquadratic_tile_footprint():
    torch.manual_seed(173)
    b, h, t, d = 2, 4, 256, 32
    q = torch.randn(b, h, t, d)
    k = torch.randn(b, h, t, d)
    v = torch.randn(b, h, t, d)

    # 1. Causal FlashAttention-2 vs PyTorch scaled_dot_product_attention
    out_causal, lse_c, stats_c = flash_attention2_forward(
        q, k, v, causal=True, block_r=32, block_c=32
    )
    ref_causal = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.allclose(out_causal, ref_causal, atol=1e-5)

    # Prove O(Br * Bc) = 1,024 elements vs O(T^2) = 65,536 elements (64x smaller score buffer!)
    assert stats_c.max_score_tile_elems == 32 * 32
    assert stats_c.max_score_tile_elems == (t * t) // 64
    assert stats_c.causal_tiles_skipped == 28  # Strictly upper-triangular 8x8 tile grid: 8*7/2 = 28!
    assert lse_c.shape == (b, h, t)

    # 2. Non-causal FlashAttention-2 with non-divisible sequence length (T = 133)
    q2 = torch.randn(1, 2, 133, 16)
    k2 = torch.randn(1, 2, 133, 16)
    v2 = torch.randn(1, 2, 133, 16)
    out_full, _, stats_nc = flash_attention2_forward(
        q2, k2, v2, causal=False, block_r=32, block_c=64
    )
    ref_full = F.scaled_dot_product_attention(q2, k2, v2, is_causal=False)
    assert torch.allclose(out_full, ref_full, atol=1e-5)
    assert stats_nc.causal_tiles_skipped == 0
