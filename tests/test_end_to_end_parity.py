import torch
import torch.nn.functional as F

from tensor_compiler.flash_attn import flash_attention2
from tensor_compiler.fused_ops import (
    build_fused_residual_rmsnorm,
    build_fused_swiglu_epilogue,
)
from tensor_compiler.tiled_gemm import c_tiled_matmul


def test_end_to_end_compiled_transformer_block_matches_eager_pytorch():
    torch.manual_seed(178)
    bsz, seq_len, n_heads, head_dim = 2, 64, 4, 16
    dim = n_heads * head_dim
    ffn_dim = 128
    rows = bsz * seq_len

    x = torch.randn(bsz, seq_len, dim)
    zeros_res = torch.zeros(rows, dim)
    w_norm1 = torch.randn(dim)
    w_norm2 = torch.randn(dim)

    wq = torch.randn(dim, dim) * 0.1
    wk = torch.randn(dim, dim) * 0.1
    wv = torch.randn(dim, dim) * 0.1
    wo = torch.randn(dim, dim) * 0.1

    w_gate = torch.randn(dim, ffn_dim) * 0.1
    w_up = torch.randn(dim, ffn_dim) * 0.1
    w_down = torch.randn(ffn_dim, dim) * 0.1

    # --- 1. Reference Eager PyTorch Transformer Block ---
    h1_ref = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * w_norm1
    q_ref = (h1_ref @ wq).view(bsz, seq_len, n_heads, head_dim).transpose(1, 2)
    k_ref = (h1_ref @ wk).view(bsz, seq_len, n_heads, head_dim).transpose(1, 2)
    v_ref = (h1_ref @ wv).view(bsz, seq_len, n_heads, head_dim).transpose(1, 2)
    attn_ref = F.scaled_dot_product_attention(q_ref, k_ref, v_ref, is_causal=True)
    attn_out_ref = attn_ref.transpose(1, 2).contiguous().view(bsz, seq_len, dim) @ wo

    post_attn_ref = x + attn_out_ref
    h2_ref = (
        post_attn_ref
        * torch.rsqrt(post_attn_ref.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        * w_norm2
    )
    ffn_ref = (F.silu(h2_ref @ w_gate) * (h2_ref @ w_up)) @ w_down
    final_ref = post_attn_ref + ffn_ref

    # --- 2. Fully Compiled C-JIT + Tiled GEMM + FlashAttention-2 Block ---
    _, _, jit_rmsnorm = build_fused_residual_rmsnorm(rows=rows, cols=dim, eps=1e-5)
    _, _, jit_swiglu = build_fused_swiglu_epilogue(rows=rows, cols=ffn_dim)

    x_2d = x.view(rows, dim)
    h1_c = jit_rmsnorm(x_2d, zeros_res, w_norm1)

    q_c = c_tiled_matmul(h1_c, wq, tiles=(32, 32, 32)).view(bsz, seq_len, n_heads, head_dim).transpose(1, 2)
    k_c = c_tiled_matmul(h1_c, wk, tiles=(32, 32, 32)).view(bsz, seq_len, n_heads, head_dim).transpose(1, 2)
    v_c = c_tiled_matmul(h1_c, wv, tiles=(32, 32, 32)).view(bsz, seq_len, n_heads, head_dim).transpose(1, 2)

    attn_c = flash_attention2(q_c, k_c, v_c, causal=True, block_r=16, block_c=16)
    attn_flat = attn_c.transpose(1, 2).contiguous().view(rows, dim)
    attn_out_c = c_tiled_matmul(attn_flat, wo, tiles=(32, 32, 32))

    # Fused Residual Add + Pre-FFN RMSNorm in ONE single C99 pass!
    h2_c = jit_rmsnorm(x_2d, attn_out_c, w_norm2)

    gate_c = c_tiled_matmul(h2_c, w_gate, tiles=(32, 32, 32))
    up_c = c_tiled_matmul(h2_c, w_up, tiles=(32, 32, 32))
    swiglu_c = jit_swiglu(gate_c, up_c)
    ffn_c = c_tiled_matmul(swiglu_c, w_down, tiles=(32, 32, 32))

    final_compiled = (x_2d + attn_out_c + ffn_c).view(bsz, seq_len, dim)
    assert torch.allclose(final_compiled, final_ref, atol=1e-4)
