import torch
from tensor_compiler.autotuner import FlashAutotuner, required_sram_bytes
from tensor_compiler.flash_attn import flash_attention2_forward


def test_triton_style_autotuner_enforces_sram_budget_caches_winner_and_preserves_accuracy():
    # Verify SRAM working-set pruning: at D=64 fp32, (128, 128) needs (16384 + 16384 + 16384 + 256)*4 = 197,632 B (> 96 KB!)
    assert required_sram_bytes(128, 128, head_dim=64, elem_bytes=4) > 96 * 1024

    tuner = FlashAutotuner(
        sram_limit_kb=96,
        candidates=[(16, 16), (32, 32), (64, 64), (128, 128)],
        warmup_runs=1,
        timed_runs=2,
    )
    valid = tuner.valid_candidates(head_dim=64, elem_bytes=4)
    valid_pairs = [(br, bc) for br, bc, _ in valid]
    assert (128, 128) not in valid_pairs
    assert (64, 64) in valid_pairs

    torch.manual_seed(177)
    q = torch.randn(1, 2, 128, 64)
    k = torch.randn(1, 2, 128, 64)
    v = torch.randn(1, 2, 128, 64)

    res1 = tuner.tune(q, k, v, causal=True)
    res2 = tuner.tune(q, k, v, causal=True)
    assert res1 is res2  # Cached hit!
    assert res1.speedup_vs_worst >= 1.0

    # Winner produces bit-close output to (16, 16) baseline
    out_best, _, _ = flash_attention2_forward(
        q, k, v, causal=True, block_r=res1.best_block_r, block_c=res1.best_block_c
    )
    out_small, _, _ = flash_attention2_forward(q, k, v, causal=True, block_r=16, block_c=16)
    assert torch.allclose(out_best, out_small, atol=1e-5)
