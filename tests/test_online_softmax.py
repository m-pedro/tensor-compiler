import torch
import torch.nn.functional as F
from tensor_compiler.online_softmax import (
    online_logsumexp_and_stats,
    online_softmax,
    online_weighted_value_stream,
)


def test_online_softmax_overflow_safety_and_single_pass_value_streaming():
    torch.manual_seed(172)
    # Include huge positive logits (+1000.0) that would instantly NaN naive exp(x) / sum(exp(x))!
    x = torch.randn(6, 257) * 5.0 + 1000.0

    for blk in (1, 16, 64, 128):
        out = online_softmax(x, block_size=blk)
        _, _, lse = online_logsumexp_and_stats(x, block_size=blk)
        assert not torch.isnan(out).any()
        assert torch.allclose(out, F.softmax(x, dim=-1), atol=1e-6)
        assert torch.allclose(lse.squeeze(-1), torch.logsumexp(x, dim=-1), atol=2e-4)

    # Verify single-pass `Softmax(S) @ V` streaming matches materialized attention
    scores = torch.randn(2, 4, 130, 130)
    values = torch.randn(2, 4, 130, 32)
    out_stream, lse_stream = online_weighted_value_stream(scores, values, block_size=32)
    out_ref = torch.matmul(F.softmax(scores, dim=-1), values)
    assert torch.allclose(out_stream, out_ref, atol=1e-5)
    assert torch.allclose(lse_stream, torch.logsumexp(scores, dim=-1), atol=1e-5)
