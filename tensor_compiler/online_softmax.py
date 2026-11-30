from typing import Tuple
import torch


def online_logsumexp_and_stats(
    x: torch.Tensor, block_size: int = 64
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass tiled Online Softmax statistics `(m, l, logsumexp)` along the last dimension.

    Processes `x` (..., T) in tiles of width `block_size`, maintaining only running row-max `m`
    and rescaled denominator `l` without scanning the full row up front.
    """
    if block_size <= 0:
        raise ValueError("block_size must be >= 1")
    seq_len = x.shape[-1]
    prefix_shape = x.shape[:-1] + (1,)

    m = torch.full(prefix_shape, float("-inf"), dtype=x.dtype, device=x.device)
    l = torch.zeros(prefix_shape, dtype=x.dtype, device=x.device)

    for start in range(0, seq_len, block_size):
        tile = x[..., start : start + block_size]
        m_tile = tile.max(dim=-1, keepdim=True).values
        m_new = torch.maximum(m, m_tile)

        # Rescale previous sum `l` by exp(m_old - m_new) (guarding -inf - (-inf) -> 0)
        alpha = torch.where(
            torch.isinf(m) & (m < 0),
            torch.zeros_like(m),
            torch.exp(m - m_new),
        )
        p_tile = torch.exp(tile - m_new)
        l = l * alpha + p_tile.sum(dim=-1, keepdim=True)
        m = m_new

    lse = m + torch.log(l)
    return m, l, lse


def online_softmax(x: torch.Tensor, block_size: int = 64) -> torch.Tensor:
    """Computes exact Softmax using tiled `(m, l)` statistics without catastrophic cancellation."""
    m, l, _ = online_logsumexp_and_stats(x, block_size=block_size)
    return torch.exp(x - m) / l


def online_weighted_value_stream(
    scores: torch.Tensor, values: torch.Tensor, block_size: int = 64
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Streams tiles of `(scores_tile, values_tile)` in a SINGLE pass to compute `Softmax(scores) @ values`."""
    seq_len = scores.shape[-1]
    d_head = values.shape[-1]
    prefix = scores.shape[:-1]

    m = torch.full(prefix + (1,), float("-inf"), dtype=scores.dtype, device=scores.device)
    l = torch.zeros(prefix + (1,), dtype=scores.dtype, device=scores.device)
    o_acc = torch.zeros(prefix + (d_head,), dtype=values.dtype, device=values.device)

    for start in range(0, seq_len, block_size):
        end = min(start + block_size, seq_len)
        s_tile = scores[..., start:end]
        v_tile = values[..., start:end, :]

        m_tile = s_tile.max(dim=-1, keepdim=True).values
        m_new = torch.maximum(m, m_tile)

        alpha = torch.where(
            torch.isinf(m) & (m < 0),
            torch.zeros_like(m),
            torch.exp(m - m_new),
        )
        p_tile = torch.exp(s_tile - m_new)

        l = l * alpha + p_tile.sum(dim=-1, keepdim=True)
        o_acc = o_acc * alpha + torch.matmul(p_tile, v_tile)
        m = m_new

    lse = (m + torch.log(l)).squeeze(-1)
    return o_acc / l, lse
