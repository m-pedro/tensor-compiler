from dataclasses import dataclass
import math
from typing import Optional, Tuple
import torch


@dataclass(frozen=True)
class FlashForwardStats:
    seq_len: int
    block_r: int
    block_c: int
    max_score_tile_elems: int
    tiles_evaluated: int
    causal_tiles_skipped: int


def flash_attention2_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = True,
    block_r: int = 64,
    block_c: int = 64,
    scale: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, FlashForwardStats]:
    """Executes FlashAttention-2 block-tiled forward pass over `(B, H, T, D)` tensors.

    Returns `(O, L, stats)` where `L` has shape `(B, H, T)` storing `m_i + log(l_i)` in O(T) space.
    Never materializes an `(B, H, T, T)` score or probability matrix!
    """
    if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError("q, k, v must all be 4D tensors of identical shape (B, H, T, D)")

    bsz, n_heads, seq_len, head_dim = q.shape
    sm_scale = scale if scale is not None else (1.0 / math.sqrt(head_dim))

    out = torch.empty_like(q)
    lse = torch.empty((bsz, n_heads, seq_len), dtype=q.dtype, device=q.device)

    max_tile_elems = 0
    tiles_evaluated = 0
    causal_skipped = 0

    for r_start in range(0, seq_len, block_r):
        r_end = min(r_start + block_r, seq_len)
        br = r_end - r_start
        q_i = q[:, :, r_start:r_end, :]  # Loaded once into on-chip SRAM: (B, H, br, D)

        m_i = torch.full((bsz, n_heads, br, 1), float("-inf"), dtype=q.dtype, device=q.device)
        l_i = torch.zeros((bsz, n_heads, br, 1), dtype=q.dtype, device=q.device)
        o_i = torch.zeros((bsz, n_heads, br, head_dim), dtype=q.dtype, device=q.device)

        row_idx = torch.arange(r_start, r_end, device=q.device).unsqueeze(1)  # (br, 1)

        for c_start in range(0, seq_len, block_c):
            # Causal block short-circuit: entire key tile lies strictly in the future!
            if causal and c_start >= r_end:
                causal_skipped += 1
                continue

            c_end = min(c_start + block_c, seq_len)
            bc = c_end - c_start
            tiles_evaluated += 1
            max_tile_elems = max(max_tile_elems, br * bc)

            k_j = k[:, :, c_start:c_end, :]  # (B, H, bc, D)
            v_j = v[:, :, c_start:c_end, :]  # (B, H, bc, D)

            # On-chip SRAM tile score: (B, H, br, bc) — O(Br * Bc), NEVER O(T^2)!
            s_ij = torch.matmul(q_i, k_j.transpose(-2, -1)) * sm_scale

            if causal and (c_end - 1 > r_start):
                col_idx = torch.arange(c_start, c_end, device=q.device).unsqueeze(0)  # (1, bc)
                s_ij = s_ij.masked_fill(col_idx > row_idx, float("-inf"))

            m_ij = s_ij.max(dim=-1, keepdim=True).values
            m_new = torch.maximum(m_i, m_ij)

            alpha = torch.where(
                torch.isinf(m_i) & (m_i < 0),
                torch.zeros_like(m_i),
                torch.exp(m_i - m_new),
            )
            p_tilde = torch.where(
                torch.isinf(m_new) & (m_new < 0),
                torch.zeros_like(s_ij),
                torch.exp(s_ij - m_new),
            )

            l_i = alpha * l_i + p_tilde.sum(dim=-1, keepdim=True)
            # FlashAttention-2 key optimization: keep `o_i` unnormalized inside inner loop!
            o_i = alpha * o_i + torch.matmul(p_tilde, v_j)
            m_i = m_new

        # Single epilogue normalization before writing `O_i` and `L_i` back to HBM
        out[:, :, r_start:r_end, :] = o_i / l_i
        lse[:, :, r_start:r_end] = (m_i + torch.log(l_i)).squeeze(-1)

    stats = FlashForwardStats(
        seq_len=seq_len,
        block_r=block_r,
        block_c=block_c,
        max_score_tile_elems=max_tile_elems,
        tiles_evaluated=tiles_evaluated,
        causal_tiles_skipped=causal_skipped,
    )
    return out, lse, stats
