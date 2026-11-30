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


def flash_attention2_backward(
    do: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    o: torch.Tensor,
    lse: torch.Tensor,
    causal: bool = True,
    block_r: int = 64,
    block_c: int = 64,
    scale: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Executes FlashAttention-2 Algorithm 2 tiled backward pass in O(T) HBM memory.

    Recomputes `P_ij = exp(S_ij - L_i)` on-chip per `(Br x Bc)` tile without ever storing `P`.
    """
    bsz, n_heads, seq_len, head_dim = q.shape
    sm_scale = scale if scale is not None else (1.0 / math.sqrt(head_dim))

    dq = torch.zeros_like(q)
    dk = torch.zeros_like(k)
    dv = torch.zeros_like(v)

    # Precompute D = rowsum(dO * O) of shape (B, H, T, 1) — exact Softmax Jacobian contraction!
    delta = (do * o).sum(dim=-1, keepdim=True)
    lse_unsq = lse.unsqueeze(-1)  # (B, H, T, 1)

    # Outer loop over Key/Value blocks `j` so `dK_j` and `dV_j` stay in SRAM registers!
    for c_start in range(0, seq_len, block_c):
        c_end = min(c_start + block_c, seq_len)
        k_j = k[:, :, c_start:c_end, :]
        v_j = v[:, :, c_start:c_end, :]

        dk_j = torch.zeros_like(k_j)
        dv_j = torch.zeros_like(v_j)
        col_idx = torch.arange(c_start, c_end, device=q.device).unsqueeze(0)

        # For causal attention, rows `r_end <= c_start` are purely masked zeros -> start at `c_start` block!
        r_begin = (c_start // block_r) * block_r if causal else 0
        for r_start in range(r_begin, seq_len, block_r):
            r_end = min(r_start + block_r, seq_len)
            if causal and c_start >= r_end:
                continue

            q_i = q[:, :, r_start:r_end, :]
            do_i = do[:, :, r_start:r_end, :]
            l_i = lse_unsq[:, :, r_start:r_end, :]
            d_i = delta[:, :, r_start:r_end, :]

            # 1. Recompute S_ij and exact P_ij = exp(S_ij - L_i) inside SRAM tile!
            s_ij = torch.matmul(q_i, k_j.transpose(-2, -1)) * sm_scale
            if causal and (c_end - 1 > r_start):
                row_idx = torch.arange(r_start, r_end, device=q.device).unsqueeze(1)
                s_ij = s_ij.masked_fill(col_idx > row_idx, float("-inf"))

            p_ij = torch.exp(s_ij - l_i)

            # 2. Accumulate dV_j += P_ij^T @ dO_i
            dv_j = dv_j + torch.matmul(p_ij.transpose(-2, -1), do_i)

            # 3. Softmax backward: dP_ij = dO_i @ V_j^T;  dS_ij = P_ij * (dP_ij - D_i)
            dp_ij = torch.matmul(do_i, v_j.transpose(-2, -1))
            ds_ij = p_ij * (dp_ij - d_i)

            # 4. Accumulate dQ_i and SRAM-resident dK_j
            dq[:, :, r_start:r_end, :] += torch.matmul(ds_ij, k_j) * sm_scale
            dk_j = dk_j + torch.matmul(ds_ij.transpose(-2, -1), q_i) * sm_scale

        dk[:, :, c_start:c_end, :] = dk_j
        dv[:, :, c_start:c_end, :] = dv_j

    return dq, dk, dv


class _FlashAttention2AutogradFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool, br: int, bc: int):
        o, lse, _ = flash_attention2_forward(q, k, v, causal=causal, block_r=br, block_c=bc)
        # Save ONLY Q, K, V, O, and O(T) vector `lse` — zero O(T^2) attention matrix saved!
        ctx.save_for_backward(q, k, v, o, lse)
        ctx.causal = causal
        ctx.br = br
        ctx.bc = bc
        return o

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        q, k, v, o, lse = ctx.saved_tensors
        dq, dk, dv = flash_attention2_backward(
            grad_out, q, k, v, o, lse, causal=ctx.causal, block_r=ctx.br, block_c=ctx.bc
        )
        return dq, dk, dv, None, None, None


def flash_attention2(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool = True,
    block_r: int = 64,
    block_c: int = 64,
) -> torch.Tensor:
    """Drop-in differentiable FlashAttention-2 operator with O(T) forward+backward memory."""
    return _FlashAttention2AutogradFn.apply(q, k, v, causal, block_r, block_c)
