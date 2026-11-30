from dataclasses import dataclass
import statistics
import time
from typing import Dict, List, Optional, Sequence, Tuple
import torch

from tensor_compiler.flash_attn import flash_attention2_forward


@dataclass(frozen=True)
class TileConfigTrial:
    block_r: int
    block_c: int
    sram_bytes_required: int
    median_ms: float


@dataclass(frozen=True)
class AutotuneResult:
    best_block_r: int
    best_block_c: int
    best_ms: float
    speedup_vs_worst: float
    trials: List[TileConfigTrial]


def required_sram_bytes(block_r: int, block_c: int, head_dim: int, elem_bytes: int = 4) -> int:
    """Computes on-chip SRAM working set for `Q_i, O_i (Br x D)`, `K_j, V_j (Bc x D)`, and `S_ij (Br x Bc)`."""
    q_and_o = 2 * block_r * head_dim
    k_and_v = 2 * block_c * head_dim
    s_tile = block_r * block_c
    row_stats = 2 * block_r  # m_i and l_i
    return (q_and_o + k_and_v + s_tile + row_stats) * elem_bytes


class FlashAutotuner:
    """Triton-style hardware-constrained `(Br, Bc)` tile autotuner with in-memory config caching."""

    DEFAULT_CANDIDATES: Tuple[Tuple[int, int], ...] = (
        (16, 16),
        (32, 32),
        (64, 32),
        (64, 64),
        (128, 64),
        (128, 128),
    )

    def __init__(
        self,
        sram_limit_kb: int = 128,
        candidates: Optional[Sequence[Tuple[int, int]]] = None,
        warmup_runs: int = 1,
        timed_runs: int = 3,
    ) -> None:
        self.sram_limit_bytes = sram_limit_kb * 1024
        self.candidates = list(candidates) if candidates is not None else list(self.DEFAULT_CANDIDATES)
        self.warmup_runs = warmup_runs
        self.timed_runs = timed_runs
        self.cache: Dict[Tuple[int, int, bool], AutotuneResult] = {}

    def valid_candidates(self, head_dim: int, elem_bytes: int = 4) -> List[Tuple[int, int, int]]:
        valid: List[Tuple[int, int, int]] = []
        for br, bc in self.candidates:
            req = required_sram_bytes(br, bc, head_dim, elem_bytes=elem_bytes)
            if req <= self.sram_limit_bytes:
                valid.append((br, bc, req))
        if not valid:
            # Fallback to smallest candidate if SRAM cap is ultra-tight
            br, bc = min(self.candidates, key=lambda pair: pair[0] * pair[1])
            valid.append((br, bc, required_sram_bytes(br, bc, head_dim, elem_bytes=elem_bytes)))
        return valid

    def tune(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        causal: bool = True,
    ) -> AutotuneResult:
        _, _, seq_len, head_dim = q.shape
        key = (seq_len, head_dim, causal)
        if key in self.cache:
            return self.cache[key]

        trials: List[TileConfigTrial] = []
        for br, bc, sram_req in self.valid_candidates(head_dim, elem_bytes=q.element_size()):
            for _ in range(self.warmup_runs):
                flash_attention2_forward(q, k, v, causal=causal, block_r=br, block_c=bc)

            samples_ms: List[float] = []
            for _ in range(self.timed_runs):
                t0 = time.perf_counter()
                flash_attention2_forward(q, k, v, causal=causal, block_r=br, block_c=bc)
                samples_ms.append((time.perf_counter() - t0) * 1000.0)

            trials.append(
                TileConfigTrial(
                    block_r=br,
                    block_c=bc,
                    sram_bytes_required=sram_req,
                    median_ms=float(statistics.median(samples_ms)),
                )
            )

        best = min(trials, key=lambda tr: tr.median_ms)
        worst = max(trials, key=lambda tr: tr.median_ms)
        result = AutotuneResult(
            best_block_r=best.block_r,
            best_block_c=best.block_c,
            best_ms=best.median_ms,
            speedup_vs_worst=worst.median_ms / max(1e-6, best.median_ms),
            trials=trials,
        )
        self.cache[key] = result
        return result
