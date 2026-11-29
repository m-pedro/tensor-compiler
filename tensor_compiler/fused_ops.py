from dataclasses import dataclass
from typing import Tuple
import torch
import torch.nn.functional as F

from tensor_compiler.codegen_c import jit_compile_fused_graph
from tensor_compiler.fusion import fuse_operators
from tensor_compiler.passes import optimize_graph
from tensor_compiler.tracer import SymTensor, evaluate_ir_eager, trace_function


@dataclass(frozen=True)
class FusionBenchmarkReport:
    op_name: str
    shape: Tuple[int, int]
    unfused_kernel_launches: int
    fused_kernel_launches: int
    eager_hbm_bytes: int
    fused_hbm_bytes: int
    max_abs_err: float

    @property
    def hbm_reduction_ratio(self) -> float:
        return float(self.eager_hbm_bytes) / float(max(1, self.fused_hbm_bytes))


def build_fused_residual_rmsnorm(rows: int, cols: int, eps: float = 1e-5):
    """Traces, fuses, and JIT-compiles `norm = (x + res) * rsqrt(mean((x + res)^2) + eps) * w`."""

    def _prog(x: SymTensor, res: SymTensor, w: SymTensor) -> SymTensor:
        h = x + res
        ms = (h * h).mean_last(keepdim=True)
        return h * (ms + eps).rsqrt() * w

    raw_ir = optimize_graph(
        trace_function(_prog, [("x", (rows, cols)), ("res", (rows, cols)), ("w", (cols,))])
    )
    fused_ir = fuse_operators(raw_ir)
    c_runner = jit_compile_fused_graph(fused_ir)
    return raw_ir, fused_ir, c_runner


def build_fused_swiglu_epilogue(rows: int, cols: int):
    """Traces, fuses, and JIT-compiles `SiLU(gate) * up` (the bandwidth-bound SwiGLU gating step)."""

    def _prog(gate: SymTensor, up: SymTensor) -> SymTensor:
        return gate.silu() * up

    raw_ir = optimize_graph(
        trace_function(_prog, [("gate", (rows, cols)), ("up", (rows, cols))])
    )
    fused_ir = fuse_operators(raw_ir)
    c_runner = jit_compile_fused_graph(fused_ir)
    return raw_ir, fused_ir, c_runner


def profile_fused_residual_rmsnorm(rows: int = 256, cols: int = 512) -> FusionBenchmarkReport:
    torch.manual_seed(42)
    x = torch.randn(rows, cols)
    res = torch.randn(rows, cols)
    w = torch.randn(cols)

    raw_ir, fused_ir, c_runner = build_fused_residual_rmsnorm(rows, cols)
    _, eager_bytes = evaluate_ir_eager(raw_ir, {"x": x, "res": res, "w": w})
    _, fused_bytes = evaluate_ir_eager(fused_ir, {"x": x, "res": res, "w": w})

    out_c = c_runner(x, res, w)
    h_ref = x + res
    out_ref = h_ref * torch.rsqrt(h_ref.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * w

    unfused_launches = sum(1 for n in raw_ir.nodes if n.op not in ("placeholder", "const"))
    fused_launches = sum(1 for n in fused_ir.nodes if n.op not in ("placeholder", "const"))

    return FusionBenchmarkReport(
        op_name="FusedResidualRMSNorm",
        shape=(rows, cols),
        unfused_kernel_launches=unfused_launches,
        fused_kernel_launches=fused_launches,
        eager_hbm_bytes=eager_bytes,
        fused_hbm_bytes=fused_bytes,
        max_abs_err=float((out_c - out_ref).abs().max().item()),
    )


def profile_fused_swiglu(rows: int = 256, cols: int = 1024) -> FusionBenchmarkReport:
    torch.manual_seed(99)
    gate = torch.randn(rows, cols)
    up = torch.randn(rows, cols)

    raw_ir, fused_ir, c_runner = build_fused_swiglu_epilogue(rows, cols)
    _, eager_bytes = evaluate_ir_eager(raw_ir, {"gate": gate, "up": up})
    _, fused_bytes = evaluate_ir_eager(fused_ir, {"gate": gate, "up": up})

    out_c = c_runner(gate, up)
    out_ref = F.silu(gate) * up

    unfused_launches = sum(1 for n in raw_ir.nodes if n.op not in ("placeholder", "const"))
    fused_launches = sum(1 for n in fused_ir.nodes if n.op not in ("placeholder", "const"))

    return FusionBenchmarkReport(
        op_name="FusedSwiGLUEpilogue",
        shape=(rows, cols),
        unfused_kernel_launches=unfused_launches,
        fused_kernel_launches=fused_launches,
        eager_hbm_bytes=eager_bytes,
        fused_hbm_bytes=fused_bytes,
        max_abs_err=float((out_c - out_ref).abs().max().item()),
    )
