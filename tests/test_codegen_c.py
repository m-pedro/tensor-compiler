import torch
import torch.nn.functional as F
from tensor_compiler.codegen_c import jit_compile_fused_graph
from tensor_compiler.fusion import fuse_operators
from tensor_compiler.passes import optimize_graph
from tensor_compiler.tracer import SymTensor, trace_function


def test_c99_clang_jit_compiles_fused_rmsnorm_silu_matching_pytorch_to_1e_5():
    def fused_block(x: SymTensor, res: SymTensor, w: SymTensor) -> SymTensor:
        h = x + res
        ms = (h * h).mean_last(keepdim=True)
        return (h * (ms + 1e-5).rsqrt() * w).silu()

    ir = fuse_operators(
        optimize_graph(
            trace_function(
                fused_block,
                [("x", (32, 256)), ("res", (32, 256)), ("w", (256,))],
            )
        )
    )
    compiled_fn = jit_compile_fused_graph(ir)
    assert "void fused_entry(" in compiled_fn.kernel.c_source

    torch.manual_seed(2026)
    x_t = torch.randn(32, 256)
    res_t = torch.randn(32, 256)
    w_t = torch.randn(256)

    out_c = compiled_fn(x_t, res_t, w_t)

    h_ref = x_t + res_t
    out_ref = F.silu(h_ref * torch.rsqrt(h_ref.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * w_t)
    assert torch.allclose(out_c, out_ref, atol=1e-5)
