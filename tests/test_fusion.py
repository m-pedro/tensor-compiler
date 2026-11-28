import torch
from tensor_compiler.fusion import fuse_operators
from tensor_compiler.passes import optimize_graph
from tensor_compiler.tracer import SymTensor, evaluate_ir_eager, trace_function


def test_operator_fusion_collapses_8_op_rmsnorm_silu_into_single_hbm_pass():
    def residual_rmsnorm_silu(x: SymTensor, res: SymTensor, w: SymTensor) -> SymTensor:
        h = x + res
        ms = (h * h).mean_last(keepdim=True)
        norm = h * (ms + 1e-5).rsqrt() * w
        return norm.silu()

    raw = optimize_graph(
        trace_function(
            residual_rmsnorm_silu,
            [("x", (64, 128)), ("res", (64, 128)), ("w", (128,))],
        )
    )
    fused = fuse_operators(raw)

    # All 8 pointwise + reduction ops collapsed into ONE `fused_kernel` node!
    non_inputs = [n for n in fused.nodes if n.op != "placeholder"]
    assert len(non_inputs) == 1
    assert non_inputs[0].op == "fused_kernel"
    assert non_inputs[0].attrs["num_fused_ops"] == 8

    x_t = torch.randn(64, 128)
    res_t = torch.randn(64, 128)
    w_t = torch.randn(128)

    (out_eager,), eager_bytes = evaluate_ir_eager(raw, {"x": x_t, "res": res_t, "w": w_t})
    (out_fused,), fused_bytes = evaluate_ir_eager(fused, {"x": x_t, "res": res_t, "w": w_t})

    assert torch.allclose(out_eager, out_fused, atol=1e-6)
    # Fused kernel touches HBM ONLY once for inputs (x, res, w) + once for output (< 3x less HBM traffic!)
    expected_min_bytes = (x_t.numel() + res_t.numel() + w_t.numel() + out_fused.numel()) * 4
    assert fused_bytes == expected_min_bytes
    assert eager_bytes > fused_bytes * 3
