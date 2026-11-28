import torch
import torch.nn.functional as F
from tensor_compiler.tracer import SymTensor, evaluate_ir_eager, trace_function


def test_symbolic_tracer_rms_norm_and_swiglu_shape_inference_and_eager_eval():
    def rms_silu_fn(x: SymTensor, res: SymTensor, weight: SymTensor) -> SymTensor:
        h = x + res
        ms = (h * h).mean_last(keepdim=True)
        normed = h * (ms + 1e-5).rsqrt() * weight
        return normed.silu()

    g = trace_function(
        rms_silu_fn,
        [("x", (8, 32)), ("res", (8, 32)), ("weight", (32,))],
    )
    assert g.outputs[0].meta.shape == (8, 32)

    torch.manual_seed(7)
    x_t = torch.randn(8, 32)
    res_t = torch.randn(8, 32)
    w_t = torch.ones(32)

    (out_ir,), hbm_bytes = evaluate_ir_eager(g, {"x": x_t, "res": res_t, "weight": w_t})

    h_ref = x_t + res_t
    ref = F.silu(h_ref * torch.rsqrt(h_ref.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * w_t)
    assert torch.allclose(out_ir, ref, atol=1e-6)
    assert hbm_bytes > 8 * 32 * 4 * 4  # Multiple unfused HBM round-trips
