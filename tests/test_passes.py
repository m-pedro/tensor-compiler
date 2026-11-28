import torch
from tensor_compiler.passes import optimize_graph
from tensor_compiler.tracer import SymTensor, evaluate_ir_eager, trace_function


def test_compiler_passes_fold_identities_merge_cse_and_strip_dead_nodes():
    def messy_program(x: SymTensor, y: SymTensor) -> SymTensor:
        dead_branch = (x * y).exp().silu()  # Completely unused dead code!
        _ = dead_branch
        # Commutative duplicate subexpressions: (x + y) and (y + x), plus * 1.0 + 0.0 identities
        a = ((x + 0.0) + y) * 1.0
        b = -(-(y + x))
        c = a * (2.0 + 3.0)  # Constant fold 2.0 + 3.0 -> 5.0
        return b + c

    raw = trace_function(messy_program, [("x", (4, 8)), ("y", (4, 8))])
    opt = optimize_graph(raw)

    # Raw graph had dead exp/silu, two additions for x+y, double neg, +0, *1, and 2+3;
    # Optimized graph keeps ONLY: x, y, const(5.0), add(x, y), mul(add, 5.0), add(add, mul)!
    compute_ops = [n.op for n in opt.nodes if n.op not in ("placeholder", "const")]
    assert compute_ops == ["add", "mul", "add"]
    assert len(opt.nodes) < len(raw.nodes) - 6

    x_t = torch.randn(4, 8)
    y_t = torch.randn(4, 8)
    (out_raw,), _ = evaluate_ir_eager(raw, {"x": x_t, "y": y_t})
    (out_opt,), _ = evaluate_ir_eager(opt, {"x": x_t, "y": y_t})
    assert torch.allclose(out_raw, out_opt, atol=1e-6)
