from typing import Callable, Dict, List, Sequence, Tuple, Union
import torch
import torch.nn.functional as F

from tensor_compiler.ir import IRGraph, IRNode, OpCategory, TensorMeta


def broadcast_shapes(s1: Tuple[int, ...], s2: Tuple[int, ...]) -> Tuple[int, ...]:
    """Computes NumPy/PyTorch broadcast output shape or raises ValueError if incompatible."""
    rank = max(len(s1), len(s2))
    p1 = (1,) * (rank - len(s1)) + s1
    p2 = (1,) * (rank - len(s2)) + s2
    out: List[int] = []
    for d1, d2 in zip(p1, p2):
        if d1 == d2:
            out.append(d1)
        elif d1 == 1:
            out.append(d2)
        elif d2 == 1:
            out.append(d1)
        else:
            raise ValueError(f"Shapes {s1} and {s2} cannot be broadcast together")
    return tuple(out)


ScalarOrSym = Union["SymTensor", float, int]


class SymTensor:
    """Symbolic proxy tensor recording Python arithmetic into an SSA IRGraph."""

    def __init__(self, graph: IRGraph, node: IRNode) -> None:
        self.graph = graph
        self.node = node

    @property
    def shape(self) -> Tuple[int, ...]:
        return self.node.meta.shape

    def _ensure_sym(self, other: ScalarOrSym) -> "SymTensor":
        if isinstance(other, SymTensor):
            return other
        val = float(other)
        c_node = self.graph.add_node(
            "const",
            OpCategory.CONST,
            [],
            TensorMeta(shape=(1,)),
            attrs={"value": val},
        )
        return SymTensor(self.graph, c_node)

    def _binop(self, op: str, other: ScalarOrSym) -> "SymTensor":
        rhs = self._ensure_sym(other)
        out_shape = broadcast_shapes(self.shape, rhs.shape)
        n = self.graph.add_node(
            op, OpCategory.POINTWISE, [self.node, rhs.node], TensorMeta(shape=out_shape)
        )
        return SymTensor(self.graph, n)

    def __add__(self, other: ScalarOrSym) -> "SymTensor":
        return self._binop("add", other)

    def __radd__(self, other: ScalarOrSym) -> "SymTensor":
        return self._ensure_sym(other)._binop("add", self)

    def __sub__(self, other: ScalarOrSym) -> "SymTensor":
        return self._binop("sub", other)

    def __rsub__(self, other: ScalarOrSym) -> "SymTensor":
        return self._ensure_sym(other)._binop("sub", self)

    def __mul__(self, other: ScalarOrSym) -> "SymTensor":
        return self._binop("mul", other)

    def __rmul__(self, other: ScalarOrSym) -> "SymTensor":
        return self._ensure_sym(other)._binop("mul", self)

    def __truediv__(self, other: ScalarOrSym) -> "SymTensor":
        return self._binop("div", other)

    def __neg__(self) -> "SymTensor":
        n = self.graph.add_node("neg", OpCategory.POINTWISE, [self.node], self.node.meta)
        return SymTensor(self.graph, n)

    def exp(self) -> "SymTensor":
        n = self.graph.add_node("exp", OpCategory.POINTWISE, [self.node], self.node.meta)
        return SymTensor(self.graph, n)

    def sqrt(self) -> "SymTensor":
        n = self.graph.add_node("sqrt", OpCategory.POINTWISE, [self.node], self.node.meta)
        return SymTensor(self.graph, n)

    def rsqrt(self) -> "SymTensor":
        n = self.graph.add_node("rsqrt", OpCategory.POINTWISE, [self.node], self.node.meta)
        return SymTensor(self.graph, n)

    def relu(self) -> "SymTensor":
        n = self.graph.add_node("relu", OpCategory.POINTWISE, [self.node], self.node.meta)
        return SymTensor(self.graph, n)

    def silu(self) -> "SymTensor":
        n = self.graph.add_node("silu", OpCategory.POINTWISE, [self.node], self.node.meta)
        return SymTensor(self.graph, n)

    def sum_last(self, keepdim: bool = True) -> "SymTensor":
        out_shape = self.shape[:-1] + ((1,) if keepdim else ())
        n = self.graph.add_node(
            "sum_last",
            OpCategory.REDUCTION,
            [self.node],
            TensorMeta(shape=out_shape),
            attrs={"keepdim": keepdim},
        )
        return SymTensor(self.graph, n)

    def mean_last(self, keepdim: bool = True) -> "SymTensor":
        out_shape = self.shape[:-1] + ((1,) if keepdim else ())
        n = self.graph.add_node(
            "mean_last",
            OpCategory.REDUCTION,
            [self.node],
            TensorMeta(shape=out_shape),
            attrs={"keepdim": keepdim},
        )
        return SymTensor(self.graph, n)


def trace_function(
    fn: Callable[..., Union[SymTensor, Sequence[SymTensor]]],
    input_specs: Sequence[Tuple[str, Tuple[int, ...]]],
) -> IRGraph:
    """Traces a Python function over symbolic shapes into a complete SSA IRGraph."""
    graph = IRGraph()
    sym_args: List[SymTensor] = []
    for name, shape in input_specs:
        inp_node = graph.add_node(
            "placeholder", OpCategory.INPUT, [], TensorMeta(shape=shape), name=name
        )
        sym_args.append(SymTensor(graph, inp_node))

    res = fn(*sym_args)
    if isinstance(res, SymTensor):
        graph.set_outputs([res.node])
    else:
        graph.set_outputs([r.node for r in res])
    return graph


def evaluate_ir_eager(
    graph: IRGraph, inputs: Dict[str, torch.Tensor]
) -> Tuple[List[torch.Tensor], int]:
    """Reference PyTorch eager interpreter returning `(outputs, simulated_hbm_bytes)`."""
    env: Dict[int, torch.Tensor] = {}
    hbm_bytes = 0

    for n in graph.topological_sort():
        if n.category == OpCategory.INPUT:
            env[n.id] = inputs[n.name]
            continue
        if n.category == OpCategory.CONST:
            env[n.id] = torch.tensor([float(n.attrs["value"])], dtype=torch.float32)
            continue

        # Every unfused eager kernel reads all non-const inputs from HBM and writes output to HBM
        args = [env[i.id] for i in n.inputs]
        for i_node, a_t in zip(n.inputs, args):
            if i_node.category != OpCategory.CONST:
                hbm_bytes += a_t.numel() * a_t.element_size()

        if n.op == "add":
            out = args[0] + args[1]
        elif n.op == "sub":
            out = args[0] - args[1]
        elif n.op == "mul":
            out = args[0] * args[1]
        elif n.op == "div":
            out = args[0] / args[1]
        elif n.op == "neg":
            out = -args[0]
        elif n.op == "exp":
            out = torch.exp(args[0])
        elif n.op == "sqrt":
            out = torch.sqrt(args[0])
        elif n.op == "rsqrt":
            out = torch.rsqrt(args[0])
        elif n.op == "relu":
            out = F.relu(args[0])
        elif n.op == "silu":
            out = F.silu(args[0])
        elif n.op == "sum_last":
            out = args[0].sum(dim=-1, keepdim=bool(n.attrs.get("keepdim", True)))
        elif n.op == "mean_last":
            out = args[0].mean(dim=-1, keepdim=bool(n.attrs.get("keepdim", True)))
        elif n.op == "fused_kernel":
            sub_g: IRGraph = n.attrs["subgraph"]
            sub_in = {
                sub_p.name: args[idx]
                for idx, sub_p in enumerate(
                    [sn for sn in sub_g.nodes if sn.category == OpCategory.INPUT]
                )
            }
            sub_outs, _ = evaluate_ir_eager(sub_g, sub_in)
            out = sub_outs[0]
        else:
            raise ValueError(f"Unsupported IR op '{n.op}'")

        hbm_bytes += out.numel() * out.element_size()
        env[n.id] = out

    return [env[o.id] for o in graph.outputs], hbm_bytes
