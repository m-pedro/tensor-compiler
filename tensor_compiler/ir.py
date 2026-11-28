from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Any, Dict, List, Optional, Tuple


class OpCategory(str, Enum):
    INPUT = "input"
    CONST = "const"
    POINTWISE = "pointwise"
    REDUCTION = "reduction"
    MATMUL = "matmul"
    FUSED = "fused"


POINTWISE_OPS = {
    "add",
    "sub",
    "mul",
    "div",
    "neg",
    "exp",
    "sqrt",
    "rsqrt",
    "relu",
    "silu",
}

REDUCTION_OPS = {"sum_last", "mean_last", "max_last"}


def contiguous_strides(shape: Tuple[int, ...]) -> Tuple[int, ...]:
    if not shape:
        return ()
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return tuple(strides)


@dataclass(frozen=True)
class TensorMeta:
    shape: Tuple[int, ...]
    dtype: str = "float32"
    strides: Tuple[int, ...] = field(default=())

    def __post_init__(self) -> None:
        if not self.strides and self.shape:
            object.__setattr__(self, "strides", contiguous_strides(self.shape))

    @property
    def numel(self) -> int:
        return int(math.prod(self.shape)) if self.shape else 1

    @property
    def nbytes(self) -> int:
        elem_size = 4 if self.dtype == "float32" else 2
        return self.numel * elem_size


@dataclass
class IRNode:
    id: int
    op: str
    category: OpCategory
    inputs: List["IRNode"]
    meta: TensorMeta
    name: str = ""
    attrs: Dict[str, Any] = field(default_factory=dict)

    @property
    def ssa_name(self) -> str:
        return f"%{self.name}" if self.name else f"%v{self.id}"


class IRGraph:
    """Static Single Assignment (SSA) Directed Acyclic Graph representing a tensor program."""

    def __init__(self) -> None:
        self.nodes: List[IRNode] = []
        self.outputs: List[IRNode] = []
        self._next_id: int = 0

    def add_node(
        self,
        op: str,
        category: OpCategory,
        inputs: List[IRNode],
        meta: TensorMeta,
        name: str = "",
        attrs: Optional[Dict[str, Any]] = None,
    ) -> IRNode:
        node = IRNode(
            id=self._next_id,
            op=op,
            category=category,
            inputs=list(inputs),
            meta=meta,
            name=name,
            attrs=dict(attrs) if attrs else {},
        )
        self._next_id += 1
        self.nodes.append(node)
        return node

    def set_outputs(self, outputs: List[IRNode]) -> None:
        self.outputs = list(outputs)

    def user_counts(self) -> Dict[int, int]:
        """Counts how many downstream nodes + graph outputs consume each IRNode."""
        counts: Dict[int, int] = {n.id: 0 for n in self.nodes}
        for n in self.nodes:
            for inp in n.inputs:
                counts[inp.id] = counts.get(inp.id, 0) + 1
        for out in self.outputs:
            counts[out.id] = counts.get(out.id, 0) + 1
        return counts

    def consumers_map(self) -> Dict[int, List[IRNode]]:
        cmap: Dict[int, List[IRNode]] = {n.id: [] for n in self.nodes}
        for n in self.nodes:
            for inp in n.inputs:
                cmap.setdefault(inp.id, []).append(n)
        return cmap

    def topological_sort(self) -> List[IRNode]:
        visited: set[int] = set()
        ordered: List[IRNode] = []

        def dfs(n: IRNode) -> None:
            if n.id in visited:
                return
            visited.add(n.id)
            for inp in n.inputs:
                dfs(inp)
            ordered.append(n)

        for out in self.outputs:
            dfs(out)
        return ordered

    def format_ir(self) -> str:
        lines = ["graph("]
        inputs = [n for n in self.nodes if n.category == OpCategory.INPUT]
        for inp in inputs:
            lines.append(f"  {inp.ssa_name}: {inp.meta.dtype}{list(inp.meta.shape)},")
        lines.append(") {")
        for n in self.nodes:
            if n.category == OpCategory.INPUT:
                continue
            arg_str = ", ".join(i.ssa_name for i in n.inputs)
            attr_str = f" {n.attrs}" if n.attrs else ""
            lines.append(
                f"  {n.ssa_name}: {n.meta.dtype}{list(n.meta.shape)} = {n.op}({arg_str}){attr_str}"
            )
        out_str = ", ".join(o.ssa_name for o in self.outputs)
        lines.append(f"  return ({out_str})")
        lines.append("}")
        return "\n".join(lines)
