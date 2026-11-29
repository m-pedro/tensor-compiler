import ctypes
import hashlib
from pathlib import Path
import subprocess
from typing import Callable, Dict, List
import torch

from tensor_compiler.ir import IRGraph, IRNode, OpCategory


def _index_expr(shape: tuple[int, ...], rows: int, cols: int) -> str:
    """Maps a tensor's shape onto C loop indices `(r, c)` with automatic broadcasting."""
    if not shape or (len(shape) == 1 and shape[0] == 1):
        return "0"
    if len(shape) == 1 and shape[0] == cols:
        return "c"
    flat_r = 1
    for d in shape[:-1]:
        flat_r *= d
    last_c = shape[-1]
    if flat_r == rows and last_c == cols:
        return "r * COLS + c"
    if flat_r == rows and last_c == 1:
        return "r"
    if flat_r == 1 and last_c == cols:
        return "c"
    return "0"


def _c_math_expr(op: str, a: str, b: str = "") -> str:
    if op == "add":
        return f"({a} + {b})"
    if op == "sub":
        return f"({a} - {b})"
    if op == "mul":
        return f"({a} * {b})"
    if op == "div":
        return f"({a} / {b})"
    if op == "neg":
        return f"(-{a})"
    if op == "exp":
        return f"expf({a})"
    if op == "sqrt":
        return f"sqrtf({a})"
    if op == "rsqrt":
        return f"(1.0f / sqrtf({a}))"
    if op == "relu":
        return f"(({a}) > 0.0f ? ({a}) : 0.0f)"
    if op == "silu":
        return f"(({a}) / (1.0f + expf(-({a}))))"
    raise ValueError(f"Unsupported C codegen op '{op}'")


def generate_c99_kernel_source(subgraph: IRGraph, rows: int, cols: int) -> str:
    """Lowers an SSA fused subgraph into a zero-allocation C99 kernel over `(rows, cols)`."""
    placeholders = [n for n in subgraph.nodes if n.category == OpCategory.INPUT]
    arg_sig = ", ".join(f"const float* restrict {p.name}" for p in placeholders)
    if arg_sig:
        arg_sig += ", "
    arg_sig += "float* restrict out_ptr"

    reductions = [n for n in subgraph.nodes if n.category == OpCategory.REDUCTION]
    pre_set: set[int] = set()

    def mark_ancestors(node: IRNode) -> None:
        for inp in node.inputs:
            if inp.id not in pre_set and inp.category not in (OpCategory.INPUT, OpCategory.CONST):
                pre_set.add(inp.id)
                mark_ancestors(inp)

    for red in reductions:
        mark_ancestors(red)

    lines: List[str] = [
        "#include <math.h>",
        "#include <stdint.h>",
        f"#define ROWS {rows}",
        f"#define COLS {cols}",
        "",
        f"void fused_entry({arg_sig}) {{",
        "  for (int r = 0; r < ROWS; ++r) {",
    ]

    for n in subgraph.nodes:
        if n.category == OpCategory.CONST:
            val = float(n.attrs["value"])
            lines.append(f"    const float v{n.id} = {val:.9e}f;")

    for red in reductions:
        acc_name = f"acc_{red.id}"
        lines.append(f"    float {acc_name} = 0.0f;")
        lines.append("    for (int c = 0; c < COLS; ++c) {")
        for n in subgraph.nodes:
            if n.id in pre_set:
                ops_ref = []
                for inp in n.inputs:
                    if inp.category == OpCategory.INPUT:
                        ops_ref.append(f"{inp.name}[{_index_expr(inp.meta.shape, rows, cols)}]")
                    elif inp.category == OpCategory.CONST:
                        ops_ref.append(f"v{inp.id}")
                    else:
                        ops_ref.append(f"p1_v{inp.id}")
                expr = _c_math_expr(n.op, *ops_ref)
                lines.append(f"      const float p1_v{n.id} = {expr};")

        src_inp = red.inputs[0]
        if src_inp.category == OpCategory.INPUT:
            src_expr = f"{src_inp.name}[{_index_expr(src_inp.meta.shape, rows, cols)}]"
        elif src_inp.category == OpCategory.CONST:
            src_expr = f"v{src_inp.id}"
        else:
            src_expr = f"p1_v{src_inp.id}"
        lines.append(f"      {acc_name} += {src_expr};")
        lines.append("    }")
        if red.op == "mean_last":
            lines.append(f"    const float v{red.id} = {acc_name} / (float)COLS;")
        else:
            lines.append(f"    const float v{red.id} = {acc_name};")

    lines.append("    for (int c = 0; c < COLS; ++c) {")
    for n in subgraph.nodes:
        if n.category in (OpCategory.INPUT, OpCategory.CONST, OpCategory.REDUCTION):
            continue
        ops_ref = []
        for inp in n.inputs:
            if inp.category == OpCategory.INPUT:
                ops_ref.append(f"{inp.name}[{_index_expr(inp.meta.shape, rows, cols)}]")
            else:
                ops_ref.append(f"v{inp.id}")
        expr = _c_math_expr(n.op, *ops_ref)
        lines.append(f"      const float v{n.id} = {expr};")

    out_node = subgraph.outputs[0]
    if out_node.category == OpCategory.INPUT:
        out_val = f"{out_node.name}[r * COLS + c]"
    else:
        out_val = f"v{out_node.id}"
    lines.append(f"      out_ptr[r * COLS + c] = {out_val};")
    lines.append("    }")
    lines.append("  }")
    lines.append("}")
    return "\n".join(lines)


class CompiledCKernel:
    """Wraps a `clang -O3` JIT-compiled shared library callable directly on PyTorch tensors."""

    def __init__(self, so_path: Path, c_source: str, num_inputs: int, out_shape: tuple[int, ...]) -> None:
        self.so_path = so_path
        self.c_source = c_source
        self.num_inputs = num_inputs
        self.out_shape = out_shape
        self._lib = ctypes.CDLL(str(so_path))
        self._fn = self._lib.fused_entry
        self._fn.argtypes = [ctypes.c_void_p] * (num_inputs + 1)
        self._fn.restype = None

    def __call__(self, *inputs: torch.Tensor) -> torch.Tensor:
        contig_ins = [t.contiguous() for t in inputs]
        out = torch.empty(self.out_shape, dtype=torch.float32)
        ptrs = [ctypes.c_void_p(t.data_ptr()) for t in contig_ins] + [
            ctypes.c_void_p(out.data_ptr())
        ]
        self._fn(*ptrs)
        return out


_JIT_MEM_CACHE: Dict[str, CompiledCKernel] = {}


def jit_compile_fused_graph(
    fn_or_graph: IRGraph, cache_dir: str = ".jit_cache"
) -> Callable[..., torch.Tensor]:
    """Compiles a fused IRGraph into native machine code via `cc -O3` and returns a Python callable."""
    fused_nodes = [n for n in fn_or_graph.nodes if n.op == "fused_kernel"]
    if len(fused_nodes) != 1:
        raise ValueError("Expected optimized graph with 1 fused_kernel node")

    fnode = fused_nodes[0]
    sub_g: IRGraph = fnode.attrs["subgraph"]
    rows = int(fnode.attrs["rows"])
    cols = int(fnode.attrs["cols"])

    c_src = generate_c99_kernel_source(sub_g, rows=rows, cols=cols)
    digest = hashlib.sha256(c_src.encode("utf-8")).hexdigest()[:16]

    if digest not in _JIT_MEM_CACHE:
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        c_file = cdir / f"kernel_{digest}.c"
        so_file = cdir / f"kernel_{digest}.so"
        if not so_file.exists():
            c_file.write_text(c_src, encoding="utf-8")
            subprocess.run(
                ["cc", "-O3", "-shared", "-fPIC", str(c_file), "-lm", "-o", str(so_file)],
                check=True,
            )
        _JIT_MEM_CACHE[digest] = CompiledCKernel(
            so_path=so_file,
            c_source=c_src,
            num_inputs=len(fnode.inputs),
            out_shape=fnode.meta.shape,
        )

    kernel = _JIT_MEM_CACHE[digest]
    outer_inputs = [n for n in fn_or_graph.nodes if n.category == OpCategory.INPUT]
    arg_positions = [outer_inputs.index(inp) for inp in fnode.inputs]

    def runner(*tensors: torch.Tensor) -> torch.Tensor:
        ordered = [tensors[pos] for pos in arg_positions]
        return kernel(*ordered)

    runner.kernel = kernel  # type: ignore[attr-defined]
    return runner
