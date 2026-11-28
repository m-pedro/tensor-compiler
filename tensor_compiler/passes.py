from typing import Dict, List, Optional, Tuple
from tensor_compiler.ir import IRGraph, IRNode, OpCategory


def _const_val(node: IRNode) -> Optional[float]:
    if node.category == OpCategory.CONST and "value" in node.attrs:
        return float(node.attrs["value"])
    return None


def algebraic_simplify(graph: IRGraph) -> IRGraph:
    """Folds compile-time constants and simplifies algebraic identities (x+0, x*1, x*0, --x)."""
    new_g = IRGraph()
    remap: Dict[int, IRNode] = {}

    for n in graph.nodes:
        mapped_ins = [remap[i.id] for i in n.inputs]

        # 1. Constant folding on binary ops
        if len(mapped_ins) == 2:
            c0, c1 = _const_val(mapped_ins[0]), _const_val(mapped_ins[1])
            if c0 is not None and c1 is not None:
                folded: Optional[float] = None
                if n.op == "add":
                    folded = c0 + c1
                elif n.op == "sub":
                    folded = c0 - c1
                elif n.op == "mul":
                    folded = c0 * c1
                elif n.op == "div" and c1 != 0.0:
                    folded = c0 / c1
                if folded is not None:
                    remap[n.id] = new_g.add_node(
                        "const", OpCategory.CONST, [], n.meta, attrs={"value": folded}
                    )
                    continue

            # Algebraic identities (preserve output shape if no broadcast expansion occurred)
            if n.op == "add":
                if c1 == 0.0 and mapped_ins[0].meta.shape == n.meta.shape:
                    remap[n.id] = mapped_ins[0]
                    continue
                if c0 == 0.0 and mapped_ins[1].meta.shape == n.meta.shape:
                    remap[n.id] = mapped_ins[1]
                    continue
            elif n.op == "sub":
                if c1 == 0.0 and mapped_ins[0].meta.shape == n.meta.shape:
                    remap[n.id] = mapped_ins[0]
                    continue
            elif n.op == "mul":
                if c1 == 1.0 and mapped_ins[0].meta.shape == n.meta.shape:
                    remap[n.id] = mapped_ins[0]
                    continue
                if c0 == 1.0 and mapped_ins[1].meta.shape == n.meta.shape:
                    remap[n.id] = mapped_ins[1]
                    continue
            elif n.op == "div":
                if c1 == 1.0 and mapped_ins[0].meta.shape == n.meta.shape:
                    remap[n.id] = mapped_ins[0]
                    continue

        # Double negation: -(-x) -> x
        if n.op == "neg" and mapped_ins[0].op == "neg":
            remap[n.id] = mapped_ins[0].inputs[0]
            continue

        remap[n.id] = new_g.add_node(
            n.op, n.category, mapped_ins, n.meta, name=n.name, attrs=n.attrs
        )

    new_g.set_outputs([remap[o.id] for o in graph.outputs])
    return new_g


def eliminate_common_subexpressions(graph: IRGraph) -> IRGraph:
    """Merges identical pure SSA expressions (canonicalizing commutative `add` and `mul`)."""
    new_g = IRGraph()
    remap: Dict[int, IRNode] = {}
    expr_table: Dict[Tuple, IRNode] = {}

    for n in graph.nodes:
        mapped_ins = [remap[i.id] for i in n.inputs]
        if n.category == OpCategory.INPUT:
            remap[n.id] = new_g.add_node(
                n.op, n.category, [], n.meta, name=n.name, attrs=n.attrs
            )
            continue

        in_ids = [i.id for i in mapped_ins]
        if n.op in ("add", "mul"):
            in_ids = sorted(in_ids)

        frozen_attrs = tuple(sorted((k, repr(v)) for k, v in n.attrs.items()))
        key = (n.op, tuple(in_ids), n.meta.shape, frozen_attrs)

        if key in expr_table:
            remap[n.id] = expr_table[key]
        else:
            created = new_g.add_node(
                n.op, n.category, mapped_ins, n.meta, name=n.name, attrs=n.attrs
            )
            expr_table[key] = created
            remap[n.id] = created

    new_g.set_outputs([remap[o.id] for o in graph.outputs])
    return new_g


def eliminate_dead_code(graph: IRGraph) -> IRGraph:
    """Strips all SSA nodes that do not contribute to `graph.outputs`."""
    live_ordered: List[IRNode] = graph.topological_sort()
    new_g = IRGraph()
    remap: Dict[int, IRNode] = {}

    # Preserve all graph INPUT placeholders in original declaration order so ABI signatures stay stable
    for n in graph.nodes:
        if n.category == OpCategory.INPUT:
            remap[n.id] = new_g.add_node(
                n.op, n.category, [], n.meta, name=n.name, attrs=n.attrs
            )

    for n in live_ordered:
        if n.category == OpCategory.INPUT:
            continue
        mapped_ins = [remap[i.id] for i in n.inputs]
        remap[n.id] = new_g.add_node(
            n.op, n.category, mapped_ins, n.meta, name=n.name, attrs=n.attrs
        )

    new_g.set_outputs([remap[o.id] for o in graph.outputs])
    return new_g


def optimize_graph(graph: IRGraph) -> IRGraph:
    """Runs the canonical Algebraic Simplify -> CSE -> DCE optimization pipeline."""
    g1 = algebraic_simplify(graph)
    g2 = eliminate_common_subexpressions(g1)
    return eliminate_dead_code(g2)
