from typing import Dict, List, Set, Tuple
from tensor_compiler.ir import IRGraph, IRNode, OpCategory
from tensor_compiler.passes import eliminate_dead_code


def _is_fusable_compute(node: IRNode) -> bool:
    return node.category in (OpCategory.POINTWISE, OpCategory.REDUCTION)


def _extract_row_domain(shape: Tuple[int, ...]) -> Tuple[int, int]:
    """Normalizes shapes to (num_rows, row_width) for 1D/2D/3D row-wise fusion compatibility."""
    if not shape:
        return (1, 1)
    if len(shape) == 1:
        return (1, shape[0])
    rows = 1
    for d in shape[:-1]:
        rows *= d
    return (rows, shape[-1])


def fuse_operators(graph: IRGraph) -> IRGraph:
    """Groups connected Pointwise + Row-Reduction subgraphs into single-launch `fused_kernel` nodes."""
    # Greedily grow a fusable region over consecutive pointwise/reduction compute nodes
    # that share the same row count `R` (or 1-row/1-col broadcast vectors/scalars).
    fusable_nodes = [n for n in graph.nodes if _is_fusable_compute(n)]
    if len(fusable_nodes) <= 1:
        return graph

    # Determine dominant (rows, cols) iteration space from graph outputs or largest compute node
    ref_shape = max((n.meta.shape for n in fusable_nodes), key=lambda s: (len(s), s))
    dom_rows, dom_cols = _extract_row_domain(ref_shape)

    cluster_ids: Set[int] = set()
    for n in fusable_nodes:
        r, c = _extract_row_domain(n.meta.shape)
        if r in (1, dom_rows) and c in (1, dom_cols):
            cluster_ids.add(n.id)

    if len(cluster_ids) <= 1:
        return graph

    # Ensure single output escape from the fused cluster (the final output node)
    user_map = graph.consumers_map()
    escaped = [
        n
        for n in graph.nodes
        if n.id in cluster_ids
        and (
            n in graph.outputs
            or any(cons.id not in cluster_ids for cons in user_map.get(n.id, []))
        )
    ]
    if len(escaped) != 1:
        return graph

    sink_node = escaped[0]

    # Build encapsulated fused subgraph
    sub_g = IRGraph()
    ext_inputs: List[IRNode] = []
    ext_to_sub_in: Dict[int, IRNode] = {}
    sub_remap: Dict[int, IRNode] = {}

    for n in graph.nodes:
        if n.id not in cluster_ids:
            continue
        for inp in n.inputs:
            if inp.id not in cluster_ids:
                if inp.category == OpCategory.CONST:
                    if inp.id not in sub_remap:
                        sub_remap[inp.id] = sub_g.add_node(
                            "const", OpCategory.CONST, [], inp.meta, attrs=inp.attrs
                        )
                else:
                    if inp.id not in ext_to_sub_in:
                        p = sub_g.add_node(
                            "placeholder",
                            OpCategory.INPUT,
                            [],
                            inp.meta,
                            name=f"arg{len(ext_inputs)}",
                        )
                        ext_to_sub_in[inp.id] = p
                        ext_inputs.append(inp)
                        sub_remap[inp.id] = p

    for n in graph.nodes:
        if n.id not in cluster_ids:
            continue
        mapped = [sub_remap[i.id] for i in n.inputs]
        sub_remap[n.id] = sub_g.add_node(
            n.op, n.category, mapped, n.meta, name=n.name, attrs=n.attrs
        )

    sub_g.set_outputs([sub_remap[sink_node.id]])

    # Rebuild outer graph replacing all `cluster_ids` with one `fused_kernel` supernode!
    outer = IRGraph()
    outer_remap: Dict[int, IRNode] = {}
    fused_emitted = False

    for n in graph.nodes:
        if n.id in cluster_ids:
            if n.id == sink_node.id and not fused_emitted:
                fused_node = outer.add_node(
                    "fused_kernel",
                    OpCategory.FUSED,
                    [outer_remap[e.id] for e in ext_inputs],
                    sink_node.meta,
                    name="fused_op",
                    attrs={
                        "subgraph": sub_g,
                        "num_fused_ops": len(cluster_ids),
                        "rows": dom_rows,
                        "cols": dom_cols,
                    },
                )
                outer_remap[sink_node.id] = fused_node
                fused_emitted = True
            continue

        outer_remap[n.id] = outer.add_node(
            n.op,
            n.category,
            [outer_remap[i.id] for i in n.inputs],
            n.meta,
            name=n.name,
            attrs=n.attrs,
        )

    outer.set_outputs([outer_remap[o.id] for o in graph.outputs])
    return eliminate_dead_code(outer)
