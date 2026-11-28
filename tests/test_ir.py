from tensor_compiler.ir import IRGraph, OpCategory, TensorMeta


def test_ssa_ir_graph_construction_strides_and_topological_sort():
    g = IRGraph()
    meta = TensorMeta(shape=(4, 8, 16))
    assert meta.strides == (128, 16, 1)
    assert meta.numel == 512
    assert meta.nbytes == 2048

    x = g.add_node("placeholder", OpCategory.INPUT, [], meta, name="x")
    y = g.add_node("placeholder", OpCategory.INPUT, [], meta, name="y")
    s = g.add_node("add", OpCategory.POINTWISE, [x, y], meta)
    act = g.add_node("silu", OpCategory.POINTWISE, [s], meta)
    g.set_outputs([act])

    topo = g.topological_sort()
    assert [n.op for n in topo] == ["placeholder", "placeholder", "add", "silu"]
    counts = g.user_counts()
    assert counts[s.id] == 1 and counts[act.id] == 1

    text = g.format_ir()
    assert "%x: float32[4, 8, 16]" in text
    assert "= silu(%v2)" in text
