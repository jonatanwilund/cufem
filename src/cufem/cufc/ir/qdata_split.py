"""Automatic exact min-vertex-cut DAG splitting for Jacobian linearization caching."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace

from cufem.cufc.ir.gpu_ir import (
    CoeffEvalSpec,
    GeometryRequirements,
    KernelIR,
    QDataLayout,
    TestFluxSpec,
    _estimate_eval_flops,
    _estimate_geometry_flops,
)
from cufem.cufc.ir.graph import (
    DependencyKind,
    OpKind,
    ScalarGraph,
    estimate_graph_flops,
    prune_graph,
)

_EXPENSIVE_OPS: frozenset[OpKind] = frozenset(
    {
        OpKind.DIV,
        OpKind.SQRT,
        OpKind.POW,
        OpKind.SIN,
        OpKind.COS,
        OpKind.TAN,
        OpKind.EXP,
        OpKind.LOG,
    }
)

_BOOL_OPS: frozenset[OpKind] = frozenset(
    {
        OpKind.EQ,
        OpKind.NE,
        OpKind.LT,
        OpKind.LE,
        OpKind.GT,
        OpKind.GE,
    }
)


@dataclass(frozen=True, slots=True)
class SplitQDataIR:
    """Pair of coupled setup/action ``KernelIR``s sharing a minimal quadrature-point buffer."""

    setup_ir: KernelIR
    action_ir: KernelIR
    num_slots: int


def with_qdata_layout(split: SplitQDataIR, layout: QDataLayout) -> SplitQDataIR:
    """Return a copy of ``split`` configured for ``layout`` without re-running min-cut."""
    if split.setup_ir.qdata_layout == layout and split.action_ir.qdata_layout == layout:
        return split
    return SplitQDataIR(
        setup_ir=replace(split.setup_ir, qdata_layout=layout),
        action_ir=replace(split.action_ir, qdata_layout=layout),
        num_slots=split.num_slots,
    )


def _edmonds_karp_min_vertex_cut(
    graph: ScalarGraph,
    v_cand: list[int],
    sources: set[int],
    frontier: set[int],
) -> list[int]:
    """Compute an exact minimum-cardinality vertex cut on the frozen-coefficient sub-DAG.

    Uses node splitting (``u_in -> u_out``) with Edmonds-Karp BFS max-flow. Mild capacity
    tie-breaking favors cutting deeper nodes (closer to the action frontier, e.g., physical
    gradients ``J^{-1} grad_ref(U)``) and expensive nonlinear ops (``div``, ``sqrt``, ``exp``)
    when two cuts have identical cardinality. Boolean comparison nodes receive infinite
    capacity so cached Q-buffer slots are always floating-point scalars.
    """
    cand_set = set(v_cand)
    n = len(v_cand)
    if n == 0 or not sources or not frontier:
        return []

    idx_of = {nid: i for i, nid in enumerate(v_cand)}
    # Compute DAG depth inside v_cand for tie-breaking toward the frontier
    depth: dict[int, int] = {}
    for nid in v_cand:
        d_prev = max((depth[c] for c in graph.node(nid).args if c in cand_set), default=-1)
        depth[nid] = d_prev + 1

    bonus: dict[int, int] = {}
    for nid in v_cand:
        op = graph.node(nid).op
        bonus[nid] = depth[nid] + (2 if op in _EXPENSIVE_OPS else 0)
    max_bonus = max(bonus.values(), default=0) + 1
    # Provably dominates any bonus sum across all n vertices: min sum(cap) => min |cut| first.
    scale = (n + 1) * max_bonus + 1
    inf_cap = (n + 1) * scale

    src = 2 * n
    snk = 2 * n + 1
    num_v = 2 * n + 2
    adj: list[list[int]] = [[] for _ in range(num_v)]
    cap: dict[tuple[int, int], int] = {}

    def _add_edge(u: int, v: int, c: int) -> None:
        if (u, v) in cap:
            cap[(u, v)] += c
            return
        adj[u].append(v)
        adj[v].append(u)
        cap[(u, v)] = c
        cap[(v, u)] = 0

    for nid in v_cand:
        i = idx_of[nid]
        u_in = 2 * i
        u_out = u_in + 1
        node_op = graph.node(nid).op
        c_node = inf_cap if node_op in _BOOL_OPS else (scale - bonus[nid])
        _add_edge(u_in, u_out, c_node)
        if nid in sources:
            _add_edge(src, u_in, inf_cap)
        if nid in frontier:
            _add_edge(u_out, snk, inf_cap)
        for ch in graph.node(nid).args:
            if ch in cand_set:
                ci = idx_of[ch]
                _add_edge(2 * ci + 1, u_in, inf_cap)

    # Edmonds-Karp BFS max-flow
    while True:
        parent = [-1] * num_v
        parent[src] = src
        q: deque[int] = deque([src])
        while q and parent[snk] == -1:
            u = q.popleft()
            for v in adj[u]:
                if parent[v] == -1 and cap[(u, v)] > 0:
                    parent[v] = u
                    if v == snk:
                        break
                    q.append(v)
        if parent[snk] == -1:
            break

        # Find bottleneck capacity
        push = inf_cap
        v = snk
        while v != src:
            u = parent[v]
            if cap[(u, v)] < push:
                push = cap[(u, v)]
            v = u
        # Augment along shortest path
        v = snk
        while v != src:
            u = parent[v]
            cap[(u, v)] -= push
            cap[(v, u)] += push
            v = u

    # Reachable vertices from src in residual graph define the exact min-cut
    seen = [False] * num_v
    seen[src] = True
    dq: deque[int] = deque([src])
    while dq:
        u = dq.popleft()
        for v in adj[u]:
            if not seen[v] and cap[(u, v)] > 0:
                seen[v] = True
                dq.append(v)

    cut_nodes = [
        nid
        for nid in v_cand
        if seen[2 * idx_of[nid]] and not seen[2 * idx_of[nid] + 1]
    ]
    return sorted(cut_nodes)


def _extract_coeffs_and_geom(
    graph: ScalarGraph,
    orig_ir: KernelIR,
) -> tuple[tuple[CoeffEvalSpec, ...], GeometryRequirements]:
    coeff_val_used: set[int] = set()
    coeff_grad_used: set[int] = set()
    needs_j = False
    needs_jinv = False
    needs_jdet = False
    needs_x = False
    needs_verts = False
    has_qdata_inv = False

    for node in graph.nodes:
        if node.op == OpKind.COEFF_VAL:
            coeff_val_used.add(int(node.meta[0]))
        elif node.op == OpKind.COEFF_GRAD:
            coeff_grad_used.add(int(node.meta[0]))
        elif node.op == OpKind.JACOBIAN:
            needs_j = True
        elif node.op == OpKind.JACOBIAN_INV:
            needs_jinv = True
        elif node.op == OpKind.JACOBIAN_DET:
            needs_jdet = True
        elif node.op == OpKind.SPATIAL_COORD:
            needs_x = True
        elif node.op == OpKind.CELL_VERTEX:
            needs_verts = True
        if node.dep == DependencyKind.QDATA_INVARIANT and not node.is_terminal:
            has_qdata_inv = True

    coeffs: list[CoeffEvalSpec] = []
    for ce in orig_ir.coeff_evals:
        nv = ce.coeff_index in coeff_val_used
        ng = ce.coeff_index in coeff_grad_used
        if nv or ng:
            coeffs.append(
                CoeffEvalSpec(
                    coeff_index=ce.coeff_index,
                    is_action_coeff=ce.is_action_coeff,
                    num_components=ce.num_components,
                    needs_value=nv,
                    needs_grad=ng,
                    table=ce.table,
                )
            )

    geom = GeometryRequirements(
        needs_jacobian=needs_j,
        needs_jacobian_inv=needs_jinv,
        needs_jacobian_det=needs_jdet,
        needs_spatial_coord=needs_x,
        needs_cell_vertices=needs_verts,
        is_affine=orig_ir.geometry.is_affine,
        can_precompute_qdata=(has_qdata_inv or not orig_ir.geometry.is_affine),
    )
    return tuple(coeffs), geom


def _scalar_bytes_from_ir(ir: KernelIR) -> int:
    # Infer scalar byte size from original min_bytes_per_cell when available (default FP64).
    dofmap_bytes = 0 if ir.test_table is None else (4 * ir.test_table.scalar_num_dofs)
    scalar_elems = (
        ir.gdim * ir.coord_table.scalar_num_dofs
        + sum(ce.table.num_dofs for ce in ir.coeff_evals)
        + (0 if ir.test_table is None else ir.test_table.num_dofs)
    )
    if scalar_elems > 0 and ir.min_bytes_per_cell >= dofmap_bytes + 4 * scalar_elems:
        b = (ir.min_bytes_per_cell - dofmap_bytes) // scalar_elems
        if b in (4, 8):
            return b
    return 8


def split_jacobian_qdata(
    ir: KernelIR,
    *,
    qdata_layout: QDataLayout = QDataLayout.QPOINT_SOA,
) -> SplitQDataIR | None:
    """Partition an ``action`` cell ``KernelIR`` into frozen-coefficient setup & lean action IRs.

    Returns ``None`` when caching is inapplicable (non-action mode, facet integrals, or no
    frozen non-action coefficients — leaving linear constant-coefficient forms untouched).
    """
    if ir.mode != "action" or ir.integral_type != "cell":
        return None
    action_coeffs = [ce.coeff_index for ce in ir.coeff_evals if ce.is_action_coeff]
    frozen_coeffs = {ce.coeff_index for ce in ir.coeff_evals if not ce.is_action_coeff}
    if not action_coeffs or not frozen_coeffs:
        return None
    action_coeff_idx = action_coeffs[0]

    graph = ir.qpoint_graph
    n_nodes = len(graph.nodes)
    dep_action = [False] * n_nodes
    dep_frozen = [False] * n_nodes

    for node in graph.nodes:
        if node.op in (OpKind.COEFF_VAL, OpKind.COEFF_GRAD):
            ci = int(node.meta[0])
            if ci == action_coeff_idx:
                dep_action[node.id] = True
            elif ci in frozen_coeffs:
                dep_frozen[node.id] = True
        elif not node.is_terminal:
            dep_action[node.id] = any(dep_action[c] for c in node.args)
            dep_frozen[node.id] = any(dep_frozen[c] for c in node.args)

    # Strictly restrict cut candidates to frozen-coeff-dependent nodes independent of action x:
    # straight-sided mesh geometry-only nodes are NEVER pulled into qdata.
    v_cand = [n.id for n in graph.nodes if dep_frozen[n.id] and not dep_action[n.id]]
    if not v_cand:
        return None
    cand_set = set(v_cand)
    sources = {
        nid
        for nid in v_cand
        if graph.node(nid).op in (OpKind.COEFF_VAL, OpKind.COEFF_GRAD)
    }
    root_set = set(ir.output_roots)
    frontier: set[int] = set(root_set & cand_set)
    for node in graph.nodes:
        if node.id not in cand_set:
            for ch in node.args:
                if ch in cand_set:
                    frontier.add(ch)

    cut_nodes = _edmonds_karp_min_vertex_cut(graph, v_cand, sources, frontier)
    if not cut_nodes:
        return None

    slot_of = {nid: slot for slot, nid in enumerate(cut_nodes)}
    scalar_bytes = _scalar_bytes_from_ir(ir)
    n_q = ir.quadrature.num_points
    n_slots = len(cut_nodes)

    # 1. Build setup_ir evaluating cut_nodes into qdata buffer
    setup_graph, setup_roots = prune_graph(graph, tuple(cut_nodes))
    setup_coeffs, setup_geom = _extract_coeffs_and_geom(setup_graph, ir)
    setup_b_flops = sum(
        ce.num_components * _estimate_eval_flops(ce.table, n_q, ce.needs_value, ce.needs_grad)
        for ce in setup_coeffs
    )
    setup_geom_flops = _estimate_geometry_flops(setup_geom, ir.coord_table, n_q)
    setup_d_flops = n_q * estimate_graph_flops(setup_graph)
    setup_bytes = (
        scalar_bytes * ir.gdim * ir.coord_table.scalar_num_dofs
        + sum(scalar_bytes * ce.table.num_dofs for ce in setup_coeffs)
        + scalar_bytes * n_q * n_slots
    )
    setup_ir = KernelIR(
        name=f"{ir.name}_qdata_setup",
        mode="qdata_setup",
        integral_type=ir.integral_type,
        cell_type=ir.cell_type,
        tdim=ir.tdim,
        gdim=ir.gdim,
        quadrature=ir.quadrature,
        test_table=None,
        coord_table=ir.coord_table,
        coeff_evals=setup_coeffs,
        num_constants=ir.num_constants,
        geometry=setup_geom,
        qpoint_graph=setup_graph,
        fluxes=(),
        diagonal_terms=(),
        flops_per_cell=setup_b_flops + setup_geom_flops + setup_d_flops,
        min_bytes_per_cell=setup_bytes,
        scalar_root=None,
        subdomain_id=ir.subdomain_id,
        num_qdata_slots=n_slots,
        qdata_roots=setup_roots,
        qdata_layout=qdata_layout,
        use_active_cells=ir.use_active_cells,
    )

    # 2. Build action_ir replacing cut_nodes with QDATA_LOAD terminals
    raw_action = ScalarGraph()
    memo: dict[int, int] = {}

    def _rebuild(old_id: int) -> int:
        if old_id in memo:
            return memo[old_id]
        node = graph.node(old_id)
        if old_id in slot_of:
            new_id = raw_action.terminal(
                OpKind.QDATA_LOAD,
                (slot_of[old_id],),
                DependencyKind.QDATA_INVARIANT,
                side=node.side,
            )
        elif node.op == OpKind.LITERAL:
            assert node.value is not None
            new_id = raw_action.literal(node.value)
        elif node.is_terminal:
            new_id = raw_action.terminal(node.op, node.meta, node.dep, side=node.side)
        else:
            new_args = tuple(_rebuild(c) for c in node.args)
            new_id = raw_action.op(node.op, *new_args)
        memo[old_id] = new_id
        return new_id

    remapped_roots = tuple(_rebuild(f.node_id) for f in ir.fluxes)
    action_graph, pruned_flux_roots = prune_graph(raw_action, remapped_roots)
    new_fluxes = tuple(
        TestFluxSpec(component=f.component, deriv_axis=f.deriv_axis, node_id=nid, side=f.side)
        for f, nid in zip(ir.fluxes, pruned_flux_roots, strict=True)
    )
    action_coeffs_tuple, action_geom = _extract_coeffs_and_geom(action_graph, ir)
    act_b_flops = sum(
        ce.num_components * _estimate_eval_flops(ce.table, n_q, ce.needs_value, ce.needs_grad)
        for ce in action_coeffs_tuple
    )
    act_geom_flops = _estimate_geometry_flops(action_geom, ir.coord_table, n_q)
    act_d_flops = n_q * estimate_graph_flops(action_graph)
    assert ir.test_table is not None
    test_needs_val = any(f.deriv_axis is None for f in new_fluxes)
    test_needs_grad = any(f.deriv_axis is not None for f in new_fluxes)
    act_bt_flops = ir.test_table.block_size * _estimate_eval_flops(
        ir.test_table, n_q, test_needs_val, test_needs_grad
    )
    act_bytes = (
        4 * ir.test_table.scalar_num_dofs
        + scalar_bytes * ir.gdim * ir.coord_table.scalar_num_dofs
        + sum(scalar_bytes * ce.table.num_dofs for ce in action_coeffs_tuple)
        + scalar_bytes * ir.test_table.num_dofs
        + scalar_bytes * n_q * n_slots
    )
    action_ir = KernelIR(
        name=f"{ir.name}_qdata",
        mode="action",
        integral_type=ir.integral_type,
        cell_type=ir.cell_type,
        tdim=ir.tdim,
        gdim=ir.gdim,
        quadrature=ir.quadrature,
        test_table=ir.test_table,
        coord_table=ir.coord_table,
        coeff_evals=action_coeffs_tuple,
        num_constants=ir.num_constants,
        geometry=action_geom,
        qpoint_graph=action_graph,
        fluxes=new_fluxes,
        diagonal_terms=(),
        flops_per_cell=act_b_flops + act_geom_flops + act_d_flops + act_bt_flops,
        min_bytes_per_cell=act_bytes,
        scalar_root=None,
        subdomain_id=ir.subdomain_id,
        num_qdata_slots=n_slots,
        qdata_roots=(),
        qdata_layout=qdata_layout,
        use_active_cells=ir.use_active_cells,
    )
    return SplitQDataIR(setup_ir=setup_ir, action_ir=action_ir, num_slots=n_slots)
