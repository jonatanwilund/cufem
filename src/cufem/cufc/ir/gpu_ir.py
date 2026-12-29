"""Five-stage fused GPU Intermediate Representation (G -> B -> D -> B^T -> G^T)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import basix

from cufem.cufc.frontend.basix_tables import (
    ElementTable,
    FacetElementTable,
    FacetQuadratureRule,
    QuadratureRule,
    build_facet_quadrature_rule,
    build_quadrature_rule,
    tabulate_element,
    tabulate_element_on_facets,
)
from cufem.cufc.frontend.ufl_analysis import FormMode, FormSpec, SubdomainId
from cufem.cufc.ir.diagonal import DiagonalTermSpec, extract_diagonal_terms
from cufem.cufc.ir.graph import (
    DependencyKind,
    OpKind,
    ScalarGraph,
    build_scalar_graph,
    differentiate_wrt_terminal,
    estimate_graph_flops,
    prune_graph,
)


class MemorySpace(Enum):
    """Explicit CUDA memory hierarchy target for an IR buffer or table."""

    REGISTER = "register"
    SHARED = "shared"
    CONSTANT = "constant"
    GLOBAL = "global"


class ParallelAxis(Enum):
    """Parallelism axis mapped onto CUDA grid/block/warp/thread dimensions."""

    CELL = "cell"
    QPOINT = "qpoint"
    DOF = "dof"
    COMPONENT = "component"


class QDataLayout(Enum):
    """Global memory layout for cached quadrature-point linearization buffers."""

    CELL_SOA = "cell_soa"  # (slot, q, cell): coalesced for ONE_THREAD_PER_CELL
    QPOINT_SOA = "qpoint_soa"  # (slot, cell, q): coalesced for cooperative / sum-fact


@dataclass(frozen=True, slots=True)
class CoeffEvalSpec:
    """Describes how a UFL Coefficient is gathered (G) and evaluated (B) on each cell."""

    coeff_index: int
    is_action_coeff: bool
    num_components: int
    needs_value: bool
    needs_grad: bool
    table: ElementTable


@dataclass(frozen=True, slots=True)
class TestFluxSpec:
    """Quadrature-point flux contracted against a test basis value or reference derivative."""

    component: int
    deriv_axis: int | None  # None -> basis value phi_i, 0..tdim-1 -> d(phi_i)/d(x_hat_d)
    node_id: int  # Root node ID inside KernelIR.qpoint_graph
    side: int = 0  # 0 = cell / exterior / '+' side, 1 = '-' side (interior facet)


@dataclass(frozen=True, slots=True)
class GeometryRequirements:
    """Geometric quantities required by the quadrature-point physics DAG."""

    needs_jacobian: bool
    needs_jacobian_inv: bool
    needs_jacobian_det: bool
    needs_spatial_coord: bool
    is_affine: bool
    can_precompute_qdata: bool
    needs_cell_vertices: bool = False


@dataclass(frozen=True, slots=True)
class KernelIR:
    """Complete 5-stage fused GPU-IR for one matrix-free finite element integral kernel."""

    name: str
    mode: FormMode
    integral_type: str
    cell_type: basix.CellType
    tdim: int
    gdim: int
    quadrature: QuadratureRule
    test_table: ElementTable | None
    coord_table: ElementTable
    coeff_evals: tuple[CoeffEvalSpec, ...]
    num_constants: int
    geometry: GeometryRequirements
    qpoint_graph: ScalarGraph
    fluxes: tuple[TestFluxSpec, ...]
    diagonal_terms: tuple[DiagonalTermSpec, ...]
    flops_per_cell: int
    min_bytes_per_cell: int
    scalar_root: int | None = None
    subdomain_id: SubdomainId = "everywhere"
    facet_quadrature: FacetQuadratureRule | None = None
    facet_test_table: FacetElementTable | None = None
    facet_coord_table: FacetElementTable | None = None
    facet_coeff_tables: tuple[tuple[int, FacetElementTable], ...] = ()
    num_qdata_slots: int = 0
    qdata_roots: tuple[int, ...] = ()
    qdata_layout: QDataLayout = QDataLayout.QPOINT_SOA
    use_active_cells: bool = False
    scalar_bytes: int = 8

    @property
    def uses_active_cells(self) -> bool:
        """True when kernel takes ``(num_active_cells, active_cells)`` index indirection."""
        return self.subdomain_id != "everywhere" or self.use_active_cells

    @property
    def output_roots(self) -> tuple[int, ...]:
        """Root node IDs inside ``qpoint_graph`` that must be computed per quadrature point."""
        if self.mode == "scalar":
            return (self.scalar_root,) if self.scalar_root is not None else ()
        if self.mode == "qdata_setup":
            return self.qdata_roots
        if self.mode in ("diagonal", "block_diagonal"):
            return tuple(t.node_id for t in self.diagonal_terms)
        return tuple(f.node_id for f in self.fluxes)

    @property
    def arithmetic_intensity(self) -> float:
        """Optimistic analytical arithmetic intensity (FLOPs / byte) per cell."""
        if self.min_bytes_per_cell <= 0:
            return 0.0
        return self.flops_per_cell / float(self.min_bytes_per_cell)


def _extract_test_fluxes(
    graph: ScalarGraph,
    root_id: int,
) -> tuple[ScalarGraph, tuple[TestFluxSpec, ...]]:
    """Factor a rank-1 scalar DAG into pruned quadrature-point test fluxes."""
    test_terms: list[tuple[int, int, int | None, int]] = []
    for node in graph.nodes:
        if node.op == OpKind.ARG_VAL and int(node.meta[0]) == 0:
            test_terms.append((node.side, int(node.meta[1]), None, node.id))
        elif node.op == OpKind.ARG_GRAD and int(node.meta[0]) == 0:
            test_terms.append((node.side, int(node.meta[1]), int(node.meta[2]), node.id))

    test_terms.sort(key=lambda item: (item[0], item[1], -1 if item[2] is None else item[2]))

    active: list[tuple[int, int, int | None, int]] = []
    for side, comp, axis, tid in test_terms:
        flux_id = differentiate_wrt_terminal(graph, root_id, tid)
        if not graph.is_zero(flux_id):
            active.append((side, comp, axis, flux_id))

    raw_roots = tuple(item[3] for item in active)
    pruned_graph, new_roots = prune_graph(graph, raw_roots)
    fluxes = tuple(
        TestFluxSpec(component=comp, deriv_axis=axis, node_id=nid, side=side)
        for (side, comp, axis, _), nid in zip(active, new_roots, strict=True)
    )
    return pruned_graph, fluxes


def _estimate_eval_flops(table: ElementTable, n_q: int, needs_val: bool, needs_grad: bool) -> int:
    """Estimate FLOPs for one scalar-component basis evaluation or integration."""
    if not needs_val and not needs_grad:
        return 0
    tp = table.tensor_product
    if tp is not None:
        # Sum-factorization: dim 1D sweeps of (2 * n_q1d * n_dof1d) per slice.
        # Approximate with standard hex/quad 1D contraction cost O(d * q^d * (p + 1)).
        dim = tp.dim
        q1 = tp.num_q1d[0]
        p1 = tp.num_dofs_1d[0]
        # Forward interpolation B*u (skipped if collocated identity) + gradient sweeps
        interp_flops = 0 if tp.is_collocated_identity else 2 * dim * (q1**dim) * p1
        grad_flops = (2 * dim * (q1**dim) * q1) if needs_grad else 0
        return interp_flops + grad_flops

    # Standard ND matrix-vector contraction
    ops = (1 if needs_val else 0) + (len(table.derivatives) if needs_grad else 0)
    return 2 * ops * n_q * table.scalar_num_dofs


def _estimate_geometry_flops(
    geom: GeometryRequirements,
    coord_table: ElementTable,
    n_q: int,
) -> int:
    if not (geom.needs_jacobian or geom.needs_jacobian_inv or geom.needs_jacobian_det):
        return 0
    tdim = len(coord_table.derivatives)
    n_evals = 1 if geom.is_affine else n_q
    # Evaluating J from vertex coords + inverting/detJ
    jac_flops = 2 * tdim * tdim * coord_table.scalar_num_dofs
    needs_inv = geom.needs_jacobian_inv or geom.needs_jacobian_det
    inv_flops = {1: 2, 2: 10, 3: 45}.get(tdim, 45) if needs_inv else 0
    return n_evals * (jac_flops + inv_flops)


def lower_integral_to_ir(
    form_spec: FormSpec,
    integral_index: int = 0,
    *,
    name: str | None = None,
    scalar_bytes: int = 8,
) -> KernelIR:
    """Lower a single preprocessed UFL integral from ``form_spec`` into a fused ``KernelIR``."""
    integral = form_spec.integrals[integral_index]
    if integral.integral_type not in ("cell", "exterior_facet", "interior_facet"):
        raise NotImplementedError(
            f"Unsupported integral type for GPU-IR: {integral.integral_type!r}."
        )

    is_facet = integral.integral_type in ("exterior_facet", "interior_facet")
    quad = build_quadrature_rule(
        form_spec.cell_type,
        integral.quadrature_degree,
        integral.quadrature_rule,
    )
    is_scalar = form_spec.mode == "scalar"
    test_table: ElementTable | None = None
    if not is_scalar:
        test_arg = form_spec.arguments[0]
        test_table = tabulate_element(test_arg.ufl_element(), quad)
    coord_table = tabulate_element(form_spec.coordinate_element, quad)

    facet_quad: FacetQuadratureRule | None = None
    facet_test_table: FacetElementTable | None = None
    facet_coord_table: FacetElementTable | None = None
    if is_facet:
        facet_quad = build_facet_quadrature_rule(
            form_spec.cell_type,
            integral.quadrature_degree,
            integral.quadrature_rule,
        )
        if not is_scalar:
            facet_test_table = tabulate_element_on_facets(
                form_spec.arguments[0].ufl_element(), facet_quad
            )
        facet_coord_table = tabulate_element_on_facets(form_spec.coordinate_element, facet_quad)

    raw_graph, root_id = build_scalar_graph(
        integral.integrand, form_spec, scalar_bytes=scalar_bytes
    )

    scalar_root: int | None = None
    if is_scalar:
        qpoint_graph, (scalar_root,) = prune_graph(raw_graph, (root_id,))
        fluxes: tuple[TestFluxSpec, ...] = ()
        diagonal_terms: tuple[DiagonalTermSpec, ...] = ()
    elif form_spec.mode in ("diagonal", "block_diagonal"):
        assert test_table is not None
        qpoint_graph, diagonal_terms = extract_diagonal_terms(
            raw_graph,
            root_id,
            block_diagonal=(form_spec.mode == "block_diagonal"),
            block_size=test_table.block_size,
        )
        fluxes = ()
    else:
        qpoint_graph, fluxes = _extract_test_fluxes(raw_graph, root_id)
        diagonal_terms = ()

    # Verify all Argument terminals were factored out cleanly.
    leftover_args = qpoint_graph.find_terminals(OpKind.ARG_VAL) + qpoint_graph.find_terminals(
        OpKind.ARG_GRAD
    )
    if leftover_args:
        raise RuntimeError(
            f"Unfactored Argument terminals remain in qpoint_graph: {leftover_args}"
        )

    # Collect required coefficients and their value/gradient usage.
    coeff_val_used: set[int] = set()
    coeff_grad_used: set[int] = set()
    needs_j = False
    needs_jinv = False
    needs_jdet = False
    needs_x = False
    needs_verts = False
    has_qdata_invariant = False

    for node in qpoint_graph.nodes:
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

        if (
            node.dep == DependencyKind.QDATA_INVARIANT
            and not node.is_terminal
        ):
            has_qdata_invariant = True

    used_coeffs = sorted(coeff_val_used | coeff_grad_used)
    coeff_evals: list[CoeffEvalSpec] = []
    facet_coeff_tables_list: list[tuple[int, FacetElementTable]] = []
    for c_idx in used_coeffs:
        coeff = form_spec.coefficients[c_idx]
        c_table = tabulate_element(coeff.ufl_element(), quad)
        n_comp = int(c_table.block_size)
        coeff_evals.append(
            CoeffEvalSpec(
                coeff_index=c_idx,
                is_action_coeff=(form_spec.action_coefficient_index == c_idx),
                num_components=n_comp,
                needs_value=(c_idx in coeff_val_used),
                needs_grad=(c_idx in coeff_grad_used),
                table=c_table,
            )
        )
        if is_facet and facet_quad is not None:
            facet_coeff_tables_list.append(
                (c_idx, tabulate_element_on_facets(coeff.ufl_element(), facet_quad))
            )

    geometry = GeometryRequirements(
        needs_jacobian=needs_j,
        needs_jacobian_inv=needs_jinv,
        needs_jacobian_det=needs_jdet,
        needs_spatial_coord=needs_x,
        needs_cell_vertices=needs_verts,
        is_affine=form_spec.is_affine,
        can_precompute_qdata=(has_qdata_invariant or not form_spec.is_affine),
    )

    # Analytical FLOPs per cell: Stage B + Geometry + Stage D + Stage B^T
    n_q = quad.num_points
    b_flops = sum(
        ce.num_components * _estimate_eval_flops(ce.table, n_q, ce.needs_value, ce.needs_grad)
        for ce in coeff_evals
    )
    geom_flops = _estimate_geometry_flops(geometry, coord_table, n_q)
    d_flops = n_q * estimate_graph_flops(qpoint_graph)

    if is_scalar:
        bt_flops = n_q
    elif form_spec.mode in ("diagonal", "block_diagonal"):
        assert test_table is not None
        bt_flops = 3 * n_q * test_table.scalar_num_dofs * len(diagonal_terms)
    else:
        assert test_table is not None
        test_needs_val = any(f.deriv_axis is None for f in fluxes)
        test_needs_grad = any(f.deriv_axis is not None for f in fluxes)
        bt_flops = test_table.block_size * _estimate_eval_flops(
            test_table, n_q, test_needs_val, test_needs_grad
        )

    flops_per_cell = b_flops + geom_flops + d_flops + bt_flops

    # Analytical minimum global memory bytes per cell (read x + coeffs + coords + dofmap, write y)
    # Using 4-byte int32 dofmap entries and `scalar_bytes` per scalar DOF.
    dofmap_bytes = 0 if test_table is None else (4 * test_table.scalar_num_dofs)
    coord_bytes = scalar_bytes * form_spec.geometric_dimension * coord_table.scalar_num_dofs
    coeff_bytes = sum(scalar_bytes * ce.table.num_dofs for ce in coeff_evals)
    out_bytes = 0 if test_table is None else (scalar_bytes * test_table.num_dofs)
    min_bytes_per_cell = dofmap_bytes + coord_bytes + coeff_bytes + out_bytes

    type_tag = (
        ""
        if integral.integral_type == "cell"
        else f"_{integral.integral_type}"
    )
    sd_tag = (
        ""
        if integral.subdomain_id == "everywhere"
        else "_sd" + "_".join(str(t) for t in integral.subdomain_id)
    )
    deg_tag = f"q{quad.degree}" if test_table is None else f"p{test_table.degree}"
    kernel_name = (
        name or f"cufc_{form_spec.mode}{type_tag}{sd_tag}_{form_spec.cell_name}_{deg_tag}"
    )

    return KernelIR(
        name=kernel_name,
        mode=form_spec.mode,
        integral_type=integral.integral_type,
        cell_type=form_spec.cell_type,
        tdim=form_spec.topological_dimension,
        gdim=form_spec.geometric_dimension,
        quadrature=quad,
        test_table=test_table,
        coord_table=coord_table,
        coeff_evals=tuple(coeff_evals),
        num_constants=len(form_spec.constants),
        geometry=geometry,
        qpoint_graph=qpoint_graph,
        fluxes=fluxes,
        diagonal_terms=diagonal_terms,
        flops_per_cell=flops_per_cell,
        min_bytes_per_cell=min_bytes_per_cell,
        scalar_root=scalar_root,
        subdomain_id=integral.subdomain_id,
        facet_quadrature=facet_quad,
        facet_test_table=facet_test_table,
        facet_coord_table=facet_coord_table,
        facet_coeff_tables=tuple(facet_coeff_tables_list),
        scalar_bytes=scalar_bytes,
    )
