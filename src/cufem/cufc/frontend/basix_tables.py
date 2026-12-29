"""Basix quadrature rules, basis tabulations, and 1D tensor-product factor extraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import basix
import basix.ufl
import numpy as np
import numpy.typing as npt

from cufem.cufc.frontend.ufl_analysis import is_tensor_product_cell

_ZERO_CLAMP_ATOL = 1e-14

_QUADRATURE_TYPE_MAP: dict[str, basix.QuadratureType] = {
    "default": basix.QuadratureType.default,
    "gl": basix.QuadratureType.gauss_jacobi,
    "gauss_jacobi": basix.QuadratureType.gauss_jacobi,
    "gll": basix.QuadratureType.gll,
    "xiao_gimbutas": basix.QuadratureType.xiao_gimbutas,
}

_TENSOR_PRODUCT_RULES: frozenset[str] = frozenset({"default", "gl", "gauss_jacobi", "gll"})


def _clamp_zeros(arr: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    out = np.array(arr, dtype=np.float64, copy=True)
    out[np.abs(out) < _ZERO_CLAMP_ATOL] = 0.0
    return out


def _cell_tdim(cell_type: basix.CellType) -> int:
    dims = {
        basix.CellType.point: 0,
        basix.CellType.interval: 1,
        basix.CellType.triangle: 2,
        basix.CellType.quadrilateral: 2,
        basix.CellType.tetrahedron: 3,
        basix.CellType.hexahedron: 3,
        basix.CellType.prism: 3,
        basix.CellType.pyramid: 3,
    }
    return dims[cell_type]


@dataclass(frozen=True, slots=True)
class QuadratureRule:
    """Reference-cell quadrature points, weights, and optional 1D tensor-product factors."""

    cell_type: basix.CellType
    degree: int
    rule_name: str
    points: npt.NDArray[np.float64]  # shape (n_points, tdim)
    weights: npt.NDArray[np.float64]  # shape (n_points,)
    is_tensor_product: bool
    points_1d: tuple[npt.NDArray[np.float64], ...] | None = None
    weights_1d: tuple[npt.NDArray[np.float64], ...] | None = None

    @property
    def num_points(self) -> int:
        return int(self.weights.shape[0])

    @property
    def topological_dimension(self) -> int:
        return int(self.points.shape[1])


@dataclass(frozen=True, slots=True)
class TensorProductTable:
    """1D factorized basis/derivative tables for GPU sum-factorization on quads and hexes."""

    dim: int
    basis_1d: tuple[npt.NDArray[np.float64], ...]  # each (n_q1d, n_dof1d)
    deriv_1d: tuple[npt.NDArray[np.float64], ...]  # each (n_q1d, n_dof1d)
    dof_permutation: npt.NDArray[np.int32] | None
    is_collocated_identity: bool

    @property
    def num_q1d(self) -> tuple[int, ...]:
        return tuple(int(b.shape[0]) for b in self.basis_1d)

    @property
    def num_dofs_1d(self) -> tuple[int, ...]:
        return tuple(int(b.shape[1]) for b in self.basis_1d)


@dataclass(frozen=True, slots=True)
class ElementTable:
    """Reference-cell finite element basis and first-derivative tables at quadrature points."""

    cell_type: basix.CellType
    degree: int
    num_dofs: int
    scalar_num_dofs: int
    block_size: int
    value_shape: tuple[int, ...]
    values: npt.NDArray[np.float64]  # (n_points, scalar_num_dofs) or (n_points, num_dofs, vsize)
    derivatives: npt.NDArray[np.float64]  # (tdim, n_points, scalar_num_dofs[, vsize])
    is_discontinuous: bool
    tensor_product: TensorProductTable | None = None


def build_quadrature_rule(
    cell_type: basix.CellType,
    degree: int,
    rule_name: str = "default",
) -> QuadratureRule:
    """Construct a Basix quadrature rule for ``cell_type`` of exactness ``degree``.

    For tensor-product cells (``quadrilateral``, ``hexahedron``) and tensor-product rules
    (``"default"``, ``"gl"``, ``"gauss_jacobi"``, ``"gll"``), constructs the exact
    lexicographic Cartesian product of 1D interval rules so quadrature indices align with
    Kronecker-product sum factorization ``B_x ⊗ B_y (⊗ B_z)``.
    """
    if degree < 0:
        raise ValueError(f"Quadrature degree must be non-negative, got {degree}.")

    norm_rule = rule_name.lower()
    if norm_rule not in _QUADRATURE_TYPE_MAP:
        raise ValueError(
            f"Unsupported quadrature rule {rule_name!r}. "
            f"Supported: {sorted(_QUADRATURE_TYPE_MAP)}."
        )
    qtype = _QUADRATURE_TYPE_MAP[norm_rule]

    if is_tensor_product_cell(cell_type) and norm_rule in _TENSOR_PRODUCT_RULES:
        dim = _cell_tdim(cell_type)
        # On intervals, default maps to Gauss-Legendre (gauss_jacobi)
        qtype_1d = basix.QuadratureType.gauss_jacobi if norm_rule == "default" else qtype
        pts_1d_raw, wts_1d_raw = basix.make_quadrature(
            basix.CellType.interval, max(degree, 1), qtype_1d
        )
        pts_1d = _clamp_zeros(np.asarray(pts_1d_raw, dtype=np.float64)[:, 0])
        wts_1d = _clamp_zeros(np.asarray(wts_1d_raw, dtype=np.float64))

        grids = np.meshgrid(*([pts_1d] * dim), indexing="ij")
        points_nd = np.stack([g.ravel() for g in grids], axis=-1)

        w_grids = np.meshgrid(*([wts_1d] * dim), indexing="ij")
        weights_nd = np.ones_like(w_grids[0].ravel(), dtype=np.float64)
        for wg in w_grids:
            weights_nd *= wg.ravel()

        return QuadratureRule(
            cell_type=cell_type,
            degree=degree,
            rule_name=norm_rule,
            points=_clamp_zeros(points_nd),
            weights=_clamp_zeros(weights_nd),
            is_tensor_product=True,
            points_1d=tuple(pts_1d.copy() for _ in range(dim)),
            weights_1d=tuple(wts_1d.copy() for _ in range(dim)),
        )

    pts, wts = basix.make_quadrature(cell_type, max(degree, 1), qtype)
    return QuadratureRule(
        cell_type=cell_type,
        degree=degree,
        rule_name=norm_rule,
        points=_clamp_zeros(np.asarray(pts, dtype=np.float64)),
        weights=_clamp_zeros(np.asarray(wts, dtype=np.float64)),
        is_tensor_product=False,
        points_1d=None,
        weights_1d=None,
    )


def extract_basix_element(
    element: Any,
) -> tuple[basix.finite_element.FiniteElement, int, tuple[int, ...]]:
    """Unwrap a Basix or ``basix.ufl`` element into ``(basix_element, block_size, value_shape)``.

    Raises ``TypeError`` for mixed elements (split those first with ``extract_block_forms``).
    """
    if isinstance(element, basix.finite_element.FiniteElement):
        vshape = tuple(int(s) for s in element.value_shape)
        return element, 1, vshape

    if isinstance(element, basix.ufl._MixedElement):
        raise TypeError(
            "extract_basix_element does not accept a mixed element directly; "
            "extract sub-elements or call extract_block_forms() first."
        )

    if isinstance(element, basix.ufl._BlockedElement):
        sub_el = element._sub_element
        inner_be, inner_bs, _ = extract_basix_element(sub_el)
        bs = int(element.block_size) * inner_bs
        vshape = tuple(int(s) for s in element.reference_value_shape)
        return inner_be, bs, vshape

    if isinstance(element, basix.ufl._BasixElement):
        be = element.basix_element
        vshape = tuple(int(s) for s in element.reference_value_shape)
        return be, 1, vshape

    raise TypeError(f"Unsupported finite element type: {type(element)!r}")


def extract_tp_1d_factors(
    be: basix.finite_element.FiniteElement,
) -> tuple[tuple[Any, ...], npt.NDArray[np.int32] | None] | None:
    """Return ``(factors_1d, dof_permutation)`` for tensor-product scalar Basix elements.

    ``dof_permutation`` maps lexicographic tensor-product DOF indices to ``be``'s native
    DOF ordering (or ``None`` if ``be`` already uses tensor-product ordering). Returns
    ``None`` for non-tensor-product cells, non-scalar value sizes, or non-factorizable
    elements.
    """
    if not is_tensor_product_cell(be.cell_type) or be.value_size != 1:
        return None

    dim = _cell_tdim(be.cell_type)
    dof_perm: npt.NDArray[np.int32] | None = None

    if be.has_tensor_product_factorisation:
        tp_el = be
    else:
        # Attempt to construct companion tensor-product element and derive DOF permutation.
        try:
            tp_el = basix.create_tp_element(
                be.family,
                be.cell_type,
                be.degree,
                be.lagrange_variant,
                be.dpc_variant,
                be.discontinuous,
            )
        except Exception:
            return None
        if not tp_el.has_tensor_product_factorisation or tp_el.dim != be.dim:
            return None

        # Evaluate original element at TP element's dual points to recover permutation.
        tp_pts = np.asarray(tp_el.points, dtype=np.float64)
        perm_mat = np.asarray(be.tabulate(0, tp_pts), dtype=np.float64)[0, :, :, 0]
        perm_candidate = np.argmax(np.abs(perm_mat), axis=1).astype(np.int32)
        if len(set(perm_candidate.tolist())) != tp_el.dim:
            return None
        if not np.allclose(perm_mat[np.arange(tp_el.dim), perm_candidate], 1.0, atol=1e-11):
            return None
        dof_perm = perm_candidate

    tp_rep = tp_el.get_tensor_product_representation()
    if len(tp_rep) != 1 or len(tp_rep[0]) != dim:
        return None
    return tuple(tp_rep[0]), dof_perm


def _try_extract_tensor_product(
    be: basix.finite_element.FiniteElement,
    quadrature: QuadratureRule,
) -> TensorProductTable | None:
    """Extract 1D tensor-product basis tables and optional std→TP DOF permutation."""
    if not quadrature.is_tensor_product or quadrature.points_1d is None:
        return None
    tp_info = extract_tp_1d_factors(be)
    if tp_info is None:
        return None
    factors_1d, dof_perm = tp_info
    dim = len(factors_1d)

    basis_1d_list: list[npt.NDArray[np.float64]] = []
    deriv_1d_list: list[npt.NDArray[np.float64]] = []
    for axis in range(dim):
        pts_axis = quadrature.points_1d[axis][:, np.newaxis]
        tab_1d = np.asarray(factors_1d[axis].tabulate(1, pts_axis), dtype=np.float64)[:, :, :, 0]
        basis_1d_list.append(_clamp_zeros(tab_1d[0]))
        deriv_1d_list.append(_clamp_zeros(tab_1d[1]))

    # Verify Kronecker product matches ND tabulation (guards against unexpected basis variants).
    kron_val: npt.NDArray[np.float64] = basis_1d_list[0]
    for axis in range(1, dim):
        kron_val = np.asarray(np.kron(kron_val, basis_1d_list[axis]), dtype=np.float64)
    nd_tab = np.asarray(be.tabulate(0, quadrature.points), dtype=np.float64)[0, :, :, 0]
    nd_tab_ordered = nd_tab[:, dof_perm] if dof_perm is not None else nd_tab
    if not np.allclose(nd_tab_ordered, kron_val, atol=1e-11):
        return None

    is_identity = all(
        b.shape[0] == b.shape[1] and np.allclose(b, np.eye(b.shape[0]), atol=1e-12)
        for b in basis_1d_list
    )

    return TensorProductTable(
        dim=dim,
        basis_1d=tuple(basis_1d_list),
        deriv_1d=tuple(deriv_1d_list),
        dof_permutation=dof_perm,
        is_collocated_identity=is_identity,
    )


def tabulate_element(
    element: Any,
    quadrature: QuadratureRule,
    *,
    extract_tp: bool = True,
) -> ElementTable:
    """Tabulate reference basis values and first derivatives of ``element`` at ``quadrature``.

    For tensor-product cells (quadrilaterals and hexahedra) with tensor-product quadrature,
    also extracts 1D sum-factorization tables, optional std→TP DOF permutation, and detects
    collocated GLL identity interpolation (``B == I``).
    """
    be, block_size, value_shape = extract_basix_element(element)
    if be.cell_type != quadrature.cell_type:
        raise ValueError(
            f"Element cell type ({be.cell_type}) does not match "
            f"quadrature ({quadrature.cell_type})."
        )

    tdim = _cell_tdim(be.cell_type)
    raw = np.asarray(be.tabulate(1, quadrature.points), dtype=np.float64)

    if be.value_size == 1:
        values = _clamp_zeros(raw[0, :, :, 0])
        derivs = _clamp_zeros(raw[1 : 1 + tdim, :, :, 0])
    else:
        values = _clamp_zeros(raw[0])
        derivs = _clamp_zeros(raw[1 : 1 + tdim])

    tp_table = _try_extract_tensor_product(be, quadrature) if extract_tp else None

    scalar_num_dofs = int(be.dim)
    return ElementTable(
        cell_type=be.cell_type,
        degree=int(be.degree),
        num_dofs=scalar_num_dofs * block_size,
        scalar_num_dofs=scalar_num_dofs,
        block_size=block_size,
        value_shape=value_shape,
        values=values,
        derivatives=derivs,
        is_discontinuous=bool(be.discontinuous),
        tensor_product=tp_table,
    )


@dataclass(frozen=True, slots=True)
class FacetQuadratureRule:
    """Quadrature rule mapped onto every local facet of a reference cell."""

    cell_type: basix.CellType
    facet_cell_type: basix.CellType
    degree: int
    num_facets: int
    facet_points: npt.NDArray[np.float64]  # (n_qf, tdim - 1) on reference facet
    cell_points: npt.NDArray[np.float64]  # (n_facets, n_qf, tdim) mapped onto each local facet
    weights: npt.NDArray[np.float64]  # (n_qf,)
    facet_normals: npt.NDArray[np.float64]  # (n_facets, tdim) outward reference normals
    facet_jacobians: npt.NDArray[np.float64]  # (n_facets, tdim, tdim - 1) CellFacetJacobian

    @property
    def num_points(self) -> int:
        return int(self.weights.shape[0])


@dataclass(frozen=True, slots=True)
class FacetElementTable:
    """Reference-cell basis values and derivatives tabulated on all local facets."""

    cell_type: basix.CellType
    degree: int
    num_facets: int
    num_dofs: int
    scalar_num_dofs: int
    block_size: int
    value_shape: tuple[int, ...]
    values: npt.NDArray[np.float64]  # (n_facets, n_qf, scalar_num_dofs)
    derivatives: npt.NDArray[np.float64]  # (n_facets, tdim, n_qf, scalar_num_dofs)
    is_discontinuous: bool


def build_facet_quadrature_rule(
    cell_type: basix.CellType,
    degree: int,
    rule_name: str = "default",
) -> FacetQuadratureRule:
    """Build a facet quadrature rule and map it onto every local facet of ``cell_type``."""
    tdim = _cell_tdim(cell_type)
    if tdim < 2:
        raise NotImplementedError("Facet quadrature requires cell topological dimension >= 2.")

    facet_ct = basix.cell.sub_entity_type(cell_type, tdim - 1, 0)
    f_quad = build_quadrature_rule(facet_ct, degree, rule_name)

    geom = np.asarray(basix.geometry(cell_type), dtype=np.float64)
    ftop = basix.topology(cell_type)[tdim - 1]
    fjac = _clamp_zeros(np.asarray(basix.cell.facet_jacobians(cell_type), dtype=np.float64))
    fnorm = _clamp_zeros(
        np.asarray(basix.cell.facet_outward_normals(cell_type), dtype=np.float64)
    )
    n_facets = len(ftop)
    n_qf = f_quad.num_points

    cell_pts = np.empty((n_facets, n_qf, tdim), dtype=np.float64)
    for f in range(n_facets):
        v0 = geom[ftop[f][0]]
        # Affine map from reference facet to cell local facet f: x_hat = v0 + CFJ[f] @ xi
        cell_pts[f] = v0[None, :] + f_quad.points @ fjac[f].T

    return FacetQuadratureRule(
        cell_type=cell_type,
        facet_cell_type=facet_ct,
        degree=degree,
        num_facets=n_facets,
        facet_points=f_quad.points,
        cell_points=_clamp_zeros(cell_pts),
        weights=f_quad.weights,
        facet_normals=fnorm,
        facet_jacobians=fjac,
    )


def tabulate_element_on_facets(
    element: Any,
    facet_quad: FacetQuadratureRule,
) -> FacetElementTable:
    """Tabulate basis values and 1st reference derivatives on all local facets of a cell."""
    be, block_size, value_shape = extract_basix_element(element)
    tdim = _cell_tdim(be.cell_type)
    n_facets = facet_quad.num_facets
    n_qf = facet_quad.num_points
    ndof_s = int(be.dim)

    vals = np.empty((n_facets, n_qf, ndof_s), dtype=np.float64)
    derivs = np.empty((n_facets, tdim, n_qf, ndof_s), dtype=np.float64)
    for f in range(n_facets):
        raw = np.asarray(be.tabulate(1, facet_quad.cell_points[f]), dtype=np.float64)
        vals[f] = _clamp_zeros(raw[0, :, :, 0])
        derivs[f] = _clamp_zeros(raw[1 : 1 + tdim, :, :, 0])

    return FacetElementTable(
        cell_type=be.cell_type,
        degree=int(be.degree),
        num_facets=n_facets,
        num_dofs=ndof_s * block_size,
        scalar_num_dofs=ndof_s,
        block_size=block_size,
        value_shape=value_shape,
        values=vals,
        derivatives=derivs,
        is_discontinuous=bool(be.discontinuous),
    )
