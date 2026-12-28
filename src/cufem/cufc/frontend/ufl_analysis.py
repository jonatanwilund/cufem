"""UFL symbolic form preprocessing and matrix-free transformations."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Literal

import basix
import ufl
import ufl.algorithms
from ufl.algorithms.formdata import FormData

_COMPUTE_FORM_DATA_PARAMS: frozenset[str] = frozenset(
    inspect.signature(ufl.algorithms.compute_form_data).parameters
)

FormMode = Literal[
    "action",
    "residual",
    "diagonal",
    "block_diagonal",
    "adjoint_action",
    "scalar",
    "qdata_setup",
    "raw",
]
SubdomainId = Literal["everywhere"] | tuple[int, ...]

_CELL_NAME_TO_BASIX: dict[str, basix.CellType] = {
    "interval": basix.CellType.interval,
    "triangle": basix.CellType.triangle,
    "quadrilateral": basix.CellType.quadrilateral,
    "tetrahedron": basix.CellType.tetrahedron,
    "hexahedron": basix.CellType.hexahedron,
    "prism": basix.CellType.prism,
    "pyramid": basix.CellType.pyramid,
}

_SIMPLEX_CELLS: frozenset[basix.CellType] = frozenset(
    {
        basix.CellType.interval,
        basix.CellType.triangle,
        basix.CellType.tetrahedron,
    }
)


def cell_type_from_name(cell_name: str) -> basix.CellType:
    """Convert a UFL cell name string into a ``basix.CellType``."""
    try:
        return _CELL_NAME_TO_BASIX[cell_name]
    except KeyError as exc:
        raise ValueError(f"Unsupported UFL cell type: {cell_name!r}") from exc


def is_simplex_cell(cell_type: basix.CellType) -> bool:
    """Return True for simplex cell types (interval, triangle, tetrahedron)."""
    return cell_type in _SIMPLEX_CELLS


def is_tensor_product_cell(cell_type: basix.CellType) -> bool:
    """Return True for Cartesian tensor-product cells (quadrilateral, hexahedron)."""
    return cell_type in (basix.CellType.quadrilateral, basix.CellType.hexahedron)


def prepare_action_form(
    form: ufl.Form,
    coefficient: ufl.Coefficient | None = None,
) -> tuple[ufl.Form, ufl.Coefficient]:
    """Convert a bilinear form ``a(u, v)`` into its rank-1 matrix-free action ``a(x, v)``.

    Uses ``ufl.action`` to replace the trial function with ``coefficient`` (creating a fresh
    ``ufl.Coefficient`` on the trial function space if omitted).
    """
    args = form.arguments()
    if len(args) != 2:
        raise ValueError(
            f"prepare_action_form expects a bilinear (rank-2) form, got rank {len(args)}."
        )
    trial_arg = args[1]
    x = coefficient if coefficient is not None else ufl.Coefficient(trial_arg.ufl_function_space())
    action_form = ufl.action(form, x)
    return action_form, x


def prepare_adjoint_action_form(
    form: ufl.Form,
    coefficient: ufl.Coefficient | None = None,
) -> tuple[ufl.Form, ufl.Coefficient]:
    """Convert a bilinear form ``a(u, v)`` into its transpose action ``a(v, x)``."""
    args = form.arguments()
    if len(args) != 2:
        raise ValueError(
            f"prepare_adjoint_action_form expects a bilinear (rank-2) form, got rank {len(args)}."
        )
    adjoint_form = ufl.adjoint(form)
    return prepare_action_form(adjoint_form, coefficient=coefficient)


def prepare_jacobian_action_form(
    residual: ufl.Form,
    state: ufl.Coefficient,
    direction: ufl.Coefficient | None = None,
) -> tuple[ufl.Form, ufl.Coefficient]:
    """Derive the exact matrix-free Jacobian-vector product ``J(u) * dx`` from residual ``F(u; v)``.

    Computes ``ufl.action(ufl.derivative(residual, state), direction)`` so nonlinear solvers
    (PETSc ``SNES``) can evaluate exact directional derivatives without finite-difference error
    or matrix assembly.
    """
    args = residual.arguments()
    if len(args) != 1:
        raise ValueError(
            f"prepare_jacobian_action_form expects a rank-1 residual form, got rank {len(args)}."
        )
    jacobian = ufl.derivative(residual, state)
    return prepare_action_form(jacobian, coefficient=direction)


def extract_block_forms(form: ufl.Form) -> Any:
    """Split a mixed-space UFL form into its block sub-forms via ``ufl.extract_blocks``."""
    return ufl.extract_blocks(form)


@dataclass(frozen=True, slots=True)
class IntegralSpec:
    """Preprocessed specification of a single UFL integral ready for IR lowering."""

    integral_type: str
    subdomain_id: SubdomainId
    integrand: Any
    estimated_degree: int
    quadrature_degree: int
    quadrature_rule: str
    metadata: dict[str, Any]


def _normalize_subdomain_id(raw: Any) -> SubdomainId:
    """Normalize a UFL subdomain ID to ``'everywhere'`` or a sorted ``tuple[int, ...]``."""
    if raw in ("everywhere", "otherwise"):
        return "everywhere"
    if isinstance(raw, int) and not isinstance(raw, bool):
        return (int(raw),)
    if isinstance(raw, tuple):
        if raw in (("everywhere",), ("otherwise",)):
            return "everywhere"
        if raw and all(isinstance(x, int) and not isinstance(x, bool) for x in raw):
            return tuple(sorted({int(x) for x in raw}))
    raise ValueError(
        f"Unsupported UFL subdomain_id: {raw!r}. Expected 'everywhere' or integer tag(s)."
    )


@dataclass(frozen=True, slots=True)
class FormSpec:
    """Structured compiler-ready metadata extracted from a UFL form."""

    original_form: ufl.Form
    preprocessed_form: ufl.Form
    form_data: FormData
    mode: FormMode
    rank: int
    cell_type: basix.CellType
    cell_name: str
    topological_dimension: int
    geometric_dimension: int
    coordinate_element: Any
    is_affine: bool
    arguments: tuple[ufl.Argument, ...]
    coefficients: tuple[ufl.Coefficient, ...]
    original_coefficient_positions: tuple[int, ...]
    constants: tuple[ufl.Constant, ...]
    action_coefficient: ufl.Coefficient | None
    action_coefficient_index: int | None
    integrals: tuple[IntegralSpec, ...]


def _extract_coordinate_degree(coord_element: Any) -> int:
    if hasattr(coord_element, "embedded_superdegree"):
        return int(coord_element.embedded_superdegree)
    if hasattr(coord_element, "degree"):
        deg = coord_element.degree
        return int(deg() if callable(deg) else deg)
    return 1


def analyze_form(
    form: ufl.Form,
    *,
    mode: FormMode = "raw",
    action_coefficient: ufl.Coefficient | None = None,
    preserve_geometry: bool = True,
    cancel_jacobian_products: bool = True,
    complex_mode: bool = False,
) -> FormSpec:
    """Run UFL's symbolic preprocessing pipeline and return a ``FormSpec``.

    Parameters
    ----------
    form:
        Raw UFL ``Form``. If ``mode="action"`` and ``form`` is rank-2, ``ufl.action`` is
        applied automatically. If ``mode="adjoint_action"``, ``ufl.adjoint`` followed by
        ``ufl.action`` is applied automatically.
    mode:
        Compilation intent: ``"action"``, ``"adjoint_action"``, ``"diagonal"``,
        ``"residual"``, or ``"raw"``.
    action_coefficient:
        Optional ``ufl.Coefficient`` representing the matrix-free input vector ``x``.
    preserve_geometry:
        If True (default), keep ``Jacobian``, ``JacobianInverse``, and
        ``JacobianDeterminant`` symbolic so downstream GPU IR can decide between
        on-the-fly Jacobian computation and precomputed geometric Q-data.
    cancel_jacobian_products:
        Pass through to ``compute_form_data(do_cancel_jacobian_products=...)``.
    complex_mode:
        Enable complex conjugate handling in UFL preprocessing.
    """
    working_form = form
    act_coeff = action_coefficient

    if mode == "action":
        if len(form.arguments()) == 2:
            working_form, act_coeff = prepare_action_form(form, coefficient=action_coefficient)
        elif len(form.arguments()) != 1:
            hint = (
                " Use mode='scalar' for rank-0 functionals." if len(form.arguments()) == 0 else ""
            )
            raise ValueError(
                f"mode='action' requires a rank-1 or rank-2 form, "
                f"got rank {len(form.arguments())}.{hint}"
            )
    elif mode == "adjoint_action":
        working_form, act_coeff = prepare_adjoint_action_form(form, coefficient=action_coefficient)
    elif mode == "residual":
        if len(form.arguments()) != 1:
            raise ValueError(
                f"mode='residual' requires a rank-1 form, got rank {len(form.arguments())}."
            )
    elif mode == "scalar":
        if len(form.arguments()) != 0:
            raise ValueError(
                f"mode='scalar' requires a rank-0 functional (no Trial/TestFunction arguments), "
                f"got rank {len(form.arguments())}."
            )
    elif mode in ("diagonal", "block_diagonal"):
        args = form.arguments()
        if len(args) != 2:
            raise ValueError(
                f"mode={mode!r} requires a rank-2 bilinear form, got rank {len(args)}."
            )
        if args[0].ufl_element() != args[1].ufl_element():
            raise ValueError(
                "mode='diagonal' requires identical test and trial finite elements, got "
                f"{args[0].ufl_element()} vs {args[1].ufl_element()}."
            )

    if complex_mode:
        raise NotImplementedError("Complex-valued forms are not yet supported by cufem.")

    preserved: tuple[type[Any], ...] = (
        (ufl.Jacobian, ufl.JacobianInverse, ufl.JacobianDeterminant) if preserve_geometry else ()
    )

    cfd_kwargs: dict[str, Any] = {
        "do_apply_function_pullbacks": True,
        "do_apply_integral_scaling": True,
        "do_apply_geometry_lowering": True,
        "preserve_geometry_types": preserved,
        "do_apply_default_restrictions": True,
        "do_apply_restrictions": True,
        "do_estimate_degrees": True,
        "do_append_everywhere_integrals": False,
        "do_replace_functions": False,
        "complex_mode": complex_mode,
    }
    if "do_cancel_jacobian_products" in _COMPUTE_FORM_DATA_PARAMS:
        cfd_kwargs["do_cancel_jacobian_products"] = cancel_jacobian_products

    fd = ufl.algorithms.compute_form_data(working_form, **cfd_kwargs)

    preprocessed = fd.preprocessed_form
    domains = preprocessed.ufl_domains()
    if len(domains) != 1:
        raise ValueError(
            f"cufc currently expects a single UFL domain per form, got {len(domains)}."
        )
    domain = domains[0]
    ufl_cell = domain.ufl_cell()
    raw_cellname = ufl_cell.cellname
    cell_name = str(raw_cellname() if callable(raw_cellname) else raw_cellname)
    cell_type = cell_type_from_name(cell_name)
    tdim = int(ufl_cell.topological_dimension)
    gdim = int(fd.geometric_dimension)

    coord_element = domain.ufl_coordinate_element()
    coord_degree = _extract_coordinate_degree(coord_element)
    affine = is_simplex_cell(cell_type) and coord_degree == 1

    arguments = tuple(preprocessed.arguments())
    coefficients = tuple(fd.reduced_coefficients)
    orig_positions = tuple(int(p) for p in fd.original_coefficient_positions)
    constants = tuple(preprocessed.constants())

    act_idx: int | None = None
    if act_coeff is not None:
        for i, coeff in enumerate(coefficients):
            if coeff == act_coeff:
                act_idx = i
                break

    integral_specs: list[IntegralSpec] = []
    for idata in fd.integral_data:
        for integral in idata.integrals:
            meta = dict(integral.metadata() or {})
            est_deg = int(meta.get("estimated_polynomial_degree", 1))
            q_deg_raw = meta.get("quadrature_degree", "auto")
            q_deg = est_deg if q_deg_raw in (None, "auto") else int(q_deg_raw)
            q_rule = str(meta.get("quadrature_rule", "default"))
            integral_specs.append(
                IntegralSpec(
                    integral_type=str(idata.integral_type),
                    subdomain_id=_normalize_subdomain_id(integral.subdomain_id()),
                    integrand=ufl.algorithms.strip_variables(integral.integrand()),
                    estimated_degree=est_deg,
                    quadrature_degree=q_deg,
                    quadrature_rule=q_rule,
                    metadata=meta,
                )
            )

    return FormSpec(
        original_form=form,
        preprocessed_form=preprocessed,
        form_data=fd,
        mode=mode,
        rank=int(fd.rank),
        cell_type=cell_type,
        cell_name=cell_name,
        topological_dimension=tdim,
        geometric_dimension=gdim,
        coordinate_element=coord_element,
        is_affine=affine,
        arguments=arguments,
        coefficients=coefficients,
        original_coefficient_positions=orig_positions,
        constants=constants,
        action_coefficient=act_coeff,
        action_coefficient_index=act_idx,
        integrals=tuple(integral_specs),
    )
