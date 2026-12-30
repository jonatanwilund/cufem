"""Automatic extraction of DOLFINx Functions, Constants, and MeshTags from UFL forms."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, overload

import numpy as np
import numpy.typing as npt
import ufl

from cufem.dolfinx._dry_run import DeviceMode, DryRunMesh, resolve_device_mode
from cufem.dolfinx.mesh import _infer_scalar_type, mesh_from_dolfinx
from cufem.petsc.vec_interop import comm_size, petsc_scalar_type
from cufem.runtime.mesh_gpu import MeshGPU


@dataclass(frozen=True, slots=True)
class ExtractedFormData:
    """DOLFINx metadata automatically discovered from a UFL form."""

    function_space: Any
    trial_space: Any | None
    coeff_arrays: dict[ufl.Coefficient, npt.NDArray[Any]]
    coeff_dofmaps: dict[ufl.Coefficient, npt.NDArray[np.int32]]
    constants_map: dict[ufl.Constant, npt.NDArray[Any]]
    constants_flat: npt.NDArray[Any] | None
    cell_tags: Any | None
    facet_tags: Any | None
    needs_exterior_facets: bool
    needs_interior_facets: bool
    cell_subdomain_tags: frozenset[int]
    exterior_facet_tags: frozenset[int]
    interior_facet_tags: frozenset[int]


def _extract_int_tags(subdomain_id: Any) -> tuple[int, ...]:
    if subdomain_id in ("everywhere", "otherwise"):
        return ()
    if isinstance(subdomain_id, int) and not isinstance(subdomain_id, bool):
        return (int(subdomain_id),)
    if isinstance(subdomain_id, tuple):
        if subdomain_id in (("everywhere",), ("otherwise",)):
            return ()
        return tuple(int(x) for x in subdomain_id if isinstance(x, int) and not isinstance(x, bool))
    return ()


def _is_dolfinx_space(obj: Any) -> bool:
    return hasattr(obj, "mesh") and hasattr(obj, "dofmap") and hasattr(obj, "ufl_element")


def _infer_spaces(form: ufl.Form, V: Any | None) -> tuple[Any, Any | None]:
    args = form.arguments()
    test_space: Any | None = V
    trial_space: Any | None = None

    if test_space is None and len(args) >= 1:
        cand = args[0].ufl_function_space()
        if _is_dolfinx_space(cand):
            test_space = cand

    if len(args) >= 2:
        cand_trial = args[1].ufl_function_space()
        if _is_dolfinx_space(cand_trial):
            trial_space = cand_trial

    if test_space is None:
        for c in form.coefficients():
            cand_c = getattr(c, "function_space", None)
            if cand_c is not None and _is_dolfinx_space(cand_c):
                test_space = cand_c
                break

    if test_space is None:
        raise ValueError(
            "Could not infer a DOLFINx FunctionSpace from the UFL form. "
            "Pass `V` (or `mesh_gpu`) explicitly."
        )
    return test_space, trial_space


def _discover_subdomain_tags(
    form: ufl.Form,
    *,
    cell_tags: Any | None,
    facet_tags: Any | None,
) -> tuple[Any | None, Any | None]:
    found_cell = cell_tags
    found_facet = facet_tags
    sd_map = form.subdomain_data()
    for domain_data in sd_map.values():
        if found_cell is None:
            for item in domain_data.get("cell", ()):
                if item is not None:
                    found_cell = item
                    break
        if found_facet is None:
            for key in ("exterior_facet", "interior_facet"):
                for item in domain_data.get(key, ()):
                    if item is not None:
                        found_facet = item
                        break
                if found_facet is not None:
                    break
    return found_cell, found_facet


def pack_form_constants(
    constants: Sequence[ufl.Constant],
    *,
    dtype: Any = np.float64,
    overrides: dict[ufl.Constant, Any] | None = None,
) -> npt.NDArray[Any] | None:
    """Pack a sequence of DOLFINx/UFL ``Constant`` objects into a flat 1D array.

    Matches ``cufem.cufc``'s cumulative flat-offset layout for scalar, vector, and tensor
    constants.
    """
    if not constants:
        return None
    np_dtype = np.dtype(dtype)
    parts: list[npt.NDArray[Any]] = []
    for c in constants:
        if overrides is not None and c in overrides:
            parts.append(np.asarray(overrides[c], dtype=np_dtype).ravel())
        elif hasattr(c, "value"):
            parts.append(np.asarray(c.value, dtype=np_dtype).ravel())
        else:
            raise ValueError(
                f"UFL Constant {c!r} has no `.value` attribute; pass an explicit value."
            )
    return np.ascontiguousarray(np.concatenate(parts), dtype=np_dtype)


def extract_form_data(
    form: ufl.Form,
    V: Any | None = None,
    *,
    cell_tags: Any | None = None,
    facet_tags: Any | None = None,
    exclude_coefficients: Iterable[ufl.Coefficient] = (),
    dtype: Any = np.float64,
) -> ExtractedFormData:
    """Introspect a DOLFINx UFL form for spaces, coefficients, constants, facets, and tags."""
    test_space, trial_space = _infer_spaces(form, V)
    np_dtype = np.dtype(dtype)

    needs_ext = False
    needs_int = False
    cell_sd: set[int] = set()
    ext_sd: set[int] = set()
    int_sd: set[int] = set()
    for itg in form.integrals():
        itype = itg.integral_type()
        tags = _extract_int_tags(itg.subdomain_id())
        if itype == "cell":
            cell_sd.update(tags)
        elif itype == "exterior_facet":
            if tags:
                ext_sd.update(tags)
            else:
                needs_ext = True
        elif itype == "interior_facet":
            if tags:
                int_sd.update(tags)
            else:
                needs_int = True

    topology = test_space.mesh.topology
    tdim = int(topology.dim)
    cell_imap = topology.index_map(tdim)
    n_owned_cells = int(cell_imap.size_local)
    n_ghost_cells = int(cell_imap.num_ghosts)
    n_slice_cells = (n_owned_cells + n_ghost_cells) if (needs_int or int_sd) else n_owned_cells
    base_dm = np.asarray(test_space.dofmap.list[:n_slice_cells], dtype=np.int32)
    is_dist = comm_size(getattr(test_space.mesh, "comm", None)) > 1

    excluded = set(exclude_coefficients)
    coeff_arrays: dict[ufl.Coefficient, npt.NDArray[Any]] = {}
    coeff_dofmaps: dict[ufl.Coefficient, npt.NDArray[np.int32]] = {}
    for c in form.coefficients():
        if c in excluded:
            continue
        if hasattr(c, "x") and hasattr(c.x, "array"):
            if is_dist and hasattr(c.x, "scatter_forward"):
                c.x.scatter_forward()
            coeff_arrays[c] = np.ascontiguousarray(c.x.array, dtype=np_dtype)
            V_c = getattr(c, "function_space", None)
            if V_c is not None and V_c is not test_space:
                c_dm = np.ascontiguousarray(V_c.dofmap.list[:n_slice_cells], dtype=np.int32)
                if c_dm.shape != base_dm.shape or not np.array_equal(c_dm, base_dm):
                    coeff_dofmaps[c] = c_dm

    constants_map: dict[ufl.Constant, npt.NDArray[Any]] = {}
    const_seq = tuple(form.constants())
    for k in const_seq:
        if hasattr(k, "value"):
            constants_map[k] = np.array(k.value, dtype=np_dtype, copy=True).ravel()

    constants_flat = (
        pack_form_constants(const_seq, dtype=np_dtype)
        if const_seq and len(constants_map) == len(const_seq)
        else None
    )

    disc_cell_tags, disc_facet_tags = _discover_subdomain_tags(
        form, cell_tags=cell_tags, facet_tags=facet_tags
    )

    return ExtractedFormData(
        function_space=test_space,
        trial_space=trial_space,
        coeff_arrays=coeff_arrays,
        coeff_dofmaps=coeff_dofmaps,
        constants_map=constants_map,
        constants_flat=constants_flat,
        cell_tags=disc_cell_tags,
        facet_tags=disc_facet_tags,
        needs_exterior_facets=needs_ext,
        needs_interior_facets=needs_int,
        cell_subdomain_tags=frozenset(cell_sd),
        exterior_facet_tags=frozenset(ext_sd),
        interior_facet_tags=frozenset(int_sd),
    )


def merge_mesh_requirements(
    *items: ExtractedFormData,
) -> tuple[Any | None, Any | None, bool, bool, frozenset[int], frozenset[int], frozenset[int]]:
    """Combine tag/facet requirements across multiple forms sharing one ``MeshGPU``."""
    cell_tags: Any | None = None
    facet_tags: Any | None = None
    needs_ext = False
    needs_int = False
    cell_sd: set[int] = set()
    ext_sd: set[int] = set()
    int_sd: set[int] = set()
    for it in items:
        if cell_tags is None and it.cell_tags is not None:
            cell_tags = it.cell_tags
        if facet_tags is None and it.facet_tags is not None:
            facet_tags = it.facet_tags
        needs_ext = needs_ext or it.needs_exterior_facets
        needs_int = needs_int or it.needs_interior_facets
        cell_sd.update(it.cell_subdomain_tags)
        ext_sd.update(it.exterior_facet_tags)
        int_sd.update(it.interior_facet_tags)
    return (
        cell_tags,
        facet_tags,
        needs_ext,
        needs_int,
        frozenset(cell_sd),
        frozenset(ext_sd),
        frozenset(int_sd),
    )


@overload
def mesh_for_extracted_forms(
    V: Any,
    *extracted: ExtractedFormData,
    bcs: Sequence[Any] | None = None,
    scalar_type: str | None = None,
    device_id: int | None = None,
    device: Literal["cuda"],
) -> MeshGPU: ...


@overload
def mesh_for_extracted_forms(
    V: Any,
    *extracted: ExtractedFormData,
    bcs: Sequence[Any] | None = None,
    scalar_type: str | None = None,
    device_id: int | None = None,
    device: Literal["dry_run"],
) -> DryRunMesh: ...


@overload
def mesh_for_extracted_forms(
    V: Any,
    *extracted: ExtractedFormData,
    bcs: Sequence[Any] | None = None,
    scalar_type: str | None = None,
    device_id: int | None = None,
    device: DeviceMode | None = None,
) -> Any: ...


def mesh_for_extracted_forms(
    V: Any,
    *extracted: ExtractedFormData,
    bcs: Sequence[Any] | None = None,
    scalar_type: str | None = None,
    device_id: int | None = None,
    device: DeviceMode | None = None,
) -> Any:
    """Build a ``MeshGPU`` (or ``DryRunMesh``) satisfying merged tag/facet requirements."""
    mode = resolve_device_mode(device)
    (
        cell_tags,
        facet_tags,
        needs_ext,
        needs_int,
        cell_sd,
        ext_sd,
        int_sd,
    ) = merge_mesh_requirements(*extracted)
    if scalar_type is not None:
        st: Any = scalar_type
    elif mode == "dry_run":
        st = _infer_scalar_type(V, None)
    else:
        st = petsc_scalar_type()
    if mode == "dry_run":
        return mesh_from_dolfinx(
            V,
            bcs=bcs,
            cell_tags=cell_tags,
            facet_tags=facet_tags,
            include_exterior_facets=needs_ext,
            include_interior_facets=needs_int,
            required_cell_tags=cell_sd,
            required_exterior_facet_tags=ext_sd,
            required_interior_facet_tags=int_sd,
            scalar_type=st,
            device_id=device_id,
            device="dry_run",
        )
    return mesh_from_dolfinx(
        V,
        bcs=bcs,
        cell_tags=cell_tags,
        facet_tags=facet_tags,
        include_exterior_facets=needs_ext,
        include_interior_facets=needs_int,
        required_cell_tags=cell_sd,
        required_exterior_facet_tags=ext_sd,
        required_interior_facet_tags=int_sd,
        scalar_type=st,
        device_id=device_id,
        device="cuda",
    )
