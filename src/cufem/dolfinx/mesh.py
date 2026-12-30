"""Convert DOLFINx meshes, function spaces, MeshTags, and DirichletBCs to MeshGPU."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal, overload

import basix
import numpy as np
import numpy.typing as npt

from cufem.cufc.codegen.cuda_emitter import ScalarTypeName
from cufem.dolfinx._dry_run import DeviceMode, DryRunMesh, resolve_device_mode
from cufem.petsc.vec_interop import comm_size, resolve_device_id
from cufem.runtime.mesh_gpu import MeshGPU


@dataclass(frozen=True, slots=True)
class BCData:
    """Extracted Dirichlet BC DOF indices and values for a DOLFINx ``FunctionSpace``."""

    local_dofs: npt.NDArray[np.int32]
    owned_dofs: npt.NDArray[np.int32]
    values: npt.NDArray[Any] | None


def _is_dolfinx_object(obj: Any) -> bool:
    mod = getattr(type(obj), "__module__", "")
    return isinstance(mod, str) and mod.startswith("dolfinx")


def _validate_function_space(V: Any) -> None:
    """Validate that a DOLFINx ``FunctionSpace`` uses a supported identity-mapped element."""
    ufl_el = V.ufl_element()
    cls_name = type(ufl_el).__name__
    if "MixedElement" in cls_name:
        raise NotImplementedError(
            "Monolithic mixed FunctionSpaces are not supported on a single MeshGPU. "
            "Use separate FunctionSpaces [V, Q, ...] with cufem.dolfinx.block_mat_shell()."
        )

    # Unwrap BlockedElement -> scalar Basix element if present
    basix_el = getattr(ufl_el, "basix_element", None)
    if basix_el is None and hasattr(ufl_el, "sub_elements") and ufl_el.sub_elements:
        basix_el = getattr(ufl_el.sub_elements[0], "basix_element", None)

    if basix_el is not None:
        map_type = getattr(basix_el, "map_type", basix.MapType.identity)
        if map_type != basix.MapType.identity:
            raise NotImplementedError(
                f"Element with Basix map_type={map_type!r} (e.g. H(div)/H(curl) Piola pullback) "
                "is not yet supported by cufem. Supported elements are identity-mapped Lagrange/DG."
            )


def _infer_scalar_type(V: Any, scalar_type: ScalarTypeName | None) -> ScalarTypeName:
    if scalar_type is not None:
        return scalar_type
    x_dtype = np.dtype(V.mesh.geometry.x.dtype)
    return "float32" if x_dtype == np.float32 else "float64"


def _ensure_facet_connectivity(topology: Any) -> tuple[int, int, Any, Any, int, int]:
    tdim = int(topology.dim)
    fdim = tdim - 1
    if hasattr(topology, "create_entities"):
        topology.create_entities(fdim)
    if hasattr(topology, "create_connectivity"):
        topology.create_connectivity(fdim, tdim)
        topology.create_connectivity(tdim, fdim)
    f_to_c = topology.connectivity(fdim, tdim)
    c_to_f = topology.connectivity(tdim, fdim)
    n_owned_cells = int(topology.index_map(tdim).size_local)
    n_owned_facets = int(topology.index_map(fdim).size_local)
    return tdim, fdim, f_to_c, c_to_f, n_owned_cells, n_owned_facets


def _local_facet_index(c_to_f: Any, cell: int, facet: int) -> int:
    links = c_to_f.links(int(cell))
    for lf, f in enumerate(links):
        if int(f) == facet:
            return lf
    raise ValueError(f"Facet {facet} not found in cell-to-facet links of cell {cell}.")


def extract_exterior_facets(
    topology: Any,
    entities: npt.NDArray[np.integer[Any]] | None = None,
) -> npt.NDArray[np.int32]:
    """Extract exterior facets as ``(N, 2)`` ``int32`` pairs ``(cell, local_facet)``.

    Only locally owned facets attached to a single locally owned cell are returned, ensuring
    exact MPI partition-of-unity with zero ghost double-counting.
    """
    _, _, f_to_c, c_to_f, n_owned_cells, n_owned_facets = _ensure_facet_connectivity(topology)

    if entities is None:
        if _is_dolfinx_object(topology):
            import dolfinx.mesh as dmesh

            cand = np.asarray(dmesh.exterior_facet_indices(topology), dtype=np.int32)
        else:
            cand = np.arange(n_owned_facets, dtype=np.int32)
    else:
        cand = np.asarray(entities, dtype=np.int32).ravel()
        if _is_dolfinx_object(topology) and cand.size > 0:
            import dolfinx.mesh as dmesh

            ext_all = np.asarray(dmesh.exterior_facet_indices(topology), dtype=np.int32)
            cand = np.intersect1d(cand, ext_all, assume_unique=False)

    pairs: list[tuple[int, int]] = []
    for f_raw in cand:
        f = int(f_raw)
        if f < 0 or f >= n_owned_facets:
            continue
        cells = f_to_c.links(f)
        if len(cells) == 1:
            c = int(cells[0])
            if 0 <= c < n_owned_cells:
                pairs.append((c, _local_facet_index(c_to_f, c, f)))

    if not pairs:
        return np.empty((0, 2), dtype=np.int32)
    return np.asarray(pairs, dtype=np.int32)


def extract_interior_facets(
    topology: Any,
    entities: npt.NDArray[np.integer[Any]] | None = None,
) -> npt.NDArray[np.int32]:
    """Extract interior facets as ``(N, 4)`` ``int32`` tuples ``(c+, lf+, c-, lf-)``.

    Only locally owned facets shared by two cells are returned so MPI ranks never double-count
    interior facets across partition boundaries.
    """
    _, _, f_to_c, c_to_f, _, n_owned_facets = _ensure_facet_connectivity(topology)

    if entities is None:
        cand = np.arange(n_owned_facets, dtype=np.int32)
    else:
        cand = np.asarray(entities, dtype=np.int32).ravel()

    quads: list[tuple[int, int, int, int]] = []
    for f_raw in cand:
        f = int(f_raw)
        if f < 0 or f >= n_owned_facets:
            continue
        cells = f_to_c.links(f)
        if len(cells) == 2:
            cp, cm = int(cells[0]), int(cells[1])
            lfp = _local_facet_index(c_to_f, cp, f)
            lfm = _local_facet_index(c_to_f, cm, f)
            quads.append((cp, lfp, cm, lfm))

    if not quads:
        return np.empty((0, 4), dtype=np.int32)
    return np.asarray(quads, dtype=np.int32)


def extract_bcs(
    V: Any,
    bcs: Sequence[Any] | None,
    *,
    dtype: Any = np.float64,
) -> BCData:
    """Extract unrolled Dirichlet BC DOF indices (owned & local) and values from DOLFINx BCs.

    Supports scalar/vector constants, ``dolfinx.fem.Constant``, ``dolfinx.fem.Function``,
    and collapsed subspace ``V.sub(i)`` BCs via ``bc.set(...)`` when real DOLFINx BCs
    are supplied.
    """
    if not bcs:
        empty = np.empty(0, dtype=np.int32)
        return BCData(local_dofs=empty, owned_dofs=empty, values=None)

    bc_list = list(bcs)
    bs = int(V.dofmap.bs)
    imap = V.dofmap.index_map
    n_local_dofs = (int(imap.size_local) + int(imap.num_ghosts)) * bs

    local_parts: list[npt.NDArray[np.int32]] = []
    owned_parts: list[npt.NDArray[np.int32]] = []
    for bc in bc_list:
        dofs_raw, n_owned = bc.dof_indices()
        dofs_arr = np.asarray(dofs_raw, dtype=np.int32).ravel()
        if dofs_arr.size > 0:
            local_parts.append(dofs_arr)
            if int(n_owned) > 0:
                owned_parts.append(dofs_arr[: int(n_owned)])

    local_dofs = (
        np.unique(np.concatenate(local_parts)).astype(np.int32)
        if local_parts
        else np.empty(0, dtype=np.int32)
    )
    owned_dofs = (
        np.unique(np.concatenate(owned_parts)).astype(np.int32)
        if owned_parts
        else np.empty(0, dtype=np.int32)
    )

    if local_dofs.size == 0:
        return BCData(local_dofs=local_dofs, owned_dofs=owned_dofs, values=None)

    np_dtype = np.dtype(dtype)
    g_full = np.zeros(n_local_dofs, dtype=np_dtype)

    if all(_is_dolfinx_object(bc) for bc in bc_list):
        for bc in bc_list:
            bc.set(g_full)
    else:
        for bc in bc_list:
            if hasattr(bc, "set") and callable(bc.set):
                bc.set(g_full)
            else:
                dofs_raw, _ = bc.dof_indices()
                dofs_idx = np.asarray(dofs_raw, dtype=np.int64).ravel()
                val = getattr(bc, "g", getattr(bc, "value", 0.0))
                if hasattr(val, "x") and hasattr(val.x, "array"):
                    arr = np.asarray(val.x.array, dtype=np_dtype).ravel()
                    g_full[dofs_idx] = arr[dofs_idx]
                elif hasattr(val, "value"):
                    v_arr = np.asarray(val.value, dtype=np_dtype).ravel()
                    if v_arr.size == 1:
                        g_full[dofs_idx] = v_arr[0]
                    else:
                        g_full[dofs_idx] = v_arr[dofs_idx % v_arr.size]
                else:
                    v_arr = np.asarray(val, dtype=np_dtype).ravel()
                    if v_arr.size == 1:
                        g_full[dofs_idx] = v_arr[0]
                    elif v_arr.size == dofs_idx.size:
                        g_full[dofs_idx] = v_arr
                    elif v_arr.size == n_local_dofs:
                        g_full[dofs_idx] = v_arr[dofs_idx]
                    else:
                        g_full[dofs_idx] = v_arr[dofs_idx % v_arr.size]

    return BCData(local_dofs=local_dofs, owned_dofs=owned_dofs, values=g_full)


def register_meshtags(
    mesh_gpu: MeshGPU | DryRunMesh,
    topology: Any,
    *,
    cell_tags: Any | None = None,
    facet_tags: Any | None = None,
    required_cell_tags: Iterable[int] = (),
    required_exterior_facet_tags: Iterable[int] = (),
    required_interior_facet_tags: Iterable[int] = (),
) -> None:
    """Register DOLFINx cell and facet ``MeshTags`` subdomains onto an existing ``MeshGPU``."""
    tdim = int(topology.dim)
    fdim = tdim - 1
    n_owned_cells = int(topology.index_map(tdim).size_local)

    registered_cell: set[int] = set()
    if cell_tags is not None:
        if int(cell_tags.dim) != tdim:
            raise ValueError(f"cell_tags has dim={cell_tags.dim}, expected topological dim={tdim}.")
        for tag_raw in np.unique(cell_tags.values):
            tag = int(tag_raw)
            ents = np.asarray(cell_tags.find(tag), dtype=np.int32).ravel()
            owned = ents[(ents >= 0) & (ents < n_owned_cells)]
            mesh_gpu.set_cell_subdomain(tag, owned)
            registered_cell.add(tag)

    for req_tag in required_cell_tags:
        t = int(req_tag)
        if t not in registered_cell:
            if cell_tags is None:
                raise ValueError(
                    f"Form integrates over cell subdomain dx({t}), but no cell_tags MeshTags "
                    "were provided or attached via ufl.Measure(..., subdomain_data=cell_tags)."
                )
            mesh_gpu.set_cell_subdomain(t, np.empty(0, dtype=np.int32))

    registered_ext: set[int] = set()
    registered_int: set[int] = set()
    if facet_tags is not None:
        if int(facet_tags.dim) != fdim:
            raise ValueError(f"facet_tags has dim={facet_tags.dim}, expected facet dim={fdim}.")
        for tag_raw in np.unique(facet_tags.values):
            tag = int(tag_raw)
            ents = np.asarray(facet_tags.find(tag), dtype=np.int32).ravel()
            ext = extract_exterior_facets(topology, entities=ents)
            intr = extract_interior_facets(topology, entities=ents)
            if ext.shape[0] > 0 or tag in required_exterior_facet_tags:
                mesh_gpu.set_exterior_facet_subdomain(tag, ext)
                registered_ext.add(tag)
            if intr.shape[0] > 0 or tag in required_interior_facet_tags:
                mesh_gpu.set_interior_facet_subdomain(tag, intr)
                registered_int.add(tag)

    for req_tag in required_exterior_facet_tags:
        t = int(req_tag)
        if t not in registered_ext:
            if facet_tags is None:
                raise ValueError(
                    f"Form integrates over exterior facet subdomain ds({t}), but no facet_tags "
                    "MeshTags were provided or attached via ufl.Measure(..., subdomain_data=...)."
                )
            mesh_gpu.set_exterior_facet_subdomain(t, np.empty((0, 2), dtype=np.int32))

    for req_tag in required_interior_facet_tags:
        t = int(req_tag)
        if t not in registered_int:
            if facet_tags is None:
                raise ValueError(
                    f"Form integrates over interior facet subdomain dS({t}), but no facet_tags "
                    "MeshTags were provided or attached via ufl.Measure(..., subdomain_data=...)."
                )
            mesh_gpu.set_interior_facet_subdomain(t, np.empty((0, 4), dtype=np.int32))


@overload
def mesh_from_dolfinx(
    V: Any,
    *,
    bcs: Sequence[Any] | None = None,
    cell_tags: Any | None = None,
    facet_tags: Any | None = None,
    include_exterior_facets: bool = False,
    include_interior_facets: bool = False,
    required_cell_tags: Iterable[int] = (),
    required_exterior_facet_tags: Iterable[int] = (),
    required_interior_facet_tags: Iterable[int] = (),
    scalar_type: ScalarTypeName | None = None,
    device_id: int | None = None,
    device: Literal["cuda"],
) -> MeshGPU: ...


@overload
def mesh_from_dolfinx(
    V: Any,
    *,
    bcs: Sequence[Any] | None = None,
    cell_tags: Any | None = None,
    facet_tags: Any | None = None,
    include_exterior_facets: bool = False,
    include_interior_facets: bool = False,
    required_cell_tags: Iterable[int] = (),
    required_exterior_facet_tags: Iterable[int] = (),
    required_interior_facet_tags: Iterable[int] = (),
    scalar_type: ScalarTypeName | None = None,
    device_id: int | None = None,
    device: Literal["dry_run"],
) -> DryRunMesh: ...


@overload
def mesh_from_dolfinx(
    V: Any,
    *,
    bcs: Sequence[Any] | None = None,
    cell_tags: Any | None = None,
    facet_tags: Any | None = None,
    include_exterior_facets: bool = False,
    include_interior_facets: bool = False,
    required_cell_tags: Iterable[int] = (),
    required_exterior_facet_tags: Iterable[int] = (),
    required_interior_facet_tags: Iterable[int] = (),
    scalar_type: ScalarTypeName | None = None,
    device_id: int | None = None,
    device: DeviceMode | None = None,
) -> Any: ...


def mesh_from_dolfinx(
    V: Any,
    *,
    bcs: Sequence[Any] | None = None,
    cell_tags: Any | None = None,
    facet_tags: Any | None = None,
    include_exterior_facets: bool = False,
    include_interior_facets: bool = False,
    required_cell_tags: Iterable[int] = (),
    required_exterior_facet_tags: Iterable[int] = (),
    required_interior_facet_tags: Iterable[int] = (),
    scalar_type: ScalarTypeName | None = None,
    device_id: int | None = None,
    device: DeviceMode | None = None,
) -> Any:
    """Build a GPU-resident ``MeshGPU`` (or host-only ``DryRunMesh``) from a DOLFINx space.

    Extracts:
      - Physical vertex coordinates sliced to ``(num_nodes, gdim)``,
      - Owned-cell (and ghost-cell when interior facets ``dS`` are requested) geometry and
        function-space DOF maps (matching DOLFINx's blocked layout and pre-permuted
        higher-order Lagrange orientations),
      - Global DOF indices and owned counts for MPI-parallel execution,
      - Optional exterior (``ds``) and interior (``dS``) facet entity tables,
      - Optional cell/facet ``MeshTags`` subdomains,
      - Optional Dirichlet BC masks and boundary values.
    """
    mode = resolve_device_mode(device)
    _validate_function_space(V)

    msh = V.mesh
    comm = getattr(msh, "comm", None)
    n_ranks = comm_size(comm)
    resolved_device_id = 0 if mode == "dry_run" else resolve_device_id(comm, device_id)

    topology = msh.topology
    geometry = msh.geometry
    tdim = int(topology.dim)
    gdim = int(geometry.dim)
    cell_imap = topology.index_map(tdim)
    n_owned_cells = int(cell_imap.size_local)
    n_ghost_cells = int(cell_imap.num_ghosts)

    needs_int = bool(include_interior_facets or required_interior_facet_tags)
    if n_ranks > 1 and needs_int:
        total_ghost_cells = (
            int(comm.allreduce(n_ghost_cells))
            if comm is not None and hasattr(comm, "allreduce")
            else n_ghost_cells
        )
        if total_ghost_cells == 0:
            raise ValueError(
                "Interior facet (dS) integrals under multi-rank MPI require a mesh created with "
                "dolfinx.mesh.GhostMode.shared_facet so seam facets can access neighbor cells."
            )

    n_slice_cells = (n_owned_cells + n_ghost_cells) if needs_int else n_owned_cells

    st = _infer_scalar_type(V, scalar_type)
    np_dtype = np.float32 if st == "float32" else np.float64

    coords = np.ascontiguousarray(geometry.x[:, :gdim], dtype=np_dtype)
    raw_geom_dm = geometry.dofmaps[0] if hasattr(geometry, "dofmaps") else geometry.dofmap
    coord_dofmap = np.ascontiguousarray(raw_geom_dm[:n_slice_cells], dtype=np.int32)
    test_dofmap = np.ascontiguousarray(V.dofmap.list[:n_slice_cells], dtype=np.int32)

    imap = V.dofmap.index_map
    n_owned_scalar_dofs = int(imap.size_local)
    num_scalar_dofs = n_owned_scalar_dofs + int(imap.num_ghosts)
    bs = int(V.dofmap.bs)
    global_dof_indices: npt.NDArray[np.int64] | None = None
    if n_ranks > 1:
        r_start, r_end = imap.local_range
        owned_global = np.arange(int(r_start), int(r_end), dtype=np.int64)
        ghost_global = np.asarray(imap.ghosts, dtype=np.int64)
        global_dof_indices = np.concatenate([owned_global, ghost_global])

    bc_data = extract_bcs(V, bcs, dtype=np_dtype)

    mesh_gpu: MeshGPU | DryRunMesh
    if mode == "dry_run":
        mesh_gpu = DryRunMesh(
            coords,
            coord_dofmap,
            test_dofmap,
            num_dofs=num_scalar_dofs,
            num_owned_cells=n_owned_cells,
            num_owned_dofs=n_owned_scalar_dofs,
            global_dof_indices=global_dof_indices,
            block_size=bs,
            bc_dofs=bc_data.local_dofs if bc_data.local_dofs.size > 0 else None,
            bc_values=bc_data.values,
            scalar_type=st,
            device_id=resolved_device_id,
        )
    else:
        mesh_gpu = MeshGPU(
            coords,
            coord_dofmap,
            test_dofmap,
            num_dofs=num_scalar_dofs,
            num_owned_cells=n_owned_cells,
            num_owned_dofs=n_owned_scalar_dofs,
            global_dof_indices=global_dof_indices,
            block_size=bs,
            bc_dofs=bc_data.local_dofs if bc_data.local_dofs.size > 0 else None,
            bc_values=bc_data.values,
            scalar_type=st,
            device_id=resolved_device_id,
        )

    try:
        if include_exterior_facets:
            mesh_gpu.set_exterior_facets(extract_exterior_facets(topology))
        if include_interior_facets:
            mesh_gpu.set_interior_facets(extract_interior_facets(topology))

        register_meshtags(
            mesh_gpu,
            topology,
            cell_tags=cell_tags,
            facet_tags=facet_tags,
            required_cell_tags=required_cell_tags,
            required_exterior_facet_tags=required_exterior_facet_tags,
            required_interior_facet_tags=required_interior_facet_tags,
        )
    except Exception:
        mesh_gpu.close()
        raise

    return mesh_gpu
