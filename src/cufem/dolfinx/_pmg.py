"""Internal helpers for auto-derived PMG hierarchies, coarse BCs, and nullspaces."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal

import basix.ufl
import numpy as np
import numpy.typing as npt
import ufl

from cufem.cufc.frontend.basix_tables import extract_basix_element
from cufem.cufc.jit.introspection import _import_cuda_core
from cufem.cufc.jit.nvrtc_backend import CompileOptions
from cufem.dolfinx.forms import extract_form_data, mesh_for_extracted_forms
from cufem.dolfinx.mesh import _is_dolfinx_object, extract_bcs
from cufem.dolfinx.vectors import function_to_cuda_vec
from cufem.petsc.config import (
    PMG,
    BlockJacobi,
    NullspaceSpec,
    normalize_nullspace,
    normalize_pmg_coarse,
    normalize_smoother,
)
from cufem.petsc.matshell import MatShell
from cufem.petsc.pmultigrid import PMultigrid
from cufem.petsc.vec_interop import (
    _import_petsc,
    comm_size,
    create_cuda_vec,
    get_petsc_stream,
    is_petsc_cuda_vec,
    orthonormalize_cuda_vecs,
    petsc_scalar_type,
    petsc_vec_buffer,
)
from cufem.runtime.mesh_gpu import MeshGPU


class _ProjectedBC:
    """Lightweight homogeneous DirichletBC wrapper for non-DOLFINx structural fakes."""

    def __init__(self, local_dofs: npt.NDArray[np.int32], n_owned_dofs: int) -> None:
        arr = np.unique(np.asarray(local_dofs, dtype=np.int32).ravel())
        owned = arr[arr < int(n_owned_dofs)]
        ghost = arr[arr >= int(n_owned_dofs)]
        self._dofs = np.concatenate([owned, ghost]).astype(np.int32, copy=False)
        self._n_owned = int(owned.size)
        self.g = 0.0

    def dof_indices(self) -> tuple[npt.NDArray[np.int32], int]:
        return self._dofs, self._n_owned

    def set(self, arr: npt.NDArray[Any]) -> None:
        if self._dofs.size > 0:
            arr[self._dofs] = 0.0


class _ModeVector:
    """Lightweight vector wrapper matching DOLFINx ``Function.x`` for fake spaces."""

    def __init__(self, array: npt.NDArray[Any]) -> None:
        self.array = array

    def scatter_forward(self) -> None:
        return None


class _ModeFunction:
    """Lightweight Function wrapper matching DOLFINx ``Function`` for fake spaces."""

    def __init__(self, V: Any, array: npt.NDArray[Any]) -> None:
        self.function_space = V
        self.x = _ModeVector(array)


def _resolve_pmg_degrees(
    fine_degree: int,
    degrees: Literal["auto"] | Sequence[int],
) -> tuple[int, ...]:
    """Resolve polynomial degree schedule ordered coarsest-to-finest."""
    if degrees == "auto":
        if fine_degree < 2:
            raise ValueError(f"Auto PMG requires polynomial degree >= 2, got p={fine_degree}.")
        return (1, int(fine_degree)) if fine_degree <= 3 else (1, 2, int(fine_degree))

    degs = tuple(int(d) for d in degrees)
    if len(degs) < 2:
        raise ValueError(f"PMG degrees must contain at least 2 entries, got {degs}.")
    if any(d < 1 for d in degs):
        raise ValueError(f"PMG degrees must all be >= 1, got {degs}.")
    if any(degs[i] >= degs[i + 1] for i in range(len(degs) - 1)):
        raise ValueError(f"PMG degrees must be strictly increasing, got {degs}.")
    if degs[-1] != int(fine_degree):
        raise ValueError(
            f"PMG finest degree ({degs[-1]}) must match the fine space degree ({fine_degree})."
        )
    return degs


def derive_coarse_element(V_fine: Any, degree: int) -> Any:
    """Derive a lower-order Basix UFL element matching family, cell, variant, and shape."""
    ufl_el = V_fine.ufl_element()
    be_f, _, _ = extract_basix_element(ufl_el)
    return basix.ufl.element(
        be_f.family,
        be_f.cell_type,
        int(degree),
        lagrange_variant=be_f.lagrange_variant,
        discontinuous=bool(be_f.discontinuous),
        shape=ufl_el.reference_value_shape,
    )


def derive_coarse_space(V_fine: Any, degree: int) -> Any:
    """Create a coarse DOLFINx ``FunctionSpace`` on the same mesh at ``degree``."""
    coarse_el = derive_coarse_element(V_fine, degree)
    if _is_dolfinx_object(V_fine):
        from dolfinx import fem as dfem

        return dfem.functionspace(V_fine.mesh, coarse_el)
    raise TypeError(
        "Auto-deriving coarse spaces requires a real DOLFINx FunctionSpace; "
        "pass explicit PMG(levels=...) for custom spaces."
    )


def derive_coarse_form(a_fine: ufl.Form, V_coarse: Any) -> ufl.Form:
    """Replace test/trial arguments of a bilinear UFL form onto ``V_coarse``."""
    args = a_fine.arguments()
    if len(args) != 2:
        raise ValueError(
            f"Auto-deriving coarse PMG form requires a bilinear form (2 arguments), "
            f"got {len(args)}."
        )
    replace_map: dict[Any, Any] = {}
    for arg in args:
        if arg.number() == 0:
            replace_map[arg] = ufl.TestFunction(V_coarse)
        elif arg.number() == 1:
            replace_map[arg] = ufl.TrialFunction(V_coarse)
        else:
            raise ValueError(f"Unexpected argument number {arg.number()} in bilinear form.")
    replaced: ufl.Form = ufl.replace(a_fine, replace_map)
    return replaced


def _scatter_bc_indicator(V: Any, mask: npt.NDArray[np.bool_]) -> npt.NDArray[np.bool_]:
    """Synchronize a boolean DOF indicator mask across MPI ghost DOFs."""
    if _is_dolfinx_object(V):
        from dolfinx import fem as dfem

        fn = dfem.Function(V)
        fn.x.array[:] = mask.astype(fn.x.array.dtype)
        fn.x.scatter_forward()
        return np.asarray(fn.x.array > 0.5, dtype=bool)
    if hasattr(V, "scatter_forward_array"):
        return np.asarray(V.scatter_forward_array(mask), dtype=bool)
    return mask


def project_coarse_bc_dofs(
    V_fine: Any,
    V_coarse: Any,
    fine_bcs: Sequence[Any] | None,
) -> npt.NDArray[np.int32]:
    """Project fine Dirichlet BC DOFs onto ``V_coarse`` per component via Basix entity DOFs."""
    if not fine_bcs:
        return np.empty(0, dtype=np.int32)

    bs = int(V_fine.dofmap.bs)
    if int(V_coarse.dofmap.bs) != bs:
        raise ValueError(
            f"Block size mismatch between fine ({bs}) and coarse ({V_coarse.dofmap.bs}) spaces."
        )

    imap_f = V_fine.dofmap.index_map
    n_fine_scalar = int(imap_f.size_local) + int(imap_f.num_ghosts)
    imap_c = V_coarse.dofmap.index_map
    n_coarse_scalar = int(imap_c.size_local) + int(imap_c.num_ghosts)

    bc_data = extract_bcs(V_fine, fine_bcs)
    fine_mask = np.zeros(n_fine_scalar * bs, dtype=bool)
    if bc_data.local_dofs.size > 0:
        fine_mask[bc_data.local_dofs] = True

    is_dist = comm_size(getattr(V_fine.mesh, "comm", None)) > 1
    if is_dist:
        fine_mask = _scatter_bc_indicator(V_fine, fine_mask)

    fine_mask_2d = fine_mask.reshape(n_fine_scalar, bs)
    be_f, _, _ = extract_basix_element(V_fine.ufl_element())
    be_c, _, _ = extract_basix_element(V_coarse.ufl_element())

    tdim = int(V_fine.mesh.topology.dim)
    n_owned_cells = int(V_fine.mesh.topology.index_map(tdim).size_local)
    dm_f = np.asarray(V_fine.dofmap.list[:n_owned_cells], dtype=np.int32)
    dm_c = np.asarray(V_coarse.dofmap.list[:n_owned_cells], dtype=np.int32)

    coarse_mask_2d = np.zeros((n_coarse_scalar, bs), dtype=bool)
    if n_owned_cells > 0:
        for c_ents, f_ents in zip(be_c.entity_dofs, be_f.entity_dofs, strict=True):
            for c_local, f_local in zip(c_ents, f_ents, strict=True):
                if not c_local or not f_local:
                    continue
                ent_constrained = np.all(fine_mask_2d[dm_f[:, f_local]], axis=1)
                for cl in c_local:
                    np.logical_or.at(coarse_mask_2d, dm_c[:, cl], ent_constrained)

    coarse_mask = coarse_mask_2d.ravel()
    if comm_size(getattr(V_coarse.mesh, "comm", None)) > 1:
        coarse_mask = _scatter_bc_indicator(V_coarse, coarse_mask)

    return np.flatnonzero(coarse_mask).astype(np.int32)


def make_coarse_homogeneous_bcs(
    V_coarse: Any,
    coarse_bc_dofs: npt.NDArray[np.int32],
    *,
    dtype: Any = np.float64,
) -> list[Any]:
    """Build homogeneous DirichletBC objects on ``V_coarse`` preserving per-component BCs."""
    if coarse_bc_dofs.size == 0:
        return []

    bs = int(V_coarse.dofmap.bs)
    np_dtype = np.dtype(dtype)
    if _is_dolfinx_object(V_coarse):
        from dolfinx import fem as dfem

        if bs == 1:
            return [dfem.dirichletbc(np_dtype.type(0.0), coarse_bc_dofs.astype(np.int32), V_coarse)]

        comp_dofs = [coarse_bc_dofs[coarse_bc_dofs % bs == c].astype(np.int32) for c in range(bs)]
        comp_nodes = [cd // bs for cd in comp_dofs]
        if all(np.array_equal(comp_nodes[0], cn) for cn in comp_nodes[1:]):
            val_shape = V_coarse.ufl_element().reference_value_shape or (bs,)
            return [
                dfem.dirichletbc(
                    np.zeros(val_shape, dtype=np_dtype),
                    comp_nodes[0].astype(np.int32),
                    V_coarse,
                )
            ]
        return [
            dfem.dirichletbc(np_dtype.type(0.0), comp_dofs[c], V_coarse.sub(c))
            for c in range(bs)
            if comp_dofs[c].size > 0
        ]

    n_owned_total = int(V_coarse.dofmap.index_map.size_local) * bs
    return [_ProjectedBC(coarse_bc_dofs, n_owned_total)]


def build_rigid_body_modes(V: Any, *, dtype: Any = np.float64) -> list[Any]:
    """Build exact 2D (3 modes) or 3D (6 modes) rigid-body modes for a vector ``FunctionSpace``."""
    bs = int(V.dofmap.bs)
    gdim = int(V.mesh.geometry.dim)
    if bs == 1 or bs != gdim or gdim not in (2, 3):
        raise ValueError(
            "Built-in 'rigid_body' modes require a 2D or 3D vector FunctionSpace with "
            f"block_size == gdim, got bs={bs}, gdim={gdim}."
        )

    coords = np.asarray(V.tabulate_dof_coordinates(), dtype=np.float64)[:, :gdim]
    n_nodes = coords.shape[0]
    raw_modes: list[npt.NDArray[np.float64]] = []

    if gdim == 2:
        t0 = np.zeros((n_nodes, 2), dtype=np.float64)
        t0[:, 0] = 1.0
        t1 = np.zeros((n_nodes, 2), dtype=np.float64)
        t1[:, 1] = 1.0
        r0 = np.empty((n_nodes, 2), dtype=np.float64)
        r0[:, 0] = -coords[:, 1]
        r0[:, 1] = coords[:, 0]
        raw_modes = [t0.ravel(), t1.ravel(), r0.ravel()]
    else:
        for axis in range(3):
            t = np.zeros((n_nodes, 3), dtype=np.float64)
            t[:, axis] = 1.0
            raw_modes.append(t.ravel())
        rx = np.zeros((n_nodes, 3), dtype=np.float64)
        rx[:, 1] = -coords[:, 2]
        rx[:, 2] = coords[:, 1]
        ry = np.zeros((n_nodes, 3), dtype=np.float64)
        ry[:, 0] = coords[:, 2]
        ry[:, 2] = -coords[:, 0]
        rz = np.zeros((n_nodes, 3), dtype=np.float64)
        rz[:, 0] = -coords[:, 1]
        rz[:, 1] = coords[:, 0]
        raw_modes.extend([rx.ravel(), ry.ravel(), rz.ravel()])

    if _is_dolfinx_object(V):
        from dolfinx import fem as dfem

        funcs: list[Any] = []
        for arr in raw_modes:
            fn = dfem.Function(V)
            fn.x.array[:] = arr.astype(fn.x.array.dtype)
            fn.x.scatter_forward()
            funcs.append(fn)
        return funcs

    np_dtype = np.dtype(dtype)
    return [_ModeFunction(V, arr.astype(np_dtype)) for arr in raw_modes]


def _near_nullspace_to_cuda_vecs(
    near_nullspace: Sequence[Any],
    bcs: Sequence[Any] | None = None,
) -> list[Any]:
    """Upload near-nullspace modes to GPU vecs, zeroing owned BC DOFs without mutating inputs."""
    if not near_nullspace:
        return []

    st = petsc_scalar_type()
    np_dtype = np.float32 if st == "float32" else np.float64

    has_vecs = any(is_petsc_cuda_vec(fn) for fn in near_nullspace)
    if has_vecs and all(is_petsc_cuda_vec(fn) for fn in near_nullspace):
        vecs: list[Any] = []
        try:
            for src in near_nullspace:
                v = src.duplicate()
                src.copy(v)
                vecs.append(v)
        except Exception:
            for v in vecs:
                v.destroy()
            raise
        return vecs

    if not bcs:
        return [function_to_cuda_vec(fn) for fn in near_nullspace]

    V = near_nullspace[0].function_space
    owned_bc = extract_bcs(V, bcs, dtype=np_dtype).owned_dofs
    if owned_bc.size == 0:
        return [function_to_cuda_vec(fn) for fn in near_nullspace]

    bs = int(V.dofmap.bs)
    n_owned = int(V.dofmap.index_map.size_local) * bs
    comm = getattr(V.mesh, "comm", None)
    cc = _import_cuda_core()
    stream = get_petsc_stream()
    vecs = []
    try:
        for fn in near_nullspace:
            if is_petsc_cuda_vec(fn):
                vec = fn.duplicate()
                fn.copy(vec)
                vecs.append(vec)
                continue
            host = np.array(fn.x.array[:n_owned], dtype=np_dtype, copy=True)
            host[owned_bc] = 0.0
            vec = create_cuda_vec(n_owned, comm=comm, block_size=bs)
            vecs.append(vec)
            hbuf = cc.Buffer.from_handle(host.ctypes.data, host.nbytes, owner=host)
            with petsc_vec_buffer(vec, "w") as d_vec:
                d_vec.copy_from(hbuf, stream=stream)
        stream.sync()
    except Exception:
        for v in vecs:
            v.destroy()
        raise
    return vecs


def assemble_coarse_matrix(
    a_coarse: ufl.Form,
    *,
    bcs: Sequence[Any] | None = None,
    mat_type: str = "aijcusparse",
    diagonal: float = 1.0,
    near_nullspace: NullspaceSpec | None = None,
) -> Any:
    """Assemble a coarse-level bilinear form on CPU via DOLFINx and convert to GPU PETSc ``Mat``.

    Produces a PETSc ``MATAIJCUSPARSE`` (serial ``seqaijcusparse`` or MPI ``mpiaijcusparse``)
    matrix with symmetric Dirichlet BC elimination matching ``MatShell`` and ``PTransferMat``,
    ready for GPU-resident ``PCGAMG`` / ``PCHYPRE`` / direct coarse solves inside ``PMultigrid``.
    """
    from dolfinx import fem
    from dolfinx.fem import petsc as fem_petsc

    PETSc = _import_petsc()
    a_compiled = fem.form(a_coarse)
    bc_list = list(bcs) if bcs is not None else []
    A = fem_petsc.assemble_matrix(a_compiled, bcs=bc_list, diag=diagonal)
    A.assemble()
    bs = int(A.getBlockSize())
    if mat_type:
        A.convert(mat_type)
        if bs > 1 and int(A.getBlockSize()) != bs:
            A.setBlockSize(bs)

    ns_cfg = normalize_nullspace(near_nullspace)
    if ns_cfg is not None:
        nns_constant = bool(ns_cfg.constant or ns_cfg.mode == "constant")
        nns_funcs: list[Any] = list(ns_cfg.vectors)
        if ns_cfg.mode == "rigid_body":
            V_coarse = a_coarse.arguments()[0].ufl_function_space()
            nns_funcs = build_rigid_body_modes(V_coarse)

        if nns_funcs:
            raw_vecs = _near_nullspace_to_cuda_vecs(nns_funcs, bcs=bc_list)
            ortho: list[Any] = []
            ns: Any | None = None
            try:
                ortho = orthonormalize_cuda_vecs(raw_vecs)
                if ortho:
                    comm = A.getComm()
                    ns = PETSc.NullSpace().create(constant=nns_constant, vectors=ortho, comm=comm)
                    A.setNearNullSpace(ns)
            finally:
                if ns is not None:
                    ns.destroy()
                for v in ortho:
                    v.destroy()
                for v in raw_vecs:
                    v.destroy()
        elif nns_constant:
            comm = A.getComm()
            ns = PETSc.NullSpace().create(constant=True, comm=comm)
            try:
                A.setNearNullSpace(ns)
            finally:
                ns.destroy()

    return A


def _prefix_options(
    options: Mapping[str, Any] | None,
    prefix: str,
) -> dict[str, Any]:
    if not options:
        return {}
    out: dict[str, Any] = {}
    for key, val in options.items():
        full = key if key.startswith(prefix) else f"{prefix}{key}"
        out[full] = val
    return out


def build_pmg_for_space(
    a_fine: ufl.Form,
    V_fine: Any,
    fine_bcs: Sequence[Any] | None,
    pmg_cfg: PMG,
    *,
    fine_shell: MatShell | None = None,
    owns_fine_shell: bool = False,
    cell_tags: Any | None = None,
    facet_tags: Any | None = None,
    compile_options: CompileOptions | None = None,
    device_id: int | None = None,
) -> PMultigrid:
    """Build a :class:`PMultigrid` hierarchy from a ``PMG`` config (auto-derived or explicit)."""
    st = petsc_scalar_type()
    np_dtype = np.float32 if st == "float32" else np.float64
    comm = getattr(V_fine.mesh, "comm", None)
    fine_bc_list = list(fine_bcs) if fine_bcs is not None else []

    if pmg_cfg.levels is not None:
        if len(pmg_cfg.levels) < 2:
            raise ValueError("PMG(levels=...) requires at least 2 (form, space) entries.")
        a_levels = [lvl_form for lvl_form, _ in pmg_cfg.levels]
        spaces = [lvl_space for _, lvl_space in pmg_cfg.levels]
        if pmg_cfg.bcs is not None:
            if len(pmg_cfg.bcs) != len(spaces):
                raise ValueError(
                    f"Expected {len(spaces)} per-level BC lists in PMG(bcs=...), "
                    f"got {len(pmg_cfg.bcs)}."
                )
            bcs_levels: list[list[Any]] = [list(b) if b is not None else [] for b in pmg_cfg.bcs]
        else:
            bcs_levels = []
            for V_c in spaces[:-1]:
                c_dofs = project_coarse_bc_dofs(V_fine, V_c, fine_bc_list)
                bcs_levels.append(make_coarse_homogeneous_bcs(V_c, c_dofs, dtype=np_dtype))
            bcs_levels.append(fine_bc_list)
    else:
        be_f, _, _ = extract_basix_element(V_fine.ufl_element())
        degrees = _resolve_pmg_degrees(int(be_f.degree), pmg_cfg.degrees)
        a_levels = []
        spaces = []
        bcs_levels = []
        for deg in degrees[:-1]:
            V_c = derive_coarse_space(V_fine, deg)
            a_c = derive_coarse_form(a_fine, V_c)
            c_dofs = project_coarse_bc_dofs(V_fine, V_c, fine_bc_list)
            bcs_c = make_coarse_homogeneous_bcs(V_c, c_dofs, dtype=np_dtype)
            a_levels.append(a_c)
            spaces.append(V_c)
            bcs_levels.append(bcs_c)
        a_levels.append(a_fine)
        spaces.append(V_fine)
        bcs_levels.append(fine_bc_list)

    sm = normalize_smoother(pmg_cfg.smoother)
    smoother_pc_type = "block_jacobi" if isinstance(sm.pc, BlockJacobi) else str(sm.pc)
    c_ksp, c_pc, c_rtol, c_max_it, c_opts, needs_assembled = normalize_pmg_coarse(pmg_cfg.coarse)

    merged_opts: dict[str, Any] = {}
    merged_opts.update(_prefix_options(sm.petsc_options, "mg_levels_"))
    merged_opts.update(_prefix_options(c_opts, "mg_coarse_"))
    if pmg_cfg.petsc_options:
        merged_opts.update(pmg_cfg.petsc_options)

    nns_cfg = normalize_nullspace(pmg_cfg.coarse_near_nullspace)
    coarse_nns_funcs: list[Any] = []
    coarse_nns_const = False
    if nns_cfg is not None:
        if nns_cfg.mode == "rigid_body":
            coarse_nns_funcs = build_rigid_body_modes(spaces[0], dtype=np_dtype)
            coarse_nns_const = False
        elif nns_cfg.mode == "constant" or nns_cfg.constant:
            coarse_nns_funcs = list(nns_cfg.vectors)
            coarse_nns_const = True
        else:
            coarse_nns_funcs = list(nns_cfg.vectors)
            coarse_nns_const = False

    n_levels = len(a_levels)
    owned_meshes: list[MeshGPU] = []
    levels: list[tuple[ufl.Form, MeshGPU, Any]] = []
    level_coeff_arrays: list[dict[Any, npt.NDArray[Any]] | None] = []
    level_coeff_dofmaps: list[dict[Any, npt.NDArray[np.int32]] | None] = []
    level_constants: list[dict[Any, Any] | None] = []
    assembled_coarse: Any | None = None
    pmg: PMultigrid | None = None

    try:
        for lvl, (a_l, V_l) in enumerate(zip(a_levels, spaces, strict=True)):
            bcs_l = bcs_levels[lvl]
            if lvl == n_levels - 1 and fine_shell is not None:
                m_l = fine_shell.mesh
                level_coeff_arrays.append(None)
                level_coeff_dofmaps.append(None)
                level_constants.append(None)
            else:
                info_l = extract_form_data(
                    a_l, V=V_l, cell_tags=cell_tags, facet_tags=facet_tags, dtype=np_dtype
                )
                m_l = mesh_for_extracted_forms(
                    V_l, info_l, bcs=bcs_l, scalar_type=st, device_id=device_id
                )
                owned_meshes.append(m_l)
                level_coeff_arrays.append(info_l.coeff_arrays or None)
                level_coeff_dofmaps.append(info_l.coeff_dofmaps or None)
                level_constants.append(info_l.constants_map or None)
            levels.append((a_l, m_l, V_l.ufl_element()))

        owns_coarse = False
        effective_coarse = pmg_cfg.coarse_mat
        if effective_coarse is None and needs_assembled:
            assembled_coarse = assemble_coarse_matrix(
                a_levels[0],
                bcs=bcs_levels[0],
                mat_type=pmg_cfg.coarse_mat_type,
                near_nullspace=nns_cfg,
            )
            effective_coarse = assembled_coarse
            owns_coarse = True

        pmg = PMultigrid(
            levels,
            comm=comm,
            coarse_mat=effective_coarse,
            owns_coarse_mat=owns_coarse,
            fine_shell=fine_shell,
            owns_fine_shell=owns_fine_shell,
            level_coeff_arrays=level_coeff_arrays,
            level_coeff_dofmaps=level_coeff_dofmaps,
            level_constants=level_constants,
            smoother_its=sm.steps,
            smoother_type=sm.method,
            smoother_pc_type=smoother_pc_type,
            coarse_ksp_type=c_ksp,
            coarse_pc_type=c_pc,
            coarse_rtol=c_rtol if c_rtol is not None else 1e-6,
            coarse_max_it=c_max_it if c_max_it is not None else 100,
            cycle_type=pmg_cfg.cycle,
            mg_type=pmg_cfg.mg_type,
            petsc_options=merged_opts or None,
            compile_options=compile_options,
            owned_meshes=owned_meshes,
        )
        # Ownership of assembled_coarse and owned_meshes transferred to pmg
        assembled_coarse = None

        if nns_cfg is not None and not owns_coarse:
            if coarse_nns_funcs:
                raw_vecs = _near_nullspace_to_cuda_vecs(coarse_nns_funcs, bcs=bcs_levels[0])
                try:
                    pmg.set_coarse_near_nullspace(raw_vecs, constant=coarse_nns_const)
                finally:
                    for v in raw_vecs:
                        v.destroy()
            elif coarse_nns_const:
                pmg.set_coarse_near_nullspace((), constant=True)
    except Exception:
        if pmg is not None:
            pmg.close()
        else:
            if assembled_coarse is not None:
                assembled_coarse.destroy()
            for m in owned_meshes:
                m.close()
        raise

    return pmg
