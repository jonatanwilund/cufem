"""Mixed-space block PETSc MatNest wrapper for GPU-resident PCFIELDSPLIT solves."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy.typing as npt
import ufl

from cufem.cufc.frontend.ufl_analysis import extract_block_forms
from cufem.cufc.jit.introspection import KernelStats
from cufem.cufc.jit.nvrtc_backend import CompileOptions
from cufem.petsc._bc import compile_extract_bc_kernel, extract_bc_for_lift
from cufem.petsc.matshell import MatShell
from cufem.petsc.vec_interop import (
    _import_petsc,
    comm_size,
    create_cuda_vec,
    get_petsc_stream,
    petsc_scalar_type,
    petsc_vec_buffer,
)
from cufem.runtime.mesh_gpu import MeshGPU


class BlockMatShell:
    """Decompose a mixed-element bilinear UFL form into a GPU-resident PETSc ``MatNest``.

    Uses ``ufl.extract_blocks(form)`` to compile each non-zero block ``(i, j)`` as a
    separate ``MatShell`` (preventing register explosion across mixed polynomial orders
    such as Taylor-Hood ``P2-P1`` Stokes) and wires them into a ``VECCUDA`` ``MatNest``
    ready for ``KSP`` + ``PCFIELDSPLIT``.
    """

    def __init__(
        self,
        form: ufl.Form | Sequence[Sequence[ufl.Form | None]],
        meshes: list[MeshGPU],
        *,
        comm: Any | None = None,
        coeff_arrays: Mapping[Any, npt.NDArray[Any]] | None = None,
        coeff_dofmaps: Mapping[Any, npt.NDArray[Any]] | None = None,
        constants: Mapping[Any, Any] | npt.NDArray[Any] | Sequence[float] | None = None,
        P: ufl.Form | Sequence[Sequence[ufl.Form | None]] | None = None,
        compile_options: CompileOptions | None = None,
        owned_meshes: Sequence[MeshGPU] = (),
    ) -> None:
        PETSc = _import_petsc()
        self.comm = comm if comm is not None else PETSc.COMM_SELF
        self.meshes = meshes
        self._compile_options: CompileOptions = compile_options or CompileOptions()

        is_nested = isinstance(form, Sequence) and not isinstance(form, (str, bytes))
        if is_nested:
            blocks: list[list[ufl.Form | None]] = [
                [cell for cell in row]
                for row in form  # type: ignore[union-attr]
            ]
            if not blocks or any(len(row) != len(blocks) for row in blocks):
                raise ValueError("Nested BlockMatShell expects a non-empty square form matrix.")
        else:
            blocks = extract_block_forms(form)  # type: ignore[arg-type]

        n_rows = len(blocks)
        n_cols = len(blocks[0])
        if n_rows != len(meshes) or n_cols != len(meshes):
            raise ValueError(f"Expected {n_rows}x{n_cols} block meshes, got {len(meshes)}.")

        coeff_arrays_by_obj: dict[ufl.Coefficient, npt.NDArray[Any]] = {}
        if coeff_arrays:
            form_coeffs = () if is_nested else form.coefficients()  # type: ignore[union-attr]
            for key, arr in coeff_arrays.items():
                if isinstance(key, int):
                    if is_nested:
                        raise TypeError(
                            "Nested BlockMatShell coeff_arrays must be keyed by ufl.Coefficient."
                        )
                    c_obj = form_coeffs[key]
                else:
                    c_obj = key
                coeff_arrays_by_obj[c_obj] = arr

        coeff_dms_by_obj: dict[ufl.Coefficient, npt.NDArray[Any]] = {}
        if coeff_dofmaps:
            form_coeffs = () if is_nested else form.coefficients()  # type: ignore[union-attr]
            for key, dm_arr in coeff_dofmaps.items():
                if isinstance(key, int):
                    if is_nested:
                        raise TypeError(
                            "Nested BlockMatShell coeff_dofmaps must be keyed by ufl.Coefficient."
                        )
                    c_obj = form_coeffs[key]
                else:
                    c_obj = key
                coeff_dms_by_obj[c_obj] = dm_arr

        self.sub_shells: list[list[MatShell | None]] = []
        sub_mats: list[list[Any]] = []

        for i in range(n_rows):
            row_shells: list[MatShell | None] = []
            row_mats: list[Any] = []
            for j in range(n_cols):
                blk_form = blocks[i][j]
                if blk_form is None:
                    row_shells.append(None)
                    row_mats.append(None)
                else:
                    blk_coeff_set = set(blk_form.coefficients())
                    blk_carrs = {
                        c: arr for c, arr in coeff_arrays_by_obj.items() if c in blk_coeff_set
                    }
                    blk_cdms = {c: dm for c, dm in coeff_dms_by_obj.items() if c in blk_coeff_set}
                    blk_consts: Any = None
                    if constants is not None:
                        if isinstance(constants, Mapping):
                            blk_const_set = set(blk_form.constants())
                            blk_consts = {
                                k: v for k, v in constants.items() if k in blk_const_set
                            } or None
                        else:
                            blk_consts = constants
                    shell = MatShell(
                        blk_form,
                        meshes[i],
                        trial_mesh=meshes[j],
                        comm=self.comm,
                        coeff_arrays=blk_carrs or None,
                        coeff_dofmaps=blk_cdms or None,
                        constants=blk_consts,
                        compile_diagonal=(i == j),
                        compile_options=self._compile_options,
                    )
                    row_shells.append(shell)
                    row_mats.append(shell.mat)
            self.sub_shells.append(row_shells)
            sub_mats.append(row_mats)

        self._mat = PETSc.Mat().createNest(sub_mats, comm=self.comm)
        self._mat.setVecType(PETSc.Vec.Type.CUDA)
        self._mat.setUp()
        self._stream = get_petsc_stream()
        self.p_shell: BlockMatShell | None = (
            BlockMatShell(
                P,
                meshes,
                comm=self.comm,
                coeff_arrays=coeff_arrays_by_obj or None,
                coeff_dofmaps=coeff_dms_by_obj or None,
                constants=constants,
                compile_options=self._compile_options,
            )
            if P is not None
            else None
        )
        self._nullspaces: list[Any] = []
        self._extract_bc_kernel: Any | None = None
        self._owned_meshes: list[MeshGPU] = list(owned_meshes)
        self._closed = False

    @property
    def mat(self) -> Any:
        return self._mat

    @property
    def p_mat(self) -> Any:
        """Return the preconditioner ``MatNest`` (defaults to ``self.mat``)."""
        return self.p_shell.mat if self.p_shell is not None else self._mat

    def set_nullspace(
        self,
        vecs: Sequence[Any] = (),
        *,
        constant: bool = False,
        transpose: bool = False,
    ) -> Any:
        """Attach a PETSc ``MatNullSpace`` to this ``MatNest``."""
        PETSc = _import_petsc()
        ns = PETSc.NullSpace().create(constant=constant, vectors=list(vecs), comm=self.comm)
        self._mat.setNullSpace(ns)
        if transpose:
            self._mat.setTransposeNullSpace(ns)
        self._nullspaces.append(ns)
        return ns

    def set_near_nullspace(self, vecs: Sequence[Any], *, constant: bool = False) -> Any:
        """Attach a PETSc near-nullspace to this ``MatNest``."""
        PETSc = _import_petsc()
        ns = PETSc.NullSpace().create(constant=constant, vectors=list(vecs), comm=self.comm)
        self._mat.setNearNullSpace(ns)
        self._nullspaces.append(ns)
        return ns

    def create_nest_vec(self) -> Any:
        """Create a GPU-resident PETSc ``VECNEST`` composed of ``VECCUDA`` sub-vectors."""
        PETSc = _import_petsc()
        is_dist = comm_size(self.comm) > 1
        sub_vecs = [
            create_cuda_vec(
                m.num_owned_total_dofs,
                global_size=None if is_dist else m.total_dofs,
                comm=self.comm,
                block_size=m.block_size,
            )
            for m in self.meshes
        ]
        nest = PETSc.Vec().createNest(sub_vecs, comm=self.comm)
        for v in sub_vecs:
            v.destroy()
        return nest

    def get_fieldsplit_is(self) -> tuple[Any, ...]:
        """Return the PETSc ``IS`` tuple for configuring ``PCFIELDSPLIT``."""
        row_iss, _ = self._mat.getNestISs()
        return tuple(row_iss)

    def lift_rhs(self, b_nest: Any, g_nest: Any | None = None) -> None:
        """Apply inhomogeneous Dirichlet lifting across all ``MatNest`` blocks on GPU.

        Computes ``b_i <- b_i - sum_j A_{ij,raw} g_{bc,j}`` on interior DOFs and sets
        ``b_i[bc_i] = g_i[bc_i]`` for every block ``i`` with Dirichlet BCs. When
        ``g_nest`` is ``None``, reads boundary values directly from each block's
        ``meshes[j].d_bc_values``. Safe under MPI even when some ranks have zero local
        BC DOFs in a block.
        """
        if self._extract_bc_kernel is None:
            self._extract_bc_kernel = compile_extract_bc_kernel(
                self.comm, self.meshes[0].device_id, petsc_scalar_type()
            )

        b_vecs = b_nest.getNestSubVecs()
        g_vecs = g_nest.getNestSubVecs() if g_nest is not None else None
        n_blocks = len(self.meshes)
        is_dist = comm_size(self.comm) > 1

        col_halos: list[Any | None] = [None] * n_blocks
        if is_dist:
            for i in range(n_blocks):
                for j in range(n_blocks):
                    sh = self.sub_shells[i][j]
                    if sh is not None and col_halos[j] is None:
                        col_halos[j] = sh._col_halo

        g_bc_owned: list[Any | None] = [None] * n_blocks
        g_bc_action: list[Any | None] = [None] * n_blocks
        owned_tmp: list[Any] = []
        owned_petsc_vecs: list[Any] = []
        try:
            for j, mesh_j in enumerate(self.meshes):
                c_halo = col_halos[j]
                if c_halo is not None and not c_halo.allreduce_any(mesh_j.d_bc_mask is not None):
                    continue
                if c_halo is None and mesh_j.d_bc_mask is None:
                    continue
                g_src = g_vecs[j] if g_vecs is not None else mesh_j.d_bc_values
                g_own, g_act, pvecs, bufs = extract_bc_for_lift(
                    mesh_j, c_halo, g_src, self._extract_bc_kernel, self._stream
                )
                g_bc_owned[j] = g_own
                g_bc_action[j] = g_act
                owned_petsc_vecs.extend(pvecs)
                owned_tmp.extend(bufs)

            for i, mesh_i in enumerate(self.meshes):
                tmp_out = b_vecs[i].duplicate()
                owned_petsc_vecs.append(tmp_out)
                for j, shell in enumerate(self.sub_shells[i]):
                    g_act_j = g_bc_action[j]
                    if shell is None or g_act_j is None:
                        continue
                    shell._subtract_raw_bc_action(g_act_j, b_vecs[i], tmp_out=tmp_out)
                g_own_i = g_bc_owned[i]
                if mesh_i.d_bc_mask is not None and g_own_i is not None:
                    with petsc_vec_buffer(b_vecs[i], "rw") as d_bi:
                        if hasattr(g_own_i, "getCUDAHandle"):
                            with petsc_vec_buffer(g_own_i, "r") as d_gi:
                                mesh_i.apply_bc_values(
                                    d_bi, d_values=d_gi, owned_only=is_dist, stream=self._stream
                                )
                        else:
                            mesh_i.apply_bc_values(
                                d_bi, d_values=g_own_i, owned_only=is_dist, stream=self._stream
                            )
        finally:
            for v in owned_petsc_vecs:
                v.destroy()
            for buf in owned_tmp:
                buf.close()

    def mark_coefficients_dirty(self) -> None:
        """Propagate ``stateIncrease()`` and PC invalidation to sub-shells and ``p_shell``."""
        for row in self.sub_shells:
            for sh in row:
                if sh is not None:
                    sh.mark_coefficients_dirty()
        if self.p_shell is not None:
            self.p_shell.mark_coefficients_dirty()
        self._mat.stateIncrease()

    def update_coefficients(
        self,
        values: Mapping[Any, Any],
        *,
        sync: bool = True,
    ) -> None:
        """Update registered coefficients across matching sub-shells and ``p_shell``."""
        for row in self.sub_shells:
            for sh in row:
                if sh is None:
                    continue
                sub_vals = {k: v for k, v in values.items() if k in sh._coeff_bufs_by_obj}
                if sub_vals:
                    sh.update_coefficients(sub_vals, sync=False)
        if self.p_shell is not None:
            self.p_shell.update_coefficients(values, sync=False)
        if sync:
            self._stream.sync()
        self.mark_coefficients_dirty()

    def update_constants(
        self,
        constants: Mapping[ufl.Constant, Any],
        *,
        sync: bool = True,
    ) -> None:
        """Update UFL constants across all matching sub-shells and ``p_shell``."""
        for row in self.sub_shells:
            for sh in row:
                if sh is None or sh._const_table is None:
                    continue
                sub_consts = {
                    k: v for k, v in constants.items() if k in sh.action_op.form_spec.constants
                }
                if sub_consts:
                    sh.update_constants(sub_consts, sync=False)
        if self.p_shell is not None:
            self.p_shell.update_constants(constants, sync=False)
        if sync:
            self._stream.sync()
        self.mark_coefficients_dirty()

    def refresh_bcs(self) -> None:
        """Refresh cached BC flags and bindings across all sub-shells and ``p_shell``."""
        for row in self.sub_shells:
            for sh in row:
                if sh is not None:
                    sh.refresh_bcs()
        if self.p_shell is not None:
            self.p_shell.refresh_bcs()
        self._mat.stateIncrease()

    def kernel_stats(self) -> dict[str, KernelStats]:
        """Return compiled ``KernelStats`` keyed by ``block_{i}_{j}_*`` and ``p_*``."""
        stats: dict[str, KernelStats] = {}
        for i, row in enumerate(self.sub_shells):
            for j, sh in enumerate(row):
                if sh is None:
                    continue
                for k, v in sh.kernel_stats().items():
                    stats[f"block_{i}_{j}_{k}"] = v
        if self.p_shell is not None:
            for k, v in self.p_shell.kernel_stats().items():
                stats[f"p_{k}"] = v
        return stats

    def close(self) -> None:
        """Idempotently destroy the PETSc MatNest, sub-shells, and owned meshes."""
        if self._closed:
            return
        self._closed = True
        for ns in self._nullspaces:
            ns.destroy()
        self._nullspaces.clear()
        if self.p_shell is not None:
            self.p_shell.close()
            self.p_shell = None
        self._mat.destroy()
        for row in self.sub_shells:
            for sh in row:
                if sh is not None:
                    sh.close()
        for m in self._owned_meshes:
            m.close()
        self._owned_meshes.clear()

    def __enter__(self) -> BlockMatShell:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
