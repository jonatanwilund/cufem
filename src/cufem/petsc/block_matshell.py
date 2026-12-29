"""Mixed-space block PETSc MatNest wrapper for GPU-resident PCFIELDSPLIT solves."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import ufl

from cufem.cufc.frontend.ufl_analysis import extract_block_forms
from cufem.cufc.jit.nvrtc_backend import CompileOptions, compile_cuda_kernel
from cufem.petsc.matshell import _BC_LIFT_HELPERS, MatShell
from cufem.petsc.vec_interop import (
    _import_petsc,
    comm_size,
    create_cuda_vec,
    get_petsc_stream,
    mpi_compile_guard,
    petsc_scalar_type,
    petsc_vec_buffer,
)
from cufem.runtime.mesh_gpu import MeshGPU

_SUBTRACT_VEC_KERNEL = """
extern "C" __global__ void __launch_bounds__(256)
cufc_sub_inplace(int n, const {ctype}* __restrict__ a, {ctype}* __restrict__ b) {{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {{
        b[i] -= a[i];
    }}
}}
""".lstrip()


class BlockMatShell:
    """Decompose a mixed-element bilinear UFL form into a GPU-resident PETSc ``MatNest``.

    Uses ``ufl.extract_blocks(form)`` to compile each non-zero block ``(i, j)`` as a
    separate ``MatShell`` (preventing register explosion across mixed polynomial orders
    such as Taylor-Hood ``P2-P1`` Stokes) and wires them into a ``VECCUDA`` ``MatNest``
    ready for ``KSP`` + ``PCFIELDSPLIT``.
    """

    def __init__(
        self,
        form: ufl.Form,
        meshes: list[MeshGPU],
        *,
        comm: Any | None = None,
        coeff_arrays: Mapping[Any, npt.NDArray[Any]] | None = None,
        coeff_dofmaps: Mapping[Any, npt.NDArray[Any]] | None = None,
        constants: Mapping[Any, Any] | npt.NDArray[Any] | Sequence[float] | None = None,
        P_form: ufl.Form | None = None,
        max_regs_32bit: int = 64,
        compile_options: CompileOptions | None = None,
        warn_on_spills: bool = True,
    ) -> None:
        PETSc = _import_petsc()
        self.comm = comm if comm is not None else PETSc.COMM_SELF
        self.meshes = meshes

        blocks = extract_block_forms(form)
        n_rows = len(blocks)
        n_cols = len(blocks[0])
        if n_rows != len(meshes) or n_cols != len(meshes):
            raise ValueError(
                f"Expected {n_rows}x{n_cols} block meshes, got {len(meshes)}."
            )

        coeff_arrays_by_obj: dict[ufl.Coefficient, npt.NDArray[Any]] = {}
        if coeff_arrays:
            form_coeffs = form.coefficients()
            for key, arr in coeff_arrays.items():
                c_obj = form_coeffs[key] if isinstance(key, int) else key
                coeff_arrays_by_obj[c_obj] = arr

        coeff_dms_by_obj: dict[ufl.Coefficient, npt.NDArray[Any]] = {}
        if coeff_dofmaps:
            form_coeffs = form.coefficients()
            for key, dm_arr in coeff_dofmaps.items():
                c_obj = form_coeffs[key] if isinstance(key, int) else key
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
                    blk_cdms = {
                        c: dm for c, dm in coeff_dms_by_obj.items() if c in blk_coeff_set
                    }
                    shell = MatShell(
                        blk_form,
                        meshes[i],
                        trial_mesh=meshes[j],
                        comm=self.comm,
                        coeff_arrays=blk_carrs or None,
                        coeff_dofmaps=blk_cdms or None,
                        constants=constants,
                        compile_diagonal=(i == j),
                        max_regs_32bit=max_regs_32bit,
                        compile_options=compile_options,
                        warn_on_spills=warn_on_spills,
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
                P_form,
                meshes,
                comm=self.comm,
                coeff_arrays=coeff_arrays_by_obj or None,
                coeff_dofmaps=coeff_dms_by_obj or None,
                constants=constants,
                max_regs_32bit=max_regs_32bit,
                compile_options=compile_options,
                warn_on_spills=warn_on_spills,
            )
            if P_form is not None
            else None
        )
        self._nullspaces: list[Any] = []
        self._extract_bc_kernel: Any | None = None
        self._sub_kernel: Any | None = None
        self._destroyed = False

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
        if self._extract_bc_kernel is None or self._sub_kernel is None:
            ctype = "float" if petsc_scalar_type() == "float32" else "double"
            dev_id = self.meshes[0].device_id
            self._extract_bc_kernel = mpi_compile_guard(
                self.comm,
                lambda: compile_cuda_kernel(
                    _BC_LIFT_HELPERS.format(ctype=ctype),
                    "cufc_extract_bc_only",
                    device_id=dev_id,
                    block_size=256,
                    warn_on_spills=False,
                ),
            )
            self._sub_kernel = mpi_compile_guard(
                self.comm,
                lambda: compile_cuda_kernel(
                    _SUBTRACT_VEC_KERNEL.format(ctype=ctype),
                    "cufc_sub_inplace",
                    device_id=dev_id,
                    block_size=256,
                    warn_on_spills=False,
                ),
            )

        b_vecs = b_nest.getNestSubVecs()
        g_vecs = g_nest.getNestSubVecs() if g_nest is not None else None
        n_blocks = len(self.meshes)
        is_dist = comm_size(self.comm) > 1

        # Find row/col HaloExchange handles for each block index (if MPI-distributed)
        row_halos: list[Any | None] = [None] * n_blocks
        col_halos: list[Any | None] = [None] * n_blocks
        if is_dist:
            for i in range(n_blocks):
                for j in range(n_blocks):
                    sh = self.sub_shells[i][j]
                    if sh is not None:
                        if row_halos[i] is None:
                            row_halos[i] = sh._row_halo
                        if col_halos[j] is None:
                            col_halos[j] = sh._col_halo

        # 1. Extract g_{bc, j} (zero on interior, g on BC DOFs) for every block with BCs
        d_g_bc_list: list[Any | None] = [None] * n_blocks
        g_bc_owned_vecs: list[Any | None] = [None] * n_blocks
        owned_tmp: list[Any] = []
        owned_petsc_vecs: list[Any] = []
        try:
            for j, mesh_j in enumerate(self.meshes):
                c_halo = col_halos[j]
                if c_halo is not None:
                    has_bc_j = c_halo.allreduce_any(mesh_j.d_bc_mask is not None)
                    if not has_bc_j:
                        continue
                    g_bc_owned = c_halo.create_global_vec()
                    owned_petsc_vecs.append(g_bc_owned)
                    nj_owned = mesh_j.num_owned_total_dofs
                    grid_j = (nj_owned + 255) // 256
                    if mesh_j.d_bc_mask is not None and nj_owned > 0:
                        with petsc_vec_buffer(g_bc_owned, "w") as d_g_bc:
                            if g_vecs is not None:
                                with petsc_vec_buffer(g_vecs[j], "r") as d_gj:
                                    self._extract_bc_kernel.launch(
                                        self._stream,
                                        grid_j,
                                        256,
                                        np.int32(nj_owned),
                                        mesh_j.d_bc_mask,
                                        d_gj,
                                        d_g_bc,
                                    )
                            elif mesh_j.d_bc_values is not None:
                                self._extract_bc_kernel.launch(
                                    self._stream,
                                    grid_j,
                                    256,
                                    np.int32(nj_owned),
                                    mesh_j.d_bc_mask,
                                    mesh_j.d_bc_values,
                                    d_g_bc,
                                )
                            else:
                                g_bc_owned.zeroEntries()
                    else:
                        g_bc_owned.zeroEntries()
                    g_bc_owned_vecs[j] = g_bc_owned
                    # Forward-scatter owned BC values into a local vec so ghost BC DOFs match
                    g_bc_loc = c_halo.create_local_vec()
                    owned_petsc_vecs.append(g_bc_loc)
                    c_halo.global_to_local(g_bc_owned, g_bc_loc)
                    d_g_bc_list[j] = g_bc_loc
                else:
                    if mesh_j.d_bc_mask is None:
                        continue
                    nj = mesh_j.total_dofs
                    d_g_bc = mesh_j.device.allocate(
                        nj * mesh_j.dtype.itemsize, stream=self._stream
                    )
                    owned_tmp.append(d_g_bc)
                    grid_j = (nj + 255) // 256
                    if g_vecs is not None:
                        with petsc_vec_buffer(g_vecs[j], "r") as d_gj:
                            self._extract_bc_kernel.launch(
                                self._stream,
                                grid_j,
                                256,
                                np.int32(nj),
                                mesh_j.d_bc_mask,
                                d_gj,
                                d_g_bc,
                            )
                    elif mesh_j.d_bc_values is not None:
                        self._extract_bc_kernel.launch(
                            self._stream,
                            grid_j,
                            256,
                            np.int32(nj),
                            mesh_j.d_bc_mask,
                            mesh_j.d_bc_values,
                            d_g_bc,
                        )
                    else:
                        d_g_bc.fill(0, stream=self._stream)
                    d_g_bc_list[j] = d_g_bc

            # 2. For each block row i, subtract sum_j A_{ij, raw} g_{bc, j} and set b_i[bc_i] = g_i
            for i, mesh_i in enumerate(self.meshes):
                r_halo = row_halos[i]
                if r_halo is not None:
                    tmp_owned = r_halo.create_global_vec()
                    owned_petsc_vecs.append(tmp_owned)
                    for j, shell in enumerate(self.sub_shells[i]):
                        g_bc_loc_j = d_g_bc_list[j]
                        if shell is None or g_bc_loc_j is None:
                            continue
                        mesh_j = self.meshes[j]
                        saved_mi = mesh_i.d_bc_mask
                        saved_mj = mesh_j.d_bc_mask
                        mesh_i.d_bc_mask = None
                        mesh_j.d_bc_mask = None
                        try:
                            with (
                                petsc_vec_buffer(g_bc_loc_j, "r") as d_gj_loc,
                                petsc_vec_buffer(r_halo.y_local, "w") as d_yl,
                            ):
                                shell.action_op.apply_device(
                                    mesh_i,
                                    d_gj_loc,
                                    d_yl,
                                    stream=self._stream,
                                    coeff_buffers=shell._action_coeff_buffers,
                                    coeff_dofmaps=shell._action_coeff_dms or None,
                                    constants_buffer=shell._constants_buffer,
                                    zero_output=True,
                                    trial_mesh=None if (mesh_j is mesh_i) else mesh_j,
                                    trial_bc_mask=np.uint64(0),
                                    apply_bc_identity=False,
                                )
                        finally:
                            mesh_i.d_bc_mask = saved_mi
                            mesh_j.d_bc_mask = saved_mj
                        r_halo.local_to_global_add(r_halo.y_local, tmp_owned, zero_output=True)
                        b_vecs[i].axpy(-1.0, tmp_owned)
                    g_own_i = g_bc_owned_vecs[i]
                    if mesh_i.d_bc_mask is not None and g_own_i is not None:
                        with (
                            petsc_vec_buffer(b_vecs[i], "rw") as d_bi,
                            petsc_vec_buffer(g_own_i, "r") as d_gi,
                        ):
                            mesh_i.apply_bc_values(
                                d_bi, d_values=d_gi, owned_only=True, stream=self._stream
                            )
                else:
                    ni = mesh_i.total_dofs
                    grid_i = (ni + 255) // 256
                    d_tmp = mesh_i.device.allocate(
                        ni * mesh_i.dtype.itemsize, stream=self._stream
                    )
                    owned_tmp.append(d_tmp)
                    with petsc_vec_buffer(b_vecs[i], "rw") as d_bi:
                        for j, shell in enumerate(self.sub_shells[i]):
                            d_g_bc_j = d_g_bc_list[j]
                            if shell is None or d_g_bc_j is None:
                                continue
                            mesh_j = self.meshes[j]
                            saved_mi = mesh_i.d_bc_mask
                            saved_mj = mesh_j.d_bc_mask
                            mesh_i.d_bc_mask = None
                            mesh_j.d_bc_mask = None
                            try:
                                shell.action_op.apply_device(
                                    mesh_i,
                                    d_g_bc_j,
                                    d_tmp,
                                    stream=self._stream,
                                    coeff_buffers=shell._action_coeff_buffers,
                                    coeff_dofmaps=shell._action_coeff_dms or None,
                                    constants_buffer=shell._constants_buffer,
                                    zero_output=True,
                                    trial_mesh=None if (mesh_j is mesh_i) else mesh_j,
                                    trial_bc_mask=np.uint64(0),
                                    apply_bc_identity=False,
                                )
                            finally:
                                mesh_i.d_bc_mask = saved_mi
                                mesh_j.d_bc_mask = saved_mj
                            self._sub_kernel.launch(
                                self._stream, grid_i, 256, np.int32(ni), d_tmp, d_bi
                            )
                        if mesh_i.d_bc_mask is not None and d_g_bc_list[i] is not None:
                            mesh_i.apply_bc_values(
                                d_bi, d_values=d_g_bc_list[i], stream=self._stream
                            )
        finally:
            for v in owned_petsc_vecs:
                v.destroy()
            for buf in owned_tmp:
                buf.close()

    def destroy(self) -> None:
        if self._destroyed:
            return
        for ns in self._nullspaces:
            ns.destroy()
        self._nullspaces.clear()
        if self.p_shell is not None:
            self.p_shell.destroy()
            self.p_shell = None
        self._mat.destroy()
        for row in self.sub_shells:
            for sh in row:
                if sh is not None:
                    sh.destroy()
        self._destroyed = True

    def __enter__(self) -> BlockMatShell:
        return self

    def __exit__(self, *_: object) -> None:
        self.destroy()
