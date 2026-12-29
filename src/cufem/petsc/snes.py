"""GPU-resident matrix-free PETSc SNES wrapper with exact UFL Jacobian actions."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import ufl

from cufem.cufc.frontend.ufl_analysis import prepare_action_form, prepare_jacobian_action_form
from cufem.cufc.jit.introspection import _import_cuda_core
from cufem.cufc.jit.nvrtc_backend import CompileOptions, compile_cuda_kernel, to_device
from cufem.cufc.optimize.strategy import DofmapLayout
from cufem.petsc._constants import _const_flat_size, _ConstantTable
from cufem.petsc._halo import HaloExchange
from cufem.petsc.block_jacobi import BlockJacobiPC
from cufem.petsc.matshell import _operator_total_flops
from cufem.petsc.vec_interop import (
    _import_petsc,
    comm_size,
    create_cuda_vec,
    get_petsc_stream,
    is_cell_everywhere_form,
    mpi_compile_guard,
    petsc_scalar_type,
    petsc_vec_buffer,
    validate_cuda_vec,
)
from cufem.runtime.mesh_gpu import MeshGPU
from cufem.runtime.operator import BoundOperator, MatrixFreeOperator, compile_form

_SNES_BC_RESIDUAL_KERNEL = """
extern "C" __global__ void __launch_bounds__(256)
cufc_apply_snes_bc_residual(
    int n_bc,
    const int* __restrict__ bc_indices,
    const {ctype}* __restrict__ u,
    const {ctype}* __restrict__ g,
    {ctype}* __restrict__ r
) {{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n_bc) {{
        const int i = bc_indices[k];
        const {ctype} gval = (g != nullptr) ? g[i] : static_cast<{ctype}>(0);
        r[i] = u[i] - gval;
    }}
}}
""".lstrip()


class _SNESJacContext:
    def __init__(self, owner: SNESProblem) -> None:
        self._owner = owner

    def mult(self, mat: Any, dx: Any, y: Any) -> None:
        self._owner._jac_mult(dx, y)

    def getDiagonal(self, mat: Any, d: Any) -> None:  # noqa: N802
        self._owner._jac_diagonal(d)


class _SNESPCtx:
    def __init__(self, owner: SNESProblem) -> None:
        self._owner = owner

    def mult(self, mat: Any, dx: Any, y: Any) -> None:
        self._owner._p_mult(dx, y)

    def getDiagonal(self, mat: Any, d: Any) -> None:  # noqa: N802
        self._owner._p_diagonal(d)


class SNESProblem:
    """GPU-resident nonlinear FEM solver using PETSc ``SNES`` + exact matrix-free Jacobians.

    Given a rank-1 nonlinear residual ``F(u; v)`` and state coefficient ``u``, compiles:
      1. Residual evaluation ``F(u; v)`` (``mode="residual"``)
      2. Exact Jacobian-vector product ``J(u) * dx = ufl.action(ufl.derivative(F, u), dx)``
      3. Exact Jacobian diagonal ``diag(J(u))`` for GPU-resident ``PCJACOBI`` / Chebyshev

    During Newton iterations, ``computeJacobian`` only updates a GPU-side copy of the
    current state vector ``u`` (zero recompilation, zero host-device copies).
    """

    def __init__(
        self,
        residual_form: ufl.Form,
        state: ufl.Coefficient,
        mesh: MeshGPU,
        *,
        comm: Any | None = None,
        P_form: ufl.Form | None = None,
        g_bc: npt.NDArray[Any] | None = None,
        coeff_arrays: Mapping[Any, npt.NDArray[Any]] | None = None,
        coeff_dofmaps: Mapping[Any, npt.NDArray[Any]] | None = None,
        constants: Mapping[ufl.Constant, Any] | npt.NDArray[Any] | Sequence[float] | None = None,
        max_regs_32bit: int = 64,
        compile_options: CompileOptions | None = None,
        warn_on_spills: bool = True,
        cache_jacobian_data: bool = False,
    ) -> None:
        PETSc = _import_petsc()
        scalar_type = petsc_scalar_type()
        if mesh.scalar_type != scalar_type:
            raise ValueError(
                f"MeshGPU scalar_type={mesh.scalar_type!r} does not match "
                f"PETSc ScalarType={scalar_type!r}."
            )

        self.residual_form = residual_form
        self.p_form = P_form
        self.state = state
        self.mesh = mesh
        self.comm = comm if comm is not None else PETSc.COMM_SELF
        self.scalar_type = scalar_type
        self._max_regs_32bit = max_regs_32bit
        self._compile_options = compile_options
        self._warn_on_spills = warn_on_spills
        self._cache_jacobian_data = cache_jacobian_data
        self._qdata_dirty = True
        self._stream = get_petsc_stream()
        mesh.bind_stream(self._stream)

        # Build MPI halo exchange helper only when comm.size > 1 (zero serial overhead)
        self._halo: HaloExchange | None = (
            HaloExchange(mesh, self.comm, stream=self._stream)
            if comm_size(self.comm) > 1
            else None
        )
        self._use_overlap: bool = (
            self._halo is not None
            and self._halo.can_overlap
            and is_cell_everywhere_form(residual_form)
        )

        # 1. Compile residual F(u; v)
        self.residual_op: MatrixFreeOperator = mpi_compile_guard(
            self.comm,
            lambda: compile_form(
                residual_form,
                mode="residual",
                scalar_type=scalar_type,
                device_id=mesh.device_id,
                max_regs_32bit=max_regs_32bit,
                compile_options=compile_options,
                warn_on_spills=warn_on_spills,
                use_active_cells=self._use_overlap,
            ),
        )

        # 2. Compile exact Jacobian action J(u) * dx
        jac_form = ufl.derivative(residual_form, state)
        self._jac_form = jac_form
        jac_action_form, dx_coeff = prepare_jacobian_action_form(residual_form, state)
        self.jac_action_op: MatrixFreeOperator = mpi_compile_guard(
            self.comm,
            lambda: compile_form(
                jac_action_form,
                mode="action",
                action_coefficient=dx_coeff,
                scalar_type=scalar_type,
                device_id=mesh.device_id,
                max_regs_32bit=max_regs_32bit,
                compile_options=compile_options,
                warn_on_spills=warn_on_spills,
                cache_jacobian_data=cache_jacobian_data,
                use_active_cells=self._use_overlap,
            ),
        )

        # 3. Compile exact Jacobian diagonal diag(J(u))
        self.jac_diag_op: MatrixFreeOperator = mpi_compile_guard(
            self.comm,
            lambda: compile_form(
                jac_form,
                mode="diagonal",
                scalar_type=scalar_type,
                device_id=mesh.device_id,
                max_regs_32bit=max_regs_32bit,
                compile_options=compile_options,
                warn_on_spills=warn_on_spills,
            ),
        )

        self.p_action_op: MatrixFreeOperator | None = None
        self.p_diag_op: MatrixFreeOperator | None = None
        self._p_state_idx: int | None = None
        self._p_diag_state_idx: int | None = None
        self._p_const_buf: Any | None = None
        self._p_diag_const_buf: Any | None = None
        if P_form is not None:
            p_act_form, p_dx = prepare_action_form(P_form)
            self.p_action_op = mpi_compile_guard(
                self.comm,
                lambda: compile_form(
                    p_act_form,
                    mode="action",
                    action_coefficient=p_dx,
                    scalar_type=scalar_type,
                    device_id=mesh.device_id,
                    max_regs_32bit=max_regs_32bit,
                    compile_options=compile_options,
                    warn_on_spills=warn_on_spills,
                ),
            )
            self.p_diag_op = mpi_compile_guard(
                self.comm,
                lambda: compile_form(
                    P_form,
                    mode="diagonal",
                    scalar_type=scalar_type,
                    device_id=mesh.device_id,
                    max_regs_32bit=max_regs_32bit,
                    compile_options=compile_options,
                    warn_on_spills=warn_on_spills,
                ),
            )
            self._p_state_idx = self._find_coeff_index(self.p_action_op, state)
            self._p_diag_state_idx = self._find_coeff_index(self.p_diag_op, state)

        # Locate state coefficient index in each compiled form's reduced coefficient table
        self._res_state_idx = self._find_coeff_index(self.residual_op, state)
        self._jac_state_idx = self._find_coeff_index(self.jac_action_op, state)
        self._diag_state_idx = self._find_coeff_index(self.jac_diag_op, state)

        # Persistent GPU buffers (state snapshot for Jacobian, BC values g, aux coeffs/consts)
        self._owned_buffers: list[Any] = []
        self._u_jac_vec = (
            self._halo.create_local_vec()
            if self._halo is not None
            else create_cuda_vec(mesh.total_dofs, comm=self.comm, block_size=mesh.block_size)
        )
        self._u_jac_vec.set(0.0)

        self._d_g_bc: Any | None = None
        self._d_g_bc_compact: Any | None = None
        self._bc_res_g: Any = np.uint64(0)
        if g_bc is not None:
            self.update_g_bc(g_bc, sync=False)
        elif mesh.d_bc_values is not None:
            self._bc_res_g = mesh.d_bc_values

        self._res_coeff_bufs: dict[int, Any] = {}
        self._jac_coeff_bufs: dict[int, Any] = {}
        self._diag_coeff_bufs: dict[int, Any] = {}
        self._orig_coeff_bufs: dict[int, Any] = {}
        self._coeff_bufs_by_obj: dict[ufl.Coefficient, Any] = {}
        if coeff_arrays:
            uploaded: dict[ufl.Coefficient, Any] = {}
            for key, arr in coeff_arrays.items():
                orig_idx, c_obj = self._resolve_coeff_key(key)
                buf = to_device(
                    np.asarray(arr, dtype=mesh.dtype), device=mesh.device, stream=self._stream
                )
                self._owned_buffers.append(buf)
                self._orig_coeff_bufs[orig_idx] = buf
                self._coeff_bufs_by_obj[c_obj] = buf
                uploaded[c_obj] = buf
            for op, target in (
                (self.residual_op, self._res_coeff_bufs),
                (self.jac_action_op, self._jac_coeff_bufs),
                (self.jac_diag_op, self._diag_coeff_bufs),
            ):
                for idx, c_obj in enumerate(op.form_spec.coefficients):
                    if c_obj in uploaded:
                        target[idx] = uploaded[c_obj]

        self._res_coeff_dms: dict[int, Any] = {}
        self._jac_coeff_dms: dict[int, Any] = {}
        self._diag_coeff_dms: dict[int, Any] = {}
        self._orig_coeff_dms_by_obj: dict[Any, dict[DofmapLayout, Any]] = {}
        if coeff_dofmaps:
            for key, dm_arr in coeff_dofmaps.items():
                _, c_obj = self._resolve_coeff_key(key)
                dm_aos = np.ascontiguousarray(dm_arr, dtype=np.int32)
                dm_soa = np.ascontiguousarray(dm_aos.T)
                b_aos = to_device(dm_aos, device=mesh.device, stream=self._stream)
                b_soa = to_device(dm_soa, device=mesh.device, stream=self._stream)
                self._owned_buffers.extend((b_aos, b_soa))
                self._orig_coeff_dms_by_obj[c_obj] = {
                    DofmapLayout.AOS: b_aos,
                    DofmapLayout.SOA: b_soa,
                }
            for op, target in (
                (self.residual_op, self._res_coeff_dms),
                (self.jac_action_op, self._jac_coeff_dms),
                (self.jac_diag_op, self._diag_coeff_dms),
            ):
                for idx, c_obj in enumerate(op.form_spec.coefficients):
                    if c_obj in self._orig_coeff_dms_by_obj:
                        target[idx] = self._orig_coeff_dms_by_obj[c_obj]

        self._const_table: _ConstantTable | None = None
        self._res_const_buf: Any | None = None
        self._jac_const_buf: Any | None = None
        self._diag_const_buf: Any | None = None
        self._constants_buf: Any | None = None
        if constants is not None:
            if isinstance(constants, Mapping):
                self._const_table = _ConstantTable(mesh, self._stream)
                for const_obj, val in constants.items():
                    self._const_table.set_initial(const_obj, val)
            else:
                arr = np.asarray(constants, dtype=mesh.dtype).ravel()
                form_consts = residual_form.constants()
                expected = sum(_const_flat_size(c) for c in form_consts)
                if form_consts and expected == arr.size:
                    self._const_table = _ConstantTable(mesh, self._stream)
                    offset = 0
                    for const_obj in form_consts:
                        sz = _const_flat_size(const_obj)
                        self._const_table.set_initial(const_obj, arr[offset : offset + sz])
                        offset += sz
                else:
                    self._constants_buf = to_device(arr, device=mesh.device, stream=self._stream)
                    self._owned_buffers.append(self._constants_buf)
                    self._res_const_buf = self._constants_buf
                    self._jac_const_buf = self._constants_buf
                    self._diag_const_buf = self._constants_buf

            if self._const_table is not None:
                self._res_const_buf = self._const_table.register_operator(self.residual_op)
                self._jac_const_buf = self._const_table.register_operator(self.jac_action_op)
                self._diag_const_buf = self._const_table.register_operator(self.jac_diag_op)
                self._constants_buf = self._res_const_buf
                if self.p_action_op is not None and self.p_diag_op is not None:
                    self._p_const_buf = self._const_table.register_operator(self.p_action_op)
                    self._p_diag_const_buf = self._const_table.register_operator(self.p_diag_op)

        # BC residual helper kernel
        ctype = "float" if scalar_type == "float32" else "double"
        self._bc_res_kernel = compile_cuda_kernel(
            _SNES_BC_RESIDUAL_KERNEL.format(ctype=ctype),
            "cufc_apply_snes_bc_residual",
            device_id=mesh.device_id,
            block_size=256,
            warn_on_spills=False,
        )

        # Build PETSc Jacobian MATPYTHON (VECCUDA)
        n_owned = mesh.num_owned_total_dofs
        self._jac_ctx = _SNESJacContext(self)
        self._jac_mat = PETSc.Mat().createPython(((n_owned, None), (n_owned, None)), comm=self.comm)
        self._jac_mat.setPythonContext(self._jac_ctx)
        self._jac_mat.setVecType(PETSc.Vec.Type.CUDA)
        self._jac_mat.setUp()
        self._p_ctx: _SNESPCtx | None = None
        self._p_mat: Any | None = None
        if self.p_action_op is not None and self.p_diag_op is not None:
            self._p_ctx = _SNESPCtx(self)
            self._p_mat = PETSc.Mat().createPython(
                ((n_owned, None), (n_owned, None)), comm=self.comm
            )
            self._p_mat.setPythonContext(self._p_ctx)
            self._p_mat.setVecType(PETSc.Vec.Type.CUDA)
            self._p_mat.setUp()

        # Build PETSc SNES wired to GPU residual & matrix-free Jacobian
        self._r_vec = (
            self._halo.create_global_vec()
            if self._halo is not None
            else create_cuda_vec(n_owned, comm=self.comm, block_size=mesh.block_size)
        )
        self._snes = PETSc.SNES().create(comm=self.comm)
        self._snes.setFunction(self._eval_residual, self._r_vec)
        p_target = self._p_mat if self._p_mat is not None else self._jac_mat
        self._snes.setJacobian(self._update_jacobian, self._jac_mat, p_target)

        # Pre-bound zero-allocation operator dispatch plans
        self._bound_res: BoundOperator | None = None
        self._bound_res_int: BoundOperator | None = None
        self._bound_res_bnd: BoundOperator | None = None
        self._bound_jac: BoundOperator | None = None
        self._bound_jac_int: BoundOperator | None = None
        self._bound_jac_bnd: BoundOperator | None = None
        self._bound_diag: BoundOperator | None = None
        self._res_flops = _operator_total_flops(self.residual_op, mesh)
        self._jac_flops = _operator_total_flops(self.jac_action_op, mesh)
        self._diag_flops = _operator_total_flops(self.jac_diag_op, mesh)
        n_bc = mesh.num_owned_bc_dofs
        self._bc_res_cfg = (
            self._bc_res_kernel.get_launch_config((n_bc + 255) // 256, 256)
            if mesh.d_bc_mask is not None and mesh.d_owned_bc_indices is not None and n_bc > 0
            else None
        )
        self._bc_res_n = np.int32(n_bc)
        self._block_jacobi_pc: BlockJacobiPC | None = None
        self._destroyed = False

    def attach_block_jacobi(self, pc: Any) -> BlockJacobiPC:
        """Lazily compile & attach a GPU Point-Block Jacobi PC for coupled vector Jacobians."""
        if self._block_jacobi_pc is None:
            bj = BlockJacobiPC(
                self._jac_form,
                self.mesh,
                comm=self.comm,
                halo=self._halo,
                constants_buffer=None if self._const_table is not None else self._constants_buf,
                max_regs_32bit=self._max_regs_32bit,
                compile_options=self._compile_options,
                warn_on_spills=self._warn_on_spills,
            )
            if self._const_table is not None:
                bj._constants_buf = self._const_table.register_operator(bj.block_diag_op)
            by_obj = self._coeff_bufs_by_obj
            for idx, c_obj in enumerate(bj.block_diag_op.form_spec.coefficients):
                if c_obj in by_obj:
                    bj._coeff_bufs[idx] = by_obj[c_obj]
                if c_obj in self._orig_coeff_dms_by_obj:
                    bj._coeff_dms[idx] = self._orig_coeff_dms_by_obj[c_obj]
            st_idx = self._find_coeff_index(bj.block_diag_op, self.state)
            if st_idx is not None:
                bj._state_vec_getter = lambda idx=st_idx: (idx, self._u_jac_vec)  # type: ignore[misc]
            self._block_jacobi_pc = bj
        self._block_jacobi_pc.attach(pc)
        return self._block_jacobi_pc

    def set_update(self, callback: Callable[[Any, int], None] | None) -> None:
        """Register a PETSc ``SNESSetUpdate`` callback invoked before each Newton iteration."""
        self._snes.setUpdate(callback)

    def refresh_bcs(self) -> None:
        """Rebuild cached BC kernel configs and bindings after ``MeshGPU.set_bcs()``."""
        n_bc = self.mesh.num_owned_bc_dofs
        self._bc_res_n = np.int32(n_bc)
        self._bc_res_cfg = (
            self._bc_res_kernel.get_launch_config((n_bc + 255) // 256, 256)
            if self.mesh.d_bc_mask is not None
            and self.mesh.d_owned_bc_indices is not None
            and n_bc > 0
            else None
        )
        if self._d_g_bc is None:
            self._bc_res_g = (
                self.mesh.d_bc_values if self.mesh.d_bc_values is not None else np.uint64(0)
            )
        if self._d_g_bc_compact is not None:
            self._d_g_bc_compact.close()
            if self._d_g_bc_compact in self._owned_buffers:
                self._owned_buffers.remove(self._d_g_bc_compact)
            self._d_g_bc_compact = None
        self._invalidate_bindings()

    def _invalidate_bindings(self) -> None:
        self._bound_res = None
        if self._bound_res_int is not None:
            self._bound_res_int.close()
        self._bound_res_int = None
        if self._bound_res_bnd is not None:
            self._bound_res_bnd.close()
        self._bound_res_bnd = None
        if self._bound_jac is not None:
            self._bound_jac.close()
        self._bound_jac = None
        if self._bound_jac_int is not None:
            self._bound_jac_int.close()
        self._bound_jac_int = None
        if self._bound_jac_bnd is not None:
            self._bound_jac_bnd.close()
        self._bound_jac_bnd = None
        self._bound_diag = None
        self._qdata_dirty = True
        if self._block_jacobi_pc is not None:
            self._block_jacobi_pc.invalidate()
        self._jac_mat.stateIncrease()
        if self._p_mat is not None:
            self._p_mat.stateIncrease()

    def _resolve_coeff_key(self, key: int | ufl.Coefficient) -> tuple[int, ufl.Coefficient]:
        orig_coeffs = self.residual_form.coefficients()
        if isinstance(key, int):
            return key, orig_coeffs[key]
        for idx, c_obj in enumerate(orig_coeffs):
            if c_obj == key:
                return idx, c_obj
        raise KeyError(f"Coefficient {key!r} does not belong to residual_form.")

    def _get_bound_res(self) -> BoundOperator:
        if self._bound_res is None:
            dyn = (self._res_state_idx,) if self._res_state_idx is not None else ()
            self._bound_res = self.residual_op.bind(
                self.mesh,
                coeff_buffers=self._res_coeff_bufs,
                coeff_dofmaps=self._res_coeff_dms or None,
                constants_buffer=self._res_const_buf,
                apply_bc_identity=False,
                dynamic_coeff_indices=dyn,
            )
        return self._bound_res

    def _get_bound_jac(self) -> BoundOperator:
        if self._bound_jac is None:
            dyn = (self._jac_state_idx,) if self._jac_state_idx is not None else ()
            self._bound_jac = self.jac_action_op.bind(
                self.mesh,
                coeff_buffers=self._jac_coeff_bufs,
                coeff_dofmaps=self._jac_coeff_dms or None,
                constants_buffer=self._jac_const_buf,
                apply_bc_identity=(self._halo is None),
                dynamic_coeff_indices=dyn,
                stream=self._stream,
            )
        return self._bound_jac

    def _get_bound_diag(self) -> BoundOperator:
        if self._bound_diag is None:
            dyn = (self._diag_state_idx,) if self._diag_state_idx is not None else ()
            self._bound_diag = self.jac_diag_op.bind(
                self.mesh,
                coeff_buffers=self._diag_coeff_bufs,
                coeff_dofmaps=self._diag_coeff_dms or None,
                constants_buffer=self._diag_const_buf,
                apply_bc_identity=(self._halo is None),
                dynamic_coeff_indices=dyn,
            )
        return self._bound_diag

    @staticmethod
    def _find_coeff_index(op: MatrixFreeOperator, coeff: ufl.Coefficient) -> int | None:
        for idx, c in enumerate(op.form_spec.coefficients):
            if c == coeff:
                return idx
        return None

    @property
    def snes(self) -> Any:
        return self._snes

    @property
    def p_mat(self) -> Any:
        """Return the preconditioner ``PETSc.Mat`` (defaults to ``self.jac_mat``)."""
        return self._p_mat if self._p_mat is not None else self._jac_mat

    @property
    def jac_mat(self) -> Any:
        return self._jac_mat

    def create_vec(self) -> Any:
        if self._halo is not None:
            return self._halo.create_global_vec()
        return create_cuda_vec(
            self.mesh.total_dofs, comm=self.comm, block_size=self.mesh.block_size
        )

    def _ensure_owned_g_bc(self) -> Any:
        if self._d_g_bc is None:
            self._d_g_bc = self.mesh.device.allocate(
                self.mesh.total_dofs * self.mesh.dtype.itemsize, stream=self._stream
            )
            self._d_g_bc.fill(0, stream=self._stream)
            self._owned_buffers.append(self._d_g_bc)
        self._bc_res_g = self._d_g_bc
        return self._d_g_bc

    def update_g_bc(self, g_bc: npt.NDArray[Any], *, sync: bool = True) -> None:
        """Update Dirichlet BC values ``g`` on GPU (compact, owned, or full local length)."""
        arr = np.ascontiguousarray(g_bc, dtype=self.mesh.dtype).ravel()
        dst = self._ensure_owned_g_bc()
        cc = _import_cuda_core()
        if arr.size == self.mesh.total_dofs:
            hbuf = cc.Buffer.from_handle(arr.ctypes.data, arr.nbytes, owner=arr)
            dst.copy_from(hbuf, stream=self._stream)
        elif arr.size == self.mesh.num_owned_total_dofs:
            if arr.nbytes > 0:
                sub = cc.Buffer.from_handle(int(dst.handle), arr.nbytes)
                try:
                    hbuf = cc.Buffer.from_handle(arr.ctypes.data, arr.nbytes, owner=arr)
                    sub.copy_from(hbuf, stream=self._stream)
                finally:
                    sub.close()
        elif arr.size == self.mesh.num_bc_dofs and self.mesh.d_bc_indices is not None:
            if self._d_g_bc_compact is None:
                self._d_g_bc_compact = self.mesh.device.allocate(
                    self.mesh.num_bc_dofs * self.mesh.dtype.itemsize, stream=self._stream
                )
                self._owned_buffers.append(self._d_g_bc_compact)
            hbuf = cc.Buffer.from_handle(arr.ctypes.data, arr.nbytes, owner=arr)
            self._d_g_bc_compact.copy_from(hbuf, stream=self._stream)
            ker = self.mesh._get_bc_value_kernel("scatter")
            grid = (self.mesh.num_bc_dofs + 255) // 256
            ker.launch(
                self._stream,
                grid,
                256,
                np.int32(self.mesh.num_bc_dofs),
                self.mesh.d_bc_indices,
                self._d_g_bc_compact,
                dst,
            )
        else:
            raise ValueError(
                f"g_bc length {arr.size} must match num_bc_dofs={self.mesh.num_bc_dofs}, "
                f"num_owned_total_dofs={self.mesh.num_owned_total_dofs}, "
                f"or total_dofs={self.mesh.total_dofs}."
            )
        if sync:
            self._stream.sync()

    def update_g_bc_device(self, d_g_bc: Any, *, compact: bool = False) -> None:
        """Update Dirichlet BC values GPU-to-GPU (zero host sync)."""
        dst = self._ensure_owned_g_bc()
        if compact:
            if self.mesh.d_bc_indices is None or self.mesh.num_bc_dofs == 0:
                raise ValueError("Compact update_g_bc_device requires bc_dofs on MeshGPU.")
            ker = self.mesh._get_bc_value_kernel("scatter")
            grid = (self.mesh.num_bc_dofs + 255) // 256
            ker.launch(
                self._stream,
                grid,
                256,
                np.int32(self.mesh.num_bc_dofs),
                self.mesh.d_bc_indices,
                d_g_bc,
                dst,
            )
        else:
            dst.copy_from(d_g_bc, stream=self._stream)

    def apply_bc_to_vec(self, u_vec: Any) -> None:
        """Enforce ``u[bc] = g[bc]`` in-place on a PETSc ``VECCUDA`` vector."""
        if self.mesh.d_bc_mask is None:
            return
        vals = self._d_g_bc if self._d_g_bc is not None else self.mesh.d_bc_values
        if vals is None:
            return
        with petsc_vec_buffer(u_vec, "rw") as d_u:
            self.mesh.apply_bc_values(
                d_u, d_values=vals, owned_only=(self._halo is not None), stream=self._stream
            )

    def get_coefficient_buffer(self, key: int | ufl.Coefficient) -> Any:
        """Return the persistent GPU ``Buffer`` backing auxiliary coefficient ``key``."""
        orig_idx, _ = self._resolve_coeff_key(key)
        if orig_idx not in self._orig_coeff_bufs:
            raise KeyError(
                f"Coefficient {key!r} was not registered in `coeff_arrays` at init."
            )
        return self._orig_coeff_bufs[orig_idx]

    def update_coefficient(
        self,
        key: int | ufl.Coefficient,
        arr: npt.NDArray[Any],
        *,
        sync: bool = True,
    ) -> None:
        """Update an auxiliary coefficient buffer in-place from a host NumPy array."""
        buf = self.get_coefficient_buffer(key)
        cc = _import_cuda_core()
        host = np.ascontiguousarray(arr, dtype=self.mesh.dtype)
        hbuf = cc.Buffer.from_handle(host.ctypes.data, host.nbytes, owner=host)
        buf.copy_from(hbuf, stream=self._stream)
        if sync:
            self._stream.sync()
        self._qdata_dirty = True
        if self._block_jacobi_pc is not None:
            self._block_jacobi_pc.invalidate()
        self._jac_mat.stateIncrease()
        if self._p_mat is not None:
            self._p_mat.stateIncrease()

    def update_coefficient_device(self, key: int | ufl.Coefficient, src_buf: Any) -> None:
        """Update an auxiliary coefficient buffer GPU-to-GPU (zero host sync / copies)."""
        buf = self.get_coefficient_buffer(key)
        buf.copy_from(src_buf, stream=self._stream)
        self._qdata_dirty = True
        if self._block_jacobi_pc is not None:
            self._block_jacobi_pc.invalidate()
        self._jac_mat.stateIncrease()
        if self._p_mat is not None:
            self._p_mat.stateIncrease()

    def set_coefficient_buffer(self, key: int | ufl.Coefficient, d_buf: Any) -> None:
        """Bind an externally owned GPU ``Buffer`` directly to coefficient ``key``."""
        orig_idx, c_obj = self._resolve_coeff_key(key)
        self._orig_coeff_bufs[orig_idx] = d_buf
        self._coeff_bufs_by_obj[c_obj] = d_buf
        for op, target in (
            (self.residual_op, self._res_coeff_bufs),
            (self.jac_action_op, self._jac_coeff_bufs),
            (self.jac_diag_op, self._diag_coeff_bufs),
        ):
            for idx, op_c in enumerate(op.form_spec.coefficients):
                if op_c == c_obj:
                    target[idx] = d_buf
        if self._block_jacobi_pc is not None:
            for idx, op_c in enumerate(self._block_jacobi_pc.block_diag_op.form_spec.coefficients):
                if op_c == c_obj:
                    self._block_jacobi_pc._coeff_bufs[idx] = d_buf
        self._invalidate_bindings()

    def update_constants(
        self,
        constants: Mapping[ufl.Constant, Any] | npt.NDArray[Any] | Sequence[float],
        *,
        sync: bool = True,
    ) -> None:
        """Update UFL constants in-place on GPU (zero reallocation)."""
        if self._const_table is not None:
            if isinstance(constants, Mapping):
                self._const_table.update_many(constants, sync=sync)
            else:
                arr = np.asarray(constants, dtype=self.mesh.dtype).ravel()
                form_consts = self.residual_form.constants()
                expected = sum(_const_flat_size(c) for c in form_consts)
                if arr.size != expected:
                    raise ValueError(
                        f"Expected {expected} scalar constant value(s), got {arr.size}."
                    )
                updates: dict[ufl.Constant, Any] = {}
                offset = 0
                for c_obj in form_consts:
                    sz = _const_flat_size(c_obj)
                    updates[c_obj] = arr[offset : offset + sz]
                    offset += sz
                self._const_table.update_many(updates, sync=sync)
        elif self._constants_buf is not None:
            cc = _import_cuda_core()
            host = np.ascontiguousarray(constants, dtype=self.mesh.dtype)
            hbuf = cc.Buffer.from_handle(host.ctypes.data, host.nbytes, owner=host)
            self._constants_buf.copy_from(hbuf, stream=self._stream)
            if sync:
                self._stream.sync()
        else:
            raise RuntimeError("No `constants` buffer was allocated at init.")
        self._qdata_dirty = True
        if self._block_jacobi_pc is not None:
            self._block_jacobi_pc.invalidate()
        self._jac_mat.stateIncrease()
        if self._p_mat is not None:
            self._p_mat.stateIncrease()

    def _get_bound_res_overlap(self) -> tuple[BoundOperator, BoundOperator]:
        assert self._halo is not None
        assert self._halo.interior_subset is not None
        assert self._halo.boundary_subset is not None
        if self._bound_res_int is None or self._bound_res_bnd is None:
            dyn = (self._res_state_idx,) if self._res_state_idx is not None else ()
            owned_nbytes = self._halo.num_owned_dofs * self.residual_op.dtype.itemsize
            self._bound_res_int = self.residual_op.bind(
                self.mesh,
                coeff_buffers=self._res_coeff_bufs,
                coeff_dofmaps=self._res_coeff_dms or None,
                constants_buffer=self._res_const_buf,
                apply_bc_identity=False,
                dynamic_coeff_indices=dyn,
                y_nbytes=owned_nbytes,
                stream=self._stream,
                cell_subset=self._halo.interior_subset,
            )
            self._bound_res_bnd = self.residual_op.bind(
                self.mesh,
                coeff_buffers=self._res_coeff_bufs,
                coeff_dofmaps=self._res_coeff_dms or None,
                constants_buffer=self._res_const_buf,
                apply_bc_identity=False,
                dynamic_coeff_indices=dyn,
                stream=self._stream,
                cell_subset=self._halo.boundary_subset,
            )
        return self._bound_res_int, self._bound_res_bnd

    def _get_bound_jac_overlap(self) -> tuple[BoundOperator, BoundOperator]:
        assert self._halo is not None
        assert self._halo.interior_subset is not None
        assert self._halo.boundary_subset is not None
        if self._bound_jac_int is None or self._bound_jac_bnd is None:
            dyn = (self._jac_state_idx,) if self._jac_state_idx is not None else ()
            owned_nbytes = self._halo.num_owned_dofs * self.jac_action_op.dtype.itemsize
            self._bound_jac_int = self.jac_action_op.bind(
                self.mesh,
                coeff_buffers=self._jac_coeff_bufs,
                coeff_dofmaps=self._jac_coeff_dms or None,
                constants_buffer=self._jac_const_buf,
                apply_bc_identity=False,
                dynamic_coeff_indices=dyn,
                y_nbytes=owned_nbytes,
                stream=self._stream,
                cell_subset=self._halo.interior_subset,
            )
            self._bound_jac_bnd = self.jac_action_op.bind(
                self.mesh,
                coeff_buffers=self._jac_coeff_bufs,
                coeff_dofmaps=self._jac_coeff_dms or None,
                constants_buffer=self._jac_const_buf,
                apply_bc_identity=False,
                dynamic_coeff_indices=dyn,
                stream=self._stream,
                cell_subset=self._halo.boundary_subset,
            )
        return self._bound_jac_int, self._bound_jac_bnd

    def _eval_residual(self, snes: Any, u_vec: Any, f_vec: Any) -> None:
        PETSc = _import_petsc()
        validate_cuda_vec(u_vec)
        validate_cuda_vec(f_vec)
        if self._use_overlap and self._halo is not None:
            b_int, b_bnd = self._get_bound_res_overlap()
            dyn_g = {self._res_state_idx: u_vec} if self._res_state_idx is not None else None
            self._halo.execute_overlapped(
                b_int, b_bnd, f_vec, zero_output=True, dyn_global_vecs=dyn_g
            )
            if self._bc_res_cfg is not None:
                cc = _import_cuda_core()
                hu_own = u_vec.getCUDAHandle("r")
                hf_own = f_vec.getCUDAHandle("rw")
                try:
                    cc.launch(
                        self._stream,
                        self._bc_res_cfg,
                        self._bc_res_kernel.kernel,
                        self._bc_res_n,
                        self.mesh.d_owned_bc_indices,
                        np.uint64(int(hu_own)),
                        self._bc_res_g,
                        np.uint64(int(hf_own)),
                    )
                finally:
                    f_vec.restoreCUDAHandle(hf_own, "rw")
                    u_vec.restoreCUDAHandle(hu_own, "r")
        elif self._halo is not None:
            bound = self._get_bound_res()
            u_loc = self._halo.global_to_local(u_vec)
            y_loc = self._halo.y_local
            hu = u_loc.getCUDAHandle("r")
            hy = y_loc.getCUDAHandle("w")
            try:
                cptrs = (
                    {self._res_state_idx: int(hu)} if self._res_state_idx is not None else None
                )
                bound.launch(self._stream, y_ptr=int(hy), coeff_ptrs=cptrs, zero_output=True)
            finally:
                y_loc.restoreCUDAHandle(hy, "w")
                u_loc.restoreCUDAHandle(hu, "r")
            self._halo.local_to_global_add(y_loc, f_vec, zero_output=True)
            if self._bc_res_cfg is not None:
                cc = _import_cuda_core()
                hu_own = u_vec.getCUDAHandle("r")
                hf_own = f_vec.getCUDAHandle("rw")
                try:
                    cc.launch(
                        self._stream,
                        self._bc_res_cfg,
                        self._bc_res_kernel.kernel,
                        self._bc_res_n,
                        self.mesh.d_owned_bc_indices,
                        np.uint64(int(hu_own)),
                        self._bc_res_g,
                        np.uint64(int(hf_own)),
                    )
                finally:
                    f_vec.restoreCUDAHandle(hf_own, "rw")
                    u_vec.restoreCUDAHandle(hu_own, "r")
        else:
            bound = self._get_bound_res()
            hu = u_vec.getCUDAHandle("r")
            hf = f_vec.getCUDAHandle("w")
            try:
                u_ptr = int(hu)
                f_ptr = int(hf)
                cptrs = {self._res_state_idx: u_ptr} if self._res_state_idx is not None else None
                bound.launch(self._stream, y_ptr=f_ptr, coeff_ptrs=cptrs, zero_output=True)
                if self._bc_res_cfg is not None:
                    cc = _import_cuda_core()
                    cc.launch(
                        self._stream,
                        self._bc_res_cfg,
                        self._bc_res_kernel.kernel,
                        self._bc_res_n,
                        self.mesh.d_owned_bc_indices,
                        np.uint64(u_ptr),
                        self._bc_res_g,
                        np.uint64(f_ptr),
                    )
            finally:
                f_vec.restoreCUDAHandle(hf, "w")
                u_vec.restoreCUDAHandle(hu, "r")
        PETSc.Log.logFlops(self._res_flops)

    def _refresh_qdata(self) -> None:
        if self._use_overlap:
            b_int, b_bnd = self._get_bound_jac_overlap()
            if not b_int.has_qdata and not b_bnd.has_qdata:
                self._qdata_dirty = False
                return
            hu = self._u_jac_vec.getCUDAHandle("r") if self._jac_state_idx is not None else None
            try:
                cptrs = (
                    {self._jac_state_idx: int(hu)}
                    if self._jac_state_idx is not None and hu is not None
                    else None
                )
                b_int.update_qdata(self._stream, coeff_ptrs=cptrs)
                b_bnd.update_qdata(self._stream, coeff_ptrs=cptrs)
            finally:
                if hu is not None:
                    self._u_jac_vec.restoreCUDAHandle(hu, "r")
            self._qdata_dirty = False
            return
        bound = self._get_bound_jac()
        if not bound.has_qdata:
            self._qdata_dirty = False
            return
        hu = self._u_jac_vec.getCUDAHandle("r") if self._jac_state_idx is not None else None
        try:
            cptrs = (
                {self._jac_state_idx: int(hu)}
                if self._jac_state_idx is not None and hu is not None
                else None
            )
            bound.update_qdata(self._stream, coeff_ptrs=cptrs)
        finally:
            if hu is not None:
                self._u_jac_vec.restoreCUDAHandle(hu, "r")
        self._qdata_dirty = False

    def _update_jacobian(self, snes: Any, u_vec: Any, J: Any, P: Any) -> None:
        # Pure GPU-to-GPU copy/scatter of current Newton iterate u -> _u_jac_vec, and bump PETSc
        # Mat object state so PCJACOBI / Chebyshev / BlockJacobiPC refresh their preconditioner!
        if self._halo is not None:
            self._halo.global_to_local(u_vec, self._u_jac_vec)
        else:
            u_vec.copy(self._u_jac_vec)
        self._refresh_qdata()
        self._jac_mat.stateIncrease()
        if self._p_mat is not None:
            self._p_mat.stateIncrease()

    def _jac_mult(self, dx_vec: Any, y_vec: Any) -> None:
        PETSc = _import_petsc()
        validate_cuda_vec(dx_vec)
        validate_cuda_vec(y_vec)
        if self._qdata_dirty:
            self._refresh_qdata()
        if self._use_overlap and self._halo is not None:
            b_int, b_bnd = self._get_bound_jac_overlap()
            st_loc = (
                {self._jac_state_idx: self._u_jac_vec} if self._jac_state_idx is not None else None
            )
            self._halo.execute_overlapped(
                b_int,
                b_bnd,
                y_vec,
                zero_output=True,
                x_global=dx_vec,
                static_local_vecs=st_loc,
            )
            if (
                self.mesh.d_bc_mask is not None
                and self.mesh.d_owned_bc_indices is not None
                and self.mesh.num_owned_bc_dofs > 0
            ):
                n = self.mesh.num_owned_bc_dofs
                ker = self.jac_action_op._get_bc_helper("set")
                grid = (n + 255) // 256
                with petsc_vec_buffer(dx_vec, "r") as d_dx, petsc_vec_buffer(y_vec, "rw") as d_y:
                    ker.launch(
                        self._stream,
                        grid,
                        256,
                        np.int32(n),
                        self.mesh.d_owned_bc_indices,
                        d_dx,
                        d_y,
                    )
        elif self._halo is not None:
            bound = self._get_bound_jac()
            dx_loc = self._halo.global_to_local(dx_vec)
            y_loc = self._halo.y_local
            hu = self._u_jac_vec.getCUDAHandle("r")
            hdx = dx_loc.getCUDAHandle("r")
            hy = y_loc.getCUDAHandle("w")
            try:
                cptrs = {self._jac_state_idx: int(hu)} if self._jac_state_idx is not None else None
                bound.launch(
                    self._stream,
                    x_ptr=int(hdx),
                    y_ptr=int(hy),
                    coeff_ptrs=cptrs,
                    zero_output=True,
                )
            finally:
                y_loc.restoreCUDAHandle(hy, "w")
                dx_loc.restoreCUDAHandle(hdx, "r")
                self._u_jac_vec.restoreCUDAHandle(hu, "r")
            self._halo.local_to_global_add(y_loc, y_vec, zero_output=True)
            if (
                self.mesh.d_bc_mask is not None
                and self.mesh.d_owned_bc_indices is not None
                and self.mesh.num_owned_bc_dofs > 0
            ):
                n = self.mesh.num_owned_bc_dofs
                ker = self.jac_action_op._get_bc_helper("set")
                grid = (n + 255) // 256
                with petsc_vec_buffer(dx_vec, "r") as d_dx, petsc_vec_buffer(y_vec, "rw") as d_y:
                    ker.launch(
                        self._stream,
                        grid,
                        256,
                        np.int32(n),
                        self.mesh.d_owned_bc_indices,
                        d_dx,
                        d_y,
                    )
        else:
            bound = self._get_bound_jac()
            hu = self._u_jac_vec.getCUDAHandle("r")
            hdx = dx_vec.getCUDAHandle("r")
            hy = y_vec.getCUDAHandle("w")
            try:
                cptrs = {self._jac_state_idx: int(hu)} if self._jac_state_idx is not None else None
                bound.launch(
                    self._stream,
                    x_ptr=int(hdx),
                    y_ptr=int(hy),
                    coeff_ptrs=cptrs,
                    zero_output=True,
                )
            finally:
                y_vec.restoreCUDAHandle(hy, "w")
                dx_vec.restoreCUDAHandle(hdx, "r")
                self._u_jac_vec.restoreCUDAHandle(hu, "r")
        PETSc.Log.logFlops(self._jac_flops)

    def _jac_diagonal(self, d_vec: Any) -> None:
        PETSc = _import_petsc()
        validate_cuda_vec(d_vec)
        bound = self._get_bound_diag()
        if self._halo is not None:
            y_loc = self._halo.y_local
            hu = self._u_jac_vec.getCUDAHandle("r")
            hd = y_loc.getCUDAHandle("w")
            try:
                cptrs = (
                    {self._diag_state_idx: int(hu)} if self._diag_state_idx is not None else None
                )
                bound.launch(self._stream, y_ptr=int(hd), coeff_ptrs=cptrs, zero_output=True)
            finally:
                y_loc.restoreCUDAHandle(hd, "w")
                self._u_jac_vec.restoreCUDAHandle(hu, "r")
            self._halo.local_to_global_add(y_loc, d_vec, zero_output=True)
            if (
                self.mesh.d_bc_mask is not None
                and self.mesh.d_owned_bc_indices is not None
                and self.mesh.num_owned_bc_dofs > 0
            ):
                n = self.mesh.num_owned_bc_dofs
                ker = self.jac_diag_op._get_bc_helper("diagonal")
                grid = (n + 255) // 256
                with petsc_vec_buffer(d_vec, "rw") as d_owned:
                    ker.launch(
                        self._stream,
                        grid,
                        256,
                        np.int32(n),
                        self.mesh.d_owned_bc_indices,
                        d_owned,
                    )
        else:
            hu = self._u_jac_vec.getCUDAHandle("r")
            hd = d_vec.getCUDAHandle("w")
            try:
                cptrs = (
                    {self._diag_state_idx: int(hu)} if self._diag_state_idx is not None else None
                )
                bound.launch(self._stream, y_ptr=int(hd), coeff_ptrs=cptrs, zero_output=True)
            finally:
                d_vec.restoreCUDAHandle(hd, "w")
                self._u_jac_vec.restoreCUDAHandle(hu, "r")
        PETSc.Log.logFlops(self._diag_flops)

    def _p_mult(self, dx_vec: Any, y_vec: Any) -> None:
        assert self.p_action_op is not None
        validate_cuda_vec(dx_vec)
        validate_cuda_vec(y_vec)
        cbufs: dict[int, Any] = {}
        cdms: dict[int, Any] = {}
        for idx, c_obj in enumerate(self.p_action_op.form_spec.coefficients):
            if c_obj in self._coeff_bufs_by_obj:
                cbufs[idx] = self._coeff_bufs_by_obj[c_obj]
            if c_obj in self._orig_coeff_dms_by_obj:
                cdms[idx] = self._orig_coeff_dms_by_obj[c_obj]
        c_buf = self._p_const_buf if self._p_const_buf is not None else self._constants_buf
        if self._halo is not None:
            dx_loc = self._halo.global_to_local(dx_vec)
            y_loc = self._halo.y_local
            hu = self._u_jac_vec.getCUDAHandle("r") if self._p_state_idx is not None else None
            try:
                if self._p_state_idx is not None and hu is not None:
                    cc = _import_cuda_core()
                    cbufs[self._p_state_idx] = cc.Buffer.from_handle(
                        int(hu), int(self._u_jac_vec.getLocalSize()) * self.mesh.dtype.itemsize
                    )
                with petsc_vec_buffer(dx_loc, "r") as d_dx, petsc_vec_buffer(y_loc, "w") as d_y:
                    self.p_action_op.apply_device(
                        self.mesh,
                        d_dx,
                        d_y,
                        stream=self._stream,
                        coeff_buffers=cbufs or None,
                        coeff_dofmaps=cdms or None,
                        constants_buffer=c_buf,
                        zero_output=True,
                        apply_bc_identity=False,
                    )
            finally:
                if hu is not None:
                    self._u_jac_vec.restoreCUDAHandle(hu, "r")
            self._halo.local_to_global_add(y_loc, y_vec, zero_output=True)
            if (
                self.mesh.d_bc_mask is not None
                and self.mesh.d_owned_bc_indices is not None
                and self.mesh.num_owned_bc_dofs > 0
            ):
                n = self.mesh.num_owned_bc_dofs
                ker = self.p_action_op._get_bc_helper("set")
                with petsc_vec_buffer(dx_vec, "r") as d_dx_o, petsc_vec_buffer(y_vec, "rw") as d_yo:
                    ker.launch(
                        self._stream,
                        (n + 255) // 256,
                        256,
                        np.int32(n),
                        self.mesh.d_owned_bc_indices,
                        d_dx_o,
                        d_yo,
                    )
        else:
            hu = self._u_jac_vec.getCUDAHandle("r") if self._p_state_idx is not None else None
            try:
                if self._p_state_idx is not None and hu is not None:
                    cc = _import_cuda_core()
                    cbufs[self._p_state_idx] = cc.Buffer.from_handle(
                        int(hu), int(self._u_jac_vec.getLocalSize()) * self.mesh.dtype.itemsize
                    )
                with petsc_vec_buffer(dx_vec, "r") as d_dx, petsc_vec_buffer(y_vec, "w") as d_y:
                    self.p_action_op.apply_device(
                        self.mesh,
                        d_dx,
                        d_y,
                        stream=self._stream,
                        coeff_buffers=cbufs or None,
                        coeff_dofmaps=cdms or None,
                        constants_buffer=c_buf,
                        zero_output=True,
                    )
            finally:
                if hu is not None:
                    self._u_jac_vec.restoreCUDAHandle(hu, "r")

    def _p_diagonal(self, d_vec: Any) -> None:
        assert self.p_diag_op is not None
        validate_cuda_vec(d_vec)
        cbufs: dict[int, Any] = {}
        cdms: dict[int, Any] = {}
        for idx, c_obj in enumerate(self.p_diag_op.form_spec.coefficients):
            if c_obj in self._coeff_bufs_by_obj:
                cbufs[idx] = self._coeff_bufs_by_obj[c_obj]
            if c_obj in self._orig_coeff_dms_by_obj:
                cdms[idx] = self._orig_coeff_dms_by_obj[c_obj]
        c_buf = (
            self._p_diag_const_buf
            if self._p_diag_const_buf is not None
            else self._constants_buf
        )
        if self._halo is not None:
            y_loc = self._halo.y_local
            hu = self._u_jac_vec.getCUDAHandle("r") if self._p_diag_state_idx is not None else None
            try:
                if self._p_diag_state_idx is not None and hu is not None:
                    cc = _import_cuda_core()
                    cbufs[self._p_diag_state_idx] = cc.Buffer.from_handle(
                        int(hu), int(self._u_jac_vec.getLocalSize()) * self.mesh.dtype.itemsize
                    )
                with petsc_vec_buffer(y_loc, "w") as d_y:
                    self.p_diag_op.apply_device(
                        self.mesh,
                        None,
                        d_y,
                        stream=self._stream,
                        coeff_buffers=cbufs or None,
                        coeff_dofmaps=cdms or None,
                        constants_buffer=c_buf,
                        zero_output=True,
                        apply_bc_identity=False,
                    )
            finally:
                if hu is not None:
                    self._u_jac_vec.restoreCUDAHandle(hu, "r")
            self._halo.local_to_global_add(y_loc, d_vec, zero_output=True)
            if (
                self.mesh.d_bc_mask is not None
                and self.mesh.d_owned_bc_indices is not None
                and self.mesh.num_owned_bc_dofs > 0
            ):
                n = self.mesh.num_owned_bc_dofs
                ker = self.p_diag_op._get_bc_helper("diagonal")
                with petsc_vec_buffer(d_vec, "rw") as d_owned:
                    ker.launch(
                        self._stream,
                        (n + 255) // 256,
                        256,
                        np.int32(n),
                        self.mesh.d_owned_bc_indices,
                        d_owned,
                    )
        else:
            hu = self._u_jac_vec.getCUDAHandle("r") if self._p_diag_state_idx is not None else None
            try:
                if self._p_diag_state_idx is not None and hu is not None:
                    cc = _import_cuda_core()
                    cbufs[self._p_diag_state_idx] = cc.Buffer.from_handle(
                        int(hu), int(self._u_jac_vec.getLocalSize()) * self.mesh.dtype.itemsize
                    )
                with petsc_vec_buffer(d_vec, "w") as d_y:
                    self.p_diag_op.apply_device(
                        self.mesh,
                        None,
                        d_y,
                        stream=self._stream,
                        coeff_buffers=cbufs or None,
                        coeff_dofmaps=cdms or None,
                        constants_buffer=c_buf,
                        zero_output=True,
                    )
            finally:
                if hu is not None:
                    self._u_jac_vec.restoreCUDAHandle(hu, "r")

    def evaluate_residual(self, u_vec: Any, f_vec: Any) -> None:
        """Directly evaluate ``F(u)`` on GPU (convenience helper for Taylor verification)."""
        self._eval_residual(self._snes, u_vec, f_vec)

    def evaluate_jacobian_action(self, u_vec: Any, dx_vec: Any, y_vec: Any) -> None:
        """Directly evaluate ``J(u) * dx`` on GPU (convenience helper for Taylor verification)."""
        if self._halo is not None:
            self._halo.global_to_local(u_vec, self._u_jac_vec)
        else:
            u_vec.copy(self._u_jac_vec)
        self._refresh_qdata()
        self._jac_mult(dx_vec, y_vec)

    def destroy(self) -> None:
        if self._destroyed:
            return
        if self._block_jacobi_pc is not None:
            self._block_jacobi_pc.destroy()
            self._block_jacobi_pc = None
        for attr in (
            "_bound_res_int",
            "_bound_res_bnd",
            "_bound_jac",
            "_bound_jac_int",
            "_bound_jac_bnd",
        ):
            bop = getattr(self, attr)
            if bop is not None:
                bop.close()
                setattr(self, attr, None)
        self._snes.destroy()
        if self._p_mat is not None:
            self._p_mat.destroy()
            self._p_mat = None
        self._jac_mat.destroy()
        self._r_vec.destroy()
        self._u_jac_vec.destroy()
        if self._halo is not None:
            self._halo.destroy()
            self._halo = None
        if self._const_table is not None:
            self._const_table.destroy()
            self._const_table = None
        for buf in self._owned_buffers:
            buf.close()
        self._owned_buffers.clear()
        self._destroyed = True

    def __enter__(self) -> SNESProblem:
        return self

    def __exit__(self, *_: object) -> None:
        self.destroy()
