"""GPU-resident PETSc MatShell wrapper backed by compiled cufc CUDA kernels."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import ufl

from cufem.cufc.jit.introspection import _import_cuda_core
from cufem.cufc.jit.nvrtc_backend import CompileOptions, compile_cuda_kernel, to_device
from cufem.cufc.optimize.strategy import DofmapLayout
from cufem.petsc._constants import _const_flat_size, _ConstantTable
from cufem.petsc._halo import HaloExchange
from cufem.petsc.block_jacobi import BlockJacobiPC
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

_BC_LIFT_HELPERS = """
extern "C" __global__ void __launch_bounds__(256)
cufc_extract_bc_only(
    int n,
    const unsigned char* __restrict__ bc_mask,
    const {ctype}* __restrict__ g,
    {ctype}* __restrict__ g_bc
) {{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {{
        g_bc[i] = bc_mask[i] ? g[i] : static_cast<{ctype}>(0);
    }}
}}

extern "C" __global__ void __launch_bounds__(256)
cufc_apply_rhs_bc_lift(
    int n,
    const unsigned char* __restrict__ bc_mask,
    const {ctype}* __restrict__ g,
    const {ctype}* __restrict__ ag_bc,
    {ctype}* __restrict__ b
) {{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {{
        b[i] = bc_mask[i] ? g[i] : (b[i] - ag_bc[i]);
    }}
}}
""".lstrip()


def _operator_total_flops(op: MatrixFreeOperator, mesh: MeshGPU) -> int:
    total = 0
    for sub in (op, *op.extra_operators):
        n_ent = sum(n for n, _ in sub._resolve_entity_batches(mesh))
        total += n_ent * sub.ir.flops_per_cell
    return total


class _MatPythonContext:
    """PETSc MATPYTHON context delegating matrix operations to ``MatShell``."""

    def __init__(self, owner: MatShell) -> None:
        self._owner = owner

    def mult(self, mat: Any, x: Any, y: Any) -> None:
        self._owner._mult(x, y)

    def multAdd(self, mat: Any, x: Any, v: Any, y: Any) -> None:  # noqa: N802
        self._owner._mult_add(x, v, y)

    def multTranspose(self, mat: Any, x: Any, y: Any) -> None:  # noqa: N802
        self._owner._mult_transpose(x, y)

    def getDiagonal(self, mat: Any, d: Any) -> None:  # noqa: N802
        self._owner._get_diagonal(d)


class MatShell:
    """GPU-resident matrix-free PETSc operator compiled from a UFL bilinear form.

    Compiles CUDA kernels for:
      - ``MATOP_MULT`` / ``MATOP_MULT_ADD`` via ``ufl.action(a, x)``
      - ``MATOP_GET_DIAGONAL`` via ``mode="diagonal"`` (for ``PCJACOBI`` / Chebyshev / MG)
      - ``MATOP_MULT_TRANSPOSE`` lazily via ``ufl.action(ufl.adjoint(a), x)``

    All vector operations execute strictly on ``VECCUDA`` device pointers via PETSc's
    default CUDA stream with zero host-device transfers during Krylov solves.
    """

    def __init__(
        self,
        form: ufl.Form,
        mesh: MeshGPU,
        *,
        comm: Any | None = None,
        trial_mesh: MeshGPU | None = None,
        coeff_arrays: Mapping[Any, npt.NDArray[Any]] | None = None,
        coeff_dofmaps: Mapping[Any, npt.NDArray[Any]] | None = None,
        constants: Mapping[ufl.Constant, Any] | npt.NDArray[Any] | Sequence[float] | None = None,
        compile_diagonal: bool = True,
        max_regs_32bit: int = 64,
        compile_options: CompileOptions | None = None,
        warn_on_spills: bool = True,
    ) -> None:
        PETSc = _import_petsc()
        scalar_type = petsc_scalar_type()
        if mesh.scalar_type != scalar_type:
            raise ValueError(
                f"MeshGPU scalar_type={mesh.scalar_type!r} does not match "
                f"PETSc ScalarType={scalar_type!r}."
            )

        self.form = form
        self.mesh = mesh
        self.trial_mesh = trial_mesh if trial_mesh is not None else mesh
        self.comm = comm if comm is not None else PETSc.COMM_SELF
        self.scalar_type = scalar_type
        self._max_regs_32bit = max_regs_32bit
        self._compile_options = compile_options
        self._warn_on_spills = warn_on_spills
        self._stream = get_petsc_stream()
        mesh.bind_stream(self._stream)
        self.trial_mesh.bind_stream(self._stream)

        # Build MPI halo exchange helpers only when comm.size > 1 (zero serial overhead)
        is_dist = comm_size(self.comm) > 1
        self._row_halo: HaloExchange | None = (
            HaloExchange(mesh, self.comm, stream=self._stream) if is_dist else None
        )
        self._col_halo: HaloExchange | None = (
            (
                self._row_halo
                if self.trial_mesh is mesh
                else HaloExchange(self.trial_mesh, self.comm, stream=self._stream)
            )
            if is_dist
            else None
        )
        self._use_overlap: bool = (
            self._row_halo is not None
            and self.trial_mesh is mesh
            and self._row_halo.can_overlap
            and is_cell_everywhere_form(form)
        )

        # Compile primary matrix-free action operator (rank-0 first under MPI)
        self.action_op: MatrixFreeOperator = mpi_compile_guard(
            self.comm,
            lambda: compile_form(
                form,
                mode="action",
                scalar_type=scalar_type,
                device_id=mesh.device_id,
                max_regs_32bit=max_regs_32bit,
                compile_options=compile_options,
                warn_on_spills=warn_on_spills,
                use_active_cells=self._use_overlap,
            ),
        )

        # Optional eager diagonal operator (enables PCJACOBI and Chebyshev smoothers)
        self.diagonal_op: MatrixFreeOperator | None = None
        if compile_diagonal:
            args = form.arguments()
            if len(args) == 2 and args[0].ufl_element() == args[1].ufl_element():
                self.diagonal_op = mpi_compile_guard(
                    self.comm,
                    lambda: compile_form(
                        form,
                        mode="diagonal",
                        scalar_type=scalar_type,
                        device_id=mesh.device_id,
                        max_regs_32bit=max_regs_32bit,
                        compile_options=compile_options,
                        warn_on_spills=warn_on_spills,
                    ),
                )

        # Adjoint operator compiled lazily on first MATOP_MULT_TRANSPOSE
        self.adjoint_op: MatrixFreeOperator | None = None

        # Auxiliary coefficient, dofmap, and constant buffers resident on GPU
        self._owned_buffers: list[Any] = []
        self._coeff_dms_by_obj: dict[ufl.Coefficient, dict[DofmapLayout, Any]] = {}
        self._coeff_bufs_by_obj: dict[ufl.Coefficient, Any] = {}
        self._action_coeff_buffers: dict[int, Any] = {}
        self._diag_coeff_buffers: dict[int, Any] = {}
        self._action_coeff_dms: dict[int, Any] = {}
        self._diag_coeff_dms: dict[int, Any] = {}
        self._const_table: _ConstantTable | None = None
        self._constants_buffer: Any | None = None
        self._diag_constants_buffer: Any | None = None
        self._adj_constants_buffer: Any | None = None
        self._bound_action: BoundOperator | None = None
        self._bound_action_int: BoundOperator | None = None
        self._bound_action_bnd: BoundOperator | None = None
        self._bound_diag: BoundOperator | None = None
        self._block_jacobi_pc: BlockJacobiPC | None = None
        self._nullspaces: list[Any] = []
        self._mat: Any = None

        if coeff_dofmaps:
            self.set_coefficient_dofmaps(coeff_dofmaps)
        if coeff_arrays:
            self.set_coefficients(coeff_arrays)
        if constants is not None:
            self.set_constants(constants)

        self._has_any_bc: bool = (
            self._row_halo.allreduce_any(mesh.d_bc_mask is not None)
            if self._row_halo is not None
            else (mesh.d_bc_mask is not None)
        )

        # Build PETSc MATPYTHON (Python-native MatShell) with VECCUDA vector type
        n_rows = mesh.num_owned_total_dofs
        n_cols = self.trial_mesh.num_owned_total_dofs
        self._ctx = _MatPythonContext(self)
        self._mat = PETSc.Mat().createPython(((n_rows, None), (n_cols, None)), comm=self.comm)
        self._mat.setPythonContext(self._ctx)
        self._mat.setVecType(PETSc.Vec.Type.CUDA)
        self._mat.setUp()

        self._extract_bc_kernel: Any | None = None
        self._rhs_lift_kernel: Any | None = None
        self._action_flops = _operator_total_flops(self.action_op, self.mesh)
        self._destroyed = False

    def attach_block_jacobi(self, pc: Any) -> BlockJacobiPC:
        """Lazily compile & attach a GPU Point-Block Jacobi PC for coupled vector operators."""
        if self._block_jacobi_pc is None:
            bj = BlockJacobiPC(
                self.form,
                self.mesh,
                comm=self.comm,
                halo=self._row_halo,
                constants_buffer=self._constants_buffer,
                max_regs_32bit=self._max_regs_32bit,
                compile_options=self._compile_options,
                warn_on_spills=self._warn_on_spills,
            )
            bj_dms = self._bind_coeff_dms_for_op(bj.block_diag_op)
            if bj_dms:
                bj._coeff_dms.update(bj_dms)
            if self._action_coeff_buffers:
                by_obj = {
                    self.action_op.form_spec.coefficients[idx]: buf
                    for idx, buf in self._action_coeff_buffers.items()
                }
                for idx, c_obj in enumerate(bj.block_diag_op.form_spec.coefficients):
                    if c_obj in by_obj:
                        bj._coeff_bufs[idx] = by_obj[c_obj]
            self._block_jacobi_pc = bj
        self._block_jacobi_pc.attach(pc)
        return self._block_jacobi_pc

    def refresh_bcs(self) -> None:
        """Refresh cached BC flags and bound operators after ``MeshGPU.set_bcs()``."""
        self._has_any_bc = (
            self._row_halo.allreduce_any(self.mesh.d_bc_mask is not None)
            if self._row_halo is not None
            else (self.mesh.d_bc_mask is not None)
        )
        self._invalidate_bindings()

    def _invalidate_bindings(self) -> None:
        self._bound_action = None
        if self._bound_action_int is not None:
            self._bound_action_int.close()
        self._bound_action_int = None
        if self._bound_action_bnd is not None:
            self._bound_action_bnd.close()
        self._bound_action_bnd = None
        self._bound_diag = None
        if self._block_jacobi_pc is not None:
            if self._action_coeff_buffers:
                by_obj = {
                    self.action_op.form_spec.coefficients[idx]: buf
                    for idx, buf in self._action_coeff_buffers.items()
                }
                for idx, c_obj in enumerate(
                    self._block_jacobi_pc.block_diag_op.form_spec.coefficients
                ):
                    if c_obj in by_obj:
                        self._block_jacobi_pc._coeff_bufs[idx] = by_obj[c_obj]
            self._block_jacobi_pc._constants_buf = self._constants_buffer
            self._block_jacobi_pc.invalidate()
        if self._mat is not None:
            self._mat.stateIncrease()

    @property
    def mat(self) -> Any:
        """Return the underlying GPU-resident PETSc ``Mat``."""
        return self._mat

    def _resolve_coeff_key(self, key: int | ufl.Coefficient) -> ufl.Coefficient:
        if isinstance(key, int):
            coeff: ufl.Coefficient = self.form.coefficients()[key]
            return coeff
        return key

    def _bind_coeff_dms_for_op(self, op: MatrixFreeOperator) -> dict[int, Any]:
        bound: dict[int, Any] = {}
        if not self._coeff_dms_by_obj:
            return bound
        for red_idx, c_obj in enumerate(op.form_spec.coefficients):
            dm_by_layout = self._coeff_dms_by_obj.get(c_obj)
            if dm_by_layout is not None:
                bound[red_idx] = dm_by_layout
        return bound

    def set_coefficient_dofmaps(
        self, coeff_dofmaps: Mapping[Any, npt.NDArray[Any]]
    ) -> None:
        """Upload custom per-coefficient DOF maps (e.g., DG0 coefficients on a CG2 space)."""
        for key, dm_arr in coeff_dofmaps.items():
            c_obj = self._resolve_coeff_key(key)
            dm_pair = self.mesh.upload_dofmap_pair(dm_arr, stream=self._stream)
            self._owned_buffers.extend(dm_pair.values())
            self._coeff_dms_by_obj[c_obj] = dm_pair
        self._action_coeff_dms = self._bind_coeff_dms_for_op(self.action_op)
        if self.diagonal_op is not None:
            self._diag_coeff_dms = self._bind_coeff_dms_for_op(self.diagonal_op)
        self._invalidate_bindings()

    def set_coefficients(
        self, coeff_arrays: Mapping[Any, npt.NDArray[Any]]
    ) -> None:
        """Upload non-action form coefficients to GPU memory.

        ``coeff_arrays`` may be keyed either by original form coefficient index ``(0, 1, ...)``
        from ``a(u, v)`` or directly by ``ufl.Coefficient`` object.
        """
        uploaded: dict[Any, Any] = {}
        for key, arr in coeff_arrays.items():
            c_obj = self._resolve_coeff_key(key)
            buf = to_device(
                np.asarray(arr, dtype=self.mesh.dtype),
                device=self.mesh.device,
                stream=self._stream,
            )
            self._owned_buffers.append(buf)
            self._coeff_bufs_by_obj[c_obj] = buf
            uploaded[c_obj] = buf

        # Bind buffers to reduced coefficient indices in action_op and diagonal_op
        for red_idx, c_obj in enumerate(self.action_op.form_spec.coefficients):
            if c_obj in uploaded:
                self._action_coeff_buffers[red_idx] = uploaded[c_obj]

        if self.diagonal_op is not None:
            for red_idx, c_obj in enumerate(self.diagonal_op.form_spec.coefficients):
                if c_obj in uploaded:
                    self._diag_coeff_buffers[red_idx] = uploaded[c_obj]
        self._invalidate_bindings()

    def _ensure_const_table(self) -> _ConstantTable:
        if self._const_table is None:
            self._const_table = _ConstantTable(self.mesh, self._stream)
        return self._const_table

    def _apply_constants_values(
        self,
        table: _ConstantTable,
        constants: Mapping[ufl.Constant, Any] | npt.NDArray[Any] | Sequence[float],
        *,
        sync: bool = True,
    ) -> None:
        if isinstance(constants, Mapping):
            table.update_many(constants, sync=sync)
            return
        fconsts = tuple(self.action_op.form_spec.constants)
        seq = np.asarray(constants, dtype=self.mesh.dtype).ravel()
        expected = sum(_const_flat_size(c) for c in fconsts)
        if seq.size != expected:
            raise ValueError(
                f"Positional `constants` length {seq.size} does not match "
                f"flattened form constants length {expected}."
            )
        off = 0
        mapped: dict[ufl.Constant, npt.NDArray[Any]] = {}
        for c_obj in fconsts:
            sz = _const_flat_size(c_obj)
            mapped[c_obj] = seq[off : off + sz]
            off += sz
        table.update_many(mapped, sync=sync)

    def set_constants(
        self, constants: Mapping[ufl.Constant, Any] | npt.NDArray[Any] | Sequence[float]
    ) -> None:
        """Upload keyed or positional ``ufl.Constant`` values to GPU via ``_ConstantTable``."""
        table = self._ensure_const_table()
        self._apply_constants_values(table, constants, sync=True)
        self._constants_buffer = table.register_operator(self.action_op)
        if self.diagonal_op is not None:
            self._diag_constants_buffer = table.register_operator(self.diagonal_op)
        if self.adjoint_op is not None:
            self._adj_constants_buffer = table.register_operator(self.adjoint_op)
        self._stream.sync()
        self._invalidate_bindings()

    def update_coefficient(
        self,
        key: int | ufl.Coefficient,
        arr: npt.NDArray[Any],
        *,
        sync: bool = True,
    ) -> None:
        """Update an already-registered coefficient buffer in-place (zero reallocation)."""
        c_obj = self._resolve_coeff_key(key)
        buf = self._coeff_bufs_by_obj.get(c_obj)
        if buf is None:
            raise KeyError(
                f"Coefficient {key!r} was not registered via `coeff_arrays`/`set_coefficients`."
            )
        host = np.ascontiguousarray(arr, dtype=self.mesh.dtype)
        if host.nbytes != buf.size:
            raise ValueError(
                f"Coefficient array size ({host.nbytes} bytes) does not match "
                f"GPU buffer ({buf.size} bytes)."
            )
        cc = _import_cuda_core()
        hbuf = cc.Buffer.from_handle(host.ctypes.data, host.nbytes, owner=host)
        buf.copy_from(hbuf, stream=self._stream)
        if sync:
            self._stream.sync()
        if self._block_jacobi_pc is not None:
            self._block_jacobi_pc.invalidate()
        self._mat.stateIncrease()

    def update_constants(
        self,
        constants: Mapping[ufl.Constant, Any] | npt.NDArray[Any] | Sequence[float],
        *,
        sync: bool = True,
    ) -> None:
        """Update keyed or positional UFL constants in-place on GPU (zero reallocation)."""
        if self._const_table is None:
            raise RuntimeError("No `constants` buffer was allocated at init.")
        self._apply_constants_values(self._const_table, constants, sync=sync)
        if self._block_jacobi_pc is not None:
            self._block_jacobi_pc.invalidate()
        self._mat.stateIncrease()

    def set_nullspace(
        self,
        vecs: Sequence[Any] = (),
        *,
        constant: bool = False,
        transpose: bool = False,
    ) -> Any:
        """Attach a PETSc ``MatNullSpace`` (e.g. constant mode for pure Neumann PDEs)."""
        PETSc = _import_petsc()
        ns = PETSc.NullSpace().create(constant=constant, vectors=list(vecs), comm=self.comm)
        self._mat.setNullSpace(ns)
        if transpose:
            self._mat.setTransposeNullSpace(ns)
        self._nullspaces.append(ns)
        return ns

    def set_near_nullspace(self, vecs: Sequence[Any], *, constant: bool = False) -> Any:
        """Attach a PETSc near-nullspace (e.g. rigid-body modes for AMG)."""
        PETSc = _import_petsc()
        ns = PETSc.NullSpace().create(constant=constant, vectors=list(vecs), comm=self.comm)
        self._mat.setNearNullSpace(ns)
        self._nullspaces.append(ns)
        return ns

    def create_vecs(self) -> tuple[Any, Any]:
        """Return a pair ``(x, y)`` of GPU-resident ``VECCUDA`` vectors compatible with this Mat."""
        if self._row_halo is not None and self._col_halo is not None:
            return self._col_halo.create_global_vec(), self._row_halo.create_global_vec()
        x = create_cuda_vec(
            self.trial_mesh.total_dofs, comm=self.comm, block_size=self.trial_mesh.block_size
        )
        y = create_cuda_vec(self.mesh.total_dofs, comm=self.comm, block_size=self.mesh.block_size)
        return x, y

    def _get_bound_action(self) -> BoundOperator:
        if self._bound_action is None:
            is_square = self.trial_mesh is self.mesh
            x_mask = self.trial_mesh.d_bc_mask if not is_square else None
            if not is_square and x_mask is None:
                x_mask = np.uint64(0)
            self._bound_action = self.action_op.bind(
                self.mesh,
                coeff_buffers=self._action_coeff_buffers,
                coeff_dofmaps=self._action_coeff_dms or None,
                constants_buffer=self._constants_buffer,
                trial_mesh=None if is_square else self.trial_mesh,
                trial_bc_mask=x_mask,
                apply_bc_identity=(is_square and self._row_halo is None),
            )
        return self._bound_action

    def _apply_owned_bc_identity(self, x: Any, y: Any, *, add: bool = False) -> None:
        if (
            self.trial_mesh is not self.mesh
            or self.mesh.d_bc_mask is None
            or self.mesh.d_owned_bc_indices is None
        ):
            return
        n = self.mesh.num_owned_bc_dofs
        if n == 0:
            return
        ker = self.action_op._get_bc_helper("add" if add else "set")
        grid = (n + 255) // 256
        with petsc_vec_buffer(x, "r") as d_x, petsc_vec_buffer(y, "rw") as d_y:
            ker.launch(
                self._stream, grid, 256, np.int32(n), self.mesh.d_owned_bc_indices, d_x, d_y
            )

    def _get_bound_action_overlap(self) -> tuple[BoundOperator, BoundOperator]:
        assert self._row_halo is not None
        assert self._row_halo.interior_subset is not None
        assert self._row_halo.boundary_subset is not None
        if self._bound_action_int is None or self._bound_action_bnd is None:
            owned_nbytes = self._row_halo.num_owned_dofs * self.action_op.dtype.itemsize
            self._bound_action_int = self.action_op.bind(
                self.mesh,
                coeff_buffers=self._action_coeff_buffers,
                coeff_dofmaps=self._action_coeff_dms or None,
                constants_buffer=self._constants_buffer,
                apply_bc_identity=False,
                y_nbytes=owned_nbytes,
                stream=self._stream,
                cell_subset=self._row_halo.interior_subset,
            )
            self._bound_action_bnd = self.action_op.bind(
                self.mesh,
                coeff_buffers=self._action_coeff_buffers,
                coeff_dofmaps=self._action_coeff_dms or None,
                constants_buffer=self._constants_buffer,
                apply_bc_identity=False,
                stream=self._stream,
                cell_subset=self._row_halo.boundary_subset,
            )
        return self._bound_action_int, self._bound_action_bnd

    def _mult(self, x: Any, y: Any) -> None:
        PETSc = _import_petsc()
        validate_cuda_vec(x)
        validate_cuda_vec(y)
        if self._use_overlap and self._row_halo is not None:
            b_int, b_bnd = self._get_bound_action_overlap()
            self._row_halo.execute_overlapped(b_int, b_bnd, y, zero_output=True, x_global=x)
            self._apply_owned_bc_identity(x, y, add=False)
        elif self._row_halo is not None and self._col_halo is not None:
            bound = self._get_bound_action()
            x_loc = self._col_halo.global_to_local(x)
            y_loc = self._row_halo.y_local
            hx = x_loc.getCUDAHandle("r")
            hy = y_loc.getCUDAHandle("w")
            try:
                bound.launch(self._stream, x_ptr=int(hx), y_ptr=int(hy), zero_output=True)
            finally:
                y_loc.restoreCUDAHandle(hy, "w")
                x_loc.restoreCUDAHandle(hx, "r")
            self._row_halo.local_to_global_add(y_loc, y, zero_output=True)
            self._apply_owned_bc_identity(x, y, add=False)
        else:
            bound = self._get_bound_action()
            hx = x.getCUDAHandle("r")
            hy = y.getCUDAHandle("w")
            try:
                bound.launch(self._stream, x_ptr=int(hx), y_ptr=int(hy), zero_output=True)
            finally:
                y.restoreCUDAHandle(hy, "w")
                x.restoreCUDAHandle(hx, "r")
        PETSc.Log.logFlops(self._action_flops)

    def _mult_add(self, x: Any, v: Any, y: Any) -> None:
        PETSc = _import_petsc()
        validate_cuda_vec(x)
        validate_cuda_vec(y)
        if v != y:
            v.copy(y)
        if self._use_overlap and self._row_halo is not None:
            b_int, b_bnd = self._get_bound_action_overlap()
            self._row_halo.execute_overlapped(b_int, b_bnd, y, zero_output=False, x_global=x)
            self._apply_owned_bc_identity(x, y, add=True)
        elif self._row_halo is not None and self._col_halo is not None:
            bound = self._get_bound_action()
            x_loc = self._col_halo.global_to_local(x)
            y_loc = self._row_halo.y_local
            hx = x_loc.getCUDAHandle("r")
            hy = y_loc.getCUDAHandle("w")
            try:
                bound.launch(self._stream, x_ptr=int(hx), y_ptr=int(hy), zero_output=True)
            finally:
                y_loc.restoreCUDAHandle(hy, "w")
                x_loc.restoreCUDAHandle(hx, "r")
            self._row_halo.local_to_global_add(y_loc, y, zero_output=False)
            self._apply_owned_bc_identity(x, y, add=True)
        else:
            bound = self._get_bound_action()
            hx = x.getCUDAHandle("r")
            hy = y.getCUDAHandle("rw")
            try:
                bound.launch(self._stream, x_ptr=int(hx), y_ptr=int(hy), zero_output=False)
            finally:
                y.restoreCUDAHandle(hy, "rw")
                x.restoreCUDAHandle(hx, "r")
        PETSc.Log.logFlops(self._action_flops)

    def _mult_transpose(self, x: Any, y: Any) -> None:
        PETSc = _import_petsc()
        if self.adjoint_op is None:
            self.adjoint_op = mpi_compile_guard(
                self.comm,
                lambda: compile_form(
                    self.form,
                    mode="adjoint_action",
                    scalar_type=self.scalar_type,
                    device_id=self.mesh.device_id,
                    max_regs_32bit=self._max_regs_32bit,
                    compile_options=self._compile_options,
                    warn_on_spills=self._warn_on_spills,
                ),
            )
            if self._const_table is not None:
                self._adj_constants_buffer = self._const_table.register_operator(self.adjoint_op)
        # Re-bind any uploaded coefficients for adjoint_op
        adj_cbufs: dict[int, Any] = {}
        if self._action_coeff_buffers:
            by_obj = {
                self.action_op.form_spec.coefficients[idx]: buf
                for idx, buf in self._action_coeff_buffers.items()
            }
            for red_idx, c_obj in enumerate(self.adjoint_op.form_spec.coefficients):
                if c_obj in by_obj:
                    adj_cbufs[red_idx] = by_obj[c_obj]

        adj_dms = self._bind_coeff_dms_for_op(self.adjoint_op)
        if self._row_halo is not None and self._col_halo is not None:
            x_loc = self._row_halo.global_to_local(x)
            y_loc = self._col_halo.y_local
            with petsc_vec_buffer(x_loc, "r") as d_x, petsc_vec_buffer(y_loc, "w") as d_y:
                self.adjoint_op.apply_device(
                    self.mesh,
                    d_x,
                    d_y,
                    stream=self._stream,
                    coeff_buffers=adj_cbufs,
                    coeff_dofmaps=adj_dms or None,
                    constants_buffer=self._adj_constants_buffer,
                    zero_output=True,
                    apply_bc_identity=False,
                )
            self._col_halo.local_to_global_add(y_loc, y, zero_output=True)
            self._apply_owned_bc_identity(x, y, add=False)
        else:
            with petsc_vec_buffer(x, "r") as d_x, petsc_vec_buffer(y, "w") as d_y:
                self.adjoint_op.apply_device(
                    self.mesh,
                    d_x,
                    d_y,
                    stream=self._stream,
                    coeff_buffers=adj_cbufs,
                    coeff_dofmaps=adj_dms or None,
                    constants_buffer=self._adj_constants_buffer,
                    zero_output=True,
                )
        PETSc.Log.logFlops(_operator_total_flops(self.adjoint_op, self.mesh))

    def _get_diagonal(self, d: Any) -> None:
        PETSc = _import_petsc()
        validate_cuda_vec(d)
        if self.diagonal_op is None:
            self.diagonal_op = mpi_compile_guard(
                self.comm,
                lambda: compile_form(
                    self.form,
                    mode="diagonal",
                    scalar_type=self.scalar_type,
                    device_id=self.mesh.device_id,
                    max_regs_32bit=self._max_regs_32bit,
                    compile_options=self._compile_options,
                    warn_on_spills=self._warn_on_spills,
                ),
            )
            if self._const_table is not None:
                self._diag_constants_buffer = self._const_table.register_operator(self.diagonal_op)
            self._diag_coeff_dms = self._bind_coeff_dms_for_op(self.diagonal_op)
            self._bound_diag = None
        if self._bound_diag is None:
            self._bound_diag = self.diagonal_op.bind(
                self.mesh,
                coeff_buffers=self._diag_coeff_buffers,
                coeff_dofmaps=self._diag_coeff_dms or None,
                constants_buffer=self._diag_constants_buffer,
                apply_bc_identity=(self._row_halo is None),
            )
        if self._row_halo is not None:
            y_loc = self._row_halo.y_local
            hd = y_loc.getCUDAHandle("w")
            try:
                self._bound_diag.launch(self._stream, y_ptr=int(hd), zero_output=True)
            finally:
                y_loc.restoreCUDAHandle(hd, "w")
            self._row_halo.local_to_global_add(y_loc, d, zero_output=True)
            if (
                self.mesh.d_bc_mask is not None
                and self.mesh.d_owned_bc_indices is not None
                and self.mesh.num_owned_bc_dofs > 0
            ):
                n = self.mesh.num_owned_bc_dofs
                ker = self.diagonal_op._get_bc_helper("diagonal")
                grid = (n + 255) // 256
                with petsc_vec_buffer(d, "rw") as d_owned:
                    ker.launch(
                        self._stream,
                        grid,
                        256,
                        np.int32(n),
                        self.mesh.d_owned_bc_indices,
                        d_owned,
                    )
        else:
            hd = d.getCUDAHandle("w")
            try:
                self._bound_diag.launch(self._stream, y_ptr=int(hd), zero_output=True)
            finally:
                d.restoreCUDAHandle(hd, "w")
        PETSc.Log.logFlops(_operator_total_flops(self.diagonal_op, self.mesh))

    def apply_bc_to_vec(self, u: Any) -> None:
        """Enforce ``u[bc] = mesh.d_bc_values[bc]`` in-place on a PETSc ``VECCUDA`` vector."""
        if self.mesh.d_bc_mask is None:
            return
        with petsc_vec_buffer(u, "rw") as d_u:
            self.mesh.apply_bc_values(
                d_u, owned_only=(self._row_halo is not None), stream=self._stream
            )

    def _ensure_lift_kernels(self) -> None:
        if self._extract_bc_kernel is None or self._rhs_lift_kernel is None:
            ctype = "float" if self.scalar_type == "float32" else "double"
            src = _BC_LIFT_HELPERS.format(ctype=ctype)
            self._extract_bc_kernel = mpi_compile_guard(
                self.comm,
                lambda: compile_cuda_kernel(
                    src,
                    "cufc_extract_bc_only",
                    device_id=self.mesh.device_id,
                    block_size=256,
                    warn_on_spills=False,
                ),
            )
            self._rhs_lift_kernel = mpi_compile_guard(
                self.comm,
                lambda: compile_cuda_kernel(
                    src,
                    "cufc_apply_rhs_bc_lift",
                    device_id=self.mesh.device_id,
                    block_size=256,
                    warn_on_spills=False,
                ),
            )

    def _lift_rhs_with_device_g(self, b: Any, d_g: Any) -> None:
        self._ensure_lift_kernels()
        assert self._extract_bc_kernel is not None
        assert self._rhs_lift_kernel is not None

        n = self.mesh.total_dofs
        grid = (n + 255) // 256
        nbytes = n * self.mesh.dtype.itemsize
        d_g_bc = self.mesh.device.allocate(nbytes, stream=self._stream)
        d_ag_bc = self.mesh.device.allocate(nbytes, stream=self._stream)
        try:
            with petsc_vec_buffer(b, "rw") as d_b:
                # 1. Build g_bc (zero on interior, g on BC DOFs)
                self._extract_bc_kernel.launch(
                    self._stream, grid, 256, np.int32(n), self.mesh.d_bc_mask, d_g, d_g_bc
                )
                # 2. Compute raw A * g_bc with BC masking temporarily disabled so column
                #    couplings from BC DOFs into interior DOFs are evaluated!
                saved_mask = self.mesh.d_bc_mask
                self.mesh.d_bc_mask = None
                try:
                    self.action_op.apply_device(
                        self.mesh,
                        d_g_bc,
                        d_ag_bc,
                        stream=self._stream,
                        coeff_buffers=self._action_coeff_buffers,
                        coeff_dofmaps=self._action_coeff_dms or None,
                        constants_buffer=self._constants_buffer,
                        zero_output=True,
                    )
                finally:
                    self.mesh.d_bc_mask = saved_mask
                # 3. Update b[interior] -= (A * g_bc)[interior], b[bc] = g[bc]
                self._rhs_lift_kernel.launch(
                    self._stream,
                    grid,
                    256,
                    np.int32(n),
                    self.mesh.d_bc_mask,
                    d_g,
                    d_ag_bc,
                    d_b,
                )
        finally:
            d_g_bc.close()
            d_ag_bc.close()

    def _lift_rhs_distributed(self, b: Any, d_g: Any | None) -> None:
        assert self._row_halo is not None and self._col_halo is not None
        self._ensure_lift_kernels()
        assert self._extract_bc_kernel is not None
        assert self._rhs_lift_kernel is not None

        n_owned = self.mesh.num_owned_total_dofs
        grid = (n_owned + 255) // 256
        g_bc_owned = self._col_halo.create_global_vec()
        ag_bc_owned = self._row_halo.create_global_vec()
        try:
            if self.mesh.d_bc_mask is not None and d_g is not None and n_owned > 0:
                with petsc_vec_buffer(g_bc_owned, "w") as d_g_bc:
                    self._extract_bc_kernel.launch(
                        self._stream,
                        grid,
                        256,
                        np.int32(n_owned),
                        self.mesh.d_bc_mask,
                        d_g,
                        d_g_bc,
                    )
            else:
                g_bc_owned.zeroEntries()

            # Forward-scatter owned BC values so ghost BC DOFs match across all MPI ranks
            g_bc_local = self._col_halo.global_to_local(g_bc_owned)
            y_loc = self._row_halo.y_local
            saved_mask = self.mesh.d_bc_mask
            self.mesh.d_bc_mask = None
            try:
                with petsc_vec_buffer(g_bc_local, "r") as d_gl, petsc_vec_buffer(
                    y_loc, "w"
                ) as d_yl:
                    self.action_op.apply_device(
                        self.mesh,
                        d_gl,
                        d_yl,
                        stream=self._stream,
                        coeff_buffers=self._action_coeff_buffers,
                        coeff_dofmaps=self._action_coeff_dms or None,
                        constants_buffer=self._constants_buffer,
                        zero_output=True,
                        apply_bc_identity=False,
                    )
            finally:
                self.mesh.d_bc_mask = saved_mask

            self._row_halo.local_to_global_add(y_loc, ag_bc_owned, zero_output=True)
            if self.mesh.d_bc_mask is not None and d_g is not None and n_owned > 0:
                with petsc_vec_buffer(ag_bc_owned, "r") as d_ag, petsc_vec_buffer(b, "rw") as d_b:
                    self._rhs_lift_kernel.launch(
                        self._stream,
                        grid,
                        256,
                        np.int32(n_owned),
                        self.mesh.d_bc_mask,
                        d_g,
                        d_ag,
                        d_b,
                    )
            else:
                b.axpy(-1.0, ag_bc_owned)
        finally:
            g_bc_owned.destroy()
            ag_bc_owned.destroy()

    def lift_rhs(self, b: Any, g: Any | None = None) -> None:
        """Apply inhomogeneous Dirichlet lifting ``b <- b - A_raw * g_bc; b[bc] = g[bc]`` on GPU.

        ``g`` may be:
          - ``None``: uses ``self.mesh.d_bc_values`` directly (zero allocation),
          - a NumPy array of length ``mesh.num_bc_dofs``, ``mesh.num_owned_total_dofs``,
            or ``mesh.total_dofs``,
          - a PETSc ``VECCUDA`` vector compatible with this operator.
        """
        is_dist = self._row_halo is not None
        if not is_dist and self.mesh.d_bc_mask is None:
            return
        if is_dist and not self._has_any_bc and g is None:
            return

        if g is None:
            if self.mesh.d_bc_mask is not None and self.mesh.d_bc_values is None:
                raise ValueError(
                    "lift_rhs(b) with g=None requires mesh.d_bc_values; "
                    "pass `bc_values` to MeshGPU or call mesh.set_bc_values()."
                )
            if is_dist:
                self._lift_rhs_distributed(b, self.mesh.d_bc_values)
            else:
                self._lift_rhs_with_device_g(b, self.mesh.d_bc_values)
            return

        if isinstance(g, np.ndarray):
            arr = np.ascontiguousarray(g, dtype=self.mesh.dtype).ravel()
            if arr.size in (self.mesh.total_dofs, self.mesh.num_owned_total_dofs):
                if is_dist and arr.size == self.mesh.total_dofs:
                    arr = arr[: self.mesh.num_owned_total_dofs]
                d_g_tmp = to_device(arr, device=self.mesh.device, stream=self._stream)
                try:
                    if is_dist:
                        self._lift_rhs_distributed(b, d_g_tmp)
                    else:
                        self._lift_rhs_with_device_g(b, d_g_tmp)
                finally:
                    d_g_tmp.close()
                return
            if arr.size == self.mesh.num_bc_dofs and self.mesh.d_bc_indices is not None:
                d_c = to_device(arr, device=self.mesh.device, stream=self._stream)
                d_g_tmp = self.mesh.device.allocate(
                    self.mesh.total_dofs * self.mesh.dtype.itemsize, stream=self._stream
                )
                try:
                    d_g_tmp.fill(0, stream=self._stream)
                    ker = self.mesh._get_bc_value_kernel("scatter")
                    grid = (self.mesh.num_bc_dofs + 255) // 256
                    ker.launch(
                        self._stream,
                        grid,
                        256,
                        np.int32(self.mesh.num_bc_dofs),
                        self.mesh.d_bc_indices,
                        d_c,
                        d_g_tmp,
                    )
                    if is_dist:
                        self._lift_rhs_distributed(b, d_g_tmp)
                    else:
                        self._lift_rhs_with_device_g(b, d_g_tmp)
                finally:
                    d_c.close()
                    d_g_tmp.close()
                return
            raise ValueError(
                f"g array length {arr.size} must match num_bc_dofs={self.mesh.num_bc_dofs}, "
                f"num_owned_total_dofs={self.mesh.num_owned_total_dofs}, "
                f"or total_dofs={self.mesh.total_dofs}."
            )

        with petsc_vec_buffer(g, "r") as d_g:
            if is_dist:
                self._lift_rhs_distributed(b, d_g)
            else:
                self._lift_rhs_with_device_g(b, d_g)

    def destroy(self) -> None:
        """Destroy the PETSc Mat and release any owned auxiliary GPU buffers."""
        if self._destroyed:
            return
        if self._block_jacobi_pc is not None:
            self._block_jacobi_pc.destroy()
            self._block_jacobi_pc = None
        if self._bound_action_int is not None:
            self._bound_action_int.close()
            self._bound_action_int = None
        if self._bound_action_bnd is not None:
            self._bound_action_bnd.close()
            self._bound_action_bnd = None
        if self._col_halo is not None and self._col_halo is not self._row_halo:
            self._col_halo.destroy()
        if self._row_halo is not None:
            self._row_halo.destroy()
        self._row_halo = None
        self._col_halo = None
        for ns in self._nullspaces:
            ns.destroy()
        self._nullspaces.clear()
        if self._const_table is not None:
            self._const_table.destroy()
            self._const_table = None
        self._mat.destroy()
        for buf in self._owned_buffers:
            buf.close()
        self._owned_buffers.clear()
        self._destroyed = True

    def __enter__(self) -> MatShell:
        return self

    def __exit__(self, *_: object) -> None:
        self.destroy()
