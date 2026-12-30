"""GPU-resident PETSc MatShell wrapper backed by compiled cufc CUDA kernels."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import ufl

from cufem.cufc.jit.introspection import KernelStats
from cufem.cufc.jit.nvrtc_backend import CompileOptions, to_device
from cufem.cufc.optimize.strategy import DofmapLayout
from cufem.petsc._bc import (
    apply_owned_bc_identity,
    compile_extract_bc_kernel,
    extract_bc_for_lift,
)
from cufem.petsc._constants import _const_flat_size, _ConstantTable
from cufem.petsc._halo import HaloExchange, launch_bound_op
from cufem.petsc.block_jacobi import BlockJacobiPC
from cufem.petsc.vec_interop import (
    _import_petsc,
    collect_operator_kernel_stats,
    comm_size,
    copy_value_to_device_buffer,
    create_cuda_vec,
    get_petsc_stream,
    is_cell_everywhere_form,
    mpi_compile_guard,
    operator_total_flops,
    petsc_scalar_type,
    petsc_vec_buffer,
    validate_cuda_vec,
)
from cufem.runtime.mesh_gpu import MeshGPU
from cufem.runtime.operator import BoundOperator, MatrixFreeOperator, compile_form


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
        compile_options: CompileOptions | None = None,
        owned_meshes: Sequence[MeshGPU] = (),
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
        self._compile_options: CompileOptions = compile_options or CompileOptions()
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
                compile_options=self._compile_options,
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
                        compile_options=self._compile_options,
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
        self._action_flops = operator_total_flops(self.action_op, self.mesh)
        self._owned_meshes: list[MeshGPU] = list(owned_meshes)
        self._closed = False

    def attach_block_jacobi(self, pc: Any) -> BlockJacobiPC:
        """Lazily compile & attach a GPU Point-Block Jacobi PC for coupled vector operators."""
        if self._block_jacobi_pc is None:
            bj = BlockJacobiPC(
                self.form,
                self.mesh,
                comm=self.comm,
                halo=self._row_halo,
                constants_buffer=self._constants_buffer,
                compile_options=self._compile_options,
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

    def set_coefficient_dofmaps(self, coeff_dofmaps: Mapping[Any, npt.NDArray[Any]]) -> None:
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

    def set_coefficients(self, coeff_arrays: Mapping[Any, npt.NDArray[Any]]) -> None:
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

    def mark_coefficients_dirty(self) -> None:
        """Notify PETSc and attached preconditioners that GPU coefficient/constant data changed."""
        if self._block_jacobi_pc is not None:
            self._block_jacobi_pc.invalidate()
        self._mat.stateIncrease()

    def update_coefficient(
        self,
        key: int | ufl.Coefficient,
        value: Any,
        *,
        sync: bool = True,
    ) -> None:
        """Update a registered coefficient buffer from host array, ``Buffer``, or ``VECCUDA``."""
        c_obj = self._resolve_coeff_key(key)
        buf = self._coeff_bufs_by_obj.get(c_obj)
        if buf is None:
            raise KeyError(
                f"Coefficient {key!r} was not registered via `coeff_arrays`/`set_coefficients`."
            )
        copy_value_to_device_buffer(
            buf, value, dtype=self.mesh.dtype, stream=self._stream, label=f"Coefficient {key!r}"
        )
        if sync:
            self._stream.sync()
        self.mark_coefficients_dirty()

    def update_coefficients(
        self,
        values: Mapping[Any, Any],
        *,
        sync: bool = True,
    ) -> None:
        """Batch-update registered coefficient buffers from host or GPU values."""
        for key, value in values.items():
            c_obj = self._resolve_coeff_key(key)
            buf = self._coeff_bufs_by_obj.get(c_obj)
            if buf is None:
                raise KeyError(
                    f"Coefficient {key!r} was not registered via `coeff_arrays`/`set_coefficients`."
                )
            copy_value_to_device_buffer(
                buf, value, dtype=self.mesh.dtype, stream=self._stream, label=f"Coefficient {key!r}"
            )
        if sync:
            self._stream.sync()
        self.mark_coefficients_dirty()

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
        self.mark_coefficients_dirty()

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

    def _get_bound_action_overlap(self) -> tuple[BoundOperator, BoundOperator]:
        assert self._row_halo is not None
        if self._bound_action_int is None or self._bound_action_bnd is None:
            self._bound_action_int, self._bound_action_bnd = self._row_halo.bind_overlap_pair(
                self.action_op,
                coeff_buffers=self._action_coeff_buffers,
                coeff_dofmaps=self._action_coeff_dms or None,
                constants_buffer=self._constants_buffer,
            )
        return self._bound_action_int, self._bound_action_bnd

    def _mult(self, x: Any, y: Any) -> None:
        PETSc = _import_petsc()
        validate_cuda_vec(x)
        validate_cuda_vec(y)
        is_sq = self.trial_mesh is self.mesh
        launch_bound_op(
            self._stream,
            y,
            bound_getter=self._get_bound_action,
            halo=self._row_halo,
            col_halo=self._col_halo,
            overlap_getter=self._get_bound_action_overlap if self._use_overlap else None,
            x_vec=x,
            zero_output=True,
            bc_tail="identity_set" if is_sq else None,
            mesh=self.mesh,
            bc_op=self.action_op,
        )
        PETSc.Log.logFlops(self._action_flops)

    def _mult_add(self, x: Any, v: Any, y: Any) -> None:
        PETSc = _import_petsc()
        validate_cuda_vec(x)
        validate_cuda_vec(y)
        if v != y:
            v.copy(y)
        is_sq = self.trial_mesh is self.mesh
        launch_bound_op(
            self._stream,
            y,
            bound_getter=self._get_bound_action,
            halo=self._row_halo,
            col_halo=self._col_halo,
            overlap_getter=self._get_bound_action_overlap if self._use_overlap else None,
            x_vec=x,
            zero_output=False,
            bc_tail="identity_add" if is_sq else None,
            mesh=self.mesh,
            bc_op=self.action_op,
        )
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
                    compile_options=self._compile_options,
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
            if self.trial_mesh is self.mesh:
                apply_owned_bc_identity(self.mesh, self.action_op, x, y, self._stream, add=False)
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
        PETSc.Log.logFlops(operator_total_flops(self.adjoint_op, self.mesh))

    def _get_bound_diag(self) -> BoundOperator:
        assert self.diagonal_op is not None
        if self._bound_diag is None:
            self._bound_diag = self.diagonal_op.bind(
                self.mesh,
                coeff_buffers=self._diag_coeff_buffers,
                coeff_dofmaps=self._diag_coeff_dms or None,
                constants_buffer=self._diag_constants_buffer,
                apply_bc_identity=(self._row_halo is None),
            )
        return self._bound_diag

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
                    compile_options=self._compile_options,
                ),
            )
            if self._const_table is not None:
                self._diag_constants_buffer = self._const_table.register_operator(self.diagonal_op)
            self._diag_coeff_dms = self._bind_coeff_dms_for_op(self.diagonal_op)
            self._bound_diag = None
        launch_bound_op(
            self._stream,
            d,
            bound_getter=self._get_bound_diag,
            halo=self._row_halo,
            zero_output=True,
            bc_tail="diagonal",
            mesh=self.mesh,
            bc_op=self.diagonal_op,
        )
        PETSc.Log.logFlops(operator_total_flops(self.diagonal_op, self.mesh))

    def apply_bc_to_vec(self, u: Any) -> None:
        """Enforce ``u[bc] = mesh.d_bc_values[bc]`` in-place on a PETSc ``VECCUDA`` vector."""
        if self.mesh.d_bc_mask is None:
            return
        with petsc_vec_buffer(u, "rw") as d_u:
            self.mesh.apply_bc_values(
                d_u, owned_only=(self._row_halo is not None), stream=self._stream
            )

    def _ensure_lift_kernels(self) -> None:
        if self._extract_bc_kernel is None:
            self._extract_bc_kernel = compile_extract_bc_kernel(
                self.comm, self.mesh.device_id, self.scalar_type
            )

    def _subtract_raw_bc_action(
        self, g_bc_input: Any, b_vec: Any, *, tmp_out: Any | None = None
    ) -> None:
        """Compute ``b_vec -= A_raw * g_bc_input`` with row and column BC masks disabled."""
        is_sq = self.trial_mesh is self.mesh
        is_petsc_in = hasattr(g_bc_input, "getCUDAHandle")
        owns_tmp = tmp_out is None
        if self._row_halo is not None:
            ag_vec = self._row_halo.create_global_vec() if owns_tmp else tmp_out
            out_vec = self._row_halo.y_local
        else:
            ag_vec = b_vec.duplicate() if owns_tmp else tmp_out
            out_vec = ag_vec
        assert ag_vec is not None

        with petsc_vec_buffer(out_vec, "w") as d_out:
            if is_petsc_in:
                with petsc_vec_buffer(g_bc_input, "r") as d_g_in:
                    self.action_op.apply_device(
                        self.mesh,
                        d_g_in,
                        d_out,
                        stream=self._stream,
                        coeff_buffers=self._action_coeff_buffers,
                        coeff_dofmaps=self._action_coeff_dms or None,
                        constants_buffer=self._constants_buffer,
                        zero_output=True,
                        trial_mesh=None if is_sq else self.trial_mesh,
                        trial_bc_mask=np.uint64(0),
                        apply_bc_identity=False,
                        apply_bc_mask=False,
                    )
            else:
                self.action_op.apply_device(
                    self.mesh,
                    g_bc_input,
                    d_out,
                    stream=self._stream,
                    coeff_buffers=self._action_coeff_buffers,
                    coeff_dofmaps=self._action_coeff_dms or None,
                    constants_buffer=self._constants_buffer,
                    zero_output=True,
                    trial_mesh=None if is_sq else self.trial_mesh,
                    trial_bc_mask=np.uint64(0),
                    apply_bc_identity=False,
                    apply_bc_mask=False,
                )
        if self._row_halo is not None:
            self._row_halo.local_to_global_add(out_vec, ag_vec, zero_output=True)
        b_vec.axpy(-1.0, ag_vec)
        if owns_tmp:
            ag_vec.destroy()

    def lift_rhs(self, b: Any, g: Any | None = None) -> None:
        """Apply inhomogeneous Dirichlet lifting ``b <- b - A_raw * g_bc; b[bc] = g[bc]`` on GPU.

        ``g`` may be:
          - ``None``: uses ``self.mesh.d_bc_values`` directly (zero allocation),
          - a NumPy array of length ``mesh.num_bc_dofs``, ``mesh.num_owned_total_dofs``,
            or ``mesh.total_dofs``,
          - a PETSc ``VECCUDA`` vector compatible with this operator.
        """
        if self.trial_mesh is not self.mesh:
            raise ValueError(
                "MatShell.lift_rhs requires a square operator (trial_mesh is mesh); "
                "use BlockMatShell.lift_rhs for mixed/rectangular block operators."
            )
        is_dist = self._row_halo is not None
        if not is_dist and self.mesh.d_bc_mask is None:
            return
        if is_dist and not self._has_any_bc and g is None:
            return

        tmp_bufs: list[Any] = []
        tmp_vecs: list[Any] = []
        try:
            g_source: Any | None
            if g is None:
                if self.mesh.d_bc_mask is not None and self.mesh.d_bc_values is None:
                    raise ValueError(
                        "lift_rhs(b) with g=None requires mesh.d_bc_values; "
                        "pass `bc_values` to MeshGPU or call mesh.set_bc_values()."
                    )
                g_source = self.mesh.d_bc_values
            elif isinstance(g, np.ndarray):
                arr = np.ascontiguousarray(g, dtype=self.mesh.dtype).ravel()
                if arr.size in (self.mesh.total_dofs, self.mesh.num_owned_total_dofs):
                    if is_dist and arr.size == self.mesh.total_dofs:
                        arr = arr[: self.mesh.num_owned_total_dofs]
                    g_source = to_device(arr, device=self.mesh.device, stream=self._stream)
                    tmp_bufs.append(g_source)
                elif arr.size == self.mesh.num_bc_dofs and self.mesh.d_bc_indices is not None:
                    d_c = to_device(arr, device=self.mesh.device, stream=self._stream)
                    tmp_bufs.append(d_c)
                    g_source = self.mesh.device.allocate(
                        self.mesh.total_dofs * self.mesh.dtype.itemsize, stream=self._stream
                    )
                    tmp_bufs.append(g_source)
                    g_source.fill(0, stream=self._stream)
                    ker = self.mesh._get_bc_value_kernel("scatter")
                    ker.launch(
                        self._stream,
                        (self.mesh.num_bc_dofs + 255) // 256,
                        256,
                        np.int32(self.mesh.num_bc_dofs),
                        self.mesh.d_bc_indices,
                        d_c,
                        g_source,
                    )
                else:
                    raise ValueError(
                        f"g array length {arr.size} must match "
                        f"num_bc_dofs={self.mesh.num_bc_dofs}, "
                        f"num_owned_total_dofs={self.mesh.num_owned_total_dofs}, "
                        f"or total_dofs={self.mesh.total_dofs}."
                    )
            else:
                g_source = g

            self._ensure_lift_kernels()
            g_bc_owned, g_bc_action, lift_vecs, lift_bufs = extract_bc_for_lift(
                self.mesh, self._col_halo, g_source, self._extract_bc_kernel, self._stream
            )
            tmp_vecs.extend(lift_vecs)
            tmp_bufs.extend(lift_bufs)

            self._subtract_raw_bc_action(g_bc_action, b)
            if self.mesh.d_bc_mask is not None and g_bc_owned is not None and g_source is not None:
                with petsc_vec_buffer(b, "rw") as d_b:
                    if hasattr(g_bc_owned, "getCUDAHandle"):
                        with petsc_vec_buffer(g_bc_owned, "r") as d_go:
                            self.mesh.apply_bc_values(
                                d_b, d_values=d_go, owned_only=is_dist, stream=self._stream
                            )
                    else:
                        self.mesh.apply_bc_values(
                            d_b, d_values=g_bc_owned, owned_only=is_dist, stream=self._stream
                        )
        finally:
            for v in tmp_vecs:
                v.destroy()
            for buf in tmp_bufs:
                buf.close()

    def kernel_stats(self) -> dict[str, KernelStats]:
        """Return compiled ``KernelStats`` for this shell and any attached ``BlockJacobiPC``."""
        stats: dict[str, KernelStats] = collect_operator_kernel_stats("action", self.action_op)
        stats.update(collect_operator_kernel_stats("diagonal", self.diagonal_op))
        stats.update(collect_operator_kernel_stats("adjoint", self.adjoint_op))
        if self._block_jacobi_pc is not None:
            stats.update(self._block_jacobi_pc.kernel_stats())
        return stats

    def close(self) -> None:
        """Idempotently destroy the PETSc Mat and release owned GPU buffers/meshes."""
        if self._closed:
            return
        self._closed = True
        if self._block_jacobi_pc is not None:
            self._block_jacobi_pc.close()
            self._block_jacobi_pc = None
        if self._bound_action_int is not None:
            self._bound_action_int.close()
            self._bound_action_int = None
        if self._bound_action_bnd is not None:
            self._bound_action_bnd.close()
            self._bound_action_bnd = None
        if self._col_halo is not None and self._col_halo is not self._row_halo:
            self._col_halo.close()
        if self._row_halo is not None:
            self._row_halo.close()
        self._row_halo = None
        self._col_halo = None
        for ns in self._nullspaces:
            ns.destroy()
        self._nullspaces.clear()
        if self._const_table is not None:
            self._const_table.close()
            self._const_table = None
        self._mat.destroy()
        for buf in self._owned_buffers:
            buf.close()
        self._owned_buffers.clear()
        for m in self._owned_meshes:
            m.close()
        self._owned_meshes.clear()

    def __enter__(self) -> MatShell:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
