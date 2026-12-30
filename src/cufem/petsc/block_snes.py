"""GPU-resident nested multi-field PETSc SNES wrapper (MatNest + PCFIELDSPLIT)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import ufl

from cufem.cufc.frontend.ufl_analysis import prepare_action_form
from cufem.cufc.jit.introspection import KernelStats
from cufem.cufc.jit.nvrtc_backend import CompileOptions, to_device
from cufem.cufc.optimize.strategy import DofmapLayout
from cufem.petsc._bc import (
    _BCResidualState,
    apply_owned_bc_diagonal,
    apply_owned_bc_identity,
    compile_snes_bc_residual_kernel,
)
from cufem.petsc._constants import _ConstantTable
from cufem.petsc._halo import HaloExchange
from cufem.petsc.vec_interop import (
    _import_petsc,
    collect_operator_kernel_stats,
    comm_size,
    copy_value_to_device_buffer,
    create_cuda_vec,
    get_petsc_stream,
    mpi_compile_guard,
    operator_total_flops,
    petsc_scalar_type,
    validate_cuda_vec,
)
from cufem.runtime.mesh_gpu import MeshGPU
from cufem.runtime.operator import BoundOperator, MatrixFreeOperator, compile_form


def _is_empty_form(form: Any) -> bool:
    if form is None:
        return True
    if not hasattr(form, "integrals"):
        return True
    return len(form.integrals()) == 0


class _BlockSNESJacSubContext:
    def __init__(self, owner: BlockSNESProblem, row: int, col: int) -> None:
        self._owner = owner
        self._row = row
        self._col = col

    def mult(self, mat: Any, dx: Any, y: Any) -> None:
        self._owner._jac_block_mult(self._row, self._col, dx, y)

    def getDiagonal(self, mat: Any, d: Any) -> None:  # noqa: N802
        if self._row != self._col:
            raise NotImplementedError("getDiagonal is only defined for diagonal Jacobian blocks.")
        self._owner._jac_block_diagonal(self._row, d)


class BlockSNESProblem:
    """GPU-resident nested nonlinear FEM solver using PETSc ``SNES`` + ``MatNest``.

    Given per-block rank-1 residuals ``[F_0(u_0, u_1, ...; v_0), ...]``, state coefficients
    ``[u_0, u_1, ...]``, and matching ``MeshGPU`` instances, compiles:
      1. Residual evaluation ``F_i`` on each block ``i`` (``mode="residual"``)
      2. Exact Jacobian block actions ``J_ij * dx_j`` (omitting empty/zero blocks)
      3. Exact diagonal-block diagonals ``diag(J_ii)`` for per-field ``PCJACOBI``

    Wires the Jacobian blocks into a ``VECCUDA`` PETSc ``MatNest`` ready for
    ``PCFIELDSPLIT`` (including Schur-complement and additive/multiplicative splits).
    """

    def __init__(
        self,
        residual_forms: Sequence[ufl.Form],
        states: Sequence[ufl.Coefficient],
        meshes: Sequence[MeshGPU],
        *,
        jacobian_forms: Sequence[Sequence[ufl.Form | None]] | None = None,
        comm: Any | None = None,
        g_bc: Sequence[npt.NDArray[Any] | None] | None = None,
        coeff_arrays: Mapping[Any, npt.NDArray[Any]] | None = None,
        coeff_dofmaps: Mapping[Any, npt.NDArray[Any]] | None = None,
        constants: Mapping[ufl.Constant, Any] | None = None,
        compile_options: CompileOptions | None = None,
        owned_meshes: Sequence[MeshGPU] = (),
    ) -> None:
        PETSc = _import_petsc()
        n_blocks = len(residual_forms)
        if n_blocks == 0 or len(states) != n_blocks or len(meshes) != n_blocks:
            raise ValueError(
                "residual_forms, states, and meshes must be non-empty sequences of equal length."
            )
        if jacobian_forms is not None and (
            len(jacobian_forms) != n_blocks or any(len(row) != n_blocks for row in jacobian_forms)
        ):
            raise ValueError(f"Expected {n_blocks}x{n_blocks} jacobian_forms matrix.")
        if g_bc is not None and len(g_bc) != n_blocks:
            raise ValueError(f"Expected {n_blocks} g_bc entries, got {len(g_bc)}.")

        scalar_type = petsc_scalar_type()
        ref_dev = meshes[0].device_id
        for i, m in enumerate(meshes):
            if m.scalar_type != scalar_type:
                raise ValueError(
                    f"meshes[{i}] scalar_type={m.scalar_type!r} does not match "
                    f"PETSc ScalarType={scalar_type!r}."
                )
            if m.device_id != ref_dev:
                raise ValueError(
                    f"All BlockSNESProblem meshes must share the same CUDA device; "
                    f"meshes[0] is on GPU {ref_dev}, meshes[{i}] is on GPU {m.device_id}."
                )

        self.residual_forms: tuple[ufl.Form, ...] = tuple(residual_forms)
        self.states: tuple[ufl.Coefficient, ...] = tuple(states)
        self.meshes: tuple[MeshGPU, ...] = tuple(meshes)
        self.n_blocks = n_blocks
        self.comm = comm if comm is not None else PETSc.COMM_SELF
        self.scalar_type = scalar_type
        self._compile_options: CompileOptions = compile_options or CompileOptions()
        self._stream = get_petsc_stream()
        self._closed = False
        self._owned_buffers: list[Any] = []
        self._owned_meshes: list[MeshGPU] = list(owned_meshes)

        # 1. Compile residual operators, exact Jacobian block actions, and diagonal blocks
        self.residual_ops: list[MatrixFreeOperator] = []
        self.jac_action_ops: list[list[MatrixFreeOperator | None]] = []
        self.jac_diag_ops: list[MatrixFreeOperator | None] = []
        all_ops: list[MatrixFreeOperator] = []

        for i in range(n_blocks):
            rf_i = self.residual_forms[i]
            dev_i = self.meshes[i].device_id

            def _compile_r(rf: ufl.Form = rf_i, dev: int = dev_i) -> MatrixFreeOperator:
                return compile_form(
                    rf,
                    mode="residual",
                    scalar_type=scalar_type,
                    device_id=dev,
                    compile_options=self._compile_options,
                )

            r_op = mpi_compile_guard(self.comm, _compile_r)
            self.residual_ops.append(r_op)
            all_ops.append(r_op)

            row_ops: list[MatrixFreeOperator | None] = []
            diag_op: MatrixFreeOperator | None = None
            for j in range(n_blocks):
                raw_j = (
                    jacobian_forms[i][j]
                    if jacobian_forms is not None
                    else ufl.derivative(self.residual_forms[i], self.states[j])
                )
                if _is_empty_form(raw_j):
                    row_ops.append(None)
                    continue
                assert raw_j is not None
                j_act_form, dx_coeff = prepare_action_form(raw_j)

                def _compile_j(
                    jf: ufl.Form = j_act_form,
                    dc: Any = dx_coeff,
                    dev: int = dev_i,
                ) -> MatrixFreeOperator:
                    return compile_form(
                        jf,
                        mode="action",
                        action_coefficient=dc,
                        scalar_type=scalar_type,
                        device_id=dev,
                        compile_options=self._compile_options,
                    )

                j_op = mpi_compile_guard(self.comm, _compile_j)
                row_ops.append(j_op)
                all_ops.append(j_op)
                if i == j:
                    args = raw_j.arguments()
                    if len(args) == 2 and args[0].ufl_element() == args[1].ufl_element():

                        def _compile_d(
                            dj: ufl.Form = raw_j, dev: int = dev_i
                        ) -> MatrixFreeOperator:
                            return compile_form(
                                dj,
                                mode="diagonal",
                                scalar_type=scalar_type,
                                device_id=dev,
                                compile_options=self._compile_options,
                            )

                        diag_op = mpi_compile_guard(self.comm, _compile_d)
                        all_ops.append(diag_op)
            self.jac_action_ops.append(row_ops)
            self.jac_diag_ops.append(diag_op)

        # 2. Build per-block MPI halo exchanges (only when comm.size > 1)
        is_dist = comm_size(self.comm) > 1
        self._halos: list[HaloExchange | None] = [
            HaloExchange(m, self.comm, stream=self._stream) if is_dist else None
            for m in self.meshes
        ]

        # 3. Persistent GPU state snapshots for Jacobian evaluation
        self._u_jac_vecs: list[Any] = []
        for i, m in enumerate(self.meshes):
            halo_i = self._halos[i]
            v = (
                halo_i.create_local_vec()
                if halo_i is not None
                else create_cuda_vec(m.total_dofs, comm=self.comm, block_size=m.block_size)
            )
            v.set(0.0)
            self._u_jac_vecs.append(v)

        # 4. Upload shared auxiliary coefficients, cross-space dofmaps, and constants
        self._coeff_bufs_by_obj: dict[ufl.Coefficient, Any] = {}
        if coeff_arrays:
            for c_obj, arr in coeff_arrays.items():
                if not isinstance(c_obj, ufl.Coefficient):
                    raise TypeError(
                        "BlockSNESProblem coeff_arrays must be keyed by ufl.Coefficient objects."
                    )
                buf = to_device(
                    np.asarray(arr, dtype=self.meshes[0].dtype),
                    device=self.meshes[0].device,
                    stream=self._stream,
                )
                self._owned_buffers.append(buf)
                self._coeff_bufs_by_obj[c_obj] = buf

        self._coeff_dms_by_obj: dict[ufl.Coefficient, dict[DofmapLayout, Any]] = {}
        if coeff_dofmaps:
            for c_obj, dm_arr in coeff_dofmaps.items():
                if not isinstance(c_obj, ufl.Coefficient):
                    raise TypeError(
                        "BlockSNESProblem coeff_dofmaps must be keyed by ufl.Coefficient objects."
                    )
                dm_pair = self.meshes[0].upload_dofmap_pair(dm_arr, stream=self._stream)
                self._owned_buffers.extend(dm_pair.values())
                self._coeff_dms_by_obj[c_obj] = dm_pair

        self._const_table: _ConstantTable | None = None
        self._op_const_bufs: dict[int, Any | None] = {}
        if constants is not None and len(constants) > 0:
            self._const_table = _ConstantTable(self.meshes[0], self._stream)
            for const_obj, val in constants.items():
                self._const_table.set_initial(const_obj, val)
            for op in all_ops:
                self._op_const_bufs[id(op)] = self._const_table.register_operator(op)

        # Precompute state coefficient slots (block_idx -> reduced_coeff_idx) per operator
        self._op_state_slots: dict[int, list[tuple[int, int]]] = {}
        self._op_coeff_bufs: dict[int, dict[int, Any]] = {}
        self._op_coeff_dms: dict[int, dict[int, Any]] = {}
        for i in range(n_blocks):
            row_mesh = self.meshes[i]
            ops_i: list[MatrixFreeOperator] = [self.residual_ops[i]]
            for op_j in self.jac_action_ops[i]:
                if op_j is not None:
                    ops_i.append(op_j)
            d_op = self.jac_diag_ops[i]
            if d_op is not None:
                ops_i.append(d_op)
            for op in ops_i:
                self._register_op_maps(op, row_mesh)

        # 5. Per-block BC residual helper buffers & launch configs
        self._bc_res_kernel = compile_snes_bc_residual_kernel(
            self.comm, self.meshes[0].device_id, scalar_type
        )
        self._bc_states: list[_BCResidualState] = [
            _BCResidualState(
                m,
                self._stream,
                self._bc_res_kernel,
                g_bc=g_bc[i] if g_bc is not None else None,
            )
            for i, m in enumerate(self.meshes)
        ]

        # 6. Build PETSc MatNest of MATPYTHON VECCUDA Jacobian blocks
        self._jac_sub_ctxs: list[list[_BlockSNESJacSubContext | None]] = []
        self._jac_sub_mats: list[list[Any]] = []
        for i in range(n_blocks):
            row_ctxs: list[_BlockSNESJacSubContext | None] = []
            row_mats: list[Any] = []
            n_r = self.meshes[i].num_owned_total_dofs
            for j in range(n_blocks):
                if self.jac_action_ops[i][j] is None:
                    row_ctxs.append(None)
                    row_mats.append(None)
                    continue
                n_c = self.meshes[j].num_owned_total_dofs
                ctx = _BlockSNESJacSubContext(self, i, j)
                sub = PETSc.Mat().createPython(((n_r, None), (n_c, None)), comm=self.comm)
                sub.setPythonContext(ctx)
                sub.setVecType(PETSc.Vec.Type.CUDA)
                sub.setUp()
                row_ctxs.append(ctx)
                row_mats.append(sub)
            self._jac_sub_ctxs.append(row_ctxs)
            self._jac_sub_mats.append(row_mats)

        self._jac_mat = PETSc.Mat().createNest(self._jac_sub_mats, comm=self.comm)
        self._jac_mat.setVecType(PETSc.Vec.Type.CUDA)
        self._jac_mat.setUp()

        # 7. Build PETSc SNES wired to VECNEST residual & MatNest Jacobian
        self._r_nest = self.create_nest_vec()
        self._snes = PETSc.SNES().create(comm=self.comm)
        self._snes.setFunction(self._eval_residual, self._r_nest)
        self._snes.setJacobian(self._update_jacobian, self._jac_mat, self._jac_mat)

        self._bound_res: list[BoundOperator | None] = [None] * n_blocks
        self._bound_jac: list[list[BoundOperator | None]] = [
            [None] * n_blocks for _ in range(n_blocks)
        ]
        self._bound_diag: list[BoundOperator | None] = [None] * n_blocks
        self._res_flops = [
            operator_total_flops(op, self.meshes[i]) for i, op in enumerate(self.residual_ops)
        ]
        self._jac_flops = [
            [
                operator_total_flops(op, self.meshes[i]) if op is not None else 0
                for op in self.jac_action_ops[i]
            ]
            for i in range(n_blocks)
        ]
        self._diag_flops = [
            operator_total_flops(op, self.meshes[i]) if op is not None else 0
            for i, op in enumerate(self.jac_diag_ops)
        ]

    def _register_op_maps(self, op: MatrixFreeOperator, row_mesh: MeshGPU) -> None:
        state_slots: list[tuple[int, int]] = []
        cbufs: dict[int, Any] = {}
        cdms: dict[int, Any] = {}
        for red_idx, c_obj in enumerate(op.form_spec.coefficients):
            matched_state = False
            for k, s_obj in enumerate(self.states):
                if c_obj == s_obj:
                    state_slots.append((k, red_idx))
                    if self.meshes[k] is not row_mesh:
                        cdms[red_idx] = {
                            DofmapLayout.AOS: self.meshes[k].get_test_dofmap(DofmapLayout.AOS),
                            DofmapLayout.SOA: self.meshes[k].get_test_dofmap(DofmapLayout.SOA),
                        }
                    matched_state = True
                    break
            if matched_state:
                continue
            if c_obj in self._coeff_bufs_by_obj:
                cbufs[red_idx] = self._coeff_bufs_by_obj[c_obj]
            if c_obj in self._coeff_dms_by_obj:
                cdms[red_idx] = self._coeff_dms_by_obj[c_obj]
        oid = id(op)
        self._op_state_slots[oid] = state_slots
        self._op_coeff_bufs[oid] = cbufs
        self._op_coeff_dms[oid] = cdms

    def _invalidate_bindings(self) -> None:
        self._bound_res = [None] * self.n_blocks
        self._bound_jac = [[None] * self.n_blocks for _ in range(self.n_blocks)]
        self._bound_diag = [None] * self.n_blocks
        for row in self._jac_sub_mats:
            for sub in row:
                if sub is not None:
                    sub.stateIncrease()
        self._jac_mat.stateIncrease()

    def _get_bound_res(self, i: int) -> BoundOperator:
        b = self._bound_res[i]
        if b is None:
            op = self.residual_ops[i]
            oid = id(op)
            dyn = tuple(red_idx for _, red_idx in self._op_state_slots[oid])
            b = op.bind(
                self.meshes[i],
                coeff_buffers=self._op_coeff_bufs[oid] or None,
                coeff_dofmaps=self._op_coeff_dms[oid] or None,
                constants_buffer=self._op_const_bufs.get(oid),
                apply_bc_identity=False,
                dynamic_coeff_indices=dyn,
            )
            self._bound_res[i] = b
        return b

    def _get_bound_jac(self, i: int, j: int) -> BoundOperator:
        b = self._bound_jac[i][j]
        if b is None:
            op = self.jac_action_ops[i][j]
            assert op is not None
            oid = id(op)
            dyn = tuple(red_idx for _, red_idx in self._op_state_slots[oid])
            mesh_i = self.meshes[i]
            mesh_j = self.meshes[j]
            halo_i = self._halos[i]
            if i == j:
                b = op.bind(
                    mesh_i,
                    coeff_buffers=self._op_coeff_bufs[oid] or None,
                    coeff_dofmaps=self._op_coeff_dms[oid] or None,
                    constants_buffer=self._op_const_bufs.get(oid),
                    apply_bc_identity=(halo_i is None),
                    dynamic_coeff_indices=dyn,
                )
            else:
                j_mask: Any = mesh_j.d_bc_mask if mesh_j.d_bc_mask is not None else np.uint64(0)
                b = op.bind(
                    mesh_i,
                    coeff_buffers=self._op_coeff_bufs[oid] or None,
                    coeff_dofmaps=self._op_coeff_dms[oid] or None,
                    constants_buffer=self._op_const_bufs.get(oid),
                    trial_mesh=mesh_j,
                    trial_bc_mask=j_mask,
                    apply_bc_identity=False,
                    dynamic_coeff_indices=dyn,
                )
            self._bound_jac[i][j] = b
        return b

    def _get_bound_diag(self, i: int) -> BoundOperator:
        b = self._bound_diag[i]
        if b is None:
            op = self.jac_diag_ops[i]
            assert op is not None
            oid = id(op)
            dyn = tuple(red_idx for _, red_idx in self._op_state_slots[oid])
            b = op.bind(
                self.meshes[i],
                coeff_buffers=self._op_coeff_bufs[oid] or None,
                coeff_dofmaps=self._op_coeff_dms[oid] or None,
                constants_buffer=self._op_const_bufs.get(oid),
                apply_bc_identity=(self._halos[i] is None),
                dynamic_coeff_indices=dyn,
            )
            self._bound_diag[i] = b
        return b

    @property
    def snes(self) -> Any:
        return self._snes

    @property
    def jac_mat(self) -> Any:
        return self._jac_mat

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
        row_iss, _ = self._jac_mat.getNestISs()
        return tuple(row_iss)

    def set_update(self, callback: Callable[[Any, int], None] | None) -> None:
        """Register a PETSc ``SNESSetUpdate`` callback invoked before each Newton iteration."""
        self._snes.setUpdate(callback)

    def update_g_bc(
        self,
        block_idx: int,
        g_bc: npt.NDArray[Any],
        *,
        sync: bool = True,
    ) -> None:
        """Update Dirichlet BC values for block ``block_idx`` in-place on GPU."""
        self._bc_states[block_idx].update_g_bc(g_bc, sync=sync)

    def refresh_bcs(self) -> None:
        """Rebuild cached BC kernel configs and bindings after ``MeshGPU.set_bcs()``."""
        for bc_state in self._bc_states:
            bc_state.refresh()
        self._invalidate_bindings()

    def apply_bc_to_vec(self, u_nest: Any) -> None:
        """Enforce ``u_i[bc_i] = g_i[bc_i]`` in-place across all ``VECNEST`` blocks."""
        sub_vecs = u_nest.getNestSubVecs()
        for i, bc_state in enumerate(self._bc_states):
            bc_state.apply_to_vec(sub_vecs[i], owned_only=(self._halos[i] is not None))

    def get_coefficient_buffer(self, coeff: ufl.Coefficient) -> Any:
        """Return the persistent GPU ``Buffer`` backing auxiliary coefficient ``coeff``."""
        if coeff not in self._coeff_bufs_by_obj:
            raise KeyError(f"Coefficient {coeff!r} was not registered in `coeff_arrays` at init.")
        return self._coeff_bufs_by_obj[coeff]

    def mark_coefficients_dirty(self) -> None:
        """Bump PETSc ``stateIncrease()`` on every Jacobian sub-mat and top-level ``MatNest``."""
        for row in self._jac_sub_mats:
            for sub in row:
                if sub is not None:
                    sub.stateIncrease()
        self._jac_mat.stateIncrease()

    def update_coefficient(
        self,
        coeff: ufl.Coefficient,
        value: Any,
        *,
        sync: bool = True,
    ) -> None:
        """Update an auxiliary coefficient buffer from host array, ``Buffer``, or ``VECCUDA``."""
        if coeff not in self._coeff_bufs_by_obj:
            raise KeyError(f"Coefficient {coeff!r} was not registered in `coeff_arrays` at init.")
        buf = self._coeff_bufs_by_obj[coeff]
        copy_value_to_device_buffer(
            buf,
            value,
            dtype=self.meshes[0].dtype,
            stream=self._stream,
            label=f"Coefficient {coeff!r}",
        )
        if sync:
            self._stream.sync()
        self.mark_coefficients_dirty()

    def update_coefficients(
        self,
        values: Mapping[ufl.Coefficient, Any],
        *,
        sync: bool = True,
    ) -> None:
        """Batch-update auxiliary coefficient buffers from host or GPU values."""
        for coeff, value in values.items():
            if coeff not in self._coeff_bufs_by_obj:
                raise KeyError(
                    f"Coefficient {coeff!r} was not registered in `coeff_arrays` at init."
                )
            buf = self._coeff_bufs_by_obj[coeff]
            copy_value_to_device_buffer(
                buf,
                value,
                dtype=self.meshes[0].dtype,
                stream=self._stream,
                label=f"Coefficient {coeff!r}",
            )
        if sync:
            self._stream.sync()
        self.mark_coefficients_dirty()

    def update_constants(
        self,
        constants: Mapping[ufl.Constant, Any],
        *,
        sync: bool = True,
    ) -> None:
        """Update UFL constants in-place across all residual/Jacobian/diagonal blocks."""
        if self._const_table is None:
            raise RuntimeError("No `constants` table was allocated at init.")
        self._const_table.update_many(constants, sync=sync)
        self.mark_coefficients_dirty()

    def _eval_residual(self, snes: Any, u_nest: Any, f_nest: Any) -> None:
        PETSc = _import_petsc()
        u_subs = u_nest.getNestSubVecs()
        f_subs = f_nest.getNestSubVecs()
        for v in u_subs:
            validate_cuda_vec(v)
        for v in f_subs:
            validate_cuda_vec(v)

        # Forward-scatter all state blocks once when distributed
        state_vecs: list[Any] = []
        for k in range(self.n_blocks):
            halo_k = self._halos[k]
            state_vecs.append(
                halo_k.global_to_local(u_subs[k]) if halo_k is not None else u_subs[k]
            )

        state_handles = [v.getCUDAHandle("r") for v in state_vecs]
        try:
            state_ptrs = [int(h) for h in state_handles]
            for i in range(self.n_blocks):
                bound = self._get_bound_res(i)
                oid = id(self.residual_ops[i])
                cptrs = {red_idx: state_ptrs[k] for k, red_idx in self._op_state_slots[oid]} or None
                halo_i = self._halos[i]
                if halo_i is not None:
                    y_loc = halo_i.y_local
                    hy = y_loc.getCUDAHandle("w")
                    try:
                        bound.launch(
                            self._stream, y_ptr=int(hy), coeff_ptrs=cptrs, zero_output=True
                        )
                    finally:
                        y_loc.restoreCUDAHandle(hy, "w")
                    halo_i.local_to_global_add(y_loc, f_subs[i], zero_output=True)
                    self._bc_states[i].apply_residual(u_subs[i], f_subs[i])
                else:
                    hf = f_subs[i].getCUDAHandle("w")
                    try:
                        f_ptr = int(hf)
                        bound.launch(self._stream, y_ptr=f_ptr, coeff_ptrs=cptrs, zero_output=True)
                        self._bc_states[i].apply_residual_ptrs(state_ptrs[i], f_ptr)
                    finally:
                        f_subs[i].restoreCUDAHandle(hf, "w")
                PETSc.Log.logFlops(self._res_flops[i])
        finally:
            for v, h in zip(state_vecs, state_handles, strict=True):
                v.restoreCUDAHandle(h, "r")

    def _update_jacobian(self, snes: Any, u_nest: Any, J: Any, P: Any) -> None:
        u_subs = u_nest.getNestSubVecs()
        for k in range(self.n_blocks):
            halo_k = self._halos[k]
            if halo_k is not None:
                halo_k.global_to_local(u_subs[k], self._u_jac_vecs[k])
            else:
                u_subs[k].copy(self._u_jac_vecs[k])
        for row in self._jac_sub_mats:
            for sub in row:
                if sub is not None:
                    sub.stateIncrease()
        self._jac_mat.stateIncrease()

    def _jac_block_mult(self, i: int, j: int, dx_vec: Any, y_vec: Any) -> None:
        PETSc = _import_petsc()
        validate_cuda_vec(dx_vec)
        validate_cuda_vec(y_vec)
        op = self.jac_action_ops[i][j]
        assert op is not None
        bound = self._get_bound_jac(i, j)
        oid = id(op)
        halo_i = self._halos[i]
        halo_j = self._halos[j]

        state_handles = [v.getCUDAHandle("r") for v in self._u_jac_vecs]
        try:
            state_ptrs = [int(h) for h in state_handles]
            cptrs = {red_idx: state_ptrs[k] for k, red_idx in self._op_state_slots[oid]} or None
            if halo_i is not None and halo_j is not None:
                dx_loc = halo_j.global_to_local(dx_vec)
                y_loc = halo_i.y_local
                hdx = dx_loc.getCUDAHandle("r")
                hy = y_loc.getCUDAHandle("w")
                try:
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
                halo_i.local_to_global_add(y_loc, y_vec, zero_output=True)
                if i == j:
                    apply_owned_bc_identity(
                        self.meshes[i], op, dx_vec, y_vec, self._stream, add=False
                    )
            else:
                hdx = dx_vec.getCUDAHandle("r")
                hy = y_vec.getCUDAHandle("w")
                try:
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
        finally:
            for v, h in zip(self._u_jac_vecs, state_handles, strict=True):
                v.restoreCUDAHandle(h, "r")
        PETSc.Log.logFlops(self._jac_flops[i][j])

    def _jac_block_diagonal(self, i: int, d_vec: Any) -> None:
        PETSc = _import_petsc()
        validate_cuda_vec(d_vec)
        op = self.jac_diag_ops[i]
        assert op is not None
        bound = self._get_bound_diag(i)
        oid = id(op)
        halo_i = self._halos[i]

        state_handles = [v.getCUDAHandle("r") for v in self._u_jac_vecs]
        try:
            state_ptrs = [int(h) for h in state_handles]
            cptrs = {red_idx: state_ptrs[k] for k, red_idx in self._op_state_slots[oid]} or None
            if halo_i is not None:
                y_loc = halo_i.y_local
                hd = y_loc.getCUDAHandle("w")
                try:
                    bound.launch(self._stream, y_ptr=int(hd), coeff_ptrs=cptrs, zero_output=True)
                finally:
                    y_loc.restoreCUDAHandle(hd, "w")
                halo_i.local_to_global_add(y_loc, d_vec, zero_output=True)
                apply_owned_bc_diagonal(self.meshes[i], op, d_vec, self._stream)
            else:
                hd = d_vec.getCUDAHandle("w")
                try:
                    bound.launch(self._stream, y_ptr=int(hd), coeff_ptrs=cptrs, zero_output=True)
                finally:
                    d_vec.restoreCUDAHandle(hd, "w")
        finally:
            for v, h in zip(self._u_jac_vecs, state_handles, strict=True):
                v.restoreCUDAHandle(h, "r")
        PETSc.Log.logFlops(self._diag_flops[i])

    def evaluate_residual(self, u_nest: Any, f_nest: Any) -> None:
        """Directly evaluate ``F(u)`` on GPU (convenience helper for Taylor verification)."""
        self._eval_residual(self._snes, u_nest, f_nest)

    def evaluate_jacobian_action(self, u_nest: Any, dx_nest: Any, y_nest: Any) -> None:
        """Directly evaluate ``J(u) * dx`` on GPU (convenience helper for Taylor verification)."""
        self._update_jacobian(self._snes, u_nest, self._jac_mat, self._jac_mat)
        self._jac_mat.mult(dx_nest, y_nest)

    def kernel_stats(self) -> dict[str, KernelStats]:
        """Return compiled ``KernelStats`` across all residual, Jacobian, and diagonal blocks."""
        stats: dict[str, KernelStats] = {}
        for i, r_op in enumerate(self.residual_ops):
            stats.update(collect_operator_kernel_stats(f"residual_{i}", r_op))
        for i, row in enumerate(self.jac_action_ops):
            for j, j_op in enumerate(row):
                if j_op is not None:
                    stats.update(collect_operator_kernel_stats(f"jac_{i}_{j}", j_op))
        for i, d_op in enumerate(self.jac_diag_ops):
            if d_op is not None:
                stats.update(collect_operator_kernel_stats(f"diag_{i}", d_op))
        return stats

    def close(self) -> None:
        """Idempotently destroy PETSc SNES/MatNest/Vecs and release owned GPU buffers/meshes."""
        if self._closed:
            return
        self._closed = True
        self._snes.destroy()
        self._jac_mat.destroy()
        for row in self._jac_sub_mats:
            for sub in row:
                if sub is not None:
                    sub.destroy()
        self._r_nest.destroy()
        for v in self._u_jac_vecs:
            v.destroy()
        for h in self._halos:
            if h is not None:
                h.close()
        if self._const_table is not None:
            self._const_table.close()
            self._const_table = None
        for bc_state in self._bc_states:
            bc_state.close()
        for buf in self._owned_buffers:
            buf.close()
        self._owned_buffers.clear()
        for m in self._owned_meshes:
            m.close()
        self._owned_meshes.clear()

    def __enter__(self) -> BlockSNESProblem:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
