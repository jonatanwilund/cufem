"""GPU-resident matrix-free PETSc TS wrapper with exact UFL IFunction/IJacobian."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import ufl

from cufem.cufc.frontend.ufl_analysis import prepare_action_form
from cufem.cufc.jit.introspection import _import_cuda_core
from cufem.cufc.jit.nvrtc_backend import CompileOptions, compile_cuda_kernel, to_device
from cufem.cufc.optimize.strategy import DofmapLayout
from cufem.petsc._constants import _const_flat_size, _ConstantTable
from cufem.petsc._halo import HaloExchange
from cufem.petsc.block_jacobi import BlockJacobiPC
from cufem.petsc.matshell import _operator_total_flops
from cufem.petsc.snes import _SNES_BC_RESIDUAL_KERNEL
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
from cufem.profiling.autotune import TuneResult, autotune_form
from cufem.runtime.mesh_gpu import MeshGPU
from cufem.runtime.operator import BoundOperator, MatrixFreeOperator, compile_form

_TS_PREFIX_COUNTER = itertools.count(1)


def _cuda_buf_from_ptr(ptr: int, vec: Any) -> Any:
    cc = _import_cuda_core()
    itemsize = 4 if petsc_scalar_type() == "float32" else 8
    return cc.Buffer.from_handle(ptr, int(vec.getLocalSize()) * itemsize)


class _TSJacContext:
    def __init__(self, owner: TSProblem) -> None:
        self._owner = owner

    def mult(self, mat: Any, dx: Any, y: Any) -> None:
        self._owner._jac_mult(dx, y)

    def getDiagonal(self, mat: Any, d: Any) -> None:  # noqa: N802
        self._owner._jac_diagonal(d)

    def scale(self, mat: Any, alpha: float) -> None:
        self._owner._jac_scale_by(float(alpha))


class _TSPCtx:
    def __init__(self, owner: TSProblem) -> None:
        self._owner = owner

    def mult(self, mat: Any, dx: Any, y: Any) -> None:
        self._owner._p_mult(dx, y)

    def getDiagonal(self, mat: Any, d: Any) -> None:  # noqa: N802
        self._owner._p_diagonal(d)


class TSProblem:
    """GPU-resident matrix-free time-dependent FEM/DAE solver using PETSc ``TS``.

    Solves implicit or IMEX systems in PETSc's standard DAE form:

        F(t, u, u_dot; v) = G(t, u; v)

    Given ``ifunction_form`` (:math:`F(t, u, \\dot{u}; v)`), ``state`` (:math:`u`),
    ``state_dot`` (:math:`\\dot{u}`), and an optional ``rhs_form`` (:math:`G(t, u; v)`),
    compiles:
      1. ``ifunction_op``: ``F(t, u, u_dot; v)`` (``mode="residual"``)
      2. ``ijac_action_op``: exact shifted Jacobian action
         ``(dF/du + shift * dF/du_dot) * dx`` (``mode="action"``)
      3. ``ijac_diag_op``: exact shifted Jacobian diagonal for ``PCJACOBI`` / Chebyshev
      4. Optional ``rhs_op``: ``G(t, u; v)`` (``mode="residual"``) for IMEX splitting
         (note PETSc ``TS`` convention: when ``IFunction`` contains a non-identity FEM mass
         matrix ``M * u_dot``, place all weak terms in ``ifunction_form`` for fully implicit
         methods such as ``bdf``/``cn``/``arkimex``/``rosw``; use ``rhs_form`` only when
         ``G`` is consistent with ``M = I`` / lumped mass).
      5. Lazy ``BlockJacobiPC`` (via ``attach_block_jacobi(pc)``) for coupled vector PDEs

    Supports all PETSc ``TS`` schemes (``bdf``, ``beuler``, ``cn``, ``theta``, ``arkimex``,
    ``dirk``, ``rosw``, etc.) with zero host-device field transfers on the solve hot path.
    """

    def __init__(
        self,
        ifunction_form: ufl.Form,
        state: ufl.Coefficient,
        state_dot: ufl.Coefficient,
        mesh: MeshGPU,
        *,
        rhs_form: ufl.Form | None = None,
        P_form: ufl.Form | None = None,
        shift_constant: ufl.Constant | None = None,
        time_constant: ufl.Constant | None = None,
        comm: Any | None = None,
        g_bc: npt.NDArray[Any] | None = None,
        g_bc_fn: Callable[[float], npt.NDArray[Any]] | None = None,
        bc_updater: Callable[[float, Any, Any], None] | None = None,
        coeff_arrays: Mapping[Any, npt.NDArray[Any]] | None = None,
        coeff_dofmaps: Mapping[Any, npt.NDArray[Any]] | None = None,
        constants: Mapping[ufl.Constant, Any] | Sequence[float] | npt.NDArray[Any] | None = None,
        ts_type: str = "bdf",
        bdf_order: int = 2,
        adapt_type: str = "none",
        options_prefix: str | None = None,
        max_regs_32bit: int = 64,
        compile_options: CompileOptions | None = None,
        warn_on_spills: bool = True,
        autotune: bool = False,
        cache_jacobian_data: bool = False,
    ) -> None:
        PETSc = _import_petsc()
        scalar_type = petsc_scalar_type()
        if mesh.scalar_type != scalar_type:
            raise ValueError(
                f"MeshGPU scalar_type={mesh.scalar_type!r} does not match "
                f"PETSc ScalarType={scalar_type!r}."
            )

        self.ifunction_form = ifunction_form
        self.rhs_form = rhs_form
        self.p_form = P_form
        self.state = state
        self.state_dot = state_dot
        self.time_constant = time_constant
        self._last_shift = 1.0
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
            and not autotune
            and is_cell_everywhere_form(ifunction_form)
        )

        # Construct symbolic shifted IJacobian: dF/du + shift * dF/du_dot
        domains = ifunction_form.ufl_domains()
        if not domains:
            raise ValueError("ifunction_form has no UFL domain.")
        self._shift_const = (
            shift_constant if shift_constant is not None else ufl.Constant(domains[0])
        )
        V_state = state.ufl_function_space()
        d_u = ufl.TrialFunction(V_state)
        ijac_form = ufl.derivative(ifunction_form, state, d_u) + self._shift_const * ufl.derivative(
            ifunction_form, state_dot, d_u
        )
        self._ijac_form = ijac_form
        dx_coeff = ufl.Coefficient(V_state)
        ijac_action_form = ufl.action(ijac_form, dx_coeff)

        # Initialize constant table & user auxiliary coefficient buffers/dofmaps before
        # compilation so optional GPU auto-tuning benchmarks with live mesh dofmaps & data.
        self._owned_buffers: list[Any] = []
        self._const_table = _ConstantTable(mesh, self._stream)
        self._ifunc_orig_consts = tuple(ifunction_form.constants())
        if time_constant is not None:
            self._const_table.set_initial(time_constant, 0.0)
        self._const_table.set_initial(self._shift_const, 1.0)
        if constants is not None:
            if isinstance(constants, Mapping):
                for c_obj, val in constants.items():
                    self._const_table.set_initial(c_obj, val)
            else:
                seq = np.asarray(constants, dtype=np.float64).ravel()
                expected_total = sum(_const_flat_size(c) for c in self._ifunc_orig_consts)
                if seq.size != expected_total:
                    raise ValueError(
                        f"Positional `constants` length {seq.size} does not match "
                        f"flattened ifunction_form.constants() length {expected_total}. "
                        "Pass a dict[ufl.Constant, value] when rhs_form introduces extra constants."
                    )
                off = 0
                for c_obj in self._ifunc_orig_consts:
                    sz = _const_flat_size(c_obj)
                    self._const_table.set_initial(c_obj, seq[off : off + sz])
                    off += sz

        self._block_jacobi_pc: BlockJacobiPC | None = None
        self._bdiag_u_idx: int | None = None
        self._bdiag_udot_idx: int | None = None
        self._jac_scale: float = 1.0
        self._orig_ifunc_coeffs: tuple[ufl.Coefficient, ...] = tuple(ifunction_form.coefficients())
        self._coeff_bufs_by_obj: dict[ufl.Coefficient, Any] = {}
        self._coeff_dms_by_obj: dict[ufl.Coefficient, dict[DofmapLayout, Any]] = {}
        self._ifunc_coeff_bufs: dict[int, Any] = {}
        self._ijac_coeff_bufs: dict[int, Any] = {}
        self._idiag_coeff_bufs: dict[int, Any] = {}
        self._rhs_coeff_bufs: dict[int, Any] = {}
        self._ifunc_coeff_dms: dict[int, Any] = {}
        self._ijac_coeff_dms: dict[int, Any] = {}
        self._idiag_coeff_dms: dict[int, Any] = {}
        self._rhs_coeff_dms: dict[int, Any] = {}

        if coeff_arrays:
            for key, arr in coeff_arrays.items():
                coeff_obj = self._resolve_coeff_key(key)
                buf = to_device(
                    np.asarray(arr, dtype=mesh.dtype), device=mesh.device, stream=self._stream
                )
                self._owned_buffers.append(buf)
                self._coeff_bufs_by_obj[coeff_obj] = buf

        if coeff_dofmaps:
            for key, dm_arr in coeff_dofmaps.items():
                coeff_obj = self._resolve_coeff_key(key)
                dm_aos = np.ascontiguousarray(dm_arr, dtype=np.int32)
                dm_soa = np.ascontiguousarray(dm_aos.T)
                b_aos = to_device(dm_aos, device=mesh.device, stream=self._stream)
                b_soa = to_device(dm_soa, device=mesh.device, stream=self._stream)
                self._owned_buffers.extend((b_aos, b_soa))
                self._coeff_dms_by_obj[coeff_obj] = {
                    DofmapLayout.AOS: b_aos,
                    DofmapLayout.SOA: b_soa,
                }

        self.autotune_results: dict[str, TuneResult] = {}
        tune_cache_dir = compile_options.cache_dir if compile_options is not None else None
        tune_use_cache = compile_options.use_cache if compile_options is not None else True

        def _const_vals_for(form: ufl.Form) -> list[float] | None:
            fconsts = form.constants()
            if not fconsts:
                return None
            flat: list[float] = []
            for c in fconsts:
                arr = self._const_table._values.get(c)
                if arr is None:
                    flat.extend([1.0] * _const_flat_size(c))
                else:
                    flat.extend(float(x) for x in arr)
            return flat

        # 1. Compile (or auto-tune) IFunction F(t, u, u_dot; v)
        if autotune:
            res_if = autotune_form(
                ifunction_form,
                mesh,
                mode="residual",
                scalar_type=scalar_type,
                use_cache=tune_use_cache,
                benchmark_on_cache_hit=False,
                cache_dir=tune_cache_dir,
                coeff_buffers=self._coeff_bufs_by_obj,
                coeff_dofmaps=self._coeff_dms_by_obj,
                constants=_const_vals_for(ifunction_form),
                comm=self.comm,
            )
            self.autotune_results["ifunction"] = res_if
            self.ifunction_op: MatrixFreeOperator = res_if.best_operator
        else:
            self.ifunction_op = mpi_compile_guard(
                self.comm,
                lambda: compile_form(
                    ifunction_form,
                    mode="residual",
                    scalar_type=scalar_type,
                    device_id=mesh.device_id,
                    max_regs_32bit=max_regs_32bit,
                    compile_options=compile_options,
                    warn_on_spills=warn_on_spills,
                    use_active_cells=self._use_overlap,
                ),
            )

        # 2. Compile (or auto-tune) exact shifted IJacobian action
        if autotune and not cache_jacobian_data:
            res_ij = autotune_form(
                ijac_action_form,
                mesh,
                mode="action",
                action_coefficient=dx_coeff,
                scalar_type=scalar_type,
                use_cache=tune_use_cache,
                benchmark_on_cache_hit=False,
                cache_dir=tune_cache_dir,
                coeff_buffers=self._coeff_bufs_by_obj,
                coeff_dofmaps=self._coeff_dms_by_obj,
                constants=_const_vals_for(ijac_action_form),
                comm=self.comm,
            )
            self.autotune_results["ijac_action"] = res_ij
            self.ijac_action_op: MatrixFreeOperator = res_ij.best_operator
        else:
            self.ijac_action_op = mpi_compile_guard(
                self.comm,
                lambda: compile_form(
                    ijac_action_form,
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

        # 3. Compile exact shifted IJacobian diagonal
        self.ijac_diag_op: MatrixFreeOperator = mpi_compile_guard(
            self.comm,
            lambda: compile_form(
                ijac_form,
                mode="diagonal",
                scalar_type=scalar_type,
                device_id=mesh.device_id,
                max_regs_32bit=max_regs_32bit,
                compile_options=compile_options,
                warn_on_spills=warn_on_spills,
            ),
        )

        # 4. Optional explicit RHSFunction G(t, u; v) for IMEX splitting
        self.rhs_op: MatrixFreeOperator | None = (
            mpi_compile_guard(
                self.comm,
                lambda: compile_form(
                    rhs_form,
                    mode="residual",
                    scalar_type=scalar_type,
                    device_id=mesh.device_id,
                    max_regs_32bit=max_regs_32bit,
                    compile_options=compile_options,
                    warn_on_spills=warn_on_spills,
                ),
            )
            if rhs_form is not None
            else None
        )

        # 5. Optional separate preconditioner form P_form
        self.ijac_p_action_op: MatrixFreeOperator | None = None
        self.ijac_p_diag_op: MatrixFreeOperator | None = None
        self._p_u_idx: int | None = None
        self._p_udot_idx: int | None = None
        self._p_diag_u_idx: int | None = None
        self._p_diag_udot_idx: int | None = None
        self._p_const_buf: Any | None = None
        self._p_diag_const_buf: Any | None = None
        self._p_coeff_bufs: dict[int, Any] = {}
        self._p_coeff_dms: dict[int, Any] = {}
        self._p_diag_coeff_bufs: dict[int, Any] = {}
        self._p_diag_coeff_dms: dict[int, Any] = {}
        if P_form is not None:
            p_act_form, p_dx = prepare_action_form(P_form)
            self.ijac_p_action_op = mpi_compile_guard(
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
            self.ijac_p_diag_op = mpi_compile_guard(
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
            self._p_u_idx = self._find_coeff_index(self.ijac_p_action_op, state)
            self._p_udot_idx = self._find_coeff_index(self.ijac_p_action_op, state_dot)
            self._p_diag_u_idx = self._find_coeff_index(self.ijac_p_diag_op, state)
            self._p_diag_udot_idx = self._find_coeff_index(self.ijac_p_diag_op, state_dot)

        # Locate state and state_dot coefficient indices in each compiled operator
        self._ifunc_u_idx = self._find_coeff_index(self.ifunction_op, state)
        self._ifunc_udot_idx = self._find_coeff_index(self.ifunction_op, state_dot)
        self._ijac_u_idx = self._find_coeff_index(self.ijac_action_op, state)
        self._ijac_udot_idx = self._find_coeff_index(self.ijac_action_op, state_dot)
        self._idiag_u_idx = self._find_coeff_index(self.ijac_diag_op, state)
        self._idiag_udot_idx = self._find_coeff_index(self.ijac_diag_op, state_dot)
        self._rhs_u_idx = (
            self._find_coeff_index(self.rhs_op, state) if self.rhs_op is not None else None
        )

        self._ifunc_const_buf = self._const_table.register_operator(self.ifunction_op)
        self._ijac_const_buf = self._const_table.register_operator(self.ijac_action_op)
        self._idiag_const_buf = self._const_table.register_operator(self.ijac_diag_op)
        self._rhs_const_buf = (
            self._const_table.register_operator(self.rhs_op) if self.rhs_op is not None else None
        )

        if self._coeff_bufs_by_obj:
            self._sync_coeff_buf_maps()
        if self._coeff_dms_by_obj:
            self._sync_coeff_dm_maps()

        # Persistent GPU state snapshots for Jacobian evaluation
        n_owned = mesh.num_owned_total_dofs
        self._u_jac_vec = (
            self._halo.create_local_vec()
            if self._halo is not None
            else create_cuda_vec(mesh.total_dofs, comm=self.comm, block_size=mesh.block_size)
        )
        self._u_jac_vec.set(0.0)
        self._udot_jac_vec = (
            self._halo.create_local_vec()
            if self._halo is not None
            else create_cuda_vec(mesh.total_dofs, comm=self.comm, block_size=mesh.block_size)
        )
        self._udot_jac_vec.set(0.0)
        self._udot_eval_local: Any | None = (
            self._halo.create_local_vec() if self._halo is not None else None
        )

        self._d_g_bc: Any | None = None
        self._d_g_bc_compact: Any | None = None
        self._bc_res_g: Any = np.uint64(0)
        self._g_bc_fn = g_bc_fn
        self._bc_updater = bc_updater
        self._last_bc_t: float | None = None
        if g_bc_fn is not None and bc_updater is not None:
            raise ValueError("Provide either `g_bc_fn` or `bc_updater`, not both.")
        if g_bc is not None:
            self.update_g_bc(g_bc, sync=False)
        elif g_bc_fn is not None or bc_updater is not None:
            self._ensure_owned_g_bc()
        elif mesh.d_bc_values is not None:
            self._bc_res_g = mesh.d_bc_values

        # BC residual helper kernel (f[bc] = u[bc] - g[bc])
        ctype = "float" if scalar_type == "float32" else "double"
        self._bc_res_kernel = compile_cuda_kernel(
            _SNES_BC_RESIDUAL_KERNEL.format(ctype=ctype),
            "cufc_apply_snes_bc_residual",
            device_id=mesh.device_id,
            block_size=256,
            warn_on_spills=False,
        )
        n_bc = mesh.num_owned_bc_dofs
        self._bc_res_cfg = (
            self._bc_res_kernel.get_launch_config((n_bc + 255) // 256, 256)
            if mesh.d_bc_mask is not None and mesh.d_owned_bc_indices is not None and n_bc > 0
            else None
        )
        self._bc_res_n = np.int32(n_bc)

        # Build PETSc shifted IJacobian MATPYTHON (VECCUDA)
        self._jac_ctx = _TSJacContext(self)
        self._ijac_mat = PETSc.Mat().createPython(
            ((n_owned, None), (n_owned, None)), comm=self.comm
        )
        self._ijac_mat.setPythonContext(self._jac_ctx)
        self._ijac_mat.setVecType(PETSc.Vec.Type.CUDA)
        self._ijac_mat.setUp()

        self._p_ctx: _TSPCtx | None = None
        self._p_mat: Any | None = None
        if self.ijac_p_action_op is not None and self.ijac_p_diag_op is not None:
            self._p_const_buf = self._const_table.register_operator(self.ijac_p_action_op)
            self._p_diag_const_buf = self._const_table.register_operator(self.ijac_p_diag_op)
            self._p_ctx = _TSPCtx(self)
            self._p_mat = PETSc.Mat().createPython(
                ((n_owned, None), (n_owned, None)), comm=self.comm
            )
            self._p_mat.setPythonContext(self._p_ctx)
            self._p_mat.setVecType(PETSc.Vec.Type.CUDA)
            self._p_mat.setUp()
            self._sync_p_coeff_maps()

        # Build PETSc TS wired to GPU IFunction / IJacobian (and optional RHSFunction)
        self._f_vec = (
            self._halo.create_global_vec()
            if self._halo is not None
            else create_cuda_vec(n_owned, comm=self.comm, block_size=mesh.block_size)
        )
        self._g_vec = (
            (
                self._halo.create_global_vec()
                if self._halo is not None
                else create_cuda_vec(n_owned, comm=self.comm, block_size=mesh.block_size)
            )
            if self.rhs_op is not None
            else None
        )
        self._ts = PETSc.TS().create(comm=self.comm)
        self._ts.setIFunction(self._eval_ifunction, self._f_vec)
        p_target = self._p_mat if self._p_mat is not None else self._ijac_mat
        self._ts.setIJacobian(self._update_ijacobian, self._ijac_mat, p_target)
        if self.rhs_op is not None:
            self._ts.setRHSFunction(self._eval_rhs, self._g_vec)
        self._ts.setType(ts_type)
        if ts_type.lower() == "arkimex" and self.rhs_op is None:
            self._ts.setARKIMEXFullyImplicit(True)
        self._ts.setExactFinalTime(PETSc.TS.ExactFinalTime.MATCHSTEP)

        # Isolated per-instance PETSc options prefix for BDF order & TSAdapt type
        self._owns_prefix = options_prefix is None
        self._options_prefix = (
            options_prefix
            if options_prefix is not None
            else f"cufc_ts_{next(_TS_PREFIX_COUNTER)}_"
        )
        self._ts.setOptionsPrefix(self._options_prefix)
        self._set_option_keys: list[str] = []
        opts = PETSc.Options(self._options_prefix)
        if ts_type.lower() == "bdf":
            opts["ts_bdf_order"] = int(bdf_order)
            self._set_option_keys.append(f"{self._options_prefix}ts_bdf_order")
        opts["ts_adapt_type"] = str(adapt_type)
        self._set_option_keys.append(f"{self._options_prefix}ts_adapt_type")
        opts["pc_jacobi_fixdiagonal"] = "false"
        self._set_option_keys.append(f"{self._options_prefix}pc_jacobi_fixdiagonal")
        self._ts.setFromOptions()

        # Lazy zero-allocation BoundOperators & analytical FLOP counts
        self._bound_ifunc: BoundOperator | None = None
        self._bound_ifunc_int: BoundOperator | None = None
        self._bound_ifunc_bnd: BoundOperator | None = None
        self._bound_ijac: BoundOperator | None = None
        self._bound_ijac_int: BoundOperator | None = None
        self._bound_ijac_bnd: BoundOperator | None = None
        self._bound_idiag: BoundOperator | None = None
        self._bound_rhs: BoundOperator | None = None
        self._ifunc_flops = _operator_total_flops(self.ifunction_op, mesh)
        self._ijac_flops = _operator_total_flops(self.ijac_action_op, mesh)
        self._idiag_flops = _operator_total_flops(self.ijac_diag_op, mesh)
        self._rhs_flops = (
            _operator_total_flops(self.rhs_op, mesh) if self.rhs_op is not None else 0
        )

        self._cc = _import_cuda_core()
        self._destroyed = False

    def _resolve_coeff_key(self, key: int | ufl.Coefficient) -> ufl.Coefficient:
        if isinstance(key, int):
            return self._orig_ifunc_coeffs[key]
        return key

    def _sync_coeff_buf_maps(self) -> None:
        self._sync_p_coeff_maps()
        pairs: list[tuple[MatrixFreeOperator | None, dict[int, Any]]] = [
            (self.ifunction_op, self._ifunc_coeff_bufs),
            (self.ijac_action_op, self._ijac_coeff_bufs),
            (self.ijac_diag_op, self._idiag_coeff_bufs),
            (self.rhs_op, self._rhs_coeff_bufs),
        ]
        for op, target in pairs:
            if op is None:
                continue
            target.clear()
            for idx, c_obj in enumerate(op.form_spec.coefficients):
                if c_obj in self._coeff_bufs_by_obj:
                    target[idx] = self._coeff_bufs_by_obj[c_obj]
        if self._block_jacobi_pc is not None:
            self._block_jacobi_pc._coeff_bufs.clear()
            for idx, c_obj in enumerate(self._block_jacobi_pc.block_diag_op.form_spec.coefficients):
                if c_obj in self._coeff_bufs_by_obj:
                    self._block_jacobi_pc._coeff_bufs[idx] = self._coeff_bufs_by_obj[c_obj]

    def _sync_coeff_dm_maps(self) -> None:
        self._sync_p_coeff_maps()
        pairs: list[tuple[MatrixFreeOperator | None, dict[int, Any]]] = [
            (self.ifunction_op, self._ifunc_coeff_dms),
            (self.ijac_action_op, self._ijac_coeff_dms),
            (self.ijac_diag_op, self._idiag_coeff_dms),
            (self.rhs_op, self._rhs_coeff_dms),
        ]
        for op, target in pairs:
            if op is None:
                continue
            target.clear()
            for idx, c_obj in enumerate(op.form_spec.coefficients):
                if c_obj in self._coeff_dms_by_obj:
                    target[idx] = self._coeff_dms_by_obj[c_obj]
        if self._block_jacobi_pc is not None:
            self._block_jacobi_pc._coeff_dms.clear()
            for idx, c_obj in enumerate(self._block_jacobi_pc.block_diag_op.form_spec.coefficients):
                if c_obj in self._coeff_dms_by_obj:
                    self._block_jacobi_pc._coeff_dms[idx] = self._coeff_dms_by_obj[c_obj]

    @staticmethod
    def _find_coeff_index(op: MatrixFreeOperator, coeff: ufl.Coefficient) -> int | None:
        for idx, c in enumerate(op.form_spec.coefficients):
            if c == coeff:
                return idx
        return None

    @property
    def ts(self) -> Any:
        return self._ts

    @property
    def snes(self) -> Any:
        return self._ts.getSNES()

    @property
    def ksp(self) -> Any:
        return self._ts.getSNES().getKSP()

    @property
    def jac_mat(self) -> Any:
        return self._ijac_mat

    @property
    def p_mat(self) -> Any:
        """Return the preconditioner ``PETSc.Mat`` (defaults to ``self.jac_mat``)."""
        return self._p_mat if self._p_mat is not None else self._ijac_mat

    @property
    def shift(self) -> float:
        """Return the latest PETSc ``TS`` shift ``a`` in ``dF/du + a * dF/du_dot``."""
        return self._last_shift

    @property
    def shift_constant(self) -> ufl.Constant:
        """Return the UFL ``Constant`` bound to PETSc's ``TS`` shift."""
        return self._shift_const

    def _sync_p_coeff_maps(self) -> None:
        if self.ijac_p_action_op is not None:
            self._p_coeff_bufs = {
                idx: self._coeff_bufs_by_obj[c_obj]
                for idx, c_obj in enumerate(self.ijac_p_action_op.form_spec.coefficients)
                if c_obj in self._coeff_bufs_by_obj
            }
            self._p_coeff_dms = {
                idx: self._coeff_dms_by_obj[c_obj]
                for idx, c_obj in enumerate(self.ijac_p_action_op.form_spec.coefficients)
                if c_obj in self._coeff_dms_by_obj
            }
        if self.ijac_p_diag_op is not None:
            self._p_diag_coeff_bufs = {
                idx: self._coeff_bufs_by_obj[c_obj]
                for idx, c_obj in enumerate(self.ijac_p_diag_op.form_spec.coefficients)
                if c_obj in self._coeff_bufs_by_obj
            }
            self._p_diag_coeff_dms = {
                idx: self._coeff_dms_by_obj[c_obj]
                for idx, c_obj in enumerate(self.ijac_p_diag_op.form_spec.coefficients)
                if c_obj in self._coeff_dms_by_obj
            }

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

    def apply_bc_to_vec(self, u_vec: Any, *, t: float | None = None) -> None:
        """Enforce ``u[bc] = g[bc]`` in-place on a PETSc ``VECCUDA`` vector."""
        if self.mesh.d_bc_mask is None:
            return
        if t is not None:
            self._refresh_time_bc(float(t))
        vals = self._d_g_bc if self._d_g_bc is not None else self.mesh.d_bc_values
        if vals is None:
            return
        with petsc_vec_buffer(u_vec, "rw") as d_u:
            self.mesh.apply_bc_values(
                d_u, d_values=vals, owned_only=(self._halo is not None), stream=self._stream
            )

    def _refresh_time_bc(self, t: float) -> None:
        if self._bc_updater is not None:
            if self._last_bc_t != t:
                self._bc_updater(t, self._d_g_bc, self._stream)
                self._last_bc_t = t
        elif self._g_bc_fn is not None and self._last_bc_t != t:
            self.update_g_bc(self._g_bc_fn(t), sync=False)
            self._last_bc_t = t

    def attach_block_jacobi(self, pc: Any) -> BlockJacobiPC:
        """Lazily compile & attach a GPU Point-Block Jacobi PC for the shifted IJacobian."""
        if self._block_jacobi_pc is None:
            bj = BlockJacobiPC(
                self.p_form if self.p_form is not None else self._ijac_form,
                self.mesh,
                comm=self.comm,
                halo=self._halo,
                max_regs_32bit=self._max_regs_32bit,
                compile_options=self._compile_options,
                warn_on_spills=self._warn_on_spills,
            )
            bj._constants_buf = self._const_table.register_operator(bj.block_diag_op)
            for idx, c_obj in enumerate(bj.block_diag_op.form_spec.coefficients):
                if c_obj in self._coeff_bufs_by_obj:
                    bj._coeff_bufs[idx] = self._coeff_bufs_by_obj[c_obj]
                if c_obj in self._coeff_dms_by_obj:
                    bj._coeff_dms[idx] = self._coeff_dms_by_obj[c_obj]

            u_idx = self._find_coeff_index(bj.block_diag_op, self.state)
            udot_idx = self._find_coeff_index(bj.block_diag_op, self.state_dot)
            self._bdiag_u_idx = u_idx
            self._bdiag_udot_idx = udot_idx
            dyn_map: dict[int, Any] = {}
            if u_idx is not None:
                dyn_map[u_idx] = self._u_jac_vec
            if udot_idx is not None:
                dyn_map[udot_idx] = self._udot_jac_vec
            if dyn_map:
                bj._dynamic_vecs_getter = lambda m=dyn_map: m  # type: ignore[misc]
            self._block_jacobi_pc = bj
        self._block_jacobi_pc.attach(pc)
        return self._block_jacobi_pc

    def _invalidate_bindings(self) -> None:
        self._bound_ifunc = None
        if self._bound_ifunc_int is not None:
            self._bound_ifunc_int.close()
        self._bound_ifunc_int = None
        if self._bound_ifunc_bnd is not None:
            self._bound_ifunc_bnd.close()
        self._bound_ifunc_bnd = None
        if self._bound_ijac is not None:
            self._bound_ijac.close()
        self._bound_ijac = None
        if self._bound_ijac_int is not None:
            self._bound_ijac_int.close()
        self._bound_ijac_int = None
        if self._bound_ijac_bnd is not None:
            self._bound_ijac_bnd.close()
        self._bound_ijac_bnd = None
        self._qdata_dirty = True
        self._bound_idiag = None
        self._bound_rhs = None
        if self._block_jacobi_pc is not None:
            self._block_jacobi_pc.invalidate()
        self._ijac_mat.stateIncrease()
        if self._p_mat is not None:
            self._p_mat.stateIncrease()

    def _get_bound_ifunc(self) -> BoundOperator:
        if self._bound_ifunc is None:
            dyn = tuple(
                i for i in (self._ifunc_u_idx, self._ifunc_udot_idx) if i is not None
            )
            self._bound_ifunc = self.ifunction_op.bind(
                self.mesh,
                coeff_buffers=self._ifunc_coeff_bufs,
                coeff_dofmaps=self._ifunc_coeff_dms or None,
                constants_buffer=self._ifunc_const_buf,
                apply_bc_identity=False,
                dynamic_coeff_indices=dyn,
            )
        return self._bound_ifunc

    def _get_bound_ijac(self) -> BoundOperator:
        if self._bound_ijac is None:
            dyn = tuple(i for i in (self._ijac_u_idx, self._ijac_udot_idx) if i is not None)
            self._bound_ijac = self.ijac_action_op.bind(
                self.mesh,
                coeff_buffers=self._ijac_coeff_bufs,
                coeff_dofmaps=self._ijac_coeff_dms or None,
                constants_buffer=self._ijac_const_buf,
                apply_bc_identity=(self._halo is None),
                dynamic_coeff_indices=dyn,
                stream=self._stream,
            )
        return self._bound_ijac

    def _get_bound_idiag(self) -> BoundOperator:
        if self._bound_idiag is None:
            dyn = tuple(
                i for i in (self._idiag_u_idx, self._idiag_udot_idx) if i is not None
            )
            self._bound_idiag = self.ijac_diag_op.bind(
                self.mesh,
                coeff_buffers=self._idiag_coeff_bufs,
                coeff_dofmaps=self._idiag_coeff_dms or None,
                constants_buffer=self._idiag_const_buf,
                apply_bc_identity=(self._halo is None),
                dynamic_coeff_indices=dyn,
            )
        return self._bound_idiag

    def _get_bound_rhs(self) -> BoundOperator:
        assert self.rhs_op is not None
        if self._bound_rhs is None:
            dyn = (self._rhs_u_idx,) if self._rhs_u_idx is not None else ()
            self._bound_rhs = self.rhs_op.bind(
                self.mesh,
                coeff_buffers=self._rhs_coeff_bufs,
                coeff_dofmaps=self._rhs_coeff_dms or None,
                constants_buffer=self._rhs_const_buf,
                apply_bc_identity=False,
                dynamic_coeff_indices=dyn,
            )
        return self._bound_rhs

    def get_coefficient_buffer(self, key: int | ufl.Coefficient) -> Any:
        """Return the persistent GPU ``Buffer`` backing auxiliary coefficient ``key``."""
        c_obj = self._resolve_coeff_key(key)
        if c_obj not in self._coeff_bufs_by_obj:
            raise KeyError(
                f"Coefficient {key!r} was not registered in `coeff_arrays` at init."
            )
        return self._coeff_bufs_by_obj[c_obj]

    def update_coefficient(self, key: int | ufl.Coefficient, arr: npt.NDArray[Any]) -> None:
        """Update an auxiliary coefficient buffer in-place from a host NumPy array."""
        buf = self.get_coefficient_buffer(key)
        host = np.ascontiguousarray(arr, dtype=self.mesh.dtype)
        hbuf = self._cc.Buffer.from_handle(host.ctypes.data, host.nbytes, owner=host)
        buf.copy_from(hbuf, stream=self._stream)
        self._stream.sync()
        self._qdata_dirty = True
        self._ijac_mat.stateIncrease()
        if self._p_mat is not None:
            self._p_mat.stateIncrease()

    def update_coefficient_device(self, key: int | ufl.Coefficient, src_buf: Any) -> None:
        """Update an auxiliary coefficient buffer GPU-to-GPU (zero host copies)."""
        buf = self.get_coefficient_buffer(key)
        buf.copy_from(src_buf, stream=self._stream)
        self._qdata_dirty = True
        self._ijac_mat.stateIncrease()
        if self._p_mat is not None:
            self._p_mat.stateIncrease()

    def set_coefficient_buffer(self, key: int | ufl.Coefficient, d_buf: Any) -> None:
        """Bind an externally owned GPU ``Buffer`` directly to auxiliary coefficient ``key``."""
        c_obj = self._resolve_coeff_key(key)
        self._coeff_bufs_by_obj[c_obj] = d_buf
        self._sync_coeff_buf_maps()
        self._invalidate_bindings()

    def update_constants(
        self,
        constants: Mapping[ufl.Constant, Any] | Sequence[float] | npt.NDArray[Any],
    ) -> None:
        """Update user UFL constants in-place on GPU across all compiled operators."""
        if isinstance(constants, Mapping):
            updates: dict[ufl.Constant, Any] = dict(constants)
        else:
            seq = np.asarray(constants, dtype=np.float64).ravel()
            expected_total = sum(_const_flat_size(c) for c in self._ifunc_orig_consts)
            if seq.size != expected_total:
                raise ValueError(
                    f"Positional `constants` length {seq.size} does not match "
                    f"flattened ifunction_form.constants() length {expected_total}."
                )
            updates = {}
            off = 0
            for c_obj in self._ifunc_orig_consts:
                sz = _const_flat_size(c_obj)
                updates[c_obj] = seq[off : off + sz]
                off += sz
        if self._const_table.update_many(updates, sync=True):
            self._qdata_dirty = True
            self._ijac_mat.stateIncrease()
        if self._p_mat is not None:
            self._p_mat.stateIncrease()

    def _get_bound_ifunc_overlap(self) -> tuple[BoundOperator, BoundOperator]:
        assert self._halo is not None
        assert self._halo.interior_subset is not None
        assert self._halo.boundary_subset is not None
        if self._bound_ifunc_int is None or self._bound_ifunc_bnd is None:
            dyn = tuple(i for i in (self._ifunc_u_idx, self._ifunc_udot_idx) if i is not None)
            owned_nbytes = self._halo.num_owned_dofs * self.ifunction_op.dtype.itemsize
            self._bound_ifunc_int = self.ifunction_op.bind(
                self.mesh,
                coeff_buffers=self._ifunc_coeff_bufs,
                coeff_dofmaps=self._ifunc_coeff_dms or None,
                constants_buffer=self._ifunc_const_buf,
                apply_bc_identity=False,
                dynamic_coeff_indices=dyn,
                y_nbytes=owned_nbytes,
                stream=self._stream,
                cell_subset=self._halo.interior_subset,
            )
            self._bound_ifunc_bnd = self.ifunction_op.bind(
                self.mesh,
                coeff_buffers=self._ifunc_coeff_bufs,
                coeff_dofmaps=self._ifunc_coeff_dms or None,
                constants_buffer=self._ifunc_const_buf,
                apply_bc_identity=False,
                dynamic_coeff_indices=dyn,
                stream=self._stream,
                cell_subset=self._halo.boundary_subset,
            )
        return self._bound_ifunc_int, self._bound_ifunc_bnd

    def _get_bound_ijac_overlap(self) -> tuple[BoundOperator, BoundOperator]:
        assert self._halo is not None
        assert self._halo.interior_subset is not None
        assert self._halo.boundary_subset is not None
        if self._bound_ijac_int is None or self._bound_ijac_bnd is None:
            dyn = tuple(i for i in (self._ijac_u_idx, self._ijac_udot_idx) if i is not None)
            owned_nbytes = self._halo.num_owned_dofs * self.ijac_action_op.dtype.itemsize
            self._bound_ijac_int = self.ijac_action_op.bind(
                self.mesh,
                coeff_buffers=self._ijac_coeff_bufs,
                coeff_dofmaps=self._ijac_coeff_dms or None,
                constants_buffer=self._ijac_const_buf,
                apply_bc_identity=False,
                dynamic_coeff_indices=dyn,
                y_nbytes=owned_nbytes,
                stream=self._stream,
                cell_subset=self._halo.interior_subset,
            )
            self._bound_ijac_bnd = self.ijac_action_op.bind(
                self.mesh,
                coeff_buffers=self._ijac_coeff_bufs,
                coeff_dofmaps=self._ijac_coeff_dms or None,
                constants_buffer=self._ijac_const_buf,
                apply_bc_identity=False,
                dynamic_coeff_indices=dyn,
                stream=self._stream,
                cell_subset=self._halo.boundary_subset,
            )
        return self._bound_ijac_int, self._bound_ijac_bnd

    def _eval_ifunction(self, ts: Any, t: float, u_vec: Any, udot_vec: Any, f_vec: Any) -> None:
        PETSc = _import_petsc()
        validate_cuda_vec(u_vec)
        validate_cuda_vec(udot_vec)
        validate_cuda_vec(f_vec)
        if self.time_constant is not None:
            self._const_table.set_value(self.time_constant, float(t))
        if self.mesh.d_bc_mask is not None:
            self._refresh_time_bc(float(t))

        if self._use_overlap and self._halo is not None:
            b_int, b_bnd = self._get_bound_ifunc_overlap()
            dyn_g: dict[int, Any] = {}
            if self._ifunc_u_idx is not None:
                dyn_g[self._ifunc_u_idx] = u_vec
            if self._ifunc_udot_idx is not None:
                dyn_g[self._ifunc_udot_idx] = udot_vec
            self._halo.execute_overlapped(
                b_int, b_bnd, f_vec, zero_output=True, dyn_global_vecs=dyn_g or None
            )
            if self._bc_res_cfg is not None:
                hu_own = u_vec.getCUDAHandle("r")
                hf_own = f_vec.getCUDAHandle("rw")
                try:
                    self._cc.launch(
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
            PETSc.Log.logFlops(self._ifunc_flops)
            return

        bound = self._get_bound_ifunc()
        if self._halo is not None:
            u_loc = self._halo.global_to_local(u_vec)
            assert self._udot_eval_local is not None
            ud_loc = self._halo.global_to_local(udot_vec, self._udot_eval_local)
            y_loc = self._halo.y_local
            hu = u_loc.getCUDAHandle("r")
            hud = ud_loc.getCUDAHandle("r")
            hy = y_loc.getCUDAHandle("w")
            try:
                cptrs: dict[int, int] = {}
                if self._ifunc_u_idx is not None:
                    cptrs[self._ifunc_u_idx] = int(hu)
                if self._ifunc_udot_idx is not None:
                    cptrs[self._ifunc_udot_idx] = int(hud)
                bound.launch(
                    self._stream,
                    y_ptr=int(hy),
                    coeff_ptrs=cptrs or None,
                    zero_output=True,
                )
            finally:
                y_loc.restoreCUDAHandle(hy, "w")
                ud_loc.restoreCUDAHandle(hud, "r")
                u_loc.restoreCUDAHandle(hu, "r")
            self._halo.local_to_global_add(y_loc, f_vec, zero_output=True)
            if self._bc_res_cfg is not None:
                hu_own = u_vec.getCUDAHandle("r")
                hf_own = f_vec.getCUDAHandle("rw")
                try:
                    self._cc.launch(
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
            hu = u_vec.getCUDAHandle("r")
            hud = udot_vec.getCUDAHandle("r")
            hf = f_vec.getCUDAHandle("w")
            try:
                u_ptr = int(hu)
                ud_ptr = int(hud)
                f_ptr = int(hf)
                cptrs = {}
                if self._ifunc_u_idx is not None:
                    cptrs[self._ifunc_u_idx] = u_ptr
                if self._ifunc_udot_idx is not None:
                    cptrs[self._ifunc_udot_idx] = ud_ptr
                bound.launch(
                    self._stream,
                    y_ptr=f_ptr,
                    coeff_ptrs=cptrs or None,
                    zero_output=True,
                )
                if self._bc_res_cfg is not None:
                    self._cc.launch(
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
                udot_vec.restoreCUDAHandle(hud, "r")
                u_vec.restoreCUDAHandle(hu, "r")
        PETSc.Log.logFlops(self._ifunc_flops)

    def _eval_rhs(self, ts: Any, t: float, u_vec: Any, g_vec: Any) -> None:
        PETSc = _import_petsc()
        validate_cuda_vec(u_vec)
        validate_cuda_vec(g_vec)
        if self.time_constant is not None:
            self._const_table.set_value(self.time_constant, float(t))

        bound = self._get_bound_rhs()
        if self._halo is not None:
            u_loc = self._halo.global_to_local(u_vec)
            y_loc = self._halo.y_local
            hu = u_loc.getCUDAHandle("r")
            hy = y_loc.getCUDAHandle("w")
            try:
                cptrs = {self._rhs_u_idx: int(hu)} if self._rhs_u_idx is not None else None
                bound.launch(
                    self._stream,
                    y_ptr=int(hy),
                    coeff_ptrs=cptrs,
                    zero_output=True,
                )
            finally:
                y_loc.restoreCUDAHandle(hy, "w")
                u_loc.restoreCUDAHandle(hu, "r")
            self._halo.local_to_global_add(y_loc, g_vec, zero_output=True)
        else:
            hu = u_vec.getCUDAHandle("r")
            hg = g_vec.getCUDAHandle("w")
            try:
                cptrs = {self._rhs_u_idx: int(hu)} if self._rhs_u_idx is not None else None
                bound.launch(
                    self._stream,
                    y_ptr=int(hg),
                    coeff_ptrs=cptrs,
                    zero_output=True,
                )
            finally:
                g_vec.restoreCUDAHandle(hg, "w")
                u_vec.restoreCUDAHandle(hu, "r")
        PETSc.Log.logFlops(self._rhs_flops)

    def _refresh_qdata(self) -> None:
        targets = (
            self._get_bound_ijac_overlap()
            if self._use_overlap
            else (self._get_bound_ijac(),)
        )
        if not any(b.has_qdata for b in targets):
            self._qdata_dirty = False
            return
        hu = self._u_jac_vec.getCUDAHandle("r") if self._ijac_u_idx is not None else None
        hud = self._udot_jac_vec.getCUDAHandle("r") if self._ijac_udot_idx is not None else None
        try:
            cptrs: dict[int, int] = {}
            if self._ijac_u_idx is not None and hu is not None:
                cptrs[self._ijac_u_idx] = int(hu)
            if self._ijac_udot_idx is not None and hud is not None:
                cptrs[self._ijac_udot_idx] = int(hud)
            for b in targets:
                if b.has_qdata:
                    b.update_qdata(self._stream, coeff_ptrs=cptrs or None)
        finally:
            if hud is not None:
                self._udot_jac_vec.restoreCUDAHandle(hud, "r")
            if hu is not None:
                self._u_jac_vec.restoreCUDAHandle(hu, "r")
        self._qdata_dirty = False

    def _update_ijacobian(
        self, ts: Any, t: float, u_vec: Any, udot_vec: Any, shift: float, J: Any, P: Any
    ) -> None:
        # Pure GPU-to-GPU state snapshots + lightweight scalar updates (t, shift)
        if (
            self._ijac_u_idx is not None
            or self._idiag_u_idx is not None
            or self._bdiag_u_idx is not None
            or self._p_u_idx is not None
            or self._p_diag_u_idx is not None
        ):
            if self._halo is not None:
                self._halo.global_to_local(u_vec, self._u_jac_vec)
            else:
                u_vec.copy(self._u_jac_vec)
        if (
            self._ijac_udot_idx is not None
            or self._idiag_udot_idx is not None
            or self._bdiag_udot_idx is not None
            or self._p_udot_idx is not None
            or self._p_diag_udot_idx is not None
        ):
            if self._halo is not None:
                self._halo.global_to_local(udot_vec, self._udot_jac_vec)
            else:
                udot_vec.copy(self._udot_jac_vec)
        if self.time_constant is not None:
            self._const_table.set_value(self.time_constant, float(t))
        self._last_shift = float(shift)
        self._const_table.set_value(self._shift_const, self._last_shift)
        self._jac_scale = 1.0
        if self._block_jacobi_pc is not None:
            self._block_jacobi_pc._inv_scale = 1.0
        self._refresh_qdata()
        self._ijac_mat.stateIncrease()
        if self._p_mat is not None:
            self._p_mat.stateIncrease()

    def _jac_scale_by(self, alpha: float) -> None:
        self._jac_scale *= alpha
        if self._block_jacobi_pc is not None and self._jac_scale != 0.0:
            self._block_jacobi_pc._inv_scale = 1.0 / self._jac_scale
        self._ijac_mat.stateIncrease()
        if self._p_mat is not None:
            self._p_mat.stateIncrease()

    def _jac_mult(self, dx_vec: Any, y_vec: Any) -> None:
        PETSc = _import_petsc()
        validate_cuda_vec(dx_vec)
        validate_cuda_vec(y_vec)
        if self._qdata_dirty:
            self._refresh_qdata()
        if self._use_overlap and self._halo is not None:
            b_int, b_bnd = self._get_bound_ijac_overlap()
            st_loc: dict[int, Any] = {}
            if self._ijac_u_idx is not None:
                st_loc[self._ijac_u_idx] = self._u_jac_vec
            if self._ijac_udot_idx is not None:
                st_loc[self._ijac_udot_idx] = self._udot_jac_vec
            self._halo.execute_overlapped(
                b_int,
                b_bnd,
                y_vec,
                zero_output=True,
                x_global=dx_vec,
                static_local_vecs=st_loc or None,
            )
            if (
                self.mesh.d_bc_mask is not None
                and self.mesh.d_owned_bc_indices is not None
                and self.mesh.num_owned_bc_dofs > 0
            ):
                n = self.mesh.num_owned_bc_dofs
                ker = self.ijac_action_op._get_bc_helper("set")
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
            PETSc.Log.logFlops(self._ijac_flops)
            return
        bound = self._get_bound_ijac()
        if self._halo is not None:
            dx_loc = self._halo.global_to_local(dx_vec)
            y_loc = self._halo.y_local
            hu = self._u_jac_vec.getCUDAHandle("r") if self._ijac_u_idx is not None else None
            hud = (
                self._udot_jac_vec.getCUDAHandle("r") if self._ijac_udot_idx is not None else None
            )
            hdx = dx_loc.getCUDAHandle("r")
            hy = y_loc.getCUDAHandle("w")
            try:
                cptrs: dict[int, int] = {}
                if self._ijac_u_idx is not None and hu is not None:
                    cptrs[self._ijac_u_idx] = int(hu)
                if self._ijac_udot_idx is not None and hud is not None:
                    cptrs[self._ijac_udot_idx] = int(hud)
                bound.launch(
                    self._stream,
                    x_ptr=int(hdx),
                    y_ptr=int(hy),
                    coeff_ptrs=cptrs or None,
                    zero_output=True,
                )
            finally:
                y_loc.restoreCUDAHandle(hy, "w")
                dx_loc.restoreCUDAHandle(hdx, "r")
                if hud is not None:
                    self._udot_jac_vec.restoreCUDAHandle(hud, "r")
                if hu is not None:
                    self._u_jac_vec.restoreCUDAHandle(hu, "r")
            self._halo.local_to_global_add(y_loc, y_vec, zero_output=True)
            if (
                self.mesh.d_bc_mask is not None
                and self.mesh.d_owned_bc_indices is not None
                and self.mesh.num_owned_bc_dofs > 0
            ):
                n = self.mesh.num_owned_bc_dofs
                ker = self.ijac_action_op._get_bc_helper("set")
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
            hu = self._u_jac_vec.getCUDAHandle("r") if self._ijac_u_idx is not None else None
            hud = (
                self._udot_jac_vec.getCUDAHandle("r") if self._ijac_udot_idx is not None else None
            )
            hdx = dx_vec.getCUDAHandle("r")
            hy = y_vec.getCUDAHandle("w")
            try:
                cptrs = {}
                if self._ijac_u_idx is not None and hu is not None:
                    cptrs[self._ijac_u_idx] = int(hu)
                if self._ijac_udot_idx is not None and hud is not None:
                    cptrs[self._ijac_udot_idx] = int(hud)
                bound.launch(
                    self._stream,
                    x_ptr=int(hdx),
                    y_ptr=int(hy),
                    coeff_ptrs=cptrs or None,
                    zero_output=True,
                )
            finally:
                y_vec.restoreCUDAHandle(hy, "w")
                dx_vec.restoreCUDAHandle(hdx, "r")
                if hud is not None:
                    self._udot_jac_vec.restoreCUDAHandle(hud, "r")
                if hu is not None:
                    self._u_jac_vec.restoreCUDAHandle(hu, "r")
        if self._jac_scale != 1.0:
            y_vec.scale(self._jac_scale)
        PETSc.Log.logFlops(self._ijac_flops)

    def _jac_diagonal(self, d_vec: Any) -> None:
        PETSc = _import_petsc()
        validate_cuda_vec(d_vec)
        bound = self._get_bound_idiag()
        if self._halo is not None:
            y_loc = self._halo.y_local
            hu = self._u_jac_vec.getCUDAHandle("r") if self._idiag_u_idx is not None else None
            hud = (
                self._udot_jac_vec.getCUDAHandle("r") if self._idiag_udot_idx is not None else None
            )
            hd = y_loc.getCUDAHandle("w")
            try:
                cptrs: dict[int, int] = {}
                if self._idiag_u_idx is not None and hu is not None:
                    cptrs[self._idiag_u_idx] = int(hu)
                if self._idiag_udot_idx is not None and hud is not None:
                    cptrs[self._idiag_udot_idx] = int(hud)
                bound.launch(
                    self._stream,
                    y_ptr=int(hd),
                    coeff_ptrs=cptrs or None,
                    zero_output=True,
                )
            finally:
                y_loc.restoreCUDAHandle(hd, "w")
                if hud is not None:
                    self._udot_jac_vec.restoreCUDAHandle(hud, "r")
                if hu is not None:
                    self._u_jac_vec.restoreCUDAHandle(hu, "r")
            self._halo.local_to_global_add(y_loc, d_vec, zero_output=True)
            if (
                self.mesh.d_bc_mask is not None
                and self.mesh.d_owned_bc_indices is not None
                and self.mesh.num_owned_bc_dofs > 0
            ):
                n = self.mesh.num_owned_bc_dofs
                ker = self.ijac_diag_op._get_bc_helper("diagonal")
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
            hu = self._u_jac_vec.getCUDAHandle("r") if self._idiag_u_idx is not None else None
            hud = (
                self._udot_jac_vec.getCUDAHandle("r") if self._idiag_udot_idx is not None else None
            )
            hd = d_vec.getCUDAHandle("w")
            try:
                cptrs = {}
                if self._idiag_u_idx is not None and hu is not None:
                    cptrs[self._idiag_u_idx] = int(hu)
                if self._idiag_udot_idx is not None and hud is not None:
                    cptrs[self._idiag_udot_idx] = int(hud)
                bound.launch(
                    self._stream,
                    y_ptr=int(hd),
                    coeff_ptrs=cptrs or None,
                    zero_output=True,
                )
            finally:
                d_vec.restoreCUDAHandle(hd, "w")
                if hud is not None:
                    self._udot_jac_vec.restoreCUDAHandle(hud, "r")
                if hu is not None:
                    self._u_jac_vec.restoreCUDAHandle(hu, "r")
        if self._jac_scale != 1.0:
            d_vec.scale(self._jac_scale)
        PETSc.Log.logFlops(self._idiag_flops)

    def _p_mult(self, dx_vec: Any, y_vec: Any) -> None:
        assert self.ijac_p_action_op is not None
        validate_cuda_vec(dx_vec)
        validate_cuda_vec(y_vec)
        cbufs = dict(self._p_coeff_bufs)
        if self._halo is not None:
            dx_loc = self._halo.global_to_local(dx_vec)
            y_loc = self._halo.y_local
            hu = self._u_jac_vec.getCUDAHandle("r") if self._p_u_idx is not None else None
            hud = self._udot_jac_vec.getCUDAHandle("r") if self._p_udot_idx is not None else None
            try:
                if self._p_u_idx is not None and hu is not None:
                    cbufs[self._p_u_idx] = _cuda_buf_from_ptr(int(hu), self._u_jac_vec)
                if self._p_udot_idx is not None and hud is not None:
                    cbufs[self._p_udot_idx] = _cuda_buf_from_ptr(int(hud), self._udot_jac_vec)
                with petsc_vec_buffer(dx_loc, "r") as d_dx, petsc_vec_buffer(y_loc, "w") as d_y:
                    self.ijac_p_action_op.apply_device(
                        self.mesh,
                        d_dx,
                        d_y,
                        stream=self._stream,
                        coeff_buffers=cbufs or None,
                        coeff_dofmaps=self._p_coeff_dms or None,
                        constants_buffer=self._p_const_buf,
                        zero_output=True,
                        apply_bc_identity=False,
                    )
            finally:
                if hud is not None:
                    self._udot_jac_vec.restoreCUDAHandle(hud, "r")
                if hu is not None:
                    self._u_jac_vec.restoreCUDAHandle(hu, "r")
            self._halo.local_to_global_add(y_loc, y_vec, zero_output=True)
            if (
                self.mesh.d_bc_mask is not None
                and self.mesh.d_owned_bc_indices is not None
                and self.mesh.num_owned_bc_dofs > 0
            ):
                n = self.mesh.num_owned_bc_dofs
                ker = self.ijac_p_action_op._get_bc_helper("set")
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
            hu = self._u_jac_vec.getCUDAHandle("r") if self._p_u_idx is not None else None
            hud = self._udot_jac_vec.getCUDAHandle("r") if self._p_udot_idx is not None else None
            try:
                if self._p_u_idx is not None and hu is not None:
                    cbufs[self._p_u_idx] = _cuda_buf_from_ptr(int(hu), self._u_jac_vec)
                if self._p_udot_idx is not None and hud is not None:
                    cbufs[self._p_udot_idx] = _cuda_buf_from_ptr(int(hud), self._udot_jac_vec)
                with petsc_vec_buffer(dx_vec, "r") as d_dx, petsc_vec_buffer(y_vec, "w") as d_y:
                    self.ijac_p_action_op.apply_device(
                        self.mesh,
                        d_dx,
                        d_y,
                        stream=self._stream,
                        coeff_buffers=cbufs or None,
                        coeff_dofmaps=self._p_coeff_dms or None,
                        constants_buffer=self._p_const_buf,
                        zero_output=True,
                    )
            finally:
                if hud is not None:
                    self._udot_jac_vec.restoreCUDAHandle(hud, "r")
                if hu is not None:
                    self._u_jac_vec.restoreCUDAHandle(hu, "r")
        if self._jac_scale != 1.0:
            y_vec.scale(self._jac_scale)

    def _p_diagonal(self, d_vec: Any) -> None:
        assert self.ijac_p_diag_op is not None
        validate_cuda_vec(d_vec)
        cbufs = dict(self._p_diag_coeff_bufs)
        if self._halo is not None:
            y_loc = self._halo.y_local
            hu = self._u_jac_vec.getCUDAHandle("r") if self._p_diag_u_idx is not None else None
            hud = (
                self._udot_jac_vec.getCUDAHandle("r")
                if self._p_diag_udot_idx is not None
                else None
            )
            try:
                if self._p_diag_u_idx is not None and hu is not None:
                    cbufs[self._p_diag_u_idx] = _cuda_buf_from_ptr(int(hu), self._u_jac_vec)
                if self._p_diag_udot_idx is not None and hud is not None:
                    cbufs[self._p_diag_udot_idx] = _cuda_buf_from_ptr(int(hud), self._udot_jac_vec)
                with petsc_vec_buffer(y_loc, "w") as d_y:
                    self.ijac_p_diag_op.apply_device(
                        self.mesh,
                        None,
                        d_y,
                        stream=self._stream,
                        coeff_buffers=cbufs or None,
                        coeff_dofmaps=self._p_diag_coeff_dms or None,
                        constants_buffer=self._p_diag_const_buf,
                        zero_output=True,
                        apply_bc_identity=False,
                    )
            finally:
                if hud is not None:
                    self._udot_jac_vec.restoreCUDAHandle(hud, "r")
                if hu is not None:
                    self._u_jac_vec.restoreCUDAHandle(hu, "r")
            self._halo.local_to_global_add(y_loc, d_vec, zero_output=True)
            if (
                self.mesh.d_bc_mask is not None
                and self.mesh.d_owned_bc_indices is not None
                and self.mesh.num_owned_bc_dofs > 0
            ):
                n = self.mesh.num_owned_bc_dofs
                ker = self.ijac_p_diag_op._get_bc_helper("diagonal")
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
            hu = self._u_jac_vec.getCUDAHandle("r") if self._p_diag_u_idx is not None else None
            hud = (
                self._udot_jac_vec.getCUDAHandle("r")
                if self._p_diag_udot_idx is not None
                else None
            )
            try:
                if self._p_diag_u_idx is not None and hu is not None:
                    cbufs[self._p_diag_u_idx] = _cuda_buf_from_ptr(int(hu), self._u_jac_vec)
                if self._p_diag_udot_idx is not None and hud is not None:
                    cbufs[self._p_diag_udot_idx] = _cuda_buf_from_ptr(int(hud), self._udot_jac_vec)
                with petsc_vec_buffer(d_vec, "w") as d_y:
                    self.ijac_p_diag_op.apply_device(
                        self.mesh,
                        None,
                        d_y,
                        stream=self._stream,
                        coeff_buffers=cbufs or None,
                        coeff_dofmaps=self._p_diag_coeff_dms or None,
                        constants_buffer=self._p_diag_const_buf,
                        zero_output=True,
                    )
            finally:
                if hud is not None:
                    self._udot_jac_vec.restoreCUDAHandle(hud, "r")
                if hu is not None:
                    self._u_jac_vec.restoreCUDAHandle(hu, "r")
        if self._jac_scale != 1.0:
            d_vec.scale(self._jac_scale)

    def evaluate_ifunction(self, t: float, u_vec: Any, udot_vec: Any, f_vec: Any) -> None:
        """Directly evaluate ``F(t, u, u_dot)`` on GPU (useful for verification)."""
        self._eval_ifunction(self._ts, t, u_vec, udot_vec, f_vec)

    def evaluate_ijacobian_action(
        self, t: float, u_vec: Any, udot_vec: Any, shift: float, dx_vec: Any, y_vec: Any
    ) -> None:
        """Directly evaluate ``(dF/du + shift * dF/du_dot) * dx`` on GPU."""
        self._update_ijacobian(self._ts, t, u_vec, udot_vec, shift, self._ijac_mat, self._ijac_mat)
        self._jac_mult(dx_vec, y_vec)

    def destroy(self) -> None:
        if self._destroyed:
            return
        if self._block_jacobi_pc is not None:
            self._block_jacobi_pc.destroy()
            self._block_jacobi_pc = None
        for attr in (
            "_bound_ifunc_int",
            "_bound_ifunc_bnd",
            "_bound_ijac",
            "_bound_ijac_int",
            "_bound_ijac_bnd",
        ):
            bop = getattr(self, attr)
            if bop is not None:
                bop.close()
                setattr(self, attr, None)
        if self._owns_prefix and self._set_option_keys:
            PETSc = _import_petsc()
            opts = PETSc.Options()
            for key in self._set_option_keys:
                if key in opts:
                    del opts[key]
            self._set_option_keys.clear()
        self._ts.destroy()
        if self._p_mat is not None:
            self._p_mat.destroy()
            self._p_mat = None
        self._ijac_mat.destroy()
        self._f_vec.destroy()
        if self._g_vec is not None:
            self._g_vec.destroy()
        self._u_jac_vec.destroy()
        self._udot_jac_vec.destroy()
        if self._udot_eval_local is not None:
            self._udot_eval_local.destroy()
            self._udot_eval_local = None
        if self._halo is not None:
            self._halo.destroy()
            self._halo = None
        self._const_table.destroy()
        for buf in self._owned_buffers:
            buf.close()
        self._owned_buffers.clear()
        self._destroyed = True

    def __enter__(self) -> TSProblem:
        return self

    def __exit__(self, *_: object) -> None:
        self.destroy()
