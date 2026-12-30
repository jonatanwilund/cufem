"""High-level compilation and GPU execution wrapper for matrix-free UFL forms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import ufl

from cufem.cufc.codegen.cuda_emitter import ScalarTypeName
from cufem.cufc.codegen.kernel_facets import generate_facet_cuda_source
from cufem.cufc.codegen.kernel_simplex import (
    generate_bc_identity_source,
    generate_simplex_cuda_source,
)
from cufem.cufc.codegen.kernel_tensor import generate_tensor_cuda_source
from cufem.cufc.frontend.ufl_analysis import FormMode, FormSpec, analyze_form
from cufem.cufc.ir.gpu_ir import KernelIR, QDataLayout, lower_integral_to_ir
from cufem.cufc.ir.qdata_split import split_jacobian_qdata, with_qdata_layout
from cufem.cufc.ir.sum_factorization import SumFactPlan, plan_sum_factorization
from cufem.cufc.jit.introspection import _import_cuda_core, _import_cuda_driver, get_device_info
from cufem.cufc.jit.nvrtc_backend import (
    CompiledKernel,
    CompileOptions,
    compile_cuda_kernel,
    from_device,
    to_device,
)
from cufem.cufc.optimize.strategy import (
    DofmapLayout,
    ExecutionStrategy,
    LaunchPlan,
    select_launch_plan,
)
from cufem.runtime.mesh_gpu import MeshGPU


@dataclass(slots=True)
class MatrixFreeOperator:
    """Compiled GPU-resident matrix-free finite element operator."""

    form_spec: FormSpec
    ir: KernelIR
    plan: LaunchPlan
    source: str
    compiled: CompiledKernel
    scalar_type: ScalarTypeName
    block_dim: tuple[int, int, int]
    cells_per_block: int
    dofmap_layout: DofmapLayout
    device_id: int
    sum_factorization: SumFactPlan | None = None
    extra_operators: tuple[MatrixFreeOperator, ...] = ()
    qdata_setup_op: MatrixFreeOperator | None = None
    num_qdata_slots: int = 0
    qdata_layout: QDataLayout | None = None
    _bc_identity_kernel: CompiledKernel | None = None
    _bc_add_identity_kernel: CompiledKernel | None = None
    _bc_diag_kernel: CompiledKernel | None = None
    _bc_block_diag_kernel: CompiledKernel | None = None

    @property
    def dtype(self) -> np.dtype[Any]:
        return np.dtype(np.float32 if self.scalar_type == "float32" else np.float64)

    def qdata_bytes_for(self, mesh: MeshGPU) -> int:
        """Return total cached Jacobian Q-buffer bytes required on ``mesh``."""
        total = 0
        if self.qdata_setup_op is not None and self.num_qdata_slots > 0:
            n_q = self.ir.quadrature.num_points
            itemsize = self.dtype.itemsize
            for n_ent, _ in self._resolve_entity_batches(mesh):
                total += n_ent * n_q * self.num_qdata_slots * itemsize
        for extra in self.extra_operators:
            total += extra.qdata_bytes_for(mesh)
        return total

    def _get_bc_helper(self, kind: str) -> CompiledKernel:
        if kind == "block_diagonal":
            if self._bc_block_diag_kernel is None:
                src = generate_bc_identity_source(self.scalar_type)
                self._bc_block_diag_kernel = compile_cuda_kernel(
                    src,
                    "cufc_apply_bc_block_diagonal_eye",
                    device_id=self.device_id,
                    block_size=256,
                    warn_on_spills=False,
                )
            return self._bc_block_diag_kernel

        if kind == "diagonal":
            if self._bc_diag_kernel is None:
                src = generate_bc_identity_source(self.scalar_type)
                self._bc_diag_kernel = compile_cuda_kernel(
                    src,
                    "cufc_apply_bc_diagonal_ones",
                    device_id=self.device_id,
                    block_size=256,
                    warn_on_spills=False,
                )
            return self._bc_diag_kernel

        if kind == "add":
            if self._bc_add_identity_kernel is None:
                src = generate_bc_identity_source(self.scalar_type)
                self._bc_add_identity_kernel = compile_cuda_kernel(
                    src,
                    "cufc_add_bc_identity",
                    device_id=self.device_id,
                    block_size=256,
                    warn_on_spills=False,
                )
            return self._bc_add_identity_kernel

        if self._bc_identity_kernel is None:
            src = generate_bc_identity_source(self.scalar_type)
            self._bc_identity_kernel = compile_cuda_kernel(
                src,
                "cufc_apply_bc_identity",
                device_id=self.device_id,
                block_size=256,
                warn_on_spills=False,
            )
        return self._bc_identity_kernel

    def _resolve_entity_batches(self, mesh: MeshGPU) -> list[tuple[int, list[Any]]]:
        """Return ``[(n_entities, prefix_kernel_args), ...]`` for this integral's subdomain(s)."""
        sd = self.ir.subdomain_id
        itype = self.ir.integral_type
        batches: list[tuple[int, list[Any]]] = []

        if itype == "exterior_facet":
            if sd == "everywhere":
                if mesh.d_exterior_facets is not None and mesh.num_exterior_facets > 0:
                    batches.append(
                        (
                            mesh.num_exterior_facets,
                            [np.int32(mesh.num_exterior_facets), mesh.d_exterior_facets],
                        )
                    )
            else:
                for tag in sd:
                    n_ent, d_buf = mesh.get_exterior_facet_subdomain(tag)
                    if n_ent > 0 and d_buf is not None:
                        batches.append((n_ent, [np.int32(n_ent), d_buf]))
        elif itype == "interior_facet":
            assert self.ir.facet_coord_table is not None
            if sd == "everywhere":
                if mesh.d_interior_facets is not None and mesh.num_interior_facets > 0:
                    batches.append(
                        (
                            mesh.num_interior_facets,
                            [
                                np.int32(mesh.num_interior_facets),
                                mesh.d_interior_facets,
                                mesh.get_interior_facet_qmap(self.ir.facet_coord_table),
                            ],
                        )
                    )
            else:
                for tag in sd:
                    n_ent, d_buf = mesh.get_interior_facet_subdomain(tag)
                    if n_ent > 0 and d_buf is not None:
                        qmap = mesh.get_interior_facet_qmap(self.ir.facet_coord_table, tag=tag)
                        batches.append((n_ent, [np.int32(n_ent), d_buf, qmap]))
        else:
            if sd == "everywhere":
                if mesh.num_cells > 0:
                    if self.ir.use_active_cells:
                        d_all = mesh.get_all_cell_ids()
                        if d_all is not None:
                            batches.append(
                                (
                                    mesh.num_cells,
                                    [np.int32(mesh.num_cells), d_all, np.int32(mesh.num_cells)],
                                )
                            )
                    else:
                        batches.append((mesh.num_cells, [np.int32(mesh.num_cells)]))
            else:
                for tag in sd:
                    n_ent, d_buf = mesh.get_cell_subdomain(tag)
                    if n_ent > 0 and d_buf is not None:
                        batches.append((n_ent, [np.int32(n_ent), d_buf, np.int32(mesh.num_cells)]))
        return batches

    def _build_kernel_args_tail(
        self,
        mesh: MeshGPU,
        d_y: Any,
        *,
        d_x: Any | None = None,
        coeff_buffers: dict[int, Any] | None = None,
        coeff_dofmaps: dict[int, Any] | None = None,
        constants_buffer: Any | None = None,
        trial_mesh: MeshGPU | None = None,
        trial_bc_mask: Any | None = None,
        use_test_bc_mask: bool = True,
        d_qdata: Any | None = None,
    ) -> list[Any]:
        layout = self.dofmap_layout
        if self.ir.mode == "scalar":
            y_bc_arg: Any = np.uint64(0)
            x_bc_arg: Any = np.uint64(0)
        else:
            y_bc_arg = (
                mesh.d_bc_mask
                if (use_test_bc_mask and mesh.d_bc_mask is not None)
                else np.uint64(0)
            )
            if trial_bc_mask is not None:
                x_bc_arg = trial_bc_mask
            elif use_test_bc_mask and mesh.d_bc_mask is not None:
                x_bc_arg = mesh.d_bc_mask
            else:
                x_bc_arg = np.uint64(0)

        args: list[Any] = [
            mesh.get_test_dofmap(layout),
            mesh.get_coord_dofmap(layout),
            mesh.d_coords,
            d_y,
            y_bc_arg,
            x_bc_arg,
        ]
        cbufs = coeff_buffers or {}
        cdms = coeff_dofmaps or {}
        for ce in self.ir.coeff_evals:
            custom_dm = cdms.get(ce.coeff_index)
            if isinstance(custom_dm, dict):
                custom_dm = custom_dm.get(layout)
            if ce.is_action_coeff:
                dm_buf = (
                    trial_mesh.get_test_dofmap(layout)
                    if trial_mesh is not None
                    else (
                        custom_dm
                        if custom_dm is not None
                        else mesh.get_coeff_dofmap(ce.coeff_index, layout)
                    )
                )
                args.append(dm_buf)
                if d_x is None:
                    raise ValueError("Action operator requires input device buffer `d_x`.")
                args.append(d_x)
            else:
                args.append(
                    custom_dm
                    if custom_dm is not None
                    else mesh.get_coeff_dofmap(ce.coeff_index, layout)
                )
                if ce.coeff_index not in cbufs:
                    raise ValueError(
                        f"Missing device buffer for coefficient index {ce.coeff_index}."
                    )
                args.append(cbufs[ce.coeff_index])

        if self.ir.num_constants > 0:
            if constants_buffer is None:
                raise ValueError(
                    f"Form expects {self.ir.num_constants} constant(s); "
                    "pass `constants_buffer` / `constants`."
                )
            args.append(constants_buffer)
        if self.ir.num_qdata_slots > 0 and self.ir.mode != "qdata_setup":
            if d_qdata is None:
                raise ValueError("Operator with cached Jacobian qdata requires `d_qdata` buffer.")
            args.append(d_qdata)
        return args

    def apply_device(
        self,
        mesh: MeshGPU,
        d_x: Any | None,
        d_y: Any,
        *,
        stream: Any | None = None,
        coeff_buffers: dict[int, Any] | None = None,
        coeff_dofmaps: dict[int, Any] | None = None,
        constants_buffer: Any | None = None,
        zero_output: bool = True,
        trial_mesh: MeshGPU | None = None,
        trial_bc_mask: Any | None = None,
        apply_bc_identity: bool = True,
        apply_bc_mask: bool = True,
        d_qdata: Any | None = None,
    ) -> None:
        """Launch the compiled matrix-free operator entirely on the GPU."""
        if mesh.scalar_type != self.scalar_type:
            raise ValueError(
                f"Scalar type mismatch: operator is {self.scalar_type}, mesh is {mesh.scalar_type}."
            )
        active_stream = stream if stream is not None else mesh.stream

        if zero_output:
            d_y.fill(0, stream=active_stream)

        batches = self._resolve_entity_batches(mesh)
        if batches:
            if self.qdata_setup_op is not None and d_qdata is None:
                setup_op = self.qdata_setup_op
                n_q = self.ir.quadrature.num_points
                itemsize = self.dtype.itemsize
                for n_entities, prefix in batches:
                    nbytes = n_entities * n_q * self.num_qdata_slots * itemsize
                    tmp_qd = mesh.device.allocate(max(itemsize, nbytes), stream=active_stream)
                    try:
                        setup_tail = setup_op._build_kernel_args_tail(
                            mesh,
                            tmp_qd,
                            d_x=d_x,
                            coeff_buffers=coeff_buffers,
                            coeff_dofmaps=coeff_dofmaps,
                            constants_buffer=constants_buffer,
                            trial_mesh=trial_mesh,
                            trial_bc_mask=trial_bc_mask,
                            use_test_bc_mask=False,
                        )
                        cpb_s = setup_op.cells_per_block
                        sgx = (n_entities + cpb_s - 1) // cpb_s
                        setup_op.compiled.launch(
                            active_stream, (sgx, 1, 1), setup_op.block_dim, *prefix, *setup_tail
                        )
                        act_tail = self._build_kernel_args_tail(
                            mesh,
                            d_y,
                            d_x=d_x,
                            coeff_buffers=coeff_buffers,
                            coeff_dofmaps=coeff_dofmaps,
                            constants_buffer=constants_buffer,
                            trial_mesh=trial_mesh,
                            trial_bc_mask=trial_bc_mask,
                            use_test_bc_mask=apply_bc_mask,
                            d_qdata=tmp_qd,
                        )
                        grid_x = (n_entities + self.cells_per_block - 1) // self.cells_per_block
                        self.compiled.launch(
                            active_stream, (grid_x, 1, 1), self.block_dim, *prefix, *act_tail
                        )
                    finally:
                        tmp_qd.close(active_stream)
            else:
                tail = self._build_kernel_args_tail(
                    mesh,
                    d_y,
                    d_x=d_x,
                    coeff_buffers=coeff_buffers,
                    coeff_dofmaps=coeff_dofmaps,
                    constants_buffer=constants_buffer,
                    trial_mesh=trial_mesh,
                    trial_bc_mask=trial_bc_mask,
                    use_test_bc_mask=apply_bc_mask,
                    d_qdata=d_qdata,
                )
                for n_entities, prefix in batches:
                    grid_x = (n_entities + self.cells_per_block - 1) // self.cells_per_block
                    self.compiled.launch(
                        active_stream, (grid_x, 1, 1), self.block_dim, *prefix, *tail
                    )

        for extra_op in self.extra_operators:
            extra_op.apply_device(
                mesh,
                d_x,
                d_y,
                stream=active_stream,
                coeff_buffers=coeff_buffers,
                coeff_dofmaps=coeff_dofmaps,
                constants_buffer=constants_buffer,
                zero_output=False,
                trial_mesh=trial_mesh,
                trial_bc_mask=trial_bc_mask,
                apply_bc_identity=False,
                apply_bc_mask=apply_bc_mask,
            )

        # Enforce Dirichlet BC row identity on square operators (y[bc] = x[bc] or d[bc] = 1)
        if (
            apply_bc_identity
            and apply_bc_mask
            and mesh.d_bc_mask is not None
            and mesh.d_bc_indices is not None
            and mesh.num_bc_dofs > 0
            and self.ir.mode != "scalar"
        ):
            n_bc = mesh.num_bc_dofs
            bc_grid = (n_bc + 255) // 256
            if self.ir.mode == "diagonal":
                helper = self._get_bc_helper("diagonal")
                helper.launch(active_stream, bc_grid, 256, np.int32(n_bc), mesh.d_bc_indices, d_y)
            elif self.ir.mode == "block_diagonal":
                helper = self._get_bc_helper("block_diagonal")
                helper.launch(
                    active_stream,
                    bc_grid,
                    256,
                    np.int32(n_bc),
                    np.int32(mesh.block_size),
                    mesh.d_bc_indices,
                    d_y,
                )
            elif d_x is not None and self.ir.mode in ("action", "adjoint_action"):
                helper = self._get_bc_helper("set" if zero_output else "add")
                helper.launch(
                    active_stream, bc_grid, 256, np.int32(n_bc), mesh.d_bc_indices, d_x, d_y
                )

    def apply_numpy(
        self,
        mesh: MeshGPU,
        x: npt.NDArray[Any] | None = None,
        *,
        coeff_arrays: dict[int, npt.NDArray[Any]] | None = None,
        constants: npt.NDArray[Any] | list[float] | None = None,
    ) -> npt.NDArray[Any]:
        """Convenience host wrapper: uploads inputs, executes on GPU, returns NumPy output."""
        dev = mesh.device
        stream = mesh.stream
        owned_bufs: list[Any] = []
        try:
            d_x = None
            if x is not None:
                d_x = to_device(np.asarray(x, dtype=self.dtype), device=dev, stream=stream)
                owned_bufs.append(d_x)

            if self.ir.mode == "scalar":
                out_len = 1
            elif self.ir.mode == "block_diagonal":
                out_len = mesh.num_scalar_dofs * mesh.block_size * mesh.block_size
            else:
                out_len = mesh.total_dofs
            d_y = dev.allocate(out_len * self.dtype.itemsize, stream=stream)
            owned_bufs.append(d_y)

            c_bufs: dict[int, Any] = {}
            if coeff_arrays:
                for idx, arr in coeff_arrays.items():
                    cb = to_device(np.asarray(arr, dtype=self.dtype), device=dev, stream=stream)
                    c_bufs[idx] = cb
                    owned_bufs.append(cb)

            const_buf = None
            if constants is not None:
                c_arr = np.asarray(constants, dtype=self.dtype)
                const_buf = to_device(c_arr, device=dev, stream=stream)
                owned_bufs.append(const_buf)

            self.apply_device(
                mesh,
                d_x,
                d_y,
                stream=stream,
                coeff_buffers=c_bufs,
                constants_buffer=const_buf,
                zero_output=True,
            )
            return from_device(d_y, (out_len,), self.dtype, stream=stream)
        finally:
            for buf in owned_bufs:
                buf.close()

    def diagonal_numpy(
        self,
        mesh: MeshGPU,
        *,
        coeff_arrays: dict[int, npt.NDArray[Any]] | None = None,
        constants: npt.NDArray[Any] | list[float] | None = None,
    ) -> npt.NDArray[Any]:
        """Convenience host wrapper for ``mode='diagonal'`` operators."""
        if self.ir.mode != "diagonal":
            raise ValueError(f"diagonal_numpy requires mode='diagonal', got {self.ir.mode!r}.")
        return self.apply_numpy(mesh, None, coeff_arrays=coeff_arrays, constants=constants)

    def scalar_numpy(
        self,
        mesh: MeshGPU,
        *,
        coeff_arrays: dict[int, npt.NDArray[Any]] | None = None,
        coeff_buffers: dict[int, Any] | None = None,
        coeff_dofmaps: dict[int, Any] | None = None,
        constants: npt.NDArray[Any] | list[float] | None = None,
        constants_buffer: Any | None = None,
    ) -> float:
        """Evaluate a ``mode='scalar'`` rank-0 UFL functional on GPU and return a Python float."""
        if self.ir.mode != "scalar":
            raise ValueError(f"scalar_numpy requires mode='scalar', got {self.ir.mode!r}.")
        dev = mesh.device
        stream = mesh.stream
        owned_bufs: list[Any] = []
        try:
            d_y = dev.allocate(self.dtype.itemsize, stream=stream)
            owned_bufs.append(d_y)

            c_bufs: dict[int, Any] = dict(coeff_buffers) if coeff_buffers else {}
            if coeff_arrays:
                for idx, arr in coeff_arrays.items():
                    if idx in c_bufs:
                        raise ValueError(
                            f"Coefficient index {idx} provided in both "
                            "`coeff_arrays` and `coeff_buffers`."
                        )
                    cb = to_device(np.asarray(arr, dtype=self.dtype), device=dev, stream=stream)
                    c_bufs[idx] = cb
                    owned_bufs.append(cb)

            const_buf = constants_buffer
            if constants is not None:
                if const_buf is not None:
                    raise ValueError("Provide either `constants` or `constants_buffer`, not both.")
                const_buf = to_device(
                    np.asarray(constants, dtype=self.dtype), device=dev, stream=stream
                )
                owned_bufs.append(const_buf)

            self.apply_device(
                mesh,
                None,
                d_y,
                stream=stream,
                coeff_buffers=c_bufs or None,
                coeff_dofmaps=coeff_dofmaps,
                constants_buffer=const_buf,
                zero_output=True,
            )
            return float(from_device(d_y, (1,), self.dtype, stream=stream)[0])
        finally:
            for buf in owned_bufs:
                buf.close()

    def bind(
        self,
        mesh: MeshGPU,
        *,
        coeff_buffers: dict[int, Any] | None = None,
        coeff_dofmaps: dict[int, Any] | None = None,
        constants_buffer: Any | None = None,
        trial_mesh: MeshGPU | None = None,
        trial_bc_mask: Any | None = None,
        apply_bc_identity: bool = True,
        apply_bc_mask: bool = True,
        dynamic_coeff_indices: tuple[int, ...] = (),
        y_nbytes: int | None = None,
        stream: Any | None = None,
        cell_subset: tuple[int, Any] | None = None,
    ) -> BoundOperator:
        """Pre-bind all static kernel arguments & ``LaunchConfig``s for zero-overhead launches."""
        return BoundOperator(
            self,
            mesh,
            coeff_buffers=coeff_buffers,
            coeff_dofmaps=coeff_dofmaps,
            constants_buffer=constants_buffer,
            trial_mesh=trial_mesh,
            trial_bc_mask=trial_bc_mask,
            apply_bc_identity=apply_bc_identity,
            apply_bc_mask=apply_bc_mask,
            dynamic_coeff_indices=dynamic_coeff_indices,
            y_nbytes=y_nbytes,
            stream=stream,
            cell_subset=cell_subset,
        )


@dataclass(slots=True)
class _BoundStage:
    """Single pre-bound CUDA kernel stage inside a ``BoundOperator``."""

    kernel: Any
    config: Any
    args: list[Any]
    y_slot: int
    x_slot: int | None
    coeff_slots: dict[int, int]


class BoundOperator:
    """Pre-bound zero-allocation GPU launch plan for a ``MatrixFreeOperator``.

    Resolves all static arguments (entity counts, dofmaps, coordinates, BC masks, static
    coefficients, constants, and ``cuda.core.LaunchConfig``s) once up front so repeated
    Krylov / Newton launches only patch 1–3 pointer slots in-place.
    """

    __slots__ = (
        "_bc_add_args",
        "_bc_add_ker",
        "_bc_cfg",
        "_bc_diag_args",
        "_bc_diag_ker",
        "_bc_set_args",
        "_bc_set_ker",
        "_cc",
        "_closed",
        "_cudrv",
        "_mode",
        "_qdata_buffers",
        "_qdata_setup_stages",
        "_stages",
        "apply_bc_identity",
        "apply_bc_mask",
        "mesh",
        "op",
        "y_nbytes",
    )

    def __init__(
        self,
        op: MatrixFreeOperator,
        mesh: MeshGPU,
        *,
        coeff_buffers: dict[int, Any] | None = None,
        coeff_dofmaps: dict[int, Any] | None = None,
        constants_buffer: Any | None = None,
        trial_mesh: MeshGPU | None = None,
        trial_bc_mask: Any | None = None,
        apply_bc_identity: bool = True,
        apply_bc_mask: bool = True,
        dynamic_coeff_indices: tuple[int, ...] = (),
        y_nbytes: int | None = None,
        stream: Any | None = None,
        cell_subset: tuple[int, Any] | None = None,
    ) -> None:
        if mesh.scalar_type != op.scalar_type:
            raise ValueError(
                f"Scalar type mismatch: operator is {op.scalar_type}, mesh is {mesh.scalar_type}."
            )
        self.op = op
        self.mesh = mesh
        self._mode = op.ir.mode
        self.apply_bc_identity = apply_bc_identity
        self.apply_bc_mask = apply_bc_mask
        self._closed = False
        if op.ir.mode == "scalar":
            default_out = 1
        elif op.ir.mode == "block_diagonal":
            default_out = mesh.num_scalar_dofs * mesh.block_size * mesh.block_size
        else:
            default_out = mesh.total_dofs
        self.y_nbytes = y_nbytes if y_nbytes is not None else default_out * op.dtype.itemsize
        self._cc = _import_cuda_core()
        self._cudrv = _import_cuda_driver()

        dyn_set = set(dynamic_coeff_indices)
        placeholder = np.uint64(0)
        cbufs = coeff_buffers or {}
        cdms = coeff_dofmaps or {}

        self._stages: list[_BoundStage] = []
        self._qdata_buffers: list[Any] = []
        self._qdata_setup_stages: list[_BoundStage] = []
        alloc_stream = stream if stream is not None else mesh.stream
        for sub_op in (op, *op.extra_operators):
            if cell_subset is not None:
                n_sub, d_sub = cell_subset
                if (
                    sub_op.ir.integral_type != "cell"
                    or sub_op.ir.subdomain_id != "everywhere"
                    or not sub_op.ir.uses_active_cells
                ):
                    raise ValueError(
                        "cell_subset requires cell-everywhere operators compiled with "
                        "use_active_cells=True."
                    )
                batches: list[tuple[int, list[Any]]] = (
                    [(int(n_sub), [np.int32(n_sub), d_sub, np.int32(mesh.num_cells)])]
                    if int(n_sub) > 0 and d_sub is not None
                    else []
                )
            else:
                batches = sub_op._resolve_entity_batches(mesh)

            if sub_op.qdata_setup_op is not None and sub_op.num_qdata_slots > 0:
                setup_op = sub_op.qdata_setup_op
                n_q = sub_op.ir.quadrature.num_points
                itemsize = sub_op.dtype.itemsize
                for n_entities, prefix in batches:
                    nbytes = n_entities * n_q * sub_op.num_qdata_slots * itemsize
                    d_qd = mesh.device.allocate(max(itemsize, nbytes), stream=alloc_stream)
                    self._qdata_buffers.append(d_qd)
                    setup_stage = self._build_stages_for_batches(
                        setup_op,
                        [(n_entities, prefix)],
                        mesh,
                        cbufs=cbufs,
                        cdms=cdms,
                        constants_buffer=constants_buffer,
                        trial_mesh=trial_mesh,
                        trial_bc_mask=trial_bc_mask,
                        apply_bc_mask=False,
                        dyn_set=dyn_set,
                        placeholder=placeholder,
                        d_qdata=None,
                    )[0]
                    setup_stage.args[setup_stage.y_slot] = d_qd
                    self._qdata_setup_stages.append(setup_stage)
                    act_stage = self._build_stages_for_batches(
                        sub_op,
                        [(n_entities, prefix)],
                        mesh,
                        cbufs=cbufs,
                        cdms=cdms,
                        constants_buffer=constants_buffer,
                        trial_mesh=trial_mesh,
                        trial_bc_mask=trial_bc_mask,
                        apply_bc_mask=apply_bc_mask,
                        dyn_set=dyn_set,
                        placeholder=placeholder,
                        d_qdata=d_qd,
                    )[0]
                    self._stages.append(act_stage)
            else:
                self._stages.extend(
                    self._build_stages_for_batches(
                        sub_op,
                        batches,
                        mesh,
                        cbufs=cbufs,
                        cdms=cdms,
                        constants_buffer=constants_buffer,
                        trial_mesh=trial_mesh,
                        trial_bc_mask=trial_bc_mask,
                        apply_bc_mask=apply_bc_mask,
                        dyn_set=dyn_set,
                        placeholder=placeholder,
                        d_qdata=None,
                    )
                )

        # Pre-bind BC identity helper launches (if mesh has Dirichlet BCs)
        self._bc_cfg: Any = None
        self._bc_set_ker: Any = None
        self._bc_add_ker: Any = None
        self._bc_diag_ker: Any = None
        self._bc_set_args: list[Any] | None = None
        self._bc_add_args: list[Any] | None = None
        self._bc_diag_args: list[Any] | None = None

        if (
            apply_bc_identity
            and apply_bc_mask
            and mesh.d_bc_mask is not None
            and mesh.d_bc_indices is not None
            and mesh.num_bc_dofs > 0
            and self._mode != "scalar"
        ):
            n_bc = mesh.num_bc_dofs
            bc_grid = (n_bc + 255) // 256
            n_arg = np.int32(n_bc)
            if self._mode == "diagonal":
                helper = op._get_bc_helper("diagonal")
                self._bc_diag_ker = helper.kernel
                self._bc_cfg = helper.get_launch_config(bc_grid, 256)
                self._bc_diag_args = [n_arg, mesh.d_bc_indices, placeholder]
            elif self._mode == "block_diagonal":
                helper = op._get_bc_helper("block_diagonal")
                self._bc_diag_ker = helper.kernel
                self._bc_cfg = helper.get_launch_config(bc_grid, 256)
                self._bc_diag_args = [
                    n_arg,
                    np.int32(mesh.block_size),
                    mesh.d_bc_indices,
                    placeholder,
                ]
            elif self._mode in ("action", "adjoint_action"):
                h_set = op._get_bc_helper("set")
                h_add = op._get_bc_helper("add")
                self._bc_set_ker = h_set.kernel
                self._bc_add_ker = h_add.kernel
                self._bc_cfg = h_set.get_launch_config(bc_grid, 256)
                self._bc_set_args = [n_arg, mesh.d_bc_indices, placeholder, placeholder]
                self._bc_add_args = [n_arg, mesh.d_bc_indices, placeholder, placeholder]

    @staticmethod
    def _build_stages(
        sub_op: MatrixFreeOperator,
        mesh: MeshGPU,
        *,
        cbufs: dict[int, Any],
        cdms: dict[int, Any],
        constants_buffer: Any | None,
        trial_mesh: MeshGPU | None,
        trial_bc_mask: Any | None,
        apply_bc_mask: bool = True,
        dyn_set: set[int],
        placeholder: Any,
    ) -> list[_BoundStage]:
        batches = sub_op._resolve_entity_batches(mesh)
        if not batches:
            return []
        return BoundOperator._build_stages_for_batches(
            sub_op,
            batches,
            mesh,
            cbufs=cbufs,
            cdms=cdms,
            constants_buffer=constants_buffer,
            trial_mesh=trial_mesh,
            trial_bc_mask=trial_bc_mask,
            apply_bc_mask=apply_bc_mask,
            dyn_set=dyn_set,
            placeholder=placeholder,
            d_qdata=None,
        )

    @staticmethod
    def _build_stages_for_batches(
        sub_op: MatrixFreeOperator,
        batches: list[tuple[int, list[Any]]],
        mesh: MeshGPU,
        *,
        cbufs: dict[int, Any],
        cdms: dict[int, Any],
        constants_buffer: Any | None,
        trial_mesh: MeshGPU | None,
        trial_bc_mask: Any | None,
        apply_bc_mask: bool = True,
        dyn_set: set[int],
        placeholder: Any,
        d_qdata: Any | None,
    ) -> list[_BoundStage]:
        if not batches:
            return []

        layout = sub_op.dofmap_layout
        if sub_op.ir.mode in ("scalar", "qdata_setup"):
            y_bc_arg: Any = placeholder
            x_bc_arg: Any = placeholder
        else:
            y_bc_arg = (
                mesh.d_bc_mask if (apply_bc_mask and mesh.d_bc_mask is not None) else placeholder
            )
            if trial_bc_mask is not None:
                x_bc_arg = trial_bc_mask
            elif apply_bc_mask and mesh.d_bc_mask is not None:
                x_bc_arg = mesh.d_bc_mask
            else:
                x_bc_arg = placeholder

        base_tail: list[Any] = [
            mesh.get_test_dofmap(layout),
            mesh.get_coord_dofmap(layout),
            mesh.d_coords,
            placeholder,  # y_slot (offset 3 inside tail)
            y_bc_arg,
            x_bc_arg,
        ]

        x_tail_slot: int | None = None
        coeff_tail_slots: dict[int, int] = {}
        for ce in sub_op.ir.coeff_evals:
            custom_dm = cdms.get(ce.coeff_index)
            if isinstance(custom_dm, dict):
                custom_dm = custom_dm.get(layout)
            if ce.is_action_coeff:
                dm_buf = (
                    trial_mesh.get_test_dofmap(layout)
                    if trial_mesh is not None
                    else (
                        custom_dm
                        if custom_dm is not None
                        else mesh.get_coeff_dofmap(ce.coeff_index, layout)
                    )
                )
                base_tail.append(dm_buf)
                x_tail_slot = len(base_tail)
                base_tail.append(placeholder)
            else:
                base_tail.append(
                    custom_dm
                    if custom_dm is not None
                    else mesh.get_coeff_dofmap(ce.coeff_index, layout)
                )
                slot = len(base_tail)
                if ce.coeff_index in dyn_set:
                    coeff_tail_slots[ce.coeff_index] = slot
                    base_tail.append(cbufs.get(ce.coeff_index, placeholder))
                elif ce.coeff_index in cbufs:
                    coeff_tail_slots[ce.coeff_index] = slot
                    base_tail.append(cbufs[ce.coeff_index])
                else:
                    raise ValueError(
                        f"Missing device buffer for coefficient index {ce.coeff_index}."
                    )

        if sub_op.ir.num_constants > 0:
            if constants_buffer is None:
                raise ValueError(
                    f"Form expects {sub_op.ir.num_constants} constant(s); pass `constants_buffer`."
                )
            base_tail.append(constants_buffer)
        if sub_op.ir.num_qdata_slots > 0 and sub_op.ir.mode != "qdata_setup":
            if d_qdata is None:
                raise ValueError("BoundOperator with qdata requires allocated `d_qdata` buffer.")
            base_tail.append(d_qdata)

        stages: list[_BoundStage] = []
        for n_entities, prefix in batches:
            plen = len(prefix)
            args = [*prefix, *base_tail]
            grid_x = (n_entities + sub_op.cells_per_block - 1) // sub_op.cells_per_block
            cfg = sub_op.compiled.get_launch_config((grid_x, 1, 1), sub_op.block_dim)
            stages.append(
                _BoundStage(
                    kernel=sub_op.compiled.kernel,
                    config=cfg,
                    args=args,
                    y_slot=plen + 3,
                    x_slot=(plen + x_tail_slot) if x_tail_slot is not None else None,
                    coeff_slots={ci: plen + sl for ci, sl in coeff_tail_slots.items()},
                )
            )
        return stages

    @property
    def has_qdata(self) -> bool:
        """Return True if this bound operator owns cached Jacobian ``qdata`` setup stages."""
        return bool(self._qdata_setup_stages)

    def update_qdata(
        self,
        stream: Any,
        *,
        coeff_ptrs: dict[int, Any] | None = None,
    ) -> None:
        """Recompute all persistent cached Jacobian ``qdata`` buffers asynchronously."""
        if not self._qdata_setup_stages:
            return
        launch_fn = self._cc.launch
        for st in self._qdata_setup_stages:
            args = st.args
            if coeff_ptrs:
                cslots = st.coeff_slots
                for ci, ptr in coeff_ptrs.items():
                    slot = cslots.get(ci)
                    if slot is not None:
                        args[slot] = np.uint64(ptr) if isinstance(ptr, int) else ptr
            launch_fn(stream, st.config, st.kernel, *args)

    def close(self) -> None:
        """Idempotently release any persistent cached Jacobian ``qdata`` device buffers."""
        if self._closed:
            return
        self._closed = True
        for buf in self._qdata_buffers:
            buf.close()
        self._qdata_buffers.clear()
        self._qdata_setup_stages.clear()

    def __enter__(self) -> BoundOperator:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def launch(
        self,
        stream: Any,
        *,
        y_ptr: Any,
        x_ptr: Any | None = None,
        coeff_ptrs: dict[int, Any] | None = None,
        zero_output: bool = True,
    ) -> None:
        """Execute all bound stages asynchronously on ``stream`` with minimal Python overhead."""
        y_arg = np.uint64(y_ptr) if isinstance(y_ptr, int) else y_ptr
        x_arg = np.uint64(x_ptr) if isinstance(x_ptr, int) else x_ptr

        if zero_output:
            if hasattr(y_ptr, "fill"):
                y_ptr.fill(0, stream=stream)
            else:
                (err,) = self._cudrv.cuMemsetD8Async(int(y_ptr), 0, self.y_nbytes, stream.handle)
                if int(err) != 0:
                    raise RuntimeError(f"cuMemsetD8Async failed with CUDA error {err}")

        launch_fn = self._cc.launch
        for st in self._stages:
            args = st.args
            args[st.y_slot] = y_arg
            if st.x_slot is not None:
                args[st.x_slot] = x_arg
            if coeff_ptrs:
                cslots = st.coeff_slots
                for ci, ptr in coeff_ptrs.items():
                    slot = cslots.get(ci)
                    if slot is not None:
                        args[slot] = np.uint64(ptr) if isinstance(ptr, int) else ptr
            launch_fn(stream, st.config, st.kernel, *args)

        if self._bc_cfg is not None:
            if self._bc_diag_ker is not None and self._bc_diag_args is not None:
                self._bc_diag_args[-1] = y_arg
                launch_fn(stream, self._bc_cfg, self._bc_diag_ker, *self._bc_diag_args)
            elif x_arg is not None:
                if zero_output and self._bc_set_ker is not None and self._bc_set_args is not None:
                    self._bc_set_args[2] = x_arg
                    self._bc_set_args[3] = y_arg
                    launch_fn(stream, self._bc_cfg, self._bc_set_ker, *self._bc_set_args)
                elif (
                    not zero_output
                    and self._bc_add_ker is not None
                    and self._bc_add_args is not None
                ):
                    self._bc_add_args[2] = x_arg
                    self._bc_add_args[3] = y_arg
                    launch_fn(stream, self._bc_cfg, self._bc_add_ker, *self._bc_add_args)


def _compile_ir_to_operator(
    spec: FormSpec,
    ir: KernelIR,
    *,
    scalar_type: ScalarTypeName,
    device_id: int,
    max_regs_32bit: int,
    cells_per_block: int | None,
    min_blocks_per_sm: int | None,
    strategy: ExecutionStrategy | None,
    subwarp_size: int | None,
    compile_options: CompileOptions | None,
    warn_on_spills: bool,
    plan_override: LaunchPlan | None = None,
) -> MatrixFreeOperator:
    scalar_bits = 32 if scalar_type == "float32" else 64
    dev_info = get_device_info(device_id)
    plan = (
        plan_override
        if plan_override is not None
        else select_launch_plan(
            ir,
            scalar_bits=scalar_bits,
            device_info=dev_info,
            max_regs_32bit=max_regs_32bit,
            strategy_override=strategy,
            subwarp_size_override=subwarp_size,
        )
    )
    sf_plan: SumFactPlan | None = None
    if ir.integral_type in ("exterior_facet", "interior_facet"):
        source, actual_block, actual_cpb, actual_layout = generate_facet_cuda_source(
            ir,
            plan,
            scalar_type=scalar_type,
        )
    else:
        if plan.strategy in (
            ExecutionStrategy.BLOCK_3D_SUMFACT,
            ExecutionStrategy.BLOCK_2D_ZSWEEP_SUMFACT,
        ):
            sf_plan = plan_sum_factorization(ir)
            if sf_plan is None:
                raise ValueError(
                    f"Strategy {plan.strategy.value!r} requires a tensor-product element "
                    f"compatible with sum-factorization (cell={ir.cell_type.name})."
                )
            source, actual_block, actual_cpb, actual_layout = generate_tensor_cuda_source(
                ir,
                sf_plan,
                plan,
                scalar_type=scalar_type,
                cells_per_block_override=cells_per_block,
                min_blocks_per_sm_override=min_blocks_per_sm,
            )
        else:
            source, actual_block, actual_cpb, actual_layout = generate_simplex_cuda_source(
                ir,
                plan,
                scalar_type=scalar_type,
                cells_per_block_override=cells_per_block,
                min_blocks_per_sm_override=min_blocks_per_sm,
            )
    threads_per_block = actual_block[0] * actual_block[1] * actual_block[2]
    compiled = compile_cuda_kernel(
        source,
        ir.name,
        options=compile_options,
        device_id=device_id,
        block_size=threads_per_block,
        warn_on_spills=warn_on_spills,
    )
    return MatrixFreeOperator(
        form_spec=spec,
        ir=ir,
        plan=plan,
        source=source,
        compiled=compiled,
        scalar_type=scalar_type,
        block_dim=actual_block,
        cells_per_block=actual_cpb,
        dofmap_layout=actual_layout,
        device_id=device_id,
        sum_factorization=sf_plan,
        num_qdata_slots=ir.num_qdata_slots,
        qdata_layout=ir.qdata_layout if ir.num_qdata_slots > 0 else None,
    )


def _compile_single_integral(
    spec: FormSpec,
    integral_index: int,
    *,
    scalar_type: ScalarTypeName,
    device_id: int,
    max_regs_32bit: int,
    cells_per_block: int | None,
    min_blocks_per_sm: int | None,
    strategy: ExecutionStrategy | None,
    subwarp_size: int | None,
    compile_options: CompileOptions | None,
    warn_on_spills: bool,
    kernel_name: str | None,
    cache_jacobian_data: bool = False,
    use_active_cells: bool = False,
) -> MatrixFreeOperator:
    from dataclasses import replace

    scalar_bits = 32 if scalar_type == "float32" else 64
    ir = lower_integral_to_ir(
        spec,
        integral_index=integral_index,
        name=kernel_name,
        scalar_bytes=scalar_bits // 8,
    )
    if use_active_cells and ir.integral_type == "cell" and ir.subdomain_id == "everywhere":
        ir = replace(ir, name=f"{ir.name}_sub", use_active_cells=True)
    if cache_jacobian_data and ir.mode == "action" and ir.integral_type == "cell":
        split = split_jacobian_qdata(ir)
        if split is not None:
            dev_info = get_device_info(device_id)
            action_plan = select_launch_plan(
                split.action_ir,
                scalar_bits=scalar_bits,
                device_info=dev_info,
                max_regs_32bit=max_regs_32bit,
                strategy_override=strategy,
                subwarp_size_override=subwarp_size,
            )
            qd_layout = (
                QDataLayout.CELL_SOA
                if action_plan.strategy == ExecutionStrategy.ONE_THREAD_PER_CELL
                else QDataLayout.QPOINT_SOA
            )
            split = with_qdata_layout(split, qd_layout)
            setup_op = _compile_ir_to_operator(
                spec,
                split.setup_ir,
                scalar_type=scalar_type,
                device_id=device_id,
                max_regs_32bit=max_regs_32bit,
                cells_per_block=None,
                min_blocks_per_sm=None,
                strategy=None,
                subwarp_size=None,
                compile_options=compile_options,
                warn_on_spills=warn_on_spills,
            )
            action_op = _compile_ir_to_operator(
                spec,
                split.action_ir,
                scalar_type=scalar_type,
                device_id=device_id,
                max_regs_32bit=max_regs_32bit,
                cells_per_block=cells_per_block,
                min_blocks_per_sm=min_blocks_per_sm,
                strategy=strategy,
                subwarp_size=subwarp_size,
                compile_options=compile_options,
                warn_on_spills=warn_on_spills,
                plan_override=action_plan,
            )
            action_op.qdata_setup_op = setup_op
            return action_op

    return _compile_ir_to_operator(
        spec,
        ir,
        scalar_type=scalar_type,
        device_id=device_id,
        max_regs_32bit=max_regs_32bit,
        cells_per_block=cells_per_block,
        min_blocks_per_sm=min_blocks_per_sm,
        strategy=strategy,
        subwarp_size=subwarp_size,
        compile_options=compile_options,
        warn_on_spills=warn_on_spills,
    )


def compile_form(
    form: ufl.Form,
    *,
    mode: FormMode = "action",
    action_coefficient: ufl.Coefficient | None = None,
    scalar_type: ScalarTypeName = "float64",
    device_id: int = 0,
    max_regs_32bit: int | None = None,
    cells_per_block: int | None = None,
    min_blocks_per_sm: int | None = None,
    strategy: ExecutionStrategy | None = None,
    subwarp_size: int | None = None,
    compile_options: CompileOptions | None = None,
    warn_on_spills: bool | None = None,
    kernel_name: str | None = None,
    cache_jacobian_data: bool = False,
    use_active_cells: bool = False,
) -> MatrixFreeOperator:
    """Compile a UFL variational form (single or multi-integral) into a ``MatrixFreeOperator``.

    When ``max_regs_32bit`` or ``warn_on_spills`` are ``None``, their values are read from
    ``compile_options`` (defaulting to ``64`` and ``True`` respectively).
    """
    opts = compile_options or CompileOptions()
    effective_max_regs = opts.max_regs_32bit if max_regs_32bit is None else max_regs_32bit
    effective_warn = opts.warn_on_spills if warn_on_spills is None else warn_on_spills
    spec = analyze_form(form, mode=mode, action_coefficient=action_coefficient)
    ops = [
        _compile_single_integral(
            spec,
            idx,
            scalar_type=scalar_type,
            device_id=device_id,
            max_regs_32bit=effective_max_regs,
            cells_per_block=cells_per_block,
            min_blocks_per_sm=min_blocks_per_sm,
            strategy=strategy,
            subwarp_size=subwarp_size,
            compile_options=opts,
            warn_on_spills=effective_warn,
            kernel_name=kernel_name if idx == 0 else None,
            cache_jacobian_data=cache_jacobian_data,
            use_active_cells=use_active_cells,
        )
        for idx in range(len(spec.integrals))
    ]
    primary = ops[0]
    if len(ops) > 1:
        primary.extra_operators = tuple(ops[1:])
    return primary
