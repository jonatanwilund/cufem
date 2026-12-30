"""GPU-resident Point-Block Jacobi preconditioner (PETSc PCPYTHON) for coupled vector PDEs."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import ufl

from cufem.cufc.codegen.cuda_emitter import ScalarTypeName, cpp_scalar_type
from cufem.cufc.jit.introspection import KernelStats, _import_cuda_core
from cufem.cufc.jit.nvrtc_backend import CompileOptions, compile_cuda_kernel
from cufem.petsc._halo import HaloExchange
from cufem.petsc.vec_interop import (
    _import_petsc,
    collect_operator_kernel_stats,
    get_petsc_stream,
    mpi_compile_guard,
    petsc_scalar_type,
    validate_cuda_vec,
)
from cufem.runtime.mesh_gpu import MeshGPU
from cufem.runtime.operator import BoundOperator, MatrixFreeOperator, compile_form


def _invert_block_size(block_size: int, scalar_type: ScalarTypeName) -> int:
    """Choose threads/block for zero-spill SoA ``__shared__`` Gauss-Jordan block inversion."""
    if block_size <= 1:
        return 256
    scalar_bytes = 4 if scalar_type == "float32" else 8
    bytes_per_thread = 2 * block_size * block_size * scalar_bytes
    for tpb in (128, 64, 32):
        if bytes_per_thread * tpb <= 32768:
            return tpb
    tpb = 49152 // bytes_per_thread
    if tpb < 1:
        raise ValueError(
            f"BlockJacobiPC block_size={block_size} ({scalar_type}) requires "
            f"{bytes_per_thread} B/thread of __shared__ memory, exceeding CUDA's 49152 B limit."
        )
    return tpb


def _generate_block_jacobi_kernels(block_size: int, scalar_type: ScalarTypeName) -> str:
    """Emit batched zero-spill GPU Gauss-Jordan invert and matvec kernels for ``B x B`` blocks."""
    ctype = cpp_scalar_type(scalar_type)
    zero = "0.0f" if scalar_type == "float32" else "0.0"
    one = "1.0f" if scalar_type == "float32" else "1.0"
    eps = "1e-20f" if scalar_type == "float32" else "1e-30"
    fabs_fn = "fabsf" if scalar_type == "float32" else "fabs"
    B = block_size
    inv_tpb = _invert_block_size(B, scalar_type)

    if B == 1:
        inv_kernel = f"""
extern "C" __global__ void __launch_bounds__({inv_tpb})
cufc_invert_nodal_blocks_b1(
    int n_scalar,
    {ctype}* __restrict__ blocks
) {{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_scalar) return;
    const {ctype} d = blocks[i];
    blocks[i] = ({fabs_fn}(d) > {eps}) ? ({one} / d) : {one};
}}
"""
    else:
        smem_elems = B * B * inv_tpb
        inv_kernel = f"""
extern "C" __global__ void __launch_bounds__({inv_tpb})
cufc_invert_nodal_blocks_b{B}(
    int n_scalar,
    {ctype}* __restrict__ blocks
) {{
    const int tid = threadIdx.x;
    const int i = blockIdx.x * {inv_tpb} + tid;
    if (i >= n_scalar) return;
    {ctype}* blk = blocks + i * {B * B};

    // Bank-conflict-free SoA shared layout: each thread owns lane `tid` exclusively (no syncs).
    __shared__ {ctype} s_A[{smem_elems}];
    __shared__ {ctype} s_Inv[{smem_elems}];
    #pragma unroll
    for (int r = 0; r < {B}; ++r) {{
        #pragma unroll
        for (int c = 0; c < {B}; ++c) {{
            const int idx = (r * {B} + c) * {inv_tpb} + tid;
            s_A[idx] = blk[r * {B} + c];
            s_Inv[idx] = (r == c) ? {one} : {zero};
        }}
    }}

    // Gauss-Jordan elimination with partial pivoting (handles non-symmetric / indefinite blocks)
    for (int k = 0; k < {B}; ++k) {{
        int piv = k;
        {ctype} max_val = {fabs_fn}(s_A[(k * {B} + k) * {inv_tpb} + tid]);
        for (int r = k + 1; r < {B}; ++r) {{
            const {ctype} v = {fabs_fn}(s_A[(r * {B} + k) * {inv_tpb} + tid]);
            if (v > max_val) {{
                max_val = v;
                piv = r;
            }}
        }}
        if (max_val < {eps}) {{
            // Singular block fallback: safe diagonal inverse
            #pragma unroll
            for (int r = 0; r < {B}; ++r) {{
                const {ctype} d = blk[r * {B} + r];
                const {ctype} inv_d = ({fabs_fn}(d) > {eps}) ? ({one} / d) : {one};
                #pragma unroll
                for (int c = 0; c < {B}; ++c) {{
                    blk[r * {B} + c] = (r == c) ? inv_d : {zero};
                }}
            }}
            return;
        }}
        if (piv != k) {{
            #pragma unroll
            for (int c = 0; c < {B}; ++c) {{
                const int ik = (k * {B} + c) * {inv_tpb} + tid;
                const int ip = (piv * {B} + c) * {inv_tpb} + tid;
                const {ctype} ta = s_A[ik]; s_A[ik] = s_A[ip]; s_A[ip] = ta;
                const {ctype} ti = s_Inv[ik]; s_Inv[ik] = s_Inv[ip]; s_Inv[ip] = ti;
            }}
        }}
        const {ctype} inv_p = {one} / s_A[(k * {B} + k) * {inv_tpb} + tid];
        #pragma unroll
        for (int c = 0; c < {B}; ++c) {{
            const int ik = (k * {B} + c) * {inv_tpb} + tid;
            s_A[ik] *= inv_p;
            s_Inv[ik] *= inv_p;
        }}
        for (int r = 0; r < {B}; ++r) {{
            if (r == k) continue;
            const {ctype} factor = s_A[(r * {B} + k) * {inv_tpb} + tid];
            #pragma unroll
            for (int c = 0; c < {B}; ++c) {{
                const int ir = (r * {B} + c) * {inv_tpb} + tid;
                const int ik = (k * {B} + c) * {inv_tpb} + tid;
                s_A[ir] = fma(-factor, s_A[ik], s_A[ir]);
                s_Inv[ir] = fma(-factor, s_Inv[ik], s_Inv[ir]);
            }}
        }}
    }}

    #pragma unroll
    for (int r = 0; r < {B}; ++r) {{
        #pragma unroll
        for (int c = 0; c < {B}; ++c) {{
            blk[r * {B} + c] = s_Inv[(r * {B} + c) * {inv_tpb} + tid];
        }}
    }}
}}
"""

    return f"""{inv_kernel}
extern "C" __global__ void __launch_bounds__(256)
cufc_apply_nodal_blocks_b{B}(
    int n_scalar,
    const {ctype}* __restrict__ inv_blocks,
    const {ctype}* __restrict__ x,
    {ctype}* __restrict__ y
) {{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_scalar) return;
    const {ctype}* blk = inv_blocks + i * {B * B};
    const {ctype}* xi = x + i * {B};
    {ctype}* yi = y + i * {B};

    {ctype} xv[{B}];
    #pragma unroll
    for (int c = 0; c < {B}; ++c) {{
        xv[c] = xi[c];
    }}
    #pragma unroll
    for (int r = 0; r < {B}; ++r) {{
        {ctype} acc = {zero};
        #pragma unroll
        for (int c = 0; c < {B}; ++c) {{
            acc = fma(blk[r * {B} + c], xv[c], acc);
        }}
        yi[r] = acc;
    }}
}}
""".lstrip()


class _BlockJacobiContext:
    def __init__(self, owner: BlockJacobiPC) -> None:
        self._owner = owner

    def setUp(self, pc: Any) -> None:  # noqa: N802
        self._owner._setup(pc)

    def apply(self, pc: Any, x: Any, y: Any) -> None:
        self._owner._apply(x, y)


class BlockJacobiPC:
    """100% GPU-resident Point-Block Jacobi PETSc ``PCPYTHON`` for coupled vector PDEs.

    Assembles the exact ``b x b`` nodal diagonal blocks ``D_i`` of a bilinear/Jacobian
    form via ``mode="block_diagonal"``, inverts every block in-place on GPU using
    partial-pivoting Gauss-Jordan elimination, and applies ``y_i = D_i^{-1} x_i`` with
    zero host-device transfers. Automatically tracks PETSc's ``Mat.stateGet()`` so
    blocks are recomputed only when the operator or nonlinear state changes.
    """

    def __init__(
        self,
        bilinear_form: ufl.Form,
        mesh: MeshGPU,
        *,
        comm: Any | None = None,
        halo: HaloExchange | None = None,
        coeff_buffers: dict[int, Any] | None = None,
        coeff_dofmaps: dict[int, Any] | None = None,
        constants_buffer: Any | None = None,
        state_vec_getter: Callable[[], tuple[int, Any]] | None = None,
        dynamic_vecs_getter: Callable[[], dict[int, Any]] | None = None,
        compile_options: CompileOptions | None = None,
    ) -> None:
        scalar_type = petsc_scalar_type()
        if mesh.scalar_type != scalar_type:
            raise ValueError(
                f"MeshGPU scalar_type={mesh.scalar_type!r} does not match "
                f"PETSc ScalarType={scalar_type!r}."
            )
        opts = compile_options or CompileOptions()
        self.mesh = mesh
        self.block_size = mesh.block_size
        self.scalar_type = scalar_type
        self.comm = comm
        self._halo = halo
        self._stream = get_petsc_stream()
        self._state_vec_getter = state_vec_getter
        self._dynamic_vecs_getter = dynamic_vecs_getter

        def _compile_bdiag() -> MatrixFreeOperator:
            return compile_form(
                bilinear_form,
                mode="block_diagonal",
                scalar_type=scalar_type,
                device_id=mesh.device_id,
                compile_options=opts,
            )

        self.block_diag_op: MatrixFreeOperator = (
            mpi_compile_guard(self.comm, _compile_bdiag)
            if self.comm is not None
            else _compile_bdiag()
        )

        # Map original-form or pre-mapped coefficient buffers/dofmaps
        self._coeff_bufs = dict(coeff_buffers) if coeff_buffers else {}
        self._coeff_dms = dict(coeff_dofmaps) if coeff_dofmaps else {}
        self._constants_buf = constants_buffer
        self._bound_bdiag: BoundOperator | None = None

        # Allocate persistent GPU block-diagonal buffer: owned (MPI) or total scalar DOFs
        b = self.block_size
        n_sc_owned = mesh.num_owned_scalar_dofs
        self._n_scalar = n_sc_owned
        self._blocks_owned_vec: Any | None = None
        self._blocks_local_vec: Any | None = None
        self._block_scatter: Any | None = None
        self._d_blocks: Any | None = None
        if halo is not None:
            (
                self._blocks_owned_vec,
                self._blocks_local_vec,
                self._block_scatter,
            ) = halo.create_block_scatter(b * b)
        else:
            self._d_blocks = mesh.device.allocate(
                n_sc_owned * b * b * mesh.dtype.itemsize, stream=self._stream
            )

        # Compile batched invert & apply kernels
        inv_tpb = _invert_block_size(b, scalar_type)
        src = _generate_block_jacobi_kernels(b, scalar_type)

        def _compile_inv() -> Any:
            return compile_cuda_kernel(
                src,
                f"cufc_invert_nodal_blocks_b{b}",
                options=opts,
                device_id=mesh.device_id,
                block_size=inv_tpb,
            )

        def _compile_app() -> Any:
            return compile_cuda_kernel(
                src,
                f"cufc_apply_nodal_blocks_b{b}",
                options=opts,
                device_id=mesh.device_id,
                block_size=256,
            )

        self._invert_ker = (
            mpi_compile_guard(self.comm, _compile_inv) if self.comm is not None else _compile_inv()
        )
        self._apply_ker = (
            mpi_compile_guard(self.comm, _compile_app) if self.comm is not None else _compile_app()
        )
        self._inv_cfg = self._invert_ker.get_launch_config(
            (n_sc_owned + inv_tpb - 1) // inv_tpb, inv_tpb
        )
        self._app_cfg = self._apply_ker.get_launch_config((n_sc_owned + 255) // 256, 256)
        self._n_sc_arg = np.int32(n_sc_owned)
        self._cc = _import_cuda_core()
        self._last_mat_state: int = -1
        self._inv_scale: float = 1.0
        self._ctx = _BlockJacobiContext(self)
        self._closed = False

    def attach(self, pc: Any) -> None:
        """Configure a PETSc ``PC`` to use this GPU Point-Block Jacobi preconditioner."""
        PETSc = _import_petsc()
        pc.setType(PETSc.PC.Type.PYTHON)
        pc.setPythonContext(self._ctx)

    def invalidate(self) -> None:
        """Force rebinding and recomputation of nodal inverse blocks on next ``PCSetUp``."""
        self._bound_bdiag = None
        self._last_mat_state = -1

    def _resolve_dynamic_vecs(self) -> dict[int, Any]:
        if self._dynamic_vecs_getter is not None:
            return self._dynamic_vecs_getter()
        if self._state_vec_getter is not None:
            st_idx, u_vec = self._state_vec_getter()
            return {st_idx: u_vec}
        return {}

    def _get_bound(self) -> BoundOperator:
        if self._bound_bdiag is None:
            dyn = tuple(sorted(self._resolve_dynamic_vecs().keys()))
            self._bound_bdiag = self.block_diag_op.bind(
                self.mesh,
                coeff_buffers=self._coeff_bufs,
                coeff_dofmaps=self._coeff_dms or None,
                constants_buffer=self._constants_buf,
                apply_bc_identity=(self._halo is None),
                dynamic_coeff_indices=dyn,
            )
        return self._bound_bdiag

    def _setup(self, pc: Any) -> None:
        _, pmat = pc.getOperators()
        state = int(pmat.stateGet())
        if state == self._last_mat_state:
            return

        bound = self._get_bound()
        dyn_vecs = self._resolve_dynamic_vecs()

        def _launch_bdiag(y_ptr: Any) -> None:
            if dyn_vecs:
                handles: list[tuple[int, Any, Any]] = []
                try:
                    for idx, vec in dyn_vecs.items():
                        handles.append((idx, vec, vec.getCUDAHandle("r")))
                    cptrs = {idx: int(h) for idx, _, h in handles}
                    bound.launch(
                        self._stream,
                        y_ptr=y_ptr,
                        coeff_ptrs=cptrs,
                        zero_output=True,
                    )
                finally:
                    for _, vec, h in reversed(handles):
                        vec.restoreCUDAHandle(h, "r")
            else:
                bound.launch(self._stream, y_ptr=y_ptr, zero_output=True)

        if self._halo is not None:
            PETSc = _import_petsc()
            assert self._blocks_local_vec is not None
            assert self._blocks_owned_vec is not None
            assert self._block_scatter is not None
            hl = self._blocks_local_vec.getCUDAHandle("w")
            try:
                _launch_bdiag(int(hl))
            finally:
                self._blocks_local_vec.restoreCUDAHandle(hl, "w")

            self._blocks_owned_vec.zeroEntries()
            self._block_scatter.scatter(
                self._blocks_local_vec,
                self._blocks_owned_vec,
                PETSc.InsertMode.ADD_VALUES,
                PETSc.ScatterMode.REVERSE,
            )
            if self._n_scalar > 0:
                ho = self._blocks_owned_vec.getCUDAHandle("rw")
                try:
                    if (
                        self.mesh.d_bc_mask is not None
                        and self.mesh.d_owned_bc_indices is not None
                        and self.mesh.num_owned_bc_dofs > 0
                    ):
                        n_bc = self.mesh.num_owned_bc_dofs
                        bc_ker = self.block_diag_op._get_bc_helper("block_diagonal")
                        bc_grid = (n_bc + 255) // 256
                        bc_ker.launch(
                            self._stream,
                            bc_grid,
                            256,
                            np.int32(n_bc),
                            np.int32(self.block_size),
                            self.mesh.d_owned_bc_indices,
                            np.uint64(int(ho)),
                        )
                    self._cc.launch(
                        self._stream,
                        self._inv_cfg,
                        self._invert_ker.kernel,
                        self._n_sc_arg,
                        np.uint64(int(ho)),
                    )
                finally:
                    self._blocks_owned_vec.restoreCUDAHandle(ho, "rw")
        else:
            _launch_bdiag(self._d_blocks)
            self._cc.launch(
                self._stream,
                self._inv_cfg,
                self._invert_ker.kernel,
                self._n_sc_arg,
                self._d_blocks,
            )
        self._last_mat_state = state

    def _apply(self, x: Any, y: Any) -> None:
        validate_cuda_vec(x)
        validate_cuda_vec(y)
        if self._n_scalar == 0:
            return
        if self._blocks_owned_vec is not None:
            hb = self._blocks_owned_vec.getCUDAHandle("r")
            hx = x.getCUDAHandle("r")
            hy = y.getCUDAHandle("w")
            try:
                self._cc.launch(
                    self._stream,
                    self._app_cfg,
                    self._apply_ker.kernel,
                    self._n_sc_arg,
                    np.uint64(int(hb)),
                    np.uint64(int(hx)),
                    np.uint64(int(hy)),
                )
            finally:
                y.restoreCUDAHandle(hy, "w")
                x.restoreCUDAHandle(hx, "r")
                self._blocks_owned_vec.restoreCUDAHandle(hb, "r")
        else:
            hx = x.getCUDAHandle("r")
            hy = y.getCUDAHandle("w")
            try:
                self._cc.launch(
                    self._stream,
                    self._app_cfg,
                    self._apply_ker.kernel,
                    self._n_sc_arg,
                    self._d_blocks,
                    np.uint64(int(hx)),
                    np.uint64(int(hy)),
                )
            finally:
                y.restoreCUDAHandle(hy, "w")
                x.restoreCUDAHandle(hx, "r")
        if self._inv_scale != 1.0:
            y.scale(self._inv_scale)

    def kernel_stats(self) -> dict[str, KernelStats]:
        """Return compiled ``KernelStats`` for block-diagonal assembly, invert, and apply."""
        stats: dict[str, KernelStats] = collect_operator_kernel_stats(
            "block_diag_asm", self.block_diag_op
        )
        stats["block_diag_inv"] = self._invert_ker.stats
        stats["block_diag_apply"] = self._apply_ker.stats
        return stats

    def close(self) -> None:
        """Idempotently release GPU buffers and MPI scatters owned by this preconditioner."""
        if self._closed:
            return
        self._closed = True
        if self._block_scatter is not None:
            self._block_scatter.destroy()
            self._block_scatter = None
        if self._blocks_owned_vec is not None:
            self._blocks_owned_vec.destroy()
            self._blocks_owned_vec = None
        if self._blocks_local_vec is not None:
            self._blocks_local_vec.destroy()
            self._blocks_local_vec = None
        if self._d_blocks is not None:
            self._d_blocks.close()
            self._d_blocks = None

    def __enter__(self) -> BlockJacobiPC:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
