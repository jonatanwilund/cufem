"""Zero-copy GPU interoperability between PETSc VECCUDA vectors and cuda.core Buffers."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from cufem.cufc.codegen.cuda_emitter import ScalarTypeName
from cufem.cufc.jit.introspection import _import_cuda_core, _import_cuda_driver
from cufem.cufc.jit.nvrtc_backend import (
    compile_cuda_kernel,
    preload_cubin_cache,
    record_compiled_cubins,
    register_kernel_cache_clear_hook,
)

AccessMode = Literal["r", "w", "rw"]

_PETSC_MOD: Any | None = None
_PETSC_SCALAR_TYPE: ScalarTypeName | None = None
_PETSC_SCALAR_ITEMSIZE: int | None = None
_STRIDE_MINMAX_KERNELS: dict[tuple[int, ScalarTypeName], Any] = {}
register_kernel_cache_clear_hook(_STRIDE_MINMAX_KERNELS.clear)


def _import_petsc() -> Any:
    global _PETSC_MOD
    if _PETSC_MOD is not None:
        return _PETSC_MOD
    try:
        from petsc4py import PETSc
    except ImportError as exc:
        raise ImportError(
            "petsc4py is not installed. Link it against a CUDA-enabled PETSc build, e.g.:\n"
            "  PETSC_DIR=/path/to/petsc PETSC_ARCH=arch-linux-c-opt "
            "uv pip install /path/to/petsc/src/binding/petsc4py"
        ) from exc
    _PETSC_MOD = PETSc
    return PETSc


def petsc_scalar_type() -> ScalarTypeName:
    """Return the cufc scalar type name matching PETSc's compiled ``PetscScalar`` precision."""
    global _PETSC_SCALAR_TYPE, _PETSC_SCALAR_ITEMSIZE
    if _PETSC_SCALAR_TYPE is not None:
        return _PETSC_SCALAR_TYPE
    PETSc = _import_petsc()
    dt = np.dtype(PETSc.ScalarType)
    _PETSC_SCALAR_ITEMSIZE = int(dt.itemsize)
    if dt == np.dtype(np.float64):
        _PETSC_SCALAR_TYPE = "float64"
        return "float64"
    if dt == np.dtype(np.float32):
        _PETSC_SCALAR_TYPE = "float32"
        return "float32"
    raise NotImplementedError(f"Unsupported PETSc.ScalarType for cufc: {dt!r}")


def petsc_scalar_itemsize() -> int:
    """Return cached byte size of ``PetscScalar`` (4 or 8)."""
    if _PETSC_SCALAR_ITEMSIZE is None:
        petsc_scalar_type()
    assert _PETSC_SCALAR_ITEMSIZE is not None
    return _PETSC_SCALAR_ITEMSIZE


def comm_size(comm: Any | None) -> int:
    """Return MPI communicator size for either ``petsc4py`` or ``mpi4py`` communicators."""
    if comm is None:
        return 1
    if hasattr(comm, "getSize"):
        return int(comm.getSize())
    if hasattr(comm, "size"):
        return int(comm.size)
    if hasattr(comm, "Get_size"):
        return int(comm.Get_size())
    return 1


def _comm_local_rank(comm: Any | None) -> int:
    if comm is None:
        return 0
    mpi_comm = comm.tompi4py() if hasattr(comm, "tompi4py") else comm
    if hasattr(mpi_comm, "Split_type"):
        try:
            from mpi4py import MPI

            shm = mpi_comm.Split_type(MPI.COMM_TYPE_SHARED)
            try:
                return int(shm.rank)
            finally:
                shm.Free()
        except Exception:
            pass
    if hasattr(comm, "getRank"):
        return int(comm.getRank())
    if hasattr(comm, "rank"):
        return int(comm.rank)
    if hasattr(comm, "Get_rank"):
        return int(comm.Get_rank())
    return 0


def petsc_cuda_device_id() -> int | None:
    """Return PETSc's active CUDA device ordinal if initialized, else ``None``."""
    try:
        PETSc = _import_petsc()
        dctx = PETSc.DeviceContext.getCurrent()
        dev = dctx.getDevice()
        if str(dev.getDeviceType()).lower() == "cuda":
            return int(dev.getDeviceId())
    except Exception:
        pass
    return None


def cuda_pointer_device_id(ptr: int) -> int | None:
    """Return the CUDA device ordinal owning ``ptr``, or ``None`` if unavailable."""
    try:
        cu = _import_cuda_driver()
        err, dev = cu.cuPointerGetAttribute(
            cu.CUpointer_attribute.CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, int(ptr)
        )
        if int(err) == 0:
            return int(dev)
    except Exception:
        pass
    return None


def verify_cuda_vec_device(
    vec: Any,
    expected_device_id: int,
    *,
    label: str = "VECCUDA",
) -> None:
    """Raise ``RuntimeError`` if a PETSc ``VECCUDA`` vector resides on the wrong GPU."""
    validate_cuda_vec(vec)
    handle = vec.getCUDAHandle("r")
    try:
        ptr_dev = cuda_pointer_device_id(int(handle))
    finally:
        vec.restoreCUDAHandle(handle, "r")
    if ptr_dev is not None and ptr_dev != expected_device_id:
        raise RuntimeError(
            f"CUDA device mismatch: {label} lives on GPU {ptr_dev}, "
            f"but MeshGPU is on GPU {expected_device_id}. "
            "Use resolve_device_id(comm) or set per-rank CUDA_VISIBLE_DEVICES."
        )


def resolve_device_id(comm: Any | None = None, device_id: int | None = None) -> int:
    """Resolve target CUDA device ID, matching PETSc's CUDA device or local MPI rank."""
    if device_id is not None:
        return int(device_id)
    petsc_dev = petsc_cuda_device_id()
    if petsc_dev is not None:
        return petsc_dev
    try:
        cc = _import_cuda_core()
        num_gpus = int(cc.system.get_num_devices())
    except Exception:
        return 0
    if num_gpus <= 1:
        return 0
    if comm_size(comm) > 1:
        return _comm_local_rank(comm) % num_gpus
    try:
        cu = _import_cuda_driver()
        err, dev = cu.cuCtxGetDevice()
        if int(err) == 0:
            return int(dev)
    except Exception:
        pass
    return 0


def is_petsc_cuda_vec(obj: Any) -> bool:
    """Return True if ``obj`` looks like a PETSc ``VECCUDA`` vector."""
    return hasattr(obj, "getCUDAHandle") and hasattr(obj, "getLocalSize")


def is_cuda_buffer(obj: Any) -> bool:
    """Return True if ``obj`` looks like a ``cuda.core.Buffer`` device buffer."""
    if is_petsc_cuda_vec(obj) or hasattr(obj, "getType"):
        return False
    return hasattr(obj, "handle") and hasattr(obj, "size")


def copy_value_to_device_buffer(
    dst_buf: Any,
    value: Any,
    *,
    dtype: Any,
    stream: Any,
    label: str = "coefficient",
) -> None:
    """Copy a host array, ``cuda.core.Buffer``, or PETSc ``VECCUDA`` into ``dst_buf``."""
    if is_petsc_cuda_vec(value):
        validate_cuda_vec(value)
        with petsc_vec_buffer(value, "r") as d_src:
            if int(d_src.size) != int(dst_buf.size):
                raise ValueError(
                    f"{label} PETSc Vec size ({int(d_src.size)} bytes) does not match "
                    f"target buffer ({int(dst_buf.size)} bytes)."
                )
            dst_buf.copy_from(d_src, stream=stream)
        return
    if is_cuda_buffer(value):
        if int(value.size) != int(dst_buf.size):
            raise ValueError(
                f"{label} GPU buffer size ({int(value.size)} bytes) does not match "
                f"target buffer ({int(dst_buf.size)} bytes)."
            )
        dst_buf.copy_from(value, stream=stream)
        return
    host = np.ascontiguousarray(value, dtype=dtype)
    if host.nbytes != int(dst_buf.size):
        raise ValueError(
            f"{label} array size ({host.nbytes} bytes) does not match "
            f"GPU buffer ({int(dst_buf.size)} bytes)."
        )
    cc = _import_cuda_core()
    hbuf = cc.Buffer.from_handle(host.ctypes.data, host.nbytes, owner=host)
    dst_buf.copy_from(hbuf, stream=stream)


def collect_operator_kernel_stats(prefix: str, op: Any | None) -> dict[str, Any]:
    """Collect ``KernelStats`` for ``op``, its ``extra_operators``, and ``qdata_setup_op``."""
    if op is None:
        return {}
    stats: dict[str, Any] = {prefix: op.compiled.stats}
    qsetup = getattr(op, "qdata_setup_op", None)
    if qsetup is not None:
        stats[f"{prefix}_qdata_setup"] = qsetup.compiled.stats
    for idx, extra in enumerate(getattr(op, "extra_operators", ())):
        stats[f"{prefix}_extra_{idx}"] = extra.compiled.stats
        eq = getattr(extra, "qdata_setup_op", None)
        if eq is not None:
            stats[f"{prefix}_extra_{idx}_qdata_setup"] = eq.compiled.stats
    return stats


def validate_cuda_vec(vec: Any) -> None:
    """Raise ``TypeError`` if ``vec`` is not a GPU-resident PETSc ``VECCUDA`` vector."""
    vec_type = str(vec.getType())
    if "cuda" not in vec_type:
        raise TypeError(
            f"Expected a GPU-resident VECCUDA PETSc Vec, got type {vec_type!r}. "
            "Configure PETSc with `-vec_type cuda` or `vec.setType(PETSc.Vec.Type.CUDA)`."
        )


def get_petsc_stream() -> Any:
    """Return the ``cuda.core`` stream matching PETSc's default CUDA execution stream."""
    cc = _import_cuda_core()
    return cc.LEGACY_DEFAULT_STREAM


def create_cuda_vec(
    local_size: int,
    *,
    global_size: int | None = None,
    comm: Any | None = None,
    block_size: int = 1,
) -> Any:
    """Create and allocate a GPU-resident PETSc ``VECCUDA`` vector."""
    PETSc = _import_petsc()
    vec_comm = comm if comm is not None else PETSc.COMM_SELF
    vec = PETSc.Vec().create(comm=vec_comm)
    vec.setType(PETSc.Vec.Type.CUDA)
    vec.setSizes((local_size, global_size), bsize=block_size)
    vec.setUp()
    return vec


@contextmanager
def petsc_vec_buffer(vec: Any, mode: AccessMode = "r") -> Iterator[Any]:
    """Yield a zero-copy ``cuda.core.Buffer`` pointing directly into a PETSc ``VECCUDA`` vector.

    Uses ``Vec.getCUDAHandle`` / ``Vec.restoreCUDAHandle`` (thin wrappers over PETSc's
    ``VecCUDAGetArrayRead``, ``VecCUDAGetArrayWrite``, and ``VecCUDAGetArray``), so PETSc's
    internal GPU offload state stays strictly up to date with zero host-device copies.
    """
    validate_cuda_vec(vec)
    cc = _import_cuda_core()
    nbytes = int(vec.getLocalSize()) * petsc_scalar_itemsize()

    handle = vec.getCUDAHandle(mode)
    buf = cc.Buffer.from_handle(int(handle), nbytes)
    try:
        yield buf
    finally:
        buf.close()
        vec.restoreCUDAHandle(handle, mode)


def set_pc_jacobi_fix_diagonal(pc: Any, fix: bool = False) -> None:
    """Disable PETSc ``PCJACOBI``'s host-side ``fixdiagonal`` check to prevent PCIe copies.

    PETSc's default ``PCJacobiSetFixDiagonal(pc, PETSC_TRUE)`` inspects the diagonal vector
    on the host during every ``PCSetUp``, forcing a GPU->CPU copy followed by a CPU->GPU
    copy on the first ``PCApply``. Passing ``fix=False`` keeps ``PCJACOBI`` 100% GPU-resident.
    """
    PETSc = _import_petsc()
    prefix = pc.getOptionsPrefix() or ""
    key = f"{prefix}pc_jacobi_fixdiagonal"
    opts = PETSc.Options()
    had_prev = key in opts
    prev_val = opts[key] if had_prev else None
    opts[key] = "true" if fix else "false"
    try:
        pc.setFromOptions()
    finally:
        if had_prev:
            opts[key] = prev_val
        elif key in opts:
            del opts[key]


def is_cell_everywhere_form(form: Any) -> bool:
    """Return True if every integral in ``form`` is an untagged cell (``dx``) integral."""
    integrals = form.integrals()
    return bool(integrals) and all(
        ig.integral_type() == "cell" and ig.subdomain_id() == "everywhere" for ig in integrals
    )


def operator_total_flops(op: Any, mesh: Any) -> int:
    """Return analytical FLOP count across ``op`` and its extra sub-operators on ``mesh``."""
    total = 0
    for sub in (op, *op.extra_operators):
        n_ent = sum(n for n, _ in sub._resolve_entity_batches(mesh))
        total += n_ent * sub.ir.flops_per_cell
    return total


def orthonormalize_cuda_vecs(vecs: Sequence[Any], *, tol: float = 1e-12) -> list[Any]:
    """Return a Gram-Schmidt orthonormalized list of duplicated PETSc ``VECCUDA`` vectors."""
    ortho: list[Any] = []
    for raw in vecs:
        v = raw.duplicate()
        raw.copy(v)
        for q in ortho:
            alpha = v.dot(q)
            if alpha != 0.0:
                v.axpy(-alpha, q)
        nrm = float(v.norm())
        if nrm > tol:
            v.scale(1.0 / nrm)
            ortho.append(v)
        else:
            v.destroy()
    return ortho


def mpi_compile_guard[T](comm: Any | None, fn: Callable[[], T]) -> T:
    """Run ``fn`` on rank 0 first under MPI and broadcast compiled CUBIN bytes to all ranks.

    Avoids N-rank cold-cache storms, parallel-filesystem metadata contention, and enables
    single-compile reuse across multi-node runs even with node-local ``CUFEM_CACHE_DIR``.
    """
    if comm_size(comm) <= 1 or comm is None:
        return fn()

    mpi_comm = comm.tompi4py() if hasattr(comm, "tompi4py") else comm
    rank = int(mpi_comm.rank)
    err_msg: str | None = None
    result: T | None = None
    if rank == 0:
        try:
            with record_compiled_cubins() as recorded:
                result = fn()
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            mpi_comm.bcast((err_msg, None), root=0)
            raise
        mpi_comm.bcast((None, recorded), root=0)
        return result  # type: ignore[return-value]

    err_msg, recorded = mpi_comm.bcast(None, root=0)
    if err_msg is not None:
        raise RuntimeError(f"Rank 0 compilation failed: {err_msg}")
    if recorded:
        preload_cubin_cache(recorded)
    return fn()


def _generate_stride_minmax_source(scalar_type: ScalarTypeName) -> str:
    """Emit a single-pass GPU strided component min/max block-reduction kernel."""
    ctype = "float" if scalar_type == "float32" else "double"
    pos_inf = (
        "__int_as_float(0x7f800000)"
        if scalar_type == "float32"
        else "__longlong_as_double(0x7ff0000000000000LL)"
    )
    neg_inf = (
        "__int_as_float(0xff800000)"
        if scalar_type == "float32"
        else "__longlong_as_double(0xfff0000000000000LL)"
    )
    quiet_nan = (
        "__int_as_float(0x7fc00000)"
        if scalar_type == "float32"
        else "__longlong_as_double(0x7ff8000000000000LL)"
    )
    return f"""
template <int BS>
__device__ __forceinline__ void _cufc_reduce_fixed_bs(
    int n_nodes,
    const {ctype}* __restrict__ x,
    {ctype}* __restrict__ block_mins,
    {ctype}* __restrict__ block_maxs
) {{
    __shared__ {ctype} s_min[256];
    __shared__ {ctype} s_max[256];

    const int tid = threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const {ctype} pinf = {pos_inf};
    const {ctype} ninf = {neg_inf};
    const {ctype} qnan = {quiet_nan};

    {ctype} tmin[BS];
    {ctype} tmax[BS];
    unsigned int nan_mask = 0u;
    #pragma unroll
    for (int c = 0; c < BS; ++c) {{
        tmin[c] = pinf;
        tmax[c] = ninf;
    }}

    for (int node = blockIdx.x * blockDim.x + tid; node < n_nodes; node += stride) {{
        const long long base = static_cast<long long>(node) * BS;
        #pragma unroll
        for (int c = 0; c < BS; ++c) {{
            const {ctype} val = x[base + c];
            if (val != val) nan_mask |= (1u << c);
            if (val < tmin[c]) tmin[c] = val;
            if (val > tmax[c]) tmax[c] = val;
        }}
    }}

    #pragma unroll
    for (int c = 0; c < BS; ++c) {{
        const bool is_nan = (nan_mask & (1u << c)) != 0u;
        s_min[tid] = is_nan ? qnan : tmin[c];
        s_max[tid] = is_nan ? qnan : tmax[c];
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {{
            if (tid < off) {{
                const {ctype} vmin = s_min[tid + off];
                const {ctype} vmax = s_max[tid + off];
                if (vmin != vmin || vmin < s_min[tid]) s_min[tid] = vmin;
                if (vmax != vmax || vmax > s_max[tid]) s_max[tid] = vmax;
            }}
            __syncthreads();
        }}
        if (tid == 0) {{
            block_mins[static_cast<long long>(blockIdx.x) * BS + c] = s_min[0];
            block_maxs[static_cast<long long>(blockIdx.x) * BS + c] = s_max[0];
        }}
        __syncthreads();
    }}
}}

extern "C" __global__ void __launch_bounds__(256)
cufc_vec_stride_minmax(
    int n_nodes,
    int bs,
    const {ctype}* __restrict__ x,
    {ctype}* __restrict__ block_mins,
    {ctype}* __restrict__ block_maxs
) {{
    switch (bs) {{
        case 1: _cufc_reduce_fixed_bs<1>(n_nodes, x, block_mins, block_maxs); return;
        case 2: _cufc_reduce_fixed_bs<2>(n_nodes, x, block_mins, block_maxs); return;
        case 3: _cufc_reduce_fixed_bs<3>(n_nodes, x, block_mins, block_maxs); return;
        case 4: _cufc_reduce_fixed_bs<4>(n_nodes, x, block_mins, block_maxs); return;
        case 5: _cufc_reduce_fixed_bs<5>(n_nodes, x, block_mins, block_maxs); return;
        case 6: _cufc_reduce_fixed_bs<6>(n_nodes, x, block_mins, block_maxs); return;
        case 7: _cufc_reduce_fixed_bs<7>(n_nodes, x, block_mins, block_maxs); return;
        case 8: _cufc_reduce_fixed_bs<8>(n_nodes, x, block_mins, block_maxs); return;
        default: break;
    }}

    __shared__ {ctype} s_min[256];
    __shared__ {ctype} s_max[256];

    const int tid = threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const {ctype} pinf = {pos_inf};
    const {ctype} ninf = {neg_inf};
    const {ctype} qnan = {quiet_nan};

    for (int c = 0; c < bs; ++c) {{
        {ctype} tmin = pinf;
        {ctype} tmax = ninf;
        bool has_nan = false;
        for (int node = blockIdx.x * blockDim.x + tid; node < n_nodes; node += stride) {{
            const {ctype} val = x[static_cast<long long>(node) * bs + c];
            if (val != val) has_nan = true;
            if (val < tmin) tmin = val;
            if (val > tmax) tmax = val;
        }}
        s_min[tid] = has_nan ? qnan : tmin;
        s_max[tid] = has_nan ? qnan : tmax;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {{
            if (tid < off) {{
                const {ctype} vmin = s_min[tid + off];
                const {ctype} vmax = s_max[tid + off];
                if (vmin != vmin || vmin < s_min[tid]) s_min[tid] = vmin;
                if (vmax != vmax || vmax > s_max[tid]) s_max[tid] = vmax;
            }}
            __syncthreads();
        }}
        if (tid == 0) {{
            block_mins[static_cast<long long>(blockIdx.x) * bs + c] = s_min[0];
            block_maxs[static_cast<long long>(blockIdx.x) * bs + c] = s_max[0];
        }}
        __syncthreads();
    }}
}}
""".lstrip()


def _get_stride_minmax_kernel(
    device_id: int,
    scalar_type: ScalarTypeName,
    comm: Any | None,
) -> Any:
    key = (device_id, scalar_type)
    ker = _STRIDE_MINMAX_KERNELS.get(key)
    if ker is not None:
        return ker
    src = _generate_stride_minmax_source(scalar_type)
    ker = mpi_compile_guard(
        comm,
        lambda: compile_cuda_kernel(
            src,
            "cufc_vec_stride_minmax",
            device_id=device_id,
            block_size=256,
            warn_on_spills=False,
        ),
    )
    _STRIDE_MINMAX_KERNELS[key] = ker
    return ker


def vec_stride_minmax(
    vec: Any,
    *,
    block_size: int | None = None,
    stream: Any | None = None,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Compute per-component ``(mins, maxs)`` of a ``VECCUDA`` vector directly on GPU.

    Unlike PETSc's ``VecStrideMin``/``VecStrideMax`` (which copy the entire vector from GPU
    to CPU on every call), this runs a single CUDA block-reduction kernel over a read-only
    ``"r"`` ``getCUDAHandle`` (never perturbing ``TSBDF`` vector state), transfers only the
    partial block extrema (``<= 2 * 256 * block_size`` scalars) to the host, and performs
    MPI ``Allreduce`` when ``comm.size > 1``.
    """
    validate_cuda_vec(vec)
    bs = int(vec.getBlockSize()) if block_size is None else int(block_size)
    if bs < 1:
        raise ValueError(f"block_size must be >= 1, got {bs}.")
    n_local = int(vec.getLocalSize())
    if n_local % bs != 0:
        raise ValueError(f"Vector local size {n_local} is not divisible by block_size={bs}.")

    comm = vec.getComm()
    scalar_type = petsc_scalar_type()
    itemsize = petsc_scalar_itemsize()
    dtype = np.float32 if scalar_type == "float32" else np.float64

    handle = vec.getCUDAHandle("r")
    try:
        ptr_dev = cuda_pointer_device_id(int(handle)) if n_local > 0 else None
        device_id = ptr_dev if ptr_dev is not None else resolve_device_id(comm)
        # Compile collectively before branching on n_local == 0 to avoid MPI deadlocks.
        ker = _get_stride_minmax_kernel(device_id, scalar_type, comm)
        if n_local == 0:
            local_mins = np.full(bs, np.inf, dtype=np.float64)
            local_maxs = np.full(bs, -np.inf, dtype=np.float64)
        else:
            n_nodes = n_local // bs
            grid = min(256, (n_nodes + 255) // 256)
            active_stream = stream if stream is not None else get_petsc_stream()
            cc = _import_cuda_core()
            dev = cc.Device(device_id)
            dev.set_current()
            half_bytes = grid * bs * itemsize
            d_scratch = dev.allocate(2 * half_bytes, stream=active_stream)
            try:
                scratch_ptr = int(d_scratch.handle)
                ker.launch(
                    active_stream,
                    grid,
                    256,
                    np.int32(n_nodes),
                    np.int32(bs),
                    np.uint64(int(handle)),
                    np.uint64(scratch_ptr),
                    np.uint64(scratch_ptr + half_bytes),
                )
                host = np.empty((2, grid, bs), dtype=dtype)
                host_buf = cc.Buffer.from_handle(host.ctypes.data, host.nbytes, owner=host)
                d_scratch.copy_to(host_buf, stream=active_stream)
                active_stream.sync()
                local_mins = np.min(host[0], axis=0).astype(np.float64, copy=False)
                local_maxs = np.max(host[1], axis=0).astype(np.float64, copy=False)
            finally:
                d_scratch.close()
    finally:
        vec.restoreCUDAHandle(handle, "r")

    if comm_size(comm) > 1:
        from mpi4py import MPI

        mpi_comm = comm.tompi4py() if hasattr(comm, "tompi4py") else comm
        nan_mask = np.isnan(local_mins) | np.isnan(local_maxs)
        send = np.empty(3 * bs, dtype=np.float64)
        send[:bs] = np.where(nan_mask, np.inf, local_mins)
        send[bs : 2 * bs] = np.where(nan_mask, np.inf, -local_maxs)
        send[2 * bs :] = np.where(nan_mask, 0.0, 1.0)
        recv = np.empty(3 * bs, dtype=np.float64)
        mpi_comm.Allreduce(send, recv, op=MPI.MIN)
        any_nan = recv[2 * bs :] == 0.0
        global_mins = np.where(any_nan, np.nan, recv[:bs])
        global_maxs = np.where(any_nan, np.nan, -recv[bs : 2 * bs])
        return global_mins, global_maxs
    return local_mins, local_maxs
