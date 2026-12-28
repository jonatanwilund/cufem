"""Zero-copy GPU interoperability between PETSc VECCUDA vectors and cuda.core Buffers."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, Literal

import numpy as np

from cufem.cufc.codegen.cuda_emitter import ScalarTypeName
from cufem.cufc.jit.introspection import _import_cuda_core, _import_cuda_driver

AccessMode = Literal["r", "w", "rw"]

_PETSC_MOD: Any | None = None
_PETSC_SCALAR_TYPE: ScalarTypeName | None = None
_PETSC_SCALAR_ITEMSIZE: int | None = None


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


def mpi_compile_guard[T](comm: Any | None, fn: Callable[[], T]) -> T:
    """Run ``fn`` on rank 0 first under MPI to populate caches without N-rank storms.

    Broadcasts rank 0 success/error before non-zero ranks execute ``fn`` so all ranks
    fail cleanly together instead of deadlocking if compilation raises.
    """
    if comm_size(comm) <= 1 or comm is None:
        return fn()

    mpi_comm = comm.tompi4py() if hasattr(comm, "tompi4py") else comm
    rank = int(mpi_comm.rank)
    err_msg: str | None = None
    result: T | None = None
    if rank == 0:
        try:
            result = fn()
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            err_msg_bcast = mpi_comm.bcast(err_msg, root=0)
            del err_msg_bcast
            raise
        mpi_comm.bcast(None, root=0)
        return result  # type: ignore[return-value]

    err_msg = mpi_comm.bcast(None, root=0)
    if err_msg is not None:
        raise RuntimeError(f"Rank 0 compilation failed: {err_msg}")
    return fn()
