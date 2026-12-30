"""GPU-resident PETSc MatShell, MatNest, SNES, TS, MPI halo exchange, and p-multigrid."""

from cufem.petsc.block_jacobi import BlockJacobiPC
from cufem.petsc.block_matshell import BlockMatShell
from cufem.petsc.block_snes import BlockSNESProblem
from cufem.petsc.config import (
    BDF,
    PMG,
    BlockJacobi,
    FieldSplit,
    Krylov,
    Newton,
    Nullspace,
    Smoother,
    TimeMethod,
)
from cufem.petsc.matshell import MatShell
from cufem.petsc.pmultigrid import PMultigrid, PTransferMat
from cufem.petsc.result import ConvergenceError, SolveResult
from cufem.petsc.snes import SNESProblem
from cufem.petsc.ts import TSProblem
from cufem.petsc.vec_interop import (
    comm_size,
    create_cuda_vec,
    cuda_pointer_device_id,
    get_petsc_stream,
    petsc_cuda_device_id,
    petsc_scalar_type,
    petsc_vec_buffer,
    resolve_device_id,
    set_pc_jacobi_fix_diagonal,
    vec_stride_minmax,
    verify_cuda_vec_device,
)

__all__ = [
    "BDF",
    "PMG",
    "BlockJacobi",
    "BlockJacobiPC",
    "BlockMatShell",
    "BlockSNESProblem",
    "ConvergenceError",
    "FieldSplit",
    "Krylov",
    "MatShell",
    "Newton",
    "Nullspace",
    "PMultigrid",
    "PTransferMat",
    "SNESProblem",
    "Smoother",
    "SolveResult",
    "TSProblem",
    "TimeMethod",
    "comm_size",
    "create_cuda_vec",
    "cuda_pointer_device_id",
    "get_petsc_stream",
    "petsc_cuda_device_id",
    "petsc_scalar_type",
    "petsc_vec_buffer",
    "resolve_device_id",
    "set_pc_jacobi_fix_diagonal",
    "vec_stride_minmax",
    "verify_cuda_vec_device",
]
