"""Optional DOLFINx adapter layer for GPU-resident matrix-free FEM solves with cufem."""

from cufem.dolfinx._dry_run import (
    DeviceMode,
    DryRunKernelSummary,
    DryRunReport,
)
from cufem.dolfinx.evaluators import (
    CompiledScalar,
    CompiledVector,
)
from cufem.dolfinx.forms import (
    ExtractedFormData,
    extract_form_data,
    pack_form_constants,
)
from cufem.dolfinx.mesh import (
    BCData,
    extract_bcs,
    extract_exterior_facets,
    extract_interior_facets,
    mesh_from_dolfinx,
    register_meshtags,
)
from cufem.dolfinx.solvers import (
    LinearProblem,
    NonlinearProblem,
    TransientProblem,
    assemble_coarse_matrix,
    assemble_scalar,
    assemble_vector,
    block_mat_shell,
    mat_shell,
)
from cufem.dolfinx.vectors import (
    cuda_vec_to_function,
    function_to_cuda_vec,
    sync_bcs_to_gpu,
    sync_device_to_function,
    sync_function_to_device,
)
from cufem.petsc import (
    BDF,
    PMG,
    BlockJacobi,
    ConvergenceError,
    FieldSplit,
    Krylov,
    Newton,
    Nullspace,
    Smoother,
    SolveResult,
    TimeMethod,
)

__all__ = [
    "BDF",
    "BCData",
    "BlockJacobi",
    "CompiledScalar",
    "CompiledVector",
    "ConvergenceError",
    "DeviceMode",
    "DryRunKernelSummary",
    "DryRunReport",
    "ExtractedFormData",
    "FieldSplit",
    "Krylov",
    "LinearProblem",
    "Newton",
    "NonlinearProblem",
    "Nullspace",
    "PMG",
    "Smoother",
    "SolveResult",
    "TimeMethod",
    "TransientProblem",
    "assemble_coarse_matrix",
    "assemble_scalar",
    "assemble_vector",
    "block_mat_shell",
    "cuda_vec_to_function",
    "extract_bcs",
    "extract_exterior_facets",
    "extract_form_data",
    "extract_interior_facets",
    "function_to_cuda_vec",
    "mat_shell",
    "mesh_from_dolfinx",
    "pack_form_constants",
    "register_meshtags",
    "sync_bcs_to_gpu",
    "sync_device_to_function",
    "sync_function_to_device",
]
