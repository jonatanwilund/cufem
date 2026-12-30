"""cufem: GPU-resident matrix-free FEM library powered by the cufc CUDA Form Compiler."""

from importlib.metadata import PackageNotFoundError, version

from cufem.cufc.jit import (
    CompiledKernel,
    CompileOptions,
    DeviceInfo,
    KernelStats,
    compile_cuda_kernel,
    get_device_info,
)
from cufem.cufc.optimize import DofmapLayout, ExecutionStrategy
from cufem.profiling import ProfileReport, benchmark_operator, nvtx_range
from cufem.profiling.autotune import TuneConfig, TuneResult, autotune_form
from cufem.runtime import (
    BoundOperator,
    CapturedOperatorGraph,
    MatrixFreeOperator,
    MeshGPU,
    compile_form,
)

try:
    __version__ = version("cufem")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "0.4.14"

__all__ = [
    "BoundOperator",
    "CapturedOperatorGraph",
    "CompileOptions",
    "CompiledKernel",
    "DeviceInfo",
    "DofmapLayout",
    "ExecutionStrategy",
    "KernelStats",
    "MatrixFreeOperator",
    "MeshGPU",
    "ProfileReport",
    "TuneConfig",
    "TuneResult",
    "__version__",
    "autotune_form",
    "benchmark_operator",
    "compile_cuda_kernel",
    "compile_form",
    "get_device_info",
    "nvtx_range",
]
