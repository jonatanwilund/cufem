"""CUDA JIT compilation and kernel resource introspection."""

from cufem.cufc.jit.introspection import DeviceInfo, KernelStats, get_device_info, inspect_kernel
from cufem.cufc.jit.nvrtc_backend import (
    CompiledKernel,
    CompileOptions,
    clear_kernel_cache,
    compile_cuda_kernel,
    default_cache_dir,
    from_device,
    preload_cubin_cache,
    record_compiled_cubins,
    to_device,
)

__all__ = [
    "CompileOptions",
    "CompiledKernel",
    "DeviceInfo",
    "KernelStats",
    "clear_kernel_cache",
    "compile_cuda_kernel",
    "default_cache_dir",
    "from_device",
    "get_device_info",
    "inspect_kernel",
    "preload_cubin_cache",
    "record_compiled_cubins",
    "to_device",
]
