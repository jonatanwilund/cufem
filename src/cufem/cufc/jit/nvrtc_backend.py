"""NVRTC runtime compilation, on-disk cubin caching, and kernel launch helpers."""

from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
import warnings
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from cufem.cufc.jit.introspection import KernelStats, _import_cuda_core, inspect_kernel

_KERNEL_MEMORY_CACHE: dict[tuple[str, int], CompiledKernel] = {}
_CUBIN_BYTES_CACHE: dict[tuple[str, str], bytes] = {}
_ACTIVE_CUBIN_RECORDERS: list[dict[tuple[str, str], bytes]] = []


def clear_kernel_cache() -> None:
    """Clear the in-process JIT kernel and cubin-byte caches."""
    _KERNEL_MEMORY_CACHE.clear()
    _CUBIN_BYTES_CACHE.clear()


@contextmanager
def record_compiled_cubins() -> Iterator[dict[tuple[str, str], bytes]]:
    """Record ``(cache_key, arch) -> cubin_bytes`` entries compiled or loaded in this scope."""
    recorded: dict[tuple[str, str], bytes] = {}
    _ACTIVE_CUBIN_RECORDERS.append(recorded)
    try:
        yield recorded
    finally:
        _ACTIVE_CUBIN_RECORDERS.remove(recorded)


def preload_cubin_cache(entries: Mapping[tuple[str, str], bytes]) -> None:
    """Pre-populate the in-memory cubin cache (e.g., from an MPI rank-0 broadcast)."""
    _CUBIN_BYTES_CACHE.update(entries)


def _record_cubin(key: tuple[str, str], raw: bytes) -> None:
    for rec in _ACTIVE_CUBIN_RECORDERS:
        rec[key] = raw


def default_cache_dir() -> Path:
    """Return the default disk cache directory for compiled cubins.

    Respects ``CUFEM_CACHE_DIR``, defaulting to ``$XDG_CACHE_HOME/cufem`` or
    ``~/.cache/cufem``.
    """
    env_override = os.environ.get("CUFEM_CACHE_DIR")
    if env_override:
        return Path(env_override)
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg_cache) if xdg_cache else Path.home() / ".cache"
    return base / "cufem"


@dataclass(frozen=True, slots=True)
class CompileOptions:
    """Options controlling NVRTC compilation of generated CUDA C++ kernels."""

    lineinfo: bool = True
    debug: bool = False
    max_register_count: int | None = None
    use_fast_math: bool = False
    fma: bool = True
    std: str = "c++17"
    extra_ptxas_options: tuple[str, ...] = ()
    use_cache: bool = True
    cache_dir: Path | None = None


@dataclass(slots=True)
class CompiledKernel:
    """A JIT-compiled CUDA kernel ready for launch along with resource telemetry."""

    name: str
    source: str
    arch: str
    module: Any
    kernel: Any
    stats: KernelStats
    compile_log: str
    from_cache: bool
    cache_key: str
    _launch_configs: dict[tuple[Any, Any, int], Any] = field(default_factory=dict, repr=False)

    def get_launch_config(
        self,
        grid: int | tuple[int, ...],
        block: int | tuple[int, ...],
        shmem_size: int = 0,
    ) -> Any:
        """Return a cached ``cuda.core.LaunchConfig`` for ``(grid, block, shmem_size)``."""
        key = (grid, block, shmem_size)
        cfg = self._launch_configs.get(key)
        if cfg is None:
            cc = _import_cuda_core()
            cfg = cc.LaunchConfig(grid=grid, block=block, shmem_size=shmem_size)
            self._launch_configs[key] = cfg
        return cfg

    def launch(
        self,
        stream: Any,
        grid: int | tuple[int, ...],
        block: int | tuple[int, ...],
        *args: Any,
        shmem_size: int = 0,
    ) -> None:
        """Launch this kernel asynchronously on ``stream``."""
        cc = _import_cuda_core()
        config = self.get_launch_config(grid, block, shmem_size)
        cc.launch(stream, config, self.kernel, *args)


def _compute_cache_key(
    source: str,
    kernel_name: str,
    arch: str,
    options: CompileOptions,
    cuda_core_version: str,
) -> str:
    payload = {
        "source": source,
        "kernel_name": kernel_name,
        "arch": arch,
        "cuda_core_version": cuda_core_version,
        "options": {
            k: str(v) if isinstance(v, Path) else v
            for k, v in asdict(options).items()
            if k not in {"use_cache", "cache_dir"}
        },
    }
    blob = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        tmp_path.replace(path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def compile_cuda_kernel(
    source: str,
    kernel_name: str,
    *,
    options: CompileOptions | None = None,
    device_id: int = 0,
    block_size: int = 128,
    dynamic_shared_bytes: int = 0,
    warn_on_spills: bool = True,
) -> CompiledKernel:
    """Compile a CUDA C++ kernel via NVRTC (with optional disk caching) and inspect resources.

    Supports both CUDA 12 (``cuda-core[cu12]``) and CUDA 13 (``cuda-core[cu13]``).
    """
    cc = _import_cuda_core()
    opts = options or CompileOptions()

    dev = cc.Device(device_id)
    dev.set_current()
    arch = str(dev.arch)
    cuda_core_version = str(getattr(cc, "__version__", "unknown"))

    cache_key = _compute_cache_key(source, kernel_name, arch, opts, cuda_core_version)
    cache_root = opts.cache_dir if opts.cache_dir is not None else default_cache_dir()
    cubin_path = cache_root / f"sm_{arch}" / f"{kernel_name}_{cache_key[:16]}.cubin"

    compile_log = ""
    from_cache = False

    mem_key = (cache_key, device_id)
    cubin_key = (cache_key, arch)
    if opts.use_cache and mem_key in _KERNEL_MEMORY_CACHE:
        cached = _KERNEL_MEMORY_CACHE[mem_key]
        if _ACTIVE_CUBIN_RECORDERS and cubin_key in _CUBIN_BYTES_CACHE:
            _record_cubin(cubin_key, _CUBIN_BYTES_CACHE[cubin_key])
        if warn_on_spills and cached.stats.has_register_spills:
            warnings.warn(
                f"Kernel '{cached.name}' spills {cached.stats.local_size_bytes} bytes/thread "
                "to local memory (DRAM/L1). Consider lowering register pressure.",
                RuntimeWarning,
                stacklevel=2,
            )
        return CompiledKernel(
            name=cached.name,
            source=cached.source,
            arch=cached.arch,
            module=cached.module,
            kernel=cached.kernel,
            stats=cached.stats,
            compile_log=cached.compile_log,
            from_cache=True,
            cache_key=cached.cache_key,
        )

    if opts.use_cache and cubin_key in _CUBIN_BYTES_CACHE:
        raw_cubin = _CUBIN_BYTES_CACHE[cubin_key]
        module = cc.ObjectCode.from_cubin(raw_cubin)
        _record_cubin(cubin_key, raw_cubin)
        from_cache = True
    elif opts.use_cache and cubin_path.is_file():
        raw_cubin = cubin_path.read_bytes()
        if opts.use_cache:
            _CUBIN_BYTES_CACHE[cubin_key] = raw_cubin
        _record_cubin(cubin_key, raw_cubin)
        module = cc.ObjectCode.from_cubin(raw_cubin)
        from_cache = True
    else:
        prog_kwargs: dict[str, Any] = {
            "arch": f"sm_{arch}",
            "std": opts.std,
            "lineinfo": opts.lineinfo,
            "debug": opts.debug,
            "fma": opts.fma,
            "use_fast_math": opts.use_fast_math,
        }
        if opts.max_register_count is not None:
            prog_kwargs["max_register_count"] = opts.max_register_count
        if opts.extra_ptxas_options:
            prog_kwargs["ptxas_options"] = list(opts.extra_ptxas_options)

        program_options = cc.ProgramOptions(**prog_kwargs)
        log_buf = io.StringIO()
        program = cc.Program(source, code_type="c++", options=program_options)
        try:
            module = program.compile("cubin", logs=log_buf)
        except Exception as exc:
            compile_log = log_buf.getvalue().strip()
            exc_text = str(exc).strip()
            details = "\n".join(part for part in (compile_log, exc_text) if part)
            msg = f"NVRTC compilation failed for kernel '{kernel_name}' (sm_{arch})."
            if details:
                msg = f"{msg}\n--- NVRTC log ---\n{details}"
            raise RuntimeError(msg) from exc
        finally:
            program.close()

        compile_log = log_buf.getvalue()
        raw_cubin = bytes(module.code)
        if opts.use_cache:
            _CUBIN_BYTES_CACHE[cubin_key] = raw_cubin
            _write_bytes_atomic(cubin_path, raw_cubin)
        _record_cubin(cubin_key, raw_cubin)

    kernel = module.get_kernel(kernel_name)
    stats = inspect_kernel(
        kernel,
        kernel_name,
        block_size=block_size,
        dynamic_shared_bytes=dynamic_shared_bytes,
        device_id=device_id,
        warn_on_spills=warn_on_spills,
    )

    compiled = CompiledKernel(
        name=kernel_name,
        source=source,
        arch=arch,
        module=module,
        kernel=kernel,
        stats=stats,
        compile_log=compile_log,
        from_cache=from_cache,
        cache_key=cache_key,
    )
    if opts.use_cache:
        _KERNEL_MEMORY_CACHE[mem_key] = compiled
    return compiled


def to_device(array: npt.NDArray[Any], *, device: Any, stream: Any) -> Any:
    """Allocate a device ``cuda.core.Buffer`` and asynchronously copy ``array`` into it."""
    cc = _import_cuda_core()
    contiguous = np.ascontiguousarray(array)
    host_buf = cc.Buffer.from_handle(contiguous.ctypes.data, contiguous.nbytes, owner=contiguous)
    dev_buf = device.allocate(contiguous.nbytes, stream=stream)
    dev_buf.copy_from(host_buf, stream=stream)
    return dev_buf


def from_device(
    dev_buf: Any,
    shape: tuple[int, ...],
    dtype: npt.DTypeLike,
    *,
    stream: Any,
) -> npt.NDArray[Any]:
    """Copy a device ``cuda.core.Buffer`` back to a new NumPy array and synchronize ``stream``."""
    cc = _import_cuda_core()
    out: npt.NDArray[Any] = np.empty(shape, dtype=dtype)
    host_buf = cc.Buffer.from_handle(out.ctypes.data, out.nbytes, owner=out)
    dev_buf.copy_to(host_buf, stream=stream)
    stream.sync()
    return out
