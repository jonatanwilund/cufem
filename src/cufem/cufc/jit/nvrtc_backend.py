"""NVRTC runtime compilation, on-disk cubin caching, and kernel launch helpers."""

from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
import warnings
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from cufem.cufc.jit.introspection import KernelStats, _import_cuda_core, inspect_kernel

_KERNEL_MEMORY_CACHE: dict[tuple[str, int, str], CompiledKernel] = {}
_CUBIN_BYTES_CACHE: dict[tuple[str, str, str], bytes] = {}
_PRELOADED_CUBIN_BYTES: dict[tuple[str, str], bytes] = {}
_ACTIVE_CUBIN_RECORDERS: list[dict[tuple[str, str], bytes]] = []
_CACHE_CLEAR_HOOKS: list[Callable[[], None]] = []
_NVRTC_VERSION_CACHE: str | None = None


def register_kernel_cache_clear_hook(hook: Callable[[], None]) -> None:
    """Register an external cache-clearing callback invoked by ``clear_kernel_cache()``."""
    _CACHE_CLEAR_HOOKS.append(hook)


def clear_kernel_cache() -> None:
    """Clear the in-process JIT kernel, cubin-byte, and registered helper caches."""
    _KERNEL_MEMORY_CACHE.clear()
    _CUBIN_BYTES_CACHE.clear()
    _PRELOADED_CUBIN_BYTES.clear()
    for hook in _CACHE_CLEAR_HOOKS:
        hook()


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
    _PRELOADED_CUBIN_BYTES.update(entries)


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
    """Options controlling ``cufc`` scheduling, spill warnings, and NVRTC compilation.

    Register-control fields serve distinct stages of compilation:
      - ``max_regs_32bit``: Register budget (32-bit registers/thread) used by the ``cufc``
        IR/DAG scheduler and strategy selector *before* CUDA C++ code generation to guide
        rematerialization and launch-strategy selection. Its effect is already reflected in
        the emitted CUDA source, so it is excluded from the NVRTC cubin cache key.
      - ``max_register_count``: Hard NVRTC/``ptxas`` compiler cap (``--maxrregcount``),
        which forces ``ptxas`` to cap registers even if doing so induces local-memory spills
        (primarily used by ``autotune_form``). Included in the NVRTC cubin cache key.
      - ``warn_on_spills``: Whether to emit a ``RuntimeWarning`` when a compiled kernel
        reports ``local_size_bytes > 0``. Excluded from the NVRTC cubin cache key.
    """

    lineinfo: bool = True
    debug: bool = False
    max_register_count: int | None = None
    max_regs_32bit: int = 64
    warn_on_spills: bool = True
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


def _get_nvrtc_version() -> str:
    global _NVRTC_VERSION_CACHE
    if _NVRTC_VERSION_CACHE is not None:
        return _NVRTC_VERSION_CACHE
    ver = "unknown"
    try:
        from cuda.bindings import nvrtc as _nvrtc

        err, major, minor = _nvrtc.nvrtcVersion()
        if int(err) == 0:
            ver = f"{int(major)}.{int(minor)}"
    except Exception:
        try:
            from cuda.bindings import driver as _cudrv

            err, drv_ver = _cudrv.cuDriverGetVersion()
            if int(err) == 0:
                ver = f"driver-{int(drv_ver)}"
        except Exception:
            pass
    _NVRTC_VERSION_CACHE = ver
    return ver


def _compute_cache_key(
    source: str,
    kernel_name: str,
    arch: str,
    options: CompileOptions,
    cuda_core_version: str,
    nvrtc_version: str = "unknown",
) -> str:
    payload = {
        "source": source,
        "kernel_name": kernel_name,
        "arch": arch,
        "cuda_core_version": cuda_core_version,
        "nvrtc_version": nvrtc_version,
        "options": {
            k: str(v) if isinstance(v, Path) else v
            for k, v in asdict(options).items()
            if k not in {"use_cache", "cache_dir", "max_regs_32bit", "warn_on_spills"}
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
    warn_on_spills: bool | None = None,
) -> CompiledKernel:
    """Compile a CUDA C++ kernel via NVRTC (with optional disk caching) and inspect resources.

    Supports both CUDA 12 (``cuda-core[cu12]``) and CUDA 13 (``cuda-core[cu13]``).
    When ``warn_on_spills`` is ``None``, uses ``options.warn_on_spills`` (default ``True``).
    """
    cc = _import_cuda_core()
    opts = options or CompileOptions()
    effective_warn = opts.warn_on_spills if warn_on_spills is None else warn_on_spills

    dev = cc.Device(device_id)
    dev.set_current()
    arch = str(dev.arch)
    cuda_core_version = str(getattr(cc, "__version__", "unknown"))

    cache_key = _compute_cache_key(
        source, kernel_name, arch, opts, cuda_core_version, _get_nvrtc_version()
    )
    cache_root = opts.cache_dir if opts.cache_dir is not None else default_cache_dir()
    cache_root_key = str(cache_root.resolve())
    cubin_path = cache_root / f"sm_{arch}" / f"{kernel_name}_{cache_key[:16]}.cubin"

    compile_log = ""
    from_cache = False

    mem_key = (cache_key, device_id, cache_root_key)
    cubin_key = (cache_key, arch)
    local_cubin_key = (cache_key, arch, cache_root_key)
    if opts.use_cache and mem_key in _KERNEL_MEMORY_CACHE:
        cached = _KERNEL_MEMORY_CACHE[mem_key]
        if _ACTIVE_CUBIN_RECORDERS:
            rec_bytes = _CUBIN_BYTES_CACHE.get(local_cubin_key) or _PRELOADED_CUBIN_BYTES.get(
                cubin_key
            )
            if rec_bytes is not None:
                _record_cubin(cubin_key, rec_bytes)
        if (
            cached.stats.block_size == block_size
            and cached.stats.dynamic_shared_bytes == dynamic_shared_bytes
        ):
            stats = cached.stats
            if effective_warn and stats.has_register_spills:
                warnings.warn(
                    f"Kernel '{cached.name}' spills {stats.local_size_bytes} bytes/thread "
                    "to local memory (DRAM/L1). Consider lowering register pressure.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        else:
            stats = inspect_kernel(
                cached.kernel,
                cached.name,
                block_size=block_size,
                dynamic_shared_bytes=dynamic_shared_bytes,
                device_id=device_id,
                warn_on_spills=effective_warn,
            )
        return CompiledKernel(
            name=cached.name,
            source=cached.source,
            arch=cached.arch,
            module=cached.module,
            kernel=cached.kernel,
            stats=stats,
            compile_log=cached.compile_log,
            from_cache=True,
            cache_key=cached.cache_key,
        )

    module: Any = None
    kernel: Any = None
    if opts.use_cache:
        raw_mem = _CUBIN_BYTES_CACHE.get(local_cubin_key) or _PRELOADED_CUBIN_BYTES.get(cubin_key)
        if raw_mem is not None:
            module = cc.ObjectCode.from_cubin(raw_mem)
            kernel = module.get_kernel(kernel_name)
            _record_cubin(cubin_key, raw_mem)
            from_cache = True
        elif cubin_path.is_file():
            try:
                raw_cubin = cubin_path.read_bytes()
                module = cc.ObjectCode.from_cubin(raw_cubin)
                kernel = module.get_kernel(kernel_name)
                _CUBIN_BYTES_CACHE[local_cubin_key] = raw_cubin
                _record_cubin(cubin_key, raw_cubin)
                from_cache = True
            except Exception:
                module = None
                kernel = None
                from_cache = False

    if kernel is None:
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
        kernel = module.get_kernel(kernel_name)
        if opts.use_cache:
            _CUBIN_BYTES_CACHE[local_cubin_key] = raw_cubin
            _write_bytes_atomic(cubin_path, raw_cubin)
        _record_cubin(cubin_key, raw_cubin)

    stats = inspect_kernel(
        kernel,
        kernel_name,
        block_size=block_size,
        dynamic_shared_bytes=dynamic_shared_bytes,
        device_id=device_id,
        warn_on_spills=effective_warn,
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
