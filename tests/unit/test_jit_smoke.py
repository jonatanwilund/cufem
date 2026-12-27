"""Step 1 smoke tests for NVRTC JIT compilation, caching, and kernel introspection."""

from __future__ import annotations

from pathlib import Path

import basix
import numpy as np
import pytest
import ufl

import cufem
from cufem.cufc.jit import (
    CompileOptions,
    compile_cuda_kernel,
    from_device,
    get_device_info,
    to_device,
)

AXPY_TEMPLATE = """
extern "C" __global__ void __launch_bounds__(128)
axpy_kernel(int n, {scalar} alpha, const {scalar}* __restrict__ x, {scalar}* __restrict__ y) {{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {{
        y[idx] = fma(alpha, x[idx], y[idx]);
    }}
}}
"""

SPILLING_KERNEL = """
extern "C" __global__ void
spilling_kernel(int n, const int* __restrict__ idx_arr, double* __restrict__ out) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        volatile double local_buf[64];
        for (int i = 0; i < 64; ++i) {
            local_buf[i] = static_cast<double>(tid + i);
        }
        int k = idx_arr[tid] & 63;
        out[tid] = local_buf[k];
    }
}
"""


def test_core_imports() -> None:
    import cufem.cufc as cufc_pkg

    assert cufem.__version__
    assert hasattr(cufc_pkg, "analyze_form")
    assert hasattr(ufl, "action")
    assert hasattr(basix, "create_tp_element")


def test_default_cache_dir_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from cufem.cufc.jit.nvrtc_backend import default_cache_dir

    monkeypatch.delenv("CUFEM_CACHE_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert default_cache_dir() == tmp_path / "cufem"

    custom = tmp_path / "custom_cufem"
    monkeypatch.setenv("CUFEM_CACHE_DIR", str(custom))
    assert default_cache_dir() == custom


@pytest.mark.gpu
def test_device_info() -> None:
    info = get_device_info(0)
    assert info.name
    assert info.compute_capability[0] >= 7
    assert info.warp_size == 32
    assert info.multiprocessor_count > 0
    assert info.peak_memory_bandwidth_gbs > 0.0


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("scalar_cpp", "np_dtype", "rtol", "atol"),
    [
        ("float", np.float32, 1e-6, 1e-6),
        ("double", np.float64, 1e-13, 1e-13),
    ],
)
def test_nvrtc_axpy_and_introspection(
    tmp_path: Path,
    scalar_cpp: str,
    np_dtype: type[np.floating],
    rtol: float,
    atol: float,
) -> None:
    source = AXPY_TEMPLATE.format(scalar=scalar_cpp)
    opts = CompileOptions(cache_dir=tmp_path, use_cache=True)

    compiled = compile_cuda_kernel(source, "axpy_kernel", options=opts, block_size=128)
    assert not compiled.from_cache
    assert compiled.stats.num_regs > 0
    assert compiled.stats.local_size_bytes == 0
    assert not compiled.stats.has_register_spills
    assert compiled.stats.max_active_blocks_per_sm > 0
    assert 0.0 < compiled.stats.theoretical_occupancy <= 1.0
    assert "axpy_kernel" in compiled.stats.summary()

    # Second call with identical inputs hits disk cache.
    compiled_cached = compile_cuda_kernel(source, "axpy_kernel", options=opts, block_size=128)
    assert compiled_cached.from_cache
    assert compiled_cached.cache_key == compiled.cache_key
    assert compiled_cached.stats.num_regs == compiled.stats.num_regs

    # Execute on GPU and verify numerical correctness.
    import cuda.core as cc

    dev = cc.Device(0)
    dev.set_current()
    stream = dev.create_stream()

    n = 4096
    rng = np.random.default_rng(42)
    x = rng.standard_normal(n).astype(np_dtype)
    y = rng.standard_normal(n).astype(np_dtype)
    alpha = np_dtype(2.5)
    expected = alpha * x + y

    d_x = to_device(x, device=dev, stream=stream)
    d_y = to_device(y, device=dev, stream=stream)
    try:
        block = 128
        grid = (n + block - 1) // block
        compiled_cached.launch(stream, grid, block, np.int32(n), alpha, d_x, d_y)
        actual = from_device(d_y, (n,), np_dtype, stream=stream)
    finally:
        d_x.close()
        d_y.close()
        stream.close()

    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)


@pytest.mark.gpu
def test_spill_detection_warning(tmp_path: Path) -> None:
    opts = CompileOptions(cache_dir=tmp_path, use_cache=False)
    with pytest.warns(RuntimeWarning, match="local memory"):
        compiled = compile_cuda_kernel(
            SPILLING_KERNEL,
            "spilling_kernel",
            options=opts,
            block_size=128,
            warn_on_spills=True,
        )
    assert compiled.stats.has_register_spills
    assert compiled.stats.local_size_bytes >= 64 * 8
    assert "SPILL WARNING" in compiled.stats.summary()


@pytest.mark.gpu
def test_compile_error_includes_nvrtc_log(tmp_path: Path) -> None:
    bad_source = 'extern "C" __global__ void broken(float* x) { x[0] = undeclared_symbol; }'
    opts = CompileOptions(cache_dir=tmp_path, use_cache=False)
    with pytest.raises(RuntimeError, match="undeclared_symbol"):
        compile_cuda_kernel(bad_source, "broken", options=opts)


def test_py_typed_marker_and_complex_guard() -> None:
    import basix.ufl

    from cufem.cufc import analyze_form

    assert (Path(cufem.__file__).resolve().parent / "py.typed").is_file()

    el = basix.ufl.element("Lagrange", "triangle", 1)
    msh = ufl.Mesh(basix.ufl.element("Lagrange", "triangle", 1, shape=(2,)))
    V = ufl.FunctionSpace(msh, el)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    form = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
    with pytest.raises(NotImplementedError, match="Complex-valued"):
        analyze_form(form, complex_mode=True)


@pytest.mark.gpu
def test_in_process_kernel_cache_and_clear(tmp_path: Path) -> None:
    from cufem.cufc.jit import clear_kernel_cache

    clear_kernel_cache()
    source = AXPY_TEMPLATE.format(scalar="double")
    opts = CompileOptions(cache_dir=tmp_path, use_cache=True)

    c1 = compile_cuda_kernel(source, "axpy_kernel", options=opts, block_size=128)
    assert not c1.from_cache
    for p in tmp_path.rglob("*"):
        if p.is_file():
            p.unlink()

    # Still served from in-process memory cache after deleting disk artifacts.
    c2 = compile_cuda_kernel(source, "axpy_kernel", options=opts, block_size=128)
    assert c2.from_cache
    assert c2.cache_key == c1.cache_key

    clear_kernel_cache()
    c3 = compile_cuda_kernel(source, "axpy_kernel", options=opts, block_size=128)
    assert not c3.from_cache
