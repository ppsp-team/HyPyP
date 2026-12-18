"""Device probes of the custom-kernel backends (#304).

``METAL_AVAILABLE`` and ``CUPY_AVAILABLE`` only say that the bindings import.
``metal_device_problem`` and ``cuda_device_problem`` say whether a device can
run the kernels. The bindings are replaced by fakes here, so every test runs
on any machine; the last tests use the real bindings where they exist.
"""

import subprocess
import sys
import types

import numpy as np
import pytest

import hypyp.sync.kernels as kernels


@pytest.fixture(autouse=True)
def fresh_probes():
    """Each test sees uncached probes, and leaves no fake result cached."""
    kernels.metal_device_problem.cache_clear()
    kernels.cuda_device_problem.cache_clear()
    yield
    kernels.metal_device_problem.cache_clear()
    kernels.cuda_device_problem.cache_clear()


# ---------------------------------------------------------------------------
# Metal
# ---------------------------------------------------------------------------


def _fake_metal(monkeypatch, create_device):
    monkeypatch.setattr(kernels, "METAL_AVAILABLE", True)
    fake = types.SimpleNamespace(MTLCreateSystemDefaultDevice=create_device)
    monkeypatch.setattr(kernels, "_Metal", fake, raising=False)


def test_metal_without_bindings(monkeypatch):
    monkeypatch.setattr(kernels, "METAL_AVAILABLE", False)
    assert kernels.metal_device_problem() == "PyObjC Metal is not available"


def test_metal_without_a_device(monkeypatch):
    """MTLCreateSystemDefaultDevice returns None on a machine without a GPU;
    the kernels then failed with AttributeError at their first call."""
    _fake_metal(monkeypatch, lambda: None)
    assert "no GPU device" in kernels.metal_device_problem()


def test_metal_device_creation_that_raises(monkeypatch):
    def broken():
        raise OSError("device lost")

    _fake_metal(monkeypatch, broken)
    problem = kernels.metal_device_problem()
    assert "OSError: device lost" in problem


def test_metal_with_a_device_is_cached(monkeypatch):
    calls = []
    _fake_metal(monkeypatch, lambda: calls.append(1) or object())
    assert kernels.metal_device_problem() is None
    assert kernels.metal_device_problem() is None
    assert calls == [1]


# ---------------------------------------------------------------------------
# CUDA
# ---------------------------------------------------------------------------


class _FakeRawKernel:
    """Stands for cupy.RawKernel: writes 42 like the probe kernel does."""

    def __init__(self, source, name, value=42.0, error=None):
        if error is not None:
            raise error
        assert name in source
        self.value = value

    def __call__(self, grid, block, args):
        args[0][0] = self.value


def _fake_cupy(monkeypatch, device_count, kernel=_FakeRawKernel):
    def get_device_count():
        if isinstance(device_count, Exception):
            raise device_count
        return device_count

    fake = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            runtime=types.SimpleNamespace(getDeviceCount=get_device_count)
        ),
        RawKernel=kernel,
        zeros=np.zeros,
        float64=np.float64,
    )
    monkeypatch.setattr(kernels, "CUPY_AVAILABLE", True)
    monkeypatch.setattr(kernels, "_cp", fake, raising=False)


def test_cuda_without_bindings(monkeypatch):
    monkeypatch.setattr(kernels, "CUPY_AVAILABLE", False)
    assert kernels.cuda_device_problem() == "CuPy is not available"


def test_cuda_on_a_node_without_gpu(monkeypatch):
    """On a cluster CPU node, getDeviceCount raises (measured on Tamia,
    cudaErrorInsufficientDriver); the kernels then failed at launch."""
    _fake_cupy(monkeypatch, RuntimeError("cudaErrorInsufficientDriver"))
    problem = kernels.cuda_device_problem()
    assert problem.startswith("CuPy sees no usable GPU")
    assert "cudaErrorInsufficientDriver" in problem


def test_cuda_with_zero_devices(monkeypatch):
    _fake_cupy(monkeypatch, 0)
    assert kernels.cuda_device_problem() == "CuPy sees no GPU on this machine"


def test_cuda_without_headers_names_cuda_path(monkeypatch):
    """CuPy sees the GPU but cannot compile (measured on Narval and Tamia
    without CUDA_PATH): the probe reports it and names CUDA_PATH."""

    def kernel(source, name):
        return _FakeRawKernel(
            source, name, error=RuntimeError("Failed to find CUDA headers")
        )

    _fake_cupy(monkeypatch, 1, kernel)
    problem = kernels.cuda_device_problem()
    assert "Failed to find CUDA headers" in problem
    assert "CUDA_PATH" in problem


def test_cuda_kernel_with_a_wrong_result(monkeypatch):
    def kernel(source, name):
        return _FakeRawKernel(source, name, value=0.0)

    _fake_cupy(monkeypatch, 1, kernel)
    assert "returned 0.0 instead of 42.0" in kernels.cuda_device_problem()


def test_cuda_with_a_working_gpu_is_cached(monkeypatch):
    built = []

    def kernel(source, name):
        built.append(name)
        return _FakeRawKernel(source, name)

    _fake_cupy(monkeypatch, 2, kernel)
    assert kernels.cuda_device_problem() is None
    assert kernels.cuda_device_problem() is None
    assert built == ["hypyp_probe_kernel"]


# ---------------------------------------------------------------------------
# Real bindings, where they exist
# ---------------------------------------------------------------------------


def test_import_runs_no_probe():
    """Importing hypyp and resolving a CPU backend probes no device."""
    code = (
        "import hypyp.sync.kernels as k\n"
        "from hypyp.sync import get_metric\n"
        "get_metric('plv', optimization='numpy')\n"
        "print(k.metal_device_problem.cache_info().currsize,"
        " k.cuda_device_problem.cache_info().currsize)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.split() == ["0", "0"]


@pytest.mark.skipif(not kernels.METAL_AVAILABLE, reason="Metal not available")
def test_real_metal_probe_answers():
    """On a machine with the bindings the probe answers with a device or a
    reason, never an exception; on Apple Silicon it finds the GPU."""
    problem = kernels.metal_device_problem()
    assert problem is None or isinstance(problem, str)
