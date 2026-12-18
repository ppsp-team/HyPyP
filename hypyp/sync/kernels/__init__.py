"""
Custom GPU kernels for sync metrics.

Provides Metal (Apple Silicon) and CUDA (NVIDIA) implementations
for metrics that cannot be efficiently expressed with torch operations
(e.g., PLI, wPLI — non-linear per-timepoint operations).
"""

import functools
import warnings

# A package that is not installed is skipped silently; one that is installed
# but fails to load (a missing shared library, for instance) disables the
# backend with a warning instead of making `import hypyp` fail.

# Metal availability (Apple Silicon via PyObjC)
try:
    import Metal as _Metal

    # PyObjC resolves the names of a framework module lazily, on first
    # attribute access, and that first lookup is not thread-safe: when the
    # first Metal call of a process happens in several threads at once, some
    # of them get KeyError('MTLCreateSystemDefaultDevice'). Resolving every
    # name the kernels use here, under the import lock, removes the race.
    for _name in (
        "MTLCreateSystemDefaultDevice",
        "MTLCompileOptions",
        "MTLResourceStorageModeShared",
        "MTLCommandBufferStatusCompleted",
        "MTLSize",
    ):
        getattr(_Metal, _name)
    del _name

    METAL_AVAILABLE = True
except Exception as exc:
    METAL_AVAILABLE = False
    if not (isinstance(exc, ModuleNotFoundError) and exc.name == "Metal"):
        warnings.warn(
            "The Metal bindings are installed but could not be loaded "
            f"({type(exc).__name__}: {exc}). The Metal backend is disabled.",
            UserWarning,
        )

# CUDA availability (NVIDIA via CuPy)
try:
    import cupy as _cp

    CUPY_AVAILABLE = True
except Exception as exc:
    CUPY_AVAILABLE = False
    if not (isinstance(exc, ModuleNotFoundError) and exc.name == "cupy"):
        warnings.warn(
            "cupy is installed but could not be loaded "
            f"({type(exc).__name__}: {exc}). The CUDA kernel backend is disabled.",
            UserWarning,
        )

# The two flags above only say that the bindings import. Whether a GPU can
# actually run the kernels is probed separately, once per process, at the
# first backend selection that needs it rather than at import: an import of
# hypyp then costs nothing on a machine that never uses the GPU, and the CUDA
# runtime is not initialised in a process that never asked for it.

# Source of the CUDA probe kernel. It is compiled through the same path as
# the HyPyP kernels (``cupy.RawKernel``, NVRTC), so a toolkit whose headers
# cannot be found fails here, at selection time, instead of at the first
# computation (measured on the Alliance clusters, where CuPy needs
# ``CUDA_PATH`` to find them).
_CUDA_PROBE_SOURCE = r"""
extern "C" __global__ void hypyp_probe_kernel(double* out) {
    out[0] = 42.0;
}
"""


@functools.cache
def metal_device_problem():
    """
    Say why the Metal kernels cannot run on this machine, or ``None`` if they can.

    The bindings importing is not enough: ``MTLCreateSystemDefaultDevice``
    returns ``None`` on a machine without a usable GPU (a virtual machine,
    for instance), and the kernels then fail at their first call. The result
    is computed once per process and cached.

    Returns
    -------
    str or None
        A short reason, or ``None`` when a Metal device exists.

    Examples
    --------
    >>> from hypyp.sync.kernels import metal_device_problem
    >>> metal_device_problem() is None or isinstance(metal_device_problem(), str)
    True
    """
    if not METAL_AVAILABLE:
        return "PyObjC Metal is not available"
    try:
        device = _Metal.MTLCreateSystemDefaultDevice()
    except Exception as exc:
        return f"Metal could not open a GPU device ({type(exc).__name__}: {exc})"
    if device is None:
        return "Metal finds no GPU device on this machine"
    return None


@functools.cache
def cuda_device_problem():
    """
    Say why the CUDA kernels cannot run on this machine, or ``None`` if they can.

    Two things are checked, in order: that CuPy sees at least one GPU (a
    cluster login node or CPU node has CuPy but no device), then that a tiny
    kernel compiles and runs through ``cupy.RawKernel``, which is how the
    HyPyP kernels are built (CuPy cannot compile without the CUDA headers,
    which it finds through ``CUDA_PATH`` on some installations). The result
    is computed once per process and cached; CuPy keeps the compiled probe
    in its kernel cache on disk.

    Returns
    -------
    str or None
        A short reason, or ``None`` when the kernels can run.

    Examples
    --------
    >>> from hypyp.sync.kernels import cuda_device_problem
    >>> cuda_device_problem() is None or isinstance(cuda_device_problem(), str)
    True
    """
    if not CUPY_AVAILABLE:
        return "CuPy is not available"
    try:
        n_devices = _cp.cuda.runtime.getDeviceCount()
    except Exception as exc:
        return f"CuPy sees no usable GPU ({type(exc).__name__}: {exc})"
    if n_devices < 1:
        return "CuPy sees no GPU on this machine"
    try:
        kernel = _cp.RawKernel(_CUDA_PROBE_SOURCE, "hypyp_probe_kernel")
        out = _cp.zeros(1, dtype=_cp.float64)
        kernel((1,), (1,), (out,))
        value = float(out[0])
    except Exception as exc:
        return (
            f"CuPy sees a GPU but cannot compile and run a kernel "
            f"({type(exc).__name__}: {exc}). If the message is about CUDA "
            f"headers, set CUDA_PATH to the CUDA toolkit CuPy was built for"
        )
    if value != 42.0:
        return f"the CUDA probe kernel returned {value} instead of 42.0"
    return None


__all__ = [
    "METAL_AVAILABLE",
    "CUPY_AVAILABLE",
    "metal_device_problem",
    "cuda_device_problem",
]
