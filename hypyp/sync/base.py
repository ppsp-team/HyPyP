#!/usr/bin/env python
# coding=utf-8

"""
Base classes, einsum helpers, optional-dependency probing, and the
AUTO_PRIORITY benchmark dispatch table for the connectivity metrics.

This module is shared by every concrete metric in ``hypyp.sync``. It
exposes:

- ``BaseMetric`` — base class. Concrete metrics implement the
  ``_compute_*`` methods (``_compute_numpy`` at least) and rely on the
  shared backend-resolution, warning-fallback and dispatch logic.
- ``multiply_conjugate``, ``multiply_conjugate_time``,
  ``multiply_product`` — vectorised einsum kernels (numpy).
- ``multiply_conjugate_torch``, ``multiply_conjugate_time_torch`` —
  torch equivalents (only resolvable if torch is installed).
- ``AUTO_PRIORITY`` — benchmark-driven backend lookup table per
  ``{metric_name: {platform: [gpu_backend, fallback]}}``.
- Capability flags ``TORCH_AVAILABLE``, ``MPS_AVAILABLE``,
  ``CUDA_AVAILABLE``, ``NUMBA_AVAILABLE``, ``METAL_AVAILABLE``,
  ``CUPY_AVAILABLE`` — probed at import time so concrete metric classes
  don't have to retry.

Design note
-----------
``AUTO_PRIORITY`` is intentionally kept as a Python dict (not
externalised to a YAML file) for three reasons:

1. The values are not user-tunable — they are derived from benchmark
   runs and need re-derivation if the kernels change. The table was
   first compiled from runs made in April 2026 on a Mac M4 Max (131
   rows) and a Narval A100 (111 rows), whose scripts and results are
   not in this repository. The harness in ``benchmarks/`` measured it
   again in December 2026 on a Mac M4 Max, an NVIDIA A100 node and a
   CPU-only node, and its results are in ``benchmarks/results/``; the
   CUDA order of the einsum metrics rests on them. Putting the values in
   YAML would wrongly suggest they are configuration knobs.
2. A caller who wants another order passes a list of backend names as
   ``optimization`` (``optimization=['metal', 'torch']``), which is the
   override path users actually need.
3. The table is short (9 entries) and sits next to its rationale
   comment block; a YAML file would split the explanation from the
   data.

If a future benchmark changes the optimal backend, the change should
be a code edit that names the benchmark it rests on — not a config
change.
"""

import threading
import warnings
from abc import ABC
from typing import Optional

import numpy as np


# Check optional dependency availability
def _is_absent(exc: BaseException, package: str) -> bool:
    """True if `exc` only says that the optional `package` is not installed.

    Any other failure (a missing shared library, an incompatible version, an
    error while probing a device) means the package is installed but
    unusable, which deserves a warning instead of a silent fallback.
    """
    return isinstance(exc, ModuleNotFoundError) and exc.name == package


try:
    import torch

    TORCH_AVAILABLE = True
    MPS_AVAILABLE = torch.backends.mps.is_available()
    CUDA_AVAILABLE = torch.cuda.is_available()
except Exception as exc:
    TORCH_AVAILABLE = False
    MPS_AVAILABLE = False
    CUDA_AVAILABLE = False
    if not _is_absent(exc, "torch"):
        warnings.warn(
            "torch is installed but could not be loaded "
            f"({type(exc).__name__}: {exc}). The torch backends are disabled.",
            UserWarning,
        )

try:
    import numba

    NUMBA_AVAILABLE = True
except Exception as exc:
    NUMBA_AVAILABLE = False
    if not _is_absent(exc, "numba"):
        warnings.warn(
            "numba is installed but could not be loaded "
            f"({type(exc).__name__}: {exc}). The numba backend is disabled.",
            UserWarning,
        )

# numba's "workqueue" threading layer aborts the whole process, with
# "Concurrent access has been detected", when two Python threads run parallel
# (prange) code at the same time; the abort cannot be caught. numba falls back
# to it when neither "tbb" nor "omp" can be loaded, which is the case of a
# plain pip install on macOS (no tbb wheel, no libomp). The "omp" and "tbb"
# layers accept concurrent callers, and serialising them there is costly: on a
# Linux x86_64 node (omp layer), a lock around every kernel made six threads
# 1.1 to 2.2 times slower than without it.
# See https://numba.readthedocs.io/en/stable/user/threading-layer.html

# Layers numba tries, in order, for each value of NUMBA_THREADING_LAYER. GNU
# OpenMP is not fork-safe, so "forksafe" is taken to skip "omp", which is the
# conservative reading: it can only make the lock be taken more often.
_NUMBA_LAYER_CANDIDATES = {
    "safe": ("tbb",),
    "threadsafe": ("tbb", "omp"),
    "forksafe": ("tbb", "workqueue"),
}


def _numba_layer_needs_lock():
    """
    Tell whether numba runs, or will run, parallel code on its workqueue layer.

    Returns
    -------
    bool
        True when the layer is, or is predicted to be, ``workqueue``, and when
        the prediction cannot be made. False when it is ``tbb`` or ``omp``.

    Notes
    -----
    Once numba has launched its threads, ``numba.threading_layer()`` names the
    layer in use. Before that, the layer is predicted the way numba chooses it:
    the candidates of ``NUMBA_THREADING_LAYER`` in order (for ``default``, the
    order of ``numba.config.THREADING_LAYER_PRIORITY``), keeping the first one
    whose extension module imports.
    """
    import importlib

    import numba

    try:
        return numba.threading_layer() == "workqueue"
    except ValueError:
        pass  # threads not launched yet: predict numba's choice
    requested = str(numba.config.THREADING_LAYER).lower()
    if requested == "default":
        priority = getattr(numba.config, "THREADING_LAYER_PRIORITY", None)
        candidates = tuple(priority) if priority else ("tbb", "omp", "workqueue")
    else:
        candidates = _NUMBA_LAYER_CANDIDATES.get(requested, (requested,))
    for layer in candidates:
        if layer == "workqueue":
            return True
        if layer not in ("tbb", "omp"):
            break
        try:
            importlib.import_module(f"numba.np.ufunc.{layer}pool")
        except ImportError:
            continue
        return False
    return True


class _NumbaKernelLock:
    """
    Process-wide lock around the numba kernels, taken only on the workqueue layer.

    Used as ``with NUMBA_KERNEL_LOCK:`` around every numba kernel call of
    ``hypyp.sync``. One lock serves all kernels because the work queue is shared
    by all of them. Whether it is needed is decided once, at the first kernel
    call, and the answer is kept. Parallel numba code outside HyPyP, run in
    another thread at the same moment, is not covered.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._decide = threading.Lock()
        self._needed = None

    @property
    def needed(self):
        """bool: whether kernel calls are serialised in this process."""
        if self._needed is None:
            with self._decide:
                if self._needed is None:
                    try:
                        self._needed = _numba_layer_needs_lock()
                    except Exception:
                        self._needed = True  # unknown numba: stay on the safe side
        return self._needed

    def __enter__(self):
        if self.needed:
            self._lock.acquire()
        return self

    def __exit__(self, *exc_info):
        if self._needed:
            self._lock.release()
        return False


NUMBA_KERNEL_LOCK = _NumbaKernelLock()

# Custom kernel backends
from .kernels import METAL_AVAILABLE, CUPY_AVAILABLE
from .kernels._float32_range import scaled_complex64
from . import kernels as _kernels


def _probe_device(backend: str):
    """Run the device probe of a custom-kernel backend (cached per process)."""
    if backend == "metal":
        return _kernels.metal_device_problem()
    return _kernels.cuda_device_problem()


def _device_problem(backend: str):
    """
    Say why a custom-kernel backend cannot run here, or ``None`` if it can.

    ``METAL_AVAILABLE`` and ``CUPY_AVAILABLE`` only say that the bindings
    import. This adds the device probe of ``hypyp.sync.kernels``: a GPU must
    exist and, for CUDA, a kernel must compile and run. The probe runs at
    the first call that needs it, not at import.

    Parameters
    ----------
    backend : {'metal', 'cuda_kernel'}
        Custom-kernel backend name.

    Returns
    -------
    str or None
        A short reason the backend cannot run, or ``None``.
    """
    if backend == "metal" and not METAL_AVAILABLE:
        return "PyObjC Metal is not available"
    if backend == "cuda_kernel" and not CUPY_AVAILABLE:
        return "CuPy is not available"
    return _probe_device(backend)


# ---------------------------------------------------------------------------
# Benchmark-driven GPU backend priority for optimization='auto'
# ---------------------------------------------------------------------------
# First compiled from benchmark runs of April 2026 on Mac M4 Max (131 rows) and
# Narval A100 (111 rows), whose scripts and results are not in this repository.
# The harness in benchmarks/ measured it again in December 2026 on a Mac M4
# Max, an NVIDIA A100 node and a CPU-only node (benchmarks/results/), under the
# rule of benchmarks/compare_auto_priority.py. The MPS order is confirmed as it
# stands; the CUDA order of the six einsum metrics follows that measurement.
# Format: {metric_name: {platform: [gpu_backend_1, gpu_backend_2]}}
# First available GPU backend in the list wins.
#
# 'auto' selects the best GPU backend only. Users choose CPU strategies
# explicitly: optimization=None (numpy) or optimization='numba'.
#
# A caller who wants another order passes a list of backend names instead
# of 'auto':
#   get_metric('plv', optimization=['metal', 'torch'])
#
# Rationale:
#   MPS — einsum metrics: torch wins (batched matrix ops via Apple MPS).
#          sign-based/accorr: Metal custom kernels win (sign() and circular
#          correlation are not vectorizable; torch OOMs at ≥512ch for PLI/wPLI).
#          No Metal kernels for einsum metrics (torch_mps dominates at all scales).
#   CUDA — einsum metrics: torch first. On the A100 (benchmarks/results/
#          narval-a100.md) torch is faster than cuda_kernel at all nine sizes,
#          16 to 512 channels and 10 x 256 to 200 x 2000 epochs x samples:
#          PLV 2.8-5.5x, CCorr 3.3-4.6x, Coh and ImCoh 1.8-2.2x, EnvCorr
#          2.0-3.4x, PowCorr 2.0-2.7x. It ran out of GPU memory at no size,
#          and both are float64 and agree with numpy within 1.5e-15. The
#          earlier note that torch runs out of memory at 512 channels was
#          measured again and holds for wPLI only, not for these metrics.
#          PLI, wPLI and ACCorr: cuda_kernel first. Torch is slower for PLI
#          and wPLI beyond 16 channels, and for wPLI it ran out of the A100's
#          40 GB at 512 channels; for ACCorr torch wins at four sizes of nine
#          only.
AUTO_PRIORITY = {
    # einsum metrics — torch wins on MPS and on CUDA
    "plv": {"mps": ["torch"], "cuda": ["torch", "cuda_kernel"]},
    "ccorr": {"mps": ["torch"], "cuda": ["torch", "cuda_kernel"]},
    "coh": {"mps": ["torch"], "cuda": ["torch", "cuda_kernel"]},
    "imcoh": {"mps": ["torch"], "cuda": ["torch", "cuda_kernel"]},
    "envcorr": {"mps": ["torch"], "cuda": ["torch", "cuda_kernel"]},
    "powcorr": {"mps": ["torch"], "cuda": ["torch", "cuda_kernel"]},
    # sign-based — custom kernels beat torch on both platforms
    "pli": {"mps": ["metal", "torch"], "cuda": ["cuda_kernel", "torch"]},
    "wpli": {"mps": ["metal", "torch"], "cuda": ["cuda_kernel", "torch"]},
    # accorr — custom kernels: Metal on MPS, cuda_kernel on CUDA
    "accorr": {"mps": ["metal", "torch"], "cuda": ["cuda_kernel", "torch"]},
}


# ---------------------------------------------------------------------------
# Undefined values: a zero denominator gives NaN on every backend
# ---------------------------------------------------------------------------
# A metric is undefined for a pair of channels when its formula is 0/0: a flat
# or zero channel, a constant phase (CCorr, ACCorr) or amplitude (EnvCorr,
# PowCorr), two channels whose phases coincide (wPLI), or NaN samples. Every
# backend then returns NaN, never 0: a 0 would state an absence of synchrony
# that was never measured, and compute_sync's epoch average (np.nanmean)
# would count it while it leaves a NaN out.
#
# Coh, ImCoh, PLV and PLI are invariant to the scale of each channel, so only
# an exactly zero or non-finite power makes them undefined: a threshold
# against the other channels would also reject a real channel recorded at a
# much smaller scale. For EnvCorr, PowCorr, CCorr, ACCorr and wPLI the
# degenerate inputs leave rounding residues rather than an exact zero, so each
# denominator is compared with its own scale, and a ratio at or below
# UNDEFINED_RATIO_TOL counts as zero. The ratios are:
#
#   EnvCorr  sum (e - mean e)^2 / sum e^2 per channel, e = |x|
#   PowCorr  the same with the power p = |x|^2
#   CCorr    sum sin^2(phi - mu) / n_times per channel, mu the circular mean
#   ACCorr   sum sin^2(phi - adjusted mean) / n_times, each channel of a pair
#   wPLI     sum |Im(x_i conj(x_j))| / sqrt(P_i P_j) per pair, P the power
#
# The tolerance is the square root of the float32 machine epsilon, 3.45e-4,
# a heuristic choice, not a value from the literature. It was set from a
# measurement on synthetic degenerate inputs of 1 to 10 000 samples at three
# scales, in float64 and in float32 with pairwise or serial sums (the largest
# residue ratio was 1.0e-7, in float32), and on the public example epochs in
# four bands from 7.5 to 45 Hz, whose smallest ratio was 0.026. One value
# serves every backend so that all of them make the same decision.
UNDEFINED_RATIO_TOL = float(np.sqrt(np.finfo(np.float32).eps))


def channel_power(complex_signal: np.ndarray) -> np.ndarray:
    """Power of each channel, the sum over time of ``|x|^2``.

    A NaN sample makes the power NaN (no ``nansum``), so that the channel
    counts as unmeasurable.

    Parameters
    ----------
    complex_signal : np.ndarray, shape (n_epochs, n_freq, n_channels, n_times)

    Returns
    -------
    np.ndarray, shape (n_epochs, n_freq, n_channels), float64
    """
    return np.sum(np.abs(complex_signal) ** 2, axis=-1)


def measurable_channels(power: np.ndarray) -> np.ndarray:
    """Channels whose power is finite and above zero (NaN counts as not)."""
    return np.isfinite(power) & (power > 0)


def spread_is_defined(values: np.ndarray) -> np.ndarray:
    """Channels whose values vary over time, relative to their own scale.

    True where ``sum((v - mean v)^2) > UNDEFINED_RATIO_TOL * sum(v^2)``; a
    NaN or infinite sample makes the comparison false. EnvCorr passes the
    envelope ``|x|`` and PowCorr the power ``|x|^2``.

    Parameters
    ----------
    values : np.ndarray, shape (..., n_times), real

    Returns
    -------
    np.ndarray of bool, shape (...)
    """
    with np.errstate(invalid="ignore"):
        deviation = values - np.mean(values, axis=-1, keepdims=True)
        return np.sum(deviation**2, axis=-1) > UNDEFINED_RATIO_TOL * np.sum(
            values**2, axis=-1
        )


def pair_mask(per_channel: np.ndarray) -> np.ndarray:
    """``(..., C)`` booleans to ``(..., C, C)``: true where both channels are."""
    return per_channel[..., :, None] & per_channel[..., None, :]


def set_diagonal(
    con: np.ndarray, measurable: np.ndarray, value: float = 0.0
) -> np.ndarray:
    """Write the diagonal by convention: ``value``, or NaN for a channel that
    is not measurable.

    The wPLI of a channel with itself is 0/0 on any input and PLI's is 0;
    both keep the documented value 0, while an unmeasurable channel gets NaN
    on its diagonal like the rest of its row.

    Parameters
    ----------
    con : np.ndarray, shape (..., C, C)
        Modified in place and returned.
    measurable : np.ndarray of bool, shape (..., C)
    value : float
    """
    k = np.arange(con.shape[-1])
    con[..., k, k] = np.where(measurable, value, np.nan)
    return con


# Channels named one by one in the warning; the rest are counted.
_UNDEFINED_CHANNELS_SHOWN = 10


def _channel_label(index: int, n_channels: int) -> str:
    """Name a stacked channel index as compute_sync lays the channels out.

    Channels of participant 1 come first, then those of participant 2, so
    with an even count index ``k`` is channel ``k % half`` of participant
    ``k // half + 1``.
    """
    if n_channels % 2:
        return f"index {index}"
    half = n_channels // 2
    return f"participant {index // half + 1} channel {index % half} (index {index})"


def warn_undefined_values(con: np.ndarray, metric: str, stacklevel: int = 3) -> None:
    """Warn once when a connectivity result holds undefined (NaN) values.

    The check reads the result only, so the warning is the same whatever
    backend computed it.

    Parameters
    ----------
    con : np.ndarray, shape (n_epochs, n_freq, n_channels, n_channels)
        Connectivity values of one metric.
    metric : str
        Metric name, used in the message.
    stacklevel : int
        Passed to ``warnings.warn``.

    Warns
    -----
    UserWarning
        If any value is NaN. The message gives the number of undefined
        channel pairs and names the channels that have no defined value in
        at least one epoch and frequency.
    """
    if not (isinstance(con, np.ndarray) and np.issubdtype(con.dtype, np.floating)):
        return
    undefined = np.isnan(con)
    if not undefined.any():
        return
    n_channels = con.shape[-1]
    upper = np.triu_indices(n_channels, k=1)
    pairs = undefined[..., upper[0], upper[1]]
    # A channel with no measurable signal makes its whole row NaN.
    lost = np.flatnonzero(undefined.all(axis=-1).any(axis=tuple(range(con.ndim - 2))))
    names = [
        _channel_label(int(k), n_channels) for k in lost[:_UNDEFINED_CHANNELS_SHOWN]
    ]
    if lost.size > _UNDEFINED_CHANNELS_SHOWN:
        names.append(f"and {lost.size - _UNDEFINED_CHANNELS_SHOWN} more")
    channels = (
        f" Channels with no defined value in at least one epoch and frequency: "
        f"{', '.join(names)}."
        if names
        else ""
    )
    warnings.warn(
        f"{metric!r} is undefined (NaN) for {int(pairs.sum())} of {pairs.size} "
        f"channel-pair values, each pair counted once per epoch and frequency."
        f"{channels} A value is undefined when its denominator is zero: a "
        f"flat or zero channel, a constant phase or amplitude, two channels "
        f"with the same phase, or NaN samples in the input. compute_sync "
        f"leaves NaN values out of its epoch average.",
        UserWarning,
        stacklevel=stacklevel,
    )


def multiply_conjugate(
    real: np.ndarray, imag: np.ndarray, transpose_axes: tuple
) -> np.ndarray:
    """
    Computes the product of a complex array and its conjugate efficiently.

    Parameters
    ----------
    real : np.ndarray
        Real part of the complex array
    imag : np.ndarray
        Imaginary part of the complex array
    transpose_axes : tuple
        Axes to transpose for matrix multiplication

    Returns
    -------
    product : np.ndarray
        Product of the array and its complex conjugate

    Notes
    -----
    Implements: product = (real x real.T + imag x imag.T) - i(real x imag.T - imag x real.T)
    """
    formula = "jilm,jimk->jilk"
    product = (
        np.einsum(formula, real, real.transpose(transpose_axes))
        + np.einsum(formula, imag, imag.transpose(transpose_axes))
        - 1j
        * (
            np.einsum(formula, real, imag.transpose(transpose_axes))
            - np.einsum(formula, imag, real.transpose(transpose_axes))
        )
    )

    return product


def multiply_conjugate_time(
    real: np.ndarray, imag: np.ndarray, transpose_axes: tuple
) -> np.ndarray:
    """
    Computes the product of a complex array and its conjugate without collapsing time dimension.

    Similar to multiply_conjugate, but preserves the time dimension, which is
    needed for certain connectivity metrics like wPLI.

    Parameters
    ----------
    real : np.ndarray
        Real part of the complex array
    imag : np.ndarray
        Imaginary part of the complex array
    transpose_axes : tuple
        Axes to transpose for matrix multiplication

    Returns
    -------
    product : np.ndarray
        Product of the array and its complex conjugate with time dimension preserved
    """
    formula = "jilm,jimk->jilkm"
    product = (
        np.einsum(formula, real, real.transpose(transpose_axes))
        + np.einsum(formula, imag, imag.transpose(transpose_axes))
        - 1j
        * (
            np.einsum(formula, real, imag.transpose(transpose_axes))
            - np.einsum(formula, imag, real.transpose(transpose_axes))
        )
    )

    return product


def multiply_product(
    real: np.ndarray, imag: np.ndarray, transpose_axes: tuple
) -> np.ndarray:
    """
    Computes the product of two complex arrays (not conjugate) efficiently.

    Unlike multiply_conjugate, this computes z1 * z2 instead of z1 * conj(z2).
    Used in the adjusted circular correlation (accorr) metric.

    Parameters
    ----------
    real : np.ndarray
        Real part of the complex array
    imag : np.ndarray
        Imaginary part of the complex array
    transpose_axes : tuple
        Axes to transpose for matrix multiplication

    Returns
    -------
    product : np.ndarray
        Product of the array with itself (non-conjugate)
    """
    formula = "jilm,jimk->jilk"
    product = (
        np.einsum(formula, real, real.transpose(transpose_axes))
        - np.einsum(formula, imag, imag.transpose(transpose_axes))
        + 1j
        * (
            np.einsum(formula, real, imag.transpose(transpose_axes))
            + np.einsum(formula, imag, real.transpose(transpose_axes))
        )
    )

    return product


def multiply_conjugate_torch(c, s):
    """
    Compute z * conj(z) using torch tensors, collapsing time dimension.

    Torch equivalent of :func:`multiply_conjugate`. Uses the einsum convention
    ``e=epoch, f=freq, i=ch_row, j=ch_col, t=time``.

    Parameters
    ----------
    c : torch.Tensor
        Real part, shape (E, F, C, T).
    s : torch.Tensor
        Imaginary part, shape (E, F, C, T).

    Returns
    -------
    torch.Tensor
        Complex product, shape (E, F, C, C).
    """
    formula = "efit,efjt->efij"
    import torch

    return (torch.einsum(formula, c, c) + torch.einsum(formula, s, s)) - 1j * (
        torch.einsum(formula, c, s) - torch.einsum(formula, s, c)
    )


def multiply_conjugate_time_torch(c, s):
    """
    Compute z * conj(z) using torch tensors, preserving time dimension.

    Torch equivalent of :func:`multiply_conjugate_time`. Produces a 5D tensor
    ``(E, F, C, C, T)`` — can be very large for high channel counts.

    Parameters
    ----------
    c : torch.Tensor
        Real part, shape (E, F, C, T).
    s : torch.Tensor
        Imaginary part, shape (E, F, C, T).

    Returns
    -------
    torch.Tensor
        Complex product, shape (E, F, C, C, T).
    """
    formula = "efit,efjt->efijt"
    import torch

    return (torch.einsum(formula, c, c) + torch.einsum(formula, s, s)) - 1j * (
        torch.einsum(formula, c, s) - torch.einsum(formula, s, c)
    )


class BaseMetric(ABC):
    """
    Base class for connectivity metrics.

    A metric inherits from this class, sets ``_dispatch_via_table = True`` and
    implements ``_compute_numpy`` plus any of the optional ``_compute_numba``,
    ``_compute_torch``, ``_compute_metal`` and ``_compute_cuda``. Backend
    selection, capability checks and dispatch are then handled here.

    A subclass of an existing metric that adds a ``_compute_*`` method for a
    backend its parent does not implement must set ``_dispatch_via_table =
    True`` itself for that method to be used.

    A subclass that overrides ``compute`` and does not set the flag itself
    follows the earlier contract, whether it derives from this class or from a
    built-in metric: it is granted whatever backend is requested and
    available, and is itself responsible for honouring ``self._backend``.

    Parameters
    ----------
    optimization : str, list of str or None, optional
        Optimization strategy for computation. Options:
        - None or 'numpy': standard numpy (default)
        - 'auto': best backend for this metric and platform (see
          ``_resolve_auto`` and ``AUTO_PRIORITY``)
        - 'numba': numba JIT compilation (falls back to numpy if unavailable)
        - 'torch': PyTorch with auto-detected GPU (falls back gracefully)
        - 'metal': Apple Metal kernels (falls back to numpy if unavailable)
        - 'cuda_kernel': CUDA kernels through CuPy (falls back to numpy if
          unavailable)
        - a list of these backend names, such as ``['metal', 'numba']``:
          the first backend that can run is used, numpy with a warning when
          none can (see ``_resolve_list``)

    Attributes
    ----------
    optimization : str or None
        The requested optimization.
    name : str
        The name of the metric (class attribute to be defined by subclasses).
    """

    name: str = "base"

    #: Whether ``compute`` dispatches through ``_BACKEND_METHODS`` and backend
    #: selection checks which ``_compute_*`` methods exist. ``None`` means
    #: "inferred": yes, unless the class overrides ``compute``. The built-in
    #: metrics override ``compute`` only to carry a docstring, so they set
    #: the flag explicitly; so should a new metric written the same way.
    #: The flag vouches for the ``compute`` of the class that sets it: a
    #: descendant that overrides ``compute`` again may add backends of its
    #: own there, so it is no longer capability-checked unless it sets the
    #: flag too. Setting it back to ``None`` in a descendant does not restore
    #: the inference: the nearest class of the MRO that sets ``True`` or
    #: ``False`` decides.
    _dispatch_via_table: Optional[bool] = None

    #: Maps a backend name to the method implementing it. This table is the
    #: single source of truth for dispatch: ``compute`` looks the backend up
    #: here, so an unrecognised backend raises ``ValueError`` instead of silently
    #: falling through to numpy, and ``supports`` derives capability from the
    #: methods a subclass actually defines rather than from a hand-kept list.
    _BACKEND_METHODS = {
        "numpy": "_compute_numpy",
        "numba": "_compute_numba",
        "torch": "_compute_torch",
        "metal": "_compute_metal",
        "cuda_kernel": "_compute_cuda",
    }

    #: Human-readable backend names, used in fallback warnings.
    _BACKEND_LABELS = {
        "numpy": "numpy",
        "numba": "numba",
        "torch": "torch",
        "metal": "Metal",
        "cuda_kernel": "CUDA",
    }

    def __init__(self, optimization=None):
        self.optimization = optimization
        self._backend, self._device = self._resolve_optimization(optimization)

    @classmethod
    def supports(cls, backend: str) -> bool:
        """
        Whether this metric implements ``backend``.

        Capability is derived from the presence of the corresponding
        ``_compute_*`` method, so it cannot drift out of sync with the code.
        Not every metric has every backend — Metal kernels exist only for the
        sign-based metrics and ACCorr, because torch on MPS is faster for the
        einsum metrics at every channel count (see ``AUTO_PRIORITY``).

        A subclass written against the earlier contract, which overrides
        ``compute`` and branches on ``self._backend`` itself, cannot be
        inspected this way. Unless it sets ``_dispatch_via_table`` itself, it
        is trusted with every known backend, exactly as before the capability
        check existed. This holds for a subclass of a built-in metric too.

        Parameters
        ----------
        backend : str
            One of ``'numpy'``, ``'numba'``, ``'torch'``, ``'metal'``,
            ``'cuda_kernel'``. An unknown name returns ``False``.

        Returns
        -------
        bool
            True if the metric can run on ``backend``.

        Examples
        --------
        >>> from hypyp.sync import PLI, PLV
        >>> PLI.supports('metal'), PLV.supports('metal')
        (True, False)
        """
        method = cls._BACKEND_METHODS.get(backend)
        if method is None:
            return False
        if not cls._checks_capability():
            return True
        return cls._implements(backend)

    @classmethod
    def _implements(cls, backend: str) -> bool:
        """Whether the class has a real ``_compute_*`` method for ``backend``.

        The default ``_compute_numpy`` of this class only raises, and a
        non-callable attribute is a placeholder: neither is an implementation.

        A backend also counts only if the class that adopted the table
        dispatch (the one that sets ``_dispatch_via_table``) already had a
        method for it. Before the table, the ``compute`` of each built-in
        metric called a fixed set of ``_compute_*`` methods: a descendant
        could override one of them, but a method it added for another backend
        was never called. The 0.6 series changes no computed value, so such a
        method stays unused until the descendant sets the flag itself.
        """

        def is_implementation(candidate) -> bool:
            return callable(candidate) and (
                candidate is not BaseMetric.__dict__["_compute_numpy"]
            )

        method = cls._BACKEND_METHODS.get(backend)
        if not method or not is_implementation(getattr(cls, method, None)):
            return False
        owner, _ = cls._dispatch_owner()
        if owner is None:
            return True
        # The flag may sit on a mixin: the class that adopted the dispatch is
        # then the metric class that brought the mixin in.
        adopters = [
            k for k in cls.__mro__ if issubclass(k, BaseMetric) and owner in k.__mro__
        ]
        mro = cls.__mro__
        for klass in mro[mro.index(adopters[-1]) :]:
            if method in klass.__dict__:
                # getattr, not __dict__: a classmethod or staticmethod is
                # callable only once its descriptor is resolved.
                return is_implementation(getattr(klass, method))
        return False

    @classmethod
    def _dispatch_owner(cls) -> tuple:
        """The nearest class of the MRO that sets ``_dispatch_via_table``, and
        the value it sets; ``(None, None)`` when no class does."""
        for klass in cls.__mro__:
            flag = klass.__dict__.get("_dispatch_via_table")
            if flag is not None:
                return klass, flag
        return None, None

    @classmethod
    def _dispatches_via_table(cls) -> bool:
        """Whether ``BaseMetric.compute`` dispatches for this class.

        Explicit when a class of the MRO sets ``_dispatch_via_table``.
        Otherwise inferred: a class that overrides ``compute`` is taken to do
        its own dispatch, as the contract was before ``compute`` became
        concrete.
        """
        owner, flag = cls._dispatch_owner()
        if owner is None:
            return cls.compute is BaseMetric.compute
        return flag

    @classmethod
    def _checks_capability(cls) -> bool:
        """Whether backend selection may rely on the ``_compute_*`` methods.

        True when the table dispatch is the only dispatch: the class uses it,
        and ``compute`` has not been overridden below the class that set the
        flag. A descendant that overrides ``compute`` again may handle
        backends there that no ``_compute_*`` method reveals.
        """
        if not cls._dispatches_via_table():
            return False
        owner, _ = cls._dispatch_owner()
        if owner is None:
            return True
        # The flag vouches for the compute that its owner resolves to, which
        # the owner need not define itself (a mixin, or a metric that keeps
        # the compute of this class). Compare the functions rather than the
        # classes that hold them: a descendant that rebinds the very same
        # function (``compute = PLV.compute``) has not changed the dispatch.
        mro = cls.__mro__

        def first_compute(classes: tuple):
            # A flag owner placed after every class that defines compute (a
            # mixin listed after BaseMetric) vouches for the table dispatch.
            return next(
                (k.__dict__["compute"] for k in classes if "compute" in k.__dict__),
                BaseMetric.__dict__["compute"],
            )

        return first_compute(mro) is first_compute(mro[mro.index(owner) :])

    @classmethod
    def _cpu_fallback(cls) -> tuple:
        """CPU backend used when no GPU backend can be selected: numba when it
        is installed and the metric supports it, numpy otherwise.

        A class that overrides ``compute`` is trusted with numba here, as it
        was before the capability check: it may handle numba in its own
        ``compute``. If it only delegates and no ``_compute_numba`` exists,
        the dispatch computes in numpy with a warning.
        """
        if NUMBA_AVAILABLE and cls.supports("numba"):
            return "numba", "cpu"
        return "numpy", "cpu"

    #: Device each backend runs on when it is selected from a list; torch
    #: is resolved by ``_resolve_torch``.
    _BACKEND_DEVICES = {
        "numpy": "cpu",
        "numba": "cpu",
        "metal": "mps",
        "cuda_kernel": "cuda",
    }

    @classmethod
    def _check_backend_list(cls, names) -> list:
        """
        Validate a list of backend names given as ``optimization``.

        Parameters
        ----------
        names : list or tuple of str
            Backend names in order of preference, each one of ``'numpy'``,
            ``'numba'``, ``'torch'``, ``'metal'``, ``'cuda_kernel'``.

        Returns
        -------
        list of str
            The names in their given order.

        Raises
        ------
        TypeError
            If an item is not a string.
        ValueError
            If the list is empty, or if a name is not the name of a backend.
            Names are case-sensitive, and ``'auto'`` cannot be listed.

        Examples
        --------
        >>> from hypyp.sync import PLI
        >>> PLI._check_backend_list(('metal', 'numba'))
        ['metal', 'numba']
        """
        names = list(names)
        valid = list(cls._BACKEND_METHODS)
        if not names:
            raise ValueError(
                f"optimization is an empty list: give at least one backend "
                f"name among {valid!r}."
            )
        not_strings = [name for name in names if not isinstance(name, str)]
        if not_strings:
            raise TypeError(
                f"A list given as optimization must hold backend names as "
                f"strings; got {not_strings!r}."
            )
        unknown = [name for name in names if name not in valid]
        if unknown:
            raise ValueError(
                f"Unknown backend name(s) in optimization: {unknown!r}. "
                f"Valid names: {valid!r}."
            )
        return names

    @classmethod
    def _resolve_list(cls, names: list) -> tuple:
        """
        Select the first backend of ``names`` that can run, in list order.

        A backend can run when the metric implements it and the machine has
        what it needs: numba for ``'numba'``, PyObjC Metal and a Metal device
        for ``'metal'``, CuPy and a GPU on which a kernel compiles and runs
        for ``'cuda_kernel'`` (see ``hypyp.sync.kernels``), and for
        ``'torch'`` a torch that sees a GPU (MPS or CUDA). A torch without a GPU is skipped, because a list
        of preferences names torch for its GPU; ``optimization='torch'``
        alone still runs torch on the CPU. ``'numpy'`` can always run.

        Backends that cannot run are skipped without a warning, so that one
        list serves every machine: ``['metal', 'cuda_kernel', 'numba']``
        selects Metal on a Mac, the CUDA kernels on an NVIDIA machine and
        numba elsewhere. When no backend of the list can run, the computation
        uses numpy and a warning gives the reason for each backend.

        Parameters
        ----------
        names : list of str
            Validated backend names (see ``_check_backend_list``).

        Returns
        -------
        backend : str
            Selected backend name.
        device : str
            Associated device (``'cpu'``, ``'mps'`` or ``'cuda'``).
        """
        if not TORCH_AVAILABLE:
            torch_reason = "torch is not installed"
        else:
            torch_reason = "torch sees no GPU"

        def machine_ready(name):
            # Evaluated only for the names actually reached, so a device
            # probe runs only when its backend is next in the list.
            if name == "numba":
                return NUMBA_AVAILABLE, "numba is not installed"
            if name == "torch":
                return (
                    TORCH_AVAILABLE and (MPS_AVAILABLE or CUDA_AVAILABLE),
                    torch_reason,
                )
            if name in ("metal", "cuda_kernel"):
                problem = _device_problem(name)
                return problem is None, problem
            return True, ""

        reasons = []
        for name in names:
            if not cls.supports(name):
                label = cls._BACKEND_LABELS.get(name, name)
                reasons.append(f"{name!r}: {cls.name!r} has no {label} implementation")
                continue
            ready, why = machine_ready(name)
            if not ready:
                reasons.append(f"{name!r}: {why}")
                continue
            if name == "torch":
                return cls._resolve_torch()
            return name, cls._BACKEND_DEVICES[name]
        warnings.warn(
            f"No backend of optimization={names!r} can run for {cls.name!r} "
            f"({'; '.join(reasons)}). Falling back to numpy.",
            UserWarning,
            stacklevel=4,
        )
        return "numpy", "cpu"

    @classmethod
    def _resolve_optimization(cls, optimization=None) -> tuple:
        """
        Resolves an optimization value to (backend, device).

        Implements fallback logic with warnings when requested
        optimization is not available.

        Parameters
        ----------
        optimization : str, list of str or None
            Requested optimization strategy:

            - ``None`` or ``'numpy'``: standard numpy, no acceleration
              (default).
            - ``'auto'``: best available backend, selected per-metric from
              the ``AUTO_PRIORITY`` table (benchmarks in
              ``benchmarks/results/``).
              See ``_resolve_auto`` for details.
            - ``'numba'``: JIT-compiled loops via numba. Falls back to numpy
              with a UserWarning if numba is not installed.
            - ``'torch'``: PyTorch tensors with auto-detected GPU (see
              ``_resolve_torch`` for device priority). Falls back to numpy
              with a UserWarning if torch is not installed.
            - ``'metal'``: Apple Metal compute shaders. Falls back to numpy
              with a UserWarning if PyObjC Metal is not available or finds
              no GPU device.
            - ``'cuda_kernel'``: Custom CUDA kernels via CuPy. Falls back
              to numpy with a UserWarning if CuPy is not available, sees no
              GPU, or cannot compile a kernel (missing CUDA headers).
            - a list (or tuple) of these backend names, such as
              ``['metal', 'numba']``: the first backend of the list that can
              run is used, CPU backends included, and numpy with a warning
              when none can. See ``_resolve_list``.

        Returns
        -------
        backend : str
            One of ``'numpy'``, ``'numba'``, ``'torch'``, ``'metal'``,
            ``'cuda_kernel'``.
        device : str
            One of ``'cpu'``, ``'mps'``, ``'cuda'``.

        Raises
        ------
        TypeError
            If a list holds something that is not a string.
        ValueError
            If ``optimization`` is unknown, or is a list that is empty or
            holds a name that is not a backend.

        Notes
        -----
        Fallback cascade for ``'auto'`` (per-metric, per-platform):
            Iterates ``AUTO_PRIORITY[metric][platform]`` and returns the
            first available backend the metric implements. An available
            backend the metric does not implement ends the search in numpy
            with a warning, unless the metric has no numpy implementation,
            in which case the search goes on. Falls back to numba → numpy if
            no GPU backend is available.

        Fallback cascade for explicit backends when unavailable:
            requested backend → numpy (with UserWarning)
        """
        if isinstance(optimization, (list, tuple)):
            return cls._resolve_list(cls._check_backend_list(optimization))

        if optimization == "auto":
            return cls._resolve_auto()

        if optimization is not None and (
            not isinstance(optimization, str)
            or optimization not in cls._BACKEND_METHODS
        ):
            raise ValueError(
                f"Unknown optimization {optimization!r}. Options: None, 'auto', "
                f"'numpy', 'numba', 'torch', 'metal', 'cuda_kernel', or a list "
                f"of these backend names such as ['metal', 'numba']."
            )

        if optimization is None or optimization == "numpy":
            return "numpy", "cpu"

        # Capability before availability: a backend the machine can run is
        # still useless if this metric has no implementation for it. Without
        # this check the backend was accepted and dispatch quietly returned a
        # numpy result — the caller believed they were on the GPU.
        if not cls.supports(optimization):
            label = cls._BACKEND_LABELS[optimization]
            warnings.warn(
                f"{cls.name!r} has no {label} implementation, falling back to "
                f"numpy. Use optimization='auto' to select the best backend "
                f"available for this metric.",
                UserWarning,
                stacklevel=3,
            )
            return "numpy", "cpu"

        if optimization == "numba":
            if NUMBA_AVAILABLE:
                return "numba", "cpu"
            warnings.warn(
                "numba not installed, falling back to numpy. "
                'Install with: pip install "hypyp[numba]"',
                UserWarning,
                stacklevel=3,
            )
            return "numpy", "cpu"

        if optimization == "torch":
            if TORCH_AVAILABLE:
                return cls._resolve_torch()
            warnings.warn(
                "torch not installed, falling back to numpy. "
                'Install with: pip install "hypyp[torch]"',
                UserWarning,
                stacklevel=3,
            )
            return "numpy", "cpu"

        if optimization in ("metal", "cuda_kernel"):
            if optimization == "metal" and not METAL_AVAILABLE:
                warnings.warn(
                    "PyObjC Metal not available, falling back to numpy. "
                    "Install with: pip install pyobjc-framework-Metal",
                    UserWarning,
                    stacklevel=3,
                )
                return "numpy", "cpu"
            if optimization == "cuda_kernel" and not CUPY_AVAILABLE:
                warnings.warn(
                    "CuPy not available, falling back to numpy. "
                    "Install with: pip install cupy-cuda12x",
                    UserWarning,
                    stacklevel=3,
                )
                return "numpy", "cpu"
            # The bindings import, but that does not prove a usable GPU:
            # without this probe, a machine with no device (a cluster CPU
            # node, a virtual machine) failed at the first computation.
            problem = _device_problem(optimization)
            if problem is None:
                return optimization, cls._BACKEND_DEVICES[optimization]
            warnings.warn(
                f"optimization={optimization!r} cannot run here: {problem}. "
                f"Falling back to numpy.",
                UserWarning,
                stacklevel=3,
            )
            return "numpy", "cpu"

        # Unreachable: the membership test above already rejected any other
        # value. Kept as a guard in case a backend is added to
        # _BACKEND_METHODS without a matching branch here.
        raise ValueError(f"Unknown optimization {optimization!r}.")

    @classmethod
    def _resolve_auto(cls) -> tuple:
        """
        Benchmark-driven backend selection, per metric and platform.

        Uses the ``AUTO_PRIORITY`` table, compiled from Mac M4 Max and
        Narval A100 benchmarks of April 2026 and measured again in December
        2026 (``benchmarks/results/``). Iterates the list of the metric for
        the platform and returns the first available backend the metric
        implements. An available
        backend the metric does not implement ends the search in numpy with
        a warning, unless the metric has no numpy implementation (see the
        comment in the loop).

        Returns
        -------
        backend : str
            Selected backend name.
        device : str
            Associated device (``'cpu'``, ``'mps'``, or ``'cuda'``).

        Notes
        -----
        Platform detection, in order: torch sees MPS → 'mps'; torch sees
        CUDA → 'cuda'; a Metal device exists → 'mps'; CuPy sees a GPU on
        which a kernel compiles and runs → 'cuda'; else 'cpu'. torch is
        therefore not needed to reach the Metal or CUDA kernels. The device
        probes of ``hypyp.sync.kernels`` run once per process, here and not
        at import. On the platform found, torch counts only when it sees
        that platform's GPU, so 'auto' never selects torch on the CPU.
        When a Metal or CUDA kernel ranked first cannot run on the device
        (for instance CUDA headers that CuPy cannot find) and a later
        backend is selected, a warning gives the reason.
        On CPU-only machines, warns and falls back to numba → numpy; the
        warning gives the reason when Metal or CuPy is installed but cannot
        run.

        To choose the order yourself, pass a list of backend names as
        ``optimization`` instead (see ``_resolve_list``).
        """
        if MPS_AVAILABLE:
            platform = "mps"
        elif CUDA_AVAILABLE:
            platform = "cuda"
        elif _device_problem("metal") is None:
            platform = "mps"
        elif _device_problem("cuda_kernel") is None:
            platform = "cuda"
        else:
            backend, device = cls._cpu_fallback()
            # A GPU library that is installed but cannot run is named with
            # its reason: a bare "No GPU available" would hide, for
            # instance, CUDA headers that CuPy cannot find.
            problems = [
                f"{label}: {_device_problem(name)}"
                for name, label, installed in (
                    ("metal", "Metal", METAL_AVAILABLE),
                    ("cuda_kernel", "CUDA kernels", CUPY_AVAILABLE),
                )
                if installed
            ]
            if problems:
                found = f"No usable GPU found ({'; '.join(problems)})."
            else:
                found = "No GPU available."
            warnings.warn(
                f"{found} optimization='auto' selects the best GPU backend. "
                f"Use optimization='numba' for CPU parallelism or "
                f"optimization=None for numpy. Falling back to CPU ({backend}).",
                UserWarning,
                stacklevel=4,
            )
            return backend, device

        priority = AUTO_PRIORITY.get(cls.name, {}).get(platform, [])
        torch_on_platform = TORCH_AVAILABLE and (
            MPS_AVAILABLE if platform == "mps" else CUDA_AVAILABLE
        )

        def can_run(backend):
            # The device probes are cached, so asking again costs nothing.
            if backend == "torch":
                return torch_on_platform
            if backend in ("metal", "cuda_kernel"):
                return _device_problem(backend) is None
            return False

        # Backends of the priority list this metric has no implementation for,
        # remembered so the fallback warning can give the real reason.
        unimplemented = []
        # Backends the metric implements but this machine cannot run, with
        # the reason, for the same warning.
        cannot_run = []
        # Kernel backends ranked above the one finally selected but whose
        # device cannot run them. Passing over them without a word would
        # hide, for instance, CUDA headers that CuPy cannot find, which is
        # the default state of some clusters: torch then runs instead of the
        # kernels the table prefers, and the user is never told why.
        skipped_kernels = []
        for backend in priority:
            if not cls.supports(backend):
                label = cls._BACKEND_LABELS.get(backend)
                # Earlier versions selected an available backend here even
                # though the metric has no implementation for it, and the
                # computation then ran in numpy without notice. The 0.6
                # series does not change computed values, so the selection
                # still ends in numpy, now with a warning. Moving on to the
                # next backend of the list instead is left to 0.7.0.
                # (A metric without a numpy implementation could not exist
                # in those versions, so for it the search simply goes on.)
                if label and can_run(backend) and cls._implements("numpy"):
                    warnings.warn(
                        f"{cls.name!r} has no {label} implementation: computing "
                        f"with numpy, as earlier versions did silently. The "
                        f"backends that follow in its AUTO_PRIORITY list are "
                        f"not tried.",
                        UserWarning,
                        stacklevel=4,
                    )
                    return "numpy", "cpu"
                if label:
                    unimplemented.append(label)
                continue
            if can_run(backend):
                if skipped_kernels:
                    warnings.warn(
                        f"optimization='auto' cannot use the preferred backend of "
                        f"{cls.name!r} on this machine "
                        f"({'; '.join(skipped_kernels)}). Using {backend!r} instead.",
                        UserWarning,
                        stacklevel=4,
                    )
                if backend == "torch":
                    return cls._resolve_torch()
                return backend, cls._BACKEND_DEVICES[backend]
            if backend == "torch":
                why = (
                    "torch is not installed"
                    if not TORCH_AVAILABLE
                    else f"torch does not see the {platform} GPU"
                )
            else:
                why = _device_problem(backend)
                skipped_kernels.append(f"{backend!r}: {why}")
            cannot_run.append(f"{backend!r}: {why}")

        # No GPU backend from priority list available — fall back. When a
        # backend was skipped for lack of an implementation, say so: "no GPU
        # backend available" would be false on a machine that has one.
        backend, device = cls._cpu_fallback()
        if unimplemented:
            reason = (
                f"{cls.name!r} has no {' or '.join(unimplemented)} "
                f"implementation, and no GPU backend of its AUTO_PRIORITY "
                f"list is available on platform '{platform}'."
            )
        else:
            reason = (
                f"No GPU backend available for {cls.name!r} on platform '{platform}'."
            )
        if cannot_run:
            reason = f"{reason[:-1]} ({'; '.join(cannot_run)})."
        warnings.warn(
            f"{reason} Falling back to CPU ({backend}).",
            UserWarning,
            stacklevel=4,
        )
        return backend, device

    @staticmethod
    def _resolve_torch() -> tuple:
        """
        Resolves the best available torch device, with warnings if no GPU found.

        Device priority: MPS > CUDA > CPU.

        MPS (Metal Performance Shaders) is Apple Silicon's GPU backend and is
        checked first. CUDA is checked second for NVIDIA GPUs on Linux/Windows.
        The two are mutually exclusive — a machine will have one or the other,
        never both. If neither is available, torch runs on CPU with a warning.

        Returns
        -------
        backend : str
            Always ``'torch'``.
        device : str
            One of ``'mps'``, ``'cuda'``, or ``'cpu'``.

        Notes
        -----
        MPS uses 32-bit float precision (``torch.float32``), so numerical
        results may differ from CPU/CUDA (64-bit) by up to ~1e-5. Tests
        should apply a looser tolerance when MPS is the active device.
        """
        if MPS_AVAILABLE:
            return "torch", "mps"
        if CUDA_AVAILABLE:
            return "torch", "cuda"
        warnings.warn("No GPU found, using torch on CPU", UserWarning, stacklevel=4)
        return "torch", "cpu"

    def compute(
        self, complex_signal: np.ndarray, n_samp: int, transpose_axes: tuple
    ) -> np.ndarray:
        """
        Compute the connectivity metric on the resolved backend.

        Dispatch is table-driven via ``_BACKEND_METHODS``: the backend chosen at
        construction selects the ``_compute_*`` method to run. Subclasses
        normally implement those methods and leave this one alone; a subclass
        that overrides ``compute`` itself bypasses the dispatch and is
        responsible for honouring ``self._backend``.

        Parameters
        ----------
        complex_signal : np.ndarray
            Complex analytic signals with shape (n_epochs, n_freq, 2*n_channels, n_times).
        n_samp : int
            Number of time samples.
        transpose_axes : tuple
            Axes to transpose for matrix multiplication.

        Returns
        -------
        con : np.ndarray
            Connectivity matrix with shape (n_epoch, n_freq, 2*n_ch, 2*n_ch).

        Raises
        ------
        NotImplementedError
            If the backend is numpy and the metric has no ``_compute_numpy``
            (a metric may implement an accelerated backend alone, but then
            cannot serve the default ``optimization=None``).
        ValueError
            If ``self._backend`` is not the name of a backend, or is a backend
            the metric has no ``_compute_*`` method for while it has no numpy
            implementation either. The message names the metric and the
            backends it does implement.

        Warns
        -----
        UserWarning
            If ``self._backend`` is a known backend the metric has no
            ``_compute_*`` method for. The computation then runs in numpy, as
            the earlier hand-written ``if/elif`` chain of each metric did
            without notice. Backend selection never produces this state for a
            built-in metric; it arises when ``_backend`` is set by hand, or in
            a subclass that overrides ``compute`` and delegates here.

        Notes
        -----
        Output precision depends on the backend and on the metric. The Metal
        kernels and torch on MPS compute in ``float32`` whatever the input;
        for the other combinations see each metric. On these two backends each
        channel is multiplied by a power of two at the cast to float32
        (``kernels._float32_range``): the nine metrics do not depend on the
        scale of a channel, so values change at most by float32 rounding,
        and signals of any amplitude stay inside the float32 range.

        A subclass of ``BaseMetric`` that does its own dispatch (see
        ``_dispatch_via_table``) may call ``super().compute(...)`` from its own
        ``compute``. The base method was then abstract with an empty body and
        returned ``None``; it still does for such a subclass. A subclass of a
        built-in metric that overrides ``compute`` and delegates to
        ``super().compute(...)`` gets the table dispatch, which looks the
        method up on the instance, so a ``_compute_*`` method it overrides is
        used. A method it adds for a backend its parent does not implement is
        used only if the subclass sets ``_dispatch_via_table`` itself;
        otherwise the warning or errors above apply to that backend.
        """
        if not self._dispatches_via_table():
            # Reached through super().compute() from a subclass that does its
            # own dispatch: behave as the former abstract method did.
            return None
        if not self._implements(self._backend):
            if self._backend == "numpy":
                raise NotImplementedError(
                    f"{type(self).__name__} must implement _compute_numpy "
                    f"(or override compute)."
                )
            implemented = [b for b in self._BACKEND_METHODS if self._implements(b)]
            if self._backend in self._BACKEND_METHODS and "numpy" in implemented:
                # The per-metric if/elif chains this dispatch replaces ended
                # in the numpy implementation. The 0.6 series changes no
                # computed value, so a known backend without a method still
                # computes in numpy, now with a warning.
                warnings.warn(
                    f"{self.name!r} has no "
                    f"{self._BACKEND_LABELS.get(self._backend, self._backend)} "
                    f"implementation: computing with numpy, as earlier "
                    f"versions did silently.",
                    UserWarning,
                    stacklevel=2,
                )
                con = self._compute_numpy(complex_signal, n_samp, transpose_axes)
                warn_undefined_values(con, self.name, stacklevel=4)
                return con
            raise ValueError(
                f"{self.name!r} cannot run on backend {self._backend!r}. "
                f"Backends implemented for this metric: {implemented}."
            )
        method = getattr(self, self._BACKEND_METHODS[self._backend])
        if self._backend == "torch" and self._device == "mps":
            # float32 backend: keep every channel inside the float32 range.
            # The Metal kernels do the same at their own cast.
            complex_signal = scaled_complex64(complex_signal)
        con = method(complex_signal, n_samp, transpose_axes)
        # Called from a metric's own compute, which compute_sync calls: four
        # levels up is the caller of compute_sync or of the metric.
        warn_undefined_values(con, self.name, stacklevel=4)
        return con

    def _compute_numpy(
        self, complex_signal: np.ndarray, n_samp: int, transpose_axes: tuple
    ) -> np.ndarray:
        """
        Reference implementation, in numpy.

        Every metric should provide this: it is the correctness oracle the
        accelerated backends are validated against, and the fallback target
        whenever a requested backend is unavailable or unimplemented. It is
        deliberately not an abstract method, so that a subclass written
        against the earlier contract (its own ``compute``) can still be
        instantiated; this default raises ``NotImplementedError``.

        Parameters
        ----------
        complex_signal : np.ndarray
            Complex analytic signals with shape (n_epochs, n_freq, 2*n_channels, n_times).
        n_samp : int
            Number of time samples.
        transpose_axes : tuple
            Axes to transpose for matrix multiplication.

        Returns
        -------
        con : np.ndarray
            Connectivity matrix with shape (n_epoch, n_freq, 2*n_ch, 2*n_ch).
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement _compute_numpy "
            f"(or override compute)."
        )
