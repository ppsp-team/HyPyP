"""
Shared CUDA dispatch logic for all pairwise sync metric kernels.

Provides ``run_pairwise_kernel``, the common launch + memory-management
routine used by every metric-specific CUDA kernel module
(``cuda_phase``, ``cuda_amplitude``, ``cuda_accorr``).

Uses CuPy ``RawKernel`` for inline CUDA source. All kernels run in
float64 — the NVIDIA A100 reference target has 9.7 TFLOPS of fp64
throughput, so the precision/speed trade-off favours fp64 there.
"""

from functools import lru_cache

import numpy as np

from . import CUPY_AVAILABLE

if CUPY_AVAILABLE:
    import cupy as cp


# Every CUDA kernel computes its indices as C ``int`` (32 bits, signed): the
# input offset ``ef * n_ch * n_t + i * n_t + t``, the output offset
# ``ef * n_ch * n_ch + i * n_ch + j``, the thread id and the thread bound
# ``n_ef * n_pairs``. The largest index of a buffer of ``count`` elements is
# ``count - 1``, so each buffer may hold at most 2**31 elements, and the bound
# ``n_ef * n_pairs`` must itself fit, that is stay below 2**31.
INT32_INDEX_LIMIT = 2**31


def check_index_range(n_ef, n_ch, n_t):
    """
    Refuse an input whose element counts overflow the kernels' 32-bit indices.

    Called before any data is copied to the device.

    Parameters
    ----------
    n_ef : int
        Number of epochs times number of frequency bands.
    n_ch : int
        Number of channels.
    n_t : int
        Number of time samples.

    Raises
    ------
    ValueError
        If ``n_ef * n_ch * n_t`` or ``n_ef * n_ch * n_ch`` exceeds ``2**31``,
        or if ``n_ef * n_pairs`` reaches it, with ``n_pairs = n_ch * (n_ch +
        1) / 2``. Past that size the indices wrap to negative values: measured
        on an H100 and an A100, the call then fails with
        ``cudaErrorIllegalAddress`` or ``cudaErrorInvalidAddressSpace``, after
        the inputs have been copied to the device, and the CUDA context of the
        process is left unusable (issue #298).

    Examples
    --------
    >>> check_index_range(131072, 16, 1024)  # exactly 2**31 input elements
    >>> check_index_range(131073, 16, 1024)  # doctest: +ELLIPSIS
    Traceback (most recent call last):
    ...
    ValueError: ...
    """
    n_pairs = n_ch * (n_ch + 1) // 2
    counts = {
        "input": n_ef * n_ch * n_t,
        "output": n_ef * n_ch * n_ch,
    }
    too_large = [name for name, count in counts.items() if count > INT32_INDEX_LIMIT]
    if n_ef * n_pairs >= INT32_INDEX_LIMIT:
        too_large.append("thread count")
    if too_large:
        largest = max(*counts.values(), n_ef * n_pairs)
        raise ValueError(
            f"Input too large for the CUDA kernels: {n_ef} epoch-frequency "
            f"slices of {n_ch} channels and {n_t} samples address {largest} "
            f"elements ({', '.join(too_large)}), above the {INT32_INDEX_LIMIT} "
            "that their 32-bit indices can reach. Split the epochs into "
            "smaller batches or use another backend."
        )


def with_undefined_macros(source):
    """
    Prepend the macros that decide when a kernel value is undefined.

    ``HYPYP_TOL`` is ``UNDEFINED_RATIO_TOL`` from ``hypyp.sync.base``, so the
    CUDA kernels compare their ratios with the same tolerance as the other
    backends. ``HYPYP_NAN`` builds a quiet NaN from its bits and
    ``HYPYP_MEASURABLE(p)`` is true for a finite power above zero (false for
    NaN and infinity); both rely only on intrinsics that NVRTC always
    provides, not on ``math.h``.

    Parameters
    ----------
    source : str
        CUDA C source of one kernel.

    Returns
    -------
    str
        The same source behind the three ``#define`` lines.
    """
    from ..base import UNDEFINED_RATIO_TOL

    return (
        f"#define HYPYP_TOL {UNDEFINED_RATIO_TOL!r}\n"
        "#define HYPYP_NAN __longlong_as_double(0x7ff8000000000000LL)\n"
        "#define HYPYP_MEASURABLE(p) ((p) > 0.0 && (p) <= 1.7976931348623157e308)\n"
        + source
    )


@lru_cache(maxsize=32)
def pair_indices(n_ch):
    """Return the upper-triangle channel pairs, diagonal included, as int32.

    The pairs depend only on the channel count, so they are built once per
    count and reused: the Python double loop they replace cost 1.2 ms per call
    at 256 channels, about a sixth of a PLI call on an H100 (#309). The order
    is the row-major order of ``np.triu_indices``, the order the kernels and
    the result scatter expect. The arrays are read-only because they are
    shared between calls; they stay on the host, and each call copies them to
    its own current device, so the cache is safe with several GPUs or threads.

    Parameters
    ----------
    n_ch : int
        Number of channels C.

    Returns
    -------
    tuple of np.ndarray, each shape (C * (C + 1) // 2,), int32
        Row and column index of every pair (i, j) with i <= j.

    Examples
    --------
    >>> rows, cols = pair_indices(3)
    >>> rows.tolist(), cols.tolist()
    ([0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2])
    """
    rows, cols = np.triu_indices(n_ch)
    rows = rows.astype(np.int32)
    cols = cols.astype(np.int32)
    rows.flags.writeable = False
    cols.flags.writeable = False
    return rows, cols


def run_pairwise_kernel(complex_signal, get_kernel_fn):
    """
    Shared dispatch for pairwise CUDA kernels.

    Builds the upper-triangle channel-pair index list, transfers the real
    and imaginary parts to the device as float64, launches one thread per
    ``(epoch*freq, pair)`` tuple, and reads the result back. Computing
    pairwise — rather than materialising the full ``(E, F, C, C, T)``
    cross-spectrum — keeps device memory bounded at high channel counts.

    Parameters
    ----------
    complex_signal : np.ndarray, shape (E, F, C, T)
        Complex analytic signals (epochs, freqs, channels, samples).
    get_kernel_fn : callable -> cupy.RawKernel
        Lazily compiles (and caches) the metric-specific CUDA kernel.

    Returns
    -------
    np.ndarray, shape (E, F, C, C), float64
        Connectivity matrix per (epoch, freq).

    Notes
    -----
    The device buffers return to CuPy's default memory pool when the call
    ends, and the next call of the same size reuses them, so repeated calls
    do not accumulate device memory. To give the memory back to the driver,
    call ``cupy.get_default_memory_pool().free_all_blocks()`` once the
    results are no longer needed.
    """
    E, F, C, T = complex_signal.shape
    n_ef = E * F
    check_index_range(n_ef, C, T)

    kernel = get_kernel_fn()

    c_flat = cp.asarray(
        np.ascontiguousarray(np.real(complex_signal).reshape(n_ef, C, T)),
        dtype=cp.float64,
    )
    s_flat = cp.asarray(
        np.ascontiguousarray(np.imag(complex_signal).reshape(n_ef, C, T)),
        dtype=cp.float64,
    )

    idx_i, idx_j = pair_indices(C)
    pairs_i = cp.asarray(idx_i)
    pairs_j = cp.asarray(idx_j)
    n_pairs = idx_i.size

    out = cp.zeros((n_ef, C, C), dtype=cp.float64)

    total_threads = n_ef * n_pairs
    block_size = 256
    grid_size = (total_threads + block_size - 1) // block_size

    kernel(
        (grid_size,),
        (block_size,),
        (s_flat, c_flat, out, pairs_i, pairs_j, n_ef, C, T, n_pairs),
    )

    # No free_all_blocks() here: it ran while this call's buffers were still
    # alive, so it released none of them, and it emptied the cached blocks of
    # any other CuPy code in the process (measured on H100 and A100, #309).
    return cp.asnumpy(out).reshape(E, F, C, C)
