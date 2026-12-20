"""
Power-of-two factors that keep each channel inside the float32 range.

The Metal kernels and torch on MPS compute in float32, whose normal range is
about 1e-38 to 3e38, so the power ``|x|^2`` of a sample overflows above about
2e19 and underflows below about 1e-19. Without scaling (measured on an M4 Max
with unit-variance noise times a factor), every metric on MPS and Metal PLI
and wPLI return NaN at factors of 1e-20 and below and of 1e20 and above, and
at 1e-13 (MEG in tesla) MPS Coh and PowCorr are NaN and MPS ImCoh and EnvCorr
are infinite. The nine metrics are invariant to a positive constant factor on
one channel, so each channel of each epoch and band is multiplied by a power
of two before, or while, the input is cast to float32. With it, every metric
on both backends stays within 3e-7 of a float64 reference from 1e-30 to 1e30.

A power of two changes only the exponent of a value, so the product is exact
and its rounding to float32 is the rounding of the scaled value. The Metal
kernels give the same bits after such a factor, and so does torch on MPS for
PLV, CCorr, ACCorr, PLI and wPLI; its Coh, ImCoh, EnvCorr and PowCorr do not,
even for one factor of 4 on the whole input, and move by up to 3e-7 (measured
on an M4 Max), which is the size of the change the scaling makes to them in
range.

The scaling is applied where each backend already casts its input: Metal PLI
and wPLI multiply while writing into the shared Metal buffers
(``_metal_dispatch.float32_buffer``), and torch on MPS gets its complex64
input from one multiplication that replaces its own cast
(``scaled_complex64``). Both multiply with ``multiply_into``, block by block
on a pool of threads, so no full-size temporary exists. Metal ACCorr is not
scaled: it
normalises every sample to unit modulus in float64 on the host before the
cast, so no float32 value it receives carries an amplitude.
"""

import contextvars
from concurrent.futures import ThreadPoolExecutor

import numpy as np

# Below this many samples a pass runs in the calling thread: a pool costs
# more than it saves on a small input.
_POOL_MIN_ELEMENTS = 1 << 20
# Threads of a pass; NumPy releases the GIL inside reductions and ufuncs.
# Measured on an M4 Max (12 performance cores) with 8 threads on a 1.2 GB
# complex128 input: the peaks took 28 ms in one thread, 8.8 ms on the pool.
_THREADS = 8
# The largest exponent whose power of two is a finite float64 factor: a
# channel whose peak is a subnormal float64 gets 2**1023 rather than an
# infinite factor.
_MAX_EXPONENT = 1023


def _over_blocks(task, leading, size):
    """Run ``task(index)`` for every index of the ``leading`` axes.

    On a pool of ``_THREADS`` threads when the array has at least
    ``_POOL_MIN_ELEMENTS`` samples, in the calling thread otherwise. NumPy
    keeps its floating-point error state (``np.errstate``) in a context
    variable, which worker threads do not inherit: each block runs in a copy
    of the caller's context, as in ``metal_accorr._prepare_inputs``.
    """
    indices = list(np.ndindex(*leading))
    if size >= _POOL_MIN_ELEMENTS and len(indices) > 1:
        contexts = [contextvars.copy_context() for _ in indices]
        with ThreadPoolExecutor(max_workers=_THREADS) as pool:
            # list() re-raises the first exception of a block, if any.
            list(pool.map(lambda ctx, index: ctx.run(task, index), contexts, indices))
    else:
        for index in indices:
            task(index)


def channel_scale_factors(complex_signal: np.ndarray) -> np.ndarray:
    """Power of two that brings each channel's peak component into [0.5, 1).

    The peak of a channel is the largest of ``|Re x|`` and ``|Im x|`` over
    time, a bound of its modulus within a factor ``sqrt(2)``: found with one
    maximum and one minimum of the float view, it needs no temporary array and
    no square, so it holds over the whole float64 range. After the factor,
    every component of the channel lies in (-1, 1) and its modulus below
    ``sqrt(2)``, far inside the float32 range whatever the input's scale. A
    channel whose peak is zero or not finite gets a factor of 1, so that it
    stays undefined (NaN) as on the other backends.

    When to use: on the input of a float32 backend only, at its cast to
    float32 (see the module docstring); the float64 backends have the range
    of float64 and are not scaled.

    Parameters
    ----------
    complex_signal : np.ndarray, shape (n_epochs, n_freq, n_channels, n_times)
        Analytic signals, any scale, any memory layout.

    Returns
    -------
    np.ndarray, shape (n_epochs, n_freq, n_channels, 1), float64
        Exact powers of two, to broadcast against the signal.

    Examples
    --------
    >>> x = np.full((1, 1, 2, 4), 3e-13 + 1e-13j)
    >>> x[..., 1, :] *= 1e30
    >>> f = channel_scale_factors(x)
    >>> np.abs(x.real * f).max(axis=-1)
    array([[[0.65970698, 0.52041704]]])
    """
    leading = complex_signal.shape[:-2]
    peak = np.empty(complex_signal.shape[:-1] + (1,), dtype=np.float64)

    def find_peak(index):
        block = complex_signal[index]
        if np.iscomplexobj(block) and block.strides[-1] == block.itemsize:
            # Contiguous samples: real and imaginary parts interleaved in one
            # float view, two reductions over it.
            parts = (block.view(block.real.dtype),)
        else:
            parts = (block.real, block.imag) if np.iscomplexobj(block) else (block,)
        top = np.max([p.max(axis=-1, keepdims=True) for p in parts], axis=0)
        bottom = np.min([p.min(axis=-1, keepdims=True) for p in parts], axis=0)
        peak[index] = np.maximum(top, -bottom)

    _over_blocks(find_peak, leading, complex_signal.size)

    in_range = np.isfinite(peak) & (peak > 0)
    _, exponent = np.frexp(np.where(in_range, peak, 1.0))
    exponent = np.where(in_range, np.maximum(exponent, -_MAX_EXPONENT), 0)
    return np.ldexp(1.0, -exponent)


def multiply_into(source: np.ndarray, factor: np.ndarray, out: np.ndarray) -> None:
    """Write ``source * factor`` into ``out``, cast to the dtype of ``out``.

    The product is computed in the common dtype of ``source`` and ``factor``
    (float64 for a float64 factor) and rounded once to the dtype of ``out``,
    so the result is bit for bit ``(source * factor).astype(out.dtype)``. It
    runs block by block over all axes but the last two, on the thread pool
    for a large array; NumPy casts through small buffers, so no full-size
    temporary exists.

    Parameters
    ----------
    source : np.ndarray, shape (..., n, m), real
    factor : np.ndarray, shape (..., n, 1) or (..., n, m), real
        Same leading axes as ``source``.
    out : np.ndarray, shape of ``source``, real
        Written in place; a float32 array or a view of a Metal buffer.

    Examples
    --------
    >>> out = np.empty((2, 1, 3), dtype=np.float32)
    >>> multiply_into(np.full((2, 1, 3), 3e30), np.full((2, 1, 1), 2.0**-102), out)
    >>> out[0, 0]
    array([0.59164566, 0.59164566, 0.59164566], dtype=float32)
    """

    def one(index):
        np.multiply(source[index], factor[index], out=out[index], casting="same_kind")

    _over_blocks(one, source.shape[:-2], source.size)


def scaled_complex64(complex_signal: np.ndarray) -> np.ndarray:
    """The complex64 input of torch on MPS, each channel inside the float32 range.

    MPS has no float64, so torch casts every input to complex64 on the host
    before moving it to the GPU, and a channel recorded at a large or small
    amplitude then overflows or underflows in float32. This function makes
    that cast itself: each channel is multiplied by the power of two of
    ``channel_scale_factors``, the product computed in float64 and written as
    complex64 in the same pass (``multiply_into``), so the torch cast that
    follows has nothing left to do. The values are bit for bit those of the
    scaled complex128 signal cast to complex64.

    The real and imaginary parts are multiplied as floats, never as a complex
    product, which would compute ``inf * 0`` for an infinite sample and turn
    it into ``inf + NaN j``.

    When to use: on the input of torch on MPS only; the Metal kernels scale
    at their own cast, and the float64 backends are not scaled.

    Parameters
    ----------
    complex_signal : np.ndarray, shape (n_epochs, n_freq, n_channels, n_times)
        Analytic signals, complex64 or complex128, any scale.

    Returns
    -------
    np.ndarray, same shape, complex64
        A scaled copy; the input is not modified.

    Examples
    --------
    >>> x = np.full((1, 1, 2, 4), 3e-13 + 1e-13j)
    >>> x[..., 1, :] *= 1e30
    >>> np.abs(scaled_complex64(x).real).max(axis=-1)
    array([[[0.65970695, 0.52041703]]], dtype=float32)
    """
    factor = channel_scale_factors(complex_signal)
    scaled = np.empty(complex_signal.shape, dtype=np.complex64)
    if complex_signal.strides[-1] == complex_signal.itemsize:
        # Contiguous samples: real and imaginary parts interleaved, one pass
        # over the float views, the factor broadcast over both parts.
        multiply_into(
            complex_signal.view(complex_signal.real.dtype),
            factor,
            scaled.view(np.float32),
        )
    else:
        multiply_into(complex_signal.real, factor, scaled.real)
        multiply_into(complex_signal.imag, factor, scaled.imag)
    return scaled
