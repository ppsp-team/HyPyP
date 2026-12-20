"""
Shared Metal dispatch logic for all pairwise sync metric kernels.

All kernels share the same buffer layout:
- buffer(0): s (imaginary parts), float32
- buffer(1): c (real parts), float32
- buffer(2): output, float32
- buffer(3): pair indices i, uint32
- buffer(4): pair indices j, uint32
- buffer(5-8): constants (n_ef, n_ch, n_t, n_pairs)

ACCorr uses an extended layout with buffer(2) = angle and buffer(3) = output,
so it has its own dispatch function.

Memory
------
Two measures keep GPU memory flat across a long surrogate loop:

1. A single command queue per device, cached by ``_get_command_queue``.
   Command queues are device-limited; creating one per dispatch exhausts the
   ceiling and ``newCommandQueue()`` then returns ``None`` (the historical
   crash).
2. The dispatch runs inside an ``objc.autorelease_pool()`` so the autoreleased
   command buffer and encoder are reclaimed on each call.

Metal buffers are not released by hand. From PyObjC 13 on, a buffer returned
by a ``new...`` method is owned by its Python proxy and freed when the proxy
is collected; an explicit ``.release()`` then frees it twice and segfaults
(issue #349). PyObjC 12 kept one extra reference instead, so buffers leaked
unless released by hand. The ``metal`` extra therefore requires PyObjC >= 13,
where both the crash and the leak are gone (measured on an M4 Max over 1000
calls per kernel: allocated GPU memory stays at 0.5 MB).

Failures
--------
A buffer the device cannot allocate (``new...`` returns ``None``) and a
command buffer that does not complete both raise instead of returning the
zero-initialised output buffer as if it were a result.

Every index the kernels compute is a 32-bit unsigned integer. An input too
large for that range is refused before dispatch (issue #298), because the
index would wrap around silently and the kernel would write the values of
one slice over another while the command buffer still reports success.
"""

import contextlib
import struct
from functools import lru_cache

import numpy as np

from . import METAL_AVAILABLE
from ._float32_range import channel_scale_factors, multiply_into

if METAL_AVAILABLE:
    import Metal

    try:
        import objc

        # Drains the autoreleased Metal temporaries (command buffer and
        # encoder) at the end of each call. Without a pool draining in a
        # tight Python loop they accumulate on the top-level autorelease
        # pool until the device refuses a new command queue
        # (``newCommandQueue()`` returns None) — the long-run leak.
        _autorelease_pool = objc.autorelease_pool
    except ImportError:  # pragma: no cover - objc ships with pyobjc Metal
        _autorelease_pool = contextlib.nullcontext
else:  # pragma: no cover - only exercised without PyObjC Metal
    _autorelease_pool = contextlib.nullcontext


# The kernels index their buffers with Metal's 32-bit ``uint``. The largest
# element count they address is ``n_ef * n_ch * n_t`` in the input buffers
# and ``n_ef * n_ch * n_ch`` in the output buffer; the thread count
# ``n_ef * n_pairs`` is never larger than the latter. Each count must stay at
# or below 2**32 so that its last index, count - 1, fits in a uint.
UINT32_INDEX_LIMIT = 2**32


def check_index_range(n_ef, n_ch, n_t):
    """
    Refuse an input whose element counts overflow the kernels' 32-bit indices.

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
        If ``n_ef * n_ch * max(n_t, n_ch)`` exceeds ``2**32``. Past that size
        the index wraps around: measured on an M4 Max with ``n_ef = 1025``,
        ``n_ch = 2048`` and ``n_t = 2``, the last epoch was written over the
        first, the last one was left at zero, and the command buffer reported
        success (issue #298).

    Examples
    --------
    >>> check_index_range(1024, 2048, 2048)  # exactly 2**32 elements: accepted
    >>> check_index_range(1025, 2048, 2)  # doctest: +ELLIPSIS
    Traceback (most recent call last):
    ...
    ValueError: ...
    """
    largest = n_ef * n_ch * max(n_t, n_ch)
    if largest > UINT32_INDEX_LIMIT:
        raise ValueError(
            f"Input too large for the Metal kernels: {n_ef} epoch-frequency "
            f"slices of {n_ch} channels and {n_t} samples address {largest} "
            f"elements, above the {UINT32_INDEX_LIMIT} that their 32-bit "
            "indices can reach. Split the epochs into smaller batches or use "
            "another backend."
        )


def require_buffer(buffer, nbytes):
    """
    Return ``buffer``, or raise if the device could not allocate it.

    ``newBuffer...`` returns ``None`` instead of raising when the request
    exceeds the device's ``maxBufferLength`` or available memory.
    """
    if buffer is None:
        raise MemoryError(f"Metal could not allocate a buffer of {nbytes} bytes")
    return buffer


def check_completed(cmd_buffer):
    """
    Raise if a committed, waited-on command buffer did not complete.

    The output buffer is zero-initialised, so reading it after a failed
    command buffer (GPU timeout, page fault, out of memory) would return
    zeros that look like a valid connectivity matrix.
    """
    status = cmd_buffer.status()
    if status != Metal.MTLCommandBufferStatusCompleted:
        raise RuntimeError(
            f"Metal command buffer did not complete (status {status}): "
            f"{cmd_buffer.error()}"
        )


def with_undefined_macros(source):
    """
    Prepend the macros that decide when a kernel value is undefined.

    ``HYPYP_TOL`` is ``UNDEFINED_RATIO_TOL`` from ``hypyp.sync.base`` as a
    float literal, so the Metal kernels compare their ratios with the same
    tolerance as the other backends. ``HYPYP_MEASURABLE(p)`` is true for a
    finite power above zero, false for NaN and infinity. A NaN written
    through ``cond ? value : NAN`` survives the default compile options,
    fast math included (measured on an M4 Max, run
    P4-ZERO-003-metal-nan-semantics).

    Parameters
    ----------
    source : str
        Metal Shading Language source of one kernel.

    Returns
    -------
    str
        The same source behind the three ``#define`` lines.
    """
    from ..base import UNDEFINED_RATIO_TOL

    return (
        f"#define HYPYP_TOL {UNDEFINED_RATIO_TOL!r}f\n"
        "#define HYPYP_NAN NAN\n"
        "#define HYPYP_MEASURABLE(p) ((p) > 0.0f && (p) <= FLT_MAX)\n" + source
    )


def make_const_buffer(device, value):
    """Create a Metal buffer containing a single uint32 constant."""
    return require_buffer(
        device.newBufferWithBytes_length_options_(
            struct.pack("I", value), 4, Metal.MTLResourceStorageModeShared
        ),
        4,
    )


@lru_cache(maxsize=32)
def pair_indices(n_ch):
    """Return the upper-triangle channel pairs, diagonal included, as uint32.

    The pairs depend only on the channel count, so they are built once per
    count and reused: the Python double loop they replace cost 1.1 ms per call
    at 256 channels and 5.3 ms at 512 channels on an M4 Max, most of a PLI
    call at those sizes (#309). The order is the row-major order of
    ``np.triu_indices``, the order the kernels expect. The arrays are
    read-only because they are shared between calls; each call copies them
    into its own Metal buffers.

    Parameters
    ----------
    n_ch : int
        Number of channels C.

    Returns
    -------
    tuple of np.ndarray, each shape (C * (C + 1) // 2,), uint32
        Row and column index of every pair (i, j) with i <= j.

    Examples
    --------
    >>> rows, cols = pair_indices(3)
    >>> rows.tolist(), cols.tolist()
    ([0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2])
    """
    rows, cols = np.triu_indices(n_ch)
    rows = rows.astype(np.uint32)
    cols = cols.astype(np.uint32)
    rows.flags.writeable = False
    cols.flags.writeable = False
    return rows, cols


def buffer_from_array(device, array):
    """Create a shared Metal buffer holding a copy of a contiguous array.

    The array is handed to Metal as it is: PyObjC reads it through the buffer
    protocol, so no intermediate ``bytes`` copy is made.
    """
    array = np.ascontiguousarray(array)
    return require_buffer(
        device.newBufferWithBytes_length_options_(
            array, array.nbytes, Metal.MTLResourceStorageModeShared
        ),
        array.nbytes,
    )


def empty_float32_buffer(device, shape):
    """Allocate a shared float32 Metal buffer and a NumPy view of its memory.

    Writing into the view writes into the buffer the GPU reads, with no
    intermediate host copy.

    Parameters
    ----------
    device : MTLDevice
    shape : tuple of int

    Returns
    -------
    buffer : MTLBuffer
    view : np.ndarray, shape ``shape``, float32
        Writable, C-contiguous, backed by the buffer's shared memory.
    """
    nbytes = int(np.prod(shape)) * 4
    buffer = require_buffer(
        device.newBufferWithLength_options_(nbytes, Metal.MTLResourceStorageModeShared),
        nbytes,
    )
    view = np.frombuffer(buffer.contents().as_buffer(nbytes), dtype=np.float32)
    return buffer, view.reshape(shape)


def float32_buffer(device, source, shape, factor=None):
    """Create a shared Metal buffer holding ``source`` cast to float32.

    The cast writes straight into the buffer's shared memory, so neither a
    float32 copy of ``source`` nor a ``bytes`` copy of it exists on the host.
    The values are those of ``source.astype(np.float32)``, bit for bit. On an
    M4 Max with 256 MiB float32 inputs, this took a PLI call from 118 to
    106 ms and its traced host memory peak from 768 MiB to 16 MiB (#309).

    With ``factor``, the product ``source * factor`` is computed in float64
    and written in the same pass, bit for bit
    ``(source * factor).astype(np.float32)``, block by block on a pool of
    threads (``_float32_range.multiply_into``): the scaling into the float32
    range (#303) costs no host copy.

    Parameters
    ----------
    device : MTLDevice
    source : np.ndarray
        Real array (float64 or float32), any memory layout, reshapeable to
        ``shape``.
    shape : tuple of int
    factor : np.ndarray, optional
        float64, broadcastable to ``shape``; powers of two from
        ``_float32_range.channel_scale_factors``.

    Returns
    -------
    MTLBuffer
    """
    buffer, view = empty_float32_buffer(device, shape)
    if factor is None:
        np.copyto(view, source.reshape(shape), casting="same_kind")
    else:
        multiply_into(source.reshape(shape), factor, view)
    return buffer


@lru_cache(maxsize=8)
def _get_command_queue(device):
    """
    Return a command queue for ``device``, cached one-per-device.

    Command queues are a heavyweight, device-limited resource (the device
    refuses a new one past a small ceiling). Creating one per dispatch — as
    the original code did — exhausts that ceiling in a long surrogate loop
    and ``newCommandQueue()`` then returns ``None``. A single queue is the
    idiomatic Metal pattern: many command buffers are enqueued onto it.
    """
    return device.newCommandQueue()


def run_pairwise_kernel(complex_signal, compile_fn):
    """
    Shared dispatch for pairwise Metal kernels with standard buffer layout.

    Casts real/imag to float32 straight into shared Metal buffers, each
    channel scaled by a power of two into the float32 range, takes the
    cached upper-triangle pair indices, dispatches the kernel, and reads back
    the result.

    Parameters
    ----------
    complex_signal : np.ndarray, shape (E, F, C, T)
    compile_fn : callable -> (device, pipeline)

    Returns
    -------
    np.ndarray, shape (E, F, C, C), float32
    """
    device, pipeline = compile_fn()

    E, F, C, T = complex_signal.shape
    n_ef = E * F
    check_index_range(n_ef, C, T)

    # Metal buffers: real and imaginary parts cast to float32 in place, each
    # channel multiplied by the power of two that keeps it inside the float32
    # range (see _float32_range).
    shape = (n_ef, C, T)
    factor = channel_scale_factors(complex_signal).reshape(n_ef, C, 1)
    buf_s = float32_buffer(device, np.imag(complex_signal), shape, factor)
    buf_c = float32_buffer(device, np.real(complex_signal), shape, factor)
    out_nbytes = n_ef * C * C * 4
    buf_out = require_buffer(
        device.newBufferWithLength_options_(
            out_nbytes, Metal.MTLResourceStorageModeShared
        ),
        out_nbytes,
    )
    idx_i, idx_j = pair_indices(C)
    n_pairs = idx_i.size
    buf_pi = buffer_from_array(device, idx_i)
    buf_pj = buffer_from_array(device, idx_j)

    # Constant buffers, one uint32 each.
    buf_n_ef = make_const_buffer(device, n_ef)
    buf_n_ch = make_const_buffer(device, C)
    buf_n_t = make_const_buffer(device, T)
    buf_n_pairs = make_const_buffer(device, n_pairs)

    # Dispatch — wrapped in an autorelease pool so the autoreleased command
    # buffer / encoder are reclaimed each call (see the module docstring).
    with _autorelease_pool():
        queue = _get_command_queue(device)
        cmd_buffer = queue.commandBuffer()
        encoder = cmd_buffer.computeCommandEncoder()

        encoder.setComputePipelineState_(pipeline)
        encoder.setBuffer_offset_atIndex_(buf_s, 0, 0)
        encoder.setBuffer_offset_atIndex_(buf_c, 0, 1)
        encoder.setBuffer_offset_atIndex_(buf_out, 0, 2)
        encoder.setBuffer_offset_atIndex_(buf_pi, 0, 3)
        encoder.setBuffer_offset_atIndex_(buf_pj, 0, 4)
        encoder.setBuffer_offset_atIndex_(buf_n_ef, 0, 5)
        encoder.setBuffer_offset_atIndex_(buf_n_ch, 0, 6)
        encoder.setBuffer_offset_atIndex_(buf_n_t, 0, 7)
        encoder.setBuffer_offset_atIndex_(buf_n_pairs, 0, 8)

        total_threads = n_ef * n_pairs
        threads_per_group = min(256, pipeline.maxTotalThreadsPerThreadgroup())

        encoder.dispatchThreads_threadsPerThreadgroup_(
            Metal.MTLSize(total_threads, 1, 1),
            Metal.MTLSize(threads_per_group, 1, 1),
        )
        encoder.endEncoding()

        cmd_buffer.commit()
        cmd_buffer.waitUntilCompleted()
        check_completed(cmd_buffer)

        out_ptr = buf_out.contents()
        membuf = out_ptr.as_buffer(out_nbytes)
        result = np.frombuffer(membuf, dtype=np.float32).copy().reshape(n_ef, C, C)

    return result.reshape(E, F, C, C)
