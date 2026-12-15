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
"""

import contextlib
import struct
from functools import lru_cache

import numpy as np

from . import METAL_AVAILABLE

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


def make_const_buffer(device, value):
    """Create a Metal buffer containing a single uint32 constant."""
    return require_buffer(
        device.newBufferWithBytes_length_options_(
            struct.pack("I", value), 4, Metal.MTLResourceStorageModeShared
        ),
        4,
    )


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

    Extracts real/imag as float32, builds upper-triangle pair indices,
    dispatches the kernel, and reads back the result.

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

    c_flat = np.ascontiguousarray(
        np.real(complex_signal).reshape(n_ef, C, T), dtype=np.float32
    )
    s_flat = np.ascontiguousarray(
        np.imag(complex_signal).reshape(n_ef, C, T), dtype=np.float32
    )

    # Upper-triangle pair indices
    idx_i, idx_j = [], []
    for i in range(C):
        for j in range(i, C):
            idx_i.append(i)
            idx_j.append(j)
    idx_i = np.array(idx_i, dtype=np.uint32)
    idx_j = np.array(idx_j, dtype=np.uint32)
    n_pairs = len(idx_i)

    # Metal buffers
    buf_s = require_buffer(
        device.newBufferWithBytes_length_options_(
            s_flat.tobytes(), s_flat.nbytes, Metal.MTLResourceStorageModeShared
        ),
        s_flat.nbytes,
    )
    buf_c = require_buffer(
        device.newBufferWithBytes_length_options_(
            c_flat.tobytes(), c_flat.nbytes, Metal.MTLResourceStorageModeShared
        ),
        c_flat.nbytes,
    )
    out_nbytes = n_ef * C * C * 4
    buf_out = require_buffer(
        device.newBufferWithLength_options_(
            out_nbytes, Metal.MTLResourceStorageModeShared
        ),
        out_nbytes,
    )
    buf_pi = require_buffer(
        device.newBufferWithBytes_length_options_(
            idx_i.tobytes(), idx_i.nbytes, Metal.MTLResourceStorageModeShared
        ),
        idx_i.nbytes,
    )
    buf_pj = require_buffer(
        device.newBufferWithBytes_length_options_(
            idx_j.tobytes(), idx_j.nbytes, Metal.MTLResourceStorageModeShared
        ),
        idx_j.nbytes,
    )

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
