"""
Metal kernel for Adjusted Circular Correlation (ACCorr).

ACCorr is the most complex metric — it requires a two-pass kernel:
- Pass 1: cross-products (cc, ss, cs, sc) → numerator + phase adjustments
- Pass 2: sin^2 adjusted phases → denominator

This module uses an extended buffer layout (3 input buffers: s, c, angle)
instead of the standard 2-buffer layout used by other metrics.
"""

import contextvars
import struct
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np

from . import METAL_AVAILABLE
from ._metal_dispatch import (
    _autorelease_pool,
    _get_command_queue,
    buffer_from_array,
    check_completed,
    check_index_range,
    empty_float32_buffer,
    make_const_buffer,
    pair_indices,
    require_buffer,
    with_undefined_macros,
)

if METAL_AVAILABLE:
    import Metal


_ACCORR_SHADER = """
#include <metal_stdlib>
using namespace metal;

kernel void accorr_kernel(
    device const float* s       [[buffer(0)]],
    device const float* c       [[buffer(1)]],
    device const float* angle   [[buffer(2)]],
    device float* out           [[buffer(3)]],
    device const uint* pairs_i  [[buffer(4)]],
    device const uint* pairs_j  [[buffer(5)]],
    constant uint& n_ef         [[buffer(6)]],
    constant uint& n_ch         [[buffer(7)]],
    constant uint& n_t          [[buffer(8)]],
    constant uint& n_pairs      [[buffer(9)]],
    uint gid                    [[thread_position_in_grid]])
{
    uint total = n_ef * n_pairs;
    if (gid >= total) return;

    uint ef_idx = gid / n_pairs;
    uint pair_idx = gid % n_pairs;
    uint i = pairs_i[pair_idx];
    uint j = pairs_j[pair_idx];
    uint base = ef_idx * n_ch * n_t;

    // Pass 1: cross-products over T
    float cc_sum = 0.0, ss_sum = 0.0, cs_sum = 0.0, sc_sum = 0.0;
    for (uint t = 0; t < n_t; t++) {
        float ci = c[base + i * n_t + t];
        float si = s[base + i * n_t + t];
        float cj = c[base + j * n_t + t];
        float sj = s[base + j * n_t + t];
        cc_sum += ci * cj;
        ss_sum += si * sj;
        cs_sum += ci * sj;
        sc_sum += si * cj;
    }

    float re_conj = cc_sum + ss_sum;
    float im_conj = -(cs_sum - sc_sum);
    float re_prod = cc_sum - ss_sum;
    float im_prod = cs_sum + sc_sum;

    float r_minus = sqrt(re_conj * re_conj + im_conj * im_conj);
    float r_plus  = sqrt(re_prod * re_prod + im_prod * im_prod);
    float num = r_minus - r_plus;

    float mean_diff = atan2(im_conj, re_conj);
    float mean_sum  = atan2(im_prod, re_prod);
    float n_adj = -0.5 * (mean_diff - mean_sum);
    float m_adj = mean_diff + n_adj;

    // Pass 2: sin^2 adjusted phases over T
    float sum_x2 = 0.0, sum_y2 = 0.0;
    for (uint t = 0; t < n_t; t++) {
        float ai = angle[base + i * n_t + t];
        float aj = angle[base + j * n_t + t];
        float sx = sin(ai - m_adj);
        float sy = sin(aj - n_adj);
        sum_x2 += sx * sx;
        sum_y2 += sy * sy;
    }

    float den = 2.0 * sqrt(sum_x2 * sum_y2);
    // Undefined when either phase does not spread around its adjusted mean,
    // sum sin^2 <= HYPYP_TOL * n_t; a NaN fails the comparison too.
    float limit = HYPYP_TOL * float(n_t);
    float accorr = (sum_x2 > limit && sum_y2 > limit) ? (num / den) : HYPYP_NAN;

    uint out_base = ef_idx * n_ch * n_ch;
    out[out_base + i * n_ch + j] = accorr;
    out[out_base + j * n_ch + i] = accorr;
}
"""


@lru_cache(maxsize=1)
def _compile_accorr():
    device = Metal.MTLCreateSystemDefaultDevice()
    options = Metal.MTLCompileOptions.new()
    library, error = device.newLibraryWithSource_options_error_(
        with_undefined_macros(_ACCORR_SHADER), options, None
    )
    if error:
        raise RuntimeError(f"Metal ACCorr shader failed: {error}")
    fn = library.newFunctionWithName_("accorr_kernel")
    pipeline, error = device.newComputePipelineStateWithFunction_error_(fn, None)
    if error:
        raise RuntimeError(f"Metal ACCorr pipeline failed: {error}")
    return device, pipeline


# Complex values normalised per block of epoch-frequency slices: 16 MiB of
# complex128, so at most a few blocks of intermediates exist at a time.
_BLOCK_ELEMENTS = 1 << 20
# Threads that prepare the blocks. Measured on an M4 Max (12 performance
# cores) with 8 threads: a call with 256 MiB float32 inputs went from 1574 to
# 289 ms, one with 16 MiB from 97 to 17.5 ms.
_PREP_THREADS = 8


def _prepare_inputs(device, complex_signal, shape):
    """Normalise the signal and write the three float32 inputs of the kernel.

    Computes ``z = x / |x|`` and ``angle(x)`` block by block over the
    epoch-frequency slices and casts each block straight into the shared
    buffers (s = imag(z), c = real(z), angle). The arithmetic is NumPy's,
    element by element, so the buffers are bit-identical to those of the
    whole-array computation whatever the blocks; block-wise, the host memory
    of a call no longer holds a complex copy of the whole input.

    This preparation is most of the time of a large call (1.42 s of 1.50 s
    with 256 MiB float32 inputs on an M4 Max, the GPU part being about
    80 ms), and NumPy releases the GIL inside these operations, so when there
    is more than one block they are prepared by a pool of ``_PREP_THREADS``
    threads, each writing its own slices. A call small enough to fit in one
    block runs in the calling thread, without a pool.

    Parameters
    ----------
    device : MTLDevice
    complex_signal : np.ndarray, shape (E, F, C, T), complex
    shape : tuple of int
        ``(E * F, C, T)``.

    Returns
    -------
    tuple of MTLBuffer
        ``(s, c, angle)``, float32.
    """
    n_ef, n_ch, n_t = shape
    x = complex_signal.reshape(shape)
    buf_s, s = empty_float32_buffer(device, shape)
    buf_c, c = empty_float32_buffer(device, shape)
    buf_a, a = empty_float32_buffer(device, shape)

    per_block = max(1, _BLOCK_ELEMENTS // (n_ch * n_t))
    n_blocks = -(-n_ef // per_block)
    if n_blocks > 1:
        # Smaller blocks than the memory bound so that every thread gets work.
        per_block = max(1, min(per_block, -(-n_ef // (4 * _PREP_THREADS))))

    def prepare(start):
        stop = start + per_block
        xk = x[start:stop]
        z = xk / np.abs(xk)
        s[start:stop] = np.imag(z)
        c[start:stop] = np.real(z)
        a[start:stop] = np.angle(xk)

    starts = range(0, n_ef, per_block)
    if n_blocks > 1:
        # NumPy keeps its floating-point error state (np.errstate) in a
        # context variable, which worker threads do not inherit: each block
        # runs in a copy of the caller's context so that the caller's
        # setting still applies.
        contexts = [contextvars.copy_context() for _ in starts]
        with ThreadPoolExecutor(max_workers=_PREP_THREADS) as pool:
            # list() re-raises the first exception of a block, if any.
            list(pool.map(lambda ctx, start: ctx.run(prepare, start), contexts, starts))
    else:
        for start in starts:
            prepare(start)
    return buf_s, buf_c, buf_a


def accorr_metal(complex_signal: np.ndarray) -> np.ndarray:
    """
    ACCorr via Metal. Two-pass kernel: cross-products + sin^2 denominator.

    Uses 3 input buffers (s, c, angle) instead of standard 2.
    """
    device, pipeline = _compile_accorr()

    E, F, C, T = complex_signal.shape
    n_ef = E * F
    check_index_range(n_ef, C, T)

    # Metal buffers — extended layout for ACCorr.
    shape = (n_ef, C, T)
    # A zero or non-finite sample gives a NaN phase, which the kernel turns
    # into a NaN row; BaseMetric.compute reports it.
    with np.errstate(divide="ignore", invalid="ignore"):
        buf_s, buf_c, buf_angle = _prepare_inputs(device, complex_signal, shape)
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
        encoder.setBuffer_offset_atIndex_(buf_angle, 0, 2)
        encoder.setBuffer_offset_atIndex_(buf_out, 0, 3)
        encoder.setBuffer_offset_atIndex_(buf_pi, 0, 4)
        encoder.setBuffer_offset_atIndex_(buf_pj, 0, 5)
        encoder.setBuffer_offset_atIndex_(buf_n_ef, 0, 6)
        encoder.setBuffer_offset_atIndex_(buf_n_ch, 0, 7)
        encoder.setBuffer_offset_atIndex_(buf_n_t, 0, 8)
        encoder.setBuffer_offset_atIndex_(buf_n_pairs, 0, 9)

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
