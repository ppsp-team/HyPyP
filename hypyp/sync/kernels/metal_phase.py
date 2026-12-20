"""
Metal kernels for sign-based sync metrics on Apple Silicon.

Implements:

- ``pli_metal`` — Phase Lag Index.
- ``wpli_metal`` — Weighted Phase Lag Index.

These metrics operate on the imaginary part of the cross-spectrum and
cannot be efficiently expressed as batched einsum / BLAS operations
(the ``sign()`` step is not vectorisable on MPS), which makes custom
Metal compute shaders faster than torch-on-MPS at every channel count.
The shared launch routine ``_metal_dispatch.run_pairwise_kernel``
handles buffer allocation, command-encoder lifecycle, and dispatch
geometry.
"""

from functools import lru_cache

import numpy as np

from . import METAL_AVAILABLE
from ._metal_dispatch import run_pairwise_kernel, with_undefined_macros

if METAL_AVAILABLE:
    import Metal


# =========================================================================
# PLI
# =========================================================================

_PLI_SHADER = """
#include <metal_stdlib>
using namespace metal;

kernel void pli_kernel(
    device const float* s       [[buffer(0)]],
    device const float* c       [[buffer(1)]],
    device float* out           [[buffer(2)]],
    device const uint* pairs_i  [[buffer(3)]],
    device const uint* pairs_j  [[buffer(4)]],
    constant uint& n_ef         [[buffer(5)]],
    constant uint& n_ch         [[buffer(6)]],
    constant uint& n_t          [[buffer(7)]],
    constant uint& n_pairs      [[buffer(8)]],
    uint gid                    [[thread_position_in_grid]])
{
    uint total = n_ef * n_pairs;
    if (gid >= total) return;

    uint ef_idx = gid / n_pairs;
    uint pair_idx = gid % n_pairs;
    uint i = pairs_i[pair_idx];
    uint j = pairs_j[pair_idx];

    uint base = ef_idx * n_ch * n_t;
    uint out_base = ef_idx * n_ch * n_ch;
    if (i == j) {
        // 0 by convention, NaN for a zero or non-finite channel.
        float p_i = 0.0;
        for (uint t = 0; t < n_t; t++) {
            float ci = c[base + i * n_t + t], si = s[base + i * n_t + t];
            p_i += ci * ci + si * si;
        }
        out[out_base + i * n_ch + i] = HYPYP_MEASURABLE(p_i) ? 0.0f : HYPYP_NAN;
        return;
    }

    float sign_sum = 0.0, abs_sum = 0.0, p_i = 0.0, p_j = 0.0;
    for (uint t = 0; t < n_t; t++) {
        float ci = c[base + i * n_t + t], si = s[base + i * n_t + t];
        float cj = c[base + j * n_t + t], sj = s[base + j * n_t + t];
        float im = fma(si, cj, -(ci * sj));
        if (im > 0.0) sign_sum += 1.0;
        else if (im < 0.0) sign_sum -= 1.0;
        abs_sum += fabs(im);
        p_i += ci * ci + si * si;
        p_j += cj * cj + sj * sj;
    }

    // Collinear pair: sum|Im| at most HYPYP_TOL * sqrt(P_i P_j) is a
    // rounding residue, so PLI takes its exact value 0.
    float pli = (HYPYP_MEASURABLE(p_i) && HYPYP_MEASURABLE(p_j))
        ? ((abs_sum <= HYPYP_TOL * sqrt(p_i) * sqrt(p_j))
            ? 0.0f : abs(sign_sum) / float(n_t))
        : HYPYP_NAN;
    out[out_base + i * n_ch + j] = pli;
    out[out_base + j * n_ch + i] = pli;
}
"""


@lru_cache(maxsize=1)
def _compile_pli():
    device = Metal.MTLCreateSystemDefaultDevice()
    options = Metal.MTLCompileOptions.new()
    library, error = device.newLibraryWithSource_options_error_(
        with_undefined_macros(_PLI_SHADER), options, None
    )
    if error:
        raise RuntimeError(f"Metal PLI shader failed: {error}")
    fn = library.newFunctionWithName_("pli_kernel")
    pipeline, error = device.newComputePipelineStateWithFunction_error_(fn, None)
    if error:
        raise RuntimeError(f"Metal PLI pipeline failed: {error}")
    return device, pipeline


def pli_metal(complex_signal):
    """PLI via Metal. sign(Im(cross-spectrum)) per timepoint."""
    return run_pairwise_kernel(complex_signal, _compile_pli)


# =========================================================================
# wPLI
# =========================================================================

_WPLI_SHADER = """
#include <metal_stdlib>
using namespace metal;

kernel void wpli_kernel(
    device const float* s       [[buffer(0)]],
    device const float* c       [[buffer(1)]],
    device float* out           [[buffer(2)]],
    device const uint* pairs_i  [[buffer(3)]],
    device const uint* pairs_j  [[buffer(4)]],
    constant uint& n_ef         [[buffer(5)]],
    constant uint& n_ch         [[buffer(6)]],
    constant uint& n_t          [[buffer(7)]],
    constant uint& n_pairs      [[buffer(8)]],
    uint gid                    [[thread_position_in_grid]])
{
    uint total = n_ef * n_pairs;
    if (gid >= total) return;

    uint ef_idx = gid / n_pairs;
    uint pair_idx = gid % n_pairs;
    uint i = pairs_i[pair_idx];
    uint j = pairs_j[pair_idx];

    uint base = ef_idx * n_ch * n_t;
    uint out_base = ef_idx * n_ch * n_ch;
    if (i == j) {
        // 0 by convention, NaN for a zero or non-finite channel.
        float p_i = 0.0;
        for (uint t = 0; t < n_t; t++) {
            float ci = c[base + i * n_t + t], si = s[base + i * n_t + t];
            p_i += ci * ci + si * si;
        }
        out[out_base + i * n_ch + i] = HYPYP_MEASURABLE(p_i) ? 0.0f : HYPYP_NAN;
        return;
    }

    float im_sum = 0.0, abs_sum = 0.0, p_i = 0.0, p_j = 0.0;
    for (uint t = 0; t < n_t; t++) {
        float ci = c[base + i * n_t + t], si = s[base + i * n_t + t];
        float cj = c[base + j * n_t + t], sj = s[base + j * n_t + t];
        float im = fma(si, cj, -(ci * sj));
        im_sum += im;
        abs_sum += fabs(im);
        p_i += ci * ci + si * si;
        p_j += cj * cj + sj * sj;
    }

    // Undefined when sum|Im| is at most HYPYP_TOL * sqrt(P_i P_j); a NaN
    // fails the comparison too.
    float wpli = (abs_sum > HYPYP_TOL * sqrt(p_i) * sqrt(p_j))
        ? (fabs(im_sum) / abs_sum) : HYPYP_NAN;
    out[out_base + i * n_ch + j] = wpli;
    out[out_base + j * n_ch + i] = wpli;
}
"""


@lru_cache(maxsize=1)
def _compile_wpli():
    device = Metal.MTLCreateSystemDefaultDevice()
    options = Metal.MTLCompileOptions.new()
    library, error = device.newLibraryWithSource_options_error_(
        with_undefined_macros(_WPLI_SHADER), options, None
    )
    if error:
        raise RuntimeError(f"Metal wPLI shader failed: {error}")
    fn = library.newFunctionWithName_("wpli_kernel")
    pipeline, error = device.newComputePipelineStateWithFunction_error_(fn, None)
    if error:
        raise RuntimeError(f"Metal wPLI pipeline failed: {error}")
    return device, pipeline


def wpli_metal(complex_signal):
    """wPLI via Metal. |sum(Im)| / sum(|Im|) per timepoint."""
    return run_pairwise_kernel(complex_signal, _compile_wpli)
