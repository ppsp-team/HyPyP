"""
CUDA kernels for phase-based sync metrics.

Implements:

- ``pli_cuda`` — Phase Lag Index.
- ``wpli_cuda`` — Weighted Phase Lag Index.
- ``plv_cuda`` — Phase Locking Value.
- ``ccorr_cuda`` — Circular Correlation, absolute or signed.

All kernels run in float64 for exact precision on NVIDIA GPUs. They
share the pair-iteration scaffolding from
``_cuda_dispatch.run_pairwise_kernel``.
"""

import numpy as np

from . import CUPY_AVAILABLE
from ._cuda_dispatch import (
    check_index_range,
    run_pairwise_kernel,
    with_undefined_macros,
)

if CUPY_AVAILABLE:
    import cupy as cp


# =========================================================================
# PLI
# =========================================================================

_PLI_SOURCE = r"""
extern "C" __global__ void pli_kernel(
    const double* __restrict__ s, const double* __restrict__ c,
    double* __restrict__ out,
    const int* __restrict__ pairs_i, const int* __restrict__ pairs_j,
    int n_ef, int n_ch, int n_t, int n_pairs)
{
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n_ef * n_pairs) return;
    int ef = gid / n_pairs, p = gid % n_pairs;
    int i = pairs_i[p], j = pairs_j[p];
    int base = ef * n_ch * n_t;
    int ob = ef*n_ch*n_ch;
    if (i == j) {
        // 0 by convention, NaN for a zero or non-finite channel.
        double p_i = 0.0;
        for (int t = 0; t < n_t; t++) {
            double ci = c[base+i*n_t+t], si = s[base+i*n_t+t];
            p_i += ci*ci + si*si;
        }
        out[ob+i*n_ch+i] = HYPYP_MEASURABLE(p_i) ? 0.0 : HYPYP_NAN;
        return;
    }
    double sign_sum = 0.0, abs_sum = 0.0, p_i = 0.0, p_j = 0.0;
    for (int t = 0; t < n_t; t++) {
        double ci = c[base+i*n_t+t], si = s[base+i*n_t+t];
        double cj = c[base+j*n_t+t], sj = s[base+j*n_t+t];
        double im = si*cj - ci*sj;
        if (im > 0.0) sign_sum += 1.0;
        else if (im < 0.0) sign_sum -= 1.0;
        abs_sum += fabs(im);
        p_i += ci*ci + si*si;
        p_j += cj*cj + sj*sj;
    }
    // Collinear pair: sum|Im| at most HYPYP_TOL * sqrt(P_i P_j) is a
    // rounding residue, so PLI takes its exact value 0.
    double v = (HYPYP_MEASURABLE(p_i) && HYPYP_MEASURABLE(p_j))
        ? ((abs_sum <= HYPYP_TOL*sqrt(p_i)*sqrt(p_j))
            ? 0.0 : fabs(sign_sum) / (double)n_t)
        : HYPYP_NAN;
    out[ob+i*n_ch+j] = v; out[ob+j*n_ch+i] = v;
}
"""

_pli_kernel = None


def _get_pli():
    global _pli_kernel
    if _pli_kernel is None:
        _pli_kernel = cp.RawKernel(with_undefined_macros(_PLI_SOURCE), "pli_kernel")
    return _pli_kernel


def pli_cuda(complex_signal):
    """PLI via CUDA. Float64."""
    return run_pairwise_kernel(complex_signal, _get_pli)


# =========================================================================
# wPLI
# =========================================================================

_WPLI_SOURCE = r"""
extern "C" __global__ void wpli_kernel(
    const double* __restrict__ s, const double* __restrict__ c,
    double* __restrict__ out,
    const int* __restrict__ pairs_i, const int* __restrict__ pairs_j,
    int n_ef, int n_ch, int n_t, int n_pairs)
{
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n_ef * n_pairs) return;
    int ef = gid / n_pairs, p = gid % n_pairs;
    int i = pairs_i[p], j = pairs_j[p];
    int base = ef * n_ch * n_t;
    int ob = ef*n_ch*n_ch;
    if (i == j) {
        // 0 by convention, NaN for a zero or non-finite channel.
        double p_i = 0.0;
        for (int t = 0; t < n_t; t++) {
            double ci = c[base+i*n_t+t], si = s[base+i*n_t+t];
            p_i += ci*ci + si*si;
        }
        out[ob+i*n_ch+i] = HYPYP_MEASURABLE(p_i) ? 0.0 : HYPYP_NAN;
        return;
    }
    double im_sum = 0.0, abs_sum = 0.0, p_i = 0.0, p_j = 0.0;
    for (int t = 0; t < n_t; t++) {
        double ci = c[base+i*n_t+t], si = s[base+i*n_t+t];
        double cj = c[base+j*n_t+t], sj = s[base+j*n_t+t];
        double im = si*cj - ci*sj;
        im_sum += im; abs_sum += fabs(im);
        p_i += ci*ci + si*si;
        p_j += cj*cj + sj*sj;
    }
    // Undefined when sum|Im| is at most HYPYP_TOL * sqrt(P_i P_j); a NaN
    // fails the comparison too.
    double v = (abs_sum > HYPYP_TOL * sqrt(p_i) * sqrt(p_j))
        ? (fabs(im_sum) / abs_sum) : HYPYP_NAN;
    out[ob+i*n_ch+j] = v; out[ob+j*n_ch+i] = v;
}
"""

_wpli_kernel = None


def _get_wpli():
    global _wpli_kernel
    if _wpli_kernel is None:
        _wpli_kernel = cp.RawKernel(with_undefined_macros(_WPLI_SOURCE), "wpli_kernel")
    return _wpli_kernel


def wpli_cuda(complex_signal):
    """wPLI via CUDA. Float64."""
    return run_pairwise_kernel(complex_signal, _get_wpli)


# =========================================================================
# PLV
# =========================================================================

_PLV_SOURCE = r"""
extern "C" __global__ void plv_kernel(
    const double* __restrict__ s, const double* __restrict__ c,
    double* __restrict__ out,
    const int* __restrict__ pairs_i, const int* __restrict__ pairs_j,
    int n_ef, int n_ch, int n_t, int n_pairs)
{
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n_ef * n_pairs) return;
    int ef = gid / n_pairs, p = gid % n_pairs;
    int i = pairs_i[p], j = pairs_j[p];
    int base = ef * n_ch * n_t;
    double re = 0.0, im = 0.0;
    for (int t = 0; t < n_t; t++) {
        double ci=c[base+i*n_t+t], si=s[base+i*n_t+t];
        double cj=c[base+j*n_t+t], sj=s[base+j*n_t+t];
        re += ci*cj + si*sj;
        im += si*cj - ci*sj;
    }
    double v = sqrt(re*re + im*im) / (double)n_t;
    int ob = ef*n_ch*n_ch;
    out[ob+i*n_ch+j] = v; out[ob+j*n_ch+i] = v;
}
"""

_plv_kernel = None


def _get_plv():
    global _plv_kernel
    if _plv_kernel is None:
        _plv_kernel = cp.RawKernel(_PLV_SOURCE, "plv_kernel")
    return _plv_kernel


def plv_cuda(complex_signal):
    """PLV via CUDA. Phase-normalizes then cross-spectrum. Float64."""
    # Checked here as well, before the host-side normalisation copies the input.
    E, F, C, T = complex_signal.shape
    check_index_range(E * F, C, T)
    # A zero sample gives a NaN phase, which the kernel turns into a NaN row.
    with np.errstate(divide="ignore", invalid="ignore"):
        z = complex_signal / np.abs(complex_signal)
    return run_pairwise_kernel(z, _get_plv)


# =========================================================================
# CCorr
# =========================================================================

_CCORR_SOURCE = r"""
extern "C" __global__ void ccorr_kernel(
    const double* __restrict__ s, const double* __restrict__ c,
    double* __restrict__ out,
    const int* __restrict__ pairs_i, const int* __restrict__ pairs_j,
    int n_ef, int n_ch, int n_t, int n_pairs)
{
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n_ef * n_pairs) return;
    int ef = gid / n_pairs, p = gid % n_pairs;
    int i = pairs_i[p], j = pairs_j[p];
    int base = ef * n_ch * n_t;
    // Pass 1: C_bar, S_bar
    double cbi=0, sbi=0, cbj=0, sbj=0;
    for (int t = 0; t < n_t; t++) {
        cbi += c[base+i*n_t+t]; sbi += s[base+i*n_t+t];
        cbj += c[base+j*n_t+t]; sbj += s[base+j*n_t+t];
    }
    cbi /= n_t; sbi /= n_t; cbj /= n_t; sbj /= n_t;
    // Pass 2: Pearson
    double num=0, di2=0, dj2=0;
    for (int t = 0; t < n_t; t++) {
        double di = s[base+i*n_t+t]*cbi - c[base+i*n_t+t]*sbi;
        double dj = s[base+j*n_t+t]*cbj - c[base+j*n_t+t]*sbj;
        num += di*dj; di2 += di*di; dj2 += dj*dj;
    }
    double den = sqrt(di2 * dj2);
    // d = R sin(phi - mu) with R^2 = C_bar^2 + S_bar^2: undefined when the
    // phase spread sum sin^2(phi - mu) is at most HYPYP_TOL * n_t, that is
    // sum d^2 <= HYPYP_TOL * n_t * R^2. A NaN phase fails the comparison.
    bool def_i = di2 > HYPYP_TOL * n_t * (cbi*cbi + sbi*sbi);
    bool def_j = dj2 > HYPYP_TOL * n_t * (cbj*cbj + sbj*sbj);
    double v = (def_i && def_j) ? (fabs(num) / den) : HYPYP_NAN;
    int ob = ef*n_ch*n_ch;
    out[ob+i*n_ch+j] = v; out[ob+j*n_ch+i] = v;
}
"""

# Signed variant, derived from the source above by two substitutions so that
# the default kernel is left untouched. The signed value is symmetric too, so
# both triangles receive the same value.
_CCORR_ABS_LINE = "? (fabs(num) / den) : HYPYP_NAN;"
_CCORR_SIGNED_SOURCE = _CCORR_SOURCE.replace(
    _CCORR_ABS_LINE, "? (num / den) : HYPYP_NAN;"
).replace("void ccorr_kernel(", "void ccorr_signed_kernel(")

_ccorr_kernel = None
_ccorr_signed_kernel = None


def _get_ccorr():
    global _ccorr_kernel
    if _ccorr_kernel is None:
        _ccorr_kernel = cp.RawKernel(
            with_undefined_macros(_CCORR_SOURCE), "ccorr_kernel"
        )
    return _ccorr_kernel


def _get_ccorr_signed():
    global _ccorr_signed_kernel
    if _ccorr_signed_kernel is None:
        _ccorr_signed_kernel = cp.RawKernel(
            with_undefined_macros(_CCORR_SIGNED_SOURCE), "ccorr_signed_kernel"
        )
    return _ccorr_signed_kernel


def ccorr_cuda(complex_signal, signed=False):
    """CCorr via CUDA. Phase-normalizes then angle-free Pearson. Float64.

    ``signed`` keeps the sign of the correlation instead of its absolute value.
    """
    # Checked here as well, before the host-side normalisation copies the input.
    E, F, C, T = complex_signal.shape
    check_index_range(E * F, C, T)
    # A zero sample gives a NaN phase, which the kernel turns into a NaN row.
    with np.errstate(divide="ignore", invalid="ignore"):
        z = complex_signal / np.abs(complex_signal)
    return run_pairwise_kernel(z, _get_ccorr_signed if signed else _get_ccorr)
