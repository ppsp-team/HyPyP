#!/usr/bin/env python
# coding=utf-8

"""
Phase Lag Index (PLI) connectivity metric.

PLI is a sign-based phase synchrony measure that is robust against
zero-lag couplings (volume conduction) — it captures the asymmetry of
the imaginary-cross-spectrum sign distribution. See the ``PLI`` class
for the public API.

References
----------
Stam, C. J., Nolte, G., & Daffertshofer, A. (2007). Phase lag index:
assessment of functional connectivity from multi channel EEG and MEG
with diminished bias from common sources. *Human Brain Mapping*,
28(11), 1178-1193.
"""

import numpy as np

from .base import (
    BaseMetric,
    multiply_conjugate_time,
    channel_power,
    measurable_channels,
    pair_mask,
    set_diagonal,
    UNDEFINED_RATIO_TOL,
    TORCH_AVAILABLE,
    NUMBA_AVAILABLE,
    NUMBA_KERNEL_LOCK,
)

if TORCH_AVAILABLE:
    import torch

if NUMBA_AVAILABLE:
    from numba import njit, prange


class PLI(BaseMetric):
    """
    Phase Lag Index (PLI) connectivity metric.

    PLI measures the asymmetry of the distribution of instantaneous phase
    differences. It is insensitive to volume conduction as it ignores
    zero-lag interactions.

    Mathematical formulation:
        PLI = |⟨sign(Im(XY*))⟩|

    Two channels whose phases coincide or are opposite at every sample
    (proportional signals, such as a duplicated channel) have an imaginary
    cross-spectrum that is zero in exact arithmetic, so their PLI is 0. In
    floating point only rounding residues remain, whose signs are arbitrary.
    The pair therefore gets 0 when sum|Im| is at most ``UNDEFINED_RATIO_TOL``
    times sqrt(P_i) * sqrt(P_j), the bound of sum|Im| by Cauchy-Schwarz, which
    is the test wPLI uses to declare the same pair undefined. A zero or
    non-finite channel gives NaN; the diagonal is 0.

    References
    ----------
    Stam, C. J., Nolte, G., & Daffertshofer, A. (2007). Phase lag index:
    assessment of functional connectivity from multi channel EEG and MEG
    with diminished bias from common sources. Human Brain Mapping, 28(11),
    1178-1193.
    """

    name = "pli"
    _dispatch_via_table = True

    def compute(
        self, complex_signal: np.ndarray, n_samp: int, transpose_axes: tuple
    ) -> np.ndarray:
        """
        Compute Phase Lag Index.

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
            PLI connectivity matrix with shape (n_epoch, n_freq, 2*n_ch, 2*n_ch).
        """
        return super().compute(complex_signal, n_samp, transpose_axes)

    def _compute_numpy(
        self, complex_signal: np.ndarray, n_samp: int, transpose_axes: tuple
    ) -> np.ndarray:
        """NumPy implementation of Phase Lag Index."""
        c = np.real(complex_signal)
        s = np.imag(complex_signal)
        dphi = multiply_conjugate_time(c, s, transpose_axes=transpose_axes)
        im = np.imag(dphi)
        con = np.abs(np.mean(np.sign(im), axis=4))
        power = channel_power(complex_signal)
        # Collinear pair: sum|Im| at most UNDEFINED_RATIO_TOL * sqrt(P_i P_j)
        # is a rounding residue, so PLI takes its exact value 0. The square
        # roots are taken first, as in wPLI; a NaN fails the comparison.
        root = np.sqrt(power)
        with np.errstate(invalid="ignore"):
            collinear = np.sum(np.abs(im), axis=4) <= UNDEFINED_RATIO_TOL * (
                root[..., :, None] * root[..., None, :]
            )
        con = np.where(collinear, 0.0, con)
        # A zero or non-finite channel has no phase: its row is NaN, diagonal
        # included; a measurable channel keeps the diagonal 0.
        measurable = measurable_channels(power)
        con = np.where(pair_mask(measurable), con, np.nan)
        return set_diagonal(con, measurable)

    def _compute_metal(
        self, complex_signal: np.ndarray, n_samp: int, transpose_axes: tuple
    ) -> np.ndarray:
        """
        Metal compute shader implementation of PLI on Apple Silicon GPU.

        Each GPU thread processes one (epoch×freq, channel_pair) combination,
        looping over timepoints. No intermediate tensor — O(1) memory per thread.
        ~3x faster than numba on 256+ channel data.

        Requires: pip install pyobjc-framework-Metal
        """
        from .kernels.metal_phase import pli_metal

        return pli_metal(complex_signal)

    def _compute_cuda(
        self, complex_signal: np.ndarray, n_samp: int, transpose_axes: tuple
    ) -> np.ndarray:
        """
        CUDA kernel implementation of PLI on NVIDIA GPU.

        Requires: pip install cupy-cuda12x
        """
        from .kernels.cuda_phase import pli_cuda

        return pli_cuda(complex_signal)

    def _compute_numba(
        self, complex_signal: np.ndarray, n_samp: int, transpose_axes: tuple
    ) -> np.ndarray:
        """
        Numba JIT implementation of PLI with fused kernel.

        Computes Im(X_i * conj(X_j)) = s_i*c_j - c_i*s_j and sign()
        directly in the inner loop, eliminating the 5D intermediate tensor.
        Memory: O(C²) instead of O(C² × T). Parallelized over epochs.

        Note: PLI uses the raw signal (not phase-normalized). The sign()
        operation makes the result invariant to amplitude anyway.
        """
        c = np.real(complex_signal)
        s = np.imag(complex_signal)
        with NUMBA_KERNEL_LOCK:
            return _pli_numba_kernel(c, s)

    def _compute_torch(
        self, complex_signal: np.ndarray, n_samp: int, transpose_axes: tuple
    ) -> np.ndarray:
        """
        PyTorch implementation of Phase Lag Index using per-channel broadcast.

        For each channel i, broadcasts s_i and c_i against ALL channels j
        simultaneously using element-wise ops. No einsum, no gather copies.

        s[:,:,i:i+1,:] is a contiguous slice (zero-copy view on GPU).
        The broadcast produces (E, F, C, T) intermediates — the same size
        as the input, not C² × T like the einsum approach.

        MPS uses float32 precision; CPU/CUDA uses float64.
        """
        device = self._device
        float_type = torch.float32 if device == "mps" else torch.float64
        complex_type = torch.complex64 if device == "mps" else torch.complex128

        sig = torch.from_numpy(complex_signal).to(device=device, dtype=complex_type)
        n_epochs, n_freq, n_ch, n_times = sig.shape
        c, s = sig.real, sig.imag  # (E, F, C, T)

        con = torch.zeros(
            (n_epochs, n_freq, n_ch, n_ch), device=device, dtype=float_type
        )
        abs_sum = torch.zeros_like(con)

        for i in range(n_ch):
            # s[:,:,i:i+1,:] is a VIEW (contiguous slice), no copy
            # Broadcasting against (E, F, C, T) produces (E, F, C, T)
            im = s[:, :, i : i + 1, :] * c - c[:, :, i : i + 1, :] * s  # (E, F, C, T)
            con[:, :, i, :] = torch.abs(torch.mean(torch.sign(im), dim=-1))
            abs_sum[:, :, i, :] = torch.sum(torch.abs(im), dim=-1)

        power = torch.sum(c * c + s * s, dim=-1)  # (E, F, C)
        # Collinear pair: sum|Im| at most UNDEFINED_RATIO_TOL * sqrt(P_i P_j)
        # is a rounding residue, so PLI takes its exact value 0.
        root = torch.sqrt(power)
        collinear = abs_sum <= UNDEFINED_RATIO_TOL * (
            root.unsqueeze(-1) * root.unsqueeze(-2)
        )
        con = torch.where(collinear, torch.zeros_like(con), con)
        # A zero or non-finite channel has no phase: its row is NaN, diagonal
        # included; a measurable channel keeps the diagonal 0.
        measurable = torch.isfinite(power) & (power > 0)
        nan = torch.tensor(float("nan"), device=device, dtype=float_type)
        both = measurable.unsqueeze(-1) & measurable.unsqueeze(-2)
        con = torch.where(both, con, nan)
        k = torch.arange(n_ch, device=device)
        con[..., k, k] = torch.where(measurable, 0.0, nan)
        return con.cpu().numpy()


# Numba JIT kernel (module-level for caching)
if NUMBA_AVAILABLE:

    @njit(parallel=True, cache=True)
    def _pli_numba_kernel(c, s):
        """
        Fused PLI: sign(Im(cross-spectrum)) averaged over time.

        Im(X_i * conj(X_j)) = s_i*c_j - c_i*s_j
        PLI = |mean_t(sign(Im))|

        No 5D tensor — O(C²) memory instead of O(C² × T).
        """
        n_ep, n_freq, n_ch, n_t = c.shape
        con = np.zeros((n_ep, n_freq, n_ch, n_ch))

        for e in prange(n_ep):
            for f in range(n_freq):
                # A zero or non-finite channel has no phase: its row is NaN.
                measurable = np.zeros(n_ch, dtype=np.bool_)
                power = np.zeros(n_ch)
                for ch in range(n_ch):
                    p = 0.0
                    for t in range(n_t):
                        p += c[e, f, ch, t] ** 2 + s[e, f, ch, t] ** 2
                    power[ch] = p
                    measurable[ch] = np.isfinite(p) and p > 0
                for i in range(n_ch):
                    for j in range(i, n_ch):
                        if not (measurable[i] and measurable[j]):
                            con[e, f, i, j] = np.nan
                            con[e, f, j, i] = np.nan
                            continue
                        sign_sum = 0.0
                        abs_sum = 0.0
                        for t in range(n_t):
                            im = (
                                s[e, f, i, t] * c[e, f, j, t]
                                - c[e, f, i, t] * s[e, f, j, t]
                            )
                            abs_sum += abs(im)
                            if im > 0:
                                sign_sum += 1.0
                            elif im < 0:
                                sign_sum -= 1.0
                        # Collinear pair (the diagonal included): sum|Im| at
                        # most the tolerance is a rounding residue, PLI is 0.
                        if abs_sum <= UNDEFINED_RATIO_TOL * np.sqrt(power[i]) * np.sqrt(
                            power[j]
                        ):
                            val = 0.0
                        else:
                            val = abs(sign_sum) / n_t
                        con[e, f, i, j] = val
                        con[e, f, j, i] = val

        return con
