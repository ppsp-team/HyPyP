#!/usr/bin/env python
# coding=utf-8

"""
Coherence (Coh) connectivity metric.

Coh measures the linear relationship between two complex analytic
signals in the frequency domain: the modulus of the cross-spectrum divided
by the square root of the product of the auto-spectra, that is, the
magnitude of coherency, not its square. See the ``Coh`` class for the
public API.

References
----------
Nolte, G., et al. (2004). Identifying true brain interaction from EEG data
using the imaginary part of coherency. *Clinical Neurophysiology*, 115(10),
2292–2307. https://doi.org/10.1016/j.clinph.2004.04.029

Nunez, P. L., & Srinivasan, R. (2006). *Electric Fields of the Brain:
The Neurophysics of EEG* (2nd ed.). Oxford University Press.
"""

import numpy as np

from .base import (
    BaseMetric,
    multiply_conjugate,
    channel_power,
    measurable_channels,
    pair_mask,
    TORCH_AVAILABLE,
    NUMBA_AVAILABLE,
    NUMBA_KERNEL_LOCK,
)

if TORCH_AVAILABLE:
    import torch
    from .base import multiply_conjugate_torch

if NUMBA_AVAILABLE:
    from numba import njit, prange


class Coh(BaseMetric):
    """
    Coherence connectivity metric.

    Coherence measures the linear relationship between two signals in the
    frequency domain, normalized by their power.

    Mathematical formulation:
        Coh = |⟨XY*⟩| / √(⟨|X|²⟩⟨|Y|²⟩)

    where ⟨·⟩ is the sum over the time samples of an epoch. This is
    coherence as Nolte et al. (2004, equations 2 and 3) define it, the
    absolute value of coherency, and the convention of the ``'coh'`` method
    of mne-connectivity. It is the square root of the magnitude-squared
    coherence ``|⟨XY*⟩|² / (⟨|X|²⟩⟨|Y|²⟩)`` used by Nunez and Srinivasan
    (2006), so the two differ over the whole range (0.5 here is 0.25 in that
    convention). With ``epochs_average=True`` the per-epoch values are
    averaged, and the square of that average is not the average of the
    magnitude-squared coherence.

    References
    ----------
    Nolte, G., Bai, O., Wheaton, L., Mari, Z., Vorbach, S., & Hallett, M.
    (2004). Identifying true brain interaction from EEG data using the
    imaginary part of coherency. Clinical Neurophysiology, 115(10),
    2292–2307. https://doi.org/10.1016/j.clinph.2004.04.029

    Nunez, P. L., & Srinivasan, R. (2006). Electric fields of the brain:
    the neurophysics of EEG. Oxford University Press.
    """

    name = "coh"
    _dispatch_via_table = True

    def compute(
        self, complex_signal: np.ndarray, n_samp: int, transpose_axes: tuple
    ) -> np.ndarray:
        """
        Compute Coherence.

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
            Coherence connectivity matrix with shape (n_epoch, n_freq, 2*n_ch, 2*n_ch).
        """
        return super().compute(complex_signal, n_samp, transpose_axes)

    def _compute_cuda(self, complex_signal, n_samp, transpose_axes):
        """CUDA kernel for Coherence."""
        from .kernels.cuda_amplitude import coh_cuda

        return coh_cuda(complex_signal)

    def _compute_numpy(
        self, complex_signal: np.ndarray, n_samp: int, transpose_axes: tuple
    ) -> np.ndarray:
        """NumPy implementation of Coherence."""
        c = np.real(complex_signal)
        s = np.imag(complex_signal)
        amp = np.abs(complex_signal) ** 2
        dphi = multiply_conjugate(c, s, transpose_axes=transpose_axes)
        # Undefined (NaN) for a pair with a zero or non-finite channel.
        defined = pair_mask(measurable_channels(channel_power(complex_signal)))
        with np.errstate(divide="ignore", invalid="ignore"):
            con = np.abs(dphi) / np.sqrt(
                np.einsum(
                    "nil,nik->nilk", np.nansum(amp, axis=3), np.nansum(amp, axis=3)
                )
            )
        return np.where(defined, con, np.nan)

    def _compute_numba(
        self, complex_signal: np.ndarray, n_samp: int, transpose_axes: tuple
    ) -> np.ndarray:
        """
        Numba JIT implementation of Coherence with parallel epoch processing.

        Fuses cross-spectrum and power normalization into a single loop pass.
        Accumulates numerator (cross-spectrum) and denominator (power) in
        CPU registers — zero intermediate tensor allocations.
        """
        c = np.real(complex_signal)
        s = np.imag(complex_signal)
        with NUMBA_KERNEL_LOCK:
            return _coh_numba_kernel(c, s)

    def _compute_torch(
        self, complex_signal: np.ndarray, n_samp: int, transpose_axes: tuple
    ) -> np.ndarray:
        """
        PyTorch implementation of Coherence.

        Uses multiply_conjugate_torch for the cross-spectrum numerator
        and torch.einsum for the power normalization denominator.
        MPS uses float32; CPU/CUDA uses float64.
        """
        device = self._device
        complex_type = torch.complex64 if device == "mps" else torch.complex128

        sig = torch.from_numpy(complex_signal).to(device=device, dtype=complex_type)
        c, s = sig.real, sig.imag

        # Cross-spectrum: sum_t(X_i * conj(X_j)) — contracts time dim
        dphi = multiply_conjugate_torch(c, s)

        # Power normalization: sqrt(sum|X_i|² * sum|X_j|²)
        amp = torch.abs(sig) ** 2
        power = torch.nansum(amp, dim=3)
        den = torch.sqrt(torch.einsum("efi,efj->efij", power, power))

        con = torch.abs(dphi) / den
        # Undefined (NaN) for a pair with a zero or non-finite channel.
        measurable = torch.isfinite(torch.sum(amp, dim=3)) & (power > 0)
        both = measurable.unsqueeze(-1) & measurable.unsqueeze(-2)
        con = torch.where(both, con, torch.full_like(con, float("nan")))
        return con.cpu().numpy()


# Numba JIT kernel (module-level for caching)
if NUMBA_AVAILABLE:

    @njit(parallel=True, cache=True)
    def _coh_numba_kernel(c, s):
        """
        Fused Coherence: cross-spectrum + power normalization in one pass.

        For each (epoch, freq, i, j):
            cross = sum_t (c_i*c_j + s_i*s_j) + i*(s_i*c_j - c_i*s_j)
            pow_i = sum_t (c_i² + s_i²)
            pow_j = sum_t (c_j² + s_j²)
            coh = |cross| / sqrt(pow_i * pow_j)
        """
        n_ep, n_freq, n_ch, n_t = c.shape
        con = np.zeros((n_ep, n_freq, n_ch, n_ch))

        for e in prange(n_ep):
            for f in range(n_freq):
                # Pre-compute power per channel
                power = np.zeros(n_ch)
                for ch in range(n_ch):
                    p = 0.0
                    for t in range(n_t):
                        p += c[e, f, ch, t] ** 2 + s[e, f, ch, t] ** 2
                    power[ch] = p
                measurable = np.zeros(n_ch, dtype=np.bool_)
                for ch in range(n_ch):
                    measurable[ch] = np.isfinite(power[ch]) and power[ch] > 0

                # Cross-spectrum for all pairs
                for i in range(n_ch):
                    for j in range(i, n_ch):
                        re_sum = 0.0
                        im_sum = 0.0
                        for t in range(n_t):
                            re_sum += (
                                c[e, f, i, t] * c[e, f, j, t]
                                + s[e, f, i, t] * s[e, f, j, t]
                            )
                            im_sum += (
                                s[e, f, i, t] * c[e, f, j, t]
                                - c[e, f, i, t] * s[e, f, j, t]
                            )
                        denom = np.sqrt(power[i] * power[j])
                        # Undefined for a zero or non-finite channel.
                        if measurable[i] and measurable[j]:
                            val = np.sqrt(re_sum**2 + im_sum**2) / denom
                        else:
                            val = np.nan
                        con[e, f, i, j] = val
                        con[e, f, j, i] = val  # symmetry

        return con
