#!/usr/bin/env python
# coding=utf-8

"""
Imaginary Coherence (ImCoh) connectivity metric.

ImCoh isolates the imaginary part of the cross-spectrum normalised by
the auto-spectra, which makes it insensitive to zero-lag interactions
(volume conduction). See the ``ImCoh`` class for the public API.

References
----------
Nolte, G., Bai, O., Wheaton, L., Mari, Z., Vorbach, S., & Hallett, M.
(2004). Identifying true brain interaction from EEG data using the
imaginary part of coherency. *Clinical Neurophysiology*, 115(10),
2292-2307.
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


class ImCoh(BaseMetric):
    """
    Imaginary Coherence connectivity metric.

    Imaginary Coherence uses only the imaginary part of the cross-spectrum,
    making it robust to volume conduction effects.

    Mathematical formulation, for channels i and j of one epoch and one
    frequency, with sums over the time samples of the epoch:

        signed ImCoh[i, j] = Im(Σ X_i X_j*) / √(Σ|X_i|² · Σ|X_j|²)

        ImCoh[i, j] = |signed ImCoh[i, j]|   (default)

    By default the absolute value is returned, in [0, 1], as in every
    earlier release. With ``signed=True`` the sign is kept, in [-1, 1]: the
    value at ``[i, j]`` is positive when the phase of channel i is ahead of
    the phase of channel j by less than half a cycle, and the matrix is
    antisymmetric, ``con[..., i, j] == -con[..., j, i]``. Nolte et al. (2004)
    read this sign as which of the two signals is earlier; a lead and a lag
    of the complementary part of the cycle give the same sign, so the sign
    alone does not give the delay.

    Parameters
    ----------
    optimization : str, list of str or None, optional
        Computation backend; see ``BaseMetric``. ImCoh is implemented in
        numpy, numba, torch and the CUDA kernels; there is no Metal kernel.
    signed : bool, optional
        Keep the sign of the imaginary part (default=False, the absolute
        value). Through ``compute_sync`` or ``pair_connectivity``, pass
        ``metric_params={'signed': True}``.

    Raises
    ------
    TypeError
        If ``signed`` is not a boolean.

    Examples
    --------
    >>> import numpy as np
    >>> from hypyp.sync import ImCoh
    >>> t = np.arange(256) / 256
    >>> x = np.stack([np.exp(2j * np.pi * (10 * t + 1 / 8)),  # 45 degrees ahead
    ...               np.exp(2j * np.pi * 10 * t)])
    >>> sig = x[np.newaxis, np.newaxis]  # (1 epoch, 1 frequency, 2 channels, 256)
    >>> con = ImCoh(signed=True).compute(sig, 256, (0, 1, 3, 2))
    >>> round(float(con[0, 0, 0, 1]), 4), round(float(con[0, 0, 1, 0]), 4)
    (0.7071, -0.7071)

    References
    ----------
    Nolte, G., Bai, O., Wheaton, L., Mari, Z., Vorbach, S., & Hallett, M. (2004).
    Identifying true brain interaction from EEG data using the imaginary part
    of coherency. Clinical Neurophysiology, 115(10), 2292-2307.
    """

    name = "imcoh"
    _dispatch_via_table = True

    def __init__(self, optimization=None, signed: bool = False):
        # a string such as "false" would be truthy, so only booleans pass
        if not isinstance(signed, (bool, np.bool_)):
            raise TypeError(
                f"signed must be True or False, got {type(signed).__name__}"
            )
        self.signed = bool(signed)
        super().__init__(optimization=optimization)

    def compute(
        self, complex_signal: np.ndarray, n_samp: int, transpose_axes: tuple
    ) -> np.ndarray:
        """
        Compute Imaginary Coherence.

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
            Imaginary Coherence connectivity matrix with shape
            (n_epoch, n_freq, 2*n_ch, 2*n_ch): the absolute value, or the
            signed value when the metric was built with ``signed=True``.
        """
        return super().compute(complex_signal, n_samp, transpose_axes)

    def _compute_cuda(self, complex_signal, n_samp, transpose_axes):
        """CUDA kernel for Imaginary Coherence."""
        from .kernels.cuda_amplitude import imcoh_cuda

        return imcoh_cuda(complex_signal, signed=self.signed)

    def _compute_numpy(
        self, complex_signal: np.ndarray, n_samp: int, transpose_axes: tuple
    ) -> np.ndarray:
        """NumPy implementation of Imaginary Coherence."""
        c = np.real(complex_signal)
        s = np.imag(complex_signal)
        amp = np.abs(complex_signal) ** 2
        dphi = multiply_conjugate(c, s, transpose_axes=transpose_axes)
        # Im(X_i X_j*), the sign of the phase lead of i over j
        im_cross = np.imag(dphi)
        if not self.signed:
            im_cross = np.abs(im_cross)
        # Undefined (NaN) for a pair with a zero or non-finite channel.
        defined = pair_mask(measurable_channels(channel_power(complex_signal)))
        with np.errstate(divide="ignore", invalid="ignore"):
            con = im_cross / np.sqrt(
                np.einsum(
                    "nil,nik->nilk", np.nansum(amp, axis=3), np.nansum(amp, axis=3)
                )
            )
        return np.where(defined, con, np.nan)

    def _compute_numba(
        self, complex_signal: np.ndarray, n_samp: int, transpose_axes: tuple
    ) -> np.ndarray:
        """
        Numba JIT implementation of Imaginary Coherence.

        Same fused kernel as Coh but returns |Im(cross-spectrum)| (or the
        signed imaginary part) instead of |cross-spectrum|. This keeps only
        the non-zero-lag component, rejecting volume conduction artifacts.
        """
        c = np.real(complex_signal)
        s = np.imag(complex_signal)
        with NUMBA_KERNEL_LOCK:
            return _imcoh_numba_kernel(c, s, self.signed)

    def _compute_torch(
        self, complex_signal: np.ndarray, n_samp: int, transpose_axes: tuple
    ) -> np.ndarray:
        """
        PyTorch implementation of Imaginary Coherence.

        Computes Im(X_i * conj(X_j)) = s_i*c_j - c_i*s_j directly with
        2 real-valued einsum, instead of building the full complex cross-spectrum
        via multiply_conjugate_torch (4 einsum + complex tensor). This halves
        GPU memory usage and avoids MPS corruption on large signals.

        MPS uses float32; CPU/CUDA uses float64.
        """
        device = self._device
        float_type = torch.float32 if device == "mps" else torch.float64

        sig = torch.from_numpy(complex_signal).to(
            device=device,
            dtype=torch.complex64 if device == "mps" else torch.complex128,
        )
        c, s = sig.real, sig.imag

        # Im(X_i * conj(X_j)) = s_i*c_j - c_i*s_j — 2 einsum, no complex tensor
        formula = "efit,efjt->efij"
        im_cross = torch.einsum(formula, s, c) - torch.einsum(formula, c, s)

        # Power normalization: sqrt(sum|X_i|² * sum|X_j|²)
        amp = c**2 + s**2  # |X|² without creating complex abs
        power = torch.sum(amp, dim=3)
        den = torch.sqrt(torch.einsum("efi,efj->efij", power, power))

        if not self.signed:
            im_cross = torch.abs(im_cross)
        con = im_cross / den
        # Undefined (NaN) for a pair with a zero or non-finite channel.
        measurable = torch.isfinite(power) & (power > 0)
        both = measurable.unsqueeze(-1) & measurable.unsqueeze(-2)
        con = torch.where(both, con, torch.full_like(con, float("nan")))
        return con.cpu().numpy()


# Numba JIT kernel (module-level for caching)
if NUMBA_AVAILABLE:

    @njit(parallel=True, cache=True)
    def _imcoh_numba_kernel(c, s, signed):
        """
        Fused ImCoh: cross-spectrum imaginary part + power normalization.

        Same as Coh kernel but returns |im_sum| / sqrt(pow_i * pow_j)
        instead of sqrt(re_sum² + im_sum²) / sqrt(pow_i * pow_j). With
        ``signed`` it returns im_sum / sqrt(pow_i * pow_j) at [i, j] and its
        opposite at [j, i], since Im(X_j X_i*) = -Im(X_i X_j*).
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

                # Cross-spectrum imaginary part for all pairs
                for i in range(n_ch):
                    for j in range(i, n_ch):
                        im_sum = 0.0
                        for t in range(n_t):
                            # Im(X_i * conj(X_j)) = s_i*c_j - c_i*s_j
                            im_sum += (
                                s[e, f, i, t] * c[e, f, j, t]
                                - c[e, f, i, t] * s[e, f, j, t]
                            )
                        denom = np.sqrt(power[i] * power[j])
                        # Undefined for a zero or non-finite channel.
                        if measurable[i] and measurable[j]:
                            if signed:
                                val = im_sum / denom
                            else:
                                val = np.abs(im_sum) / denom
                        else:
                            val = np.nan
                        con[e, f, i, j] = val
                        if j != i:
                            # antisymmetric when signed, symmetric otherwise
                            con[e, f, j, i] = -val if signed else val

        return con
