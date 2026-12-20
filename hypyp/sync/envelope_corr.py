#!/usr/bin/env python
# coding=utf-8

"""
Envelope Correlation (EnvCorr) connectivity metric.

EnvCorr is the Pearson correlation between the analytic-signal
amplitude (envelope) of two channels — it captures slow co-modulation
of band-limited power. See the ``EnvCorr`` class for the public API.

References
----------
Hipp, J. F., Hawellek, D. J., Corbetta, M., Siegel, M., & Engel, A. K.
(2012). Large-scale cortical correlation structure of spontaneous
oscillatory activity. *Nature Neuroscience*, 15(6), 884-890.
"""

import numpy as np

from .base import (
    BaseMetric,
    pair_mask,
    spread_is_defined,
    UNDEFINED_RATIO_TOL,
    TORCH_AVAILABLE,
    NUMBA_AVAILABLE,
    NUMBA_KERNEL_LOCK,
)

if TORCH_AVAILABLE:
    import torch

if NUMBA_AVAILABLE:
    from numba import njit, prange


class EnvCorr(BaseMetric):
    """
    Envelope Correlation connectivity metric.

    Envelope Correlation measures the correlation between the amplitude
    envelopes of two signals across time.

    Mathematical formulation:
        EnvCorr = correlation(|X|, |Y|) over time samples

    The implementation normalizes the amplitudes by subtracting the mean
    and dividing by the product of standard deviations.

    References
    ----------
    Hipp, J. F., Hawellek, D. J., Corbetta, M., Siegel, M., & Engel, A. K.
    (2012). Large-scale cortical correlation structure of spontaneous
    oscillatory activity. Nature Neuroscience, 15(6), 884-890.
    """

    name = "envcorr"
    _dispatch_via_table = True

    def compute(
        self, complex_signal: np.ndarray, n_samp: int, transpose_axes: tuple
    ) -> np.ndarray:
        """
        Compute Envelope Correlation.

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
            Envelope Correlation connectivity matrix with shape
            (n_epoch, n_freq, 2*n_ch, 2*n_ch).
        """
        return super().compute(complex_signal, n_samp, transpose_axes)

    def _compute_cuda(self, complex_signal, n_samp, transpose_axes):
        """CUDA kernel for Envelope Correlation."""
        from .kernels.cuda_amplitude import envcorr_cuda

        return envcorr_cuda(complex_signal)

    def _compute_numpy(
        self, complex_signal: np.ndarray, n_samp: int, transpose_axes: tuple
    ) -> np.ndarray:
        """NumPy implementation of Envelope Correlation."""
        n_epoch, n_freq, n_ch_total = complex_signal.shape[:3]
        env = np.abs(complex_signal)
        # Undefined (NaN) for a pair with a channel that does not vary.
        defined = pair_mask(spread_is_defined(env))
        mu_env = np.mean(env, axis=3).reshape(n_epoch, n_freq, n_ch_total, 1)
        env = env - mu_env
        with np.errstate(divide="ignore", invalid="ignore"):
            con = np.einsum(
                "nilm,nimk->nilk", env, env.transpose(transpose_axes)
            ) / np.sqrt(
                np.einsum(
                    "nil,nik->nilk", np.sum(env**2, axis=3), np.sum(env**2, axis=3)
                )
            )
        return np.where(defined, con, np.nan)

    def _compute_numba(
        self, complex_signal: np.ndarray, n_samp: int, transpose_axes: tuple
    ) -> np.ndarray:
        """
        Numba JIT implementation of Envelope Correlation.

        Fuses mean-centering, Pearson numerator, and denominator into a
        single loop pass with parallel epoch processing. Zero intermediate
        tensor allocations — accumulates in CPU registers.
        """
        env = np.abs(complex_signal)
        with NUMBA_KERNEL_LOCK:
            return _envcorr_numba_kernel(env)

    def _compute_torch(
        self, complex_signal: np.ndarray, n_samp: int, transpose_axes: tuple
    ) -> np.ndarray:
        """
        PyTorch implementation of Envelope Correlation.

        Extracts the real-valued amplitude envelope immediately, then
        computes Pearson correlation entirely in float32 (MPS) or
        float64 (CPU/CUDA). No complex arithmetic on GPU.
        """
        device = self._device
        float_type = torch.float32 if device == "mps" else torch.float64
        complex_type = torch.complex64 if device == "mps" else torch.complex128

        sig = torch.from_numpy(complex_signal).to(device=device, dtype=complex_type)
        env = torch.abs(sig).to(dtype=float_type)  # real envelope
        del sig  # free complex tensor

        # A channel that does not vary relative to its own scale is
        # undefined; a NaN fails the comparison.
        raw_sq = torch.sum(env**2, dim=3)

        # Center the envelope
        mu = torch.mean(env, dim=3, keepdim=True)
        env = env - mu

        # Pearson numerator: sum_t(env_i(t) * env_j(t))
        num = torch.einsum("efit,efjt->efij", env, env)

        # Denominator: sqrt(sum_t(env_i²) * sum_t(env_j²))
        sum_sq = torch.sum(env**2, dim=3)
        den = torch.sqrt(torch.einsum("efi,efj->efij", sum_sq, sum_sq))

        con = num / den
        defined = sum_sq > UNDEFINED_RATIO_TOL * raw_sq
        both = defined.unsqueeze(-1) & defined.unsqueeze(-2)
        con = torch.where(both, con, torch.full_like(con, float("nan")))
        return con.cpu().numpy()


# Numba JIT kernel (module-level for caching)
if NUMBA_AVAILABLE:

    @njit(parallel=True, cache=True)
    def _envcorr_numba_kernel(env):
        """
        Fused Pearson correlation on amplitude envelopes.

        For each (epoch, freq):
          1. Pre-compute per-channel mean and sum-of-squared-deviations
          2. Pearson correlation for upper triangle, copy by symmetry
        """
        n_ep, n_freq, n_ch, n_t = env.shape
        con = np.zeros((n_ep, n_freq, n_ch, n_ch))

        for e in prange(n_ep):
            for f in range(n_freq):
                # Pre-compute mean and sum_sq per channel
                mu = np.zeros(n_ch)
                ss = np.zeros(n_ch)
                defined = np.zeros(n_ch, dtype=np.bool_)
                for ch in range(n_ch):
                    s = 0.0
                    for t in range(n_t):
                        s += env[e, f, ch, t]
                    mu[ch] = s / n_t
                    sq = 0.0
                    raw = 0.0
                    for t in range(n_t):
                        d = env[e, f, ch, t] - mu[ch]
                        sq += d * d
                        raw += env[e, f, ch, t] * env[e, f, ch, t]
                    ss[ch] = sq
                    # A channel that does not vary relative to its own scale
                    # is undefined; a NaN fails the comparison.
                    defined[ch] = sq > UNDEFINED_RATIO_TOL * raw

                # Pearson correlation for upper triangle
                for i in range(n_ch):
                    for j in range(i, n_ch):
                        num = 0.0
                        for t in range(n_t):
                            num += (env[e, f, i, t] - mu[i]) * (env[e, f, j, t] - mu[j])
                        denom = np.sqrt(ss[i] * ss[j])
                        val = num / denom if defined[i] and defined[j] else np.nan
                        con[e, f, i, j] = val
                        con[e, f, j, i] = val  # symmetry

        return con
