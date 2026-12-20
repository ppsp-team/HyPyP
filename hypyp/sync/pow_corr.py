#!/usr/bin/env python
# coding=utf-8

"""
Power Correlation (PowCorr) connectivity metric.

PowCorr is the Pearson correlation between the **squared** envelope
(instantaneous power) of two channels — closely related to envelope
correlation (``EnvCorr``) but applied to power instead of amplitude.
See the ``PowCorr`` class for the public API.

Notes
-----
Power correlation is a standard companion to envelope correlation in
resting-state hyperscanning analyses; the two often qualitatively
agree but differ in their sensitivity to outlier amplitude bursts (the
squaring in PowCorr amplifies them).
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


class PowCorr(BaseMetric):
    """
    Power Correlation connectivity metric.

    Power Correlation measures the correlation between the power (squared
    amplitude) of two signals across time.

    Mathematical formulation:
        PowCorr = correlation(|X|², |Y|²) over time samples

    The implementation normalizes the power values by subtracting the mean
    and dividing by the product of standard deviations.

    References
    ----------
    Colclough, G. L., Woolrich, M. W., Tewarie, P. K., Brookes, M. J.,
    Quinn, A. J., & Smith, S. M. (2016). How reliable are MEG resting-state
    connectivity metrics? NeuroImage, 138, 284-293.
    """

    name = "powcorr"
    _dispatch_via_table = True

    def compute(
        self, complex_signal: np.ndarray, n_samp: int, transpose_axes: tuple
    ) -> np.ndarray:
        """
        Compute Power Correlation.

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
            Power Correlation connectivity matrix with shape
            (n_epoch, n_freq, 2*n_ch, 2*n_ch).
        """
        return super().compute(complex_signal, n_samp, transpose_axes)

    def _compute_cuda(self, complex_signal, n_samp, transpose_axes):
        """CUDA kernel for Power Correlation."""
        from .kernels.cuda_amplitude import powcorr_cuda

        return powcorr_cuda(complex_signal)

    def _compute_numpy(
        self, complex_signal: np.ndarray, n_samp: int, transpose_axes: tuple
    ) -> np.ndarray:
        """NumPy implementation of Power Correlation."""
        n_epoch, n_freq, n_ch_total = complex_signal.shape[:3]
        env = np.abs(complex_signal) ** 2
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
        Numba JIT implementation of Power Correlation.

        Fuses mean-centering, Pearson numerator, and denominator into a
        single loop pass with parallel epoch processing. Zero intermediate
        tensor allocations — accumulates in CPU registers.
        """
        env = np.abs(complex_signal) ** 2
        with NUMBA_KERNEL_LOCK:
            return _powcorr_numba_kernel(env)

    def _compute_torch(
        self, complex_signal: np.ndarray, n_samp: int, transpose_axes: tuple
    ) -> np.ndarray:
        """
        PyTorch implementation of Power Correlation.

        Computes power as abs(sig)² then Pearson correlation entirely in
        float32 (MPS) or float64 (CPU/CUDA). No complex arithmetic on GPU
        after envelope extraction.

        Uses L2-normalization instead of separate numerator/denominator to
        avoid float32 underflow: power values are already small (~|z|²),
        and the denominator sqrt(sum(dev²_i) * sum(dev²_j)) involves 4th
        powers that underflow in float32.
        """
        device = self._device
        float_type = torch.float32 if device == "mps" else torch.float64
        complex_type = torch.complex64 if device == "mps" else torch.complex128

        sig = torch.from_numpy(complex_signal).to(device=device, dtype=complex_type)
        # Power: |z|² via abs then square
        env = (torch.abs(sig).to(dtype=float_type)) ** 2
        del sig  # free complex tensor

        # A channel that does not vary relative to its own scale is
        # undefined; a NaN fails the comparison.
        raw_sq = torch.sum(env**2, dim=3)

        # Center the power
        mu = torch.mean(env, dim=3, keepdim=True)
        env = env - mu

        # L2-normalize per channel: env_hat = env / ||env||
        # Then dot(env_hat_i, env_hat_j) = Pearson correlation directly
        sum_sq = torch.sum(env**2, dim=3)
        defined = sum_sq > UNDEFINED_RATIO_TOL * raw_sq
        # An undefined channel is divided by 1 here and masked below, so that
        # its 0/0 does not reach the einsum.
        norm = torch.sqrt(sum_sq).unsqueeze(-1)
        norm = torch.where(defined.unsqueeze(-1), norm, torch.ones_like(norm))
        env = env / norm

        con = torch.einsum("efit,efjt->efij", env, env)
        both = defined.unsqueeze(-1) & defined.unsqueeze(-2)
        con = torch.where(both, con, torch.full_like(con, float("nan")))
        return con.cpu().numpy()


# Numba JIT kernel (module-level for caching)
if NUMBA_AVAILABLE:

    @njit(parallel=True, cache=True)
    def _powcorr_numba_kernel(env):
        """
        Fused Pearson correlation on power envelopes.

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
