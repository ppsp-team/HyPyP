#!/usr/bin/env python
# coding=utf-8

"""
Circular Correlation (CCorr) connectivity metric.

CCorr is the circular analogue of Pearson's r: it measures the linear
correlation between the sines of phase deviations from a global
circular mean. See the ``CCorr`` class for the public API.

References
----------
Fisher, N. I. (1995). *Statistical Analysis of Circular Data*.
Cambridge University Press.

Zimmermann, M., Schultz-Nielsen, K., Dumas, G., & Konvalinka, I. (2024).
Arbitrary methodological decisions skew inter-brain synchronization
estimates in hyperscanning-EEG studies. *Imaging Neuroscience*, 2.
https://doi.org/10.1162/imag_a_00350
"""

import warnings
from typing import Optional

import numpy as np

from .base import (
    BaseMetric,
    channel_power,
    measurable_channels,
    pair_mask,
    UNDEFINED_RATIO_TOL,
    TORCH_AVAILABLE,
    NUMBA_AVAILABLE,
    NUMBA_KERNEL_LOCK,
)

if TORCH_AVAILABLE:
    import torch

if NUMBA_AVAILABLE:
    from numba import njit, prange


class CCorr(BaseMetric):
    """
    Circular Correlation connectivity metric.

    CCorr measures the circular correlation coefficient between the phases
    of two signals, using the circular mean for phase centering.

    Mathematical formulation, for channels i and j of one epoch and one
    frequency, with phases phi_i(t) and phi_j(t), circular means mu_i and
    mu_j, and sums over the time samples of the epoch (Zimmermann et al.,
    2024, equation 1.1):

        signed CCorr[i, j] = Σ sin(phi_i - mu_i) sin(phi_j - mu_j)
                             / √(Σ sin²(phi_i - mu_i) · Σ sin²(phi_j - mu_j))

        CCorr[i, j] = |signed CCorr[i, j]|   (default)

    By default the absolute value is returned, in [0, 1], as in every
    earlier release. With ``signed=True`` the sign is kept, in [-1, 1], as
    the published definition: positive when the two phases deviate from
    their circular means in the same direction, negative when they deviate
    in opposite directions (one phase turning as the mirror image of the
    other). The matrix is symmetric in both modes and its diagonal is 1.

    The absolute value is taken in each epoch, before ``compute_sync``
    averages the epochs. On independent signals the signed values scatter
    around zero and their average tends to zero as epochs are added, while
    the average of their absolute values stays positive: on unrelated
    alpha-band signals with 2-second epochs, the average was 0.17 with the
    absolute value against 0.01 signed, and 0.37 against 0.17 with
    half-second epochs.

    When ``signed`` is not given, ``compute`` warns that the default takes
    the absolute value; passing ``signed=False`` or ``signed=True``
    silences the warning.

    Parameters
    ----------
    optimization : str, list of str or None, optional
        Computation backend; see ``BaseMetric``. CCorr is implemented in
        numpy, numba, torch and the CUDA kernels; there is no Metal kernel.
    signed : bool or None, optional
        Keep the sign of the circular correlation (default None, which
        computes the absolute value, as ``False`` does, and warns). Through
        ``compute_sync`` or ``pair_connectivity``, pass
        ``metric_params={'signed': True}``.

    Raises
    ------
    TypeError
        If ``signed`` is neither a boolean nor None.

    Warns
    -----
    UserWarning
        From ``compute``, when ``signed`` was not given.

    Examples
    --------
    >>> import numpy as np
    >>> from hypyp.sync import CCorr
    >>> rng = np.random.default_rng(0)
    >>> t = np.arange(256) / 256
    >>> phase = 2 * np.pi * 10 * t + rng.uniform(-1, 1, 256)
    >>> x = np.stack([np.exp(1j * phase), np.exp(-1j * phase)])  # mirror image
    >>> sig = x[np.newaxis, np.newaxis]  # (1 epoch, 1 frequency, 2 channels, 256)
    >>> con = CCorr(signed=True).compute(sig, 256, (0, 1, 3, 2))
    >>> round(float(con[0, 0, 0, 1]), 4)
    -1.0

    References
    ----------
    Fisher, N. I. (1995). Statistical analysis of circular data. Cambridge University Press.

    Zimmermann, M., Schultz-Nielsen, K., Dumas, G., & Konvalinka, I. (2024).
    Arbitrary methodological decisions skew inter-brain synchronization
    estimates in hyperscanning-EEG studies. Imaging Neuroscience, 2.
    https://doi.org/10.1162/imag_a_00350
    """

    name = "ccorr"
    _dispatch_via_table = True

    def __init__(self, optimization=None, signed: Optional[bool] = None):
        # None means "not given": the default, which warns at compute time.
        # A string such as "false" would be truthy, so only booleans pass.
        if signed is not None and not isinstance(signed, (bool, np.bool_)):
            raise TypeError(
                f"signed must be True, False or None, got {type(signed).__name__}"
            )
        self._signed_given = signed is not None
        self.signed = bool(signed) if signed is not None else False
        super().__init__(optimization=optimization)

    def compute(
        self, complex_signal: np.ndarray, n_samp: int, transpose_axes: tuple
    ) -> np.ndarray:
        """
        Compute Circular Correlation.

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
            CCorr connectivity matrix with shape (n_epoch, n_freq, 2*n_ch, 2*n_ch):
            the absolute value, or the signed value when the metric was built
            with ``signed=True``.

        Warns
        -----
        UserWarning
            When the metric was built without ``signed``.
        """
        if not self._signed_given:
            warnings.warn(
                "'ccorr' returns the absolute value of the circular "
                "correlation, taken in each epoch before the epochs are "
                "averaged. On independent signals this inflates the measure: "
                "the signed values scatter around zero, their absolute values "
                "do not, so the average stays above zero however many epochs "
                "are added. signed=True gives the circular correlation as "
                "published, in [-1, 1] (Zimmermann et al., 2024, equation "
                "1.1). Pass metric_params={'signed': True} to compute_sync or "
                "pair_connectivity (signed=True to CCorr) for the signed "
                "value, or {'signed': False} to keep the absolute value "
                "without this warning.",
                UserWarning,
                # 1 this method, 2 compute_sync, 3 the caller of compute_sync
                stacklevel=3,
            )
        return super().compute(complex_signal, n_samp, transpose_axes)

    def _compute_cuda(self, complex_signal, n_samp, transpose_axes):
        """CUDA kernel for CCorr."""
        from .kernels.cuda_phase import ccorr_cuda

        return ccorr_cuda(complex_signal, signed=self.signed)

    def _compute_numpy(
        self, complex_signal: np.ndarray, n_samp: int, transpose_axes: tuple
    ) -> np.ndarray:
        """
        NumPy implementation of CCorr.

        Uses inline circular mean (atan2(mean(sin), mean(cos))) instead of
        scipy.stats.circmean to remove the scipy dependency from this module.
        Mathematically identical: circmean(x, high=pi, low=-pi) == atan2(mean(sin(x)), mean(cos(x))).
        """
        n_epoch = complex_signal.shape[0]
        n_freq = complex_signal.shape[1]
        n_ch_total = complex_signal.shape[2]

        angle = np.angle(complex_signal)
        # Circular mean: atan2(mean(sin(angle)), mean(cos(angle)))
        # Equivalent to scipy.stats.circmean(angle, high=pi, low=-pi, axis=3)
        mu_angle = np.arctan2(
            np.mean(np.sin(angle), axis=3),
            np.mean(np.cos(angle), axis=3),
        ).reshape(n_epoch, n_freq, n_ch_total, 1)
        angle = np.sin(angle - mu_angle)

        # Undefined (NaN) for a channel whose phase does not spread around its
        # circular mean, sum sin^2(phi - mu) <= UNDEFINED_RATIO_TOL * n_times,
        # and for a zero or non-finite channel, whose phase np.angle reports
        # as a finite number.
        spread = np.sum(angle**2, axis=3) > UNDEFINED_RATIO_TOL * angle.shape[3]
        defined = pair_mask(spread & measurable_channels(channel_power(complex_signal)))

        formula = "nilm,nimk->nilk"
        with np.errstate(divide="ignore", invalid="ignore"):
            con = np.einsum(formula, angle, angle.transpose(transpose_axes)) / np.sqrt(
                np.einsum(
                    "nil,nik->nilk",
                    np.sum(angle**2, axis=3),
                    np.sum(angle**2, axis=3),
                )
            )
        if not self.signed:
            con = np.abs(con)
        return np.where(defined, con, np.nan)

    def _compute_numba(
        self, complex_signal: np.ndarray, n_samp: int, transpose_axes: tuple
    ) -> np.ndarray:
        """
        Numba JIT implementation of CCorr using angle-free reformulation.

        Works with cos(φ)/sin(φ) directly, avoiding all transcendental
        functions inside the JIT-compiled loops. Uses prange for
        parallelization across epochs and symmetry exploitation (upper triangle).
        """
        # A zero or non-finite sample gives a NaN phase, hence a NaN row.
        with np.errstate(divide="ignore", invalid="ignore"):
            phase = complex_signal / np.abs(complex_signal)
        c = np.real(phase)
        s = np.imag(phase)
        with NUMBA_KERNEL_LOCK:
            return _ccorr_numba_kernel(c, s, self.signed)

    def _compute_torch(
        self, complex_signal: np.ndarray, n_samp: int, transpose_axes: tuple
    ) -> np.ndarray:
        """
        PyTorch implementation of CCorr using angle-free reformulation.

        Instead of extracting phase angles (torch.angle + arctan2 + sin),
        works directly with cos(φ) and sin(φ) from the unit-phase signal.

        The circular centering sin(φ - μ) is reformulated as:
            d(t) = sin(φ(t)) * C̄ - cos(φ(t)) * S̄
        where C̄ = mean(cos(φ)), S̄ = mean(sin(φ)).
        The normalization factor R = √(C̄² + S̄²) cancels in the correlation.

        This eliminates all transcendental functions (angle, arctan2, sin)
        after the initial phase normalization, improving MPS float32 precision.
        """
        device = self._device
        complex_type = torch.complex64 if device == "mps" else torch.complex128

        sig = torch.from_numpy(complex_signal).to(device=device, dtype=complex_type)

        # Unit-phase signal: same as PLV
        phase = sig / torch.abs(sig)
        c, s = phase.real, phase.imag  # cos(φ), sin(φ)

        # Circular mean components (no atan2)
        C_bar = torch.mean(c, dim=3, keepdim=True)  # (E, F, C, 1)
        S_bar = torch.mean(s, dim=3, keepdim=True)  # (E, F, C, 1)

        # Centered signal: d(t) = s(t)*C_bar - c(t)*S_bar
        # R factor cancels in correlation, no division needed
        d = s * C_bar - c * S_bar  # (E, F, C, T)

        # Correlation via einsum
        formula = "efit,efjt->efij"
        num = torch.einsum(formula, d, d)
        sum_sq = torch.sum(d**2, dim=3)
        den = torch.sqrt(torch.einsum("efi,efj->efij", sum_sq, sum_sq))

        con = num / den
        if not self.signed:
            con = torch.abs(con)
        # d = R sin(phi - mu) with R^2 = C_bar^2 + S_bar^2, so the phase
        # spread sum sin^2(phi - mu) <= UNDEFINED_RATIO_TOL * n_times reads
        # sum d^2 <= UNDEFINED_RATIO_TOL * n_times * R^2. A NaN phase (zero or
        # non-finite sample) fails the comparison.
        r2 = (C_bar**2 + S_bar**2).squeeze(-1)
        defined = sum_sq > UNDEFINED_RATIO_TOL * d.shape[-1] * r2
        both = defined.unsqueeze(-1) & defined.unsqueeze(-2)
        con = torch.where(both, con, torch.full_like(con, float("nan")))
        return con.cpu().numpy()


# Numba JIT kernel (module-level for caching)
if NUMBA_AVAILABLE:

    @njit(parallel=True, cache=True)
    def _ccorr_numba_kernel(c, s, signed):
        """
        Angle-free CCorr kernel: no transcendental functions inside loops.

        Uses d_i(t) = s_i(t)*C_bar_i - c_i(t)*S_bar_i for circular centering.
        The normalization factor R cancels in the correlation.
        Exploits symmetry: CCorr(i,j) == CCorr(j,i), signed or not.
        """
        n_ep, n_freq, n_ch, n_t = c.shape
        con = np.zeros((n_ep, n_freq, n_ch, n_ch))

        for e in prange(n_ep):
            for f in range(n_freq):
                # Pre-compute mean(cos) and mean(sin) per channel
                C_bar = np.zeros(n_ch)
                S_bar = np.zeros(n_ch)
                for ch in range(n_ch):
                    c_sum = 0.0
                    s_sum = 0.0
                    for t in range(n_t):
                        c_sum += c[e, f, ch, t]
                        s_sum += s[e, f, ch, t]
                    C_bar[ch] = c_sum / n_t
                    S_bar[ch] = s_sum / n_t

                # Phase spread: d = R sin(phi - mu) with R^2 = C_bar^2 +
                # S_bar^2, so sum sin^2(phi - mu) <= UNDEFINED_RATIO_TOL * n_t
                # reads sum d^2 <= UNDEFINED_RATIO_TOL * n_t * R^2. A NaN
                # phase fails the comparison.
                defined = np.zeros(n_ch, dtype=np.bool_)
                for ch in range(n_ch):
                    dd = 0.0
                    for t in range(n_t):
                        d = s[e, f, ch, t] * C_bar[ch] - c[e, f, ch, t] * S_bar[ch]
                        dd += d * d
                    defined[ch] = dd > UNDEFINED_RATIO_TOL * n_t * (
                        C_bar[ch] ** 2 + S_bar[ch] ** 2
                    )

                # Correlation for upper triangle + diagonal
                for i in range(n_ch):
                    for j in range(i, n_ch):
                        num = 0.0
                        den_i = 0.0
                        den_j = 0.0
                        for t in range(n_t):
                            # d(t) = s(t)*C_bar - c(t)*S_bar
                            di = s[e, f, i, t] * C_bar[i] - c[e, f, i, t] * S_bar[i]
                            dj = s[e, f, j, t] * C_bar[j] - c[e, f, j, t] * S_bar[j]
                            num += di * dj
                            den_i += di * di
                            den_j += dj * dj
                        denom = np.sqrt(den_i * den_j)
                        if defined[i] and defined[j]:
                            if signed:
                                val = num / denom
                            else:
                                val = np.abs(num) / denom
                        else:
                            val = np.nan
                        con[e, f, i, j] = val
                        con[e, f, j, i] = val  # symmetry

        return con
