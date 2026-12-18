#!/usr/bin/env python
# coding=utf-8

"""
Synchrony and connectivity metrics for hyperscanning analysis.

Public API
----------
``BaseMetric``
    Base class. Concrete metrics inherit from it and implement
    ``_compute_numpy`` plus the optional accelerated ``_compute_*`` methods.

Concrete metric classes (one per file):

- ``PLV`` (``hypyp.sync.plv``) — Phase Locking Value.
- ``CCorr`` (``hypyp.sync.ccorr``) — Circular Correlation.
- ``ACCorr`` (``hypyp.sync.accorr``) — Adjusted Circular Correlation.
- ``Coh`` (``hypyp.sync.coh``) — Coherence.
- ``ImCoh`` (``hypyp.sync.imaginary_coh``) — Imaginary Coherence.
- ``PLI`` (``hypyp.sync.pli``) — Phase Lag Index.
- ``WPLI`` (``hypyp.sync.wpli``) — Weighted Phase Lag Index.
- ``EnvCorr`` (``hypyp.sync.envelope_corr``) — Envelope Correlation.
- ``PowCorr`` (``hypyp.sync.pow_corr``) — Power Correlation.

Helpers
-------
``multiply_conjugate``, ``multiply_conjugate_time``,
``multiply_product``, ``multiply_conjugate_torch``,
``multiply_conjugate_time_torch``
    Einsum building blocks shared across the metric implementations.

Dispatcher
----------
``METRICS``
    Dict mapping mode strings to metric classes.
``get_metric``
    Lookup helper used by ``hypyp.eeg.analyses.compute_sync`` and
    ``hypyp.eeg.analyses.pair_connectivity``.

Per-metric mathematical details and references live in each metric
class's docstring.
"""

from typing import Optional, Union

from .base import (
    BaseMetric,
    multiply_conjugate,
    multiply_conjugate_time,
    multiply_product,
    multiply_conjugate_torch,
    multiply_conjugate_time_torch,
)
from .plv import PLV
from .ccorr import CCorr
from .accorr import ACCorr
from .coh import Coh
from .imaginary_coh import ImCoh
from .pli import PLI
from .wpli import WPLI
from .envelope_corr import EnvCorr
from .pow_corr import PowCorr

# Metric registry: maps mode names to metric classes
METRICS = {
    "plv": PLV,
    "ccorr": CCorr,
    "accorr": ACCorr,
    "coh": Coh,
    "imcoh": ImCoh,
    "pli": PLI,
    "wpli": WPLI,
    "envcorr": EnvCorr,
    "powcorr": PowCorr,
}

# Alternative names of the metrics, accepted by get_metric and compute_sync
METRIC_ALIASES = {
    "envelope_corr": "envcorr",
    "pow_corr": "powcorr",
    "imaginary_coh": "imcoh",
}

__all__ = [
    # Base classes and utilities
    "BaseMetric",
    "multiply_conjugate",
    "multiply_conjugate_time",
    "multiply_product",
    "multiply_conjugate_torch",
    "multiply_conjugate_time_torch",
    # Metric classes
    "PLV",
    "CCorr",
    "ACCorr",
    "Coh",
    "ImCoh",
    "PLI",
    "WPLI",
    "EnvCorr",
    "PowCorr",
    # Registry
    "METRICS",
    "METRIC_ALIASES",
    "get_metric",
]


def get_metric(
    mode: str, optimization: Optional[Union[str, list]] = None
) -> BaseMetric:
    """
    Get a connectivity metric instance by name.

    Parameters
    ----------
    mode : str
        Name of the connectivity metric. One of: 'plv', 'ccorr', 'accorr',
        'coh', 'imcoh', 'pli', 'wpli', 'envcorr', 'powcorr'. The aliases
        'imaginary_coh', 'envelope_corr' and 'pow_corr' are accepted too.
    optimization : str or list of str, optional
        Optimization strategy. Options: None or 'numpy', 'auto', 'numba',
        'torch', 'metal', 'cuda_kernel', or a list of backend names such as
        ``['metal', 'numba']``, tried in order: the first backend that can
        run on the machine is used, numpy with a warning when none can.
        See BaseMetric for fallback behavior.

    Returns
    -------
    metric : BaseMetric
        An instance of the requested metric class.

    Raises
    ------
    ValueError
        If the mode is not recognized, ``optimization`` is unknown, or
        ``optimization`` is a list that is empty or holds a name that is not
        a backend.
    TypeError
        If a list given as ``optimization`` holds something that is not a
        string.

    Examples
    --------
    >>> from hypyp.sync import get_metric
    >>> plv = get_metric('plv', optimization='auto')          # benchmark-driven
    >>> pli = get_metric('pli', optimization=['metal', 'numba'])  # your order
    >>> wpli = get_metric('wpli', optimization='numba')       # numba, on the CPU
    """
    mode_lower = mode.lower()
    # a name registered in METRICS wins, so an alias never hides a metric
    # that a user registered under that name
    if mode_lower not in METRICS:
        mode_lower = METRIC_ALIASES.get(mode_lower, mode_lower)
    if mode_lower not in METRICS:
        available = ", ".join(METRICS.keys())
        raise ValueError(f"Unknown metric mode '{mode}'. Available: {available}")

    return METRICS[mode_lower](optimization=optimization)
