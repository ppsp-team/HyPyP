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
    Lookup helper used by ``hypyp.analyses.compute_sync`` and
    ``hypyp.analyses.pair_connectivity``.

Per-metric mathematical details and references live in each metric
class's docstring.
"""

import inspect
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
    mode: str,
    optimization: Optional[Union[str, list]] = None,
    metric_params: Optional[dict] = None,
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
    metric_params : dict, optional
        Parameters of the metric itself, passed to its class as keyword
        arguments, such as ``{'signed': True}`` for 'imcoh' or 'ccorr' (see
        ``ImCoh`` and ``CCorr``). Default: none. A parameter the metric's class does not
        take raises ``TypeError``.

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
        string, if ``metric_params`` is not a dict, holds
        ``'optimization'``, or holds a parameter the metric does not take.

    Examples
    --------
    >>> from hypyp.sync import get_metric
    >>> plv = get_metric('plv', optimization='auto')          # benchmark-driven
    >>> pli = get_metric('pli', optimization=['metal', 'numba'])  # your order
    >>> wpli = get_metric('wpli', optimization='numba')       # numba, on the CPU
    >>> imcoh = get_metric('imcoh', metric_params={'signed': True})  # signed
    """
    mode_lower = mode.lower()
    # a name registered in METRICS wins, so an alias never hides a metric
    # that a user registered under that name
    if mode_lower not in METRICS:
        mode_lower = METRIC_ALIASES.get(mode_lower, mode_lower)
    if mode_lower not in METRICS:
        available = ", ".join(METRICS.keys())
        raise ValueError(f"Unknown metric mode '{mode}'. Available: {available}")

    metric_class = METRICS[mode_lower]
    params = _check_metric_params(metric_class, mode_lower, metric_params)
    return metric_class(optimization=optimization, **params)


def _check_metric_params(metric_class, mode: str, metric_params) -> dict:
    """
    Validate ``metric_params`` against the constructor of ``metric_class``.

    The check happens before construction so that the error names the
    metric and the parameters it takes, rather than Python's generic
    "unexpected keyword argument" raised from ``BaseMetric.__init__``.

    Parameters
    ----------
    metric_class : type
        The metric class that will be built.
    mode : str
        The metric's registered name, used in error messages.
    metric_params : dict or None
        The parameters to check.

    Returns
    -------
    params : dict
        A shallow copy of ``metric_params`` (empty when it is None).

    Raises
    ------
    TypeError
        If ``metric_params`` is not a dict, holds ``'optimization'`` (which
        has its own argument), or holds a name the constructor does not take.
    """
    if metric_params is None:
        return {}
    if not isinstance(metric_params, dict):
        raise TypeError(
            f"metric_params must be a dict, got {type(metric_params).__name__}"
        )
    if "optimization" in metric_params:
        raise TypeError("pass 'optimization' as its own argument, not in metric_params")
    signature = inspect.signature(metric_class.__init__)
    accepted = [
        name
        for name, p in signature.parameters.items()
        if name not in ("self", "optimization")
        and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
    ]
    takes_any = any(p.kind is p.VAR_KEYWORD for p in signature.parameters.values())
    unknown = [name for name in metric_params if name not in accepted]
    if unknown and not takes_any:
        takes = ", ".join(repr(n) for n in accepted) if accepted else "none"
        raise TypeError(
            f"metric '{mode}' takes no parameter {', '.join(map(repr, unknown))}"
            f" in metric_params; its parameters: {takes}"
        )
    return dict(metric_params)
