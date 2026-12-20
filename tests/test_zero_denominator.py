"""
Undefined sync values: a zero denominator gives NaN on every backend (#297).

Each metric divides by a quantity that vanishes on some inputs: the power of
a zero channel, the spread of a constant phase or amplitude, the imaginary
cross-spectrum of two channels with the same phase (wPLI), or any quantity
touched by a NaN sample. The value is then undefined, and every backend must
return NaN for it, never 0 or a finite number built from rounding residues.
The other values of the same matrix must stay finite, and a warning must name
the channels that have no defined value.

The cases are built so that the expected answer does not depend on the
backend: each degenerate channel is degenerate exactly (zero, constant), and
the tolerance that turns residues into NaN, ``UNDEFINED_RATIO_TOL``, is far
from both the residues and the ratios of real signals (see the comment above
it in ``hypyp/sync/base.py``).
"""

import warnings

import numpy as np
import pytest

from hypyp.analyses import compute_sync
from hypyp.sync import get_metric
from hypyp.sync.base import NUMBA_AVAILABLE, TORCH_AVAILABLE
from hypyp.sync.kernels import cuda_device_problem, metal_device_problem

METRICS = (
    "plv",
    "ccorr",
    "accorr",
    "coh",
    "imcoh",
    "pli",
    "wpli",
    "envcorr",
    "powcorr",
)
METAL_METRICS = {"pli", "wpli", "accorr"}

_CUDA_PROBLEM = cuda_device_problem()
_METAL_PROBLEM = metal_device_problem()
_BACKEND_MARKS = {
    "numpy": [],
    "numba": [pytest.mark.skipif(not NUMBA_AVAILABLE, reason="numba missing")],
    "torch": [pytest.mark.skipif(not TORCH_AVAILABLE, reason="torch missing")],
    "metal": [
        pytest.mark.skipif(
            _METAL_PROBLEM is not None, reason=f"no Metal: {_METAL_PROBLEM}"
        )
    ],
    "cuda_kernel": [
        pytest.mark.skipif(
            _CUDA_PROBLEM is not None, reason=f"no CUDA: {_CUDA_PROBLEM}"
        )
    ],
}


def _cases(metrics=METRICS):
    """Every (metric, backend) pair that exists, with its skip marks."""
    return [
        pytest.param(metric, backend, marks=marks, id=f"{metric}-{backend}")
        for metric in metrics
        for backend, marks in _BACKEND_MARKS.items()
        if backend != "metal" or metric in METAL_METRICS
    ]


#: Shape of the synthetic input: epochs, frequencies, channels, samples.
#: Six channels, so that the warning can name "participant p channel c".
E, F, C, T = 2, 2, 6, 64
#: The channel made degenerate in each case.
K = 2


def _signals(n_times=T, seed=0):
    """Analytic-like signals whose amplitude and phase both vary."""
    rng = np.random.default_rng(seed)
    amplitude = 1.0 + 0.5 * rng.random((E, F, C, n_times))
    phase = np.cumsum(rng.normal(0.0, 0.6, (E, F, C, n_times)), axis=-1)
    return amplitude * np.exp(1j * phase)


def _compute(metric, backend, signal):
    """Run one backend, return the result and the warnings it emitted."""
    m = get_metric(metric, optimization=backend)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        con = m.compute(signal, signal.shape[-1], (0, 1, 3, 2))
    return np.asarray(con, dtype=np.float64), caught


def _undefined_warnings(caught):
    return [
        w
        for w in caught
        if issubclass(w.category, UserWarning) and "undefined (NaN)" in str(w.message)
    ]


def _assert_row_undefined(con, k=K):
    """Row and column k NaN, diagonal included; every other value finite."""
    assert np.isnan(con[..., k, :]).all(), con[..., k, :]
    assert np.isnan(con[..., :, k]).all(), con[..., :, k]
    rest = np.delete(np.delete(con, k, axis=-1), k, axis=-2)
    assert np.isfinite(rest).all(), rest


def _assert_no_runtime_warning(caught):
    runtime = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert not runtime, [str(w.message) for w in runtime]


# -------------------------------------------------------------------------
# A channel without a measurable signal
# -------------------------------------------------------------------------


@pytest.mark.parametrize("metric, backend", _cases())
def test_zero_channel_is_undefined(metric, backend):
    x = _signals()
    x[:, :, K, :] = 0.0
    con, caught = _compute(metric, backend, x)
    _assert_row_undefined(con)
    _assert_no_runtime_warning(caught)


@pytest.mark.parametrize("value", [np.nan, np.inf], ids=["nan", "inf"])
@pytest.mark.parametrize("metric, backend", _cases())
def test_non_finite_sample_is_undefined(metric, backend, value):
    x = _signals()
    x[:, :, K, T // 2] = value
    con, caught = _compute(metric, backend, x)
    _assert_row_undefined(con)
    if np.isnan(value):
        # inf * 0 inside numpy's products may still warn, truthfully.
        _assert_no_runtime_warning(caught)


# -------------------------------------------------------------------------
# A constant amplitude or phase: undefined only for the metrics built on it
# -------------------------------------------------------------------------


def _constant_amplitude():
    x = _signals()
    x[:, :, K, :] = 2.0 * np.exp(1j * np.angle(x[:, :, K, :]))
    return x


def _constant_phase():
    x = _signals()
    x[:, :, K, :] = np.abs(x[:, :, K, :]) * np.exp(1j * 0.7)
    return x


@pytest.mark.parametrize("metric, backend", _cases())
def test_constant_amplitude(metric, backend):
    con, caught = _compute(metric, backend, _constant_amplitude())
    if metric in {"envcorr", "powcorr"}:
        _assert_row_undefined(con)
    else:
        assert np.isfinite(con).all()
    _assert_no_runtime_warning(caught)


@pytest.mark.parametrize("metric, backend", _cases())
def test_constant_phase(metric, backend):
    con, caught = _compute(metric, backend, _constant_phase())
    if metric in {"ccorr", "accorr"}:
        _assert_row_undefined(con)
    else:
        assert np.isfinite(con).all()
    _assert_no_runtime_warning(caught)


@pytest.mark.parametrize(
    "metric, backend", _cases(("envcorr", "powcorr", "ccorr", "accorr"))
)
def test_one_sample_epochs_are_undefined(metric, backend):
    """One sample has no spread: every value of these metrics is undefined."""
    con, caught = _compute(metric, backend, _signals(n_times=1))
    assert np.isnan(con).all(), con
    _assert_no_runtime_warning(caught)


# -------------------------------------------------------------------------
# wPLI: two channels with the same phase, and the diagonal
# -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "factor",
    [1.0, 3.0, -1.0, -0.25],
    ids=["same", "scaled", "opposite", "opposite-scaled"],
)
@pytest.mark.parametrize("metric, backend", _cases(("wpli",)))
def test_wpli_collinear_pair_is_undefined(metric, backend, factor):
    """x_j = a x_i makes Im(x_i conj x_j) zero at every sample: wPLI is 0/0."""
    x = _signals()
    j = K + 1
    x[:, :, j, :] = factor * x[:, :, K, :]
    con, caught = _compute(metric, backend, x)
    assert np.isnan(con[..., K, j]).all() and np.isnan(con[..., j, K]).all()
    mask = np.ones((C, C), dtype=bool)
    mask[K, j] = mask[j, K] = False
    assert np.isfinite(con[..., mask]).all()
    _assert_no_runtime_warning(caught)


@pytest.mark.parametrize(
    "factor",
    [1.0, 3.0, -1.0, -0.25],
    ids=["same", "scaled", "opposite", "opposite-scaled"],
)
@pytest.mark.parametrize("metric, backend", _cases(("pli",)))
def test_pli_collinear_pair_is_zero(metric, backend, factor):
    """x_j = a x_i makes Im(x_i conj x_j) zero at every sample: PLI is 0.

    The signs of the rounding residues are arbitrary, and before the fix
    they gave up to 0.14 on Metal for identical channels and 0.05 on every
    backend for x_j = 3 x_i.
    """
    x = _signals()
    j = K + 1
    x[:, :, j, :] = factor * x[:, :, K, :]
    con, caught = _compute(metric, backend, x)
    assert (con[..., K, j] == 0.0).all() and (con[..., j, K] == 0.0).all()
    assert np.isfinite(con).all()
    assert not any("undefined" in str(w.message) for w in caught)
    _assert_no_runtime_warning(caught)


@pytest.mark.parametrize("metric, backend", _cases(("wpli", "pli")))
def test_phase_lag_diagonal_is_zero(metric, backend):
    """The diagonal of PLI and wPLI keeps the documented value 0."""
    con, _ = _compute(metric, backend, _signals())
    assert (np.diagonal(con, axis1=-2, axis2=-1) == 0.0).all()


# -------------------------------------------------------------------------
# Real signals are untouched
# -------------------------------------------------------------------------


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e3])
@pytest.mark.parametrize("metric, backend", _cases())
def test_defined_signals_give_no_nan_and_no_warning(metric, backend, scale):
    con, caught = _compute(metric, backend, scale * _signals())
    assert np.isfinite(con).all()
    assert not _undefined_warnings(caught)


@pytest.mark.parametrize("metric, backend", _cases())
def test_small_channel_is_not_undefined(metric, backend):
    """The test is relative to each channel's own scale, not to the others."""
    x = _signals()
    x[:, :, K, :] *= 1e-8
    con, caught = _compute(metric, backend, x)
    assert np.isfinite(con).all()
    assert not _undefined_warnings(caught)


# -------------------------------------------------------------------------
# All backends agree
# -------------------------------------------------------------------------


def _mixed_case():
    """A zero channel, a NaN sample, a constant amplitude, a constant phase."""
    x = _signals()
    x[:, :, 0, :] = 0.0
    x[:, :, 1, T // 3] = np.nan
    x[:, :, 3, :] = 2.0 * np.exp(1j * np.angle(x[:, :, 3, :]))
    x[:, :, 4, :] = np.abs(x[:, :, 4, :]) * np.exp(1j * 0.7)
    return x


@pytest.mark.parametrize("metric, backend", _cases())
def test_backends_agree_with_numpy(metric, backend):
    x = _mixed_case()
    expected, _ = _compute(metric, "numpy", x)
    con, _ = _compute(metric, backend, x)
    np.testing.assert_array_equal(np.isnan(con), np.isnan(expected))
    np.testing.assert_allclose(con, expected, rtol=1e-4, atol=1e-5, equal_nan=True)


# -------------------------------------------------------------------------
# The warning
# -------------------------------------------------------------------------


@pytest.mark.parametrize("metric", METRICS)
def test_warning_names_the_channel(metric):
    x = _signals()
    x[:, :, K, :] = 0.0
    _, caught = _compute(metric, "numpy", x)
    found = _undefined_warnings(caught)
    assert len(found) == 1, [str(w.message) for w in caught]
    message = str(found[0].message)
    assert repr(metric) in message
    # C = 6 stacked channels, three per participant: index 2 is the third
    # channel of participant 1.
    assert "participant 1 channel 2 (index 2)" in message


def test_compute_sync_leaves_undefined_epochs_out_of_the_average():
    """A channel zero in one epoch only keeps the average of the others."""
    rng = np.random.default_rng(1)
    n_ch, n_epochs, n_freq, n_samp = 3, 4, 2, 64
    amplitude = 1.0 + 0.5 * rng.random((2, n_epochs, n_ch, n_freq, n_samp))
    phase = np.cumsum(rng.normal(0.0, 0.6, amplitude.shape), axis=-1)
    signal = amplitude * np.exp(1j * phase)
    signal[0, 1, 0, :, :] = 0.0  # participant 1, channel 0, epoch 1

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        per_epoch = compute_sync(signal, "coh", epochs_average=False)
        averaged = compute_sync(signal, "coh", epochs_average=True)

    assert np.isnan(per_epoch[:, 1, 0, :]).all()
    assert np.isfinite(averaged).all()
    # Pairs with channel 0 average the three other epochs; the rest all four.
    kept = [e for e in range(n_epochs) if e != 1]
    np.testing.assert_allclose(averaged[:, 0, :], per_epoch[:, kept, 0, :].mean(axis=1))
    np.testing.assert_allclose(
        averaged[:, 1:, 1:], per_epoch[:, :, 1:, 1:].mean(axis=1)
    )
    assert _undefined_warnings(caught)
    _assert_no_runtime_warning(caught)


def test_compute_sync_warns_when_a_value_is_undefined_in_every_epoch():
    """A channel zero in every epoch: NaN average and a clear warning."""
    rng = np.random.default_rng(2)
    n_ch, n_epochs, n_freq, n_samp = 3, 3, 2, 64
    amplitude = 1.0 + 0.5 * rng.random((2, n_epochs, n_ch, n_freq, n_samp))
    phase = np.cumsum(rng.normal(0.0, 0.6, amplitude.shape), axis=-1)
    signal = amplitude * np.exp(1j * phase)
    signal[1, :, 2, :, :] = 0.0  # participant 2, channel 2, every epoch

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        averaged = compute_sync(signal, "plv", epochs_average=True)

    k = n_ch + 2
    assert np.isnan(averaged[:, k, :]).all() and np.isnan(averaged[:, :, k]).all()
    rest = np.delete(np.delete(averaged, k, axis=-1), k, axis=-2)
    assert np.isfinite(rest).all()
    messages = [str(w.message) for w in caught]
    assert any("undefined in every epoch" in m for m in messages), messages
    assert any("participant 2 channel 2 (index 5)" in m for m in messages), messages
    _assert_no_runtime_warning(caught)
