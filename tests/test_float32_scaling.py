"""
Float32 backends keep the amplitude range of the input (#303).

The Metal kernels and torch on MPS compute in float32. Without care, the power
of a sample overflows above an amplitude of about 1e19 and underflows below
about 1e-19, and sums of powers break earlier: MEG recorded in tesla (about
1e-13) gave NaN or infinite values on MPS. All nine metrics are invariant to a
positive constant factor on one channel, so the library multiplies each
channel by a power of two at the cast to float32
(``hypyp.sync.kernels._float32_range``): Metal PLI and wPLI while writing
their buffers, torch on MPS through ``hypyp.sync.base.scaled_complex64``.

The hardware tests compare each float32 backend with numpy, in float64, at
amplitudes from 1e-30 to 1e30 and with channels recorded at very different
scales; they skip on a machine without Metal or MPS. The tests of the factors
run everywhere, those of ``scaled_complex64`` wherever torch is installed.
"""

import warnings

import numpy as np
import pytest

from hypyp.sync import base, get_metric
from hypyp.sync.base import MPS_AVAILABLE, TORCH_AVAILABLE
from hypyp.sync.kernels import _float32_range, metal_device_problem
from hypyp.sync.kernels._float32_range import channel_scale_factors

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
METAL_METRICS = ("pli", "wpli", "accorr")

_METAL_PROBLEM = metal_device_problem()
_NO_MPS = pytest.mark.skipif(
    not (TORCH_AVAILABLE and MPS_AVAILABLE), reason="torch on MPS missing"
)
_NO_TORCH = pytest.mark.skipif(not TORCH_AVAILABLE, reason="torch missing")
_NO_METAL = pytest.mark.skipif(
    _METAL_PROBLEM is not None, reason=f"no Metal: {_METAL_PROBLEM}"
)
FLOAT32_CASES = [
    pytest.param(metric, "torch", marks=_NO_MPS, id=f"{metric}-torch-mps")
    for metric in METRICS
] + [
    pytest.param(metric, "metal", marks=_NO_METAL, id=f"{metric}-metal")
    for metric in METAL_METRICS
]

#: Shape of the synthetic input: epochs, frequencies, channels, samples.
E, F, C, T = 2, 2, 6, 256
#: float32 against float64: the largest error measured on these metrics at
#: any amplitude, once scaled, was 2.4e-7 (Metal wPLI); 1e-5 is the
#: tolerance of the other float32 tests of the package.
FLOAT32_TOL = 1e-5


def _signals(seed=0):
    """Analytic-like signals of unit amplitude whose amplitude and phase vary."""
    rng = np.random.default_rng(seed)
    amplitude = 1.0 + 0.5 * rng.random((E, F, C, T))
    phase = np.cumsum(rng.normal(0.0, 0.6, (E, F, C, T)), axis=-1)
    return amplitude * np.exp(1j * phase)


def _compute(metric, backend, signal):
    """One metric on one backend, as float64, warnings silenced."""
    params = {"signed": False} if metric == "ccorr" else None
    m = get_metric(metric, optimization=backend, metric_params=params)
    if backend == "torch":
        assert m._device == "mps", m._device
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        con = m.compute(signal, signal.shape[-1], (0, 1, 3, 2))
    return np.asarray(con, dtype=np.float64)


# -------------------------------------------------------------------------
# The factors
# -------------------------------------------------------------------------


def _peak_component(x):
    """Largest of |Re x| and |Im x| over time, per channel."""
    return np.maximum(np.abs(x.real), np.abs(x.imag)).max(axis=-1, keepdims=True)


def _assert_powers_of_two(factor):
    mantissa, _ = np.frexp(factor)
    assert np.isfinite(factor).all() and (mantissa == 0.5).all(), factor


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_factors_bring_the_peak_component_into_half_open_unit_interval(dtype):
    rng = np.random.default_rng(1)
    # 1e-30 to 1e30 stays inside complex64 as well.
    x = (_signals() * 10.0 ** rng.uniform(-30, 30, (E, F, C, 1))).astype(dtype)
    before = x.copy()
    factor = channel_scale_factors(x)
    assert factor.shape == (E, F, C, 1) and factor.dtype == np.float64
    _assert_powers_of_two(factor)
    peak = _peak_component(x.astype(np.complex128)) * factor
    assert ((peak >= 0.5) & (peak < 1.0)).all(), peak
    np.testing.assert_array_equal(x, before)


def test_factors_cover_the_whole_float64_range():
    # No square is taken, so a peak near either end of float64, a subnormal
    # one included, still gets a finite power of two.
    x = _signals()
    x[:, :, 0] *= 1e300
    x[:, :, 1] *= 1e-300
    x[:, :, 2] = 1e-320 + 0j
    factor = channel_scale_factors(x)
    _assert_powers_of_two(factor)
    scaled = _peak_component(x) * factor
    assert ((scaled[:, :, :2] >= 0.5) & (scaled[:, :, :2] < 1.0)).all(), scaled
    assert np.isfinite(scaled).all() and (scaled > 0).all(), scaled


def test_zero_and_non_finite_channels_get_a_factor_of_one():
    x = _signals() * 1e-13
    x[:, :, 1, :] = 0.0
    x[:, :, 2, 5] = np.nan
    x[:, :, 3, 7] = np.inf
    x[:, :, 4, 9] = complex(0.0, -np.inf)
    factor = channel_scale_factors(x)
    assert (factor[:, :, 1:5] == 1.0).all()
    scaled = _peak_component(x[:, :, [0, 5]]) * factor[:, :, [0, 5]]
    assert ((scaled >= 0.5) & (scaled < 1.0)).all(), scaled


def test_factors_do_not_depend_on_the_memory_layout():
    x = _signals() * 1e-13
    # Time not contiguous: the factors come from the real and imaginary
    # views instead of the float view.
    strided = np.ascontiguousarray(x.transpose(0, 1, 3, 2)).transpose(0, 1, 3, 2)
    assert strided.strides[-1] != strided.itemsize
    np.testing.assert_array_equal(
        channel_scale_factors(strided), channel_scale_factors(x)
    )


def test_factors_on_the_thread_pool_equal_those_of_one_thread(monkeypatch):
    rng = np.random.default_rng(2)
    shape = (4, 2, 8, 1 << 15)  # 2**21 samples, past the pool threshold
    x = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    x *= 10.0 ** rng.uniform(-30, 30, shape[:-1] + (1,))
    assert x.size >= _float32_range._POOL_MIN_ELEMENTS
    pooled = channel_scale_factors(x)
    monkeypatch.setattr(_float32_range, "_POOL_MIN_ELEMENTS", x.size + 1)
    np.testing.assert_array_equal(pooled, channel_scale_factors(x))


# -------------------------------------------------------------------------
# The torch-MPS input
# -------------------------------------------------------------------------


@_NO_TORCH
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_scaled_complex64_is_the_scaled_signal_cast_to_complex64(dtype):
    rng = np.random.default_rng(3)
    x = (_signals() * 10.0 ** rng.uniform(-30, 30, (E, F, C, 1))).astype(dtype)
    before = x.copy()
    y = base.scaled_complex64(x)
    assert y.dtype == np.complex64 and y.shape == x.shape
    factor = channel_scale_factors(x)
    expected = np.empty(x.shape, dtype=np.complex64)
    expected.real = (x.real * factor).astype(np.float32)
    expected.imag = (x.imag * factor).astype(np.float32)
    np.testing.assert_array_equal(y.view(np.uint32), expected.view(np.uint32))
    np.testing.assert_array_equal(x, before)


@_NO_TORCH
def test_scaled_complex64_keeps_an_infinite_sample_without_nan():
    x = _signals()
    x[:, :, 3, 7] = complex(np.inf, 0.5)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        y = base.scaled_complex64(x)
    assert np.isinf(y[:, :, 3, 7].real).all()
    np.testing.assert_array_equal(y[:, :, 3, 7].imag, np.float32(0.5))


# -------------------------------------------------------------------------
# Which backend scales
# -------------------------------------------------------------------------


def _spy(monkeypatch, owner, name):
    calls = []
    real = getattr(owner, name)

    def spy(signal):
        calls.append(signal.shape)
        return real(signal)

    monkeypatch.setattr(owner, name, spy)
    return calls


def test_float64_backends_are_not_scaled(monkeypatch):
    from hypyp.sync.kernels import _metal_dispatch

    to_torch = _spy(monkeypatch, base, "scaled_complex64")
    to_metal = _spy(monkeypatch, _metal_dispatch, "channel_scale_factors")
    _compute("plv", None, _signals())
    assert to_torch == [] and to_metal == []


@_NO_MPS
@pytest.mark.parametrize("metric", METRICS)
def test_torch_mps_input_is_scaled_once(metric, monkeypatch):
    calls = _spy(monkeypatch, base, "scaled_complex64")
    _compute(metric, "torch", _signals())
    assert calls == [(E, F, C, T)]


@_NO_METAL
@pytest.mark.parametrize("metric, n_calls", [("pli", 1), ("wpli", 1), ("accorr", 0)])
def test_metal_input_is_scaled_at_its_cast(metric, n_calls, monkeypatch):
    # Metal ACCorr normalises every sample to unit modulus in float64 before
    # its cast, so it receives no amplitude and is not scaled.
    from hypyp.sync.kernels import _metal_dispatch

    calls = _spy(monkeypatch, _metal_dispatch, "channel_scale_factors")
    in_base = _spy(monkeypatch, base, "scaled_complex64")
    _compute(metric, "metal", _signals())
    assert calls == [(E, F, C, T)] * n_calls and in_base == []


# -------------------------------------------------------------------------
# Float32 backends against numpy
# -------------------------------------------------------------------------


@pytest.mark.parametrize("scale", [1e-30, 1e-13, 1e20, 1e30])
@pytest.mark.parametrize("metric, backend", FLOAT32_CASES)
def test_float32_backend_matches_numpy_at_any_amplitude(metric, backend, scale):
    signal = _signals()
    expected = _compute(metric, None, signal)
    got = _compute(metric, backend, signal * scale)
    assert np.isfinite(got).all(), got
    np.testing.assert_allclose(got, expected, rtol=0, atol=FLOAT32_TOL)


@pytest.mark.parametrize("metric, backend", FLOAT32_CASES)
def test_float32_backend_with_channels_at_different_scales(metric, backend):
    # Participant 1 in tesla-like units, participant 2 in microvolt-like
    # units: per-channel invariance makes the float64 result that of the
    # unscaled signal, and the float32 backend must agree with it.
    signal = _signals()
    mixed = signal.copy()
    mixed[:, :, : C // 2] *= 1e-13
    mixed[:, :, C // 2 :] *= 1e5
    expected = _compute(metric, None, mixed)
    np.testing.assert_allclose(
        expected, _compute(metric, None, signal), rtol=0, atol=1e-12
    )
    got = _compute(metric, backend, mixed)
    assert np.isfinite(got).all(), got
    np.testing.assert_allclose(got, expected, rtol=0, atol=FLOAT32_TOL)
