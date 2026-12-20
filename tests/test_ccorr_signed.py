"""
Tests for the signed circular correlation and its warning.

The reference is written from equation 1.1 of Zimmermann et al. (2024),
with a plain loop over channel pairs, ``np.angle`` and
``scipy.stats.circmean``, independently of the angle-free implementations
it checks:

    signed CCorr[i, j] = sum_t sin(phi_i(t) - mu_i) sin(phi_j(t) - mu_j)
                         / sqrt(sum_t sin^2(phi_i(t) - mu_i)
                                * sum_t sin^2(phi_j(t) - mu_j))

where mu is the circular mean of the phase over the epoch.

Zimmermann, M., Schultz-Nielsen, K., Dumas, G., & Konvalinka, I. (2024).
Arbitrary methodological decisions skew inter-brain synchronization
estimates in hyperscanning-EEG studies. Imaging Neuroscience, 2.
https://doi.org/10.1162/imag_a_00350

Fisher, N. I. (1995). Statistical Analysis of Circular Data. Cambridge
University Press.
"""

import warnings

import numpy as np
import pytest
from scipy.stats import circmean

from hypyp.analyses import compute_sync, pair_connectivity
from hypyp.sync import get_metric
from hypyp.sync.base import NUMBA_AVAILABLE, TORCH_AVAILABLE
from hypyp.sync.ccorr import CCorr
from hypyp.sync.kernels import cuda_device_problem
from hypyp.sync.kernels import cuda_phase

TRANSPOSE_AXES = (0, 1, 3, 2)
#: torch on MPS computes in float32
MPS_TOL = 1e-4
#: start of the warning message, used to tell it from the backend warnings
WARNING_MATCH = "'ccorr' returns the absolute value of the circular correlation"


def _reference_signed(sig):
    """Signed CCorr from the equation, one pair at a time."""
    n_ep, n_freq, n_ch, _ = sig.shape
    out = np.zeros((n_ep, n_freq, n_ch, n_ch))
    for e in range(n_ep):
        for f in range(n_freq):
            dev = []
            for i in range(n_ch):
                phi = np.angle(sig[e, f, i])
                dev.append(np.sin(phi - circmean(phi, high=np.pi, low=-np.pi)))
            for i in range(n_ch):
                for j in range(n_ch):
                    num = np.sum(dev[i] * dev[j])
                    den = np.sqrt(np.sum(dev[i] ** 2) * np.sum(dev[j] ** 2))
                    out[e, f, i, j] = num / den
    return out


@pytest.fixture
def random_signal():
    """Complex signal (3 epochs, 2 frequencies, 6 channels, 200 samples)."""
    rng = np.random.default_rng(20261220)
    shape = (3, 2, 6, 200)
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def _oscillation(rng, n_times=256):
    """A 10-cycle oscillation whose phase wanders, as one unit-modulus channel."""
    t = np.arange(n_times) / n_times
    return np.exp(1j * (2 * np.pi * 10 * t + rng.uniform(-1, 1, n_times)))


def _compute(sig, optimization=None, **params):
    with warnings.catch_warnings():
        # a requested backend that cannot run falls back with a warning, and
        # the default warns about the absolute value; neither is tested here
        warnings.simplefilter("ignore", UserWarning)
        metric = CCorr(optimization=optimization, **params)
        con = metric.compute(sig, sig.shape[-1], TRANSPOSE_AXES)
    return metric, con


def _ccorr_warnings(caught):
    return [w for w in caught if WARNING_MATCH in str(w.message)]


# -------------------------------------------------------------------------
# Default unchanged, sign convention, reference
# -------------------------------------------------------------------------


def test_default_is_absolute_value_of_signed(random_signal):
    _, default = _compute(random_signal)
    _, explicit = _compute(random_signal, signed=False)
    _, signed = _compute(random_signal, signed=True)
    np.testing.assert_array_equal(default, explicit)
    np.testing.assert_array_equal(default, np.abs(signed))
    assert default.min() >= 0


def test_signed_numpy_matches_equation(random_signal):
    _, signed = _compute(random_signal, signed=True)
    np.testing.assert_allclose(
        signed, _reference_signed(random_signal), rtol=0, atol=1e-13
    )
    assert signed.min() < 0 < signed.max()


def test_mirror_phase_gives_minus_one():
    """phi_j = -phi_i: the deviations are opposite, so the signed value is -1."""
    x = _oscillation(np.random.default_rng(1))
    sig = np.stack([x, np.conj(x)])[np.newaxis, np.newaxis]
    _, signed = _compute(sig, signed=True)
    _, default = _compute(sig)
    np.testing.assert_allclose(signed[0, 0, 0, 1], -1, rtol=0, atol=1e-12)
    np.testing.assert_allclose(default[0, 0, 0, 1], 1, rtol=0, atol=1e-12)


def test_shifted_phase_gives_plus_one():
    """phi_j = phi_i + c: the circular mean moves by c, the deviations do not."""
    x = _oscillation(np.random.default_rng(2))
    sig = np.stack([x, x * np.exp(0.7j)])[np.newaxis, np.newaxis]
    _, signed = _compute(sig, signed=True)
    np.testing.assert_allclose(signed[0, 0, 0, 1], 1, rtol=0, atol=1e-12)


def test_signed_is_symmetric_with_unit_diagonal(random_signal):
    _, signed = _compute(random_signal, signed=True)
    np.testing.assert_allclose(signed, signed.swapaxes(-1, -2), rtol=0, atol=1e-15)
    np.testing.assert_allclose(
        np.diagonal(signed, axis1=-2, axis2=-1), 1, rtol=0, atol=1e-13
    )


def test_absolute_value_inflates_the_epoch_average_of_independent_signals():
    """
    The reason for the warning: on independent channels the signed values
    average towards zero as epochs are added, their absolute values do not.
    """
    # Independent uniform phases: each epoch's signed value has a spread of
    # about 1/sqrt(256) = 0.0625 around 0, so over 200 epochs its mean has a
    # spread of about 0.0044, while the mean absolute value is about
    # 0.0625 * sqrt(2 / pi) = 0.05.
    rng = np.random.default_rng(3)
    shape = (200, 1, 2, 256)
    sig = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    _, signed = _compute(sig, signed=True)
    _, default = _compute(sig)
    assert abs(signed[:, 0, 0, 1].mean()) < 0.02
    assert default[:, 0, 0, 1].mean() > 0.035


@pytest.mark.parametrize("bad", ["true", 1, 0.0, [True]])
def test_signed_must_be_boolean_or_none(bad):
    with pytest.raises(TypeError, match="signed must be True, False or None"):
        CCorr(signed=bad)


def test_numpy_bool_and_none_accepted():
    assert CCorr(signed=np.bool_(True)).signed is True
    assert CCorr(signed=None).signed is False


# -------------------------------------------------------------------------
# The warning
# -------------------------------------------------------------------------


def test_warns_when_signed_not_given(random_signal):
    with pytest.warns(UserWarning, match=WARNING_MATCH) as caught:
        CCorr().compute(random_signal, random_signal.shape[-1], TRANSPOSE_AXES)
    message = str(_ccorr_warnings(caught)[0].message)
    assert "signed=True" in message
    assert "metric_params={'signed': True}" in message
    assert "{'signed': False}" in message
    assert "equation 1.1" in message


def test_warns_when_signed_is_none(random_signal):
    with pytest.warns(UserWarning, match=WARNING_MATCH):
        CCorr(signed=None).compute(
            random_signal, random_signal.shape[-1], TRANSPOSE_AXES
        )


@pytest.mark.parametrize("signed", [False, True])
def test_no_warning_when_signed_given(random_signal, signed):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        CCorr(signed=signed).compute(
            random_signal, random_signal.shape[-1], TRANSPOSE_AXES
        )
    assert not _ccorr_warnings(caught)


def test_compute_sync_warning_points_at_the_caller():
    sig = _hyper_signal(np.random.default_rng(4))
    with pytest.warns(UserWarning, match=WARNING_MATCH) as caught:
        compute_sync(sig, "ccorr")
    assert _ccorr_warnings(caught)[0].filename == __file__


@pytest.mark.parametrize("signed", [False, True])
def test_compute_sync_no_warning_when_signed_given(signed):
    sig = _hyper_signal(np.random.default_rng(5))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        compute_sync(sig, "ccorr", metric_params={"signed": signed})
    assert not _ccorr_warnings(caught)


def test_construction_alone_does_not_warn():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        get_metric("ccorr")
    assert not _ccorr_warnings(caught)


# -------------------------------------------------------------------------
# Accelerated backends against the numpy path, in both modes
# -------------------------------------------------------------------------


@pytest.mark.skipif(not NUMBA_AVAILABLE, reason="Numba not available")
@pytest.mark.parametrize("signed", [False, True])
def test_numba_matches_numpy(random_signal, signed):
    _, ref = _compute(random_signal, signed=signed)
    metric, out = _compute(random_signal, "numba", signed=signed)
    assert metric._backend == "numba"
    np.testing.assert_allclose(out, ref, rtol=1e-9, atol=1e-12)
    np.testing.assert_array_equal(out, out.swapaxes(-1, -2))


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="Torch not available")
@pytest.mark.parametrize("signed", [False, True])
def test_torch_matches_numpy(random_signal, signed):
    _, ref = _compute(random_signal, signed=signed)
    metric, out = _compute(random_signal, "torch", signed=signed)
    assert metric._backend == "torch"
    tol = MPS_TOL if metric._device == "mps" else 1e-12
    np.testing.assert_allclose(out, ref, rtol=0, atol=tol)
    if signed:
        assert out.min() < 0


@pytest.mark.skipif(
    cuda_device_problem() is not None,
    reason=f"CuPy not available or no usable GPU: {cuda_device_problem()}",
)
@pytest.mark.parametrize("signed", [False, True])
def test_cuda_matches_numpy(random_signal, signed):
    _, ref = _compute(random_signal, signed=signed)
    metric, out = _compute(random_signal, "cuda_kernel", signed=signed)
    assert metric._backend == "cuda_kernel"
    np.testing.assert_allclose(out, ref, rtol=1e-9, atol=1e-12)
    np.testing.assert_array_equal(out, out.swapaxes(-1, -2))


def test_cuda_signed_source_differs_only_by_the_absolute_value():
    """The signed kernel is the default one without ``fabs``, renamed."""
    default = cuda_phase._CCORR_SOURCE
    signed = cuda_phase._CCORR_SIGNED_SOURCE
    assert default.count("fabs(num)") == 1
    assert "fabs" not in signed
    assert "void ccorr_signed_kernel(" in signed
    rebuilt = signed.replace("? (num / den)", "? (fabs(num) / den)").replace(
        "ccorr_signed_kernel(", "ccorr_kernel("
    )
    assert rebuilt == default


# -------------------------------------------------------------------------
# metric_params through get_metric, compute_sync and pair_connectivity
# -------------------------------------------------------------------------


def test_get_metric_forwards_metric_params():
    assert get_metric("ccorr", metric_params={"signed": True}).signed is True
    assert get_metric("ccorr", metric_params={"signed": False}).signed is False
    assert get_metric("ccorr").signed is False


def _hyper_signal(rng):
    """Analytic signal as compute_sync takes it: (2, epochs, ch, freq, times)."""
    shape = (2, 4, 3, 2, 128)
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def test_compute_sync_signed_epoch_average():
    sig = _hyper_signal(np.random.default_rng(7))
    per_epoch = compute_sync(
        sig, "ccorr", epochs_average=False, metric_params={"signed": True}
    )
    averaged = compute_sync(sig, "ccorr", metric_params={"signed": True})
    default = compute_sync(
        sig, "ccorr", epochs_average=False, metric_params={"signed": False}
    )
    np.testing.assert_allclose(averaged, per_epoch.mean(axis=1), atol=1e-15)
    np.testing.assert_array_equal(default, np.abs(per_epoch))
    assert per_epoch.min() < 0


def test_pair_connectivity_forwards_metric_params():
    rng = np.random.default_rng(10)
    data = rng.standard_normal((2, 3, 4, 256))
    kwargs = dict(
        sampling_rate=128,
        frequencies={"alpha": [8, 12]},
        mode="ccorr",
        epochs_average=False,
    )
    signed = pair_connectivity(data, metric_params={"signed": True}, **kwargs)
    default = pair_connectivity(data, metric_params={"signed": False}, **kwargs)
    np.testing.assert_allclose(default, np.abs(signed), rtol=0, atol=0)
    assert signed.min() < 0
