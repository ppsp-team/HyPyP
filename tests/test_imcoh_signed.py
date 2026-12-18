"""
Tests for the signed imaginary coherence and for ``metric_params``.

The reference is written from the equation of Nolte et al. (2004), with a
plain loop over channel pairs and NumPy complex arithmetic, independently
of the vectorised implementations it checks:

    signed ImCoh[i, j] = Im(sum_t X_i(t) conj(X_j(t)))
                         / sqrt(sum_t |X_i(t)|^2 * sum_t |X_j(t)|^2)

Nolte, G., Bai, O., Wheaton, L., Mari, Z., Vorbach, S., & Hallett, M.
(2004). Identifying true brain interaction from EEG data using the
imaginary part of coherency. Clinical Neurophysiology, 115(10), 2292-2307.
https://doi.org/10.1016/j.clinph.2004.04.029
"""

import warnings

import numpy as np
import pytest

from hypyp.analyses import compute_sync, pair_connectivity
from hypyp.sync import get_metric
from hypyp.sync.base import NUMBA_AVAILABLE, TORCH_AVAILABLE
from hypyp.sync.imaginary_coh import ImCoh
from hypyp.sync.kernels import cuda_device_problem

TRANSPOSE_AXES = (0, 1, 3, 2)
#: torch on MPS computes in float32
MPS_TOL = 1e-4


def _reference_signed(sig):
    """Signed ImCoh from the equation, one pair at a time."""
    n_ep, n_freq, n_ch, _ = sig.shape
    out = np.zeros((n_ep, n_freq, n_ch, n_ch))
    for e in range(n_ep):
        for f in range(n_freq):
            for i in range(n_ch):
                for j in range(n_ch):
                    xi, xj = sig[e, f, i], sig[e, f, j]
                    num = np.imag(np.sum(xi * np.conj(xj)))
                    den = np.sqrt(np.sum(np.abs(xi) ** 2) * np.sum(np.abs(xj) ** 2))
                    out[e, f, i, j] = num / den
    return out


@pytest.fixture
def random_signal():
    """Complex signal (3 epochs, 2 frequencies, 6 channels, 200 samples)."""
    rng = np.random.default_rng(20261218)
    shape = (3, 2, 6, 200)
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def _assert_kernel_antisymmetric(con):
    """
    Exact antisymmetry off the diagonal, a near-zero diagonal.

    The numba and CUDA kernels compute the upper triangle and write its
    opposite below, so off the diagonal the identity is exact. On the
    diagonal Im(X_i X_i*) is 0 in exact arithmetic, but the CUDA compiler
    fuses ``si*ci - ci*si`` into a fused multiply-add, which leaves a residue
    of about 1e-18 (``--fmad=false`` gives exactly 0); the default kernel
    returns the absolute value of the same residue.
    """
    n_ch = con.shape[-1]
    upper = np.triu_indices(n_ch, k=1)
    np.testing.assert_array_equal(
        con[..., upper[0], upper[1]], -con[..., upper[1], upper[0]]
    )
    np.testing.assert_allclose(
        np.diagonal(con, axis1=-2, axis2=-1), 0, rtol=0, atol=1e-15
    )


def _compute(sig, optimization=None, **params):
    with warnings.catch_warnings():
        # a requested backend that cannot run falls back with a warning;
        # the tests that need the backend skip on their own
        warnings.simplefilter("ignore", UserWarning)
        metric = ImCoh(optimization=optimization, **params)
    return metric, metric.compute(sig, sig.shape[-1], TRANSPOSE_AXES)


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


def test_sign_convention_phase_lead():
    """Channel 0 is 45 degrees ahead of channel 1: +sin(45 deg) at [0, 1]."""
    t = np.arange(256) / 256
    lead = np.exp(2j * np.pi * (10 * t + 1 / 8))
    lag = np.exp(2j * np.pi * 10 * t)
    sig = np.stack([lead, lag])[np.newaxis, np.newaxis]
    _, con = _compute(sig, signed=True)
    np.testing.assert_allclose(con[0, 0, 0, 1], np.sqrt(0.5), atol=1e-12)
    np.testing.assert_allclose(con[0, 0, 1, 0], -np.sqrt(0.5), atol=1e-12)


def test_signed_is_antisymmetric(random_signal):
    _, signed = _compute(random_signal, signed=True)
    np.testing.assert_allclose(signed, -signed.swapaxes(-1, -2), rtol=0, atol=1e-15)
    np.testing.assert_allclose(np.diagonal(signed, axis1=-2, axis2=-1), 0, atol=1e-15)


@pytest.mark.parametrize("bad", ["true", 1, None, [True]])
def test_signed_must_be_boolean(bad):
    with pytest.raises(TypeError, match="signed must be True or False"):
        ImCoh(signed=bad)


def test_numpy_bool_accepted():
    assert ImCoh(signed=np.bool_(True)).signed is True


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
    if signed:
        _assert_kernel_antisymmetric(out)


@pytest.mark.skipif(not TORCH_AVAILABLE, reason="Torch not available")
@pytest.mark.parametrize("signed", [False, True])
def test_torch_matches_numpy(random_signal, signed):
    _, ref = _compute(random_signal, signed=signed)
    metric, out = _compute(random_signal, "torch", signed=signed)
    assert metric._backend == "torch"
    tol = MPS_TOL if metric._device == "mps" else 1e-12
    np.testing.assert_allclose(out, ref, rtol=0, atol=tol)
    if signed:
        np.testing.assert_allclose(out, -out.swapaxes(-1, -2), rtol=0, atol=tol)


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
    if signed:
        _assert_kernel_antisymmetric(out)


# -------------------------------------------------------------------------
# metric_params through get_metric, compute_sync and pair_connectivity
# -------------------------------------------------------------------------


def test_get_metric_forwards_metric_params():
    assert get_metric("imcoh", metric_params={"signed": True}).signed is True
    assert get_metric("imaginary_coh", metric_params={"signed": True}).signed
    assert get_metric("imcoh").signed is False
    assert get_metric("imcoh", metric_params={}).signed is False


def test_get_metric_does_not_mutate_metric_params():
    params = {"signed": True}
    get_metric("imcoh", metric_params=params)
    assert params == {"signed": True}


@pytest.mark.parametrize("mode", ["plv", "ccorr", "accorr", "coh", "pli", "wpli"])
def test_unknown_parameter_raises_and_names_metric(mode):
    with pytest.raises(TypeError, match=f"metric '{mode}' takes no parameter 'signed'"):
        get_metric(mode, metric_params={"signed": True})


def test_unknown_parameter_lists_accepted_ones():
    with pytest.raises(TypeError, match="its parameters: 'signed'"):
        get_metric("imcoh", metric_params={"sign": True})


def test_metric_params_must_be_dict():
    with pytest.raises(TypeError, match="metric_params must be a dict"):
        get_metric("imcoh", metric_params=[("signed", True)])


def test_optimization_not_allowed_in_metric_params():
    with pytest.raises(TypeError, match="own argument"):
        get_metric("imcoh", metric_params={"optimization": "numba"})


def _hyper_signal(rng):
    """Analytic signal as compute_sync takes it: (2, epochs, ch, freq, times)."""
    shape = (2, 4, 3, 2, 128)
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def test_compute_sync_signed_epoch_average():
    sig = _hyper_signal(np.random.default_rng(7))
    per_epoch = compute_sync(
        sig, "imaginary_coh", epochs_average=False, metric_params={"signed": True}
    )
    averaged = compute_sync(sig, "imcoh", metric_params={"signed": True})
    default = compute_sync(sig, "imcoh", epochs_average=False)
    np.testing.assert_allclose(averaged, per_epoch.mean(axis=1), atol=1e-15)
    np.testing.assert_array_equal(default, np.abs(per_epoch))
    assert per_epoch.min() < 0


def test_compute_sync_default_unchanged_by_empty_params():
    sig = _hyper_signal(np.random.default_rng(8))
    np.testing.assert_array_equal(
        compute_sync(sig, "plv"), compute_sync(sig, "plv", metric_params={})
    )


def test_compute_sync_rejects_unknown_parameter():
    sig = _hyper_signal(np.random.default_rng(9))
    with pytest.raises(TypeError, match="metric 'plv' takes no parameter"):
        compute_sync(sig, "plv", metric_params={"signed": True})


def test_pair_connectivity_forwards_metric_params():
    rng = np.random.default_rng(10)
    data = rng.standard_normal((2, 3, 4, 256))
    # per epoch: the mean of absolute values is not the absolute mean
    kwargs = dict(
        sampling_rate=128,
        frequencies={"alpha": [8, 12]},
        mode="imcoh",
        epochs_average=False,
    )
    signed = pair_connectivity(data, metric_params={"signed": True}, **kwargs)
    default = pair_connectivity(data, **kwargs)
    np.testing.assert_allclose(default, np.abs(signed), rtol=0, atol=0)
    assert signed.min() < 0
