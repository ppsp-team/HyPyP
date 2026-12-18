"""Tests of the ``trim_edges`` option of ``compute_freq_bands``.

With MNE's default padding (an odd reflection about the edge value), a
band-pass filter returns zero at the first and the last sample of every
epoch, so the phase there carries no information. ``trim_edges=True`` (the
default) drops these two samples after the Hilbert transform; the other
samples must be exactly those of ``trim_edges=False``, which reproduces the
values of HyPyP 0.6.2.
"""

import numpy as np
import pytest

from hypyp import analyses

SFREQ = 256
BANDS = {"theta": [4, 8], "alpha": [8, 12]}


def _data(n_epochs=3, n_channels=4, n_times=1024, seed=0):
    """White noise for two participants, shape (2, n_epochs, n_channels, n_times)."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((2, n_epochs, n_channels, n_times))


def test_default_drops_the_two_edge_samples():
    data = _data()
    out = analyses.compute_freq_bands(data, SFREQ, BANDS)
    assert out.shape == (2, 3, 4, len(BANDS), 1024 - 2)


def test_trimmed_samples_are_exactly_the_inner_untrimmed_ones():
    data = _data()
    trimmed = analyses.compute_freq_bands(data, SFREQ, BANDS)
    kept = analyses.compute_freq_bands(data, SFREQ, BANDS, trim_edges=False)
    np.testing.assert_array_equal(trimmed, kept[..., 1:-1])


def test_untrimmed_edges_are_zero_and_trimmed_edges_are_not():
    """The reason for the option: the band-passed (real) part is zero at both
    edges with MNE's default padding, and only there."""
    data = _data(n_times=1001, seed=1)
    kept = analyses.compute_freq_bands(data, SFREQ, BANDS, trim_edges=False)
    rms = np.sqrt(np.mean(kept.real**2))
    assert np.abs(kept.real[..., 0]).max() < 1e-12 * rms
    assert np.abs(kept.real[..., -1]).max() < 1e-12 * rms

    trimmed = analyses.compute_freq_bands(data, SFREQ, BANDS)
    # the new edges are ordinary samples, of typical magnitude
    assert np.median(np.abs(trimmed.real[..., 0])) > 1e-3 * rms
    assert np.median(np.abs(trimmed.real[..., -1])) > 1e-3 * rms


def test_unchanged_without_filtering():
    data = _data()
    out = analyses.compute_freq_bands(data, SFREQ, BANDS, filter_signal=False)
    off = analyses.compute_freq_bands(
        data, SFREQ, BANDS, filter_signal=False, trim_edges=False
    )
    assert out.shape[-1] == 1024
    np.testing.assert_array_equal(out, off)


def test_too_short_epochs_raise():
    with pytest.raises(ValueError, match="trim_edges=False"):
        analyses.compute_freq_bands(_data(n_times=2), SFREQ, BANDS)


@pytest.mark.parametrize("trim_edges", [True, False])
def test_pair_connectivity_forwards_trim_edges(trim_edges):
    data = _data()
    values = analyses.compute_freq_bands(data, SFREQ, BANDS, trim_edges=trim_edges)
    expected = analyses.compute_sync(values, "plv")
    con = analyses.pair_connectivity(data, SFREQ, BANDS, "plv", trim_edges=trim_edges)
    np.testing.assert_array_equal(con, expected)


def test_pair_connectivity_default_trims():
    data = _data()
    default = analyses.pair_connectivity(data, SFREQ, BANDS, "plv")
    trimmed = analyses.pair_connectivity(data, SFREQ, BANDS, "plv", trim_edges=True)
    kept = analyses.pair_connectivity(data, SFREQ, BANDS, "plv", trim_edges=False)
    np.testing.assert_array_equal(default, trimmed)
    assert not np.array_equal(default, kept)
