import matplotlib.pyplot as plt
import numpy as np
import pytest

from hypyp.connectivity.connectivities import Connectivities
from hypyp.dataclasses.freq_band import FreqBands


@pytest.mark.parametrize("shape", [(1, 4, 4), (1, 5, 4, 4)])
def test_input_matrix_is_not_modified(shape):
    matrix = np.random.default_rng(0).random(shape)
    original = matrix.copy()
    Connectivities("plv", FreqBands({"a": [8, 12]}), matrix, ["c1", "c2"])
    np.testing.assert_array_equal(matrix, original)


def test_intra_diagonal_is_zero():
    matrix = np.ones((1, 4, 4))
    conn = Connectivities("plv", FreqBands({"a": [8, 12]}), matrix, ["c1", "c2"])
    np.testing.assert_array_equal(conn.intra1[0].values, [[0, 1], [1, 0]])


def test_plot_connectivity_for_freq_band():
    matrix = np.random.default_rng(0).random((1, 4, 4))
    conn = Connectivities("plv", FreqBands({"a": [8, 12]}), matrix, ["c1", "c2"])
    fig = conn.plot_connectivity_for_freq_band("a")
    assert fig is not None
    plt.close("all")
