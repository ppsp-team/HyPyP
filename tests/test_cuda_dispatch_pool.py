"""CUDA dispatch: cached pair indices and no pool flush per call (#309).

These tests need neither a GPU nor CuPy. The pair indices are plain numpy. The
dispatch is run against a stand-in for CuPy built on numpy, with a Python
kernel that computes the sum over samples of s_i * s_j + c_i * c_j, so that the
test sees which pairs the dispatch launches, where it writes them, and whether
it touches the memory pool.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from hypyp.sync.kernels import _cuda_dispatch, cuda_accorr


def loop_pairs(n_ch):
    """The double loop the dispatchers used before the cache."""
    idx_i, idx_j = [], []
    for i in range(n_ch):
        for j in range(i, n_ch):
            idx_i.append(i)
            idx_j.append(j)
    return np.array(idx_i, dtype=np.int32), np.array(idx_j, dtype=np.int32)


@pytest.mark.parametrize("n_ch", [1, 2, 3, 16, 255, 256])
def test_pair_indices_match_the_loop(n_ch):
    rows, cols = _cuda_dispatch.pair_indices(n_ch)
    ref_rows, ref_cols = loop_pairs(n_ch)
    assert rows.dtype == np.int32 and cols.dtype == np.int32
    np.testing.assert_array_equal(rows, ref_rows)
    np.testing.assert_array_equal(cols, ref_cols)


def test_pair_indices_are_cached_and_read_only():
    first = _cuda_dispatch.pair_indices(8)
    second = _cuda_dispatch.pair_indices(8)
    assert first[0] is second[0] and first[1] is second[1]
    with pytest.raises(ValueError):
        first[0][0] = 5


def fake_cupy():
    """A numpy stand-in for the parts of CuPy the dispatch uses."""
    pool = MagicMock(name="memory_pool")
    fake = SimpleNamespace(
        asarray=lambda a, dtype=None: np.array(a, dtype=dtype),
        zeros=np.zeros,
        asnumpy=np.asarray,
        float64=np.float64,
        get_default_memory_pool=lambda: pool,
    )
    return fake, pool


def fake_kernel(grid, block, args):
    """Python version of a pairwise kernel: one (slice, pair) per 'thread'."""
    s_flat, c_flat, out, pairs_i, pairs_j = args[:5]
    for ef in range(out.shape[0]):
        for i, j in zip(pairs_i, pairs_j):
            value = np.sum(
                s_flat[ef, i] * s_flat[ef, j] + c_flat[ef, i] * c_flat[ef, j]
            )
            out[ef, i, j] = value
            out[ef, j, i] = value


def test_dispatch_launches_every_pair_and_does_not_flush(monkeypatch):
    fake, pool = fake_cupy()
    monkeypatch.setattr(_cuda_dispatch, "cp", fake, raising=False)
    rng = np.random.default_rng(0)
    signal = rng.standard_normal((2, 1, 5, 7)) + 1j * rng.standard_normal((2, 1, 5, 7))

    result = _cuda_dispatch.run_pairwise_kernel(signal, lambda: fake_kernel)

    expected = np.real(np.einsum("efit,efjt->efij", signal, np.conj(signal)))
    np.testing.assert_allclose(result, expected, rtol=1e-12)
    pool.free_all_blocks.assert_not_called()


def test_accorr_dispatch_does_not_flush(monkeypatch):
    fake, pool = fake_cupy()
    monkeypatch.setattr(cuda_accorr, "cp", fake, raising=False)
    monkeypatch.setattr(
        cuda_accorr, "_get_accorr", lambda: lambda grid, block, args: None
    )
    rng = np.random.default_rng(1)
    signal = rng.standard_normal((1, 1, 3, 4)) + 1j * rng.standard_normal((1, 1, 3, 4))

    cuda_accorr.accorr_cuda(signal)

    pool.free_all_blocks.assert_not_called()
