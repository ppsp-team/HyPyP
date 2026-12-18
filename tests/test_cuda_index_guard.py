"""The CUDA kernels refuse inputs that overflow their 32-bit indices (#298).

These tests need neither a GPU nor CuPy: the check reads only the shape and
runs before anything touches the device. The oversized inputs are broadcast
views of a single value, so they take no memory.
"""

import numpy as np
import pytest

from hypyp.sync.kernels._cuda_dispatch import INT32_INDEX_LIMIT, check_index_range
from hypyp.sync.kernels.cuda_accorr import accorr_cuda
from hypyp.sync.kernels.cuda_amplitude import (
    coh_cuda,
    envcorr_cuda,
    imcoh_cuda,
    powcorr_cuda,
)
from hypyp.sync.kernels.cuda_phase import ccorr_cuda, pli_cuda, plv_cuda, wpli_cuda

ENTRY_POINTS = [
    plv_cuda,
    ccorr_cuda,
    accorr_cuda,
    coh_cuda,
    imcoh_cuda,
    envcorr_cuda,
    powcorr_cuda,
    pli_cuda,
    wpli_cuda,
]


def test_limit_is_two_to_the_31():
    assert INT32_INDEX_LIMIT == 2**31


@pytest.mark.parametrize(
    "n_ef, n_ch, n_t",
    [
        (131072, 16, 1024),  # input count exactly 2**31
        (512, 2048, 2),  # output count exactly 2**31
        (2**31 - 1, 1, 1),  # thread count 2**31 - 1
    ],
)
def test_largest_accepted_sizes(n_ef, n_ch, n_t):
    check_index_range(n_ef, n_ch, n_t)


@pytest.mark.parametrize(
    "n_ef, n_ch, n_t, which",
    [
        (131073, 16, 1024, "input"),
        (513, 2048, 2, "output"),
        (2**31, 1, 1, "thread count"),
    ],
)
def test_smallest_refused_sizes(n_ef, n_ch, n_t, which):
    with pytest.raises(ValueError, match=which):
        check_index_range(n_ef, n_ch, n_t)


@pytest.mark.parametrize("entry_point", ENTRY_POINTS, ids=lambda f: f.__name__)
def test_entry_points_refuse_before_touching_the_device(entry_point):
    oversized = np.broadcast_to(np.complex128(1 + 1j), (131073, 1, 16, 1024))
    with pytest.raises(ValueError, match="too large for the CUDA kernels"):
        entry_point(oversized)
