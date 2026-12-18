"""
Tests for the block-wise, threaded input preparation of Metal ACCorr.

The three float32 inputs of the kernel (imag and real parts of x / |x|, and
angle(x)) are prepared block by block over the epoch-frequency slices, by a
thread pool when there is more than one block. Every block, however the
slices are cut, must give the bits of the whole-array computation it
replaces, special values included, and so must the ACCorr result.
"""

import numpy as np
import pytest

from hypyp.sync.kernels import metal_device_problem

pytestmark = pytest.mark.skipif(
    metal_device_problem() is not None,
    reason=f"Metal not available or no device: {metal_device_problem()}",
)


def _awkward_complex(shape, rng):
    """Complex values whose normalisation and angle hit the special cases.

    Zeros of both signs give 0/0, infinities and NaNs propagate, and
    subnormal amplitudes overflow in NumPy's division by a real divisor.
    """
    z = np.empty(shape, dtype=np.complex128)
    z.real = rng.standard_normal(shape) * 10.0 ** rng.integers(-30, 30, size=shape)
    z.imag = rng.standard_normal(shape) * 10.0 ** rng.integers(-30, 30, size=shape)
    specials = [0.0, -0.0, np.nan, np.inf, -np.inf, 5e-324, 1e-310, 1e300, 3.5e38]
    re, im = z.real.reshape(-1), z.imag.reshape(-1)
    k = 0
    for a in specials:
        for b in specials:
            re[k], im[k] = a, b
            k += 1
    return z


def _whole_array_inputs(x):
    """The preparation the block-wise one replaces, cast as the kernel reads it."""
    z = x / np.abs(x)
    return (
        np.imag(z).astype(np.float32),
        np.real(z).astype(np.float32),
        np.angle(x).astype(np.float32),
    )


def _buffer_values(buffer, n):
    return np.frombuffer(buffer.contents().as_buffer(n * 4), dtype=np.float32)


@pytest.mark.parametrize(
    "block_elements",
    [
        1 << 20,  # one block: no thread pool
        5 * 7,  # one slice per block, threaded
        3 * 5 * 7,  # three slices per block, the last block shorter
    ],
)
def test_prepared_inputs_equal_the_whole_array_computation(monkeypatch, block_elements):
    """Same bits as the whole-array preparation, one block or many."""
    import Metal

    from hypyp.sync.kernels import metal_accorr

    monkeypatch.setattr(metal_accorr, "_BLOCK_ELEMENTS", block_elements)
    rng = np.random.default_rng(370)
    shape4 = (4, 5, 5, 7)  # 20 epoch-frequency slices of 5 channels x 7 samples
    shape = (20, 5, 7)
    x = _awkward_complex(shape4, rng)

    device = Metal.MTLCreateSystemDefaultDevice()
    with np.errstate(all="ignore"):
        expected = _whole_array_inputs(x.reshape(shape))
        buffers = metal_accorr._prepare_inputs(device, x, shape)
    for buffer, ref in zip(buffers, expected):
        got = _buffer_values(buffer, ref.size)
        np.testing.assert_array_equal(
            got.view(np.uint32), ref.reshape(-1).view(np.uint32)
        )


def test_threads_keep_the_callers_error_state(monkeypatch):
    """A caller's ``np.errstate`` applies inside the worker threads too."""
    import Metal

    from hypyp.sync.kernels import metal_accorr

    monkeypatch.setattr(metal_accorr, "_BLOCK_ELEMENTS", 5 * 7)
    x = np.ones((4, 5, 5, 7), dtype=np.complex128)
    x[3, 4, 0, 0] = 0.0  # 0 / 0 in the last block
    device = Metal.MTLCreateSystemDefaultDevice()
    with np.errstate(invalid="raise"), pytest.raises(FloatingPointError):
        metal_accorr._prepare_inputs(device, x, (20, 5, 7))


def test_accorr_result_does_not_depend_on_the_blocks(monkeypatch):
    """ACCorr gives the same bits with one block or with many threaded ones."""
    from hypyp.sync.kernels import metal_accorr

    rng = np.random.default_rng(18)
    x = rng.standard_normal((3, 4, 6, 50)) + 1j * rng.standard_normal((3, 4, 6, 50))
    one_block = metal_accorr.accorr_metal(x)
    monkeypatch.setattr(metal_accorr, "_BLOCK_ELEMENTS", 6 * 50)
    many_blocks = metal_accorr.accorr_metal(x)
    np.testing.assert_array_equal(
        many_blocks.view(np.uint64 if many_blocks.dtype == np.float64 else np.uint32),
        one_block.view(np.uint64 if one_block.dtype == np.float64 else np.uint32),
    )
