"""
Tests for the buffer preparation of the Metal dispatch (#309).

The pair indices are built once per channel count, and the float32 inputs
are cast straight into the shared Metal buffers. Both changes must leave the
kernels' inputs, and therefore their results, unchanged bit for bit. The
pair-index tests need no GPU; the buffer tests need Metal.
"""

import numpy as np
import pytest

from hypyp.sync.kernels import metal_device_problem
from hypyp.sync.kernels import _metal_dispatch

needs_metal = pytest.mark.skipif(
    metal_device_problem() is not None,
    reason=f"Metal not available or no device: {metal_device_problem()}",
)


def _loop_pairs(n_ch):
    """The double loop the dispatchers used before the cache."""
    idx_i, idx_j = [], []
    for i in range(n_ch):
        for j in range(i, n_ch):
            idx_i.append(i)
            idx_j.append(j)
    return np.array(idx_i, dtype=np.uint32), np.array(idx_j, dtype=np.uint32)


@pytest.mark.parametrize("n_ch", [1, 2, 3, 16, 64, 257])
def test_pair_indices_match_the_loop(n_ch):
    """Same pairs, same order and same dtype as the loop they replace."""
    rows, cols = _metal_dispatch.pair_indices(n_ch)
    ref_rows, ref_cols = _loop_pairs(n_ch)
    assert rows.dtype == np.uint32 and cols.dtype == np.uint32
    np.testing.assert_array_equal(rows, ref_rows)
    np.testing.assert_array_equal(cols, ref_cols)


def test_pair_indices_are_cached_and_read_only():
    """One build per channel count, and no caller can change the shared copy."""
    first = _metal_dispatch.pair_indices(8)
    second = _metal_dispatch.pair_indices(8)
    assert first[0] is second[0] and first[1] is second[1]
    with pytest.raises(ValueError):
        first[0][0] = 1


def _buffer_values(buffer, n, dtype):
    return np.frombuffer(
        buffer.contents().as_buffer(n * np.dtype(dtype).itemsize), dtype=dtype
    )


def _awkward_float64(shape, rng):
    """Values that test the float64 -> float32 rounding, specials included."""
    x = rng.standard_normal(shape) * 10.0 ** rng.integers(-40, 40, size=shape)
    flat = x.reshape(-1)
    specials = [
        0.0,
        -0.0,
        np.nan,
        np.inf,
        -np.inf,
        1e-45,
        1e-39,
        3.5e38,
        1e300,  # float32 subnormals and overflow
        1.0 + 2.0**-24,
        1.0 + 3 * 2.0**-24,  # ties to even
    ]
    flat[: len(specials)] = specials
    return x


@needs_metal
@pytest.mark.parametrize("part", ["real", "imag"])
def test_float32_buffer_equals_astype(part):
    """The cast into the shared buffer gives the bits of ``astype(float32)``.

    The source is the strided real or imaginary view of a complex128 array,
    as the dispatchers pass it.
    """
    import Metal

    rng = np.random.default_rng(309)
    shape = (2, 3, 5, 7)
    # Filled part by part: ``a + 1j * b`` would turn an infinite b into a NaN
    # real part.
    z = np.empty(shape, dtype=np.complex128)
    z.real = _awkward_float64(shape, rng)
    z.imag = _awkward_float64(shape, rng)
    source = np.real(z) if part == "real" else np.imag(z)
    target = (6, 5, 7)

    device = Metal.MTLCreateSystemDefaultDevice()
    with np.errstate(over="ignore"):
        expected = source.reshape(target).astype(np.float32)
        buffer = _metal_dispatch.float32_buffer(device, source, target)
    got = _buffer_values(buffer, expected.size, np.float32)
    np.testing.assert_array_equal(
        got.view(np.uint32), expected.reshape(-1).view(np.uint32)
    )


@needs_metal
def test_buffer_from_array_copies_the_array():
    """Index arrays reach Metal unchanged, without a bytes copy on the way."""
    import Metal

    rows, cols = _metal_dispatch.pair_indices(40)
    device = Metal.MTLCreateSystemDefaultDevice()
    for arr in (rows, cols):
        buffer = _metal_dispatch.buffer_from_array(device, arr)
        np.testing.assert_array_equal(_buffer_values(buffer, arr.size, np.uint32), arr)
