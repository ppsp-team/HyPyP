"""
Tests for the Metal dispatch layer: process survival, GPU memory stability
and failure reporting.

The kernels run in a subprocess because the PyObjC ownership bug these tests
guard against (issue #349) is a segfault, which would kill the pytest process
instead of failing one test.
"""

import subprocess
import sys
import textwrap

import numpy as np
import pytest

from hypyp.sync.kernels import metal_device_problem
from hypyp.sync.kernels._metal_dispatch import (
    UINT32_INDEX_LIMIT,
    check_completed,
    check_index_range,
    require_buffer,
)

needs_metal = pytest.mark.skipif(
    metal_device_problem() is not None,
    reason=f"Metal not available or no device: {metal_device_problem()}",
)

# Calls per kernel. Under PyObjC 12 without manual release, every call leaked
# its buffers (about 0.4 MB at the shape below), so 50 calls leave a growth
# two orders of magnitude above the tolerance.
N_CALLS = 50
# Allowed growth of the device's allocated size between call 1 and call
# N_CALLS. The steady-state footprint measured on an M4 Max is constant to
# the byte; the margin absorbs driver-side caching.
MAX_GROWTH_BYTES = 1 << 20

_PROBE = textwrap.dedent(
    """
    import numpy as np
    import Metal
    from hypyp.sync.kernels import metal_accorr, metal_phase

    kernel = {
        "pli": metal_phase.pli_metal,
        "wpli": metal_phase.wpli_metal,
        "accorr": metal_accorr.accorr_metal,
    }[KERNEL]
    rng = np.random.default_rng(0)
    shape = (2, 3, 32, 256)
    x = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    device = Metal.MTLCreateSystemDefaultDevice()

    first = kernel(x)
    start = device.currentAllocatedSize()
    for _ in range(N_CALLS - 1):
        out = kernel(x)
    end = device.currentAllocatedSize()
    assert np.array_equal(out, first), "repeated calls gave different results"
    print(end - start)
    """
)


@needs_metal
@pytest.mark.parametrize("kernel", ["pli", "wpli", "accorr"])
def test_metal_kernel_survives_and_keeps_gpu_memory_flat(kernel):
    """Repeated Metal calls neither crash nor grow GPU memory (issue #349)."""
    code = f"KERNEL = {kernel!r}\nN_CALLS = {N_CALLS}\n" + _PROBE
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300
    )
    assert proc.returncode == 0, (
        f"Metal {kernel} subprocess exited with {proc.returncode} "
        f"(negative = killed by signal)\n{proc.stderr}"
    )
    growth = int(proc.stdout.strip().splitlines()[-1])
    assert growth <= MAX_GROWTH_BYTES, (
        f"GPU allocated size grew by {growth} bytes over {N_CALLS} {kernel} calls"
    )


def test_require_buffer_raises_on_failed_allocation():
    """A None buffer raises MemoryError naming the requested size."""
    with pytest.raises(MemoryError, match="123 bytes"):
        require_buffer(None, 123)


@needs_metal
def test_require_buffer_on_oversize_metal_allocation():
    """An allocation above maxBufferLength raises instead of returning None."""
    import Metal

    device = Metal.MTLCreateSystemDefaultDevice()
    nbytes = device.maxBufferLength() + 4096
    with pytest.raises(MemoryError):
        require_buffer(
            device.newBufferWithLength_options_(
                nbytes, Metal.MTLResourceStorageModeShared
            ),
            nbytes,
        )


@needs_metal
def test_check_completed_raises_on_failed_command_buffer():
    """A command buffer in error status raises instead of yielding zeros."""
    import Metal

    class FailedCommandBuffer:
        def status(self):
            return Metal.MTLCommandBufferStatusError

        def error(self):
            return "simulated GPU timeout"

    with pytest.raises(RuntimeError, match="simulated GPU timeout"):
        check_completed(FailedCommandBuffer())


@needs_metal
def test_check_completed_accepts_completed_command_buffer():
    """A completed command buffer passes silently."""
    import Metal

    class DoneCommandBuffer:
        def status(self):
            return Metal.MTLCommandBufferStatusCompleted

    check_completed(DoneCommandBuffer())


# Shapes (n_ef, n_ch, n_t) at the 32-bit boundary. Each accepted shape puts
# exactly 2**32 elements in its largest buffer, whose last index 2**32 - 1
# still fits in a uint; each refused shape puts at least one more. The first
# refused shape is the size measured to wrap silently (issue #298).
@pytest.mark.parametrize(
    "n_ef, n_ch, n_t",
    [(1024, 2048, 2048), (1024, 2048, 2), (1, 64, 2**26)],
)
def test_check_index_range_accepts_the_last_addressable_size(n_ef, n_ch, n_t):
    """An input whose largest buffer holds exactly 2**32 elements is accepted."""
    assert n_ef * n_ch * max(n_t, n_ch) == UINT32_INDEX_LIMIT
    check_index_range(n_ef, n_ch, n_t)


@pytest.mark.parametrize(
    "n_ef, n_ch, n_t",
    [(1025, 2048, 2), (1, 64, 2**26 + 1), (2**22 + 1, 32, 32)],
)
def test_check_index_range_refuses_past_the_limit(n_ef, n_ch, n_t):
    """An input or output buffer past 2**32 elements is refused."""
    with pytest.raises(ValueError, match="32-bit"):
        check_index_range(n_ef, n_ch, n_t)


@needs_metal
@pytest.mark.parametrize("kernel", ["pli", "wpli", "accorr"])
def test_metal_kernel_refuses_input_that_overflows_its_indices(kernel):
    """
    The kernels refuse, before any allocation, the shape measured to wrap.

    With one time sample the input is only 16.8 MB, but its 2048 x 2048
    output matrices over 1025 slices hold more than 2**32 elements.
    """
    from hypyp.sync.kernels import metal_accorr, metal_phase

    fn = {
        "pli": metal_phase.pli_metal,
        "wpli": metal_phase.wpli_metal,
        "accorr": metal_accorr.accorr_metal,
    }[kernel]
    x = np.ones((1025, 1, 2048, 1), dtype=np.complex64)
    with pytest.raises(ValueError, match="32-bit"):
        fn(x)
