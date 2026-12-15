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

import pytest

from hypyp.sync.base import METAL_AVAILABLE
from hypyp.sync.kernels._metal_dispatch import check_completed, require_buffer

needs_metal = pytest.mark.skipif(not METAL_AVAILABLE, reason="Metal not available")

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
