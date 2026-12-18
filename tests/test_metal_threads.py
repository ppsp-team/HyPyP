"""Calling the Metal kernels from several Python threads.

The first Metal call of a process used to fail in some threads when several
threads made it at once, so each case runs in a fresh child process where the
threads make that first call together. The child checks that every threaded
result equals the serial result exactly.
"""

import subprocess
import sys
import textwrap

import pytest

from hypyp.sync.kernels import metal_device_problem

N_THREADS = 6

CHILD = textwrap.dedent(
    """
    import sys, threading
    import numpy as np
    from hypyp.analyses import compute_sync

    metric, n_threads = sys.argv[1], int(sys.argv[2])
    rng = np.random.default_rng(20261217)
    shape = (2, 6, 8, 2, 256)
    signal = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    outputs, errors = [], []
    barrier = threading.Barrier(n_threads)

    def work():
        barrier.wait()
        try:
            for _ in range(3):
                outputs.append(compute_sync(signal, metric, optimization="metal"))
        except BaseException as err:
            errors.append(f"{type(err).__name__}: {err}")

    threads = [threading.Thread(target=work) for _ in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    reference = compute_sync(signal, metric, optimization="metal")
    mismatched = sum(not np.array_equal(out, reference, equal_nan=True) for out in outputs)
    print(f"outputs={len(outputs)} mismatched={mismatched} errors={sorted(set(errors))}")
    sys.exit(0 if len(outputs) == 3 * n_threads and not mismatched and not errors else 1)
    """
)


@pytest.mark.skipif(
    metal_device_problem() is not None,
    reason=f"Metal not available or no device: {metal_device_problem()}",
)
@pytest.mark.parametrize("metric", ["pli", "wpli", "accorr"])
def test_metal_first_call_from_threads(metric):
    """Six threads make the first Metal call of a fresh process at the same time."""
    proc = subprocess.run(
        [sys.executable, "-c", CHILD, metric, str(N_THREADS)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    detail = (
        f"return code {proc.returncode}\n"
        f"stdout: {proc.stdout[-500:]}\nstderr: {proc.stderr[-1500:]}"
    )
    assert proc.returncode == 0, detail
