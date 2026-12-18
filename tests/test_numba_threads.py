"""Calling the numba backend from several Python threads.

numba's default threading layer aborts the whole process when two threads run
parallel code at once, so every case runs in a child process: a crash shows
up as a non-zero return code instead of killing pytest. The child checks that
each threaded result equals the serial result exactly.
"""

import subprocess
import sys
import textwrap

import pytest

from hypyp.sync.base import NUMBA_AVAILABLE

METRICS = [
    "plv",
    "ccorr",
    "accorr",
    "coh",
    "imcoh",
    "envcorr",
    "powcorr",
    "pli",
    "wpli",
]
N_THREADS = 6

CHILD = textwrap.dedent(
    """
    import sys, threading
    import numpy as np
    from hypyp.analyses import compute_sync

    metrics = sys.argv[1].split(",")
    warm = sys.argv[2] == "warm"
    n_threads = int(sys.argv[3])
    rng = np.random.default_rng(20261217)
    shape = (2, 6, 8, 2, 256)
    signal = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    reference = {}
    if warm:
        for m in metrics:
            reference[m] = compute_sync(signal, m, optimization="numba")
    outputs, errors = [], []
    barrier = threading.Barrier(n_threads)

    def work(k):
        barrier.wait()
        metric = metrics[k % len(metrics)]
        try:
            for _ in range(3):
                outputs.append((metric, compute_sync(signal, metric, optimization="numba")))
        except BaseException as err:
            errors.append(repr(err))

    threads = [threading.Thread(target=work, args=(k,)) for k in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for m in metrics:
        reference.setdefault(m, compute_sync(signal, m, optimization="numba"))
    mismatched = [m for m, out in outputs if not np.array_equal(out, reference[m], equal_nan=True)]
    print(f"outputs={len(outputs)} mismatched={mismatched} errors={errors}")
    sys.exit(0 if len(outputs) == 3 * n_threads and not mismatched and not errors else 1)
    """
)


def _run_threads(metrics, warm):
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            CHILD,
            ",".join(metrics),
            "warm" if warm else "cold",
            str(N_THREADS),
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )
    detail = f"return code {proc.returncode}\nstdout: {proc.stdout[-500:]}\nstderr: {proc.stderr[-1500:]}"
    assert proc.returncode == 0, detail


@pytest.mark.skipif(not NUMBA_AVAILABLE, reason="Numba not available")
@pytest.mark.parametrize("metric", METRICS)
def test_numba_same_metric_from_threads(metric):
    """Six threads compute the same metric at once, after a serial warm-up call."""
    _run_threads([metric], warm=True)


@pytest.mark.skipif(not NUMBA_AVAILABLE, reason="Numba not available")
def test_numba_mixed_metrics_from_threads():
    """Six threads compute different metrics at once: the lock must be shared by every kernel."""
    _run_threads(["plv", "accorr", "pli", "wpli", "coh", "envcorr"], warm=True)


@pytest.mark.skipif(not NUMBA_AVAILABLE, reason="Numba not available")
def test_numba_first_call_from_threads():
    """The first numba call of the process happens in six threads at once."""
    _run_threads(["wpli"], warm=False)


# ---------------------------------------------------------------------------
# When the lock is taken: only on numba's workqueue layer
# ---------------------------------------------------------------------------


def _fake_numba(monkeypatch, *, launched=None, requested="default", importable=()):
    """Stand in for numba's layer state: launched layer, requested layer, loadable pools."""
    import importlib
    import types

    import hypyp.sync.base as base

    def threading_layer():
        if launched is None:
            raise ValueError("Threading layer is not initialized.")
        return launched

    fake = types.SimpleNamespace(
        threading_layer=threading_layer,
        config=types.SimpleNamespace(
            THREADING_LAYER=requested,
            THREADING_LAYER_PRIORITY=["tbb", "omp", "workqueue"],
        ),
    )
    monkeypatch.setitem(sys.modules, "numba", fake)
    real_import = importlib.import_module

    def import_module(name, *args, **kwargs):
        if name.startswith("numba.np.ufunc."):
            if name.rsplit(".", 1)[1].removesuffix("pool") in importable:
                return types.ModuleType(name)
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", import_module)
    return base._numba_layer_needs_lock


@pytest.mark.parametrize(
    "state, needed",
    [
        ({"launched": "workqueue"}, True),
        ({"launched": "omp"}, False),
        ({"launched": "tbb"}, False),
        ({"importable": ()}, True),  # macOS pip install: no tbb, no libomp
        ({"importable": ("omp",)}, False),  # Linux x86_64 wheels
        ({"importable": ("tbb", "omp")}, False),
        ({"requested": "workqueue", "importable": ("omp",)}, True),
        ({"requested": "omp", "importable": ("omp",)}, False),
        ({"requested": "omp", "importable": ()}, True),  # numba would fail; lock anyway
        ({"requested": "threadsafe", "importable": ("omp",)}, False),
        ({"requested": "forksafe", "importable": ("omp",)}, True),
        ({"requested": "safe", "importable": ("tbb",)}, False),
    ],
)
def test_lock_needed_only_on_workqueue(monkeypatch, state, needed):
    """The lock is taken on the workqueue layer, and only there."""
    assert _fake_numba(monkeypatch, **state)() is needed


def test_lock_object_skips_the_lock_when_not_needed():
    """With a thread-safe layer, entering the lock does not acquire it."""
    from hypyp.sync.base import _NumbaKernelLock

    lock = _NumbaKernelLock()
    lock._needed = False
    with lock:
        assert not lock._lock.locked()
    lock._needed = True
    with lock:
        assert lock._lock.locked()
    assert not lock._lock.locked()


def test_lock_decision_defaults_to_locking_on_error(monkeypatch):
    """If numba's state cannot be read, the lock is taken."""
    import hypyp.sync.base as base

    def broken():
        raise RuntimeError("unexpected numba")

    monkeypatch.setattr(base, "_numba_layer_needs_lock", broken)
    assert base._NumbaKernelLock().needed is True
