#!/usr/bin/env python
"""
Time every backend of every synchrony metric through the public call.

This is the harness behind ``AUTO_PRIORITY`` in ``hypyp/sync/base.py``
(issue #311). For each size of a fixed grid, each metric and each backend
that the machine can run, it times ``hypyp.analyses.compute_sync`` with
``optimization=<backend>``: the call a user makes, conversions and copies to
the GPU included. It writes one CSV row per (size, metric, backend) and a
JSON record of the machine and the software. ``compare_auto_priority.py``
then applies the decision rule to those files.

Protocol
--------
- Every call runs in a worker process. A watchdog in this process samples
  the worker's resident memory every 0.1 s and kills it when it exceeds the
  memory limit (status ``host-memory``), or when one call exceeds the time
  limit (status ``timeout``); a new worker then takes over. A GPU out of
  memory error raised by torch, CuPy or Metal is caught in the worker
  (status ``gpu-memory``).
- The first call of a backend at a size is timed apart (``first_call_ms``):
  at the first size it holds numba's compilation and the CUDA kernel build.
- The number of timed calls is chosen from one warm call so that each
  backend gets about three seconds, between 3 and 30 calls. They run in
  three rounds; in each round every backend runs a burst (one untimed call,
  then its share of timed calls), and the order of the backends rotates
  from one round to the next, so a slow drift of the machine (heat, other
  load) does not favour one.
- Between bursts the worker returns the memory cached by torch and CuPy to
  the GPU, so that what one backend keeps cannot make the next one run out
  of memory. The untimed call at the start of a burst warms the caches
  again, so timed calls see the warm caches a user calling repeatedly sees.
- The median and quartiles of the timed calls are kept.
- Each result is compared with the numpy result at the same size, or with
  numba's when numpy could not run (numba matches numpy to about 1e-15).
- A backend that times out at one size is not run at the larger sizes of
  the same axis (status ``not-run``). A memory failure does not stop the
  larger sizes: whether they fail too is measured, not assumed.
- The backend actually used is checked: if ``optimization=<backend>``
  resolves to another backend (missing package or device), the row says
  ``unavailable`` with the reason, and nothing is timed.

Grid
----
Axis ``channels``: 16, 64, 128, 256 and 512 channels in total (both
participants together) at 20 epochs, 5 frequency bands and 1000 samples.
Axis ``volume``: 128 channels and 5 bands, with 10 × 256, 40 × 512,
100 × 1000 and 200 × 2000 epochs × samples. Inputs are seeded random
analytic signals (amplitude uniform in [0.5, 2], phase uniform), so no
data file is needed.

Usage
-----
::

    python benchmarks/backend_speed.py --label mac-m4max
    python benchmarks/backend_speed.py --label narval-a100 --memory-limit-gb 100
    python benchmarks/backend_speed.py --label smoke --quick --backends numpy numba

Run ``python benchmarks/backend_speed.py --help`` for every option.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import logging
import math
import multiprocessing as mp
import os
import platform
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

LOG = logging.getLogger("backend_speed")

#: Metrics in the order of ``AUTO_PRIORITY``.
METRICS = (
    "plv",
    "ccorr",
    "coh",
    "imcoh",
    "envcorr",
    "powcorr",
    "pli",
    "wpli",
    "accorr",
)

#: Library backends, as accepted by ``optimization``.
BACKENDS = ("numpy", "numba", "torch", "metal", "cuda_kernel")

#: Extra candidates that are not library backends: name -> (metric, base backend).
#: ``ccorr_circmean`` is ``CCorr._compute_torch_cpu_circmean``, removed from
#: HyPyP in #377 and kept here for comparison (circular mean in float64 on
#: the CPU, correlation on torch's device).
VARIANTS = {"torch_circmean": ("ccorr", "torch")}

#: Sizes: (axis, label, n_epochs, n_channels_total, n_freq, n_samples).
GRID = (
    ("channels", "ch16", 20, 16, 5, 1000),
    ("channels", "ch64", 20, 64, 5, 1000),
    ("channels", "ch128", 20, 128, 5, 1000),
    ("channels", "ch256", 20, 256, 5, 1000),
    ("channels", "ch512", 20, 512, 5, 1000),
    ("volume", "vol10x256", 10, 128, 5, 256),
    ("volume", "vol40x512", 40, 128, 5, 512),
    ("volume", "vol100x1000", 100, 128, 5, 1000),
    ("volume", "vol200x2000", 200, 128, 5, 2000),
)

#: A tiny grid for smoke tests (``--quick``).
QUICK_GRID = (
    ("channels", "q-ch8", 2, 8, 2, 128),
    ("channels", "q-ch16", 2, 16, 2, 128),
)

SEED = 311
TARGET_SECONDS = 3.0
MIN_CALLS = 3
MAX_CALLS = 30
ROUNDS = 3
POLL_SECONDS = 0.1

CSV_FIELDS = (
    "label",
    "axis",
    "size",
    "n_epochs",
    "n_channels",
    "n_freq",
    "n_samples",
    "metric",
    "backend",
    "status",
    "resolved_backend",
    "device",
    "n_calls",
    "first_call_ms",
    "median_ms",
    "q1_ms",
    "q3_ms",
    "peak_rss_gb",
    "reference",
    "max_abs_diff",
    "nan_mismatch",
    "detail",
)


# ---------------------------------------------------------------------------
# Worker process
# ---------------------------------------------------------------------------


def make_signal(n_epochs: int, n_channels: int, n_freq: int, n_samples: int, seed: int):
    """
    Seeded random analytic signal in the layout ``compute_sync`` takes.

    Parameters
    ----------
    n_epochs, n_channels, n_freq, n_samples : int
        Size of the case; ``n_channels`` counts both participants and must
        be even.
    seed : int
        Seed of ``numpy.random.default_rng``; the same arguments always give
        the same array.

    Returns
    -------
    np.ndarray
        complex128 array of shape ``(2, n_epochs, n_channels // 2, n_freq,
        n_samples)``.
    """
    rng = np.random.default_rng(seed)
    shape = (2, n_epochs, n_channels // 2, n_freq, n_samples)
    amp = rng.uniform(0.5, 2.0, size=shape)
    phase = rng.uniform(-np.pi, np.pi, size=shape)
    return amp * np.exp(1j * phase)


def _is_gpu_memory_error(exc: BaseException) -> bool:
    """Whether ``exc`` is an out-of-memory error of a GPU library or of Metal."""
    names = {type(e).__name__ for e in (exc, exc.__cause__) if e is not None}
    if names & {"OutOfMemoryError", "MemoryError"}:
        return True
    text = str(exc).lower()
    return "out of memory" in text or "outofmemory" in text


def _variant_call(name: str):
    """Build the callable of a harness-only variant, on the path of compute_sync."""
    import torch

    from hypyp.sync.ccorr import CCorr

    if name != "torch_circmean":
        raise ValueError(f"unknown variant {name!r}")

    class CCorrCircmean(CCorr):
        """CCorr whose torch path is the removed circular-mean variant."""

        def _compute_torch(self, complex_signal, n_samp, transpose_axes):
            # Verbatim body of CCorr._compute_torch_cpu_circmean (HyPyP
            # 6ae251f, hypyp/sync/ccorr.py lines 166-198), removed in #377.
            device = self._device
            float_type = torch.float32 if device == "mps" else torch.float64
            angle = np.angle(complex_signal)
            mu_angle = np.arctan2(
                np.mean(np.sin(angle), axis=3),
                np.mean(np.cos(angle), axis=3),
            ).reshape(
                complex_signal.shape[0],
                complex_signal.shape[1],
                complex_signal.shape[2],
                1,
            )
            centered = np.sin(angle - mu_angle)
            d = torch.from_numpy(centered).to(device=device, dtype=float_type)
            formula = "efit,efjt->efij"
            num = torch.einsum(formula, d, d)
            sum_sq = torch.sum(d**2, dim=3)
            den = torch.sqrt(torch.einsum("efi,efj->efij", sum_sq, sum_sq))
            con = torch.abs(num / den)
            return con.cpu().numpy()

    def call(complex_signal):
        # Same steps as hypyp.analyses.compute_sync, with the metric swapped.
        n_epoch, n_ch, n_freq, n_samp = complex_signal.shape[1:]
        signal = complex_signal.transpose((1, 3, 0, 2, 4)).reshape(
            n_epoch, n_freq, 2 * n_ch, n_samp
        )
        metric = CCorrCircmean(optimization="torch")
        con = metric.compute(signal, n_samp, (0, 1, 3, 2))
        return np.nanmean(con.swapaxes(0, 1), axis=1), metric

    return call


def _resolve(metric: str, backend: str):
    """Resolve ``optimization=backend`` for ``metric`` as compute_sync would.

    Returns the resolved backend, its device and the warnings raised.
    """
    from hypyp.sync import get_metric

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        instance = get_metric(metric, optimization=backend)
    messages = "; ".join(str(w.message) for w in caught)
    return instance._backend, getattr(instance, "_device", "cpu"), messages


def release_gpu_caches() -> None:
    """
    Return the memory cached by torch and CuPy to the GPU.

    torch's caching allocator and CuPy's memory pool keep what a call
    allocated. Without this, the memory torch keeps after a large call could
    make the next backend run out of GPU memory, a failure that belongs to
    the harness and not to that backend. It runs between bursts, outside the
    timed calls.
    """
    if "torch" in sys.modules:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        if torch.backends.mps.is_available():
            torch.mps.synchronize()
            torch.mps.empty_cache()
    if "cupy" in sys.modules:
        import cupy

        cupy.cuda.Device().synchronize()
        cupy.get_default_memory_pool().free_all_blocks()
        cupy.get_default_pinned_memory_pool().free_all_blocks()


def worker_main(conn, seed: int) -> None:
    """
    Serve calls sent by the parent through ``conn`` until told to stop.

    Messages received are tuples: ``("size", n_epochs, n_channels, n_freq,
    n_samples)`` builds the input of a size; ``("resolve", metric,
    backend)`` checks which backend a call would use; ``("call", metric,
    backend, save_path)`` times one call and, when ``save_path`` is given,
    saves its result there; ``("stop",)`` ends the worker.
    """
    from hypyp.analyses import compute_sync

    signal = None
    variant_calls = {}
    while True:
        message = conn.recv()
        kind = message[0]
        try:
            if kind == "stop":
                conn.send(("ok",))
                return
            if kind == "size":
                signal = None  # free the previous input before building the next
                signal = make_signal(*message[1:], seed=seed)
                conn.send(("ok",))
            elif kind == "resolve":
                _, metric, backend = message
                if backend in VARIANTS:
                    base_metric, base_backend = VARIANTS[backend]
                    resolved, device, notes = _resolve(base_metric, base_backend)
                    resolved = backend if resolved == base_backend else resolved
                else:
                    resolved, device, notes = _resolve(metric, backend)
                conn.send(("ok", resolved, device, notes))
            elif kind == "call":
                _, metric, backend, save_path = message
                if backend in VARIANTS:
                    if backend not in variant_calls:
                        variant_calls[backend] = _variant_call(backend)
                    fn = variant_calls[backend]
                    t0 = time.perf_counter()
                    result, _ = fn(signal)
                    elapsed = time.perf_counter() - t0
                else:
                    t0 = time.perf_counter()
                    result = compute_sync(signal, metric, optimization=backend)
                    elapsed = time.perf_counter() - t0
                if save_path:
                    np.save(save_path, np.asarray(result))
                del result
                conn.send(("ok", elapsed))
            elif kind == "release":
                release_gpu_caches()
                conn.send(("ok",))
            else:
                conn.send(("error", f"unknown message {kind!r}"))
        except Exception as exc:  # reported to the parent, which records it
            status = "gpu-memory" if _is_gpu_memory_error(exc) else "error"
            detail = f"{type(exc).__name__}: {exc}".replace("\n", " ")[:400]
            LOG.debug("worker exception\n%s", traceback.format_exc())
            conn.send((status, detail))


# ---------------------------------------------------------------------------
# Parent: worker supervision
# ---------------------------------------------------------------------------


def _rss_bytes(pid: int) -> Optional[int]:
    """Resident memory of process ``pid`` in bytes, or None if unreadable."""
    try:
        import psutil

        return psutil.Process(pid).memory_info().rss
    except ImportError:
        pass
    except Exception:
        return None
    status = Path(f"/proc/{pid}/status")
    if status.exists():
        for line in status.read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) * 1024
        return None
    try:
        out = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True
        ).stdout.strip()
        return int(out) * 1024 if out else None
    except Exception:
        return None


class WorkerLost(Exception):
    """The worker was killed by the watchdog or died; ``status`` says why."""

    def __init__(self, status: str, detail: str, peak_rss: int = 0):
        super().__init__(detail)
        self.status = status
        self.detail = detail
        self.peak_rss = peak_rss


@dataclass
class Worker:
    """A worker process with a memory and time watchdog."""

    seed: int
    memory_limit: int
    timeout: float
    ctx: object = field(default_factory=lambda: mp.get_context("spawn"))
    proc: object = None
    conn: object = None
    size: Optional[tuple] = None

    def start(self) -> None:
        parent, child = self.ctx.Pipe()
        self.proc = self.ctx.Process(target=worker_main, args=(child, self.seed))
        self.proc.start()
        child.close()
        self.conn = parent
        self.size = None
        LOG.info("worker started (pid %d)", self.proc.pid)

    def stop(self) -> None:
        if self.proc is None:
            return
        try:
            if self.proc.is_alive():
                self.conn.send(("stop",))
                self.conn.poll(10)
        except (BrokenPipeError, EOFError, OSError):
            pass
        self.proc.join(10)
        if self.proc.is_alive():
            self.proc.kill()
            self.proc.join()
        self.proc = None

    def _lost(self, oom_before: dict, peak: int) -> "WorkerLost":
        """
        Describe a worker that died on its own.

        The kernel's out-of-memory killer can stop a worker between two samples
        of the watchdog, when the job reaches its cgroup limit faster than the
        resident memory crosses the harness's own limit. A death by SIGKILL with
        a new ``oom_kill`` event in the job's cgroups is therefore recorded as
        ``host-memory``; any other death stays a ``crash``.
        """
        self.proc.join(5)
        code = self.proc.exitcode
        self.proc = None
        oom_after = _cgroup_oom_kills()
        new_kills = any(oom_after.get(k, 0) > v for k, v in oom_before.items())
        if code == -signal.SIGKILL and new_kills:
            return WorkerLost(
                "host-memory",
                "killed by the kernel out-of-memory killer at the job's memory "
                f"limit (last sampled resident memory {peak / 2**30:.1f} GiB)",
                peak,
            )
        return WorkerLost("crash", f"worker died (exit code {code})", peak)

    def _kill(self) -> None:
        self.proc.kill()
        self.proc.join()
        self.proc = None

    def request(self, message: tuple, limit_time: bool = True):
        """
        Send ``message`` and wait for the answer under the watchdog.

        Returns
        -------
        reply : tuple
            The worker's answer.
        peak_rss : int
            Largest resident memory sampled during the request, in bytes.

        Raises
        ------
        WorkerLost
            When the worker exceeded the memory or time limit (it is then
            killed) or died on its own.
        """
        if self.proc is None:
            self.start()
        if message[0] == "call" and self.size is None:
            raise RuntimeError("no size loaded in the worker")
        oom_before = _cgroup_oom_kills()
        self.conn.send(message)
        peak = 0
        t0 = time.monotonic()
        while True:
            if self.conn.poll(POLL_SECONDS):
                try:
                    reply = self.conn.recv()
                except EOFError:
                    raise self._lost(oom_before, peak) from None
                rss = _rss_bytes(self.proc.pid)
                return reply, max(peak, rss or 0)
            if not self.proc.is_alive():
                raise self._lost(oom_before, peak)
            rss = _rss_bytes(self.proc.pid) or 0
            peak = max(peak, rss)
            if rss > self.memory_limit:
                self._kill()
                raise WorkerLost(
                    "host-memory",
                    f"resident memory {rss / 2**30:.1f} GiB over the limit "
                    f"{self.memory_limit / 2**30:.1f} GiB",
                    peak,
                )
            if limit_time and time.monotonic() - t0 > self.timeout:
                self._kill()
                raise WorkerLost(
                    "timeout", f"one call took over {self.timeout:.0f} s", peak
                )

    def load_size(self, size: tuple) -> None:
        if self.proc is not None and self.size == size:
            return
        reply, _ = self.request(("size", *size), limit_time=False)
        if reply[0] != "ok":
            raise RuntimeError(f"could not build the input: {reply[1]}")
        self.size = size


# ---------------------------------------------------------------------------
# Parent: measurement plan
# ---------------------------------------------------------------------------


@dataclass
class Row:
    """One CSV row: a (size, metric, backend) measurement."""

    axis: str
    size: str
    n_epochs: int
    n_channels: int
    n_freq: int
    n_samples: int
    metric: str
    backend: str
    status: str = "ok"
    resolved_backend: str = ""
    device: str = ""
    first_call_ms: float = math.nan
    times_ms: list = field(default_factory=list)
    peak_rss: int = 0
    reference: str = ""
    max_abs_diff: float = math.nan
    nan_mismatch: int = -1
    detail: str = ""

    def as_csv(self, label: str) -> dict:
        if self.times_ms:
            if len(self.times_ms) >= 2:
                q1, med, q3 = statistics.quantiles(
                    self.times_ms, n=4, method="inclusive"
                )
            else:
                q1 = med = q3 = self.times_ms[0]
        else:
            q1 = med = q3 = math.nan

        def fmt(x, digits=4):
            return (
                ""
                if x is None or (isinstance(x, float) and math.isnan(x))
                else f"{x:.{digits}f}"
            )

        return {
            "label": label,
            "axis": self.axis,
            "size": self.size,
            "n_epochs": self.n_epochs,
            "n_channels": self.n_channels,
            "n_freq": self.n_freq,
            "n_samples": self.n_samples,
            "metric": self.metric,
            "backend": self.backend,
            "status": self.status,
            "resolved_backend": self.resolved_backend,
            "device": self.device,
            "n_calls": len(self.times_ms),
            "first_call_ms": fmt(self.first_call_ms),
            "median_ms": fmt(med),
            "q1_ms": fmt(q1),
            "q3_ms": fmt(q3),
            "peak_rss_gb": fmt(self.peak_rss / 2**30, 3) if self.peak_rss else "",
            "reference": self.reference,
            "max_abs_diff": ""
            if math.isnan(self.max_abs_diff)
            else f"{self.max_abs_diff:.3e}",
            "nan_mismatch": "" if self.nan_mismatch < 0 else str(self.nan_mismatch),
            "detail": self.detail,
        }


def candidates_for(metric: str, backends: tuple) -> list:
    """Backends and variants to measure for ``metric``, in a fixed order."""
    names = [b for b in backends if b in BACKENDS]
    names += [v for v, (m, _) in VARIANTS.items() if m == metric and v in backends]
    return names


def compare_results(
    row: Row, path: Path, reference_name: str, reference_path: Path
) -> None:
    """Fill ``row``'s comparison with the reference result saved on disk."""
    if not path.exists() or not reference_path.exists():
        return
    got = np.load(path)
    ref = np.load(reference_path)
    row.reference = reference_name
    if got.shape != ref.shape:
        row.detail = (row.detail + f"; shape {got.shape} != {ref.shape}").lstrip("; ")
        return
    got_nan, ref_nan = np.isnan(got), np.isnan(ref)
    row.nan_mismatch = int(np.count_nonzero(got_nan != ref_nan))
    both = ~(got_nan | ref_nan)
    row.max_abs_diff = (
        float(np.max(np.abs(got[both] - ref[both]))) if both.any() else 0.0
    )


def measure_block(worker: Worker, rows: list, workdir: Path) -> None:
    """
    Time every runnable backend of one (size, metric) block, interleaved.

    ``rows`` are the rows of the block, with status ``ok`` for the backends
    still to measure; the function fills them in place.
    """
    size = (rows[0].n_epochs, rows[0].n_channels, rows[0].n_freq, rows[0].n_samples)
    active = []

    def release() -> None:
        """Empty the GPU caches of the worker, if it is alive."""
        try:
            if worker.proc is not None:
                worker.request(("release",), limit_time=False)
        except WorkerLost:
            pass

    from hypyp.sync import METRICS as METRIC_CLASSES

    for row in rows:
        if row.status != "ok":
            continue
        base_metric, base_backend = VARIANTS.get(row.backend, (row.metric, row.backend))
        if not METRIC_CLASSES[base_metric].supports(base_backend):
            row.status = "not-implemented"
            row.detail = f"{row.metric!r} has no {row.backend!r} implementation"
            continue
        try:
            worker.load_size(size)
            reply, _ = worker.request(
                ("resolve", row.metric, row.backend), limit_time=False
            )
        except WorkerLost as lost:
            row.status, row.detail = lost.status, lost.detail
            row.peak_rss = max(row.peak_rss, lost.peak_rss)
            continue
        if reply[0] != "ok":
            row.status, row.detail = reply[0], reply[1]
            continue
        _, resolved, device, notes = reply
        row.resolved_backend, row.device = resolved, device
        if notes:
            LOG.info(
                "%s %s %s: warning at resolution: %s",
                row.size,
                row.metric,
                row.backend,
                notes,
            )
        if resolved != row.backend:
            row.status = "unavailable"
            row.detail = notes[:400]
            continue
        # First call: cold, saved for the comparison.
        save = workdir / f"{row.metric}-{row.backend}.npy"
        try:
            worker.load_size(size)
            reply, peak = worker.request(("call", row.metric, row.backend, str(save)))
        except WorkerLost as lost:
            row.status, row.detail = lost.status, lost.detail
            row.peak_rss = max(row.peak_rss, lost.peak_rss)
            continue
        row.peak_rss = max(row.peak_rss, peak)
        if reply[0] != "ok":
            row.status, row.detail = reply[0], reply[1]
            continue
        row.first_call_ms = 1e3 * reply[1]
        active.append(row)
        release()

    def call(row, keep: bool) -> bool:
        """One call of ``row``'s backend; False when the backend failed."""
        try:
            worker.load_size(size)
            reply, peak = worker.request(("call", row.metric, row.backend, None))
        except WorkerLost as lost:
            row.status, row.detail = lost.status, lost.detail
            row.peak_rss = max(row.peak_rss, lost.peak_rss)
            return False
        row.peak_rss = max(row.peak_rss, peak)
        if reply[0] != "ok":
            row.status, row.detail = reply[0], reply[1]
            return False
        if keep:
            row.times_ms.append(1e3 * reply[1])
        return True

    # Bursts: in each round every backend runs one untimed call, which warms
    # its caches again after the release, then its share of timed calls. The
    # order of the backends rotates from one round to the next.
    budget = {}
    for row in list(active):
        t0 = len(row.times_ms)
        if not call(row, keep=True):
            active.remove(row)
            release()
            continue
        warm_s = row.times_ms[t0] / 1e3
        row.times_ms.clear()  # this one only sizes the budget
        budget[id(row)] = min(
            MAX_CALLS, max(MIN_CALLS, math.ceil(TARGET_SECONDS / max(warm_s, 1e-6)))
        )
        release()
    for n_round in range(ROUNDS):
        todo = [r for r in active if len(r.times_ms) < budget[id(r)]]
        if not todo:
            break
        shift = n_round % len(todo)
        for row in todo[shift:] + todo[:shift]:
            share = math.ceil(
                (budget[id(row)] - len(row.times_ms)) / (ROUNDS - n_round)
            )
            ok = call(row, keep=False)
            for _ in range(share if ok else 0):
                if not call(row, keep=True):
                    ok = False
                    break
            if not ok:
                active.remove(row)
            release()

    # Compare with numpy, or numba when numpy could not run.
    by_backend = {r.backend: r for r in rows}
    reference = next(
        (
            b
            for b in ("numpy", "numba")
            if b in by_backend and not math.isnan(by_backend[b].first_call_ms)
        ),
        None,
    )
    if reference is not None:
        ref_path = workdir / f"{rows[0].metric}-{reference}.npy"
        for row in rows:
            if row.backend != reference and not math.isnan(row.first_call_ms):
                compare_results(
                    row,
                    workdir / f"{row.metric}-{row.backend}.npy",
                    reference,
                    ref_path,
                )
    for path in workdir.glob(f"{rows[0].metric}-*.npy"):
        path.unlink()


# ---------------------------------------------------------------------------
# Environment record
# ---------------------------------------------------------------------------


def _versions() -> dict:
    """Installed versions of the packages that decide the timings."""
    from importlib import metadata

    names = {
        "hypyp": ("hypyp",),
        "numpy": ("numpy",),
        "scipy": ("scipy",),
        "numba": ("numba",),
        "llvmlite": ("llvmlite",),
        "torch": ("torch",),
        "cupy": ("cupy-cuda13x", "cupy-cuda12x", "cupy-cuda11x", "cupy"),
        "pyobjc-framework-Metal": ("pyobjc-framework-Metal",),
    }
    found = {}
    for key, dists in names.items():
        found[key] = None
        for dist in dists:
            try:
                found[key] = (
                    f"{dist} {metadata.version(dist)}"
                    if key == "cupy"
                    else metadata.version(dist)
                )
                break
            except metadata.PackageNotFoundError:
                continue
    return found


def _cpu_model() -> str:
    if sys.platform == "darwin":
        try:
            return subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
            ).stdout.strip()
        except Exception:
            pass
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or "unknown"


def _total_memory() -> Optional[int]:
    try:
        import psutil

        return psutil.virtual_memory().total
    except ImportError:
        pass
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None


def _cgroup_v2_dirs() -> list[Path]:
    """
    The cgroup v2 directory of this process and all its ancestors.

    A Slurm job sets its memory limit on the job's cgroup, while the process
    runs in a nested step or task cgroup whose own ``memory.max`` is ``max``;
    the limit that applies is the smallest one along the path to the root.
    """
    try:
        lines = Path("/proc/self/cgroup").read_text().splitlines()
    except OSError:
        return []
    rel = next(
        (line.split("::", 1)[1] for line in lines if line.startswith("0::")), None
    )
    if rel is None:
        return []
    root = Path("/sys/fs/cgroup")
    here = root / rel.lstrip("/")
    dirs = []
    while True:
        dirs.append(here)
        if here == root or root not in here.parents:
            break
        here = here.parent
    return dirs


def _cgroup_memory_limit() -> Optional[int]:
    """Memory limit of the cgroup this process runs in (a Slurm job), if any."""
    limits = []
    for d in _cgroup_v2_dirs():
        try:
            text = (d / "memory.max").read_text().strip()
        except OSError:
            continue
        if text.isdigit():
            limits.append(int(text))
    if limits:
        return min(limits)
    # cgroup v1
    p = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    if p.exists():
        text = p.read_text().strip()
        if text.isdigit() and int(text) < 2**60:
            return int(text)
    return None


def _cgroup_oom_kills() -> dict[str, int]:
    """
    Count of processes killed by the kernel's out-of-memory killer, per cgroup.

    Read from ``memory.events`` of this process's cgroup and its ancestors, so
    that a worker killed because the job reached its limit can be told apart
    from a worker that crashed. Empty when cgroup v2 is not available (macOS).
    """
    counts = {}
    for d in _cgroup_v2_dirs():
        try:
            text = (d / "memory.events").read_text()
        except OSError:
            continue
        for line in text.splitlines():
            key, _, value = line.partition(" ")
            if key == "oom_kill" and value.strip().isdigit():
                counts[str(d)] = int(value)
    return counts


def environment_record(args, memory_limit: int) -> dict:
    """Machine and software facts, without host or user names."""
    import hypyp
    from hypyp.sync import base

    record = {
        "label": args.label,
        "date_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hypyp_version": getattr(hypyp, "__version__", None),
        "hypyp_path": None,
        "hypyp_commit": None,
        "python": platform.python_version(),
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "cpu_model": _cpu_model(),
        "cpu_count_logical": os.cpu_count(),
        "memory_total_gb": None,
        "memory_limit_gb": round(memory_limit / 2**30, 2),
        "timeout_s": args.timeout,
        "seed": args.seed,
        "grid": [list(g) for g in (QUICK_GRID if args.quick else GRID)],
        "versions": _versions(),
        "thread_env": {
            k: os.environ.get(k)
            for k in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMBA_NUM_THREADS",
                "NUMBA_THREADING_LAYER",
            )
        },
        "auto_priority": base.AUTO_PRIORITY,
        "capabilities": {
            "torch": base.TORCH_AVAILABLE,
            "mps": base.MPS_AVAILABLE,
            "cuda": base.CUDA_AVAILABLE,
            "numba": base.NUMBA_AVAILABLE,
            "metal_bindings": base.METAL_AVAILABLE,
            "cupy_bindings": base.CUPY_AVAILABLE,
            "metal_device_problem": base._device_problem("metal"),
            "cuda_device_problem": base._device_problem("cuda_kernel"),
        },
        "gpu": None,
        "numba_threading_layer_predicted_lock": None,
    }
    total = _total_memory()
    if total:
        record["memory_total_gb"] = round(total / 2**30, 2)
    root = Path(hypyp.__file__).resolve().parent
    # Path relative to the repository, never the absolute path (it holds a user name).
    try:
        top = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
        ).stdout.strip()
        if commit:
            record["hypyp_commit"] = commit + ("-dirty" if dirty else "")
        if top:
            record["hypyp_path"] = str(root.relative_to(top))
    except Exception:
        pass
    if args.commit:
        record["hypyp_commit"] = args.commit
    if base.NUMBA_AVAILABLE:
        record["numba_threading_layer_predicted_lock"] = base._numba_layer_needs_lock()
        import numba

        record["numba_num_threads"] = numba.config.NUMBA_NUM_THREADS
    if base.CUDA_AVAILABLE:
        import torch

        record["gpu"] = torch.cuda.get_device_name(0)
    elif (
        base.TORCH_AVAILABLE
        and base.MPS_AVAILABLE
        or base._device_problem("metal") is None
    ):
        record["gpu"] = "Apple GPU (Metal)"
        try:
            import Metal

            record["gpu"] = str(Metal.MTLCreateSystemDefaultDevice().name())
        except Exception:
            pass
    elif base._device_problem("cuda_kernel") is None:
        try:
            import cupy

            props = cupy.cuda.runtime.getDeviceProperties(0)
            record["gpu"] = (
                props["name"].decode()
                if isinstance(props["name"], bytes)
                else props["name"]
            )
        except Exception:
            record["gpu"] = "CUDA device"
    return record


def platform_of(record: dict) -> str:
    """Platform key of ``AUTO_PRIORITY`` that 'auto' uses on this machine."""
    caps = record["capabilities"]
    if caps["mps"]:
        return "mps"
    if caps["cuda"]:
        return "cuda"
    if caps["metal_device_problem"] is None:
        return "mps"
    if caps["cuda_device_problem"] is None:
        return "cuda"
    return "cpu"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Time every backend of every synchrony metric (issue #311).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--label",
        required=True,
        help="machine label used in the file names, e.g. mac-m4max",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
        help="folder for <label>.csv and <label>.json",
    )
    parser.add_argument("--metrics", nargs="+", default=list(METRICS), choices=METRICS)
    parser.add_argument(
        "--backends",
        nargs="+",
        default=list(BACKENDS) + list(VARIANTS),
        choices=list(BACKENDS) + list(VARIANTS),
    )
    parser.add_argument(
        "--axes",
        nargs="+",
        default=["channels", "volume"],
        choices=["channels", "volume"],
    )
    parser.add_argument(
        "--sizes", nargs="+", default=None, help="only these size labels"
    )
    parser.add_argument(
        "--quick", action="store_true", help="tiny grid, for a smoke test"
    )
    parser.add_argument(
        "--memory-limit-gb",
        type=float,
        default=None,
        help="kill a call whose worker exceeds this resident memory; default 70%% of "
        "the machine's memory, or 80%% of the job's cgroup limit",
    )
    parser.add_argument(
        "--timeout", type=float, default=60.0, help="seconds allowed for one call"
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--commit",
        default=None,
        help="commit of the measured tree, recorded when it is not a git "
        "checkout (an exported copy on a cluster)",
    )
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args(argv)


def default_memory_limit() -> int:
    cgroup = _cgroup_memory_limit()
    if cgroup:
        return int(0.8 * cgroup)
    total = _total_memory()
    if total:
        return int(0.7 * total)
    return 8 * 2**30


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    memory_limit = (
        int(args.memory_limit_gb * 2**30)
        if args.memory_limit_gb
        else default_memory_limit()
    )
    grid = [
        g
        for g in (QUICK_GRID if args.quick else GRID)
        if g[0] in args.axes and (args.sizes is None or g[1] in args.sizes)
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    record = environment_record(args, memory_limit)
    record["platform"] = platform_of(record)
    record["metrics"] = args.metrics
    record["backends"] = args.backends
    LOG.info(
        "label %s, platform %s, memory limit %.1f GiB, timeout %.0f s, %d sizes",
        args.label,
        record["platform"],
        memory_limit / 2**30,
        args.timeout,
        len(grid),
    )
    json_path = args.out / f"{args.label}.json"
    csv_path = args.out / f"{args.label}.csv"

    worker = Worker(seed=args.seed, memory_limit=memory_limit, timeout=args.timeout)
    timed_out = set()  # (axis, metric, backend) that timed out at a smaller size
    started = time.monotonic()
    workdir = Path(tempfile.mkdtemp(prefix="hypyp-bench-"))
    try:
        with csv_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
            writer.writeheader()
            for axis, label, n_epochs, n_channels, n_freq, n_samples in grid:
                for metric in args.metrics:
                    rows = []
                    for backend in candidates_for(metric, tuple(args.backends)):
                        row = Row(
                            axis,
                            label,
                            n_epochs,
                            n_channels,
                            n_freq,
                            n_samples,
                            metric,
                            backend,
                        )
                        if (axis, metric, backend) in timed_out:
                            row.status = "not-run"
                            row.detail = "timed out at a smaller size of this axis"
                        rows.append(row)
                    t0 = time.monotonic()
                    measure_block(worker, rows, workdir)
                    for row in rows:
                        if row.status == "timeout":
                            timed_out.add((axis, metric, row.backend))
                        writer.writerow(row.as_csv(args.label))
                    handle.flush()
                    summary = ", ".join(
                        f"{r.backend} {statistics.median(r.times_ms):.1f} ms"
                        if r.status == "ok" and r.times_ms
                        else f"{r.backend} {r.status}"
                        for r in rows
                    )
                    LOG.info(
                        "%s %s (%.0f s): %s",
                        label,
                        metric,
                        time.monotonic() - t0,
                        summary,
                    )
    finally:
        worker.stop()
        shutil.rmtree(workdir, ignore_errors=True)
        record["elapsed_s"] = round(time.monotonic() - started, 1)
        json_path.write_text(json.dumps(record, indent=2, default=str) + "\n")
    LOG.info("wrote %s and %s in %.0f s", csv_path, json_path, record["elapsed_s"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
