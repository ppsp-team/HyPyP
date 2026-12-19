# Backend speed benchmarks

This folder holds the harness behind `AUTO_PRIORITY`, the table in
`hypyp/sync/base.py` that tells `optimization='auto'` which backend to use for
each synchrony metric on each kind of GPU (issue #311). The table was first
compiled in April 2026 from runs whose scripts and results were never added to
the repository. The harness makes the measurement repeatable, and the files in
`results/` are what a change of the table must cite.

## What is measured

`backend_speed.py` times `hypyp.analyses.compute_sync` with
`optimization=<backend>` for the nine metrics and for every backend the machine
can run: numpy, numba, torch, Metal and the CUDA kernels. The whole public call
is timed, conversions and copies to the GPU included, because that is the time a
user waits for and the quantity `'auto'` should minimise. One extra candidate is
measured for CCorr: the circular-mean variant of the torch path that HyPyP
carried, unused, until #377 (`torch_circmean`).

The grid has two axes and nine sizes. The channel counts are those of the two
participants together, as `compute_sync` stacks them.

| axis | sizes | fixed |
|---|---|---|
| `channels` | 16, 64, 128, 256 and 512 channels | 20 epochs, 5 bands, 1000 samples |
| `volume` | 10 × 256, 40 × 512, 100 × 1000 and 200 × 2000 epochs × samples | 128 channels, 5 bands |

The inputs are seeded random analytic signals, so no data file is needed and
every machine times the same arrays.

Each call runs in a worker process. The harness kills the worker when its
resident memory exceeds a limit (by default 70 % of the machine's memory, or 80 %
of the Slurm job's memory) and records `host-memory`. When an allocation grows
faster than the watchdog samples and the kernel's out-of-memory killer stops the
worker first, the new `oom_kill` event in the job's cgroup identifies it and the
row is still `host-memory`; a worker that dies any other way is a `crash`. A GPU
out-of-memory error is recorded as `gpu-memory`. A call longer than 60 s is stopped and recorded as
`timeout`, and that backend is not run at the larger sizes of the same axis
(`not-run`). A backend that resolves to another one on the machine (a missing
package or device) is recorded as `unavailable`, and a metric without an
implementation for a backend as `not-implemented`.

The first call of each backend at each size is timed apart, because at the
first size it contains numba's compilation and the CUDA kernel build. The timed
calls, between 3 and 30 per backend so that each backend gets about three
seconds, run in three rounds of bursts whose order rotates from round to round.
Between bursts the worker hands the memory cached by torch and CuPy back to the
GPU, so that one backend cannot make the next one run out of memory, and each
burst starts with an untimed call that warms the caches again. Each result is
compared with numpy's at the same size, or with numba's where numpy could not
run.

## Running it

```bash
uv sync --extra numba --extra torch --extra metal   # on a Mac; --extra cupy on NVIDIA
uv run python benchmarks/backend_speed.py --label mac-m4max
uv run python benchmarks/compare_auto_priority.py benchmarks/results/mac-m4max.csv
```

`--help` lists the options: a subset of metrics, backends, axes or sizes, the
memory limit, the time limit, and `--quick` for a smoke test on a tiny grid. The
two files written are `results/<label>.csv`, one row per size, metric and
backend, and `results/<label>.json`, the machine (CPU and GPU models, memory)
and software (package versions, numba threads, the `AUTO_PRIORITY` of the
measured commit) without host or user names.

## The decision rule

`compare_auto_priority.py` applies a rule fixed before the first full
measurement. A backend goes ahead of the current choice of `'auto'` for a metric
on a platform only if its median time is at least 1.2 times lower on a strict
majority of the sizes where either of the two ran, and if it ran out of memory
at no size where the current choice succeeded. On a machine with a GPU, `'auto'`
only chooses among GPU backends, so a CPU backend that meets the rule there is a
question about the design of `'auto'`, not an edit of the table. The script only
reports; it never edits the table.
