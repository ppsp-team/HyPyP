# Changelog

## [Unreleased]

### Fixed
- `hypyp.sync`: with PyObjC 13, the first Metal computation crashed Python with a segmentation fault, because PyObjC 13 releases the buffers it creates and HyPyP released them a second time by hand. The manual releases are removed and the `metal` extra now requires `pyobjc-framework-Metal>=13`; GPU memory stays flat over repeated calls. A buffer the device cannot allocate now raises `MemoryError`, and a Metal computation that does not complete raises `RuntimeError`, instead of returning an all-zero matrix as if it were a result (#349)
- `hypyp.sync`: the Metal kernels index their buffers with 32-bit integers. Past 2**32 elements in an input or output buffer the index wrapped around, the last epochs overwrote the first ones and no error was raised. Such inputs are now refused with a `ValueError` that names the limit, before any data is copied (#298)
- `hypyp.sync`: when the first Metal computation of a process was started from several Python threads at once, some threads failed with `KeyError: 'MTLCreateSystemDefaultDevice'`, because PyObjC looks up the Metal names lazily and that first lookup is not thread-safe. The names are now looked up when `hypyp.sync.kernels` is imported. Results are unchanged
- `hypyp.sync`: the CUDA kernels (`optimization='cuda_kernel'`) index their buffers with 32-bit signed integers. An input of more than 2**31 elements per buffer, about 17 GB in float64, made the kernel fail with an illegal-address error after the data had been copied to the GPU, and left the CUDA context of the process unusable. Such an input now raises a `ValueError` that names the limit, before anything is copied. Smaller inputs are unchanged (#298)
- `hypyp.sync`: calling the numba backend from several Python threads at once, for example with a thread pool or `joblib` with the threading backend, aborted the whole process with "Concurrent access has been detected" from numba's default threading layer; the abort could not be caught. This happens on numba's `workqueue` threading layer, the one numba falls back to when neither `tbb` nor `omp` can be loaded, as with a plain pip install on macOS. On that layer only, the numba kernels of the nine metrics now run under one shared lock, so concurrent calls wait for each other; on the `omp` and `tbb` layers, for example with the Linux x86_64 wheels, calls still run concurrently. Results are unchanged. Parallel numba code outside HyPyP, run at the same moment in another thread, is not covered
- `hypyp.sync`: the fallback warnings of `optimization='auto'` name the CPU backend selected, and give the reason each GPU backend could not be used
- `hypyp.sync`: `optimization='metal'` and `optimization='cuda_kernel'` were accepted whenever the Metal bindings or CuPy imported, even on a machine with no device to run them: on a cluster login or CPU node with CuPy, every computation then failed with `CUDARuntimeError`, and with Metal but no device, with `AttributeError`; on a GPU node where CuPy cannot find the CUDA headers, as on the Alliance clusters without `CUDA_PATH`, the first computation failed with "Failed to find CUDA headers", with `'auto'` too. A device probe now checks, once per process and at the first backend selection that needs it rather than at import, that a Metal device exists, or that CuPy sees a GPU on which a small kernel compiles and runs. When it fails, an explicit request warns with the reason and computes with numpy, as when the bindings are not installed, `'auto'` moves to the next backend of its list or to the CPU and says why in a warning (on such a cluster with torch, PLI, wPLI and ACCorr, whose first choice is the CUDA kernels, compute with torch on the GPU and the warning suggests setting `CUDA_PATH`; the six other metrics use torch first anyway, see Changed), and a list of backends skips it. The tests of the custom kernels skip on such machines instead of failing (#304)
- `pair_connectivity` accepts `optimization` and passes it to `compute_sync`, so its connectivity step can run on an accelerated backend. The default leaves the result unchanged (#306)
- `compute_sync`: the docstring said that `optimization` applied to `'accorr'` only and that `'auto'` preferred torch, then numba, then numpy; it now describes every backend. The docstrings of `compute_sync` and `pair_connectivity` also say how `'auto'` detects the GPU, what `'torch'` does without a GPU or without torch, that the other metrics compute with numpy when `'metal'` is requested, and that `optimization` accepts a list. The `ACCorr` docstring listed four of the backends and now lists them all, and the README lists the `metal` and `cupy` extras (#293)
- `hypyp.sync`: imaginary coherence (`'imaginary_coh'`, `'imcoh'`) was documented with the signed formula `Im(⟨S₁₂⟩) / √(⟨|S₁|²⟩·⟨|S₂|²⟩)` in the `compute_sync` docstring, the `ImCoh` class docstring and `hypyp/sync/README.md`, while every backend returns its absolute value, in [0, 1]. The documentation now gives the absolute value. Computed values are unchanged (#302)
- `scripts/run_notebooks.sh` found the repository through an absolute path on one developer's machine, so it ran nowhere else; it now finds it from its own location. The usage note of `tests/run-test-watch.sh` named poetry, which the project no longer uses (#311)
- `hypyp.sync`: the documentation of the `AUTO_PRIORITY` table now says that the April 2026 benchmark runs it is compiled from are not in the repository, and no longer refers contributors to a `tests/benchmarks` folder that does not exist (#311)

### Added
- `compute_sync`, `pair_connectivity` and `hypyp.sync.get_metric` accept `metric_params`, a dict of parameters passed to the metric's class, such as `metric_params={'signed': True}`. A parameter the metric does not take raises a `TypeError` that names the parameters it takes. The default passes none, so every existing call is unchanged
- `hypyp.sync.ImCoh` accepts `signed` (default `False`). With `signed=True`, or `metric_params={'signed': True}` through `compute_sync`, imaginary coherence keeps the sign of the imaginary part of coherency, in [-1, 1]: the value at `[i, j]` is positive when the phase of channel i is ahead of channel j by less than half a cycle, and the matrix is antisymmetric. Nolte et al. (2004) read this sign as the direction of the interaction. Implemented in the numpy, numba, torch and CUDA backends; there is no Metal kernel for ImCoh. The default is unchanged (#302)
- `benchmarks/backend_speed.py` times the public call of `compute_sync` for every metric and backend on a grid of nine sizes, from 16 to 512 channels and from 10 epochs of 256 samples to 200 epochs of 2000, and checks every result against numpy. Each call runs in a worker process watched for memory and time, so a backend that exhausts host or GPU memory or takes over 60 s is recorded as such instead of stopping the run. `benchmarks/compare_auto_priority.py` applies a rule fixed before measuring to its results: a backend goes ahead of the current first choice of `AUTO_PRIORITY` only if its median is at least 1.2 times lower on a majority of sizes and it fails on memory at no size where the current choice succeeds. The results of a Mac M4 Max, an NVIDIA A100 node and a CPU-only node are in `benchmarks/results/`; they support the current order on the Mac and on the CPU, and meet the rule for torch ahead of the CUDA kernels for six metrics on the A100, which the CUDA order of `AUTO_PRIORITY` now follows (see Changed) (#311)

### Changed
- `hypyp.sync`, `optimization='auto'` on an NVIDIA GPU: PLV, CCorr, Coh, ImCoh, EnvCorr and PowCorr are now computed with torch, then the CUDA kernels, instead of the CUDA kernels, then torch. On an A100, torch was faster at every size of the benchmark in `benchmarks/results/narval-a100.md`, from 16 to 512 channels and from 10 epochs of 256 samples to 200 epochs of 2000: PLV 2.8 to 5.5 times, CCorr 3.3 to 4.6, Coh and ImCoh 1.8 to 2.2, EnvCorr 2.0 to 3.4, PowCorr 2.0 to 2.7. It ran out of GPU memory at no size; the earlier note that torch runs out of memory at 512 channels holds for wPLI only. Both backends compute in float64 and agree with numpy within 1.5e-15, so results move by rounding only. PLI, wPLI and ACCorr keep the CUDA kernels first, and the Mac order is unchanged. Pass `optimization=['cuda_kernel', 'torch']` to keep the earlier order
- `hypyp.sync`, `optimization='auto'` without torch: **computed values change on a Mac.** `'auto'` detected the GPU only through torch, so without torch it stayed on the CPU even when the Metal or CUDA kernels were installed and working. It now also detects the GPU through these kernels (see Fixed, #304) and selects them as its `AUTO_PRIORITY` table says, as it already did with torch. On a Mac without torch, PLI, wPLI and ACCorr are therefore computed with the Metal kernels in float32 instead of numba in float64, which moves them by up to about 4e-3 (PLI, 128 channels and 40 frequencies); the other metrics, whose Mac GPU backend is torch, stay on the CPU and the warning says that torch is missing. On an NVIDIA machine without torch, every metric is computed with the CUDA kernels, which agree with numpy to within rounding. Pass `optimization='numba'` to keep the earlier backend. On the platform found, torch is used only when it sees that GPU, so `'auto'` never runs torch on the CPU (#304)
- `hypyp.sync`: `optimization` accepts a list of backend names, such as `optimization=['metal', 'cuda_kernel', 'numba']`. The backends are tried in the order of the list, CPU backends included, and the first one that can run is used: the metric must implement it and the machine must have what it needs, torch counting only when it sees a GPU. Backends that cannot run are skipped without a warning, so the same list serves every machine. When no backend of the list can run, the computation uses numpy and a warning gives the reason for each backend. An empty list, a name that is not a backend (a typo, a capital letter, `'auto'`) or an item that is not a string raises an error. `optimization='numpy'` is accepted as a name for the default
- `hypyp.sync`: the CUDA kernels (`optimization='cuda_kernel'`) no longer call `free_all_blocks()` on CuPy's default memory pool at the end of every call. The call ran while the buffers of the call were still alive, so it released none of them and did not do what its comment promised, and it emptied the cached blocks of any other CuPy code in the process. Measured on an H100 and an A100, the time of a call and the device memory the pool keeps between calls (one call's buffers) are the same with and without it. To give the memory back to the driver, call `cupy.get_default_memory_pool().free_all_blocks()` once the results are no longer needed. Computed values are unchanged (#309)
- `hypyp.sync`: the channel-pair indices of the CUDA kernels are built once per channel count with `numpy.triu_indices` instead of a Python double loop on every call, which cost 1.2 ms per call at 256 channels. The pairs and their order are unchanged (#309)
- `hypyp.sync`: the Metal kernels (`optimization='metal'`) build their channel-pair indices once per channel count instead of with a Python double loop on every call, and cast their inputs to float32 straight into the shared Metal buffers instead of going through a float32 copy and a `bytes` copy. On an M4 Max, PLI and wPLI calls are about 3 times faster at 256 channels and 12 times faster at 512 channels, ACCorr 2 and 4.5 times; at 16 channels the difference is a few microseconds, within the noise. With 256 MiB float32 inputs, PLI and wPLI calls are 2 to 13 % faster and the host memory they allocate drops from about 768 MiB to 16 MiB, and ACCorr's from 2.3 GiB to 1.5 GiB. Computed values are unchanged, bit for bit (#309)
- `hypyp.sync`: Metal ACCorr (`accorr` with `optimization='metal'`) prepares its inputs (the normalised signal and its phase angle) block by block, written straight into the shared Metal buffers, and with a pool of threads when the input holds more than one block, instead of in one pass over the whole input in a single thread. This preparation was about 95 % of the time of a large call. On an M4 Max, a call with 256 MiB float32 inputs goes from about 1.63 s to 0.30 s and the host memory it allocates from 1.5 GiB to 193 MiB; one with 16 MiB inputs from 100 ms to 16 ms. Calls small enough to fit in one block run as before, without threads. Computed values are unchanged, bit for bit.

- `hypyp.sync`: coherence (`'coh'`) was documented as the magnitude-squared coherence, `|⟨S₁₂⟩|² / (⟨|S₁|²⟩·⟨|S₂|²⟩)`, in the `compute_sync` docstring, the `Coh` class and module docstrings, `hypyp/sync/README.md` and the CUDA kernel module, while every backend computes its square root, the magnitude of coherency `|⟨S₁₂⟩| / √(⟨|S₁|²⟩·⟨|S₂|²⟩)`, which is coherence as defined by Nolte et al. (2004) and the `'coh'` of mne-connectivity. The documentation now gives the formula the code computes and says that it is not the magnitude-squared coherence. Computed values are unchanged (#301)
- `compute_freq_bands` and `pair_connectivity` with frequency bands: **computed values change.** With the default padding of `mne.filter.filter_data`, the band-passed signal is zero at the first and the last sample of every epoch, so the analytic signal is purely imaginary there and the phase difference between any two channels is 0 or pi at these two samples. A new option `trim_edges`, true by default, removes these two samples after the Hilbert transform: the output has `n_times - 2` samples, every other sample is unchanged, and the connectivity values computed from it change, except wPLI, which the two samples did not affect (differences below 1e-15). For the other metrics they shifted the average over epochs in one direction, by an amount that depends on the data and on the number of epochs: up to 0.013 (envelope correlation) and 0.0076 (ACCorr) on simulated alpha-band dyads with 1-second epochs, and 0.061 (envelope correlation) on a simulated set of four 2-second epochs. CCorr can shift much more, by up to 0.57 on that set, because its circular mean is set by a few samples when the phase turns through close to a whole number of cycles in the epoch. Pass `trim_edges=False` to reproduce the values of 0.6.2. The option has no effect with `filter_signal=False` or when `pair_connectivity` is given a list of frequencies

### Removed
- `hypyp.sync`: the private method `CCorr._compute_torch_cpu_circmean`, which nothing called, is removed. No computed value changes (#311)
- `hypyp.sync`: the `priority` argument of `get_metric`, `compute_sync` and the metric classes is removed, and passing it raises a `TypeError`. It was read only with `optimization='auto'` and dropped silently otherwise, a string was read one character at a time, an unknown name was skipped without notice, and `'numba'` or `'numpy'` in the list were never selected in their place, so `['numba', 'metal']` selected Metal (#305). A list given as `optimization` replaces it: write `optimization=['metal', 'torch']` instead of `optimization='auto', priority=['metal', 'torch']`. A list of GPU backends selects the same backend as before, except that when none of them can run the computation uses numpy instead of numba; add `'numba'` at the end of the list to keep numba

## [0.6.2] - 2026-10-04

### Fixed
- `hypyp.sync`: asking for the Metal backend on a metric that has no Metal kernel (PLV, CCorr, Coh, ImCoh, EnvCorr, PowCorr) used to run in NumPy silently, while the metric object reported `metal`. The computation still runs in NumPy, so no computed value changes, but it now warns and the metric object reports `numpy`. This holds for `optimization='metal'` and for a `priority` list that reaches Metal on a machine where Metal is available: the backends that follow in the list are not tried, which is left to 0.7.0. Only PLI, wPLI and ACCorr have a Metal kernel; the default selection of `optimization='auto'` is unchanged for the nine built-in metrics (#299)
- `hypyp.sync`: when a backend of a `priority` list can neither run on the machine nor be computed by the metric, and no other GPU backend of the list can be used, the warning now says so (for example "'plv' has no Metal implementation") instead of "No GPU backend available"
- `hypyp.sync`: a metric whose `_backend` was set to a backend it does not implement used to compute in NumPy without notice. It still computes in NumPy, now with a warning. A `_backend` that is not the name of a backend raises a `ValueError` naming the metric and the backends it implements (#306)
- Tests: the six Metal tests that compared NumPy with NumPy are replaced by tests of the fallback itself (warning, backend and result), the dispatch of every metric to every backend it implements is checked without a GPU, and the four tests that run a Metal kernel now assert that the Metal method was called (#300)
- `import hypyp.analyses` failed when the import of torch, numba, cupy or the Metal bindings raised anything other than `ImportError`, for example the `OSError` of a missing shared library. The backend is now reported as unavailable, with a warning that gives the original error. An installed package that fails with an `ImportError` used to be skipped silently and now gets the same warning; a package that is not installed is still skipped silently. A package that imports but is broken further down is not covered
- `hypyp.sync.get_metric` rejected the names `envelope_corr`, `pow_corr` and `imaginary_coh`, which `compute_sync` accepts and the documentation uses. It now accepts them; the mapping is `hypyp.sync.METRIC_ALIASES`, and a metric registered in `METRICS` under one of these names takes precedence
- `hypyp.sync`: the warnings for a missing numba or torch suggested a `poetry install` command that no longer exists; they now give `pip install "hypyp[numba]"` and `pip install "hypyp[torch]"`
- `hypyp.fnirs.Recording.load_raw` raised a `TypeError` for a `Raw` object without `subject_info`, as built in memory with `mne.io.RawArray`, and a `KeyError` when `subject_info` had no `his_id`. Both now get the random label that was intended
- `hypyp.fnirs.Study.compute_wtcs_shuffle` raised a `TypeError` when given `with_intra=False`, so the keyword arguments of `compute_wtcs` could not be reused. That redundant argument is now accepted; `with_intra=True` is still refused
- `XDFImport(select_matches=[...])`: an integer that is not the id of a stream raised a bare `KeyError`; it now raises the same `ValueError` as an unknown stream name. A numpy integer is recognised as a stream id
- `compute_sync` and `pair_connectivity` reported every `ValueError` as `Metric type "..." not supported`, so an unknown `optimization` was announced as an unsupported metric. Only an unknown metric name gets that message now; any other error keeps its own (#306)
- `pair_connectivity` crashed with an `IndexError` when the frequencies were given as a list and the data had a single epoch, a single channel per participant or a single frequency. Results for data without such a dimension are unchanged
- `utils.normalizing` raised an `UnboundLocalError` for a `type` name other than `'Zscore'` or `'Logratio'`; it now raises a `ValueError` naming the two valid types
- `utils.generate_virtual_epoch` failed inside the solver for an odd number of channels; it now raises a `ValueError` saying that the number must be even, and its docstring example uses four oscillators
- `utils.epochs_from_tasks` failed with `min() iterable argument is empty` when the onset event of a task was absent from the recording; the `ValueError` now names the task and the event
- `utils.create_epochs` warns when the two participants give different numbers of epochs, or, when both are given as lists, different numbers of recordings. It still returns what it returned before
- `stats.statscluster` raised an `UnboundLocalError` for an unknown `test`; it now raises a `ValueError` listing the valid names

### Added
- `stats.metaconn_matrix` has a `plot` argument. It defaults to `True`, the earlier behaviour; `plot=False` computes the matrices without drawing
- `BaseMetric.supports(backend)` tells whether a metric implements a backend, for example `PLI.supports('metal')`

### Changed
- `hypyp.sync`: backend dispatch now lives in `BaseMetric.compute`, and each built-in metric implements `_compute_numpy` plus the optional `_compute_numba`, `_compute_torch`, `_compute_metal` and `_compute_cuda`. This is the recommended way to write a new metric: set `_dispatch_via_table = True` in the class. A subclass written the earlier way, which overrides `compute` and does its own dispatch, is still granted the backend it requests and is not subject to the capability check, whether it derives from `BaseMetric` or from a built-in metric. A subclass of a built-in metric that overrides `compute` and delegates to `super().compute()` keeps the earlier results: a backend without a `_compute_*` method computes in NumPy, now with a warning, and the CPU fallback of `optimization='auto'` still selects numba for it when numba is installed. A `_compute_*` method that a subclass adds for a backend its parent does not implement was never called before and is still not, unless the subclass sets `_dispatch_via_table = True` itself; a method of the parent that the subclass overrides is used, as before
- The whole code base is formatted with `ruff format` (line length 88). The change is purely cosmetic: the syntax tree of every file is unchanged, apart from whitespace inside docstrings, and the Python examples of `hypyp/sync/README.md` are formatted too. The vendored `hypyp/ext` and the tutorial notebooks are left untouched. The formatting commit is listed in `.git-blame-ignore-revs`, so `git blame` skips it (run `git config blame.ignoreRevsFile .git-blame-ignore-revs` once in your clone; GitHub applies it automatically)
- The CI now checks formatting (`ruff format --check`) and a small set of lint rules that only catch certain bugs: syntax errors, invalid comparisons and undefined names. Ruff comes from the new `lint` dependency group, which the `dev` group includes
- `black` is removed from the `dev` dependency group, since `ruff format` replaces it

## [0.6.1] - 2026-10-03

### Fixed
- Metal backend: a single command queue is now cached per device instead of one being created on every call. Long loops (for example surrogate tests) used to exhaust the device's command queues and crash with `'NoneType' object has no attribute 'commandBuffer'` after about 7,800 calls (#279)

### Security
- Upgraded the 20 packages of the lock file that had known vulnerabilities: anyio, bleach, click, idna, jupyter-server, jupyterlab, mistune, mkdocs-material, nbconvert, notebook, pillow, pip, pygments, pymdown-extensions, python-multipart, setuptools, soupsieve, starlette, tornado and urllib3. None of the numerical dependencies (numpy, scipy, mne, numba, torch) changes version
- torch stays at 2.10.0 in the lock file for now. Its two open advisories concern `torch.jit.script` (CVE-2025-3000) and the loading of `.pt2` files (CVE-2026-4538), neither of which HyPyP uses

### Changed
- `mistune`, `pillow` and `urllib3` are no longer direct dependencies. HyPyP never imported them; they were listed only to force minimum versions of indirect dependencies. `pillow` and `urllib3` are still installed through `scikit-image`, `matplotlib` and `requests`, but HyPyP no longer imposes a minimum version on them: a fresh install receives the current releases, while an existing environment keeps whatever versions it already has, so keeping them up to date is now the user's responsibility. The lock file pins patched versions for development with `uv` only
- New `docs` dependency group holding only the documentation tools. `docs/requirements.txt` is now exported from it (36 packages instead of the whole development environment) and no longer installs `hypyp` itself from PyPI, which the documentation build does not need. The `dev` group includes the new group
- Read the Docs now builds with Python 3.12 instead of 3.10, which the project no longer supports

### Documentation
- Richer docstrings for the nine `hypyp.sync` metrics and for the CUDA and Metal kernels, with intent and literature references (#278)

## [0.6.0] - 2026-04-21

### Added
- **New `hypyp.sync` module**: Modular architecture for connectivity metrics
  - Extracted 9 connectivity metrics into separate classes: `PLV`, `CCorr`, `ACCorr`, `Coh`, `ImCoh`, `PLI`, `WPLI`, `EnvCorr`, `PowCorr`
  - `BaseMetric` abstract class for uniform interface across all metrics
  - `get_metric(mode, optimization)` function for easy metric instantiation
  - Helper functions: `multiply_conjugate`, `multiply_conjugate_time`, `multiply_product`
- **GPU and numba backends for all 9 sync metrics**:
  - numba JIT with `prange`: PLV, CCorr, Coh, ImCoh, PLI, wPLI, EnvCorr, PowCorr
  - PyTorch (MPS/CUDA/CPU) via batched einsum: all 9 metrics
  - Metal compute shaders (Apple Silicon): PLI, wPLI, ACCorr
  - CUDA raw kernels via CuPy (NVIDIA GPUs): all 9 metrics
- Benchmark-driven `AUTO_PRIORITY` table for `optimization='auto'`, compiled from
  Mac M4 Max (131 runs) and Narval A100 (111 runs) benchmarks
- `priority` parameter on `get_metric()` and `compute_sync()` for custom backend ordering
- `hypyp/sync/kernels/` submodule with Metal and CUDA dispatch infrastructure
- New optional dependencies: `pyobjc-framework-Metal` (Apple), `cupy-cuda12x` (NVIDIA)
- `multiply_conjugate_torch` and `multiply_conjugate_time_torch` GPU helpers

### Changed
- **BREAKING**: `accorr` metric now returns raw connectivity values with shape `(n_epoch, n_freq, 2*n_ch, 2*n_ch)` like all other metrics. The `swapaxes` and `epochs_average` operations are now handled by `compute_sync()` instead of being applied inside the metric.
- Refactored `compute_sync()` to use the new `hypyp.sync` module internally

### Deprecated
- `_multiply_conjugate()` in analyses.py - use `hypyp.sync.multiply_conjugate` instead (will be removed in 1.0.0)
- `_multiply_conjugate_time()` in analyses.py - use `hypyp.sync.multiply_conjugate_time` instead (will be removed in 1.0.0)
- `_multiply_product()` in analyses.py - use `hypyp.sync.multiply_product` instead (will be removed in 1.0.0)
- `_accorr_hybrid()` in analyses.py - use `hypyp.sync.ACCorr` instead (will be removed in 1.0.0)

## [0.5.0b13] - 2025-09-18

### Security
- Removed unused `future` package dependency (CVE-2025-50817 - High severity)
- Verified security updates for critical dependencies:
  - urllib3 >= 2.5.0 (addresses CVE related to redirect control)
  - requests >= 2.32.4 (addresses .netrc credentials leak)
  - pillow >= 11.3.0 (addresses buffer overflow vulnerability)

## [0.5.0b12] - 2025-09-18

### Added
- Python 3.13 support

### Changed
- Updated Python version constraint to support Python 3.13 (>=3.10,<3.14)

## [0.5.0b10] - 2025-07-10

### Added
- Proper package inclusion for fnirs, shiny, wavelet, xdf modules
- Fixed Poetry configuration for PyPI publishing

### Fixed
- Resolved Poetry build issues with sub-packages
- Fixed missing modules in published package

### Changed
- Updated pyproject.toml configuration
- Migrated to proper PEP 621 format