# `hypyp.sync` — Connectivity Metrics Reference

This module provides modular, backend-optimizable connectivity metrics for
inter-brain synchrony analysis. All metrics are accessible via `compute_sync()`
in `hypyp.analyses` or by direct class instantiation.

---

## Metrics

### Phase Locking Value (`plv`)

**Formula:**
```
PLV = |⟨e^{i·Δφ(t)}⟩_t|
```
where `Δφ(t) = φ₁(t) − φ₂(t)` is the instantaneous phase difference.

Ranges from 0 (no synchrony) to 1 (perfect phase locking).

**Reference:** Lachaux, J.-P., Rodriguez, E., Martinerie, J., & Varela, F. J. (1999).
Measuring phase synchrony in brain signals. *Human Brain Mapping*, 8(4), 194–208.
https://doi.org/10.1002/(SICI)1097-0193(1999)8:4<194::AID-HBM4>3.0.CO;2-C

---

### Circular Correlation (`ccorr`)

**Formula:**
```
CCorr = | Σ sin(α₁ − ᾱ₁) · sin(α₂ − ᾱ₂) |
        ─────────────────────────────────────────────────
        √[ Σ sin²(α₁ − ᾱ₁) · Σ sin²(α₂ − ᾱ₂) ]
```
where `ᾱ` is the circular mean of `α` and the sums run over the time samples
of one epoch.

By default every backend returns this absolute value, in [0, 1], taken in
each epoch before `compute_sync` averages the epochs, and warns that it does.
On independent signals the absolute value inflates the measure: the signed
values scatter around zero and average out as epochs are added, their
absolute values do not. With `metric_params={'signed': True}` in
`compute_sync` or `pair_connectivity` (or `CCorr(signed=True)`), the sign is
kept, as in the published definition (Zimmermann et al., 2024, equation
1.1): the value ranges from -1 to 1, it is negative when the two phases
deviate from their circular means in opposite directions, and the matrix is
symmetric. Passing `signed`, `True` or `False`, silences the warning.

**References:** Fisher, N. I. (1995). *Statistical analysis of circular data*.
Cambridge University Press. Zimmermann, M., Schultz-Nielsen, K., Dumas, G.,
& Konvalinka, I. (2024). Arbitrary methodological decisions skew inter-brain
synchronization estimates in hyperscanning-EEG studies. *Imaging
Neuroscience*, 2. https://doi.org/10.1162/imag_a_00350

---

### Adjusted Circular Correlation (`accorr`)

**Formula:** Same structure as CCorr, but the centering values `m_adj` and `n_adj`
are optimized *per channel pair* rather than using the global circular mean:

```
n_adj = −(mean_diff − mean_sum) / 2
m_adj = mean_diff + n_adj
```
where `mean_diff = ∠⟨e^{i(α₁−α₂)}⟩` and `mean_sum = ∠⟨e^{i(α₁+α₂)}⟩`.

This per-pair adjustment corrects for biases introduced by non-uniform phase
distributions, providing a more accurate inter-brain synchrony estimate.

**Reference:** Zimmermann, M., Schultz-Nielsen, K., Dumas, G., & Konvalinka, I. (2024).
Arbitrary methodological decisions skew inter-brain synchronization estimates
in hyperscanning-EEG studies. *Imaging Neuroscience*, 2.
https://doi.org/10.1162/imag_a_00350

---

### Coherence (`coh`)

**Formula:**
```
Coh(f) =        |⟨S₁₂(f)⟩|
          ─────────────────────────────────────
          √[ ⟨|S₁(f)|²⟩ · ⟨|S₂(f)|²⟩ ]
```
where `S₁₂(f)` is the cross-spectrum.

Ranges from 0 to 1. Sensitive to volume conduction.

This is coherence as Nolte et al. (2004, equations 2 and 3) define it, the
absolute value of coherency, which is also the `'coh'` method of
mne-connectivity, and not the magnitude-squared coherence
`|⟨S₁₂⟩|² / (⟨|S₁|²⟩ · ⟨|S₂|²⟩)` of Nunez and Srinivasan (2006): a value of
0.5 here is 0.25 in that convention. Every backend computes the same
quantity.

**References:** Nolte, G., Bai, O., Wheaton, L., Mari, Z., Vorbach, S., & Hallett, M.
(2004). Identifying true brain interaction from EEG data using the imaginary part
of coherency. *Clinical Neurophysiology*, 115(10), 2292–2307.
https://doi.org/10.1016/j.clinph.2004.04.029. Nunez, P. L., & Srinivasan, R. (2006).
*Electric fields of the brain: the neurophysics of EEG*. Oxford University Press.

---

### Imaginary Coherence (`imaginary_coh` / `imcoh`)

**Formula:**
```
ImCoh(f) = |Im(⟨S₁₂(f)⟩)|
           ─────────────────────────────────────
           √[ ⟨|S₁(f)|²⟩ · ⟨|S₂(f)|²⟩ ]
```

Ranges from 0 to 1. Volume-conduction resistant: zero-lag (instantaneous)
coupling contributes only to the real part of coherence, so the imaginary
part reflects true time-lagged interactions.

By default every backend returns the absolute value of the imaginary part.
With `metric_params={'signed': True}` in `compute_sync` or
`pair_connectivity` (or `ImCoh(signed=True)`), the sign is kept: the value
ranges from -1 to 1, it is positive at `[i, j]` when the phase of channel i
is ahead of the phase of channel j by less than half a cycle, and the matrix
is antisymmetric. Nolte et al. (2004) read this sign as which signal is
earlier; a lead and a lag of the complementary part of the cycle give the
same sign, so the sign alone does not give the delay.

**Reference:** Nolte, G., et al. (2004). See Coherence above.

---

### Phase Lag Index (`pli`)

**Formula:**
```
PLI = |⟨sign(Im(S₁₂(f)))⟩|
```

Ranges from 0 (no coupling or symmetric phase distribution) to 1
(perfectly asymmetric phase distribution). Insensitive to volume conduction.

**Reference:** Stam, C. J., Nolte, G., & Daffertshofer, A. (2007).
Phase lag index: assessment of functional connectivity from multi channel EEG and
MEG with diminished bias from common sources. *Human Brain Mapping*, 28(11), 1178–1193.
https://doi.org/10.1002/hbm.20346

---

### Weighted Phase Lag Index (`wpli`)

**Formula:**
```
WPLI = |⟨|Im(S₁₂)| · sign(Im(S₁₂))⟩|
       ─────────────────────────────────
              ⟨|Im(S₁₂)|⟩
```

Weighted version of PLI that reduces the impact of spectral noise while
maintaining insensitivity to zero-lag coupling.

**Reference:** Vinck, M., Oostenveld, R., van Wingerden, M., Battaglia, F., &
Pennartz, C. M. A. (2011). An improved index of phase-synchronization for
electrophysiological data in the presence of volume-conduction, noise and
sample-size bias. *NeuroImage*, 55(4), 1548–1565.
https://doi.org/10.1016/j.neuroimage.2011.01.055

---

### Envelope Correlation (`envelope_corr` / `envcorr`)

**Formula:**
```
EnvCorr = Pearson r( |s₁(t)|, |s₂(t)| )
```
where `|s(t)|` is the analytic amplitude (envelope) of the signal.

Captures low-frequency amplitude co-fluctuations, often reflecting
slow network dynamics.

**Reference:** Hipp, J. F., Hawellek, D. J., Corbetta, M., Siegel, M., &
Engel, A. K. (2012). Large-scale cortical correlation structure of spontaneous
oscillatory activity. *Nature Neuroscience*, 15(6), 884–890.
https://doi.org/10.1038/nn.3101

---

### Power Correlation (`pow_corr` / `powcorr`)

**Formula:**
```
PowCorr = Pearson r( |s₁(t)|², |s₂(t)|² )
```
Similar to envelope correlation but uses instantaneous power rather than
amplitude. More sensitive to high-amplitude bursts.

---

## Undefined values

Every metric divides by a quantity that can vanish, and the value is then
undefined. Every backend returns NaN for it, never 0: a 0 would report an
absence of synchrony that was never measured, and `compute_sync`'s average
over epochs (`np.nanmean`) would count it, while it leaves a NaN out. The
other values of the matrix are unaffected, and a `UserWarning` gives the
number of undefined pair values and names the channels that have no defined
value in at least one epoch and frequency.

| Input | Undefined for |
|-------|---------------|
| A channel that is zero over the epoch | every metric, its whole row and column |
| A NaN or infinite sample | every metric, the row and column of that channel |
| A constant amplitude | `envcorr`, `powcorr` |
| A constant phase, or a single sample | `ccorr`, `accorr` (and `envcorr`, `powcorr` for a single sample) |
| Two channels with the same phase, `x_j = a x_i` with `a` real | `wpli`, for that pair |

`coh`, `imcoh`, `plv` and `pli` do not depend on the scale of each channel,
so they are undefined only when the power of a channel is exactly zero or not
finite. For `envcorr`, `powcorr`, `ccorr`, `accorr` and `wpli`, the
degenerate inputs leave rounding residues rather than an exact zero, so each
denominator is compared with its own scale: the spread of the envelope (or
power) around its mean against the sum of its squares, the spread of the
phase around its circular (or adjusted) mean against the number of samples,
and for wPLI the sum of `|Im(x_i x_j*)|` against `sqrt(P_i P_j)`, `P` being
the power of each channel. A ratio at or below `UNDEFINED_RATIO_TOL`
(`hypyp.sync.base`, the square root of the float32 machine epsilon, about
3.45e-4) counts as zero. This tolerance is a heuristic choice, set by
measurement: the residues of degenerate inputs stayed below 1.1e-7 in float32
and 1e-16 in float64, and the smallest ratio on the public example epochs,
in four bands from 7.5 to 45 Hz, was 0.026. One value serves every backend,
so all of them make the same decision.

The diagonal of `pli` and `wpli` keeps its documented value 0 (the wPLI of a
channel with itself is 0/0 on any input); it is NaN only for a channel that
is zero or not finite.

The same pair `x_j = a x_i` is not undefined for `pli`: its imaginary
cross-spectrum is zero at every sample, so its PLI is exactly 0, as on the
diagonal. In floating point only rounding residues remain, and their signs are
arbitrary: before this rule, Metal gave 0.14 for two identical channels (more
than the 0.11 of two independent ones), the CUDA kernel up to 0.12 per epoch,
and every backend gave 0.05 for `x_j = 3 x_i`. A pair whose sum of `|Im(x_i x_j*)|` is at most
`UNDEFINED_RATIO_TOL` times `sqrt(P_i P_j)`, the wPLI test above, therefore
gets 0 on every backend.

---

## Optimization Backends

All 9 metrics support multiple computational backends via the `optimization`
parameter in `compute_sync()` or the class constructor.

### Backend Support Matrix

| Metric | numpy | numba | torch | metal | cuda_kernel |
|--------|:-----:|:-----:|:-----:|:-----:|:-----------:|
| PLV    |   x   |   x   |   x   |   --  |      x      |
| CCorr  |   x   |   x   |   x   |   --  |      x      |
| Coh    |   x   |   x   |   x   |   --  |      x      |
| ImCoh  |   x   |   x   |   x   |   --  |      x      |
| EnvCorr|   x   |   x   |   x   |   --  |      x      |
| PowCorr|   x   |   x   |   x   |   --  |      x      |
| PLI    |   x   |   x   |   x   |   x   |      x      |
| wPLI   |   x   |   x   |   x   |   x   |      x      |
| ACCorr |   x   |   x   |   x   |   x   |      x      |

### Backend Descriptions

| Value | Backend | Device | Notes |
|-------|---------|--------|-------|
| `None` (default) or `'numpy'` | NumPy | CPU | Standard, no extra dependencies |
| `'auto'` | Best available | Auto | Selects best GPU backend per metric and platform |
| `'numba'` | Numba JIT | CPU | Fused single-pass kernels with `prange` parallelism |
| `'torch'` | PyTorch | GPU/CPU | Batched einsum; MPS (Apple) / CUDA (NVIDIA) / CPU |
| `'metal'` | Metal shaders | Apple GPU | Custom compute shaders for PLI, wPLI, ACCorr only |
| `'cuda_kernel'` | CuPy RawKernel | NVIDIA GPU | Custom CUDA kernels; float64 precision |
| a list, e.g. `['metal', 'numba']` | First that can run | Depends | Your own order; see below |

### `optimization='auto'` — Benchmark-Driven Dispatch

The `'auto'` mode selects the best GPU backend for each metric based on
benchmark data first compiled in April 2026 from Mac M4 Max (131 runs) and
Narval A100 (111 runs), whose scripts and results are not in this repository.
The harness in `benchmarks/` measured the backends again in December 2026 on a
Mac M4 Max, an NVIDIA A100 node and a CPU-only node; its results are in
`benchmarks/results/`. They confirm the Mac order and moved torch ahead of the
CUDA kernels for the six einsum metrics.

**MPS (Apple Silicon):**
- Einsum metrics (PLV, CCorr, Coh, ImCoh, EnvCorr, PowCorr): torch (batched BLAS)
- Sign-based (PLI, wPLI) + ACCorr: Metal custom kernels

**CUDA (NVIDIA):**
- Einsum metrics (PLV, CCorr, Coh, ImCoh, EnvCorr, PowCorr): torch, then
  `cuda_kernel`. On an A100, torch was 1.8 to 5.5 times faster at every size
  from 16 to 512 channels and never ran out of memory.
- Sign-based (PLI, wPLI) + ACCorr: `cuda_kernel`, then torch.

If no GPU backend is available, `'auto'` falls back to numba, then numpy.
The GPU is detected by torch when torch is installed, and otherwise by the
Metal and CUDA kernels themselves: `'auto'` checks once per process, at its
first use, that a Metal device exists or that CuPy sees a GPU on which a
small kernel compiles and runs. torch is therefore not needed to reach the
custom kernels. When the kernels are installed but cannot run (no GPU on the
node, CUDA headers that CuPy cannot find without `CUDA_PATH`), `'auto'` stays
on the CPU and its warning gives the reason; `optimization='metal'` or
`optimization='cuda_kernel'` then warns and computes with numpy.

### Your own order: a list of backends

To choose the order yourself, give a list of backend names (`'numpy'`,
`'numba'`, `'torch'`, `'metal'`, `'cuda_kernel'`) as `optimization`:

```python
get_metric("pli", optimization=["metal", "cuda_kernel", "numba"])
```

The backends are tried in the order of the list, CPU backends included, and
the first one that can run is used: the metric must implement it and the
machine must have what it needs. `'torch'` counts only when torch sees a GPU.
Backends that cannot run are skipped without a warning, so the same list
serves every machine: the call above uses Metal on a Mac, the CUDA kernels on
an NVIDIA machine and numba elsewhere. When no backend of the list can run,
the computation uses numpy and a warning gives the reason for each backend.
An empty list or a name that is not a backend raises an error.

The `priority` argument of earlier versions is removed: write
`optimization=["metal", "torch"]` instead of
`optimization="auto", priority=["metal", "torch"]`.

### Precision

- **CPU / CUDA (`float64`):** reference precision, `rtol=1e-9, atol=1e-10`
- **MPS / Metal (`float32`):** up to ~1e-5 difference vs CPU reference.
  Sign-based metrics (PLI, wPLI) may show larger differences (`rtol=1e-2`)
  near the sign discontinuity at zero.
- **Amplitude range on MPS / Metal:** at the cast to float32, each channel of
  each epoch and band is multiplied by the power of two that brings its
  largest real or imaginary component into [0.5, 1)
  (`kernels/_float32_range.py`). The nine metrics do not depend on the scale
  of a channel, and the scaling keeps the powers of the samples inside the
  float32 range, so data in any unit, from MEG in tesla (about 1e-13) to
  values of 1e30, give the float64 result within float32 rounding. The
  product is written in the same pass as the cast, on a pool of threads, so
  it adds no copy of the input; Metal ACCorr, which normalises every sample
  to unit modulus in float64 before its cast, is not scaled. Without it, every metric on MPS, and PLI and wPLI on
  Metal, returned NaN for unit-variance noise times 1e-20 or 1e20, and MPS
  Coh, ImCoh, EnvCorr and PowCorr returned NaN or infinity at 1e-13.

---

## Architecture

```
hypyp/sync/
├── __init__.py          # Registry, get_metric(), exports
├── base.py              # BaseMetric, AUTO_PRIORITY, helpers
├── plv.py ... wpli.py   # One file per metric (9 files)
└── kernels/             # Custom GPU kernels
    ├── __init__.py      # METAL_AVAILABLE, CUPY_AVAILABLE flags
    ├── _metal_dispatch.py   # Shared Metal pairwise dispatch
    ├── _cuda_dispatch.py    # Shared CUDA pairwise dispatch
    ├── metal_phase.py       # PLI, wPLI Metal shaders
    ├── metal_accorr.py      # ACCorr Metal shader
    ├── cuda_phase.py        # PLI, wPLI, PLV, CCorr CUDA kernels
    ├── cuda_amplitude.py    # Coh, ImCoh, EnvCorr, PowCorr CUDA kernels
    └── cuda_accorr.py       # ACCorr CUDA kernel
```

Each metric class inherits from `BaseMetric` and implements:
- `_compute_numpy()` — always available (reference implementation)
- `_compute_numba()` — fused loop with `numba.prange` parallelism
- `_compute_torch()` — batched einsum on auto-detected device
- `_compute_metal()` — Metal shader dispatch (PLI, wPLI, ACCorr only)
- `_compute_cuda()` — CUDA RawKernel dispatch

Backend selection happens at `__init__()`, dispatch at `compute()`.

---

## Installation

```bash
# Core (numpy backend always available)
pip install hypyp

# CPU parallelism
pip install "hypyp[numba]"

# GPU acceleration (PyTorch)
pip install "hypyp[torch]"

# Apple Silicon Metal shaders (PLI, wPLI, ACCorr)
pip install "hypyp[metal]"

# NVIDIA CUDA kernels (all metrics, requires CUDA 12.x)
pip install "hypyp[cupy]"
```

---

## Usage

```python
from hypyp.analyses import compute_sync

# Standard (numpy)
con = compute_sync(complex_signal, "plv")

# Best available GPU backend
con = compute_sync(complex_signal, "plv", optimization="auto")

# Specific backend
con = compute_sync(complex_signal, "pli", optimization="metal")

# Your own order: the first backend of the list that can run
con = compute_sync(
    complex_signal, "coh", optimization=["cuda_kernel", "torch", "numba"]
)

# Direct class instantiation
from hypyp.sync import get_metric

metric = get_metric("accorr", optimization="auto")
con = metric.compute(complex_signal_internal, n_samp, transpose_axes)
```
