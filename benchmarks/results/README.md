# Results of the backend speed harness

Each machine has three files. `<label>.csv` holds one row per size, metric and
backend. `<label>.json` describes the machine and the software versions.
`<label>.md` is the report of `compare_auto_priority.py` on that CSV, and it can
be regenerated from the CSV at any time. The three machines were measured in
December 2026 on the same grid of nine sizes, with the protocol described in
`../README.md`.

| label | machine | platform of `auto` | cores used | memory limit of the harness |
|---|---|---|---|---|
| `mac-m4max` | Apple M4 Max, 64 GB | `mps` | 16 | 44.8 GB |
| `narval-a100` | NVIDIA A100-SXM4-40GB with an AMD EPYC 7543 | `cuda` | 12 | 51.2 GB of a 64 GB job |
| `narval-cpu` | AMD EPYC 7532, no GPU | `cpu` | 16 | 51.2 GB of a 64 GB job |

On the Mac, no backend meets the rule against the current first choice of any
metric, so the order of `AUTO_PRIORITY` for `mps` is supported as it stands:
torch for the six einsum metrics, Metal for PLI, wPLI and ACCorr. On the CPU
node, numba stays ahead of numpy and of torch on the CPU for every metric. Torch
wins at a few sizes for CCorr, EnvCorr, PowCorr and ACCorr, never on a
majority.

On the A100 the rule is met for six metrics. Torch is faster than the CuPy
kernels (`cuda_kernel`), the current first choice, at all nine sizes for PLV
(2.8 to 5.5 times), CCorr (3.3 to 4.6), Coh and ImCoh (1.8 to 2.2), EnvCorr (2.0
to 3.4) and PowCorr (2.0 to 2.7), and it never runs out of memory there. The
CuPy kernels remain ahead for PLI and wPLI, where torch on the GPU also runs out
of the A100's 40 GB for wPLI at 512 channels, and for ACCorr, where torch wins
at four sizes of nine. An earlier full run on the same node type, made before
the harness read the job's memory limit correctly, gave the same ratios within
a few percent. Changing the CUDA order is a decision for a separate change; these
files are its evidence, not the change itself.

Every result agrees with numpy within 1e-3, the float32 tolerance, and no
backend places NaN values where numpy does not. Numpy cannot compute PLI or wPLI
from 128 channels at 20 epochs, 5 bands and 1000 samples, because it builds an
array of epochs × bands × channels² × samples: it runs out of the 51 GB limit on
both Narval machines, and on the Mac it exceeds 60 s per call before reaching
the 44.8 GB limit. For ACCorr, numpy exceeds 60 s per call from 256 channels on
every machine, and numba does so from 256 channels on Narval and from 512
channels on the Mac.

Two caveats limit the comparison across machines. The A100 job had 12 cores,
the share of one GPU on its node, so its CPU backends are slower than on the CPU
node and are not compared with it. On the Mac, two numpy wPLI cells read
`crash`: the system killed the worker with SIGKILL at a peak of 44.2 to 44.8 GB,
right at the limit. Memory is the likely cause, but macOS records no event that
proves it, unlike the Linux cgroup the harness reads on a cluster. Numpy is not
the first choice for those cells, so no verdict depends on them.

The Mac run used commit fc46168 and both Narval runs used 5065ec9; the harness
is identical in the two commits.
