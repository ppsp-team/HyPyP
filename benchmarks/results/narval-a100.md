## narval-a100

Platform `cuda`, GPU NVIDIA A100-SXM4-40GB, CPU AMD EPYC 7543 32-Core Processor, HyPyP commit 5065ec9a2b3ca3a8e94008a949ac569c3a6f3063, measured 2026-12-19T02:34:24Z.

### Rule

| metric | current | challenger | kind | wins / sizes | ratio range | memory failures where current ran | other failures | verdict |
|---|---|---|---|---|---|---|---|---|
| plv | cuda_kernel | numpy | CPU | 0 / 9 | 0.02 to 0.20 | - | - | keep current |
| plv | cuda_kernel | numba | CPU | 0 / 9 | 0.29 to 1.04 | - | - | keep current |
| plv | cuda_kernel | torch | GPU | 9 / 9 | 2.79 to 5.51 | - | - | rule met |
| ccorr | cuda_kernel | numpy | CPU | 0 / 9 | 0.06 to 0.13 | - | - | keep current |
| ccorr | cuda_kernel | numba | CPU | 1 / 9 | 0.50 to 1.30 | - | - | keep current |
| ccorr | cuda_kernel | torch | GPU | 9 / 9 | 3.32 to 4.57 | - | - | rule met |
| ccorr | cuda_kernel | torch_circmean | GPU | 0 / 9 | 0.14 to 0.27 | - | - | keep current |
| coh | cuda_kernel | numpy | CPU | 0 / 9 | 0.01 to 0.07 | - | - | keep current |
| coh | cuda_kernel | numba | CPU | 1 / 9 | 0.39 to 1.54 | - | - | keep current |
| coh | cuda_kernel | torch | GPU | 9 / 9 | 1.76 to 2.13 | - | - | rule met |
| imcoh | cuda_kernel | numpy | CPU | 0 / 9 | 0.01 to 0.07 | - | - | keep current |
| imcoh | cuda_kernel | numba | CPU | 1 / 9 | 0.38 to 1.54 | - | - | keep current |
| imcoh | cuda_kernel | torch | GPU | 9 / 9 | 1.81 to 2.17 | - | - | rule met |
| envcorr | cuda_kernel | numpy | CPU | 0 / 9 | 0.07 to 0.41 | - | - | keep current |
| envcorr | cuda_kernel | numba | CPU | 1 / 9 | 0.58 to 1.47 | - | - | keep current |
| envcorr | cuda_kernel | torch | GPU | 9 / 9 | 2.01 to 3.41 | - | - | rule met |
| powcorr | cuda_kernel | numpy | CPU | 0 / 9 | 0.06 to 0.41 | - | - | keep current |
| powcorr | cuda_kernel | numba | CPU | 0 / 9 | 0.44 to 1.10 | - | - | keep current |
| powcorr | cuda_kernel | torch | GPU | 9 / 9 | 1.99 to 2.70 | - | - | rule met |
| pli | cuda_kernel | numpy | CPU | 0 / 9 | 0.00 to 0.02 | ch128, ch256, ch512, vol100x1000, vol200x2000, vol40x512 | - | keep current |
| pli | cuda_kernel | numba | CPU | 0 / 9 | 0.05 to 0.60 | - | - | keep current |
| pli | cuda_kernel | torch | GPU | 1 / 9 | 0.27 to 1.38 | - | - | keep current |
| wpli | cuda_kernel | numpy | CPU | 0 / 9 | 0.00 to 0.02 | ch128, ch256, ch512, vol100x1000, vol200x2000, vol40x512 | - | keep current |
| wpli | cuda_kernel | numba | CPU | 1 / 9 | 0.41 to 1.62 | - | - | keep current |
| wpli | cuda_kernel | torch | GPU | 0 / 9 | 0.48 to 1.05 | ch512 | - | keep current |
| accorr | cuda_kernel | numpy | CPU | 0 / 9 | 0.01 to 0.08 | - | - | keep current |
| accorr | cuda_kernel | numba | CPU | 0 / 9 | 0.03 to 0.16 | - | - | keep current |
| accorr | cuda_kernel | torch | GPU | 4 / 9 | 0.12 to 9.01 | - | - | keep current |

### Median time per call (ms)

| metric | backend | ch16 | ch64 | ch128 | ch256 | ch512 | vol10x256 | vol40x512 | vol100x1000 | vol200x2000 |
|---|---|---|---|---|---|---|---|---|---|---|
| plv | numpy | 97.9 | 1.4e+03 | 5.51e+03 | 2.18e+04 | timeout | 680 | 5.56e+03 | 2.76e+04 | timeout |
| plv | numba | 18.4 | 95.9 | 254 | 813 | 2.83e+03 | 30.6 | 301 | 1.17e+03 | 4.46e+03 |
| plv | torch | 3.47 | 21.5 | 42.4 | 98.7 | 252 | 6.41 | 47.3 | 210 | 774 |
| plv | cuda_kernel (current) | 19.1 | 77.5 | 160 | 344 | 816 | 17.9 | 173 | 775 | 3.14e+03 |
| ccorr | numpy | 112 | 604 | 1.54e+03 | 4.42e+03 | 1.42e+04 | 176 | 1.55e+03 | 7.71e+03 | 3.09e+04 |
| ccorr | numba | 10.8 | 81.6 | 195 | 583 | 1.84e+03 | 23 | 204 | 905 | 3.49e+03 |
| ccorr | torch | 3.28 | 20.9 | 40.7 | 93.2 | 238 | 5.92 | 46 | 202 | 734 |
| ccorr | cuda_kernel (current) | 14 | 80 | 169 | 371 | 919 | 19.6 | 189 | 812 | 3.36e+03 |
| ccorr | torch_circmean | 101 | 425 | 854 | 1.71e+03 | 3.46e+03 | 105 | 876 | 4.23e+03 | 1.68e+04 |
| coh | numpy | 91.5 | 1.4e+03 | 5.5e+03 | 2.18e+04 | timeout | 670 | 5.56e+03 | 2.75e+04 | timeout |
| coh | numba | 4.38 | 39 | 111 | 361 | 1.35e+03 | 14.3 | 115 | 583 | 1.75e+03 |
| coh | torch | 3.64 | 21.2 | 42.4 | 98.1 | 250 | 6.17 | 47.8 | 210 | 763 |
| coh | cuda_kernel (current) | 6.75 | 37.7 | 82.3 | 197 | 532 | 10.9 | 95.4 | 395 | 1.59e+03 |
| imcoh | numpy | 91.7 | 1.4e+03 | 5.49e+03 | 2.19e+04 | timeout | 670 | 5.57e+03 | 2.77e+04 | timeout |
| imcoh | numba | 4.37 | 38.8 | 109 | 353 | 1.31e+03 | 13.8 | 111 | 467 | 1.7e+03 |
| imcoh | torch | 3.32 | 20.6 | 40.7 | 94 | 239 | 6.16 | 47.7 | 204 | 747 |
| imcoh | cuda_kernel (current) | 6.73 | 37.3 | 82.7 | 195 | 502 | 11.3 | 94.8 | 399 | 1.62e+03 |
| envcorr | numpy | 17.4 | 214 | 767 | 2.87e+03 | 1.11e+04 | 77 | 747 | 3.85e+03 | 1.56e+04 |
| envcorr | numba | 4.83 | 46.4 | 126 | 393 | 1.36e+03 | 14.7 | 133 | 574 | 2.17e+03 |
| envcorr | torch | 3.11 | 19.7 | 39.4 | 91.6 | 231 | 5.83 | 45.2 | 199 | 729 |
| envcorr | cuda_kernel (current) | 7.13 | 39.6 | 95.2 | 244 | 786 | 12.8 | 111 | 450 | 1.87e+03 |
| powcorr | numpy | 18.6 | 221 | 780 | 2.9e+03 | 1.12e+04 | 77.9 | 759 | 3.91e+03 | 1.58e+04 |
| powcorr | numba | 6.83 | 52.7 | 140 | 417 | 1.41e+03 | 16.5 | 145 | 632 | 2.38e+03 |
| powcorr | torch | 3.78 | 20.3 | 39.6 | 91.4 | 231 | 6.01 | 44.9 | 201 | 734 |
| powcorr | cuda_kernel (current) | 7.52 | 40.5 | 93.3 | 228 | 623 | 12.9 | 111 | 444 | 1.85e+03 |
| pli | numpy | 361 | 5.6e+03 | host-memory | host-memory | host-memory | 2.91e+03 | host-memory | host-memory | host-memory |
| pli | numba | 12.2 | 177 | 668 | 2.62e+03 | 1.04e+04 | 85.4 | 691 | 3.2e+03 | 1.13e+04 |
| pli | torch | 5.33 | 50.3 | 157 | 561 | 2.08e+03 | 21.4 | 166 | 775 | 2.98e+03 |
| pli | cuda_kernel (current) | 7.37 | 37.8 | 83.8 | 212 | 555 | 10.8 | 96.7 | 414 | 1.63e+03 |
| wpli | numpy | 379 | 5.9e+03 | host-memory | host-memory | host-memory | 3.08e+03 | host-memory | host-memory | host-memory |
| wpli | numba | 4.09 | 38.9 | 111 | 370 | 1.34e+03 | 14 | 128 | 477 | 1.74e+03 |
| wpli | torch | 6.29 | 42.7 | 129 | 433 | gpu-memory | 17.5 | 149 | 631 | 2.44e+03 |
| wpli | cuda_kernel (current) | 6.61 | 37.9 | 84.4 | 207 | 554 | 10.4 | 107 | 402 | 1.61e+03 |
| accorr | numpy | 607 | 8.91e+03 | 3.54e+04 | timeout | not-run | 4.68e+03 | 3.63e+04 | timeout | not-run |
| accorr | numba | 305 | 3.97e+03 | 1.52e+04 | timeout | not-run | 1.92e+03 | 1.55e+04 | timeout | not-run |
| accorr | torch | 5.29 | 292 | 1.1e+03 | 4.9e+03 | 1.7e+04 | 21 | 1.12e+03 | 1.41e+03 | 2.23e+03 |
| accorr | cuda_kernel (current) | 47.6 | 216 | 438 | 941 | 2.02e+03 | 53.4 | 472 | 2.2e+03 | 8.84e+03 |

