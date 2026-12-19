## narval-cpu

Platform `cpu`, GPU None, CPU AMD EPYC 7532 32-Core Processor, HyPyP commit 5065ec9a2b3ca3a8e94008a949ac569c3a6f3063, measured 2026-12-19T02:34:03Z.

### Rule

| metric | current | challenger | kind | wins / sizes | ratio range | memory failures where current ran | other failures | verdict |
|---|---|---|---|---|---|---|---|---|
| plv | numba | numpy | CPU | 0 / 9 | 0.05 to 0.32 | - | - | keep current |
| plv | numba | torch | CPU | 0 / 9 | 0.01 to 0.85 | - | - | keep current |
| ccorr | numba | numpy | CPU | 0 / 9 | 0.12 to 0.24 | - | - | keep current |
| ccorr | numba | torch | CPU | 3 / 9 | 0.02 to 3.41 | - | - | keep current |
| ccorr | numba | torch_circmean | CPU | 0 / 9 | 0.03 to 0.50 | - | - | keep current |
| coh | numba | numpy | CPU | 0 / 9 | 0.02 to 0.08 | - | - | keep current |
| coh | numba | torch | CPU | 0 / 9 | 0.02 to 0.75 | - | - | keep current |
| imcoh | numba | numpy | CPU | 0 / 9 | 0.02 to 0.07 | - | - | keep current |
| imcoh | numba | torch | CPU | 0 / 9 | 0.02 to 0.85 | - | - | keep current |
| envcorr | numba | numpy | CPU | 0 / 9 | 0.14 to 0.42 | - | - | keep current |
| envcorr | numba | torch | CPU | 2 / 9 | 0.05 to 1.87 | - | - | keep current |
| powcorr | numba | numpy | CPU | 0 / 9 | 0.15 to 0.45 | - | - | keep current |
| powcorr | numba | torch | CPU | 2 / 9 | 0.04 to 1.90 | - | - | keep current |
| pli | numba | numpy | CPU | 0 / 9 | 0.02 to 0.03 | ch128, ch256, ch512, vol100x1000, vol200x2000, vol40x512 | - | keep current |
| pli | numba | torch | CPU | 0 / 9 | 0.01 to 1.01 | - | - | keep current |
| wpli | numba | numpy | CPU | 0 / 9 | 0.00 to 0.01 | ch128, ch256, ch512, vol100x1000, vol200x2000, vol40x512 | - | keep current |
| wpli | numba | torch | CPU | 0 / 9 | 0.01 to 0.42 | - | - | keep current |
| accorr | numba | numpy | CPU | 0 / 5 | 0.38 to 0.42 | - | - | keep current |
| accorr | numba | torch | CPU | 2 / 5 | 0.60 to 2.44 | - | - | keep current |

### Median time per call (ms)

| metric | backend | ch16 | ch64 | ch128 | ch256 | ch512 | vol10x256 | vol40x512 | vol100x1000 | vol200x2000 |
|---|---|---|---|---|---|---|---|---|---|---|
| plv | numpy | 115 | 1.61e+03 | 6.27e+03 | 2.48e+04 | timeout | 783 | 6.38e+03 | 3.13e+04 | timeout |
| plv | numba (current) | 37 | 137 | 377 | 1.34e+03 | 3.93e+03 | 77.3 | 463 | 1.65e+03 | 6.78e+03 |
| plv | torch | 101 | 266 | 443 | timeout | not-run | 2.67e+03 | 3.45e+04 | timeout | not-run |
| ccorr | numpy | 146 | 748 | 1.88e+03 | 5.22e+03 | 1.65e+04 | 220 | 1.86e+03 | 9.22e+03 | 3.74e+04 |
| ccorr | numba (current) | 17.5 | 115 | 274 | 854 | 2.27e+03 | 53.2 | 284 | 1.19e+03 | 4.36e+03 |
| ccorr | torch | 19.2 | 75.6 | 144 | 4.07e+04 | 667 | 812 | 2.84e+03 | 6.86e+03 | 1.48e+04 |
| ccorr | torch_circmean | 163 | 638 | 1.11e+03 | 2.87e+04 | 4.53e+03 | 848 | 3.76e+03 | 1.3e+04 | 2.5e+04 |
| coh | numpy | 118 | 1.63e+03 | 6.28e+03 | 2.48e+04 | timeout | 782 | 6.4e+03 | 3.14e+04 | timeout |
| coh | numba (current) | 8.87 | 67.7 | 181 | 498 | 1.84e+03 | 45.8 | 189 | 766 | 2.76e+03 |
| coh | torch | 95.1 | 409 | 412 | 883 | 2.44e+03 | 2.67e+03 | 1.18e+04 | timeout | not-run |
| imcoh | numpy | 118 | 1.63e+03 | 6.27e+03 | 2.48e+04 | timeout | 784 | 6.39e+03 | 3.14e+04 | timeout |
| imcoh | numba (current) | 8.43 | 55.7 | 144 | 419 | 2.01e+03 | 43.4 | 161 | 680 | 2.35e+03 |
| imcoh | torch | 52.2 | 153 | 232 | 495 | timeout | 1.89e+03 | 7.15e+03 | 1.88e+04 | 1.2e+04 |
| envcorr | numpy | 29 | 267 | 891 | 3.29e+03 | 1.26e+04 | 99.3 | 877 | 4.41e+03 | 1.99e+04 |
| envcorr | numba (current) | 12.1 | 61.7 | 174 | 469 | 2e+03 | 37.6 | 188 | 790 | 3.12e+03 |
| envcorr | torch | 14.8 | 58.5 | 93.7 | 251 | timeout | 727 | 2.96e+03 | 7.65e+03 | 1.32e+04 |
| powcorr | numpy | 29.4 | 288 | 911 | 3.32e+03 | 1.27e+04 | 101 | 893 | 4.49e+03 | 2.02e+04 |
| powcorr | numba (current) | 12.5 | 77.9 | 195 | 500 | 1.88e+03 | 45.5 | 210 | 876 | 3.72e+03 |
| powcorr | torch | 15.3 | 63.3 | 1.42e+03 | 263 | 4.03e+04 | 1.24e+03 | 2.74e+03 | 6.92e+03 | 3.49e+03 |
| pli | numpy | 636 | 1.1e+04 | host-memory | host-memory | host-memory | 3.88e+03 | host-memory | host-memory | host-memory |
| pli | numba (current) | 17.3 | 212 | 723 | 3.14e+03 | 1.23e+04 | 116 | 798 | 3.46e+03 | 1.15e+04 |
| pli | torch | 17.1 | 1.07e+03 | 8.64e+03 | 2.36e+04 | timeout | 8.2e+03 | 1.15e+04 | 3.03e+04 | timeout |
| wpli | numpy | 652 | 1.16e+04 | host-memory | host-memory | host-memory | 3.95e+03 | host-memory | host-memory | host-memory |
| wpli | numba (current) | 9.12 | 58 | 155 | 449 | 1.92e+03 | 46.4 | 160 | 642 | 2.5e+03 |
| wpli | torch | 21.5 | 717 | 6.1e+03 | 1.25e+04 | timeout | 2.6e+03 | 1.09e+04 | 3.34e+04 | timeout |
| accorr | numpy | 746 | 1.1e+04 | 4.28e+04 | timeout | not-run | 5.75e+03 | 4.5e+04 | timeout | not-run |
| accorr | numba (current) | 316 | 4.3e+03 | 1.64e+04 | timeout | not-run | 2.17e+03 | 1.69e+04 | timeout | not-run |
| accorr | torch | 149 | 1.76e+03 | timeout | not-run | not-run | 3.6e+03 | timeout | not-run | not-run |

