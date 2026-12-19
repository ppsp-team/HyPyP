## mac-m4max

Platform `mps`, GPU Apple M4 Max, CPU Apple M4 Max, HyPyP commit fc461684f6447945d83204654971f1ccb848fbbb, measured 2026-12-19T03:48:25Z.

### Rule

| metric | current | challenger | kind | wins / sizes | ratio range | memory failures where current ran | other failures | verdict |
|---|---|---|---|---|---|---|---|---|
| plv | torch | numpy | CPU | 0 / 9 | 0.00 to 0.04 | - | - | keep current |
| plv | torch | numba | CPU | 0 / 9 | 0.05 to 0.44 | - | - | keep current |
| ccorr | torch | numpy | CPU | 0 / 9 | 0.01 to 0.05 | - | - | keep current |
| ccorr | torch | numba | CPU | 0 / 9 | 0.06 to 0.50 | - | - | keep current |
| ccorr | torch | torch_circmean | GPU | 0 / 9 | 0.03 to 0.07 | - | - | keep current |
| coh | torch | numpy | CPU | 0 / 9 | 0.00 to 0.04 | - | - | keep current |
| coh | torch | numba | CPU | 1 / 9 | 0.10 to 1.77 | - | - | keep current |
| imcoh | torch | numpy | CPU | 0 / 9 | 0.00 to 0.04 | - | - | keep current |
| imcoh | torch | numba | CPU | 1 / 9 | 0.08 to 1.75 | - | - | keep current |
| envcorr | torch | numpy | CPU | 0 / 9 | 0.01 to 0.27 | - | - | keep current |
| envcorr | torch | numba | CPU | 0 / 9 | 0.08 to 0.80 | - | - | keep current |
| powcorr | torch | numpy | CPU | 0 / 9 | 0.01 to 0.25 | - | - | keep current |
| powcorr | torch | numba | CPU | 0 / 9 | 0.08 to 0.71 | - | - | keep current |
| pli | metal | numpy | CPU | 0 / 9 | 0.00 to 0.01 | - | - | keep current |
| pli | metal | numba | CPU | 0 / 9 | 0.04 to 0.41 | - | - | keep current |
| pli | metal | torch | GPU | 0 / 9 | 0.07 to 0.45 | - | - | keep current |
| wpli | metal | numpy | CPU | 0 / 9 | 0.00 to 0.02 | vol40x512 | vol100x1000, vol200x2000 | keep current |
| wpli | metal | numba | CPU | 1 / 9 | 0.23 to 1.67 | - | - | keep current |
| wpli | metal | torch | GPU | 0 / 9 | 0.06 to 0.32 | - | - | keep current |
| accorr | metal | numpy | CPU | 0 / 9 | 0.00 to 0.02 | - | - | keep current |
| accorr | metal | numba | CPU | 0 / 9 | 0.00 to 0.04 | - | - | keep current |
| accorr | metal | torch | GPU | 0 / 9 | 0.03 to 0.91 | - | - | keep current |

### Median time per call (ms)

| metric | backend | ch16 | ch64 | ch128 | ch256 | ch512 | vol10x256 | vol40x512 | vol100x1000 | vol200x2000 |
|---|---|---|---|---|---|---|---|---|---|---|
| plv | numpy | 79.8 | 1.21e+03 | 4.71e+03 | 1.88e+04 | timeout | 499 | 4.64e+03 | 2.36e+04 | timeout |
| plv | numba | 6.78 | 53.7 | 167 | 584 | 2.18e+03 | 19.8 | 146 | 679 | 2.73e+03 |
| plv | torch (current) | 3.01 | 8.01 | 16 | 38.7 | 101 | 4.32 | 20.1 | 75.3 | 275 |
| ccorr | numpy | 61.6 | 336 | 926 | 2.81e+03 | 9.92e+03 | 103 | 880 | 4.67e+03 | 2.01e+04 |
| ccorr | numba | 6.23 | 38.9 | 117 | 380 | 1.33e+03 | 15.2 | 110 | 493 | 1.88e+03 |
| ccorr | torch (current) | 3.09 | 7.03 | 14.8 | 33.9 | 82.6 | 4.54 | 18.3 | 65.7 | 246 |
| ccorr | torch_circmean | 56 | 218 | 454 | 927 | 1.92e+03 | 62.1 | 482 | 2.31e+03 | 9.41e+03 |
| coh | numpy | 79.5 | 1.2e+03 | 4.71e+03 | 1.88e+04 | timeout | 492 | 4.63e+03 | 2.36e+04 | timeout |
| coh | numba | 1.75 | 19.5 | 73 | 276 | 1.08e+03 | 8.92 | 62.2 | 273 | 1.06e+03 |
| coh | torch (current) | 3.1 | 7.68 | 16.2 | 39.1 | 102 | 4.55 | 20.3 | 74.9 | 274 |
| imcoh | numpy | 79.4 | 1.2e+03 | 4.71e+03 | 1.88e+04 | timeout | 489 | 4.59e+03 | 2.36e+04 | timeout |
| imcoh | numba | 1.7 | 18.4 | 68.5 | 262 | 1.11e+03 | 7.93 | 58.1 | 261 | 1e+03 |
| imcoh | torch (current) | 2.98 | 7.26 | 14.2 | 33.6 | 84.4 | 4.47 | 17.9 | 64.2 | 231 |
| envcorr | numpy | 11.9 | 138 | 511 | 1.97e+03 | 8.08e+03 | 47.6 | 439 | 2.58e+03 | 1.19e+04 |
| envcorr | numba | 3.98 | 25.2 | 77.4 | 253 | 963 | 8.78 | 69.7 | 322 | 1.25e+03 |
| envcorr | torch (current) | 3.2 | 6.66 | 13.3 | 31.9 | 75.5 | 4.05 | 17 | 58 | 206 |
| powcorr | numpy | 12 | 138 | 512 | 1.98e+03 | 7.92e+03 | 47.7 | 443 | 2.6e+03 | 1.16e+04 |
| powcorr | numba | 4.18 | 26.8 | 79.4 | 260 | 979 | 8.94 | 71.4 | 331 | 1.28e+03 |
| powcorr | torch (current) | 2.98 | 7.17 | 13.7 | 32.7 | 75.8 | 4.3 | 17.5 | 60.7 | 221 |
| pli | numpy | 206 | 4.21e+03 | timeout | not-run | not-run | 1.87e+03 | timeout | not-run | not-run |
| pli | numba | 6.64 | 106 | 417 | 1.66e+03 | 7.09e+03 | 54.5 | 349 | 1.53e+03 | 6.18e+03 |
| pli | torch | 6.04 | 64.5 | 256 | 996 | 3.95e+03 | 36.6 | 262 | 1.26e+03 | 5.04e+03 |
| pli | metal (current) | 2.7 | 11.2 | 28.6 | 83.8 | 263 | 5.07 | 31.8 | 142 | 551 |
| wpli | numpy | 133 | 3.09e+03 | timeout | not-run | not-run | 1.19e+03 | host-memory | crash | crash |
| wpli | numba | 1.66 | 20 | 69.8 | 276 | 1.15e+03 | 8.4 | 60.1 | 280 | 1.25e+03 |
| wpli | torch | 8.73 | 84.2 | 318 | 1.24e+03 | 4.76e+03 | 43.3 | 331 | 1.59e+03 | 7.03e+03 |
| wpli | metal (current) | 2.77 | 11.2 | 28.7 | 84 | 263 | 5.05 | 32 | 144 | 548 |
| accorr | numpy | 352 | 5.06e+03 | 2e+04 | timeout | not-run | 2.46e+03 | 2.01e+04 | timeout | not-run |
| accorr | numba | 203 | 2.81e+03 | 1.09e+04 | 4.41e+04 | timeout | 1.2e+03 | 1.07e+04 | 5.63e+04 | timeout |
| accorr | torch | 9.07 | 95.1 | 1.04e+03 | 4.24e+03 | 1.68e+04 | 48.5 | 1.08e+03 | 1.63e+03 | 3.59e+03 |
| accorr | metal (current) | 8.21 | 31.6 | 71.2 | 176 | 453 | 10.9 | 70.3 | 311 | 1.21e+03 |

