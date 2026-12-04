# Latency (CPU, ms per call, median of 15)

Machine: nproc=4 (shared), torch threads=2, torch 2.15.0+cpu, CPU only. B=1, context 128, H=4 patches; plan = 128 samples x 3 iters; auto = threshold -1 (always searches, worst case). Random weights (latency is weight-independent). 'n/a' = not supported. **Re-run on a heavily loaded machine (load average ~5 on 4 cores): absolute numbers are ~2x worse than the previous run and the variants were timed sequentially, so compare only within a column group with care.** Half-precision planning is now supported; interleaved re-measurement of `plan` (nano / micro): fp32 253 / 719 ms, bf16 151 / 364 ms, fp16 267 / 821 ms.

## nano

| variant | forecast | policy | plan | auto |
|---|---|---|---|---|
| fp32 | 8.7 | 13.9 | 296.4 | 367.9 |
| bf16 | 17.1 | 26.5 | 143.4 | 164.7 |
| fp16 | 16.4 | 16.9 | 310.1 | 308.3 |
| compile | 7.8 | 15.5 | 245.7 | 258.0 |
| int8 | 13.5 | 14.3 | 158.6 | 200.0 |

## micro

| variant | forecast | policy | plan | auto |
|---|---|---|---|---|
| fp32 | 46.1 | 32.3 | 814.9 | 818.9 |
| bf16 | 31.4 | 31.4 | 307.8 | 389.7 |
| fp16 | 19.3 | 35.0 | 695.3 | 781.9 |
| compile | 41.8 | 19.5 | 622.7 | 717.9 |
| int8 | 17.2 | 25.6 | 551.9 | 510.9 |
