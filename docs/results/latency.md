# Latency (CPU, ms per call, median of 11)

Machine: nproc=4 (shared), torch threads=2, torch 2.15.0+cpu, CPU only. B=1, context 128, H=4 patches; plan = 128 samples x 3 iters; auto = threshold -1 (always searches, worst case). Random weights (latency is weight-independent). 'n/a' = not supported.

## nano

| variant | forecast | policy | plan | auto |
|---|---|---|---|---|
| fp32 | 4.8 | 4.6 | 132.1 | 131.3 |
| bf16 | 7.1 | 7.9 | n/a | n/a |
| fp16 | 7.2 | 7.7 | n/a | n/a |
| compile | 7.5 | 6.6 | 88.6 | 99.6 |
| int8 | 7.0 | 8.0 | 72.3 | 74.7 |

## micro

| variant | forecast | policy | plan | auto |
|---|---|---|---|---|
| fp32 | 21.4 | 15.9 | 313.0 | 331.7 |
| bf16 | 15.4 | 15.6 | n/a | n/a |
| fp16 | 20.0 | 27.6 | n/a | n/a |
| compile | 18.0 | 23.0 | 281.3 | 321.0 |
| int8 | 10.1 | 10.6 | 210.3 | 202.4 |
