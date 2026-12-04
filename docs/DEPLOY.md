# Deployment: export, quantize, compile

All helpers live in `zemlya/export.py` and return new objects (the input model is not modified).

```python
from zemlya.inference import load
from zemlya.export import to_half, compile_for_inference, quantize_dynamic_int8, export_onnx

m = load("ckpt.pt")                       # EMA target encoder dropped (export_for_inference)
mh = to_half(m, torch.bfloat16)           # feed context.to(torch.bfloat16)
mc = compile_for_inference(m)             # torch.compile per submodule; falls back to eager with a warning
mq = quantize_dynamic_int8(m)             # int8 Linear weights, fp32 activations (CPU)
export_onnx(m, "nano.onnx", horizon_patches=4)   # fixed shapes: context (1,T,C), actions (1,H,A) -> quantiles
```

`forecast_error(ref, other, context, horizon_steps, dtype)` reports max/mean abs and relative error against the fp32 forecast.

## Measured latency

CPU only, B=1, context 128, H=4 patches, median of 11 calls after 2 warm-ups, random weights.
Machine: nproc=4 shared with another process, 2 torch threads, torch 2.15.0+cpu. Numbers are noisy (+-20%).
Full table and raw JSON: `docs/results/latency.md`, `docs/results/latency.json` (regenerate with
`OMP_NUM_THREADS=2 python -m benchmarks.latency`).

| ms per call | forecast | policy | plan (128x3) | auto (always searches) |
|---|---|---|---|---|
| nano fp32 | 4.8 | 4.6 | 132 | 131 |
| nano int8 | 7.0 | 8.0 | 72 | 75 |
| nano compile | 7.5 | 6.6 | 89 | 100 |
| nano bf16 / fp16 | 7.1 / 7.2 | 7.9 / 7.7 | 151 / 267 (see below) | -- |
| micro fp32 | 21.4 | 15.9 | 313 | 332 |
| micro int8 | 10.1 | 10.6 | 210 | 202 |
| micro compile | 18.0 | 23.0 | 281 | 321 |
| micro bf16 / fp16 | 15.4 / 20.0 | 15.6 / 27.6 | 364 / 821 (see below) | -- |

## What dominates

* Policy / forecast: one encoder pass plus one predictor pass; a few ms on nano, 15-20 ms on micro.
* Planning: roughly 25x (nano) to 20x (micro) the policy cost. Each CEM iteration scores 128 candidate
  action sequences through the predictor, critic ensemble and value bootstrap, i.e. a batch of 128 predictor
  passes; the single encoder pass is under 5% of the total. So planning latency scales with
  `num_samples * iters` and predictor size, not with context length. Cheapest levers: fewer samples/iters,
  `mode="auto"` with a threshold (searches only uncertain rows), or int8.
* In `auto`, the benchmark forces search (threshold -1) as a worst case; real latency is policy latency
  plus the search cost times the fraction of uncertain calls.

## Caveats

* **int8 dynamic** helps where matmuls are large: micro is ~2x faster on forecast/policy and ~1.5x on plan; on
  nano the single-sample paths are slightly slower (quantize/dequantize overhead) but plan is ~1.8x faster.
  Forecast error on a random nano model was ~0.03% of the forecast scale (rel. mean); re-check on trained weights.
* **bf16/fp16**: `decide`/`plan`/`act` now work on a `to_half` model (the planner keeps action bounds, CEM
  statistics and returned plans/scores in fp32 and casts candidates to the model dtype only for the network passes;
  a fp32 or model-dtype context both work). Single forward paths (forecast/policy) are not faster here (no native half
  matmul acceleration). Planning, which batches 128 candidates, was faster in bf16 in an interleaved re-measurement
  (nano plan 128x3: fp32 253 ms, bf16 151 ms, fp16 267 ms; micro: 719 / 364 / 821 ms; medians of 9, machine heavily
  loaded, so absolute numbers are ~2x worse than the table above and the ratio is the only usable number). fp16 is no
  faster than fp32 on this CPU. Accuracy: bf16 mean forecast error ~0.3% of scale, fp16 ~0.04%; on random weights the
  bf16 plan score is within a few percent of fp32 but the chosen plans can differ (CEM is a sampler, and ties flip).
* **torch.compile**: first call costs a few seconds of compilation; steady-state gain is real only for planning on
  nano (about 1.5x) and nil or negative for single forward paths. Output matches eager to ~1e-6. Falls back to eager
  if compilation is unavailable.
* **ONNX**: only the encode+forecast path with fixed shapes (no mask, no planning). The legacy TorchScript exporter
  cannot convert grouped-query attention (`enable_gqa`), so the dynamo exporter with opset 23 is used; this needs
  `pip install onnx onnxscript`. Verified with onnxruntime: max diff vs torch ~2e-6 on nano. `export_onnx` raises
  `OnnxUnavailable` when the packages or export are not available.
* `torch.ao.quantization.quantize_dynamic` is deprecated upstream (migration to torchao is announced); it works on
  torch 2.15 with warnings.
