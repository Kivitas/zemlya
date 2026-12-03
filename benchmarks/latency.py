"""CPU latency benchmark: forecast / decide(policy|plan|auto) on nano and micro,
eager vs bf16 vs fp16 vs torch.compile vs dynamic int8.

    OMP_NUM_THREADS=2 python -m benchmarks.latency [--runs 15] [--presets nano micro]
Writes docs/results/latency.json and docs/results/latency.md."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time
import warnings

import torch

from zemlya import Zemlya, ZemlyaConfig
from zemlya.export import compile_for_inference, quantize_dynamic_int8, to_half

OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "results")
CASES = ["forecast", "policy", "plan", "auto"]


def _call(case, m, x):
    H = 4
    if case == "forecast":
        return lambda: m.forecast(x, H * m.cfg.patch_len)
    if case == "policy":
        return lambda: m.decide(x, mode="policy")
    if case == "plan":
        return lambda: m.decide(x, mode="plan", num_samples=128, iters=3)
    # threshold -1 forces search for every row: worst case of auto
    return lambda: m.decide(x, mode="auto", uncertainty_threshold=-1.0, num_samples=128, iters=3)


def _time(fn, runs, warmup=2):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(runs):
        t = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t) * 1e3)
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=15)
    ap.add_argument("--presets", nargs="+", default=["nano", "micro"])
    ap.add_argument("--variants", nargs="+", default=["fp32", "bf16", "fp16", "compile", "int8"])
    a = ap.parse_args()
    warnings.filterwarnings("ignore")
    torch.manual_seed(0)
    res = {"machine": {"nproc": os.cpu_count(), "torch_threads": torch.get_num_threads(),
                       "torch": torch.__version__, "device": "cpu"},
           "runs": a.runs, "context_len": 128, "horizon_patches": 4, "batch": 1, "ms": {}}
    for preset in a.presets:
        cfg = ZemlyaConfig.preset(preset, context_len=128, max_horizon_patches=4)
        base = Zemlya(cfg).eval()
        x = torch.randn(1, 128, 1).cumsum(1)
        for var in a.variants:
            try:
                if var == "fp32":
                    m, xx = base.export_for_inference(), x
                elif var in ("bf16", "fp16"):
                    dt = torch.bfloat16 if var == "bf16" else torch.float16
                    m, xx = to_half(base, dt), x.to(dt)
                elif var == "compile":
                    m, xx = compile_for_inference(base), x
                else:
                    m, xx = quantize_dynamic_int8(base), x
            except Exception as e:  # noqa: BLE001
                print(preset, var, "build failed", e)
                continue
            for case in CASES:
                key = f"{preset}/{var}/{case}"
                try:
                    res["ms"][key] = round(_time(_call(case, m, xx), a.runs), 2)
                except Exception as e:  # noqa: BLE001
                    res["ms"][key] = None
                    print(key, "failed:", type(e).__name__, str(e)[:100])
                print(key, res["ms"][key], flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "latency.json"), "w") as f:
        json.dump(res, f, indent=1)
    mach = res["machine"]
    lines = [f"# Latency (CPU, ms per call, median of {a.runs})", "",
             f"Machine: nproc={mach['nproc']} (shared), torch threads={mach['torch_threads']}, torch {mach['torch']}, CPU only. "
             "B=1, context 128, H=4 patches; plan = 128 samples x 3 iters; auto = threshold -1 (always searches, worst case). "
             "Random weights (latency is weight-independent). 'n/a' = not supported.", ""]
    for preset in a.presets:
        lines += [f"## {preset}", "", "| variant | " + " | ".join(CASES) + " |", "|---|" + "---|" * len(CASES)]
        for var in a.variants:
            cells = [res["ms"].get(f"{preset}/{var}/{c}") for c in CASES]
            lines.append(f"| {var} | " + " | ".join("n/a" if c is None else f"{c:.1f}" for c in cells) + " |")
        lines.append("")
    with open(os.path.join(OUT, "latency.md"), "w") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
