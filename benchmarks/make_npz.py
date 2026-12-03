"""Dump a benchmark task to .npz for  python -m zemlya.train --npz FILE --config cfg.json
   python -m benchmarks.make_npz --task nonlinear --size 20000 --context-len 512 --out /tmp/nl.npz"""
import argparse

import numpy as np

from benchmarks.envs import TASKS, make_env

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="linear", choices=list(TASKS))
    ap.add_argument("--size", type=int, default=20000)
    ap.add_argument("--context-len", type=int, default=512)
    ap.add_argument("--horizon-patches", type=int, default=4)
    ap.add_argument("--patch-len", type=int, default=32)
    ap.add_argument("--channels", type=int, default=1, help="forecast task only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ds = make_env(a.task, a.patch_len, a.channels).make_dataset(a.size, a.context_len, a.horizon_patches, a.patch_len, a.seed)
    np.savez_compressed(a.out, **{k: v.numpy() for k, v in ds.d.items()})
    print("saved", a.out, {k: tuple(v.shape) for k, v in ds.d.items()})
