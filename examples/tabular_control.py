"""Toy tabular control: CSV logs -> windowed dataset -> a few training steps -> policy check.

    OMP_NUM_THREADS=2 python examples/tabular_control.py --out runs/tabular_example --steps 3

The CSV has one row per time step: ``episode, t, temp, humidity, heater, reward`` (humidity has
sensor dropouts, marked NaN). ``--npz`` does not infer channel counts, so the run uses a JSON config
with ``channels=2`` (temp, humidity) and ``action_dim=1`` (heater).
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import torch

from zemlya import ZemlyaConfig
from zemlya.data import from_csv
from zemlya.inference import load
from zemlya.train import main as train


def make_toy_csv(path: str, episodes: int = 8, length: int = 300, seed: int = 0) -> str:
    """Noisy thermostat logs: the logged heater is a noisy proportional controller on temperature."""
    rng = np.random.default_rng(seed)
    rows = []
    for ep in range(episodes):
        temp, humidity = rng.normal(20.0, 1.0), rng.normal(50.0, 5.0)
        for t in range(length):
            heater = float(np.clip(0.5 * (21.0 - temp) + rng.normal(0, 0.2), -1.0, 1.0))
            temp = 0.97 * temp + 0.15 * heater + 0.05 * np.sin(2 * np.pi * t / 96) + rng.normal(0, 0.05)
            humidity = 0.98 * humidity + 0.1 * rng.normal(0, 1)
            rows.append(
                {
                    "episode": ep,
                    "t": t,
                    "temp": temp,
                    "humidity": np.nan if rng.random() < 0.003 else humidity,  # sensor dropouts
                    "heater": heater,
                    "reward": -abs(temp - 21.0),
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="runs/tabular_example")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--context-len", type=int, default=64)
    ap.add_argument("--horizon-patches", type=int, default=2)
    ap.add_argument("--eval-windows", type=int, default=16)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    csv_path = make_toy_csv(os.path.join(args.out, "logs.csv"))
    ds = from_csv(
        csv_path,
        ["temp", "humidity"],
        action_cols="heater",
        reward_col="reward",
        time_col="t",
        id_col="episode",
        context_len=args.context_len,
        horizon_patches=args.horizon_patches,
        patch_len=32,
        standardize=True,
    )
    print(
        "windows:",
        ds.meta["n_windows"],
        "episodes:",
        ds.meta["n_episodes"],
        "padded:",
        ds.meta["n_padded"],
        "dropped (NaN):",
        ds.meta["n_dropped_nan"],
    )
    npz = ds.to_npz(os.path.join(args.out, "windows.npz"))

    cfg = ZemlyaConfig.preset("nano", channels=2, action_dim=1, context_len=args.context_len)
    cfg_path = os.path.join(args.out, "config.json")
    cfg.to_json(cfg_path)
    run_dir = os.path.join(args.out, "run")
    train(
        [
            "--config",
            cfg_path,
            "--npz",
            npz,
            "--steps",
            str(args.steps),
            "--batch-size",
            "4",
            "--horizon-patches",
            str(args.horizon_patches),
            "--out",
            run_dir,
            "--log-every",
            "1",
        ]
    )

    # Evaluate: policy action for the first future patch vs the logged heater, on the first windows.
    model = load(os.path.join(run_dir, "zemlya.pt"))
    n = min(args.eval_windows, len(ds))
    batch = [ds[i] for i in range(n)]
    ctx = torch.stack([b["context"] for b in batch])
    mask = torch.stack([b["context_mask"] for b in batch])
    logged = torch.stack([b["actions"][0] for b in batch])
    with torch.no_grad():
        pred = model.decide(ctx, mask, mode="policy", horizon_patches=args.horizon_patches)["action"]
    mae = (pred - logged).abs().mean().item()
    print(
        f"policy vs logged heater over {n} windows: MAE {mae:.3f} "
        "(a few training steps only: this checks the pipeline, not the controller)"
    )


if __name__ == "__main__":
    main()
