"""Closed-loop check on the synthetic regulation task: does deciding beat doing nothing / random?
   python scripts/eval_control.py --ckpt runs/zemlya/zemlya.pt [--episodes 64 --steps 6 --shock 2.0 ...]
Thin wrapper over benchmarks/evaluate.py (linear task, one seed=7); see `python -m benchmarks.evaluate -h`."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from benchmarks.evaluate import main  # noqa: E402

if __name__ == "__main__":
    main(["--tasks", "linear", "--seeds", "1", "--seed0", "7"] + sys.argv[1:])
