"""Thin entry point so ``python -m zemlya.train`` keeps working (implementation: zemlya.training.loop)."""
from .training.loop import main

__all__ = ["main"]

if __name__ == "__main__":
    main()
