"""Why the nonlinear task needs action history: B and -B episodes have identical state histories."""
from __future__ import annotations

import numpy as np

from benchmarks.envs import make_env


class _NegNoise:
    def __init__(self, g):
        self.g = g

    def normal(self, *a, **k):
        return -self.g.normal(*a, **k)


def _history(flip: bool, n: int = 64):
    e = make_env("nonlinear", 32)
    r = np.random.default_rng([0, 0])
    e.n, e.t, e.r, e.br = n, 0, np.random.default_rng([0, 1]), np.random.default_rng([0, 2])
    e.w = np.ones(3)
    e._setup(r, n)
    e.q, e.hu, e.x = [], [], [e._x0(r)]
    if flip:                      # actuator sign flipped; exploration noise is symmetric so its sign flip is equally likely
        e.B = -e.B
        e.br = _NegNoise(e.br)
    for _ in range(4):
        e._behave()
    return np.stack(e.x, 1), e.hu


def test_actuator_sign_is_invisible_in_states_but_not_in_actions():
    (x0, u0), (x1, u1) = _history(False), _history(True)
    assert np.abs(x0 - x1).max() < 1e-9                    # states identical -> sign unrecoverable from a state-only context
    assert all(np.abs(a + b).max() < 1e-9 and np.abs(a).max() > 0 for a, b in zip(u0, u1))   # the logged actions differ
