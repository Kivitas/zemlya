"""Vectorized closed-loop benchmark environments (numpy), one shared interface.

    env = make_env("linear", patch_len=32)
    hist = env.reset(n, seed, warm_steps, shock)   # (n, 1+steps, C) history logged under a noisy feedback policy
    o = env.obs(T)                                 # (n, T, C) float32 torch tensor (last T states)
    cost = env.step(action)                        # action (n, A) in [-1, 1] -> per-episode cost (n,), one patch

Sub-patch actions (``make_env(..., k=4)``, k | patch_len, no delay): ``step`` also takes (n, k, A) (piecewise constant over
patch_len/k steps) or a callable ``f(x)->(n, A)`` re-evaluated every patch_len/k steps (closed loop); the logged
behaviour policy then re-decides every patch_len/k steps and datasets have actions (N, H*k, A). k=1 is unchanged.

Process noise comes from an rng that no policy touches, so a given (n, seed) replays the *same*
episodes for every policy (paired evaluation). Tasks: linear, nonlinear, delayed, forecast."""
from __future__ import annotations

import numpy as np
import torch

from zemlya.data import ArrayDataset


class Env:
    name, C, A = "base", 1, 1
    delay = 0          # action delay in patches
    horizon = 2        # default planning horizon (patches) for evaluation
    act_pen = 0.0      # cost += act_pen * mean(u^2)

    def __init__(self, patch_len: int = 32, k: int = 1):
        assert k >= 1 and patch_len % k == 0 and (k == 1 or self.delay == 0), "k must divide patch_len; no delay for k>1"
        self.P, self.k = patch_len, k

    # ---- subclass hooks -------------------------------------------------------------------
    def _setup(self, r, n):
        """Draw per-episode parameters: B (n,A,C) action gain, gain/expl (n,1), season amp/per/ph (n,C), w (C,)."""
        raise NotImplementedError

    def _f(self, x, u, t):
        raise NotImplementedError

    def _x0(self, r):
        return r.normal(0, 1, (self.n, self.C))

    def _season(self, t):
        return self.amp * np.sin(2 * np.pi * t / self.per + self.ph)

    # ---- shared machinery -----------------------------------------------------------------
    def reset(self, n, seed=0, warm_steps=512, shock=0.0):
        r = np.random.default_rng([seed, 0])
        self.n, self.t, self.r, self.br = n, 0, np.random.default_rng([seed, 1]), np.random.default_rng([seed, 2])
        self.w = np.ones(self.C)
        self._setup(r, n)
        self.q = [np.zeros((n, self.A)) for _ in range(self.delay)]
        self.hu = []                                             # executed actions per patch, each (n,k,A) (action history)
        self.x = [self._x0(r)]
        for _ in range(warm_steps // self.P):                    # logged history under the behaviour policy
            self._behave()
        self.x[-1] = self.x[-1] + shock * r.normal(0, 1, (n, self.C))   # disturbance at decision time
        return np.stack(self.x, 1).astype(np.float32)

    def behaviour(self, x):
        """Noisy proportional feedback: u = -gain * (B x)/|B| + expl * noise, clipped."""
        g = np.einsum("nc,nac->na", x, self.B) / (np.sqrt((self.B ** 2).sum(-1)) + 1e-6)
        return np.clip(-self.gain * g + self.expl * self.br.normal(0, 1, (self.n, self.A)), -1, 1)

    def _behave(self, er=None, random_frac=0.0):
        """One patch under the (optionally random-mixed) behaviour policy -> (actions (n,A) | (n,k,A), cost (n,))."""
        def pick():
            u = self.behaviour(self.x[-1])
            if er is not None:
                use = er.random((self.n, 1)) < random_frac
                u = np.where(use, er.uniform(-1, 1, (self.n, self.A)), u)
            return u
        if self.k == 1:
            u = pick()
            return u, self._run(u)
        s, us = len(self.x), []
        for _ in range(self.k):
            u = np.clip(pick(), -1, 1)
            us.append(u)
            for _ in range(self.P // self.k):
                self.x.append(self._f(self.x[-1], u, self.t))
                self.t += 1
        us = np.stack(us, 1)
        self.hu.append(us)
        xs = np.array(self.x[s:])
        return us, (self.w * xs ** 2).mean((0, 2)) + self.act_pen * (us ** 2).mean((1, 2))

    def _run_sub(self, u):
        """k > 1 execution: u (n,k,A) piecewise constant, or a callable x -> (n,A) re-evaluated every P/k steps."""
        s, us = len(self.x), []
        for j in range(self.k):
            uj = u(self.x[-1]) if callable(u) else u[:, j]
            uj = np.clip(np.asarray(uj, dtype=np.float64).reshape(self.n, self.A), -1, 1)
            us.append(uj)
            for _ in range(self.P // self.k):
                self.x.append(self._f(self.x[-1], uj, self.t))
                self.t += 1
        us = np.stack(us, 1)
        self.hu.append(us)
        xs = np.array(self.x[s:])
        return (self.w * xs ** 2).mean((0, 2)) + self.act_pen * (us ** 2).mean((1, 2))

    def _run(self, u):
        if self.k > 1:
            return self._run_sub(u)
        u = np.clip(np.asarray(u, dtype=np.float64).reshape(self.n, self.A), -1, 1)
        u_eff = u
        self.hu.append(u[:, None])
        if self.delay:
            self.q.append(u)
            u_eff = self.q.pop(0)
        s = len(self.x)
        for _ in range(self.P):
            self.x.append(self._f(self.x[-1], u_eff, self.t))
            self.t += 1
        xs = np.array(self.x[s:])                                 # (P,n,C)
        return (self.w * xs ** 2).mean((0, 2)) + self.act_pen * (u ** 2).mean(1)

    def obs(self, T):
        return torch.tensor(np.stack(self.x[-T:], 1), dtype=torch.float32)

    def obs_actions(self, T):
        """(n, T/P*k, A) float32 tensor: the actions that produced the last T/P patches of ``obs(T)`` (action history,
        for models with ``cfg.action_in_context``; zeros where the history is shorter than T)."""
        N = T // self.P
        h = self.hu[-N:]
        a = np.concatenate(h, 1) if h else np.zeros((self.n, 0, self.A))
        pad = N * self.k - a.shape[1]
        if pad > 0:
            a = np.concatenate([np.zeros((self.n, pad, self.A)), a], 1)
        return torch.tensor(a, dtype=torch.float32)

    def step(self, action):
        return self._run(action)

    def make_dataset(self, size, context_len, horizon_patches, patch_len=None, seed=0, random_frac=0.0,
                     context_actions=False):
        """Logged trajectories as a torch Dataset (keys: context, future, actions, rewards[=-cost per patch]).

        ``random_frac`` (explore option, default 0 = unchanged): per (episode, patch), with this probability the
        logged action is uniform in [-1, 1] independent of the state, so actions are not confounded with state.

        ``context_actions`` (default False = unchanged): also store the warm-up actions that produced the context patches
        (key ``context_actions``, (N, context_len/P*k, A)) for models with ``action_in_context``."""
        assert patch_len in (None, self.P), "patch_len must match the env's patch_len"
        self.reset(size, seed, context_len)
        ctx, acts, rew = self.obs(context_len).numpy(), [], []
        ctx_acts = self.obs_actions(context_len).numpy() if context_actions else None
        start = len(self.x)
        er = np.random.default_rng([seed, 3]) if random_frac > 0 else None   # separate stream: default data unchanged
        for _ in range(horizon_patches):
            u, cost = self._behave(er, random_frac)
            acts.append(u[:, None] if self.k == 1 else u)
            rew.append(-cost)
        fut = np.stack(self.x[start:], 1).astype(np.float32)
        extra = {} if ctx_acts is None else {"context_actions": ctx_acts}
        return ArrayDataset(context=ctx, future=fut, actions=np.concatenate(acts, 1).astype(np.float32),
                            rewards=np.stack(rew, 1).astype(np.float32), **extra)


class Linear(Env):
    """x' = a x + b u + 0.05 season + 0.03 noise ; cost = mean x^2   (the original regulation task)."""
    name = "linear"

    def _setup(self, r, n):
        self.a, b = r.uniform(0.9, 0.99, (n, 1)), r.uniform(0.01, 0.04, n)
        self.B = b[:, None, None]
        self.amp, self.per, self.ph = r.uniform(0.1, 0.6, (n, 1)), r.uniform(16, 96, (n, 1)), r.uniform(0, 6.28, (n, 1))
        self.gain, self.expl = r.uniform(0.3, 1.2, (n, 1)), r.uniform(0.0, 0.5, (n, 1))

    def _f(self, x, u, t):
        return self.a * x + u * self.B[:, :, 0] + 0.05 * self._season(t) + 0.03 * self.r.normal(0, 1, x.shape)


class Nonlinear(Env):
    """3 coupled states, 2 saturating actuators, cubic damping, quadratic cost (state + 0.05 u^2)."""
    name, C, A, act_pen = "nonlinear", 3, 2, 0.05

    def _setup(self, r, n):
        self.a = r.uniform(0.92, 0.98, (n, 3))
        self.B = r.uniform(0.02, 0.06, (n, 2, 3)) * r.choice([-1, 1], (n, 2, 3))
        self.coup = r.uniform(0.02, 0.06, (n, 1))
        self.amp, self.per, self.ph = r.uniform(0.1, 0.6, (n, 3)), r.uniform(16, 96, (n, 3)), r.uniform(0, 6.28, (n, 3))
        self.gain, self.expl = r.uniform(0.3, 1.0, (n, 1)), r.uniform(0.0, 0.4, (n, 1))
        self.w = np.array([1.0, 0.5, 0.25])

    def _f(self, x, u, t):
        return (self.a * x + self.coup * np.roll(np.tanh(2 * x), 1, axis=1) - 0.01 * x ** 3
                + np.einsum("na,nac->nc", np.tanh(2 * u), self.B)
                + 0.05 * self._season(t) + 0.03 * self.r.normal(0, 1, x.shape))


class Delayed(Linear):
    """Linear plant whose actuator has a 2-patch delay: an action only shows up in the state (hence the
    reward) 2+ patches later, so a 1-2 patch horizon cannot see its effect. Tests the value head."""
    name, delay, horizon = "delayed", 2, 4

    def _setup(self, r, n):
        super()._setup(r, n)
        self.a, self.B = r.uniform(0.97, 0.995, (n, 1)), r.uniform(0.02, 0.05, n)[:, None, None]
        self.gain = r.uniform(0.1, 0.4, (n, 1))


class Forecast(Env):
    """No control: two seasonalities + slow trend + AR(1) noise. Used for forecasting metrics only."""
    name, horizon = "forecast", 4

    def __init__(self, patch_len=32, channels=1):
        super().__init__(patch_len)
        self.C = channels

    def _setup(self, r, n):
        C = self.C
        self.amp, self.per, self.ph = r.uniform(0.5, 1.5, (n, C)), r.uniform(24, 128, (n, C)), r.uniform(0, 6.28, (n, C))
        self.amp2, self.per2, self.ph2 = r.uniform(0.1, 0.6, (n, C)), r.uniform(8, 24, (n, C)), r.uniform(0, 6.28, (n, C))
        self.slope = r.normal(0, 1e-3, (n, C))
        self.B, self.gain, self.expl = np.zeros((n, 1, C)), 0.0, 0.0

    def _season(self, t):
        return (self.amp * np.sin(2 * np.pi * t / self.per + self.ph)
                + self.amp2 * np.sin(2 * np.pi * t / self.per2 + self.ph2) + self.slope * t)

    def _x0(self, r):
        return self._season(0) + 0.2 * r.normal(0, 1, (self.n, self.C))

    def behaviour(self, x):
        return np.zeros((self.n, self.A))

    def _f(self, x, u, t):
        e = x - self._season(t)
        return self._season(t + 1) + 0.8 * e + 0.1 * self.r.normal(0, 1, x.shape)

    def _run(self, u):
        super()._run(u)
        return np.zeros(self.n)


TASKS = {"linear": Linear, "nonlinear": Nonlinear, "delayed": Delayed, "forecast": Forecast}


def make_env(task: str, patch_len: int = 32, channels: int = 1, k: int = 1) -> Env:
    if task not in TASKS:
        raise KeyError(f"unknown task {task!r}; choose from {list(TASKS)}")
    if task == "forecast":
        return Forecast(patch_len, channels)
    return TASKS[task](patch_len, k) if k > 1 else TASKS[task](patch_len)
