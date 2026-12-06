"""action_in_context (opt-in): encoder sees the actions that produced the context patches."""
from __future__ import annotations

import numpy as np
import torch

from benchmarks.envs import make_env
from zemlya import Zemlya, ZemlyaConfig


def _cfg(**kw):
    return ZemlyaConfig.preset("nano", context_len=128, max_horizon_patches=4, channels=3, action_dim=2, **kw)


def test_default_has_no_extra_params_and_ignores_ctx_actions():
    m = Zemlya(_cfg()).eval()
    assert m.encoder.act_embed is None
    ctx, ca = torch.randn(2, 128, 3), torch.randn(2, 4, 2)
    z0, _ = m.encode(ctx)
    z1, _ = m.encode(ctx, ctx_actions=ca)
    assert torch.equal(z0, z1)


def test_ctx_actions_change_latents_and_flow_to_losses():
    torch.manual_seed(0)
    m = Zemlya(_cfg(action_in_context=True, world_model="stepwise")).train()
    # zero-init output bias/weights give a nonzero effect only after training; perturb to test the path
    torch.nn.init.normal_(m.encoder.act_embed[2].weight, std=0.1)
    ctx, ca = torch.randn(2, 128, 3), torch.randn(2, 4, 2)
    z0, _ = m.encode(ctx)
    z1, _ = m.encode(ctx, ctx_actions=ca)
    assert not torch.allclose(z0, z1)
    b = {"context": ctx, "future": torch.randn(2, 128, 3), "actions": torch.rand(2, 4, 2) * 2 - 1,
         "rewards": torch.randn(2, 4), "context_actions": ca}
    loss, _ = m(b)
    loss.backward()
    assert m.encoder.act_embed[0].weight.grad is not None and m.encoder.act_embed[0].weight.grad.abs().sum() > 0
    m.eval()
    d = m.decide(ctx, mode="policy", horizon_patches=4, ctx_actions=ca)
    assert d["plan"].shape == (2, 4, 2)
    d = m.decide(ctx, mode="plan", horizon_patches=2, num_samples=8, iters=1, ctx_actions=ca)
    assert d["plan"].shape == (2, 2, 2)
    d = m.decide(ctx, mode="auto", uncertainty_threshold=-1.0, horizon_patches=2, num_samples=8, iters=1, ctx_actions=ca)
    assert d["plan"].shape == (2, 2, 2)


def test_env_action_history_matches_dataset_and_eval():
    env = make_env("nonlinear", 32)
    ds = env.make_dataset(6, 128, 3, seed=3, context_actions=True)
    assert ds.d["context_actions"].shape == (6, 4, 2)
    assert "context_actions" not in make_env("nonlinear", 32).make_dataset(6, 128, 3, seed=3).d
    # default dataset content is unchanged by the history bookkeeping
    a = make_env("nonlinear", 32).make_dataset(6, 128, 3, seed=3)
    assert torch.equal(a.d["future"], ds.d["future"]) and torch.equal(a.d["actions"], ds.d["actions"])
    # closed loop: the history after a step ends with the executed (clipped) action
    e = make_env("nonlinear", 32)
    e.reset(5, 0, 128, 0.0)
    u = np.full((5, 2), 2.0)
    e.step(u)
    h = e.obs_actions(128)
    assert h.shape == (5, 4, 2) and torch.allclose(h[:, -1], torch.ones(5, 2))
    # history in the dataset == history the closed-loop env reports at the same point
    e.reset(6, 3, 128, 0.0)
    assert torch.allclose(e.obs_actions(128), ds.d["context_actions"])
