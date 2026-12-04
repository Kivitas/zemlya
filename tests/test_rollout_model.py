"""Step-wise latent dynamics (world_model="stepwise")."""
import torch

from zemlya import Zemlya, ZemlyaConfig
from zemlya.data import SyntheticControlDataset


def _cfg(**kw):
    return ZemlyaConfig.preset("nano", context_len=128, max_horizon_patches=4, world_model="stepwise", **kw)


def _batch(cfg, B=3, H=4):
    ds = SyntheticControlDataset(B, cfg.context_len, H, cfg.patch_len, cfg.channels, cfg.action_dim, seed=1)
    return {k: torch.stack([ds[i][k] for i in range(B)]) for k in ds[0]}


def test_default_is_oneshot():
    assert ZemlyaConfig().world_model == "oneshot"


def test_interface_and_long_horizon():
    torch.manual_seed(0)
    m = Zemlya(_cfg()).eval()
    ctx = torch.randn(2, 128, 1)
    z, _ = m.encode(ctx)
    a = torch.randn(2, 4, 1)
    assert m.imagine(z, a).shape == (2, 4, m.cfg.d_model)
    assert m.score(z, a).shape == (2,)
    a12 = torch.randn(2, 12, 1)
    assert m.score(z, a12, long=True).shape == (2,)
    assert m.forecast(ctx, 12 * 32, actions=a12).shape[1] == 12 * 32


def test_first_step_and_causality():
    torch.manual_seed(0)
    m = Zemlya(_cfg()).eval()
    z = torch.randn(2, 4, m.cfg.d_model)
    a = torch.randn(2, 4, 1)
    p = m.predictor
    for prm in p.parameters():            # make the action path non-trivial
        prm.data += 0.05 * torch.randn_like(prm)
    full = p(z, a)
    # free-running step h depends only on actions <= h
    a2 = a.clone()
    a2[:, 3] += 1.0
    assert torch.allclose(p(z, a2)[:, :3], full[:, :3], atol=1e-5)
    assert not torch.allclose(p(z, a2)[:, 3], full[:, 3], atol=1e-5)
    # teacher forcing with the model's own previous predictions reproduces the free-running rollout
    tf = p.teacher_forced(z, a, full[:, :-1])
    assert torch.allclose(tf, full, atol=1e-4)


def test_training_step_finite_and_grads():
    torch.manual_seed(0)
    cfg = _cfg()
    m = Zemlya(cfg)
    loss, mets = m(_batch(cfg))
    assert torch.isfinite(loss) and "latent_tf" in mets and "latent" in mets
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in m.predictor.parameters() if p.grad is not None)
    assert m.predictor.action_mlp[0].weight.grad.abs().sum() > 0


def test_param_budget_not_larger_than_oneshot():
    n_step = Zemlya(_cfg()).param_counts()["deployable"]
    n_one = Zemlya(ZemlyaConfig.preset("nano", context_len=128, max_horizon_patches=4)).param_counts()["deployable"]
    assert n_step <= 1.05 * n_one


def test_value_slow_target_flag():
    torch.manual_seed(0)
    cfg = _cfg(value_slow_target=True)
    m = Zemlya(cfg)
    assert m.critic.val_target is not None
    loss, _ = m(_batch(cfg))
    assert torch.isfinite(loss)
    assert Zemlya(_cfg()).critic.val_target is None
