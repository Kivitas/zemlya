"""Phase 3.1 / 3.2 / 3.3: decision latent routing, imagination critic, two-hot critic."""
from __future__ import annotations

import pytest
import torch

from zemlya import Zemlya, ZemlyaConfig
from zemlya.data import SyntheticControlDataset
from zemlya.heads.critic import twohot
from zemlya.objectives.rl import symexp, symlog


def _cfg(**kw):
    return ZemlyaConfig.preset("nano", context_len=64, max_horizon_patches=2, **kw)


def _batch(cfg, B=2, H=2):
    ds = SyntheticControlDataset(B, cfg.context_len, H, cfg.patch_len, cfg.channels, cfg.action_dim, seed=1)
    return {k: torch.stack([ds[i][k] for i in range(B)]) for k in ds[0]}


def _grads(model, batch):
    torch.manual_seed(0)
    model.zero_grad(set_to_none=True)
    loss, m = model(batch)
    assert torch.isfinite(loss)
    loss.backward()
    return m


def _has_grad(mod):
    return any(p.grad is not None and p.grad.abs().sum() > 0 for p in mod.parameters())


def _critic_only_loss(model, batch, key):
    """Gradient of the decision losses alone (reward+value) into encoder/predictor."""
    cfg = model.cfg
    old = (cfg.w_latent, cfg.w_var, cfg.w_cov, cfg.w_sigreg, cfg.w_forecast, cfg.w_policy)
    cfg.w_latent = cfg.w_var = cfg.w_cov = cfg.w_sigreg = cfg.w_forecast = cfg.w_policy = 0.0
    try:
        _grads(model, batch)
    finally:
        (cfg.w_latent, cfg.w_var, cfg.w_cov, cfg.w_sigreg, cfg.w_forecast, cfg.w_policy) = old


@pytest.mark.parametrize("mode,enc,pred", [("detach", False, False), ("predictor", False, True),
                                           ("full", True, True)])
def test_decision_latent_routing(mode, enc, pred):
    cfg = _cfg(decision_latent=mode)
    model = Zemlya(cfg)
    _critic_only_loss(model, _batch(cfg), mode)
    assert _has_grad(model.encoder) == enc
    assert _has_grad(model.predictor) == pred
    assert _has_grad(model.critic)


def test_branch_routing_and_scale():
    cfg = _cfg(decision_latent="branch", decision_grad_scale=1.0)
    model = Zemlya(cfg)
    # perturb the zero-init output so the adapter passes gradient upstream
    torch.nn.init.normal_(model.critic.adapter[-1].weight, std=0.05)
    batch = _batch(cfg)
    _critic_only_loss(model, batch, "branch")
    assert not _has_grad(model.encoder)
    assert _has_grad(model.predictor) and _has_grad(model.critic.adapter)
    g1 = sum(p.grad.norm() ** 2 for p in model.predictor.parameters() if p.grad is not None).sqrt()
    model.cfg.decision_grad_scale = 0.0
    model.critic.grad_scale = 0.0
    _critic_only_loss(model, batch, "branch")
    assert not _has_grad(model.predictor) and g1 > 0
    # full loss: JEPA grads still reach the encoder
    model.critic.grad_scale = 0.5
    _grads(model, batch)
    assert _has_grad(model.encoder)


def test_branch_initially_identity_and_defaults_unchanged():
    torch.manual_seed(0)
    cfg_b = _cfg(decision_latent="branch")
    mb = Zemlya(cfg_b)
    z = torch.randn(2, 3, cfg_b.d_model)
    assert torch.equal(mb.critic.decision_latent(z), z)


def test_decode_detach_legacy_mapping():
    assert _cfg().decision_latent == "detach"
    assert _cfg(decode_detach=False).decision_latent == "full"
    d = _cfg().to_dict()
    for k in ("decision_latent", "decision_grad_scale", "critic_dist", "critic_bins", "imagination_weight",
              "imagination_start_step", "critic_ema", "decision_hidden", "imagination_ret_decay"):
        d.pop(k)
    cfg = ZemlyaConfig.from_dict(d)           # old config without any new key
    assert cfg.decision_latent == "detach" and cfg.critic_dist == "scalar" and cfg.imagination_weight == 0.0
    d["decode_detach"] = False
    assert ZemlyaConfig.from_dict(d).decision_latent == "full"


def test_twohot_roundtrip_and_decode():
    cfg = _cfg(critic_dist="twohot")
    critic = Zemlya(cfg).critic
    x = torch.linspace(-7.9, 7.9, 101)
    th = twohot(x, critic.bins)
    assert torch.allclose(th.sum(-1), torch.ones(101), atol=1e-6)
    assert ((th > 0).sum(-1) <= 2).all()
    dec = (th * critic.bins).sum(-1)
    assert (dec - x).abs().max() < 1e-3
    r = torch.tensor([-1000.0, -3.0, 0.0, 0.7, 25.0, 2500.0])
    back = symexp(critic.decode(torch.log(critic.encode_targets(symlog(r)) + 1e-30)))
    assert torch.allclose(back, r, rtol=2e-3, atol=2e-3)


def test_twohot_critic_shapes_init_and_training():
    cfg = _cfg(critic_dist="twohot", critic_bins=41)
    model = Zemlya(cfg)
    z, a = torch.randn(2, 3, cfg.d_model), torch.randn(2, 3, cfg.action_dim)
    K = cfg.critic_ensemble
    assert model.critic.reward(z, a).shape == (K, 2, 3) and model.critic.value(z).shape == (K, 2, 3)
    assert model.critic.reward_logits(z, a).shape == (K, 2, 3, 41)
    assert model.critic.value(z).abs().max() < 1e-5            # ~0 at init
    batch = _batch(cfg)
    m = _grads(model, batch)
    assert torch.isfinite(m["reward"]) and torch.isfinite(m["value"])
    assert _has_grad(model.critic)
    # scoring works unchanged
    z_ctx, _ = model.encode(batch["context"])
    s = model.score(z_ctx, batch["actions"])
    assert s.shape == (2,) and torch.isfinite(s).all()


def test_imagination_step_and_gating():
    cfg = _cfg(imagination_weight=0.5, imagination_start_step=3, critic_ema=0.9, decision_latent="branch")
    model = Zemlya(cfg)
    batch = _batch(cfg)
    model.set_step(0)
    _, m0 = model(batch)
    assert "imag_value" not in m0
    model.set_step(5)
    m = _grads(model, batch)
    assert torch.isfinite(m["imag_value"]) and "value" in m          # hindsight loss kept
    assert all(not p.requires_grad for p in model.critic.val_target.parameters())
    before = [p.clone() for p in model.critic.val_target.parameters()]
    with torch.no_grad():
        for p in model.critic.val.parameters():
            p.add_(0.1)
    model.update_target(0.99)
    assert any(not torch.equal(b, p) for b, p in zip(before, model.critic.val_target.parameters()))
    assert model.ret_scale.item() > 0


def test_imagination_no_encoder_grad_alone():
    cfg = _cfg(imagination_weight=1.0, imagination_start_step=0, critic_dist="twohot")
    model = Zemlya(cfg)
    batch = _batch(cfg)
    cfg.w_latent = cfg.w_var = cfg.w_cov = cfg.w_forecast = cfg.w_reward = cfg.w_value = cfg.w_policy = 0.0
    m = _grads(model, batch)
    assert torch.isfinite(m["imag_value"])
    assert not _has_grad(model.encoder) and not _has_grad(model.predictor) and _has_grad(model.critic)


def test_defaults_are_off():
    cfg = _cfg()
    assert (cfg.decision_latent, cfg.critic_dist, cfg.imagination_weight) == ("detach", "scalar", 0.0)
    model = Zemlya(cfg)
    assert model.critic.adapter is None and model.critic.val_target is None
    assert "ret_scale" not in model.state_dict()
