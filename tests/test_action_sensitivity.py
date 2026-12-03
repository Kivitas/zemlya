"""Action-sensitivity features (action_cond, w_inverse, w_contrast, explore data): default-off neutrality + behaviour."""
from __future__ import annotations

import numpy as np
import torch

from benchmarks.envs import make_env
from zemlya import Zemlya, ZemlyaConfig
from zemlya.data import SyntheticControlDataset


def _cfg(**kw):
    return ZemlyaConfig.preset("nano", context_len=128, max_horizon_patches=4, **kw)


def _batch(cfg, B=4, H=4):
    ds = SyntheticControlDataset(B, cfg.context_len, H, cfg.patch_len, cfg.channels, cfg.action_dim, seed=1)
    return {k: torch.stack([ds[i][k] for i in range(B)]) for k in ds[0]}


def test_defaults_add_no_parameters():
    torch.manual_seed(0)
    m0 = Zemlya(_cfg())
    assert m0.inverse_head is None and m0.predictor.film is None
    torch.manual_seed(0)
    m1 = Zemlya(_cfg(action_cond="film", w_inverse=1.0, w_contrast=1.0))
    assert m1.inverse_head is not None and m1.predictor.film is not None
    # shared parameters initialise identically (new modules are created last)
    sd0, sd1 = m0.state_dict(), m1.state_dict()
    for k in sd0:
        assert torch.equal(sd0[k], sd1[k]), k


def test_film_zero_init_is_action_agnostic_then_sensitive():
    torch.manual_seed(0)
    cfg = _cfg(action_cond="film")
    m = Zemlya(cfg).eval()
    z = torch.randn(2, 4, cfg.d_model)
    a1, a2 = torch.zeros(2, 4, 1), torch.ones(2, 4, 1)
    with torch.no_grad():
        assert torch.allclose(m.predictor(z, a1), m.predictor(z, a2), atol=1e-6)
        for f in m.predictor.film:
            torch.nn.init.normal_(f.weight, std=0.05)
        assert (m.predictor(z, a1) - m.predictor(z, a2)).abs().max() > 1e-4


def test_inverse_and_contrast_losses_backprop_without_encoder_grad_from_inverse():
    torch.manual_seed(0)
    cfg = _cfg(action_cond="film_token", w_inverse=1.0, w_contrast=1.0)
    m = Zemlya(cfg)
    loss, mets = m(_batch(cfg))
    assert torch.isfinite(loss) and "inverse" in mets and "contrast" in mets
    loss.backward()
    assert m.inverse_head.net[0].weight.grad.abs().sum() > 0
    assert m.predictor.film[0].weight.grad.abs().sum() > 0
    # inverse loss alone must reach the predictor but not the encoder
    m.zero_grad()
    cfg2 = _cfg(w_inverse=1.0, w_latent=0.0, w_var=0.0, w_cov=0.0, w_forecast=0.0, w_reward=0.0, w_value=0.0,
                w_policy=0.0)
    m2 = Zemlya(cfg2)
    _, mets2 = m2(_batch(cfg2))
    mets2["inverse"].backward()
    assert m2.predictor.out_proj.weight.grad.abs().sum() > 0
    assert all(p.grad is None or p.grad.abs().sum() == 0 for p in m2.encoder.parameters())


def test_explore_data():
    env = make_env("linear")
    d0 = env.make_dataset(16, 128, 4, 32, seed=3)
    d0b = make_env("linear").make_dataset(16, 128, 4, 32, seed=3, random_frac=0.0)
    d1 = make_env("linear").make_dataset(16, 128, 4, 32, seed=3, random_frac=1.0)
    assert np.array_equal(d0.d["actions"].numpy(), d0b.d["actions"].numpy())
    assert np.array_equal(d0.d["context"].numpy(), d1.d["context"].numpy())
    assert not np.array_equal(d0.d["actions"].numpy(), d1.d["actions"].numpy())
    assert d1.d["actions"].abs().max() <= 1.0


def test_action_sensitivity_metric_runs():
    from benchmarks.action_sensitivity import action_sensitivity
    cfg = ZemlyaConfig.preset("nano", context_len=128, channels=1, action_dim=1)
    res = action_sensitivity(Zemlya(cfg).eval(), "linear", n=4, n_noise=1, n_rand=1, cont=4)
    assert set(res) >= {"action_effect_cosine", "spearman_score"}
