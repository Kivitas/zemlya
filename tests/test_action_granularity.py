"""Plan 3.5: finer action granularity (cfg.actions_per_patch = k). Actions are (B, H*k, A)."""
import numpy as np
import pytest
import torch

from zemlya import Zemlya, ZemlyaConfig
from zemlya.data.synthetic import SyntheticControlDataset
from zemlya.world.actions import fold, unfold
from zemlya.world.rollout import rollout_latents


def _cfg(k=1, wm="oneshot", **kw):
    return ZemlyaConfig.preset("nano", context_len=64, max_horizon_patches=3, channels=1, action_dim=2,
                               actions_per_patch=k, world_model=wm, **kw)


def _model(k=1, wm="oneshot", seed=0, **kw):
    torch.manual_seed(seed)
    return Zemlya(_cfg(k, wm, **kw)).eval()


def test_config_validation():
    assert ZemlyaConfig().actions_per_patch == 1
    with pytest.raises(AssertionError):
        ZemlyaConfig(actions_per_patch=3)          # does not divide patch_len=32
    with pytest.raises(AssertionError):
        ZemlyaConfig(actions_per_patch=0)


def test_fold_roundtrip():
    a = torch.randn(3, 8, 2)
    assert fold(a, 1) is a
    f = fold(a, 4)
    assert f.shape == (3, 2, 8)
    assert torch.equal(f[:, 1, :2], a[:, 4]) and torch.equal(unfold(f, 4), a)


@pytest.mark.parametrize("wm", ["oneshot", "stepwise"])
def test_k1_equivalence(wm):
    """Explicit k=1 is the default: same parameters (names, shapes, values), same outputs."""
    torch.manual_seed(0)
    d = Zemlya(ZemlyaConfig.preset("nano", context_len=64, max_horizon_patches=3, channels=1, action_dim=2,
                                       world_model=wm)).eval()
    e = _model(1, wm)
    assert d.state_dict().keys() == e.state_dict().keys()
    for (n, a), b in zip(d.state_dict().items(), e.state_dict().values()):
        assert a.shape == b.shape and torch.equal(a, b), n
    ctx, act = torch.randn(2, 64, 1), torch.rand(2, 2, 2) * 2 - 1
    assert torch.equal(d.forecast(ctx, 64, act), e.forecast(ctx, 64, act))
    g = lambda: torch.Generator().manual_seed(1)  # noqa: E731
    od = d.decide(ctx, mode="plan", horizon_patches=2, num_samples=8, iters=2, generator=g())
    oe = e.decide(ctx, mode="plan", horizon_patches=2, num_samples=8, iters=2, generator=g())
    assert torch.equal(od["plan"], oe["plan"]) and od["plan"].shape == (2, 2, 2)


@pytest.mark.parametrize("k", [1, 2, 4])
@pytest.mark.parametrize("wm", ["oneshot", "stepwise"])
def test_shapes_and_action_sensitivity(k, wm):
    m = _model(k, wm)
    ctx = torch.randn(2, 64, 1)
    z, _, pm = m.encode(ctx, None, return_mask=True)
    a = torch.rand(2, 3 * k, 2) * 2 - 1
    zh = m.imagine(z, a, pm)
    assert zh.shape == (2, 3, m.cfg.d_model)
    # every sub-step action matters: perturbing only the last sub-step of patch 0 changes patch 0's latent
    a2 = a.clone()
    a2[:, k - 1] += 0.5
    assert (m.imagine(z, a2, pm)[:, 0] - zh[:, 0]).abs().max() > 0
    assert m.forecast(ctx, 96, a).shape == (2, 96, 1, len(m.cfg.quantiles))
    assert m.forecast(ctx, 64).shape[1] == 64                                   # default (zero) actions
    mean, log_std = m.policy_head(z, 2, None, None, pm)
    assert mean.shape == log_std.shape == (2, 2 * k, 2)
    assert m.score(z, a, ctx_mask=pm).shape == (2,)


@pytest.mark.parametrize("k", [2, 4])
def test_long_rollout(k):
    m = _model(k)
    z, _, pm = m.encode(torch.randn(2, 64, 1), None, return_mask=True)
    out = rollout_latents(m, z, torch.randn(2, 7 * k, 2), pm)        # 7 patches > max_horizon_patches=3
    assert out.shape == (2, 7, m.cfg.d_model)


@pytest.mark.parametrize("k", [2, 4])
@pytest.mark.parametrize("mode", ["policy", "plan", "auto"])
def test_decide_smoke(k, mode):
    m = _model(k)
    ctx = torch.randn(3, 64, 1)
    kw = dict(horizon_patches=2)
    if mode != "policy":
        kw.update(num_samples=8, iters=2, grad_steps=1, policy_samples=2)
    if mode == "auto":
        kw["uncertainty_threshold"] = -1.0                          # search every row
    o = m.decide(ctx, mode=mode, **kw)
    assert o["plan"].shape == (3, 2 * k, 2) and o["action"].shape == (3, 2)
    assert torch.equal(o["action"], o["plan"][:, 0])
    assert torch.isfinite(o["plan"]).all() and torch.isfinite(o["score"]).all()
    assert o["plan"].min() >= m.cfg.action_low and o["plan"].max() <= m.cfg.action_high
    if mode == "plan":                                              # MPC warm start with a finer shifted plan
        o2 = m.decide(ctx, mode="plan", init_plan=o["plan"], num_samples=8, iters=1, horizon_patches=2)
        assert o2["plan"].shape == o["plan"].shape


def test_synthetic_dataset_k():
    d1 = SyntheticControlDataset(4, 64, 3, 32, 1, 2, 0)[1]
    d1b = SyntheticControlDataset(4, 64, 3, 32, 1, 2, 0, actions_per_patch=1)[1]
    assert all(torch.equal(d1[k], d1b[k]) for k in d1) and d1["actions"].shape == (3, 2)
    d4 = SyntheticControlDataset(4, 64, 3, 32, 1, 2, 0, actions_per_patch=4)[1]
    assert d4["actions"].shape == (12, 2) and d4["rewards"].shape == (3,)
    assert (d4["actions"][0] != d4["actions"][1]).any()            # actions vary within a patch


def test_tabular_actions_per_patch():
    pd = pytest.importorskip("pandas")
    from zemlya.data.tabular import from_dataframe
    n = 64 + 3 * 32
    df = pd.DataFrame({"x": np.arange(n, dtype=float), "u": np.arange(n, dtype=float)})
    kw = dict(context_len=64, horizon_patches=3, patch_len=32, action_cols="u", min_context=64)
    assert from_dataframe(df, "x", **kw).d["actions"].shape == (1, 3, 1)
    ds = from_dataframe(df, "x", actions_per_patch=4, **kw)
    assert ds.d["actions"].shape == (1, 12, 1)
    assert float(ds.d["actions"][0, 0, 0]) == pytest.approx(np.arange(64, 72).mean())
    with pytest.raises(ValueError):
        from_dataframe(df, "x", actions_per_patch=3, **kw)


@pytest.mark.parametrize("k", [2, 4])
@pytest.mark.parametrize("wm", ["oneshot", "stepwise"])
def test_train_smoke(k, wm):
    """A few optimizer steps with every action-consuming objective on (reward/policy/inverse/contrast/imagination)."""
    torch.manual_seed(0)
    cfg = _cfg(k, wm, w_inverse=0.1, w_contrast=0.1, imagination_weight=0.1, imagination_start_step=0,
               critic_dist="twohot")
    m = Zemlya(cfg)
    ds = SyntheticControlDataset(8, cfg.context_len, 3, cfg.patch_len, cfg.channels, cfg.action_dim, 0, k)
    batch = {key: torch.stack([ds[i][key] for i in range(4)]) for key in ds[0]}
    assert batch["actions"].shape == (4, 3 * k, 2)
    opt = torch.optim.AdamW(m.parameters(), 1e-3)
    for _ in range(3):
        loss, mets = m(batch)
        assert torch.isfinite(loss), mets
        opt.zero_grad()
        loss.backward()
        opt.step()
        m.update_target(0.99)
    m.eval()
    assert m.decide(batch["context"], mode="plan", horizon_patches=3, num_samples=8, iters=1)["plan"].shape == (4, 3 * k, 2)
    # no-action (passive) regime also works
    loss, _ = m.train()({"context": batch["context"], "future": batch["future"]})
    assert torch.isfinite(loss)
