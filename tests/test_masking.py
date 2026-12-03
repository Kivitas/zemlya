"""Padding-mask correctness (plan F6) and related regression tests."""
import torch

from zemlya import Zemlya, ZemlyaConfig
from zemlya.data import SyntheticControlDataset


def _model(channels=None, **kw):
    torch.manual_seed(0)
    cfg = ZemlyaConfig.preset("nano", context_len=128, max_horizon_patches=4, **kw)
    return Zemlya(cfg).eval(), cfg


def _padded_pair(cfg, n_pad=64, B=2):
    ctx = torch.randn(B, 128, cfg.channels)
    mask = torch.ones(B, 128)
    mask[:, :n_pad] = 0
    a, b = ctx.clone(), ctx.clone()
    a[:, :n_pad] = torch.randn(B, n_pad, cfg.channels) * 100.0
    b[:, :n_pad] = torch.randn(B, n_pad, cfg.channels) * 5.0 + 7.0
    return a, b, mask


def test_padding_prefix_does_not_leak():
    """Garbage under the mask must not change latent, forecast or decisions."""
    model, cfg = _model()
    a, b, mask = _padded_pair(cfg)
    z_a, _ = model.encode(a, mask)
    z_b, _ = model.encode(b, mask)
    assert torch.allclose(z_a[:, -1], z_b[:, -1], atol=1e-5)
    assert torch.allclose(model.forecast(a, 64, mask=mask), model.forecast(b, 64, mask=mask), atol=1e-5)
    for mode in ("policy", "plan"):
        kw = {"num_samples": 16, "iters": 2} if mode == "plan" else {}
        outs = []
        for c in (a, b):
            kw2 = dict(kw)
            if mode == "plan":
                kw2["generator"] = torch.Generator().manual_seed(0)
            outs.append(model.decide(c, mask, mode=mode, **kw2))
        assert torch.allclose(outs[0]["plan"], outs[1]["plan"], atol=1e-5)
        assert torch.allclose(outs[0]["score"], outs[1]["score"], atol=1e-4)


def test_padded_tokens_are_ignored_by_attention_and_predictor():
    """Stronger than normalisation zeroing: corrupt padded patch *latents/embeddings* directly."""
    model, cfg = _model()
    P = cfg.patch_len
    ctx = torch.randn(2, 128, cfg.channels)
    mask = torch.ones(2, 128)
    mask[:, :64] = 0
    z, _, pm = model.encode(ctx, mask, return_mask=True)
    assert pm.shape == (2, 128 // P) and not pm[:, : 64 // P].any() and pm[:, 64 // P:].all()
    assert torch.all(z[:, : 64 // P] == 0)                      # padded latents are zeroed
    acts = torch.randn(2, 4, cfg.action_dim)
    z_bad = z.clone()
    z_bad[:, : 64 // P] = 123.0
    assert torch.allclose(model.imagine(z, acts, pm), model.imagine(z_bad, acts, pm), atol=1e-5)
    assert not torch.allclose(model.imagine(z, acts), model.imagine(z_bad, acts), atol=1e-3)   # unmasked would leak


def test_patch_validity_partial_and_fraction():
    from zemlya.encoder import patch_validity
    mask = torch.ones(1, 64)
    mask[:, :40] = 0                     # patch 0 empty, patch 1 (steps 32..63) 8/32 valid
    valid, frac = patch_validity(mask, 32)
    assert valid.tolist() == [[False, True]]
    assert torch.allclose(frac, torch.tensor([[0.0, 0.75]]))


def test_left_padded_matches_shorter_context():
    """RoPE is purely relative, so a left-padded context with N valid patches must equal the
    encoder run on just those N patches (no absolute-position offset issue)."""
    model, cfg = _model()
    P = cfg.patch_len
    short = torch.randn(2, 64, cfg.channels)
    padded = torch.cat([torch.randn(2, 64, cfg.channels) * 50, short], dim=1)
    mask = torch.cat([torch.zeros(2, 64), torch.ones(2, 64)], dim=1)
    z_pad, _, pm = model.encode(padded, mask, return_mask=True)
    z_short, _ = model.encode(short, torch.ones(2, 64))
    n = 64 // P
    assert torch.allclose(z_pad[:, -n:], z_short, atol=1e-4)
    acts = torch.randn(2, 4, cfg.action_dim)
    assert torch.allclose(model.imagine(z_pad, acts, pm), model.imagine(z_short, acts), atol=1e-4)
    assert torch.allclose(model.forecast(padded, 64, mask=mask), model.forecast(short, 64), atol=1e-4)


def test_no_nan_with_all_padded_sample():
    model, cfg = _model()
    ctx = torch.randn(3, 128, cfg.channels)
    mask = torch.ones(3, 128)
    mask[1] = 0                                     # fully padded sample
    mask[2, :96] = 0
    z, _ = model.encode(ctx, mask)
    assert torch.isfinite(z).all()
    assert torch.isfinite(model.forecast(ctx, 64, mask=mask)).all()
    for mode in ("policy", "plan"):
        out = model.decide(ctx, mask, mode=mode, **({"num_samples": 8, "iters": 1} if mode == "plan" else {}))
        assert all(torch.isfinite(out[k]).all() for k in ("plan", "score", "uncertainty"))
    batch = {"context": ctx, "future": torch.randn(3, 128, cfg.channels), "context_mask": mask}
    loss, _ = Zemlya(cfg)(batch)
    assert torch.isfinite(loss)


def test_missing_actions_does_not_train_reward():
    torch.manual_seed(0)
    cfg = ZemlyaConfig.preset("nano", context_len=128, max_horizon_patches=4)
    ds = SyntheticControlDataset(4, cfg.context_len, 4, cfg.patch_len, cfg.channels, cfg.action_dim)
    batch = {k: torch.stack([ds[i][k] for i in range(4)]) for k in ("context", "future", "rewards")}
    assert "actions" not in batch and "rewards" in batch

    model = Zemlya(cfg)
    loss, metrics = model(batch)
    loss.backward()
    assert not {"reward", "value", "policy"} & set(metrics)
    assert "latent" in metrics and "forecast" in metrics     # passive (no-action) forecast still trains
    assert all(p.grad is None for p in model.critic.parameters())
