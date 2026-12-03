"""Documented plan findings. Marked xfail(strict=False): an XPASS means the bug is fixed."""
import pytest
import torch

from zemlya import Zemlya, ZemlyaConfig
from zemlya.data import SyntheticControlDataset


@pytest.mark.xfail(strict=False, reason="padding leak: masked prefix must not influence the encoding")
def test_padding_prefix_does_not_leak():
    torch.manual_seed(0)
    cfg = ZemlyaConfig.preset("nano", context_len=128, max_horizon_patches=4)
    model = Zemlya(cfg).eval()
    ctx = torch.randn(2, 128, 1)
    mask = torch.ones(2, 128)
    mask[:, :64] = 0  # first 64 steps are padding

    garbage_a = ctx.clone()
    garbage_a[:, :64] = torch.randn(2, 64, 1) * 100.0
    garbage_b = ctx.clone()
    garbage_b[:, :64] = torch.randn(2, 64, 1) * 5.0 + 7.0

    with torch.no_grad():
        z_a, _ = model.encode(garbage_a, mask)
        z_b, _ = model.encode(garbage_b, mask)
    assert torch.allclose(z_a[:, -1], z_b[:, -1], atol=1e-5)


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
