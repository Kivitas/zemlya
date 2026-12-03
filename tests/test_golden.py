"""Golden-output + legacy-checkpoint tests: guard the numerics across refactors.

Regenerate fixtures (only when a numerics change is intended):
    python tests/test_golden.py --generate
"""
from __future__ import annotations

import os
import sys

import torch

from zemlya import Zemlya, ZemlyaConfig
from zemlya.data import SyntheticControlDataset

FIX = os.path.join(os.path.dirname(__file__), "fixtures")
GOLDEN = os.path.join(FIX, "golden.pt")
LEGACY = os.path.join(FIX, "legacy_ae16ff9.pt")

CASES = {
    "c1": dict(channels=1, action_dim=1),
    "c3": dict(channels=3, action_dim=2),
    "sig": dict(channels=1, action_dim=1, regularizer="sigreg"),
}


def _cfg(**kw) -> ZemlyaConfig:
    return ZemlyaConfig.preset("nano", context_len=128, max_horizon_patches=4, **kw)


def _batch(cfg: ZemlyaConfig, B: int = 3, H: int = 4):
    ds = SyntheticControlDataset(B, cfg.context_len, H, cfg.patch_len, cfg.channels, cfg.action_dim, seed=1)
    return {k: torch.stack([ds[i][k] for i in range(B)]) for k in ds[0]}


def _flat(prefix: str, d: dict, out: dict):
    for k, v in d.items():
        if torch.is_tensor(v) and v.dtype != torch.bool:
            out[f"{prefix}/{k}"] = v.detach().float().clone()
        elif torch.is_tensor(v):
            out[f"{prefix}/{k}"] = v.detach().float().clone()


def compute_case(name: str) -> dict:
    torch.manual_seed(0)
    cfg = _cfg(**CASES[name])
    model = Zemlya(cfg)
    batch = _batch(cfg)
    out: dict = {}

    torch.manual_seed(123)
    loss, m = model(batch)
    _flat("fwd", m, out)
    # passive (no actions / rewards) regime
    torch.manual_seed(123)
    _, m2 = model({"context": batch["context"], "future": batch["future"]})
    _flat("fwd_passive", m2, out)
    # padding mask: first 32 context steps are padding
    mask = torch.ones(batch["context"].shape[:2])
    mask[:, :32] = 0
    mask[0, :64] = 0
    torch.manual_seed(123)
    _, m3 = model({**batch, "context_mask": mask})
    _flat("fwd_mask", m3, out)

    model.eval()
    ctx = batch["context"]
    out["forecast"] = model.forecast(ctx, 40)
    out["forecast_mask"] = model.forecast(ctx, 40, mask=mask)
    out["forecast_act"] = model.forecast(ctx, 64, actions=batch["actions"][:, :2])

    _flat("policy", model.decide(ctx, mode="policy", horizon_patches=3, target_return=-0.5), out)
    _flat("policy_mask", model.decide(ctx, mask, mode="policy", horizon_patches=2), out)
    g = torch.Generator().manual_seed(7)
    _flat("plan", model.decide(ctx, mode="plan", horizon_patches=3, num_samples=8, iters=2,
                               risk_aversion=0.3, action_cost=0.1, generator=g), out)
    g = torch.Generator().manual_seed(7)
    goal = torch.zeros(ctx.shape[0], 2 * cfg.patch_len, cfg.channels)
    _flat("plan_goal_mask", model.decide(ctx, mask, mode="plan", horizon_patches=2, num_samples=8, iters=2,
                                         goal_future=goal, goal_weight=0.5, generator=g), out)
    unc = model.decide(ctx, mode="policy", horizon_patches=3)["uncertainty"]
    thr = float(unc.median())
    g = torch.Generator().manual_seed(7)
    a = model.decide(ctx, mode="auto", uncertainty_threshold=thr, horizon_patches=3, num_samples=8, iters=2,
                     generator=g)
    _flat("auto", a, out)
    out["auto/threshold"] = torch.tensor(thr)

    z, _, pm = model.encode(ctx, mask, return_mask=True)
    acts = batch["actions"][:, :3]
    out["score"] = model.score(z, acts, risk_aversion=0.2, action_cost=0.1, ctx_mask=pm)
    out["score_goal"] = model.score(z, acts, goal_latents=model.imagine(z, acts, pm), ctx_mask=pm)
    return out


def _compute_all() -> dict:
    res = {}
    for n in CASES:
        for k, v in compute_case(n).items():
            res[f"{n}/{k}"] = v
    return res


def test_golden_outputs():
    golden = torch.load(GOLDEN)
    now = _compute_all()
    assert set(now) == set(golden), set(now) ^ set(golden)
    for k, v in golden.items():
        assert now[k].shape == v.shape, k
        assert torch.allclose(now[k], v, atol=1e-6), (k, (now[k] - v).abs().max())


# ---------------------------------------------------------------- legacy checkpoint (keys as of ae16ff9)
def _legacy_cfg() -> ZemlyaConfig:
    return ZemlyaConfig(patch_len=8, context_len=64, channels=2, action_dim=1, max_horizon_patches=2,
                        d_model=32, n_layers=2, n_heads=2, n_kv_heads=1, pred_d_model=32, pred_layers=1,
                        pred_heads=2, pred_kv_heads=1, head_hidden=16, critic_ensemble=2, variate_every=1)


def _legacy_outputs(model: Zemlya) -> dict:
    ctx = torch.sin(torch.linspace(0, 6, 64))[None, :, None].repeat(2, 1, 2)
    model.eval()
    return {"forecast": model.forecast(ctx, 16),
            "policy": model.decide(ctx, mode="policy", horizon_patches=2)["plan"]}


def test_legacy_checkpoint_loads(tmp_path):
    from zemlya.inference import load
    ck = torch.load(LEGACY)
    for variant in ("current", "old_ema_prefix"):
        sd = dict(ck["model"])
        if variant == "old_ema_prefix":   # even older: EMA stored as 'target_encoder.*'
            sd = {(("target_encoder." + k[len("ema.encoder."):]) if k.startswith("ema.encoder.") else k): v
                  for k, v in sd.items()}
        p = tmp_path / f"{variant}.pt"
        torch.save({"cfg": ck["cfg"], "model": sd}, p)
        model = load(str(p))
        assert model.ema is None
        for k, v in _legacy_outputs(model).items():
            assert torch.allclose(v, ck["outputs"][k], atol=1e-6), (variant, k)
    # full (non-stripped) load keeps the EMA weights
    p = tmp_path / "full.pt"
    torch.save({"cfg": ck["cfg"], "model": ck["model"]}, p)
    full = load(str(p), strip=False)
    assert full.ema is not None
    for k, v in ck["model"].items():
        if k.startswith("ema."):
            assert torch.equal(full.state_dict()[k], v)


def _generate():
    os.makedirs(FIX, exist_ok=True)
    torch.save(_compute_all(), GOLDEN)
    torch.manual_seed(0)
    cfg = _legacy_cfg()
    m = Zemlya(cfg)
    torch.save({"cfg": cfg.to_dict(), "model": m.state_dict(), "outputs": _legacy_outputs(m)}, LEGACY)
    print("wrote", GOLDEN, os.path.getsize(GOLDEN), LEGACY, os.path.getsize(LEGACY))


if __name__ == "__main__":
    if "--generate" in sys.argv:
        _generate()
