import torch

from benchmarks.evaluate import forecast_metrics

QS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def _true_gaussian_quantiles(n=4000, t=64, c=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    truth = torch.randn(n, t, c, generator=g)
    z = torch.distributions.Normal(0.0, 1.0).icdf(torch.tensor(QS))
    q = z.view(1, 1, 1, -1).expand(n, t, c, -1).contiguous()
    return truth, q


def test_calibrated_forecast_has_nominal_coverage():
    truth, q = _true_gaussian_quantiles()
    m = forecast_metrics(truth, q, QS, bucket_steps=16)
    assert abs(m["cov10"] - 0.1) < 0.01 and abs(m["cov50"] - 0.5) < 0.01 and abs(m["cov90"] - 0.9) < 0.01
    assert abs(m["cov80"] - 0.8) < 0.01
    assert m["crossing"] == 0.0
    assert abs(m["width80"] - 2 * 1.2816) < 1e-3
    assert len(m["buckets"]) == 4 and m["buckets"][1]["steps"] == [16, 32]
    # exact CRPS of a N(0,1) forecast of N(0,1) data is 1/sqrt(pi) = 0.564; the 9-level approximation
    # (2 * mean pinball, tails beyond 0.1/0.9 not integrated) is biased ~10% high, fine for ranking models
    assert 0.5 < m["crps"] < 0.66


def test_pinball_known_value_and_crossing():
    truth = torch.zeros(1, 1, 1)
    q = torch.tensor([1.0, 0.0, -1.0]).view(1, 1, 1, 3)            # decreasing -> 2 crossings out of 2 pairs
    m = forecast_metrics(truth, q, (0.1, 0.5, 0.9))
    # err = -1, 0, 1 -> pinball = max(.1*-1, -.9*-1)=0.9 ; 0 ; max(.9*1, -.1*1)=0.9 -> mean 0.6
    assert abs(m["pinball"] - 0.6) < 1e-6 and abs(m["crps"] - 1.2) < 1e-6
    assert m["crossing"] == 1.0


def test_overconfident_interval_undercovers():
    truth, q = _true_gaussian_quantiles()
    m = forecast_metrics(truth, q * 0.3, QS)
    assert m["cov80"] < 0.5 and m["pinball"] > forecast_metrics(truth, q, QS)["pinball"]
