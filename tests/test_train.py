import torch

from zemlya import Zemlya
from zemlya.inference import load
from zemlya.train import main


def test_train_smoke_and_inference(tmp_path):
    main(["--preset", "nano", "--context-len", "128", "--steps", "3", "--batch-size", "4",
          "--out", str(tmp_path), "--log-every", "1", "--horizon-patches", "2"])

    ckpt = tmp_path / "zemlya.pt"
    assert ckpt.exists()

    model = load(str(ckpt))
    assert isinstance(model, Zemlya)
    assert model.target_encoder is None  # stripped for inference

    out = model.decide(torch.randn(2, 128, 1), mode="policy", horizon_patches=2)
    assert out["action"].shape == (2, 1)
    assert torch.isfinite(out["action"]).all()
