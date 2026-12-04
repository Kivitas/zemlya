"""Deployment helpers: half precision, torch.compile, ONNX export, dynamic int8 quantization.

All functions return NEW objects and leave the input model untouched. Numerics of the default
(fp32 eager) path are not affected by importing this module."""
from __future__ import annotations

import copy
import warnings
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from .model import Zemlya

__all__ = ["to_half", "compile_for_inference", "export_onnx", "quantize_dynamic_int8",
           "forecast_error", "OnnxUnavailable"]


class OnnxUnavailable(RuntimeError):
    """Raised when ONNX export cannot be done (package missing or the graph is unsupported)."""


def _inference_copy(model: Zemlya) -> Zemlya:
    return model.export_for_inference() if model.ema is not None else copy.deepcopy(model).eval()


def to_half(model: Zemlya, dtype: torch.dtype = torch.bfloat16) -> Zemlya:
    """Eval-mode bf16/fp16 copy (EMA dropped). Feed it ``context.to(dtype)``; outputs are in ``dtype``."""
    if dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("dtype must be torch.bfloat16 or torch.float16")
    return _inference_copy(model).to(dtype)


def compile_for_inference(model: Zemlya, mode: Optional[str] = None, **kw) -> Zemlya:
    """Return an eval copy whose encoder/predictor/heads are wrapped by ``torch.compile``.

    Compilation is lazy, so a failure can surface on the first call; each compiled submodule is
    guarded by a dynamo ``suppress_errors`` fallback to eager, and construction failures fall
    back to eager with a warning. The returned object is a normal ``Zemlya``."""
    out = _inference_copy(model)
    try:
        import torch._dynamo as dynamo
        dynamo.config.suppress_errors = True      # runtime compile failure -> eager, not a crash
        for name in ("encoder", "predictor", "forecast_head", "critic", "policy_head"):
            setattr(out, name, torch.compile(getattr(out, name), mode=mode, **kw))
    except Exception as e:  # noqa: BLE001
        warnings.warn(f"torch.compile unavailable ({type(e).__name__}: {e}); using eager", RuntimeWarning)
        return _inference_copy(model)
    return out


class _ForecastWrapper(nn.Module):
    """Fixed-shape encode + predict + forecast-head path: (context, actions) -> (B,H*P,C,Q)."""

    def __init__(self, model: Zemlya, horizon_patches: int):
        super().__init__()
        self.m, self.H = model, horizon_patches

    def forward(self, context: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.m.forecast(context, self.H * self.m.cfg.patch_len, actions)


def export_onnx(model: Zemlya, path: str, *, horizon_patches: int = 4, batch: int = 1,
                opset: int = 23) -> Dict[str, Any]:
    """Export the encode+forecast path with fixed shapes: inputs ``context (B,T,C)``, ``actions (B,H*k,A)``,
    output ``quantiles (B,H*P,C,Q)``. Raises :class:`OnnxUnavailable` if the ``onnx`` package is missing
    or the graph cannot be exported (the legacy TorchScript exporter cannot
    convert grouped-query SDPA, so the dynamo exporter with opset >= 23 is used). Returns {path, inputs, example_inputs, reference}."""
    try:
        import onnx  # noqa: F401
        import onnxscript  # noqa: F401  (needed by the dynamo exporter; GQA attention needs opset >= 23)
    except ImportError as e:
        raise OnnxUnavailable("the 'onnx' and 'onnxscript' packages are required: pip install onnx onnxscript") from e
    cfg = model.cfg
    inf = _inference_copy(model)
    wrap = _ForecastWrapper(inf, horizon_patches).eval()
    ctx = torch.randn(batch, cfg.context_len, cfg.channels)
    act = torch.zeros(batch, horizon_patches * cfg.actions_per_patch, cfg.action_dim)
    try:
        with torch.no_grad():
            ref = wrap(ctx, act)
            torch.onnx.export(wrap, (ctx, act), path, input_names=["context", "actions"],
                              output_names=["quantiles"], opset_version=opset, dynamo=True)
    except Exception as e:  # noqa: BLE001
        raise OnnxUnavailable(f"ONNX export failed: {type(e).__name__}: {str(e)[:300]}") from e
    return {"path": path, "inputs": ["context", "actions"], "example_inputs": (ctx, act), "reference": ref}


def quantize_dynamic_int8(model: Zemlya) -> Zemlya:
    """Eval copy with ``nn.Linear`` layers dynamically quantized to int8 (CPU, fp32 activations)."""
    return torch.ao.quantization.quantize_dynamic(_inference_copy(model), {nn.Linear}, dtype=torch.qint8)


@torch.no_grad()
def forecast_error(ref: Zemlya, other: Zemlya, context: torch.Tensor, horizon_steps: int,
                   dtype: Optional[torch.dtype] = None) -> Dict[str, float]:
    """Accuracy check: max abs and relative error (vs. the fp32 forecast's scale) of ``other``'s forecast.
    ``dtype`` casts the context for half-precision models."""
    a = ref.forecast(context, horizon_steps).float()
    b = other.forecast(context if dtype is None else context.to(dtype), horizon_steps).float()
    d = (a - b).abs()
    scale = a.abs().mean().clamp_min(1e-8)
    return {"max_abs": d.max().item(), "mean_abs": d.mean().item(), "rel_mean": (d.mean() / scale).item()}
