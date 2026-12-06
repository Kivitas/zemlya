"""Zemlya: JEPA-style latent world model + decision maker for small models.

    context --> [online causal encoder] --> z_ctx ----+
                                                      +--> [action-conditioned predictor] --> z_hat(future)
    candidate actions -------------------------------+                   |
                                                                         +-- latent loss <-- z_tgt <-- [EMA target encoder] <-- future
    z_hat --> forecast head (quantiles) | reward head | (+ policy head on z_ctx[:, -1])
    decision = plan(): CEM over action sequences scored entirely in latent space.
"""
from __future__ import annotations

import copy
import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from .config import ZemlyaConfig
from .encoding import ContextEncoder, normalize, patch_validity, patchify
from .heads import CriticHead, ForecastHead, PolicyHead
from .nn.layers import MLP
from .objectives import ForwardContext, Objective, default_objectives
from .planning import modes as _modes
from .planning.score import score as _score
from .world.actions import fold
from .world.dynamics import LatentDynamics
from .world.ema import EMA_PREFIX, EMATarget, remap_legacy_ema_keys
from .world.predictor import LatentPredictor
from .world.rollout import long_view, rollout_latents

__all__ = ["Zemlya", "EMATarget", "EMA_PREFIX"]


class Zemlya(nn.Module):
    """JEPA latent world model + decision maker.

    Public API: ``forward`` (training loss), ``encode``, ``imagine``, ``forecast``, ``score``, ``act``,
    ``decide``, ``plan``, ``update_target``, ``export_for_inference``, ``param_counts``."""

    def __init__(self, cfg: ZemlyaConfig):
        super().__init__()
        self.cfg = cfg
        self.objectives: List[Objective] = default_objectives()
        self.encoder = ContextEncoder(cfg)
        self.ema: Optional[EMATarget] = EMATarget(self.encoder)
        self._register_load_state_dict_pre_hook(remap_legacy_ema_keys)
        self.predictor = LatentDynamics(cfg) if cfg.world_model == "stepwise" else LatentPredictor(cfg)
        self.forecast_head = ForecastHead(cfg)
        self.critic = CriticHead(cfg)
        self.policy_head = PolicyHead(cfg)
        # action-sensitivity auxiliary head: created only when enabled (default model is unchanged)
        self.inverse_head: Optional[nn.Module] = None
        if cfg.w_inverse > 0:
            self.inverse_head = MLP(2 * cfg.d_model, cfg.head_hidden, cfg.action_dim * cfg.actions_per_patch)
        self._step = 0
        self.register_buffer("ret_scale", torch.zeros(()), persistent=False)

    @property
    def step(self) -> int:
        """Training step, as last reported via :meth:`set_step` (gates the imagination objective)."""
        return self._step

    def set_step(self, n: int) -> None:
        self._step = int(n)

    @torch.no_grad()
    def update_return_scale(self, value: float, decay: float) -> None:
        """EMA of the imagined-return percentile range (first update initializes it)."""
        if not (value == value) or value in (float("inf"), float("-inf")):
            return
        cur = self.ret_scale
        self.ret_scale.copy_(torch.tensor(value, dtype=cur.dtype) if cur.item() == 0.0
                             else decay * cur + (1 - decay) * value)

    @property
    def target_encoder(self) -> Optional[EMATarget]:
        """Back-compat alias for ``self.ema`` (None after export/strip)."""
        return self.ema

    # ------------------------------------------------------------------ encode / imagine
    def _patch_mask(self, mask_in: Optional[torch.Tensor], mask: torch.Tensor) -> Optional[torch.Tensor]:
        """Per-patch validity (B,N) bool, or None when the caller supplied no mask (fast unmasked path)."""
        return None if mask_in is None else patch_validity(mask, self.cfg.patch_len)[0]

    def encode(self, context: torch.Tensor, mask: Optional[torch.Tensor] = None, *, return_mask: bool = False,
               ctx_actions: Optional[torch.Tensor] = None):
        """-> (z, stats); with return_mask=True -> (z, stats, patch_mask) where patch_mask is (B,N) bool
        (None if no mask was given). Pass patch_mask on to imagine()/score() as ``ctx_mask``.
        ``ctx_actions`` (B,N*k,A): actions that produced each context patch (used iff ``cfg.action_in_context``)."""
        assert context.shape[1] % self.cfg.patch_len == 0, "context length must be a multiple of patch_len"
        mask_in = mask
        x, stats, mask = normalize(context, mask)
        pm = self._patch_mask(mask_in, mask)
        z = self.encoder(patchify(x, mask, self.cfg.patch_len), stats, pm, self._ctx_act(ctx_actions))
        return (z, stats, pm) if return_mask else (z, stats)

    def _ctx_act(self, ctx_actions: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """(B,N*k,A) -> (B,N,k*A) for the encoder; None when action-in-context is off or no actions were given."""
        if ctx_actions is None or not self.cfg.action_in_context:
            return None
        return fold(ctx_actions, self.cfg.actions_per_patch)

    def encode_with_mask(self, context: torch.Tensor, mask: Optional[torch.Tensor] = None):
        return self.encode(context, mask, return_mask=True)

    def imagine(self, z_ctx: torch.Tensor, actions: torch.Tensor,
                ctx_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.predictor(z_ctx, actions, ctx_mask)

    # ------------------------------------------------------------------ training
    def forward(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Training pass: encode context, build EMA targets, predict, then apply ``self.objectives``.

        batch: context (B,T,C), future (B,H*P,C), optional actions (B,H*k,A), k = cfg.actions_per_patch, rewards (B,H), context_mask (B,T).
        Returns (total loss, metrics dict that includes the total under 'loss')."""
        cfg, P = self.cfg, self.cfg.patch_len
        ctx, fut = batch["context"], batch["future"]
        mask = batch.get("context_mask")
        mask_in = mask
        B, H = ctx.shape[0], fut.shape[1] // P
        actions = batch.get("actions")
        has_actions = actions is not None
        if not has_actions:
            # Passive (no-action) regime: zeros are only a neutral conditioning input for the
            # JEPA latent / regularizer / forecast losses (the forecast is then a passive,
            # no-action forecast). Reward, value and policy need real actions and are NOT
            # trained on these fabricated zeros.
            actions = ctx.new_zeros(B, H * cfg.actions_per_patch, cfg.action_dim)

        x_ctx, stats, mask = normalize(ctx, mask)
        x_fut = (fut - stats.mean) / stats.std
        pm = self._patch_mask(mask_in, mask)
        ca = self._ctx_act(batch.get("context_actions"))
        z_ctx = self.encoder(patchify(x_ctx, mask, P), stats, pm, ca)
        N = z_ctx.shape[1]

        if self.ema is None:
            raise RuntimeError("Zemlya.forward needs the EMA target; it was removed by "
                               "export_for_inference()/strip_for_inference() (inference-only model).")
        with torch.no_grad():
            full = torch.cat([x_ctx, x_fut], dim=1)
            fmask = torch.cat([mask, mask.new_ones(B, fut.shape[1])], dim=1)
            fpm = None if pm is None else torch.cat([pm, pm.new_ones(B, H)], dim=1)
            z_tgt = self.ema(patchify(full, fmask, P), stats, fpm, ca)[:, N:N + H]

        z_hat = self.predictor(z_ctx, actions, pm)
        z_hat_dec = None
        if cfg.decision_latent in ("predictor", "branch"):
            # decision-loss path: same predictor, encoder output stop-grad -> no decision gradient
            # reaches the encoder (the JEPA pass above keeps its own gradient path)
            z_hat_dec = self.predictor(z_ctx.detach(), actions, pm)

        fc = ForwardContext(model=self, cfg=cfg, batch=batch, z_ctx=z_ctx, z_hat=z_hat, z_tgt=z_tgt,
                            x_fut=x_fut, actions=actions, has_actions=has_actions, rewards=batch.get("rewards"),
                            z_hat_dec=z_hat_dec, ctx_mask=pm)
        loss: Optional[torch.Tensor] = None
        m: Dict[str, torch.Tensor] = {}
        for obj in self.objectives:
            res = obj(fc)
            if res is None:
                continue
            part, mets = res
            loss = part if loss is None else loss + part
            m.update(mets)
        m["loss"] = loss
        return loss, m

    @torch.no_grad()
    def update_target(self, momentum: float) -> None:
        if self.ema is None:
            raise RuntimeError("no EMA target (inference-only model)")
        self.ema.update(self.encoder, momentum)
        self.critic.update_value_target(self.cfg.critic_ema)

    # ------------------------------------------------------------------ prediction
    @torch.no_grad()
    def forecast(self, context: torch.Tensor, horizon_steps: int,
                 actions: Optional[torch.Tensor] = None, mask: Optional[torch.Tensor] = None):
        """Quantile forecast in original units. Returns (B, horizon_steps, C, Q).
        Horizons beyond ``max_horizon_patches * patch_len`` use the chunked autoregressive rollout
        (:mod:`zemlya.world.rollout`; errors compound); within the cap the path is unchanged."""
        cfg = self.cfg
        H = -(-horizon_steps // cfg.patch_len)
        z_ctx, stats, pm = self.encode(context, mask, return_mask=True)
        if actions is None:
            actions = context.new_zeros(context.shape[0], H * cfg.actions_per_patch, cfg.action_dim)
        q = self.forecast_head(rollout_latents(self, z_ctx, actions, pm))  # (B,H,P,C,Q)
        q = q.reshape(q.shape[0], H * cfg.patch_len, cfg.channels, -1)
        q = q * stats.std.unsqueeze(-1) + stats.mean.unsqueeze(-1)
        return q[:, :horizon_steps]

    forecast_long = forecast

    # ------------------------------------------------------------------ decision
    @torch.no_grad()
    def encode_goal(self, context: torch.Tensor, goal_future: torch.Tensor,
                    mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Latents of a *desired* future trajectory (B,H*P,C) -- e.g. a constant setpoint.
        Built exactly like training targets (context prefix + future); uses the EMA target
        encoder when present; on an inference-only model (no EMA) it explicitly falls back to
        the online encoder, which gives slightly different (non-EMA) goal latents."""
        P = self.cfg.patch_len
        mask_in = mask
        x_ctx, stats, mask = normalize(context, mask)
        x_goal = (goal_future - stats.mean) / stats.std
        B, H = context.shape[0], goal_future.shape[1] // P
        full = torch.cat([x_ctx, x_goal], 1)
        fmask = torch.cat([mask, mask.new_ones(B, goal_future.shape[1])], 1)
        enc = self.ema if self.ema is not None else self.encoder
        N = x_ctx.shape[1] // P
        pm = self._patch_mask(mask_in, mask)
        fpm = None if pm is None else torch.cat([pm, pm.new_ones(B, H)], dim=1)
        return enc(patchify(full, fmask, P), stats, fpm)[:, N:N + H]

    def score(self, z_ctx: torch.Tensor, actions: torch.Tensor,
              risk_aversion: float = 0.0, action_cost: float = 0.0,
              goal_latents: Optional[torch.Tensor] = None, goal_weight: float = 1.0,
              pessimism: float = 1.0, return_uncertainty: bool = False,
              ctx_mask: Optional[torch.Tensor] = None,
              long: bool = False) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Score candidate action sequences in latent space; see :func:`zemlya.planning.score.score`.
        (B,N,D),(B,H,A) -> (B,) (or ``(score, uncertainty)`` with ``return_uncertainty``).
        ``long=True`` allows H > max_horizon_patches via the chunked rollout (default off)."""
        return _score(long_view(self) if long else self, z_ctx, actions, risk_aversion, action_cost, goal_latents, goal_weight,
                      pessimism, return_uncertainty, ctx_mask)

    # ---- three operating modes (cf. WHAM: world model / policy / both) --------------------
    @torch.no_grad()
    def act(self, context: torch.Tensor, mask: Optional[torch.Tensor] = None, *,
            horizon_patches: Optional[int] = None, target_return=None,
            pessimism: float = 1.0, ctx_actions: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        """'System 1': amortized policy only (see :func:`zemlya.planning.modes.act`)."""
        return _modes.act(self, context, mask, horizon_patches=horizon_patches,
                          target_return=target_return, pessimism=pessimism, ctx_actions=ctx_actions)

    @torch.no_grad()
    def decide(self, context: torch.Tensor, mask: Optional[torch.Tensor] = None, *,
               mode: str = "plan", uncertainty_threshold: Optional[float] = None, **kw) -> Dict[str, Any]:
        """mode='policy' | 'plan' (CEM) | 'auto' (policy, search only when uncertain);
        see :func:`zemlya.planning.modes.decide`. Returns action/plan/score/uncertainty/mode."""
        return _modes.decide(self, context, mask, mode=mode, uncertainty_threshold=uncertainty_threshold, **kw)

    @torch.no_grad()
    def plan(self, context: torch.Tensor, mask: Optional[torch.Tensor] = None, **kw) -> Dict[str, Any]:
        """CEM planning in latent space (``decide(mode='plan')``); see :func:`zemlya.planning.cem.plan`."""
        return _modes.plan(self, context, mask, **kw)

    # ------------------------------------------------------------------ utils
    def export_for_inference(self) -> "Zemlya":
        """Return a NEW eval-mode copy without the EMA target encoder; ``self`` is unchanged."""
        ema, self.ema = self.ema, None
        try:
            out = copy.deepcopy(self)
        finally:
            self.ema = ema
        return out.eval()

    def strip_for_inference(self) -> "Zemlya":
        """Deprecated: drops the EMA in place. Use :meth:`export_for_inference`."""
        warnings.warn("strip_for_inference() is deprecated; use export_for_inference()",
                      DeprecationWarning, stacklevel=2)
        self.ema = None
        return self

    def param_counts(self) -> Dict[str, int]:
        def n(m): return sum(p.numel() for p in m.parameters())
        out = {"encoder": n(self.encoder), "predictor": n(self.predictor),
               "forecast_head": n(self.forecast_head), "critic": n(self.critic),
               "policy_head": n(self.policy_head)}
        out["deployable"] = sum(out.values())
        out["target_encoder(train only)"] = n(self.ema) if self.ema is not None else 0
        out["total_in_training"] = out["deployable"] + out["target_encoder(train only)"]
        return out
