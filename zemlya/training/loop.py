"""Training loop:  python -m zemlya.train --preset nano --steps 300"""
from __future__ import annotations

import argparse
import math
import os
import time

import torch
from torch.utils.data import DataLoader, Subset

from ..config import PRESETS, ZemlyaConfig
from ..data import ArrayDataset, SyntheticControlDataset
from ..model import Zemlya
from . import diagnostics as D


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="nano", choices=list(PRESETS))
    ap.add_argument("--config", default=None, help="JSON config (overrides preset)")
    ap.add_argument("--npz", default=None, help="npz with context/future[/actions/rewards]; default: synthetic")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--horizon-patches", type=int, default=4)
    ap.add_argument("--context-len", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="runs/zemlya")
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.0, help="held-out fraction (deterministic by seed)")
    ap.add_argument("--val-batches", type=int, default=8, help="max batches per validation pass")
    ap.add_argument("--eval-every", type=int, default=0, help="validate every N steps (0=off)")
    ap.add_argument("--save-every", type=int, default=0, help="checkpoint every N steps (0=final only)")
    ap.add_argument("--resume", default=None, help="checkpoint to resume from (model+opt+step)")
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    ck = torch.load(args.resume, map_location=args.device) if args.resume else None
    over = {"context_len": args.context_len} if args.context_len else {}
    if ck is not None:
        cfg = ZemlyaConfig.from_dict(ck["cfg"])
    else:
        cfg = ZemlyaConfig.from_json(args.config) if args.config else ZemlyaConfig.preset(args.preset, **over)
    cfg.max_horizon_patches = max(cfg.max_horizon_patches, args.horizon_patches)

    ds = (ArrayDataset.from_npz(args.npz) if args.npz else
          SyntheticControlDataset(100_000, cfg.context_len, args.horizon_patches, cfg.patch_len,
                                  cfg.channels, cfg.action_dim, args.seed, cfg.actions_per_patch))
    train_ds, val_ds = ds, None
    if args.val_frac > 0:
        perm = torch.randperm(len(ds), generator=torch.Generator().manual_seed(args.seed)).tolist()
        n_val = max(args.batch_size, int(len(ds) * args.val_frac))
        assert n_val < len(ds), "val split leaves no training data"
        val_ds, train_ds = Subset(ds, perm[:n_val]), Subset(ds, perm[n_val:])
    shuffle = bool(args.npz) or val_ds is not None
    dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=shuffle, drop_last=True, num_workers=0)
    vdl = (DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=0)
           if val_ds is not None else None)

    model = Zemlya(cfg).to(args.device)
    print({k: f"{v/1e6:.1f}M" for k, v in model.param_counts().items()})
    params = [p for p in model.parameters() if p.requires_grad]
    decay = [p for p in params if p.ndim >= 2]
    no_decay = [p for p in params if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.95))
    use_amp = args.device.startswith("cuda")

    step = 0
    if ck is not None:
        model.load_state_dict(ck["model"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"])
        step = int(ck.get("step", 0))
        torch.manual_seed(args.seed + step)   # fresh data order / noise after resume
        print(f"resumed from {args.resume} at step {step}")

    os.makedirs(args.out, exist_ok=True)
    cfg.to_json(os.path.join(args.out, "config.json"))
    path = os.path.join(args.out, "zemlya.pt")

    def save():
        tmp = path + ".tmp"
        torch.save({"cfg": cfg.to_dict(), "model": model.state_dict(), "opt": opt.state_dict(),
                    "step": step, "args": vars(args)}, tmp)
        os.replace(tmp, path)

    def amp():
        return torch.autocast(args.device.split(":")[0], dtype=torch.bfloat16, enabled=use_amp)

    @torch.no_grad()
    def validate():
        model.eval()
        sums, n, z_ctx, z_hat = {}, 0, None, None
        for i, vb in enumerate(vdl):
            if i >= args.val_batches:
                break
            vb = {k: v.to(args.device) for k, v in vb.items()}
            with amp():
                _, vm = model(vb)
                if z_ctx is None:
                    z_ctx, _, pm = model.encode(vb["context"], vb.get("context_mask"), return_mask=True)
                    acts = vb.get("actions")
                    if acts is None:
                        H = vb["future"].shape[1] // cfg.patch_len
                        acts = vb["context"].new_zeros(vb["context"].shape[0], H * cfg.actions_per_patch, cfg.action_dim)
                    z_hat = model.imagine(z_ctx, acts, pm)
            for k, v in vm.items():
                sums[k] = sums.get(k, 0.0) + v.item()
            n += 1
        model.train()
        out = " ".join(f"val_{k} {v/n:.4f}" for k, v in sums.items())
        warn = False
        for name, z in (("z_ctx", z_ctx), ("z_hat", z_hat)):
            st = D.latent_stats(z)
            warn |= D.collapse_warning(st)
            out += f" | {name} std {st['std_mean']:.3f}/{st['std_min']:.3f} erank {st['effective_rank']:.1f}" \
                   f" cos {st['mean_pairwise_cos']:.3f}"
        out += f" | ema_gap {D.ema_gap(model.encoder, model.target_encoder):.4f}"
        print(f"[val] step {step:5d} {out}" + ("  WARNING: possible latent collapse" if warn else ""), flush=True)

    t0, it = time.time(), iter(dl)
    skipped = consec_bad = 0
    model.train()
    while step < args.steps:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(dl)
            batch = next(it)
        batch = {k: v.to(args.device) for k, v in batch.items()}
        lr = args.lr * (step + 1) / args.warmup if step < args.warmup else \
            args.lr * 0.5 * (1 + math.cos(math.pi * (step - args.warmup) / max(1, args.steps - args.warmup)))
        for g in opt.param_groups:
            g["lr"] = lr
        model.set_step(step)
        with amp():
            loss, m = model(batch)
        opt.zero_grad(set_to_none=True)
        ok = bool(torch.isfinite(loss))
        if ok:
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            ok = bool(torch.isfinite(gn))
        if not ok:
            opt.zero_grad(set_to_none=True)
            skipped += 1
            consec_bad += 1
            print(f"WARNING: non-finite loss/grad at step {step}; skipped ({skipped} total, "
                  f"{consec_bad} consecutive)", flush=True)
            if consec_bad >= 20:
                raise RuntimeError("aborting: 20 consecutive non-finite steps")
            continue
        consec_bad = 0
        log_now = (step + 1) % args.log_every == 0 or step == 0
        gnorms = D.grad_norms(model) if log_now else None   # clipping scales grads; log pre-clip total below
        opt.step()
        mom = cfg.ema_end - (cfg.ema_end - cfg.ema_start) * (math.cos(math.pi * step / args.steps) + 1) / 2
        model.update_target(mom)
        step += 1
        if log_now:
            print(f"step {step:5d} lr {lr:.2e} " + " ".join(f"{k} {v.item():.4f}" for k, v in m.items())
                  + f" | gnorm {gn.item():.3f} " + " ".join(f"{k[:4]} {v:.3f}" for k, v in gnorms.items())
                  + (f" | skipped {skipped}" if skipped else "")
                  + f" | {time.time()-t0:.0f}s", flush=True)
        if vdl is not None and args.eval_every and step % args.eval_every == 0:
            validate()
        if args.save_every and step % args.save_every == 0 and step < args.steps:
            save()
    if vdl is not None and args.eval_every and step % args.eval_every != 0:
        validate()
    save()
    print("saved", path)
    return model


if __name__ == "__main__":
    main()
