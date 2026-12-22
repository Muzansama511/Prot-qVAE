"""Fine-tune RFD4-Proteina's VAE on CA-displacement reconstruction (no VQ).

Uses the local Prot-qVAE atom14 data (no ESM). The pretrained encoder and decoder are
trainable. Decoder CA inputs are fully masked; the decoder predicts CA_i - CA_{i-1} from
the continuous VAE latent, with CA_0 at the origin. RFD4's structure/sequence/atom losses
are kept, and the CA-shift L2 is upweighted (default 10x).
"""
import os

os.environ.setdefault("DISABLE_CUEQUIVARIANCE", "1")

import argparse
import torch

import data
from rfd4_cashift import CAShiftAutoEncoder, ca_shift_losses
from rfd4_vq import batch_of, load_pretrained_ae

CKPT = "/home/dshah/.cache/opencode/models/rfd4_proteina_ae-ema.ckpt"
RFD4_REPO = "/home/dshah/RFD4-Proteina"


def cfg_ae_from_configs(nn_ae_path, train_cfg_path):
    """Build cfg_ae from RFD4-Proteina YAMLs when the pretrained checkpoint is unavailable.

    Args:
        nn_ae_path: architecture YAML (configs/nn_ae/*.yaml).
        train_cfg_path: RFD4 training YAML; its `loss` block carries the AE loss weights.
    Returns:
        OmegaConf DictConfig with keys latent_z_dim, nn_ae and loss.
    The root latent_z_dim resolves the ${..latent_z_dim} interpolation inside nn_ae; the
    small-model overrides replace it afterwards.
    """
    from omegaconf import OmegaConf

    return OmegaConf.create({
        "latent_z_dim": 32,
        "nn_ae": OmegaConf.load(nn_ae_path),
        "loss": OmegaConf.load(train_cfg_path).loss,
    })



def save_checkpoint(model, args, step, name="cashift.ckpt"):
    """Save encoder + decoder; no codebook is used in this variant."""
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, name)
    torch.save(
        {
            "step": step,
            "ca_shift_weight": args.ca_shift_weight,
            "local_weight": args.local_weight,
            "local_delta": args.local_delta,
            "encoder": model.ae.encoder.state_dict(),
            "decoder": model.ae.decoder.state_dict(),
            "ca_shift": model.ca_shift_linear.state_dict(),
            "cfg_ae": model.ae.cfg_ae,
        },
        path,
    )
    return path


@torch.no_grad()
def evaluate(model, d, idx, device, batch_size, max_batches, ca_shift_weight, local_weight=1.0,
             local_delta=1.0):
    """Average validation metrics over a fixed subset."""
    model.eval()
    sums, n = {}, 0
    for start in range(0, min(len(idx), batch_size * max_batches), batch_size):
        batch = batch_of(d, idx[start : start + batch_size], device)
        _, metrics = ca_shift_losses(
            model, batch, ca_shift_weight=ca_shift_weight, local_weight=local_weight,
            local_delta=local_delta, deterministic=True
        )
        for k, v in metrics.items():
            sums[k] = sums.get(k, 0.0) + v
        n += 1
    return {k: v / max(n, 1) for k, v in sums.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=CKPT)
    p.add_argument("--resume", default="", help="continue from a saved CA-shift checkpoint")
    p.add_argument("--out", default="runs/rfd4_cashift")
    p.add_argument("--steps", type=int, default=20, help="total step count, including resumed steps")
    p.add_argument("--batch-size", type=int, default=2, help="micro-batch size")
    p.add_argument("--grad-accum", type=int, default=1, help="micro-batches per optimizer step")
    p.add_argument("--lr", type=float, default=1e-6)
    p.add_argument("--ca-shift-weight", type=float, default=10.0)
    p.add_argument("--local-weight", type=float, default=1.0,
                   help="weight of the residue-frame Huber term (all atoms except CA)")
    p.add_argument("--local-delta", type=float, default=1.0,
                   help="Huber delta in Angstrom for the residue-frame term")
    p.add_argument("--val-batches", type=int, default=2)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--save-every", type=int, default=0, help="0 saves only at the end")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--from-scratch", action="store_true", help="random-init AE (same architecture), do not load pretrained weights")
    p.add_argument("--nn-ae-config", default=os.path.join(RFD4_REPO, "configs/nn_ae/nn_130m_unified.yaml"),
                   help="architecture YAML used by --from-scratch when the checkpoint is missing")
    p.add_argument("--train-config", default=os.path.join(RFD4_REPO, "configs/training_ae.yaml"),
                   help="RFD4 training YAML whose loss block is used when the checkpoint is missing")
    p.add_argument("--train-size", type=int, default=0, help="0 uses full train split; otherwise train on this many proteins")
    p.add_argument("--model-scale", choices=["full", "small"], default="full",
                   help="full=original RFD4 AE (257M); small=drastically reduced for ~600k-token dataset")
    args = p.parse_args()
    if args.grad_accum < 1 or args.batch_size < 1:
        raise ValueError("--batch-size and --grad-accum must be positive")

    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={dev} torch={torch.__version__}")

    d = data.load(with_esm=False)
    train_idx = data.split_index(d, "train")
    val_idx = data.split_index(d, "val")
    if args.train_size and 0 < args.train_size < len(train_idx):
        train_idx = train_idx[torch.randperm(len(train_idx))[:args.train_size]]
        print(f"train subset={len(train_idx)} (from full train split, seeded) val={len(val_idx)} (no ESM)")
    else:
        print(f"train={len(train_idx)} val={len(val_idx)} (no ESM)")

    if args.from_scratch:
        if os.path.exists(args.ckpt):
            ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
            cfg = ckpt["hyper_parameters"]["cfg_ae"]
        else:
            print(f"checkpoint {args.ckpt} not found; building cfg_ae from "
                  f"{args.nn_ae_config} + {args.train_config}")
            cfg = cfg_ae_from_configs(args.nn_ae_config, args.train_config)
        if args.model_scale == "small":
            from omegaconf import OmegaConf
            # resolve=False avoids unrelated custom interpolations (e.g. bucketize) in the full config.
            cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
            # Drastically reduced for ~602k supervised residue tokens (6.3k proteins total; 1k-protein run).
            cfg.nn_ae.latent_z_dim = 16
            for part in ("encoder", "decoder"):
                p = cfg.nn_ae[part]
                p.nlayers = 4
                p.token_dim = 128
                p.nheads = 4
                p.pair_repr_dim = 64
                p.seq_sep_dim = 16
                p.idx_emb_dim = 32
                # keep dim_cond=128: RFD4 ZeroFeat(cond) hardcodes output dim 128
                p.dim_cond = 128
                p.token_type_emb_dim = 16
                p.charge_emb_dim = 8
                p.latent_z_dim = 16
                p.update_pair_repr = False
                p.use_tri_mult = False
                p.use_qkln = True
            print("model_scale=small (reduced for ~600k-token dataset)")
        from rfproteina.partial_autoencoder.autoencoder import AutoEncoder
        ae = AutoEncoder(cfg_ae=cfg, store_dir=os.path.join(args.out, "tmp_ae"))
        print("init=from_scratch (random weights)")
    else:
        ae, _ = load_pretrained_ae(args.ckpt, store_dir=os.path.join(args.out, "tmp_ae"))
        print("init=pretrained_rfd4_ae")
    model = CAShiftAutoEncoder(ae).to(dev)
    trainable = list(model.parameters())
    nparams = sum(p.numel() for p in trainable)
    print(f"params trainable={nparams/1e6:.2f}M ({nparams:,}) "
          f"(encoder + decoder + ca_shift_head, no VQ; CA-shift weight={args.ca_shift_weight})")
    cfg_ae = model.ae.cfg_ae
    enc_cfg, dec_cfg = cfg_ae.nn_ae.encoder, cfg_ae.nn_ae.decoder
    print(f"arch: latent_z_dim={cfg_ae.nn_ae.latent_z_dim} enc(nlayers={enc_cfg.nlayers} token_dim={enc_cfg.token_dim} nheads={enc_cfg.nheads} pair_repr_dim={enc_cfg.pair_repr_dim}) "
          f"dec(nlayers={dec_cfg.nlayers} token_dim={dec_cfg.token_dim} nheads={dec_cfg.nheads} pair_repr_dim={dec_cfg.pair_repr_dim}) abs_coors={dec_cfg.abs_coors}")

    start_step = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.ae.encoder.load_state_dict(ckpt["encoder"], strict=True)
        model.ae.decoder.load_state_dict(ckpt["decoder"], strict=True)
        model.ca_shift_linear.load_state_dict(ckpt["ca_shift"], strict=True)
        start_step = int(ckpt["step"])
        print(f"resumed {args.resume} at step {start_step}")

    print(f"effective batch: {args.batch_size} x {args.grad_accum} = "
          f"{args.batch_size * args.grad_accum} proteins per optimizer step")

    model.train()
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0, foreach=False)

    base = evaluate(model, d, val_idx, dev, args.batch_size, args.val_batches, args.ca_shift_weight,
                    args.local_weight, args.local_delta)
    print("before:", " ".join(f"{k}={v:.4f}" for k, v in base.items()))

    model.train()
    for step in range(start_step + 1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        metrics = {}
        for _ in range(args.grad_accum):
            sel = torch.randint(0, len(train_idx), (args.batch_size,))
            batch = batch_of(d, train_idx[sel], dev)
            loss, part = ca_shift_losses(
                model, batch, ca_shift_weight=args.ca_shift_weight,
                local_weight=args.local_weight, local_delta=args.local_delta,
                deterministic=True
            )
            (loss / args.grad_accum).backward()
            for key, value in part.items():
                metrics[key] = metrics.get(key, 0.0) + value / args.grad_accum
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

        if step == start_step + 1 or step % args.log_every == 0 or step == args.steps:
            print(f"step {step:5d}: " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
        if args.save_every and step % args.save_every == 0:
            path = save_checkpoint(model, args, step, name=f"cashift_step{step}.ckpt")
            print(f"saved {path}")

    val = evaluate(model, d, val_idx, dev, args.batch_size, args.val_batches, args.ca_shift_weight,
                   args.local_weight, args.local_delta)
    print("after: ", " ".join(f"{k}={v:.4f}" for k, v in val.items()))

    final_step = max(start_step, args.steps)
    path = save_checkpoint(model, args, final_step)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
