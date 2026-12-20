"""Fine-tune RFD4-Proteina's AE decoder on a Foldseek-style 512-code VQ latent.

Uses the local Prot-qVAE atom14 data (no ESM embeddings). The pretrained RFD4
encoder is frozen; encoder means are k-means quantised into a 512-entry codebook,
and the decoder is fine-tuned on RFD4's original decoder targets with a VQ
commitment loss. Run with:

    python -u train_rfd4_vq.py --steps 20 --batch-size 2

The first run fits the codebook on a subset of training latents, so expect a
short setup phase before step 1. Pass --resume to continue from a saved
checkpoint; --grad-accum increases the number of distinct proteins per update
without increasing GPU memory.
"""
import os

os.environ.setdefault("DISABLE_CUEQUIVARIANCE", "1")

import argparse
import torch

import data
from rfd4_vq import batch_of, init_codebook, load_pretrained_ae, vq_losses, VQAutoEncoder

CKPT = "/home/dshah/.cache/opencode/models/rfd4_proteina_ae-ema.ckpt"


def save_checkpoint(vqae, args, step, name="vq512.ckpt"):
    """Save decoder + codebook; the pretrained encoder is unchanged."""
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, name)
    torch.save(
        {
            "step": step,
            "k": args.k,
            "latent_z_dim": vqae.ae.latent_dim,
            "decoder": vqae.ae.decoder.state_dict(),
            "codebook": vqae.codebook.state_dict(),
            "cfg_ae": vqae.ae.cfg_ae,
        },
        path,
    )
    return path


@torch.no_grad()
def evaluate(vqae, d, idx, device, batch_size, max_batches):
    """Average validation metrics over a small fixed subset."""
    vqae.eval()
    sums, n = {}, 0
    for start in range(0, min(len(idx), batch_size * max_batches), batch_size):
        batch = batch_of(d, idx[start : start + batch_size], device)
        _, metrics = vq_losses(vqae, batch)
        for k, v in metrics.items():
            sums[k] = sums.get(k, 0.0) + v
        n += 1
    vqae.train()
    vqae.ae.encoder.eval()
    return {k: v / max(n, 1) for k, v in sums.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=CKPT)
    p.add_argument("--resume", default="", help="continue from a saved VQ checkpoint")
    p.add_argument("--out", default="runs/rfd4_vq512")
    p.add_argument("--steps", type=int, default=20, help="total step count, including resumed steps")
    p.add_argument("--batch-size", type=int, default=2, help="micro-batch size")
    p.add_argument("--grad-accum", type=int, default=1, help="micro-batches per optimizer step")
    p.add_argument("--k", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--commit-beta", type=float, default=0.25)
    p.add_argument("--init-proteins", type=int, default=512)
    p.add_argument("--max-tokens", type=int, default=20000)
    p.add_argument("--val-batches", type=int, default=2)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--save-every", type=int, default=0, help="0 saves only at the end")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.grad_accum < 1 or args.batch_size < 1:
        raise ValueError("--batch-size and --grad-accum must be positive")

    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={dev} torch={torch.__version__}")

    d = data.load(with_esm=False)
    train_idx = data.split_index(d, "train")
    val_idx = data.split_index(d, "val")
    print(f"train={len(train_idx)} val={len(val_idx)} (no ESM)")

    ae, _ = load_pretrained_ae(args.ckpt, store_dir=os.path.join(args.out, "tmp_ae"))
    vqae = VQAutoEncoder(ae, k=args.k).to(dev)
    print(f"params: decoder={sum(p.numel() for p in ae.decoder.parameters())/1e6:.1f}M "
          f"codebook={args.k * ae.latent_dim/1e3:.1f}K (encoder frozen)")

    start_step = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        if int(ckpt.get("k", args.k)) != args.k:
            raise ValueError(f"checkpoint k={ckpt.get('k')} does not match --k={args.k}")
        vqae.ae.decoder.load_state_dict(ckpt["decoder"], strict=True)
        vqae.codebook.load_state_dict(ckpt["codebook"], strict=True)
        start_step = int(ckpt["step"])
        print(f"resumed {args.resume} at step {start_step}")
    else:
        perm = torch.randperm(len(train_idx))[: args.init_proteins]
        n_tokens = init_codebook(
            vqae, d, train_idx[perm], dev,
            batch_size=args.batch_size, max_tokens=args.max_tokens,
        )
        print(f"k-means init: {n_tokens} latent tokens, k={args.k}, centroids={tuple(vqae.codebook.centroids.shape)}")

    print(f"effective batch: {args.batch_size} x {args.grad_accum} = "
          f"{args.batch_size * args.grad_accum} proteins per optimizer step")

    vqae.train()
    vqae.ae.encoder.eval()
    trainable = list(ae.decoder.parameters()) + [vqae.codebook.centroids]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0, foreach=False)

    base = evaluate(vqae, d, val_idx, dev, args.batch_size, args.val_batches)
    print("before:", " ".join(f"{k}={v:.4f}" for k, v in base.items() if k in
                              ("loss", "commit", "struct_l2", "ce_seq", "seq_rec", "codes_used", "code_perplexity")))

    for step in range(start_step + 1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        metrics = {}
        for _ in range(args.grad_accum):
            sel = torch.randint(0, len(train_idx), (args.batch_size,))
            batch = batch_of(d, train_idx[sel], dev)
            loss, part = vq_losses(vqae, batch, commit_beta=args.commit_beta)
            (loss / args.grad_accum).backward()
            for key, value in part.items():
                metrics[key] = metrics.get(key, 0.0) + value / args.grad_accum
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

        if step == start_step + 1 or step % args.log_every == 0 or step == args.steps:
            print(f"step {step:5d}: " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
        if args.save_every and step % args.save_every == 0:
            path = save_checkpoint(vqae, args, step, name=f"vq512_step{step}.ckpt")
            print(f"saved {path}")

    val = evaluate(vqae, d, val_idx, dev, args.batch_size, args.val_batches)
    print("after: ", " ".join(f"{k}={v:.4f}" for k, v in val.items() if k in
                              ("loss", "commit", "struct_l2", "ce_seq", "seq_rec", "codes_used", "code_perplexity")))

    final_step = max(start_step, args.steps)
    path = save_checkpoint(vqae, args, final_step)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
