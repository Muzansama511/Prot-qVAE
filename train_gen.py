"""Stage 2: train the generator ("translator") that predicts each residue's dictionary code from
ESM-2 embeddings alone, then check the structure the frozen stage 1 decoder builds from those codes.

Targets are the code distributions that a trained stage 1 encoder assigns to the true structure
(soft targets: softmax of the encoder's logits at temperature --t_target; 0 = one-hot argmax code).
The generator never sees coordinates. Only the generator is trained; the stage 1 model is frozen
and its decoder is used only to score the result. --extra data/more appends the proteins built by
build_more.py to the training set; validation proteins are always the pilot set's.

Run (local, MPS) from the project folder, which holds data.py, geom.py, model.py, train.py, data/
and runs/:
    /Users/deepshah/miniconda3/envs/ml/bin/python -u train_gen.py --name gen_d4_more \\
        --qvae runs/full_K768/ckpt.pt --extra data/more --width 192 --depth 4 --heads 6 --p_drop 0.2 \\
        --t_target 1.0 --steps 20000 --bs 32 --lr 3e-4 > /Users/deepshah/workspace/tmp/<date>_qvae_gen_d4_more.log 2>&1

Writes runs/<name>/log.jsonl (one line per evaluation), ckpt.pt (latest) and best.pt (lowest
validation all-atom RMSD of generator -> decoder), relative to the current directory.

Index:
    Generator      ESM-2 (B, L, 1280) -> logits over the K codes (B, L, K); encoder-only transformer
    Pipe           generator -> argmax code -> frozen stage 1 decoder, with QVAE's forward signature
                   so train.evaluate can score the resulting structure
    encoder_codes  the frozen stage 1 encoder's argmax code for every residue of every protein
    load_all       the pilot set, optionally with a second set (build_more.py) appended as training data
    code_metrics   cross-entropy, top-1 and top-5 accuracy of the generator against those codes
    main           argument parsing, training loop, evaluation, checkpoints
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import data, geom
from model import QVAE, Trunk
from train import batch_of, evaluate


class Generator(nn.Module):
    """Encoder-only transformer from ESM-2 embeddings to code logits.
    forward(esm (B, L, d_esm) float, pad (B, L) bool, True = real residue) -> (B, L, K) logits.
    The input is layer-normalised, dropped out with probability p_drop (training only) and projected
    to `width`; then `depth` transformer blocks (model.Trunk) and a linear head."""
    def __init__(self, K=768, width=512, depth=12, heads=8, d_esm=1280, p_drop=0.1):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(d_esm), nn.Dropout(p_drop), nn.Linear(d_esm, width))
        self.trunk = Trunk(width, depth, heads)
        self.out = nn.Linear(width, K)

    def forward(self, esm, pad):
        return self.out(self.trunk(self.inp(esm), pad))


class Pipe(nn.Module):
    """Generator followed by the frozen stage 1 decoder. Has QVAE's forward signature and the K and
    quant attributes so that train.evaluate can be used unchanged: forward(local, mask, gap, pad,
    esm, ...) -> (predicted local coordinates (B, L, 14, 3) in Angstrom, generator logits). The
    coordinates passed in are ignored; the structure comes only from ESM-2."""
    def __init__(self, gen, base):
        super().__init__()
        self.gen, self.base, self.K, self.quant = gen, base, base.K, "gumbel"

    def forward(self, local, mask, gap, pad, esm, tau=1.0, mode="hard", n_cycles=1, resolved=None):
        logits = self.gen(esm, pad)
        return self.base.decode(self.base.codebook(logits.argmax(-1)), esm, pad), logits


@torch.no_grad()
def encoder_codes(base, d, dev, bs=256):
    """Argmax code of the frozen stage 1 encoder for every residue. d is the dict from data.load.
    Returns a (N, L) long tensor on the CPU; entries at unresolved or padding positions are
    meaningless and must be masked with d['resolved']."""
    out = []
    for s in range(0, len(d["pad"]), bs):
        b = batch_of(d, torch.arange(s, min(s + bs, len(d["pad"]))), dev)
        out.append(base.encode(b["local"], b["mask"], b["gap"], b["pad"]).argmax(-1).cpu())
    return torch.cat(out)


def load_all(extra):
    """data.load() for the pilot set; if `extra` is a folder holding atom14.npz and esm.npz in the
    same formats (from build_more.py), load it too and append its proteins. Returns the usual dict
    (see data.load); tensors are concatenated along the protein axis, split and ids as numpy arrays.
    The extra proteins all carry split 'train'. Needs about 2.5 GB more memory per 10,000 proteins."""
    d = data.load()
    if extra:
        data.ATOM14, data.ESM = os.path.join(extra, "atom14.npz"), os.path.join(extra, "esm.npz")
        e = data.load()
        d = {k: np.concatenate([d[k], e[k]]) if isinstance(d[k], np.ndarray) else torch.cat([d[k], e[k]]) for k in d}
    return d


@torch.no_grad()
def code_metrics(gen, d, codes, idx, dev, bs=256):
    """Cross-entropy (nats), top-1 and top-5 accuracy of the generator against the encoder's codes,
    over the resolved residues of proteins idx. Returns a dict {ce, top1, top5}. Leaves gen in train
    mode."""
    gen.eval()
    ce = top1 = top5 = n = 0
    for s in range(0, len(idx), bs):
        i = idx[s:s + bs]
        res = d["resolved"][i].to(dev)
        logits = gen(d["esm"][i].to(dev).float(), d["pad"][i].to(dev))[res].float()
        y = codes[i].to(dev)[res]
        ce += F.cross_entropy(logits, y, reduction="sum").item()
        top = logits.topk(5, -1).indices
        top1 += (top[:, 0] == y).sum().item(); top5 += (top == y[:, None]).any(-1).sum().item(); n += len(y)
    gen.train()
    return {"ce": ce / n, "top1": top1 / n, "top5": top5 / n}


def main():
    """Train the generator. Loss: cross-entropy between the generator's logits and the stage 1
    encoder's code distribution softmax(encoder logits / --t_target), computed on the fly for each
    batch, over resolved residues; with --t_target 0 the target is the encoder's argmax code
    (optional label smoothing). The reported code metrics are always against the argmax code. Learning rate: linear
    warm-up over 500 steps, then cosine to zero at --steps. Every --eval_every steps: code metrics on
    validation proteins and on a fixed sample of 300 training proteins, and the structure metrics of
    generator -> decoder on validation proteins (train.evaluate). Side effects: writes
    runs/<name>/{log.jsonl, ckpt.pt, best.pt}."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--qvae", default="runs/full_K768/ckpt.pt")
    ap.add_argument("--extra", default="")
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--p_drop", type=float, default=0.1)
    ap.add_argument("--smooth", type=float, default=0.0)
    ap.add_argument("--t_target", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    d = load_all(a.extra); perm = geom.swap_table()
    tr, va = data.split_index(d, "train"), data.split_index(d, "val")
    tr_s = tr[torch.randperm(len(tr), generator=torch.Generator().manual_seed(0))[:300]]

    ck = torch.load(a.qvae, map_location="cpu"); q = ck["args"]
    base = QVAE(K=q["K"], width=q["width"], depth=q["depth"], d_code=q["d_code"])
    base.load_state_dict(ck["model"]); base.to(dev).eval()
    for p in base.parameters():
        p.requires_grad_(False)
    codes = encoder_codes(base, d, dev)
    ref = evaluate(base, d, va, perm, dev); base.eval()
    print(f"device {dev}  train {len(tr)}  val {len(va)}  args {vars(a)}", flush=True)
    print("REF true codes -> decoder, val: " + json.dumps({k: round(v, 3) for k, v in ref.items()}), flush=True)

    gen = Generator(base.K, a.width, a.depth, a.heads, d["esm"].shape[-1], a.p_drop).to(dev)
    pipe = Pipe(gen, base)
    print(f"generator params {sum(p.numel() for p in gen.parameters()) / 1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(gen.parameters(), lr=a.lr, weight_decay=a.wd, fused=True)
    out_dir = os.path.join("runs", a.name); os.makedirs(out_dir, exist_ok=True)
    log = open(os.path.join(out_dir, "log.jsonl"), "a")
    best = float("inf"); t0 = time.time(); run = 0.0
    gen.train()
    for step in range(1, a.steps + 1):
        lr = a.lr * min(step / 500, 0.5 * (1 + math.cos(math.pi * step / a.steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        i = tr[torch.randint(len(tr), (a.bs,))]
        res = d["resolved"][i].to(dev)
        logits = gen(d["esm"][i].to(dev).float(), d["pad"][i].to(dev))[res].float()
        if a.t_target > 0:
            with torch.no_grad():
                b = batch_of(d, i, dev)
                tgt = F.softmax(base.encode(b["local"], b["mask"], b["gap"], b["pad"])[res].float() / a.t_target, -1)
            loss = -(tgt * F.log_softmax(logits, -1)).sum(-1).mean()
        else:
            loss = F.cross_entropy(logits, codes[i].to(dev)[res], label_smoothing=a.smooth)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(gen.parameters(), 1.0); opt.step()
        run += loss.item()
        if step % 100 == 0:
            print(f"step {step} lr {lr:.2e} ce {run / 100:.3f} {(time.time() - t0) / step:.3f}s/step", flush=True); run = 0.0
        if step % a.eval_every == 0 or step == a.steps:
            r = {"step": step, **{"val_" + k: v for k, v in code_metrics(gen, d, codes, va, dev).items()},
                 **{"train_" + k: v for k, v in code_metrics(gen, d, codes, tr_s, dev).items()},
                 **evaluate(pipe, d, va, perm, dev)}
            base.eval(); gen.train()
            print("EVAL " + json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}), flush=True)
            log.write(json.dumps(r) + "\n"); log.flush()
            state = {"gen": gen.state_dict(), "args": vars(a), "step": step, "eval": r}
            torch.save(state, os.path.join(out_dir, "ckpt.pt"))
            if r["rmsd_all"] < best:
                best = r["rmsd_all"]; torch.save(state, os.path.join(out_dir, "best.pt"))


if __name__ == "__main__":
    main()
