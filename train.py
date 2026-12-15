"""Train and evaluate the qVAE (stage 1) on the local machine (MPS if available).

Run, from this directory, with the ml env python:
  python -u train.py --name full_K768 --K 768 --saturate --anneal --patience 6 --soft_steps 3600 \
      --steps 400000 --bs 32 --eval_every 1000 > /Users/deepshah/workspace/tmp/<log> 2>&1
Overfit test on the first N usable proteins: add --overfit N (evaluates on those same proteins).
Controls: --quant none (no quantisation), --quant off (ESM-2 only), --no_esm (dictionary only).
Structure-only model with a 256-entry dictionary on the pilot set plus data/more, FAPE in the global
frame only and a per-residue self FAPE (no ESM-2 anywhere):
  python -u train.py --name K256_noesm_gfape --K 256 --no_esm --extra data/more --fape_global \\
      --saturate --anneal --patience 6 --soft_steps 3600 --steps 400000 --bs 32 --eval_every 1000
Stage 2 (decoder recycling on a trained model):
  python -u train.py --name full_K768_recycle --init runs/full_K768/ckpt.pt \\
      --recycle 5 --rec_start 500 --rec_lr_mult 10 --huber 1.0 --local_w 4 --hard_only --saturate --anneal --patience 6 --lr 1e-4 \\
      --steps 400000 --bs 32 --eval_every 1000

Writes runs/<name>/log.jsonl (one line per evaluation), ckpt.pt (latest) and, with --saturate,
best.pt (lowest all-atom RMSD with hard codes).

Schedules. Temperature: tau0 -> tau1 with soft Gumbel mixtures over the soft phase (--soft_steps, or
--soft_frac of --steps), then one-hot straight-through samples. --hard_only skips the soft phase.
Learning rates live in runs/<name>/lr.json ({"lr", "rec_lr"}), written at start from --lr and
--rec_lr_mult and re-read at the start of every epoch (train proteins / batch size steps), so the
file can be edited while training runs; the plateau rule halves both values in the file.
Schedule on top of the file values: cosine over --steps by default; with --saturate it is constant after a 500-step
warm-up and the run stops after --patience evaluations without a 1% gain; adding --anneal halves
the learning rate at each such plateau and stops only at --min_lr_frac of the starting rate.

Index:
  batch_of      move one batch of proteins to the device
  schedule      temperature, quantiser mode and KL weight for a step
  losses        forward pass plus local, FAPE, KL and dictionary-usage losses
  write_lrs     write runs/<name>/lr.json
  read_lrs      read it back, keeping the current values if it is unreadable
  kabsch_rmsd   RMSD after optimal superposition (numpy)
  chi1          chi-1 dihedral from atom14 coordinates (numpy)
  ca_lddt       C-alpha lDDT (numpy)
  evaluate      hard-code metrics over a set of proteins
  main          argument parsing and the training loop
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F
import data, geom
from model import QVAE

HERE = os.path.dirname(os.path.abspath(__file__))


def batch_of(d, idx, dev):
    """Index the data dict d with protein indices idx and move the tensors needed for a step to dev.
    ESM-2 is converted to float32. Returns a dict (esm is None if d has no embeddings)."""
    b = {k: d[k][idx].to(dev) for k in ("local", "glob", "mask", "resolved", "pad", "aatype", "gap")}
    b["esm"] = d["esm"][idx].to(dev).float() if "esm" in d else None
    return b


def schedule(step, steps, a):
    """Returns (tau, mode, kl_weight) for a step. mode is 'soft' during the soft phase (tau decays
    exponentially from tau0 to tau1 and the KL weight ramps down to 0) and 'st' afterwards."""
    if a.hard_only:
        return a.tau1, "st", 0.0
    f = step / (a.soft_steps / a.soft_frac) if a.soft_steps else step / steps
    if f < a.soft_frac:
        tau = a.tau0 * (a.tau1 / a.tau0) ** (f / a.soft_frac)
        return tau, "soft", a.kl * (1 - f / a.soft_frac)
    return a.tau1, "st", 0.0


def losses(model, b, perm, tau, mode, fape_w, n_cycles=1, huber=0.0, full_fape=True):
    """One forward pass. Picks the symmetric-atom naming closest to the prediction, then returns
    (out, pred_local, pred_global, true_global, atom_mask, logits) where out holds scalars:
      local  mean atom distance in the previous residue's frame (Angstrom); always reported
      local_loss  the local term actually optimised: `local`, or the Huber loss if huber > 0 (delta
             in Angstrom)
      fape   frame-aligned point error on the composed structure over all residue frames
             (Angstrom, capped at 10); zero if full_fape is False (it is the costly term)
      fape_g  the same error in the global (first-residue) frame only, not capped (Angstrom)
      fape_self  error of each residue's own atoms in its own frame (Angstrom)
      kl     per-residue KL of the code distribution to uniform
      usage  KL of the batch-average code distribution to uniform (0 = every entry used equally)
    n_cycles is the number of decoder passes (1 = no recycling). fape_w is unused here; the weights
    are applied in main."""
    pred, logits = model(b["local"], b["mask"], b["gap"], b["pad"], b["esm"], tau, mode, n_cycles,
                         b["resolved"])
    use_alt, idx = geom.pick_naming(pred.detach(), b["local"], b["mask"], b["aatype"], perm)
    tl, tm = geom.apply_naming(b["local"], b["mask"], use_alt, idx)
    tg, _ = geom.apply_naming(b["glob"], b["mask"], use_alt, idx)
    out = {"local": geom.local_loss(pred, tl, tm)}
    out["local_loss"] = geom.huber_loss(pred, tl, tm, huber) if huber > 0 else out["local"]
    pg = geom.compose(pred, b["resolved"])
    out["fape"] = geom.fape(pg, tg, tm, b["resolved"]) if full_fape else torch.zeros((), device=pred.device)
    out["fape_g"] = geom.fape_global(pg, tg, tm)
    out["fape_self"] = geom.fape_self(pred, tl, tm)
    out["kl"] = torch.zeros((), device=pred.device); out["usage"] = torch.zeros((), device=pred.device)
    if logits is not None:
        lp = F.log_softmax(logits.float(), -1)
        kl = (lp.exp() * (lp + math.log(model.K))).sum(-1)
        out["kl"] = (kl * b["resolved"]).sum() / b["resolved"].sum()
        qbar = (lp.exp() * b["resolved"][..., None]).sum((0, 1)) / b["resolved"].sum()
        out["usage"] = (qbar * ((qbar + 1e-9).log() + math.log(model.K))).sum()
    return out, pred, pg, tg, tm, logits


def write_lrs(path, lrs):
    """Write the learning-rate file: JSON with "lr" (everything except the recycling input layer)
    and "rec_lr" (rec_in, the layer that reads the recycled coordinates)."""
    with open(path, "w") as f:
        json.dump(lrs, f, indent=1)


def read_lrs(path, current):
    """Read the learning-rate file. Returns {"lr", "rec_lr"} as floats; if the file is missing,
    half-written or has no usable numbers, keeps `current` and says so."""
    try:
        with open(path) as f:
            new = json.load(f)
        return {k: float(new.get(k, current[k])) for k in current}
    except Exception as e:
        print(f"could not read {path} ({e!r}); keeping {current}", flush=True)
        return dict(current)


def kabsch_rmsd(a, b):
    """RMSD in Angstrom between point sets a, b (n, 3) after optimal rigid superposition."""
    a = a - a.mean(0); b = b - b.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    s[-1] *= np.sign(np.linalg.det(u @ vt))
    return float(np.sqrt(max((a ** 2).sum() + (b ** 2).sum() - 2 * s.sum(), 0) / len(a)))


def chi1(x):
    """Chi-1 in degrees from atom14 coordinates x (n, 14, 3), using N, CA, CB and slot 5."""
    b0 = x[:, 1] - x[:, 0]; b1 = x[:, 4] - x[:, 1]; b2 = x[:, 5] - x[:, 4]
    n1 = np.cross(b0, b1); n2 = np.cross(b1, b2)
    m = np.cross(n1, b1 / np.linalg.norm(b1, axis=-1, keepdims=True).clip(1e-6))
    return np.degrees(np.arctan2((m * n2).sum(-1), (n1 * n2).sum(-1)))


def ca_lddt(p, t):
    """C-alpha lDDT between predicted p and true t (n, 3): fraction of pairs within 15 Angstrom in
    the truth whose distance is preserved to 0.5, 1, 2, 4 Angstrom, averaged over the four cutoffs."""
    dp = np.linalg.norm(p[:, None] - p[None], axis=-1); dt = np.linalg.norm(t[:, None] - t[None], axis=-1)
    sel = (dt < 15) & ~np.eye(len(t), dtype=bool)
    diff = np.abs(dp - dt)[sel]
    return float(np.mean([(diff < c).mean() for c in (0.5, 1, 2, 4)]))


@torch.no_grad()
def evaluate(model, d, idx, perm, dev, bs=128, n_cycles=1):
    """Evaluate with hard (argmax) codes on proteins idx. Returns a dict of means over proteins:
    local_A, fape (all residue frames, capped), fape_g (global frame only), fape_self (own atoms in
    own frame), rmsd_all / rmsd_bb (N, CA, C, O) / rmsd_ca after superposition (Angstrom),
    rmsd_all_median, lddt_ca, chi1_ok (fraction within 20 degrees), and for a dictionary model
    codes_used and perplexity (effective number of entries). With n_cycles > 1 (recycling) the metrics
    are for n_cycles decoder passes and rmsd_all_c1 is the all-atom RMSD of a single pass, for
    comparison. Leaves the model in train mode."""
    model.eval()
    acc = {k: [] for k in ("local_A", "fape", "fape_g", "fape_self", "rmsd_all", "rmsd_bb", "rmsd_ca", "lddt_ca", "chi1_ok")}
    counts = torch.zeros(model.K if model.quant == "gumbel" else 1)
    for s in range(0, len(idx), bs):
        b = batch_of(d, idx[s:s + bs], dev)
        out, pred, pg, tg, tm, logits = losses(model, b, perm, 1.0, "hard", 1.0, n_cycles)
        if n_cycles > 1:
            _, _, pg1, tg1, tm1, _ = losses(model, b, perm, 1.0, "hard", 1.0, 1)
            pg1, tg1, tm1 = pg1.cpu().numpy(), tg1.cpu().numpy(), tm1.cpu().numpy()
            acc.setdefault("rmsd_all_c1", []).extend(kabsch_rmsd(pg1[i][tm1[i]], tg1[i][tm1[i]]) for i in range(len(pg1)))
        acc["local_A"].append(out["local"].item()); acc["fape"].append(out["fape"].item())
        acc["fape_g"].append(out["fape_g"].item()); acc["fape_self"].append(out["fape_self"].item())
        if logits is not None:
            codes = logits.argmax(-1)[b["resolved"]].cpu()
            counts += torch.bincount(codes, minlength=model.K).float()
        pg, tg, tm = pg.cpu().numpy(), tg.cpu().numpy(), tm.cpu().numpy()
        for i in range(len(pg)):
            m = tm[i]
            acc["rmsd_all"].append(kabsch_rmsd(pg[i][m], tg[i][m]))
            mb = m.copy(); mb[:, 4:] = False
            acc["rmsd_bb"].append(kabsch_rmsd(pg[i][mb], tg[i][mb]))
            acc["rmsd_ca"].append(kabsch_rmsd(pg[i][m[:, 1], 1], tg[i][m[:, 1], 1]))
            acc["lddt_ca"].append(ca_lddt(pg[i][m[:, 1], 1], tg[i][m[:, 1], 1]))
            r = m[:, :6].all(-1)
            if r.any():
                dchi = np.abs((chi1(pg[i][r]) - chi1(tg[i][r]) + 180) % 360 - 180)
                acc["chi1_ok"].append(float((dchi < 20).mean()))
    res = {k: float(np.mean(v)) for k, v in acc.items()}
    res["rmsd_all_median"] = float(np.median(acc["rmsd_all"]))
    if model.quant == "gumbel":
        p = counts / counts.sum()
        res["codes_used"] = int((counts > 0).sum()); res["perplexity"] = float(torch.exp(-(p[p > 0] * p[p > 0].log()).sum()))
    model.train()
    return res


def main():
    """Parse arguments, load data, train, and write the log and checkpoints under runs/<name>/.
    Loss = local_w * local_loss + fape_w * fape (on the last recycling pass only; with --fape_global
    the FAPE term is fape_w * fape_g + self_w * fape_self instead, see losses) + kl_weight * kl + usage_w * usage (the last two only when
    the encoder is trained). With --recycle R the first --rec_start steps use one decoder pass, then
    each step uses 1 + min(R, round(Gamma(3))) passes; evaluation uses 1 + R; learning rates come from lr.json (see the file header). --freeze_encoder trains the decoder side only, on the
    encoder's best-scoring codes. --extra FOLDER appends the proteins of a second set (build_more.py)
    to the training data; validation is always the pilot set's."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--quant", default="gumbel", choices=["gumbel", "none", "off"])
    ap.add_argument("--no_esm", action="store_true")
    ap.add_argument("--extra", default="")
    ap.add_argument("--fape_global", action="store_true")
    ap.add_argument("--self_w", type=float, default=1.0)
    ap.add_argument("--K", type=int, default=768)
    ap.add_argument("--d_code", type=int, default=64)
    ap.add_argument("--width", type=int, default=384)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--tau0", type=float, default=2.0)
    ap.add_argument("--tau1", type=float, default=0.3)
    ap.add_argument("--soft_frac", type=float, default=0.6)
    ap.add_argument("--kl", type=float, default=1e-3)
    ap.add_argument("--fape_w", type=float, default=1.0)
    ap.add_argument("--usage_w", type=float, default=0.2)
    ap.add_argument("--saturate", action="store_true")
    ap.add_argument("--soft_steps", type=int, default=0)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--anneal", action="store_true")
    ap.add_argument("--min_lr_frac", type=float, default=0.03)
    ap.add_argument("--init", default="")
    ap.add_argument("--hard_only", action="store_true")
    ap.add_argument("--recycle", type=int, default=0)
    ap.add_argument("--rec_start", type=int, default=500)
    ap.add_argument("--freeze_encoder", action="store_true")
    ap.add_argument("--huber", type=float, default=0.0)
    ap.add_argument("--local_w", type=float, default=1.0)
    ap.add_argument("--rec_lr_mult", type=float, default=1.0)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--overfit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    out_dir = os.path.join(HERE, "runs", a.name); os.makedirs(out_dir, exist_ok=True)
    d = data.load_all(a.extra, with_esm=not a.no_esm or a.quant == "off")
    tr, va = data.split_index(d, "train"), data.split_index(d, "val")
    if a.overfit:
        tr = torch.where(d["keep"])[0][:a.overfit]; va = tr
    print(f"device {dev}  train {len(tr)}  val {len(va)}  args {vars(a)}", flush=True)
    model = QVAE(K=a.K, width=a.width, depth=a.depth, d_code=a.d_code, quant=a.quant,
                 use_esm=not a.no_esm, recycle=a.recycle).to(dev)
    if a.init:
        missing = model.load_state_dict(torch.load(a.init, map_location=dev)["model"], strict=False)
        assert not missing.unexpected_keys and all(k.startswith("rec_in") for k in missing.missing_keys), missing
        print(f"initialised from {a.init}", flush=True)
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M", flush=True)
    if a.freeze_encoder:
        for n_, p in model.named_parameters():
            p.requires_grad = not n_.startswith(("enc", "gap_emb", "codebook"))
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable {sum(p.numel() for p in params) / 1e6:.2f}M", flush=True)
    new = ("rec_in",)
    rec = [p for n_, p in model.named_parameters() if p.requires_grad and n_.startswith(new)]
    rest = [p for n_, p in model.named_parameters() if p.requires_grad and not n_.startswith(new)]
    groups = [{"params": rest, "key": "lr"}] + ([{"params": rec, "key": "rec_lr"}] if rec else [])
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=0.01, fused=True)
    n_eval = a.recycle + 1
    perm = geom.swap_table()
    log = open(os.path.join(out_dir, "log.jsonl"), "a"); t0 = time.time(); run = {}
    best, bad, stop = float("inf"), 0, False
    lr_path = os.path.join(out_dir, "lr.json")
    lrs = {"lr": a.lr, "rec_lr": a.lr * a.rec_lr_mult}
    write_lrs(lr_path, lrs)
    epoch_steps = max(1, len(tr) // a.bs)
    print(f"learning rates in {lr_path}, re-read every {epoch_steps} steps (one epoch)", flush=True)
    for step in range(1, a.steps + 1):
        if (step - 1) % epoch_steps == 0:
            new = read_lrs(lr_path, lrs)
            if new != lrs:
                print(f"step {step}: learning rates from file {new}", flush=True)
            lrs = new
        if a.saturate:
            factor = min(step / 500, 1.0)
        else:
            factor = min(step / 500, 0.5 * (1 + math.cos(math.pi * step / a.steps)) + 0.02)
        lr = lrs["lr"] * factor
        for g in opt.param_groups:
            g["lr"] = lrs[g["key"]] * factor
        tau, mode, klw = schedule(step, a.steps, a)
        b = batch_of(d, tr[torch.randint(len(tr), (a.bs,))], dev)
        if a.freeze_encoder:
            mode = "hard"
        n_cyc = 1 + min(a.recycle, int(round(np.random.gamma(3.0)))) if a.recycle and step >= a.rec_start else 1
        out, *_ = losses(model, b, perm, tau, mode, a.fape_w, n_cyc, a.huber, not a.fape_global)
        if a.fape_global:
            loss = a.local_w * out["local_loss"] + a.fape_w * out["fape_g"] + a.self_w * out["fape_self"]
        else:
            loss = a.local_w * out["local_loss"] + a.fape_w * out["fape"]
        if not a.freeze_encoder:
            loss = loss + klw * out["kl"] + a.usage_w * out["usage"]
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        for k, v in out.items():
            run[k] = 0.98 * run.get(k, v.item()) + 0.02 * v.item()
        if step % 100 == 0:
            print(f"step {step} tau {tau:.2f} {mode} local {run['local']:.3f} fape {run['fape']:.3f} "
                  f"fape_g {run['fape_g']:.3f} self {run['fape_self']:.3f} kl {run['kl']:.2f} usage {run['usage']:.2f} {(time.time() - t0) / step:.3f}s/step", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            res = evaluate(model, d, va, perm, dev, n_cycles=n_eval)
            res.update(step=step, tau=tau, mode=mode, train_local=run["local"], train_fape=run["fape"], train_fape_g=run["fape_g"],
                       train_fape_self=run["fape_self"], lr=lr)
            if a.saturate and mode == "st":
                if res["rmsd_all"] < best * 0.99:
                    best, bad = res["rmsd_all"], 0
                    torch.save({"model": model.state_dict(), "args": vars(a), "step": step, "eval": res},
                               os.path.join(out_dir, "best.pt"))
                else:
                    bad += 1
                    if bad >= a.patience and a.anneal and lrs["lr"] * 0.5 >= a.lr * a.min_lr_frac:
                        lrs = {k: v * 0.5 for k, v in read_lrs(lr_path, lrs).items()}; bad = 0
                        write_lrs(lr_path, lrs)
                        print(f"plateau at step {step}: learning rates halved -> {lrs}", flush=True)
                    stop = bad >= a.patience
                    if stop:
                        print(f"STOP at step {step}: saturated, best rmsd_all {best:.3f}", flush=True)
            print("EVAL " + json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in res.items()}),
                  flush=True)
            log.write(json.dumps(res) + "\n"); log.flush()
            torch.save({"model": model.state_dict(), "args": vars(a), "step": step},
                       os.path.join(out_dir, "ckpt.pt"))
            if stop:
                break


if __name__ == "__main__":
    main()
