"""
Reconstruct one protein through the trained qVAE (encoder -> hard codes -> decoder -> chain
composition) and write the result next to the true structure. Only atoms that exist in the true
structure are written or drawn.

Run:  python reconstruct.py <run_name> [protein_id | median | best | worst] [split] [super | first]
      e.g. python reconstruct.py full_K768 median val first
Alignment: 'super' (default) superposes the prediction on the truth over all atoms; 'first' puts
both structures in the frame of their own first resolved residue (the model's global frame), with
no fitting, so the drift along the chain is visible. Files from 'first' carry the suffix _first.
Writes runs/<run>/recon/<id>_true.pdb, <id>_pred.pdb (superposed on the truth), <id>_both.pdb
(chain A = true, chain B = predicted) and <id>.png. Prints RMSDs and the code chosen per residue.

Index:
  superpose     rigid superposition of one point set onto another
  first_frame   express a structure in the frame of its first resolved residue
  write_pdb     write atom14 coordinates as a PDB file, existing atoms only
  reconstruct   run the model on a set of proteins; return predicted and true global coordinates
  draw          two-view figure of true vs predicted atoms and backbone
  main          pick the protein, write the files, print the summary
"""
import os, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import data, geom
from model import QVAE
from train import batch_of
from build_atom14 import ATOM14, THREE

HERE = os.path.dirname(os.path.abspath(__file__))
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"


def superpose(p, t):
    """Return p (n, 3) rigidly superposed onto t (n, 3), plus (R, pc, tc) so that any x maps to
    (x - pc) @ R + tc, and the RMSD in Angstrom."""
    pc, tc = p.mean(0), t.mean(0)
    u, s, vt = np.linalg.svd((p - pc).T @ (t - tc))
    d = np.sign(np.linalg.det(u @ vt))
    R = u @ np.diag([1, 1, d]) @ vt
    q = (p - pc) @ R + tc
    return q, (R, pc, tc), float(np.sqrt(((q - t) ** 2).sum(-1).mean()))


def first_frame(x, mask):
    """x (L, 14, 3), mask (L, 14). Returns x in the frame built from N, CA, C of the first residue
    that has all three (origin at its CA)."""
    i = int(np.argmax(mask[:, :3].all(-1)))
    t = torch.from_numpy(x[i])
    R, o = geom.frames(t[0], t[1], t[2])
    return geom.to_local(torch.from_numpy(x).reshape(-1, 3), R, o).reshape(x.shape).numpy()


def write_pdb(path, xyz, mask, seq, chain="A", mode="w"):
    """Write atoms where mask is True. xyz (L, 14, 3) Angstrom, mask (L, 14) bool, seq: one-letter
    string of length L. Atom names follow atom14 for each residue type. Appends if mode='a'."""
    n = 0
    with open(path, mode) as f:
        for i, aa in enumerate(seq):
            names = ATOM14.get(aa, ATOM14["G"])
            for k, nm in enumerate(names):
                if mask[i, k]:
                    n += 1
                    x, y, z = xyz[i, k]
                    f.write(f"ATOM  {n:5d} {nm:<4s} {THREE.get(aa, 'UNK')} {chain}{i + 1:4d}    "
                            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {nm[0]:>2s}\n")
        f.write("TER\n")
    return n


@torch.no_grad()
def reconstruct(model, d, idx, n_cycles=1):
    """Encode, take the best-scoring code per residue, decode (n_cycles passes if the model
    recycles), compose. Returns predicted global
    (n, 99, 14, 3), true global with the matching symmetric-atom naming, atom mask (n, 99, 14) and
    codes (n, 99), all numpy."""
    b = batch_of(d, idx, "cpu")
    codes = model.encode(b["local"], b["mask"], b["gap"], b["pad"]).argmax(-1)
    z = model.codebook(codes)
    pred = (model.decode_recycled(z, b["esm"], b["pad"], b["resolved"], n_cycles) if model.recycle
            else model.decode(z, b["esm"], b["pad"]))
    use_alt, ix = geom.pick_naming(pred, b["local"], b["mask"], b["aatype"], geom.swap_table())
    tg, tm = geom.apply_naming(b["glob"], b["mask"], use_alt, ix)
    pg = geom.compose(pred, b["resolved"])
    return pg.numpy(), tg.numpy(), tm.numpy(), codes.numpy()


def draw(path, true, pred, mask, title):
    """Two orthogonal views. true / pred (L, 14, 3) already superposed; only masked atoms shown.
    Lines are the C-alpha trace, dots are all existing atoms."""
    t = true - true[mask].mean(0); p = pred - true[mask].mean(0)
    _, _, vt = np.linalg.svd(t[mask]); t, p = t @ vt.T, p @ vt.T
    ca = mask[:, 1]
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), facecolor="white")
    for ax, (i, j) in zip(axes, [(0, 1), (0, 2)]):
        ax.scatter(t[mask][:, i], t[mask][:, j], s=5, color=BLUE, alpha=0.45, lw=0)
        ax.scatter(p[mask][:, i], p[mask][:, j], s=5, color=ORANGE, alpha=0.45, lw=0)
        ax.plot(t[ca, 1, i], t[ca, 1, j], color=BLUE, lw=2, label="True")
        ax.plot(p[ca, 1, i], p[ca, 1, j], color=ORANGE, lw=2, label="Reconstructed")
        ax.set_aspect("equal"); ax.axis("off")
    axes[0].legend(frameon=False, fontsize=10, loc="upper left", labelcolor=INK)
    fig.suptitle(title, color=INK, fontsize=12, x=0.01, ha="left")
    fig.text(0.01, 0.02, "Lines: C-alpha trace. Dots: every atom present in the true structure. Two views, 90 degrees apart.",
             color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95)); fig.savefig(path, dpi=140); plt.close(fig)


def main():
    """Parse arguments, pick the protein, write PDB files and the figure, print the summary."""
    run = sys.argv[1]; which = sys.argv[2] if len(sys.argv) > 2 else "median"
    split = sys.argv[3] if len(sys.argv) > 3 else "val"
    align = sys.argv[4] if len(sys.argv) > 4 else "super"
    ck = torch.load(os.path.join(HERE, "runs", run, "ckpt.pt"), map_location="cpu"); a = ck["args"]
    rec = a.get("recycle", 0)
    model = QVAE(K=a["K"], width=a["width"], depth=a["depth"], d_code=a["d_code"], recycle=rec)
    model.load_state_dict(ck["model"]); model.eval()
    d = data.load()
    idx = data.split_index(d, split)
    pg, tg, tm, codes = reconstruct(model, d, idx, rec + 1)
    rmsd = np.array([superpose(pg[i][tm[i]], tg[i][tm[i]])[2] for i in range(len(idx))])
    ids = [str(d["ids"][i]) for i in idx.tolist()]
    if which in ("median", "best", "worst"):
        k = {"median": np.argsort(rmsd)[len(rmsd) // 2], "best": rmsd.argmin(), "worst": rmsd.argmax()}[which]
    else:
        k = ids.index(which)
    pid = ids[k]; m = tm[k]; L = int(d["pad"][idx[k]].sum())
    seq = "".join("ARNDCQEGHILKMFPSTWYVX"[t] for t in d["aatype"][idx[k]][:L].tolist())
    _, (R, pc, tc), r_all = superpose(pg[k][m], tg[k][m])
    pred = (pg[k] - pc) @ R + tc
    true = tg[k]; sfx = ""
    if align == "first":
        pred, true, sfx = first_frame(pg[k], m), first_frame(tg[k], m), "_first"
    bb = m.copy(); bb[:, 4:] = False
    r_bb = float(np.sqrt(((pred[bb] - true[bb]) ** 2).sum(-1).mean()))
    r_ca = float(np.sqrt(((pred[m[:, 1], 1] - true[m[:, 1], 1]) ** 2).sum(-1).mean()))
    out = os.path.join(HERE, "runs", run, "recon"); os.makedirs(out, exist_ok=True)
    n = write_pdb(os.path.join(out, pid + sfx + "_true.pdb"), true[:L], m[:L], seq, "A")
    write_pdb(os.path.join(out, pid + sfx + "_pred.pdb"), pred[:L], m[:L], seq, "B")
    write_pdb(os.path.join(out, pid + sfx + "_both.pdb"), true[:L], m[:L], seq, "A")
    write_pdb(os.path.join(out, pid + sfx + "_both.pdb"), pred[:L], m[:L], seq, "B", mode="a")
    r_here = float(np.sqrt(((pred[m] - true[m]) ** 2).sum(-1).mean()))
    how = "first-residue frames aligned, no fitting" if align == "first" else "superposed"
    draw(os.path.join(out, pid + sfx + ".png"), true[:L], pred[:L], m[:L],
         f"{pid} ({split}, {L} residues, {n} atoms), {how}: all-atom RMSD {r_here:.2f} Å (best-fit {r_all:.2f} Å)")
    per_res = np.sqrt((((pred - true) ** 2).sum(-1) * m).sum(-1) / m.sum(-1).clip(1))[:L]
    res = m[:L].any(-1)
    print(f"protein {pid}  split {split}  rank {int((rmsd < rmsd[k]).sum()) + 1} of {len(rmsd)} by RMSD")
    print(f"residues {L} ({int(res.sum())} with coordinates)  atoms written {n}")
    print(f"alignment: {how}.  all-atom {r_here:.2f}  backbone {r_bb:.2f}  C-alpha {r_ca:.2f} A   (best-fit all-atom {r_all:.2f})")
    print("per-residue error along the chain (every 10th residue):", " ".join(f"{i + 1}:{per_res[i]:.1f}" for i in range(0, L, 10) if res[i]))
    print(f"per-residue error (all atoms in residue): median {np.median(per_res[res]):.2f}  "
          f"90th pct {np.quantile(per_res[res], 0.9):.2f}  max {per_res[res].max():.2f} A")
    print(f"distinct codes used: {len(set(codes[k][:L][res].tolist()))}")
    print("sequence:", seq)
    print("codes   :", " ".join(str(c) for c in codes[k][:L].tolist()))
    print("files   :", out + "/" + pid + sfx + "_{true,pred,both}.pdb  and  " + pid + sfx + ".png")
    print(f"split {split}: RMSD min {rmsd.min():.2f}  median {np.median(rmsd):.2f}  max {rmsd.max():.2f}")


if __name__ == "__main__":
    main()
