"""Rebuild the ESM-2 embeddings of the pilot set (the proteins in data/atom14.npz).

The embeddings the results were made with live outside this repository. This script regenerates
them from data/structures.tsv alone: for each pilot protein the full chain sequence is embedded
with ESM-2 650M (esm2_t33_650M_UR50D, layer 33) and the crop is sliced out, as the originals were.

Run:  python -u build_pilot_esm.py [n_proteins] [out_path]     (defaults: all, data/esm.npz)
Needs fair-esm; downloads the ESM-2 weights (2.5 GB, to the torch hub cache) on first use.
Runs on MPS if available, else CPU, one chain at a time, longest first.
Writes data/esm.npz: emb (R, 1280) float16 and offsets (N + 1,) int64, protein i is
emb[offsets[i]:offsets[i+1]], same protein and residue order as data/atom14.npz (1.6 GB for all
6,574 proteins; git-ignored). data.py reads this file when the original is absent.
Not written: the predicted-contact array of the original file, which nothing here uses.
Checked 2026-12-15 against the originals: first 200 proteins, cosine >= 0.9999997 per residue.

Index:
  rows    the pilot rows of data/structures.tsv, in file order
  embed   ESM-2 layer-33 embeddings for the first n pilot proteins, cropped
  main    parse arguments, run embed, save
"""
import csv, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TSV = os.path.join(HERE, "data", "structures.tsv")
ATOM14 = os.path.join(HERE, "data", "atom14.npz")
OUT = os.path.join(HERE, "data", "esm.npz")
AA = "ARNDCQEGHILKMFPSTWYV"


def rows():
    """Pilot rows of data/structures.tsv as dicts (id, crop_start, length, full_sequence, ...), in file
    order, which is the protein order of data/atom14.npz."""
    return [r for r in csv.DictReader(open(TSV), delimiter="\t") if r["set"] == "pilot"]


def embed(n=None):
    """Embed the first n pilot proteins (all if n is None). Each full chain goes through ESM-2 650M
    (letters outside the 20 standard ones become X); residues crop_start .. crop_start + length of
    layer 33 are kept. Returns emb (R, 1280) float16 and offsets (n + 1,) int64, taken from
    data/atom14.npz. Asserts the table and atom14.npz list the same proteins. No files written."""
    import torch, esm
    rs = rows(); z = np.load(ATOM14)
    assert [r["id"] for r in rs] == [str(i) for i in z["ids"]], "structures.tsv and atom14.npz disagree"
    rs = rs[:n]; off = z["offsets"][:len(rs) + 1]
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    model = model.to(dev).eval(); conv = alphabet.get_batch_converter()
    emb = np.zeros((off[-1], 1280), np.float16)
    order = np.argsort([-len(r["full_sequence"]) for r in rs])
    with torch.no_grad():
        for k, i in enumerate(order):
            seq = "".join(ch if ch in AA else "X" for ch in rs[i]["full_sequence"])
            _, _, tok = conv([("p", seq)])
            rep = model(tok.to(dev), repr_layers=[33])["representations"][33][0, 1:-1]
            s, L = int(rs[i]["crop_start"]), int(rs[i]["length"])
            assert L == off[i + 1] - off[i]
            emb[off[i]:off[i + 1]] = rep[s:s + L].float().cpu().numpy().astype(np.float16)
            if (k + 1) % 500 == 0:
                print(f"embedded {k + 1}/{len(order)}", flush=True)
    return emb, off


def main():
    """Command line: [n_proteins] [out_path]. Writes emb and offsets to out_path (default data/esm.npz)."""
    n = int(sys.argv[1]) if len(sys.argv) > 1 else None
    out = sys.argv[2] if len(sys.argv) > 2 else OUT
    emb, off = embed(n)
    np.savez(out, emb=emb, offsets=off)
    print(f"wrote {emb.shape} -> {out}", flush=True)


if __name__ == "__main__":
    main()
