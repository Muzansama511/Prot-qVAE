"""
Verify the local-frame representation: composing the stored local coordinates along the chain must
reproduce the stored global coordinates. Also prints the histogram of chain-gap sizes.

Run:  python check_roundtrip.py        (reads data/atom14.npz; no files written)
"""
import torch, data, geom
d = data.load(with_esm=False)
idx = torch.where(d["keep"])[0]
g = geom.compose(d["local"][idx], d["resolved"][idx])
err = ((g - d["glob"][idx]).norm(dim=-1) * d["mask"][idx]).max().item()
print(f"proteins {len(idx)}  residues resolved {int(d['resolved'][idx].sum())}  "
      f"max |compose(local) - global| = {err:.2e} A")
print("gap histogram", torch.bincount(d["gap"][idx][d["resolved"][idx]], minlength=9).tolist())
