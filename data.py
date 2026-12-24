"""Load the pilot dataset into padded tensors and precompute the local-frame representation.

Reads data/atom14.npz (from build_atom14.py) and, optionally, the ESM-2 650M embeddings in
/Users/deepshah/workspace/esm2_embeddings/esm.npz or, when that file is absent, data/esm.npz (from
build_pilot_esm.py). Both share one protein and residue order.
Not runnable; imported by train.py and check_roundtrip.py.

Index:
  load          build the dict of tensors used for training and evaluation
  load_all      load(), with a second protein set (build_more.py) appended as training data
  split_index   indices of usable proteins in a split (train / val / test)
"""
import os
import numpy as np
import torch
import geom

HERE = os.path.dirname(os.path.abspath(__file__))
ATOM14 = os.path.join(HERE, "data", "atom14.npz")
ESM = "/Users/deepshah/workspace/esm2_embeddings/esm.npz"
if not os.path.exists(ESM):
    ESM = os.path.join(HERE, "data", "esm.npz")
LMAX = 99


def load(max_ca_rmsd=0.2, with_esm=True):
    """Returns a dict of tensors, one row per protein, padded to LMAX = 99 residues:
      local    (N, 99, 14, 3) atom14 in the frame of the last resolved residue before it (first
               resolved residue in its own frame); zeros where the atom is absent
      glob     (N, 99, 14, 3) atom14 in the frame of the first resolved residue (the global frame)
      mask     (N, 99, 14) bool, atom present and its residue has N, CA, C
      resolved (N, 99) bool, residue has N, CA, C
      pad      (N, 99) bool, position is inside the sequence
      aatype   (N, 99) long, index into ARNDCQEGHILKMFPSTWYV, 20 = unknown or padding
      gap      (N, 99) long, distance in residues to the previous resolved one, capped at 8; 0 = first
      keep     (N,) bool, protein passes the filters (built, CA within max_ca_rmsd Angstrom of the old
               dataset, residue names agree with the sequence, at least 20 resolved residues)
      split, ids  numpy string arrays from the source dataset
      esm      (N, 99, 1280) float16, only if with_esm (about 1.7 GB in memory)
    All coordinates in Angstrom. No files written."""
    z = np.load(ATOM14, allow_pickle=True)
    z = {k: z[k] for k in z.files}
    off = z["offsets"]; n = len(off) - 1
    keep = z["have"] & (z["ca_rmsd"] < max_ca_rmsd) & (z["name_ok"] > 0.9)
    xyz = torch.zeros(n, LMAX, 14, 3); mask = torch.zeros(n, LMAX, 14, dtype=torch.bool)
    aatype = torch.full((n, LMAX), 20, dtype=torch.long); pad = torch.zeros(n, LMAX, dtype=torch.bool)
    for i in range(n):
        L = off[i + 1] - off[i]
        xyz[i, :L] = torch.from_numpy(z["xyz"][off[i]:off[i + 1]])
        mask[i, :L] = torch.from_numpy(z["mask"][off[i]:off[i + 1]])
        a = torch.from_numpy(z["aatype"][off[i]:off[i + 1]].astype(np.int64))
        aatype[i, :L] = torch.where(a < 0, torch.tensor(20), a); pad[i, :L] = True
    resolved = mask[:, :, :3].all(-1)
    mask = mask & resolved[..., None]
    keep = torch.from_numpy(keep) & (resolved.sum(1) >= 20)

    R, t = geom.frames(xyz[:, :, 0], xyz[:, :, 1], xyz[:, :, 2])
    ar = torch.arange(LMAX).expand(n, LMAX)
    last = torch.where(resolved, ar, torch.tensor(-1)).cummax(1).values
    prev = torch.cat([torch.full((n, 1), -1), last[:, :-1]], 1)
    src = torch.where(prev >= 0, prev, ar)
    Rp = torch.gather(R, 1, src[..., None, None].expand(-1, -1, 3, 3))
    tp = torch.gather(t, 1, src[..., None].expand(-1, -1, 3))
    local = geom.to_local(xyz, Rp, tp) * mask[..., None]
    gap = torch.where(prev >= 0, (ar - prev).clamp(max=8), torch.tensor(0)) * resolved

    first = resolved.float().argmax(1)
    R0 = R[torch.arange(n), first]; t0 = t[torch.arange(n), first]
    glob = geom.to_local(xyz.reshape(n, LMAX * 14, 3), R0, t0).reshape(n, LMAX, 14, 3) * mask[..., None]

    d = dict(local=local, glob=glob, mask=mask, resolved=resolved, pad=pad, aatype=aatype, gap=gap,
             keep=keep, split=z["split"], ids=z["ids"])
    if with_esm:
        # The .npz is uncompressed, so mmap avoids holding a second 1.6 GB copy while padding.
        e = np.load(ESM, mmap_mode="r")
        eo = e["offsets"]
        assert (eo == off).all(), "ESM and atom14 residue offsets differ"
        emb = torch.zeros(n, LMAX, 1280, dtype=torch.float16)
        raw = e["emb"]
        for i in range(n):
            emb[i, : eo[i + 1] - eo[i]] = torch.from_numpy(raw[eo[i]:eo[i + 1]])
        d["esm"] = emb
    return d


def load_subset(indices, max_ca_rmsd=0.2):
    """Load only the given global protein indices (for memory-light evaluation/generation).

    Returns the same keys batch_of() needs as load(), with arrays indexed locally 0..len(indices)-1.
    No ESM embeddings are loaded here.
    """
    z = np.load(ATOM14, allow_pickle=True)
    off = z["offsets"]
    indices = np.asarray(indices, dtype=np.int64)
    n = len(indices)
    xyz = torch.zeros(n, LMAX, 14, 3)
    mask = torch.zeros(n, LMAX, 14, dtype=torch.bool)
    aatype = torch.full((n, LMAX), 20, dtype=torch.long)
    pad = torch.zeros(n, LMAX, dtype=torch.bool)
    for row, i in enumerate(indices):
        L = off[i + 1] - off[i]
        xyz[row, :L] = torch.from_numpy(z["xyz"][off[i]:off[i + 1]])
        mask[row, :L] = torch.from_numpy(z["mask"][off[i]:off[i + 1]])
        a = torch.from_numpy(z["aatype"][off[i]:off[i + 1]].astype(np.int64))
        aatype[row, :L] = torch.where(a < 0, torch.tensor(20), a)
        pad[row, :L] = True
    resolved = mask[:, :, :3].all(-1)
    mask = mask & resolved[..., None]

    # Same global-frame coordinates as load(); the model only consumes batch["glob"].
    R, t = geom.frames(xyz[:, :, 0], xyz[:, :, 1], xyz[:, :, 2])
    first = resolved.float().argmax(1)
    R0 = R[torch.arange(n), first]
    t0 = t[torch.arange(n), first]
    glob = geom.to_local(xyz.reshape(n, LMAX * 14, 3), R0, t0).reshape(n, LMAX, 14, 3)
    glob = glob * mask[..., None]
    return dict(glob=glob, mask=mask, resolved=resolved, pad=pad, aatype=aatype,
                ids=z["ids"][indices], source_index=indices)


def load_all(extra="", max_ca_rmsd=0.2, with_esm=True):
    """load() for the pilot set; if `extra` is a folder holding atom14.npz (and esm.npz when with_esm)
    in the same formats (from build_more.py, e.g. 'data/more' relative to the current directory),
    load it too and append its proteins. Returns the dict described in load(): tensors concatenated
    along the protein axis, split and ids as numpy arrays. The extra proteins all carry split
    'train'. No files written."""
    global ATOM14, ESM
    d = load(max_ca_rmsd, with_esm)
    if extra:
        pilot = ATOM14, ESM
        ATOM14, ESM = os.path.join(extra, "atom14.npz"), os.path.join(extra, "esm.npz")
        e = load(max_ca_rmsd, with_esm)
        ATOM14, ESM = pilot
        d = {k: np.concatenate([d[k], e[k]]) if isinstance(d[k], np.ndarray) else torch.cat([d[k], e[k]]) for k in d}
    return d


def split_index(d, name):
    """Long tensor of protein indices with d['split'] == name ('train', 'val', 'test') and keep."""
    return torch.from_numpy(np.where((d["split"] == name) & d["keep"].numpy())[0])
