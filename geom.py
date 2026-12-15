"""Frame geometry and structure losses for the qVAE (torch, batched, differentiable).

Convention: a frame is (R, t) with R's columns the basis vectors e1, e2, e3 and t the origin (CA).
atom14 slots 0, 1, 2 are N, CA, C. All coordinates are in Angstrom.

Not runnable; imported by data.py, train.py and check_roundtrip.py.

Index:
  swap_table     atom14 slot permutation per residue type for symmetric side-chain atoms
  frames         AF2 Gram-Schmidt frame from N, CA, C
  to_local       global coordinates -> coordinates in a frame
  to_global      coordinates in a frame -> global coordinates
  compose        chain per-residue local coordinates into one global structure
  pick_naming    choose, per residue, the symmetric-atom naming closest to the prediction
  apply_naming   apply that choice to a coordinate tensor and its mask
  local_loss     mean per-atom distance in the previous residue's frame
  huber_loss     Huber loss on local coordinates (the stage 2 regression loss)
  fape           frame-aligned point error over all residue pairs, capped
  fape_global    mean per-atom distance in the global (first-residue) frame only, not capped
  fape_self      mean per-atom distance of each residue's own atoms in that residue's own frame
"""
import torch
import torch.nn.functional as F

# atom14 slots that can be swapped without changing the structure (AF2's list): per residue type
# (index into "ARNDCQEGHILKMFPSTWYV") the pairs of slots.
AA = "ARNDCQEGHILKMFPSTWYV"
_SWAPS = {"D": [(6, 7)], "E": [(7, 8)], "F": [(6, 7), (8, 9)], "Y": [(6, 7), (8, 9)]}


def swap_table():
    """Return a (21, 14) long tensor: row = residue type (20 = unknown), giving the atom14 slot
    order with symmetric atoms swapped (ASP OD1/OD2, GLU OE1/OE2, PHE and TYR CD1/CD2 + CE1/CE2).
    Identity for every other residue type."""
    perm = torch.arange(14).repeat(21, 1)
    for letter, pairs in _SWAPS.items():
        for a, b in pairs:
            perm[AA.index(letter), a], perm[AA.index(letter), b] = b, a
    return perm


def frames(n, ca, c):
    """AF2 frame from backbone atoms. n, ca, c: (..., 3). Returns R (..., 3, 3) with columns
    e1 (along CA->C), e2 (CA->N made orthogonal to e1), e3 = e1 x e2, and t = ca (..., 3)."""
    e1 = F.normalize(c - ca, dim=-1, eps=1e-6)
    u = n - ca
    e2 = F.normalize(u - (u * e1).sum(-1, keepdim=True) * e1, dim=-1, eps=1e-6)
    e3 = torch.cross(e1, e2, dim=-1)
    return torch.stack([e1, e2, e3], dim=-1), ca


def to_local(x, R, t):
    """x (..., A, 3) global -> coordinates in frame (R (..., 3, 3), t (..., 3)): R^T (x - t)."""
    return torch.einsum("...ai,...ij->...aj", x - t[..., None, :], R)


def to_global(x, R, t):
    """Inverse of to_local: x (..., A, 3) in frame (R, t) -> global, R x + t."""
    return torch.einsum("...aj,...ij->...ai", x, R) + t[..., None, :]


def compose(local, resolved):
    """Chain local coordinates into a global structure.
    local: (B, L, 14, 3), residue i written in the frame of the last resolved residue before it (the
    first resolved residue in its own frame, which is the global frame). resolved: (B, L) bool.
    Walks the chain once, updating the running frame from each resolved residue's N, CA, C.
    Returns global coordinates (B, L, 14, 3). Differentiable; errors accumulate along the chain."""
    B, L = resolved.shape
    Rc = torch.eye(3, device=local.device, dtype=local.dtype).expand(B, 3, 3)
    tc = torch.zeros(B, 3, device=local.device, dtype=local.dtype)
    out = []
    for i in range(L):
        g = to_global(local[:, i], Rc, tc)
        out.append(g)
        Rn, tn = frames(g[:, 0], g[:, 1], g[:, 2])
        m = resolved[:, i]
        Rc = torch.where(m[:, None, None], Rn, Rc)
        tc = torch.where(m[:, None], tn, tc)
    return torch.stack(out, dim=1)


def pick_naming(pred_local, true_local, atom_mask, aatype, perm):
    """Decide per residue whether the swapped symmetric-atom naming of the truth is closer to
    pred_local. pred_local/true_local: (B, L, 14, 3); atom_mask: (B, L, 14); aatype: (B, L) long;
    perm: swap_table(). Returns use_alt (B, L) bool and idx (B, L, 14), the swapped slot order."""
    idx = perm.to(aatype.device)[aatype]
    alt = torch.gather(true_local, 2, idx[..., None].expand(-1, -1, -1, 3))
    alt_mask = torch.gather(atom_mask, 2, idx)
    e0 = ((pred_local - true_local).pow(2).sum(-1) * atom_mask).sum(-1)
    e1 = ((pred_local - alt).pow(2).sum(-1) * alt_mask).sum(-1)
    use_alt = e1 < e0
    return use_alt, idx


def apply_naming(x, mask, use_alt, idx):
    """Apply pick_naming's choice. x: (B, L, 14, 3), mask: (B, L, 14). Returns (x, mask) with the
    swapped slot order wherever use_alt is True."""
    alt = torch.gather(x, 2, idx[..., None].expand(-1, -1, -1, 3))
    alt_mask = torch.gather(mask, 2, idx)
    return torch.where(use_alt[..., None, None], alt, x), torch.where(use_alt[..., None], alt_mask, mask)


def local_loss(pred_local, true_local, atom_mask):
    """Mean distance (Angstrom) between predicted and true atoms in the previous residue's frame,
    over atoms present in atom_mask. Inputs (B, L, 14, 3) and (B, L, 14). Returns a scalar."""
    d = torch.sqrt((pred_local - true_local).pow(2).sum(-1) + 1e-6)
    return (d * atom_mask).sum() / atom_mask.sum().clamp(min=1)


def huber_loss(pred_local, true_local, atom_mask, delta=1.0):
    """Huber loss per coordinate (quadratic below `delta` Angstrom, linear above), summed over x, y, z
    and averaged over atoms present in atom_mask. Inputs (B, L, 14, 3) and (B, L, 14). Returns a
    scalar (Angstrom^2 in the quadratic regime)."""
    h = F.huber_loss(pred_local, true_local, delta=delta, reduction="none").sum(-1)
    return (h * atom_mask).sum() / atom_mask.sum().clamp(min=1)


def fape(pred_glob, true_glob, atom_mask, resolved, clamp=10.0):
    """Frame-aligned point error. For every resolved residue i, express all atoms of the predicted
    and true global structures (B, L, 14, 3) in residue i's own frame, take the distance, cap it at
    `clamp` Angstrom, and average over frames and present atoms. Returns a scalar in Angstrom."""
    B, L = resolved.shape
    Rp, tp = frames(pred_glob[:, :, 0], pred_glob[:, :, 1], pred_glob[:, :, 2])
    Rt, tt = frames(true_glob[:, :, 0], true_glob[:, :, 1], true_glob[:, :, 2])
    xp = pred_glob.reshape(B, 1, L * 14, 3) - tp[:, :, None, :]
    xt = true_glob.reshape(B, 1, L * 14, 3) - tt[:, :, None, :]
    xp = torch.einsum("blai,blij->blaj", xp, Rp)
    xt = torch.einsum("blai,blij->blaj", xt, Rt)
    d = torch.sqrt((xp - xt).pow(2).sum(-1) + 1e-6).clamp(max=clamp)
    w = resolved[:, :, None].float() * atom_mask.reshape(B, 1, L * 14).float()
    return (d * w).sum() / w.sum().clamp(min=1)


def fape_global(pred_glob, true_glob, atom_mask):
    """Frame-aligned point error with a single frame, the global one. Both structures (B, L, 14, 3)
    are already expressed in the frame of the first resolved residue (true: data.load's `glob`;
    predicted: compose), so this is the mean distance (Angstrom) between predicted and true atoms
    over atoms present in atom_mask (B, L, 14). Not capped, so an atom far from its place still pulls.
    Returns a scalar."""
    d = torch.sqrt((pred_glob - true_glob).pow(2).sum(-1) + 1e-6)
    return (d * atom_mask).sum() / atom_mask.sum().clamp(min=1)


def fape_self(pred, true, atom_mask):
    """Per-residue frame-aligned point error over the residue's own atoms. Each residue's 14 atoms
    are expressed in that residue's own frame (built from its own N, CA, C; predicted frame for the
    prediction, true frame for the truth) and the mean distance (Angstrom) over atoms present in
    atom_mask is returned. pred, true (B, L, 14, 3) may be in any frame (local or global): the result
    does not depend on where the residue sits, only on its internal geometry. Returns a scalar."""
    Rp, tp = frames(pred[:, :, 0], pred[:, :, 1], pred[:, :, 2])
    Rt, tt = frames(true[:, :, 0], true[:, :, 1], true[:, :, 2])
    d = torch.sqrt((to_local(pred, Rp, tp) - to_local(true, Rt, tt)).pow(2).sum(-1) + 1e-6)
    return (d * atom_mask).sum() / atom_mask.sum().clamp(min=1)
