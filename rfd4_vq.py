"""Bridge Prot-qVAE's atom14 data to RFD4-Proteina's autoencoder, with a VQ codebook.

The RFD4 autoencoder consumes atom37 batches; this module converts Prot-qVAE's padded
atom14 tensors into that format, then quantises the pretrained encoder's latent with a
nearest-centroid codebook (VQ-VAE style, as in Foldseek's 3Di alphabet). The decoder is
fine-tuned with RFD4's own structure/sequence/atom-presence losses.

Functions/classes:
  atom14_to_atom37  map one protein's atom14 coordinates into RFD4 atom37 tensors
  batch_of          build an RFD4-style batch for a set of protein indices
  VQCodebook        k=512 nearest-centroid quantiser with straight-through gradient
  VQAutoEncoder     pretrained RFD4 encoder + codebook + decoder, with RFD4 losses
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

from build_atom14 import ATOM14, THREE
from rfproteina.model_masks import compute_ae_supervision_mask
from rfproteina.encoding import UNIFIED_ATOM37_ENCODING as VOCAB
from rfproteina.partial_autoencoder.autoencoder import AutoEncoder, blended_token_weights

AA = "ARNDCQEGHILKMFPSTWYV"
ELEMENT = {"N": 7, "C": 6, "O": 8, "S": 16}


def atom14_to_atom37(aatype, xyz, mask):
    """Convert one protein's residue types from atom14 to RFD4 atom37, in Angstrom.

    Args: aatype (L,) index into AA; xyz (L,14,3); mask (L,14) bool.
    Returns coords (L,37,3) float32, atom37_mask (L,37) bool, residue_type (L,) long.
    Missing atoms are zero. Atoms absent from the RFD4 atom37 layout are dropped.
    """
    L = xyz.shape[0]
    names = [THREE[AA[a] if 0 <= a < len(AA) else ""] for a in np.asarray(aatype).astype(int)]
    coords = np.zeros((L, 37, 3), np.float32)
    amask = np.zeros((L, 37), bool)
    rtype = np.zeros(L, np.int64)
    for i, name in enumerate(names):
        slots = list(VOCAB.token_atoms[name])
        rtype[i] = VOCAB.token_to_idx[name]
        for j, nm in enumerate(ATOM14[AA[aatype[i]]]):
            if nm in slots:
                k = slots.index(nm)
                coords[i, k] = xyz[i, j]
                amask[i, k] = mask[i, j]
    return coords, amask, rtype


def batch_of(d, idx, dev="cpu"):
    """Build one RFD4-style batch from Prot-qVAE's data dict and protein indices.

    Args: d dict from data.load(with_esm=False); idx 1-D long tensor; dev target device.
    Returns dict with all keys required by RFD4's feature factories and losses.
    """
    B, L = len(idx), d["pad"].shape[1]
    coords = torch.zeros(B, L, 37, 3)
    amask = torch.zeros(B, L, 37, dtype=torch.bool)
    rtype = torch.zeros(B, L, dtype=torch.long)
    for b, i in enumerate(idx.tolist()):
        a = d["aatype"][i].short().numpy()
        x = d["glob"][i].numpy()
        m = d["mask"][i].numpy()
        n = int(d["pad"][i].sum())
        c, am, rt = atom14_to_atom37(a[:n], x[:n], m[:n])
        coords[b, :n] = torch.from_numpy(c)
        amask[b, :n] = torch.from_numpy(am)
        rtype[b, :n] = torch.from_numpy(rt)
    pad = d["pad"][idx]
    resolved = d["resolved"][idx]
    if "esm" in d:
        # Per-residue ESM-2 embeddings for the ESM-translator encoder (float16 on CPU).
        esm = d["esm"][idx]
    # Elements are atomic numbers in the occupied atom37 slots.
    element = torch.zeros(B, L, 37, dtype=torch.long)
    for name in set(VOCAB.tokens.tolist()):
        slots = VOCAB.token_atoms.get(name)
        if slots is None:
            continue
        sel = rtype == VOCAB.token_to_idx.get(name, -1)
        for k, nm in enumerate(slots):
            if nm in ELEMENT:
                element[sel, k] = ELEMENT[nm]
    pos = torch.arange(L)
    path = (pos[:, None] - pos[None]).abs().clamp(max=62).unsqueeze(0).expand(B, -1, -1)
    path = torch.where(torch.eye(L, dtype=torch.bool), torch.zeros_like(path), path)
    batch = {
        "coords": coords,                             # RFD4 stores Angstrom in `coords`
        "coords_nm": coords / 10.0,                   # and nanometers in `coords_nm`
        "atom37_mask": amask,
        "coord_mask": amask,
        "residue_type": rtype,
        "padding_mask": pad,
        "is_in_context_conditioning": torch.zeros(B, L, dtype=torch.bool),
        "supports_local_latent": pad & (rtype != VOCAB.token_to_idx["<M>"]),
        "is_resolved_mask": resolved,
        "token_type": torch.zeros(B, L, dtype=torch.long),
        "chain_iid": torch.zeros(B, L, dtype=torch.long),
        "molecule_iid": torch.zeros(B, L, dtype=torch.long),
        "incident_bond_type_counts": torch.zeros(B, L, 37, 10),
        "ground_truth_element": element,
        "charge": torch.zeros(B, L, 37, dtype=torch.long),
        "token_bond_path_length": path,
        "ca_coors_nm": coords[:, :, 1] / 10.0,
    }
    if "esm" in d:
        batch["esm"] = esm
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}


class VQCodebook(torch.nn.Module):
    """Nearest-centroid latent quantiser with straight-through gradient.

    Args: dim latent width; k number of centroids; ema use VQ-VAE-2 EMA centroid updates
    (centroids then stop receiving gradients); decay EMA decay rate.
    forward(z) returns (quantised z with straight-through gradient, code indices).
    """

    def __init__(self, dim=32, k=512, ema=False, decay=0.99):
        super().__init__()
        self.k, self.dim = k, dim
        self.ema, self.decay = ema, decay
        self.centroids = torch.nn.Parameter(torch.empty(k, dim), requires_grad=not ema)
        if ema:
            self.register_buffer("cluster_size", torch.ones(k))
            self.register_buffer("ema_sum", torch.zeros(k, dim))

    @torch.no_grad()
    def kmeans_init(self, z, iters=10):
        """Initialise centroids with k-means++ plus Lloyd iterations on encoder means."""
        z = z.float()
        n = z.shape[0]
        if n < self.k:
            raise ValueError(f"Need at least k={self.k} latent tokens for k-means, got {n}")
        first = torch.randint(n, (1,), device=z.device).item()
        cent = [z[first]]
        dist2 = torch.cdist(z, cent[0][None]).square().sum(-1)
        for _ in range(self.k - 1):
            total = dist2.sum()
            j = torch.multinomial(dist2 / total, 1).item() if total > 0 else torch.randint(n, (1,)).item()
            cent.append(z[j])
            dist2 = torch.minimum(dist2, torch.cdist(z, z[j][None]).square().sum(-1))
        cent = torch.stack(cent)

        # Lloyd iterations make these true k-means centroids before VQ fine-tuning starts.
        for _ in range(iters):
            assign = torch.cdist(z, cent).argmin(-1)
            onehot = F.one_hot(assign, self.k).float()
            counts = onehot.sum(0)
            new = (onehot.T @ z) / counts.clamp(min=1)[:, None]
            empty = counts == 0
            if empty.any():
                new[empty] = z[torch.randperm(n, device=z.device)[: int(empty.sum())]]
            cent = new
        self.centroids.data.copy_(cent)
        if self.ema:
            self.cluster_size.fill_(1.0)
            self.ema_sum.copy_(cent)

    def forward(self, z):
        """Quantise z (b, n, dim); return straight-through codes and their indices (b, n).

        Gradient bypass (Foldseek/VQ-VAE): nearest-neighbour argmin is non-differentiable,
        so we use the straight-through estimator. Forward uses the selected centroid q_hard;
        backward passes decoder gradients through to z unchanged (q_hard contributes no grad
        here). With a frozen encoder this means only the decoder receives reconstruction
        gradients; centroids are trained by the commitment term in vq_losses().
        """
        zf = z.float()
        dist = torch.cdist(zf.reshape(-1, self.dim), self.centroids.float())
        idx = dist.argmin(-1)  # nearest centroid ("kNN" lookup); no gradient through argmin
        q_hard = self.centroids[idx].reshape_as(z)
        # Straight-through: forward=q_hard, backward=identity to z.
        q = z + (q_hard - z).detach()
        return q.to(z.dtype), idx.reshape(z.shape[:2])

    def usage(self, idx, mask):
        """Return (entries used, perplexity of the code distribution) over masked positions."""
        counts = torch.bincount(idx[mask].flatten(), minlength=self.k).float()
        p = counts / counts.sum().clamp(min=1)
        return int((counts > 0).sum()), float(torch.exp(-(p[p > 0] * p[p > 0].log()).sum()))

    def balance(self, z, mask, temp=0.1):
        """Local usage-balancing auxiliary loss: KL(batch code distribution || uniform).

        Nearest-centroid assignment is non-differentiable, so the batch code distribution is
        estimated by a temperature-soft assignment over negative distances to the EMA centroids.
        The gradient flows to the encoder latents only (centroids stay EMA-controlled), pushing
        them to spread over under-used codes and preventing early codebook collapse.
        """
        zf = z.float().reshape(-1, self.dim)[mask.reshape(-1)]
        if zf.numel() == 0:
            return z.sum() * 0.0
        cent = self.centroids.float().detach()  # EMA centroid update is separate
        probs = torch.softmax(-torch.cdist(zf, cent) / max(temp, 1e-6), dim=-1)
        qbar = probs.mean(0)
        return (qbar * (qbar.clamp_min(1e-9).log() + math.log(self.k))).sum()

    @torch.no_grad()
    def ema_update(self, z, idx, mask, eps=1e-5):
        """VQ-VAE-2 EMA centroid update over the masked tokens of one batch.

        Args:
            z: [b, n, dim] encoder means; idx: [b, n] code indices; mask: [b, n] supervised tokens.
        Moves each centroid toward the mean of the latents assigned to it. Unused centroids
        keep their previous value (their decayed cluster_size and ema_sum are both negligible,
        so a Laplace-smoothed denominator would collapse them toward zero and poison the
        balancing soft assignment).
        """
        z = z.detach().reshape(-1, self.dim)[mask.reshape(-1)]
        idx = idx.reshape(-1)[mask.reshape(-1)]
        onehot = torch.nn.functional.one_hot(idx, self.k).to(z.dtype)
        counts = onehot.sum(0)
        sums = onehot.T @ z
        prev = self.centroids.data.clone()
        self.cluster_size.mul_(self.decay).add_(counts, alpha=1 - self.decay)
        self.ema_sum.mul_(self.decay).add_(sums, alpha=1 - self.decay)
        active = (counts > 0) | (self.cluster_size > eps)
        new = self.ema_sum / self.cluster_size.clamp_min(eps)[:, None]
        self.centroids.data.copy_(torch.where(active[:, None], new, prev))


def load_pretrained_ae(ckpt_path, store_dir="/tmp/opencode/rfd4_vq_ae"):
    """Load RFD4's released autoencoder checkpoint and freeze its encoder."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ae = AutoEncoder(cfg_ae=ckpt["hyper_parameters"]["cfg_ae"], store_dir=store_dir)
    ae.load_state_dict(ckpt["state_dict"], strict=True)
    for p in ae.encoder.parameters():
        p.requires_grad_(False)
    return ae, ckpt


class VQAutoEncoder(torch.nn.Module):
    """RFD4 AE whose decoder is conditioned on a 512-entry VQ codebook.

    The encoder stays frozen; the codebook and decoder are fine-tuned. Codes are
    nearest-centroid assignments of the encoder mean, as in Foldseek's 3Di VQ.
    """

    def __init__(self, ae, k=512):
        super().__init__()
        self.ae = ae
        self.codebook = VQCodebook(dim=ae.latent_dim, k=k)

    def forward(self, batch):
        enc = self.ae.encoder(batch)
        q, idx = self.codebook(enc["mean"])
        dec_input = {
            **batch,
            "z_latent": q,
            "ca_coors_nm": batch["coords_nm"][:, :, 1],
        }
        dec = self.ae.decoder(dec_input)
        return enc, dec, idx


@torch.no_grad()
def init_codebook(vqae, d, indices, device, batch_size=16, max_tokens=20000, iters=10):
    """Fit k-means centroids to deterministic encoder means on a subset of training proteins."""
    encoder = vqae.ae.encoder
    was_training = encoder.training
    encoder.eval()
    chunks = []
    for start in range(0, len(indices), batch_size):
        batch = batch_of(d, indices[start : start + batch_size], device)
        out = encoder(batch)
        mask = compute_ae_supervision_mask(batch)
        chunks.append(out["mean"][mask].detach().cpu())
        if sum(c.shape[0] for c in chunks) >= max_tokens:
            break
    z = torch.cat(chunks)
    if z.shape[0] > max_tokens:
        z = z[torch.randperm(z.shape[0])[:max_tokens]]
    vqae.codebook.kmeans_init(z.to(device), iters=iters)
    encoder.train(was_training)
    return z.shape[0]


def vq_losses(vqae, batch, commit_beta=0.25):
    """RFD4 decoder reconstruction losses plus VQ commitment, with masked diagnostics."""
    enc, dec, idx = vqae(batch)
    mask = compute_ae_supervision_mask(batch)
    cfg = vqae.ae.cfg_ae.loss
    token_weights = (
        blended_token_weights(batch["residue_type"], mask, cfg.balanced_fraction)
        if cfg.get("balanced_fraction", 0)
        else None
    )
    losses = {}
    losses.update(
        vqae.ae.compute_struct_rec_loss(
            output_dec=dec,
            batch=batch,
            loss_mask=mask,
            reduce_mode="sum",
            loss_ty=cfg.struct.type,
            weight=cfg.struct.weight,
            token_weights=token_weights,
        )
    )
    losses.update(
        vqae.ae.compute_seq_rec_loss(
            output_dec=dec, batch=batch, loss_mask=mask,
            weight=cfg.seq.weight, token_weights=token_weights,
        )
    )
    losses.update(
        vqae.ae.compute_atom_presence_loss(
            output_dec=dec, batch=batch, loss_mask=mask,
            weight=cfg.atom_presence.weight, token_weights=token_weights,
        )
    )

    # Commitment loss (Foldseek/VQ-VAE style): pulls the selected centroid toward the
    # frozen encoder latent. Encoder is detached/frozen (no codebook gradient flows into
    # encoder); decoder got gradients via straight-through in VQCodebook.forward().
    z = enc["mean"].detach()
    q_hard = vqae.codebook.centroids[idx]
    commit = F.mse_loss(q_hard, z, reduction="none").mean(-1)
    commit = (commit * mask).sum() / mask.sum().clamp(min=1)

    struct_keys = {"l1": ("struct_l1",), "l2": ("struct_l2",), "l12": ("struct_l1", "struct_l2")}[cfg.struct.type]
    total = sum(losses[k].mean() for k in ("ce_seq", "atom_presence_bce") + struct_keys)
    total = total + commit_beta * commit

    used, perplexity = vqae.codebook.usage(idx, mask)
    metrics = {
        "loss": float(total.detach()),
        "commit": float(commit.detach()),
        "struct_l2": float(losses["struct_l2"].mean().detach()),
        "ce_seq": float(losses["ce_seq"].mean().detach()),
        "atom_presence_bce": float(losses["atom_presence_bce"].mean().detach()),
        "rmsd_ang": float(losses["rmsd_no_align_a37_ang"].mean().detach()),
        "seq_rec": float(losses["seq_rec_rate"].mean().detach()),
        "codes_used": used,
        "code_perplexity": perplexity,
    }
    return total, metrics


@torch.no_grad()
def base_losses(ae, batch):
    """Evaluate the original RFD4 decoder on a continuous encoder mean, without VQ."""
    enc = ae.encoder(batch)
    dec_input = {
        **batch,
        "z_latent": enc["mean"],
        "ca_coors_nm": batch["coords_nm"][:, :, 1],
    }
    dec = ae.decoder(dec_input)
    mask = compute_ae_supervision_mask(batch)
    cfg = ae.cfg_ae.loss
    losses = {}
    losses.update(
        ae.compute_struct_rec_loss(
            output_dec=dec, batch=batch, loss_mask=mask,
            reduce_mode="sum", loss_ty=cfg.struct.type, weight=cfg.struct.weight,
        )
    )
    losses.update(
        ae.compute_seq_rec_loss(
            output_dec=dec, batch=batch, loss_mask=mask, weight=cfg.seq.weight,
        )
    )
    losses.update(
        ae.compute_atom_presence_loss(
            output_dec=dec, batch=batch, loss_mask=mask, weight=cfg.atom_presence.weight,
        )
    )
    struct_keys = {"l1": ("struct_l1",), "l2": ("struct_l2",), "l12": ("struct_l1", "struct_l2")}[cfg.struct.type]
    total = sum(losses[k].mean() for k in ("ce_seq", "atom_presence_bce") + struct_keys)
    metrics = {
        "loss": float(total),
        "struct_l2": float(losses["struct_l2"].mean()),
        "ce_seq": float(losses["ce_seq"].mean()),
        "atom_presence_bce": float(losses["atom_presence_bce"].mean()),
        "rmsd_ang": float(losses["rmsd_no_align_a37_ang"].mean()),
        "seq_rec": float(losses["seq_rec_rate"].mean()),
    }
    return total, metrics
