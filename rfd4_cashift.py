"""RFD4-Proteina AE fine-tuning without VQ, with an added CA-displacement target.

The pretrained RFD4 decoder normally receives CA coordinates as an input hint. Here all
decoder CA inputs are zeroed, so the decoder must predict the backbone trace from the
continuous VAE latent (encoder mean): shift_i = CA_i - CA_{i-1}, with shift_0 = 0. A small CA-shift head
is added on the decoder hidden state; predicted shifts are cumulatively summed into CA
positions and added back to every atom's local offset. The CA-shift L2 loss is upweighted;
RFD4's own sequence, atom-presence and structure losses are kept unchanged.
"""
import torch

from rfproteina.model_masks import compute_ae_supervision_mask
from rfproteina.partial_autoencoder.autoencoder import blended_token_weights
from rfd4_vq import VQCodebook, batch_of, load_pretrained_ae  # noqa: F401  (batch_of re-exported)


class CAShiftAutoEncoder(torch.nn.Module):
    """RFD4 AE wrapper that trains a masked-CA, CA-shift decoder.

    With n_codes > 0 the frozen-latent is quantised through a VQCodebook (Foldseek/3Di style,
    k-means initialised) before the decoder, turning the model into a partially frozen qVAE.
    """

    def __init__(self, ae, n_codes=0, ema_codes=False):
        super().__init__()
        self.ae = ae
        dim = ae.decoder.token_dim
        self.ca_shift_linear = torch.nn.Linear(dim, 3, bias=False)
        torch.nn.init.zeros_(self.ca_shift_linear.weight)  # start with zero CA drift
        self.codebook = VQCodebook(dim=ae.latent_dim, k=n_codes, ema=ema_codes) if n_codes else None
        self.last_codes = None
        self.decoder_seqs = None
        self.hook = self.ae.decoder.struct_linear.register_forward_hook(self._capture_seqs)

    def _capture_seqs(self, module, inputs, output):
        """Save decoder hidden states just before the structure head."""
        self.decoder_seqs = inputs[0]

    @staticmethod
    def ca_shifts(ca_nm, mask):
        """Return target CA shifts and their supervision mask (shift_0 is fixed at 0)."""
        shift = torch.zeros_like(ca_nm)
        shift[:, 1:] = ca_nm[:, 1:] - ca_nm[:, :-1]
        shift_mask = mask.clone()
        shift_mask[:, 0] = False
        return shift, shift_mask

    def forward(self, batch, deterministic=False):
        """Encode, mask decoder CA inputs, decode CA shifts, reconstruct all atoms."""
        enc = self.ae.encoder(batch)
        z = enc["mean"] if deterministic else enc["z_latent"]
        self.last_codes = None
        if self.codebook is not None:
            z, self.last_codes = self.codebook(z)  # nearest-centroid, straight-through

        true_ca = batch["coords_nm"][:, :, 1, :]
        true_ca = true_ca - true_ca[:, :1, :]  # r_0 at origin
        ca_shift, shift_mask = self.ca_shifts(true_ca, batch["padding_mask"])

        dec_batch = dict(batch)
        dec_batch["z_latent"] = z
        dec_batch["ca_coors_nm"] = torch.zeros_like(true_ca)  # fully mask given CA
        self.decoder_seqs = None
        dec = self.ae.decoder(dec_batch)
        seqs = self.decoder_seqs
        if seqs is None:
            raise RuntimeError("CA-shift head did not receive decoder hidden states")

        pred_shift = self.ca_shift_linear(seqs)
        pred_shift[:, 0, :] = 0.0  # r_0 fixed at the origin
        pred_ca = pred_shift.cumsum(dim=1)
        pred_ca = pred_ca * batch["padding_mask"][..., None]

        # RFD4 uses abs_coors=False: non-CA slots are offsets from each residue's CA,
        # while its own CA slot is zeroed. Rebuild the trace and add it to every atom.
        coors = dec["coors_nm"] + pred_ca[:, :, None, :]
        coors[:, :, 1, :] = pred_ca
        coors = coors * dec["emit_mask"][..., None, None]
        dec = {**dec, "coors_nm": coors}

        return enc, dec, pred_shift, ca_shift, shift_mask, true_ca


def _rigid_from_3_points(n, ca, c, eps=1e-8):
    """Build backbone frames from N,CA,C (OpenFold/AF2 convention). Returns (R,t)."""
    v1 = c - ca
    v2 = n - ca
    e1 = v1 / (v1.norm(dim=-1, keepdim=True) + eps)
    u2 = v2 - (e1 * v2).sum(-1, keepdim=True) * e1
    e2 = u2 / (u2.norm(dim=-1, keepdim=True) + eps)
    e3 = torch.cross(e1, e2, dim=-1)
    R = torch.stack([e1, e2, e3], dim=-1)  # [..., 3, 3] columns are basis vectors
    return R, ca


def backbone_fape(pred_nm, true_nm, atom_mask, residue_mask, clamp_ang=10.0, eps=1e-6):
    """Frame Aligned Point Error over atom37 coords, in Angstrom.

    Frames are N,CA,C per residue. Points are all present atoms. This replaces the
    old L2 coordinate loss with a rotation/translation-invariant structural loss.
    """
    pred = pred_nm * 10.0  # nm -> A
    true = true_nm * 10.0
    # Frame validity requires N,CA,C present and residue supervised.
    frame_ok = residue_mask & atom_mask[..., 0] & atom_mask[..., 1] & atom_mask[..., 2]
    R_pred, t_pred = _rigid_from_3_points(pred[..., 0, :], pred[..., 1, :], pred[..., 2, :], eps=eps)
    R_true, t_true = _rigid_from_3_points(true[..., 0, :], true[..., 1, :], true[..., 2, :], eps=eps)

    # Local coordinates: R^T (x - t). Shapes [b, n_frames, n_atoms, 37, 3].
    p_local = torch.einsum("bfij,bfnaj->bfnai", R_pred.transpose(-1, -2), pred[:, None, :, :, :] - t_pred[:, :, None, None, :])
    t_local = torch.einsum("bfij,bfnaj->bfnai", R_true.transpose(-1, -2), true[:, None, :, :, :] - t_true[:, :, None, None, :])
    err = (p_local - t_local).norm(dim=-1).clamp(max=clamp_ang)  # [b, f, n, a]

    pair_mask = frame_ok[:, :, None, None] & residue_mask[:, None, :, None] & atom_mask[:, None, :, :]
    err = (err * pair_mask).sum(dim=(1, 2, 3)) / pair_mask.sum(dim=(1, 2, 3)).clamp(min=1)
    return err  # [b], Angstrom


def local_huber(pred_nm, true_nm, atom_mask, residue_mask, delta_ang=1.0, eps=1e-8):
    """Huber (delta in Å) on all atoms, each expressed in its residue's backbone frame.

    Args:
        pred_nm, true_nm: [b, n, 37, 3] coordinates in nm.
        atom_mask: [b, n, 37] bool, atoms present in the true structure.
        residue_mask: [b, n] bool, supervised residues.
        delta_ang: Huber transition point in Å.
    Returns:
        Scalar mean Huber over selected atoms.
    Both structures are written in their own residue frame (N, CA, C, AF2 convention), so the
    loss is invariant to global pose and to residue orientation. CA is excluded (it is the frame
    origin and is already supervised by the CA-shift loss); N, C, O and the side chains carry
    the error.
    """
    frame_ok = residue_mask & atom_mask[..., 0] & atom_mask[..., 1] & atom_mask[..., 2]
    R_p, t_p = _rigid_from_3_points(pred_nm[..., 0, :], pred_nm[..., 1, :], pred_nm[..., 2, :], eps=eps)
    R_t, t_t = _rigid_from_3_points(true_nm[..., 0, :], true_nm[..., 1, :], true_nm[..., 2, :], eps=eps)
    p_local = torch.einsum("bnij,bnaj->bnai", R_p.transpose(-1, -2), pred_nm - t_p[:, :, None, :])
    t_local = torch.einsum("bnij,bnaj->bnai", R_t.transpose(-1, -2), true_nm - t_t[:, :, None, :])
    err = (p_local - t_local).norm(dim=-1) * 10.0  # nm -> Å
    sel = atom_mask & frame_ok[..., None]
    sel = sel.clone()
    sel[..., 1] = False  # CA: already supervised by the shift loss
    huber = torch.where(err <= delta_ang, 0.5 * err.square(), delta_ang * (err - 0.5 * delta_ang))
    return (huber * sel).sum() / sel.sum().clamp(min=1)


def ca_shift_losses(model, batch, ca_shift_weight=10.0, local_weight=1.0, local_delta=1.0,
                    vq_beta=0.25, atom_permutation=False, deterministic=False,
                    balance_weight=0.0, balance_temp=0.1):
    """RFD4 decoder losses on the rebuilt CA trace, the upweighted CA-shift loss and a local Huber.

    The local Huber (delta in Angstrom) is computed on every present atom expressed in its
    residue's own backbone frame, averaged over atoms. When a VQ codebook is present,
    balance_weight adds a local code-usage KL(batch usage || uniform) auxiliary loss.
    """
    enc, dec, pred_shift, true_shift, shift_mask, true_ca = model(batch, deterministic=deterministic)
    mask = compute_ae_supervision_mask(batch)
    cfg = model.ae.cfg_ae.loss
    token_weights = (
        blended_token_weights(batch["residue_type"], mask, cfg.balanced_fraction)
        if cfg.get("balanced_fraction", 0)
        else None
    )

    # Struct loss needs centered targets to match the CA_0=0 prediction frame.
    target_batch = dict(batch)
    target_batch["coords_nm"] = batch["coords_nm"].clone()
    target_batch["coords_nm"][:, :, 1, :] = true_ca
    # All other atoms get the same translation as their residue's CA.
    target_batch["coords_nm"][:, :, [i for i in range(37) if i != 1], :] += (
        true_ca[:, :, None, :] - batch["coords_nm"][:, :, 1:2, :]
    )

    losses = {}
    losses.update(
        model.ae.compute_kl_penalty(
            mean=enc["mean"], log_scale=enc["log_scale"], mask=mask,
            w=cfg.kl.weight, token_metrics=None,
        )
    )
    # Keep RFD4's struct metrics/RMSD for reporting; use FAPE as the structural objective.
    losses.update(
        model.ae.compute_struct_rec_loss(
            output_dec=dec, batch=target_batch, loss_mask=mask, reduce_mode="sum",
            loss_ty=cfg.struct.type, weight=cfg.struct.weight,
            token_weights=token_weights, atom_permutation=atom_permutation,
        )
    )
    fape = backbone_fape(
        dec["coors_nm"], target_batch["coords_nm"], target_batch["atom37_mask"], mask,
        clamp_ang=10.0,
    )
    losses["fape_ang"] = fape
    losses.update(
        model.ae.compute_seq_rec_loss(
            output_dec=dec, batch=batch, loss_mask=mask, weight=cfg.seq.weight,
            token_weights=token_weights,
        )
    )
    losses.update(
        model.ae.compute_atom_presence_loss(
            output_dec=dec, batch=batch, loss_mask=mask, weight=cfg.atom_presence.weight,
            token_weights=token_weights,
        )
    )

    shift_err = (pred_shift - true_shift).square().mean(-1)
    shift_loss = (shift_err * shift_mask).sum() / shift_mask.sum().clamp(min=1)

    # Residue-frame Huber over all atoms except CA (N, C, O and side chains).
    loc_loss = local_huber(
        dec["coors_nm"], target_batch["coords_nm"], target_batch["atom37_mask"], mask,
        delta_ang=local_delta,
    )

    total = (losses["kl_w"].mean() + losses["ce_seq"].mean() + losses["atom_presence_bce"].mean()
             + losses["fape_ang"].mean() + ca_shift_weight * shift_loss
             + local_weight * loc_loss)

    # VQ commitment (VQ-VAE-2): pull the encoder latents toward their assigned centroids.
    vq_extra = {}
    if model.codebook is not None:
        codes = model.last_codes
        q_hard = model.codebook.centroids[codes]
        commit = (enc["mean"] - q_hard.detach()).square().mean(-1)
        commit = (commit * mask).sum() / mask.sum().clamp(min=1)
        total = total + vq_beta * commit
        if model.training and model.codebook.ema:
            model.codebook.ema_update(enc["mean"], codes, mask)
        used, perplexity = model.codebook.usage(codes, mask)
        vq_extra = {"commit": float(commit.detach()), "codes_used": used,
                    "code_perplexity": float(perplexity)}
        if balance_weight > 0:
            bal = model.codebook.balance(enc["mean"], mask, temp=balance_temp)
            total = total + balance_weight * bal
            vq_extra["balance"] = float(bal.detach())

    metrics = {
        "loss": float(total.detach()),
        "kl_w": float(losses["kl_w"].mean().detach()),
        "fape_ang": float(losses["fape_ang"].mean().detach()),
        "ca_shift_l2": float(shift_loss.detach()),
        "local_huber": float(loc_loss.detach()),
        "struct_l2": float(losses["struct_l2"].mean().detach()),
        "ce_seq": float(losses["ce_seq"].mean().detach()),
        "atom_presence_bce": float(losses["atom_presence_bce"].mean().detach()),
        "rmsd_ang": float(losses["rmsd_no_align_a37_ang"].mean().detach()),
        "seq_rec": float(losses["seq_rec_rate"].mean().detach()),
        **vq_extra,
    }
    return total, metrics
