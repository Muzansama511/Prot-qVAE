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
from rfd4_vq import batch_of, load_pretrained_ae  # noqa: F401  (batch_of re-exported)


class CAShiftAutoEncoder(torch.nn.Module):
    """RFD4 AE wrapper that trains a masked-CA, CA-shift decoder."""

    def __init__(self, ae):
        super().__init__()
        self.ae = ae
        dim = ae.decoder.token_dim
        self.ca_shift_linear = torch.nn.Linear(dim, 3, bias=False)
        torch.nn.init.zeros_(self.ca_shift_linear.weight)  # start with zero CA drift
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


def ca_shift_losses(model, batch, ca_shift_weight=10.0, atom_permutation=False, deterministic=False):
    """RFD4 decoder losses on the rebuilt CA trace plus the upweighted CA-shift loss."""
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
    total = (losses["kl_w"].mean() + losses["ce_seq"].mean() + losses["atom_presence_bce"].mean()
             + losses["fape_ang"].mean() + ca_shift_weight * shift_loss)

    metrics = {
        "loss": float(total.detach()),
        "kl_w": float(losses["kl_w"].mean().detach()),
        "fape_ang": float(losses["fape_ang"].mean().detach()),
        "ca_shift_l2": float(shift_loss.detach()),
        "struct_l2": float(losses["struct_l2"].mean().detach()),
        "ce_seq": float(losses["ce_seq"].mean().detach()),
        "atom_presence_bce": float(losses["atom_presence_bce"].mean().detach()),
        "rmsd_ang": float(losses["rmsd_no_align_a37_ang"].mean().detach()),
        "seq_rec": float(losses["seq_rec_rate"].mean().detach()),
    }
    return total, metrics
