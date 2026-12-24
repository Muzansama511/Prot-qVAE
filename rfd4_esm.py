"""ESM-2 translator encoder and decoder LoRA for the CA-shift autoencoder.

ESMTransformerTranslator is the main translator: a small transformer encoder over
precomputed per-residue ESM-2 embeddings (1280-d) that returns the same VAE latent
dictionary as RFD4's structure encoder. ESMTranslator is the earlier per-residue MLP
kept for loading old checkpoints. LoRALinear / inject_lora freeze a pretrained decoder
and add low-rank adapters to every nn.Linear layer.
"""
import math

import torch
import torch.nn.functional as F

from rfproteina.model_masks import compute_ae_masks


def _sinusoidal_positions(length, dim, device, dtype):
    """Fixed sinusoidal positional encoding (length, dim)."""
    pos = torch.arange(length, device=device, dtype=dtype).unsqueeze(1)
    div = torch.exp(
        torch.arange(0, dim, 2, device=device, dtype=dtype) * (-math.log(10000.0) / dim)
    )
    pe = torch.zeros(length, dim, device=device, dtype=dtype)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[: dim // 2])
    return pe


class ESMTranslator(torch.nn.Module):
    """Per-residue MLP translating ESM-2 embeddings into the decoder latent.

    Legacy translator kept for loading the first ESM run's checkpoints.

    forward(batch) reads batch["esm"] (b, n, in_dim) and returns mean, log_scale, z_latent
    (b, n, latent_dim) plus emit_mask, matching RFD4 EncoderTransformer outputs.
    """

    def __init__(self, in_dim=1280, latent_dim=16, hidden=256):
        super().__init__()
        self.latent_dim = latent_dim
        self.net = torch.nn.Sequential(
            torch.nn.LayerNorm(in_dim),
            torch.nn.Linear(in_dim, hidden),
            torch.nn.GELU(),
            torch.nn.Linear(hidden, hidden),
            torch.nn.GELU(),
        )
        self.head = torch.nn.Linear(hidden, 2 * latent_dim)
        torch.nn.init.zeros_(self.head.weight)
        torch.nn.init.zeros_(self.head.bias)

    def forward(self, batch):
        _, emit_mask = compute_ae_masks(batch)
        h = self.net(batch["esm"].float())
        flat = self.head(h) * emit_mask[..., None]
        mean, log_scale = torch.chunk(flat, 2, dim=-1)
        log_scale = log_scale.clamp(-10.0, 10.0) * emit_mask[..., None]
        z = mean + torch.randn_like(log_scale) * torch.exp(log_scale)
        z = z * emit_mask[..., None]
        return {"mean": mean, "log_scale": log_scale, "z_latent": z,
                "z_latent_pre_ln": z, "emit_mask": emit_mask}


class ESMTransformerTranslator(torch.nn.Module):
    """Transformer encoder translating per-residue ESM-2 embeddings into the latent.

    Sequence context lets a residue's latent depend on neighbouring ESM embeddings, unlike
    the per-residue MLP. Padding tokens are excluded from attention via key_padding_mask and
    outputs are zeroed at non-emitted positions.
    """

    def __init__(self, in_dim=1280, latent_dim=16, hidden=256, nlayers=4, nheads=4,
                 dropout=0.0):
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden = hidden
        self.nlayers = nlayers
        self.nheads = nheads
        self.in_norm = torch.nn.LayerNorm(in_dim)
        self.in_proj = torch.nn.Linear(in_dim, hidden)
        self.layers = torch.nn.ModuleList([
            torch.nn.TransformerEncoderLayer(
                d_model=hidden,
                nhead=nheads,
                dim_feedforward=4 * hidden,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(nlayers)
        ])
        self.final_norm = torch.nn.LayerNorm(hidden)
        self.head = torch.nn.Linear(hidden, 2 * latent_dim)
        torch.nn.init.zeros_(self.head.weight)
        torch.nn.init.zeros_(self.head.bias)

    def forward(self, batch):
        _, emit_mask = compute_ae_masks(batch)
        valid = batch["padding_mask"].bool()
        h = self.in_proj(self.in_norm(batch["esm"].float()))
        h = h + _sinusoidal_positions(h.shape[1], h.shape[2], h.device, h.dtype)
        h = h * valid[..., None]
        key_pad = ~valid
        for layer in self.layers:
            h = layer(h, src_key_padding_mask=key_pad)
            h = h * valid[..., None]
        h = self.final_norm(h) * emit_mask[..., None]
        flat = self.head(h) * emit_mask[..., None]
        mean, log_scale = torch.chunk(flat, 2, dim=-1)
        log_scale = log_scale.clamp(-10.0, 10.0) * emit_mask[..., None]
        z = mean + torch.randn_like(log_scale) * torch.exp(log_scale)
        z = z * emit_mask[..., None]
        return {"mean": mean, "log_scale": log_scale, "z_latent": z,
                "z_latent_pre_ln": z, "emit_mask": emit_mask}


def build_esm_translator(arch="transformer", in_dim=1280, latent_dim=16, hidden=256,
                         nlayers=4, nheads=4):
    """Construct the requested ESM translator architecture."""
    if arch == "mlp":
        return ESMTranslator(in_dim=in_dim, latent_dim=latent_dim, hidden=hidden)
    if arch == "transformer":
        return ESMTransformerTranslator(
            in_dim=in_dim, latent_dim=latent_dim, hidden=hidden,
            nlayers=nlayers, nheads=nheads,
        )
    raise ValueError(f"unknown ESM translator arch: {arch}")


class LoRALinear(torch.nn.Module):
    """Linear layer with frozen base weights and a trainable low-rank update."""

    def __init__(self, base, rank, alpha=16.0):
        super().__init__()
        self.base = base
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = rank
        self.scaling = alpha / max(rank, 1)
        # Keep the adapters on the same device/dtype as the frozen base layer; the caller
        # injects LoRA after moving the model to CUDA, so CPU defaults would break forward.
        device, dtype = base.weight.device, base.weight.dtype
        self.lora_A = torch.nn.Parameter(torch.empty(rank, base.in_features, device=device, dtype=dtype))
        self.lora_B = torch.nn.Parameter(torch.zeros(base.out_features, rank, device=device, dtype=dtype))
        torch.nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        out = self.base(x)
        return out + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling


def inject_lora(module, rank=8, alpha=16.0):
    """Replace every nn.Linear inside module by LoRALinear; returns count replaced."""
    count = 0
    for name, child in list(module.named_children()):
        if isinstance(child, torch.nn.Linear):
            setattr(module, name, LoRALinear(child, rank, alpha))
            count += 1
        else:
            count += inject_lora(child, rank, alpha)
    return count
