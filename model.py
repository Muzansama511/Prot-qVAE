"""The qVAE: a structure-only encoder, a Gumbel-softmax dictionary, and a decoder that sees the
dictionary vector concatenated with ESM-2.

Attention uses torch's scaled_dot_product_attention (the fused path; FlashAttention on CUDA).
Not runnable; imported by train.py.

Index:
  rope    rotary position encoding applied to attention queries and keys
  Block   pre-norm transformer block (self-attention + MLP)
  Trunk   a stack of Blocks with a final LayerNorm
  QVAE    encoder + dictionary + decoder, with switches for the control models
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import geom

SCALE = 3.0  # Angstrom per model unit for local coordinates
GSCALE = 10.0  # Angstrom per model unit for recycled global coordinates


def rope(x, base=10000.0):
    """Rotary position encoding. x: (B, heads, L, D), D even. Returns the same shape, each
    (first-half, second-half) pair of channels rotated by an angle proportional to position."""
    B, H, L, D = x.shape
    half = D // 2
    freq = base ** (-torch.arange(half, device=x.device, dtype=x.dtype) / half)
    ang = torch.arange(L, device=x.device, dtype=x.dtype)[:, None] * freq[None]
    cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Block(nn.Module):
    """Pre-norm transformer block: self-attention with rotary positions, then a 4x GELU MLP.
    forward(x (B, L, width), attn_mask (B, 1, 1, L) bool, True = may attend, mod=None) -> (B, L, width).
    mod, if given, is (g1, b1, g2, b2), each (width,): adaptive layer norm, the two normalised
    activations become norm(x) * (1 + g) + b. mod=None is the plain block."""
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.n1 = nn.LayerNorm(width); self.n2 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width); self.proj = nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, x, attn_mask, mod=None):
        B, L, W = x.shape
        h = self.n1(x)
        if mod is not None:
            h = h * (1 + mod[0]) + mod[1]
        q, k, v = self.qkv(h).view(B, L, 3, self.heads, W // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(rope(q), rope(k), v, attn_mask=attn_mask)
        x = x + self.proj(a.transpose(1, 2).reshape(B, L, W))
        h = self.n2(x)
        if mod is not None:
            h = h * (1 + mod[2]) + mod[3]
        return x + self.mlp(h)


class Trunk(nn.Module):
    """`depth` Blocks followed by LayerNorm. forward(x (B, L, width), pad (B, L) bool, True = real
    residue, cycle=0) -> (B, L, width). Padding positions are never attended to.
    n_cond > 0 adds adaptive layer norm conditioned on an integer `cycle` in 0..n_cond: a learned,
    zero-initialised table gives a scale and shift for both norms of every block. Every cycle,
    including 0, goes through the same modulation."""
    def __init__(self, width, depth, heads, n_cond=0):
        super().__init__()
        self.blocks = nn.ModuleList([Block(width, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(width)
        self.width, self.depth = width, depth
        if n_cond:
            self.cond = nn.Embedding(n_cond + 1, depth * 4 * width)
            nn.init.zeros_(self.cond.weight)

    def forward(self, x, pad, cycle=0):
        m = pad[:, None, None, :]
        mods = [None] * self.depth
        if hasattr(self, "cond"):
            mods = self.cond.weight[min(cycle, self.cond.num_embeddings - 1)].view(self.depth, 4, self.width)
        for b, mod in zip(self.blocks, mods):
            x = b(x, m, mod)
        return self.norm(x)


class QVAE(nn.Module):
    """Encoder -> dictionary -> decoder.
      quant='gumbel'  encoder gives logits over K entries; the decoder gets the chosen entry
      quant='none'    control: encoder output (d_code floats) goes to the decoder unquantised
      quant='off'     control: no encoder; decoder sees ESM-2 only
      use_esm=False   control: decoder sees the dictionary vector only
    The encoder never sees ESM-2. Coordinates are divided by SCALE on the way in and multiplied on the
    way out.
    Methods:
      encode(local (B,L,14,3), mask (B,L,14), gap (B,L), pad (B,L)) -> (B, L, K) logits (or d_code)
      quantise(logits, tau, mode) -> (B, L, d_code). mode 'soft': Gumbel-softmax mixture of entries at
          temperature tau; 'st': one-hot sample with straight-through gradient; 'hard': argmax entry
      decode(z or None, esm (B,L,1280) or None, pad) -> (B, L, 14, 3) local coordinates in
          Angstrom; the plain decoder of a non-recycling model
      decode_step(z, esm, pad, prev_local, prev_glob, cycle) -> (B, L, 14, 3). One recycling pass,
          the same computation for every cycle: the decoder reads the previous local and global
          coordinates, its trunk is conditioned on the cycle number by adaptive layer norm, and
          the output is prev_local + gate[cycle] * head
      decode_recycled(z, esm, pad, resolved, n_cycles) -> (B, L, 14, 3). Starts from all-zero
          coordinates and applies decode_step n_cycles times, chaining each output into global
          coordinates (first-residue frame) for the next pass. Only the last pass carries gradient
      forward(local, mask, gap, pad, esm, tau, mode, n_cycles, resolved) -> (predicted local
          coordinates, logits or None)
    recycle=R (max number of recycling passes, 0 = off) adds rec_in (reads the recycled input,
    zero-initialised), dec.cond (adaptive layer norm table for cycles 0..R, zero-initialised) and
    gate (one scalar per cycle on the output head, initialised to 1 for cycle 0 and 0 for the
    rest). With those starting values, cycle 0 from zero coordinates equals the plain decoder and
    every later cycle adds nothing, so a model loaded from a non-recycling checkpoint gives exactly
    that checkpoint's output for any number of passes until these are trained."""
    def __init__(self, K=768, width=384, depth=6, heads=8, d_code=64, quant="gumbel", use_esm=True,
                 d_esm=1280, recycle=0):
        super().__init__()
        self.K, self.quant, self.use_esm, self.recycle = K, quant, use_esm, int(recycle)
        if recycle:
            self.rec_in = nn.Linear(84, width)
            nn.init.zeros_(self.rec_in.weight); nn.init.zeros_(self.rec_in.bias)
            self.gate = nn.Parameter(torch.tensor([1.0] + [0.0] * int(recycle)))
        if quant != "off":
            self.enc_in = nn.Linear(42 + 14, width)
            self.gap_emb = nn.Embedding(9, width)
            self.enc = Trunk(width, depth, heads)
            self.enc_out = nn.Linear(width, K if quant == "gumbel" else d_code)
            if quant == "gumbel":
                self.codebook = nn.Embedding(K, d_code)
        if use_esm:
            self.esm_in = nn.Sequential(nn.LayerNorm(d_esm), nn.Linear(d_esm, width))
        self.dec_in = nn.Linear((d_code if quant != "off" else 0) + (width if use_esm else 0), width)
        self.dec = Trunk(width, depth, heads, n_cond=int(recycle))
        self.dec_out = nn.Linear(width, 42)

    def encode(self, local, mask, gap, pad):
        B, L = pad.shape
        x = torch.cat([(local / SCALE).reshape(B, L, 42), mask.float()], -1)
        h = self.enc(self.enc_in(x) + self.gap_emb(gap), pad)
        return self.enc_out(h)

    def quantise(self, logits, tau, mode):
        if mode == "hard":
            return self.codebook(logits.argmax(-1))
        y = F.gumbel_softmax(logits.float(), tau=tau, hard=(mode == "st"), dim=-1)
        return y @ self.codebook.weight

    def _dec_in(self, z, esm):
        parts = []
        if z is not None:
            parts.append(z)
        if self.use_esm:
            parts.append(self.esm_in(esm))
        return self.dec_in(torch.cat(parts, -1))

    def decode(self, z, esm, pad):
        B, L = pad.shape
        return self.dec_out(self.dec(self._dec_in(z, esm), pad)).view(B, L, 14, 3) * SCALE

    def decode_step(self, z, esm, pad, prev_local, prev_glob, cycle):
        B, L = pad.shape
        prev = torch.cat([(prev_local / SCALE).reshape(B, L, 42), (prev_glob / GSCALE).reshape(B, L, 42)], -1)
        h = self.dec(self._dec_in(z, esm) + self.rec_in(prev), pad, cycle)
        c = min(cycle, self.gate.numel() - 1)
        return prev_local + self.gate[c] * self.dec_out(h).view(B, L, 14, 3) * SCALE

    def decode_recycled(self, z, esm, pad, resolved, n_cycles):
        B, L = pad.shape
        prev_local = torch.zeros(B, L, 14, 3, device=pad.device)
        prev_glob = torch.zeros_like(prev_local)
        for c in range(n_cycles):
            last = c == n_cycles - 1
            with torch.set_grad_enabled(last and torch.is_grad_enabled()):
                pred = self.decode_step(z, esm, pad, prev_local, prev_glob, c)
            if not last:
                with torch.no_grad():
                    prev_local = pred.detach()
                    prev_glob = geom.compose(prev_local, resolved)
        return pred

    def forward(self, local, mask, gap, pad, esm, tau=1.0, mode="soft", n_cycles=1, resolved=None):
        logits = None; z = None
        if self.quant == "gumbel":
            logits = self.encode(local, mask, gap, pad)
            z = self.quantise(logits, tau, mode)
        elif self.quant == "none":
            z = self.encode(local, mask, gap, pad)
        if self.recycle:
            return self.decode_recycled(z, esm, pad, resolved, n_cycles), logits
        return self.decode(z, esm, pad), logits
