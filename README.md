# Prot-qVAE

**All-atom protein reconstruction with a continuous latent and a CA-shift decoder** - a
codebook-free, CA-masked autoencoder built on
[RFD4-Proteina](https://github.com/RosettaCommons/RFD4-Proteina), trained on local Prot-qVAE
atom14 data with no ESM-2.

A 3.68M-parameter model trained on the full 6,361-protein split reconstructs held-out proteins to
**2.07 Å val FAPE**, with **all-atom RMSD 0.7-2.1 Å** and **~99% sequence recovery**. Going from
1,000 to 6,361 training proteins alone cut val FAPE by **1.11 Å** at equal steps.

## The idea

RFD4's decoder normally receives the C-alpha coordinates as an input hint. Here that hint is
**fully masked**: every `ca_coors_nm` input is zeroed, so the decoder has to infer the backbone
trace from the continuous VAE latent alone (the encoder mean - no VQ, no codebook).

A zero-initialised linear head on the decoder's hidden state predicts one **CA shift** per
residue, `CA_i - CA_{i-1}`. The shifts are cumulatively summed into a CA trace (`CA_0` at the
origin) which is added to every atom's local offset; each residue's own CA slot is set to that
trace. The model therefore reconstructs all atom37 positions from the latent *plus its own
cumulative trace* - geometry the decoder has to commit to explicitly, one residue at a time.

The structural objective is **FAPE** over backbone N/CA/C frames (all present atoms as points,
clamped at 10 Å, in Å), together with RFD4's sequence cross-entropy, atom-presence BCE, a small KL
term, a 10x-weighted CA-shift L2, and a **residue-frame Huber** term: every present atom except CA
is written in its residue's own backbone frame (N/CA/C, AF2 convention) and the Huber (δ = 1 Å)
of the per-atom error is averaged. It is invariant to global pose and residue orientation, so it
directly supervises side-chain and N/C/O geometry.

## Model and training

| | |
|---|---|
| Parameters | 3.68M (encoder + decoder + CA-shift head) |
| Encoder / decoder | 4 layers, 128 dim, 4 heads, pair repr 64, latent 16 |
| Data | local Prot-qVAE atom14, no ESM; full 6,361-protein train split; 99 val |
| Schedule | 60,000 steps, batch 2 x grad-accum 8, AdamW lr 1e-4 |
| Hardware | GTX 1650 (4 GB), ~13 h |

## Results

### Data scale is the biggest lever

Val FAPE (99 held-out proteins) at equal training (20k steps, same loss):

| train proteins | 1,000 | 6,361 |
|---|---|---|
| val FAPE (Å) | 3.697 | **2.586** |

The 1k model was overfitting (train FAPE 1.60 Å vs val 3.70 Å). With 6.3x more proteins the
train/val gap collapses to ~0.2 Å - the model becomes data-limited, not memorisation-limited.

![data scale](docs/figures/cashift_data_scale.png)

### The 6k run, trained to 60k steps

| step | 20k | 30k | 40k | 50k | 60k |
|---|---|---|---|---|---|
| val FAPE (Å) | 2.586 | 2.231 | 2.137 | 2.118 | **2.072** |

Most of the remaining gain arrives before step 40k; after that the curve flattens.
At step 60k: `local_huber` 0.055 (1k baseline: 0.240), sequence recovery 99.4%,
atom-presence BCE 0.0003.

![training progress](docs/figures/cashift_full_step60000_progress.png)

![FAPE train vs val](docs/figures/cashift_full_fape_train_val_overlay.png)

### All-atom reconstructions (step 60k)

All-atom RMSD after CA alignment on five sampled val proteins:

| protein | PDB | residues | all-atom (Å) | backbone (Å) | side-chain (Å) |
|---|---|---|---|---|---|
| 1 | 4I16 | 90 | 1.30 | 1.31 | 1.30 |
| 2 | 4F2E | 98 | 1.85 | 1.86 | 1.84 |
| 3 | 6LUO | 95 | 2.12 | 2.10 | 2.14 |
| 4 | 5YLG | 47 | 0.84 | 0.86 | 0.82 |
| 5 | 7RJF | 47 | 0.70 | 0.69 | 0.70 |

Side chains are now as accurate as the backbone (1k baseline averaged 2.06 Å all-atom on the
same proteins).

Full-atom reconstruction, ground truth in tan and prediction in blue, two views (depth-cued,
Chimera-style):

![all-atom 3D](docs/figures/allatom_3d_6k.png)

One protein in 2D with its per-residue side-chain error:

![7RJF all-atom overlay](docs/figures/protein5_val80_allatom_overlay.png)

### Latent space

Per-residue latents of all 6,460 train+val proteins (610,414 resolved residues, 16-d), from the
60k checkpoint, colored by amino acid. UMAP separates every residue type into its own island;
the linear view (PCA) does not: two components explain only 38% of the variance and the dominant
type per cell is pure speckle, so the type structure is strongly non-linear and spread over all
16 dimensions.

![latent UMAP](docs/figures/rfd4_cashift_latent_umap.png)

![latent PCA](docs/figures/rfd4_cashift_latent_pca.png)

### Quantized latent (VQ) experiments

To test whether the 16-d continuous latent can be replaced by a discrete codebook, we froze the
encoder of the 6k/60k checkpoint and fine-tuned only the decoder and CA-shift head for 20k steps
from it. The codebook uses k-means++ initialisation, straight-through gradients, commitment
weight 0.25 and VQ-VAE-2 EMA centroid updates (`--codes`, `--ema-codebook`). All variants stay
far behind the continuous latent on the same 99-protein val split:

| latent | val codes used | perplexity | seq rec | all-atom RMSD (Å) | val FAPE (Å) |
|---|---|---|---|---|---|
| continuous 16-d (60k checkpoint) | - | - | 0.989 | 0.7-2.1 | **2.07** |
| VQ 64 (frozen encoder) | 64/64 | 42 | 0.46 | - | 8.56 |
| VQ 512 + EMA | 512/512 | 227 | 0.91 | - | 7.83 |
| VQ 4096 + EMA | 3246/4096 (79%) | 819 | 0.984 | 2.1-3.2 | 6.12 |

More codes help monotonically, and 4096 codes keep the codebook healthy (commitment 0.25, no
scale drift once the encoder is frozen), but even then quantization costs ~4 Å FAPE and doubles
the all-atom error. The 20k fine-tune on VQ 4096 bottoms out around step 18k (6.10 Å). The
practical bottleneck is that the 16-d continuous latent is too information-dense for a few
codes; residual VQ (multiple code indices per residue) is the natural next test.

![VQ 4096 progress](docs/figures/cashift_vq4096_progress.png)

![VQ 4096 FAPE train vs val](docs/figures/cashift_vq4096_fape_overlay.png)

## What does not work yet

- **CA-CA bonds are still slightly short** (mean ratio 0.93-0.98 on some proteins): the L2 shift
  head regresses to the mean vector, which shrinks bond lengths.
- **Diminishing returns**: val FAPE barely moves after step 40k, so more steps are no longer the
  lever.
- **Latent analysis is shallow**: UMAP/PCA show clean residue-type clustering, but there is no
  sampling, interpolation or per-type sub-cluster study yet.
- **Small evaluation samples**: all-atom RMSDs are over five val proteins; no lDDT or
  side-chain-specific metrics yet.
- The pretrained RFD4 AE checkpoint was lost with `~/.cache`; no fine-tuning comparison is
  possible until it is downloaded again.

## Next steps

1. **Grow the model** - the 6k data no longer overfits a 3.68M model, so a wider/deeper "small"
   config (or more layers) is the next lever, judged on val FAPE.
2. **Fix the bond shrinkage** - predict direction and length separately, or normalise step
   lengths, and re-check the bond statistics.
3. **Latent sampling and interpolation** - draw from the prior and interpolate between proteins;
   understand the sub-clusters inside residue types (UMAP and PCA are already done).
4. **Full-atom metrics** - lDDT, side-chain chi-angle accuracy, and a full 99-protein
   all-atom evaluation.
5. **Fine-tune from the pretrained AE** once its checkpoint is restored (stored on `/mnt/d`).

## Reproducing

- Environment: micromamba env `protqvae` (Python 3.12) from `requirements.txt`, plus
  `rfd4-proteina` installed from a clone of the RFD4-Proteina repository, with a torch build
  matching the local CUDA driver (`+cu126` here).
- Launch scripts and a record of every run: `runs/` (`runs/README.md`); weights, logs and
  checkpoints: `/mnt/d/model_weights/protqvae/`.
- All live figures are in `plots/` (gitignored); the ones shown here are copies in
  `docs/figures/`.
- The earlier qVAE work and its measurements are in `READMEOLD.md` (gitignored).
