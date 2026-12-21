# Prot-qVAE

**All-atom protein reconstruction with a continuous latent and a CA-shift decoder** - a
codebook-free, CA-masked autoencoder built on
[RFD4-Proteina](https://github.com/RosettaCommons/RFD4-Proteina), trained on local Prot-qVAE
atom14 data with no ESM-2.

The first small model (3.68M parameters) reconstructs held-out protein C-alpha traces to
**1.2-3.2 Å RMSD** and recovers **~99% of the sequence** after 20,000 steps on a single GTX 1650.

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
clamped at 10 Å, in Å), together with RFD4's standard sequence cross-entropy, atom-presence BCE,
a small KL term, and a 10x-weighted CA-shift L2.

## Model and training

| | |
|---|---|
| Parameters | 3.68M (encoder + decoder + CA-shift head) |
| Encoder / decoder | 4 layers, 128 dim, 4 heads, pair repr 64, latent 16 |
| Data | local Prot-qVAE atom14, no ESM; 1,000-protein seeded subset of the 6,361 train split; 99 val |
| Schedule | 20,000 steps, batch 2 x grad-accum 8, AdamW lr 1e-4 |
| Hardware | GTX 1650 (4 GB), ~4 h |

## Results so far

Held-out proteins (99), step 20,000:

- **val FAPE 3.73 Å** (from 7.85 Å at step 1,000), train FAPE 1.70 Å
- sequence recovery ~99%, atom-presence BCE ~0.0002
- CA RMSD on five sampled val proteins (Kabsch-aligned): **1.25 - 3.23 Å**

| protein | PDB | residues | CA RMSD (Å) | CA-CA bond ratio (pred/GT) |
|---|---|---|---|---|
| 1 | 4I16 | 90 | 1.71 | 0.93 |
| 2 | 4F2E | 98 | 2.16 | 1.02 |
| 3 | 6LUO | 95 | 3.23 | 1.00 |
| 4 | 5YLG | 47 | 1.38 | 0.96 |
| 5 | 7RJF | 47 | 1.25 | 0.98 |

![training progress](docs/figures/cashift_step20000_progress.png)

![FAPE train vs val](docs/figures/cashift_fape_train_val_overlay.png)

Validation FAPE is still falling at the last checkpoint; it lags training FAPE by about 2.0 Å,
the expected generalisation gap for a 3.7M model on a 1,000-protein subset.

### Reconstructions

CA traces from the final checkpoint, ground truth in tan and prediction in blue, two views per
protein (depth-cued, Chimera-style):

![CA trace reconstructions](docs/figures/chimera_style_3d.png)

One protein in 2D with its per-bond lengths (blue GT, red prediction):

![7RJF overlay](docs/figures/protein5_val80_overlay.png)

## What does not work yet

- **CA-CA bonds are slightly short on some proteins** (mean ratio 0.93-1.02): the L2 shift head
  regresses to the mean vector, which shrinks bond lengths. Not yet corrected.
- **Overfitting to the 1k subset**: train FAPE 1.70 Å against 3.73 Å on held-out proteins.
- **Full atom37 output is much noisier than the CA trace** (backbone RMSD several Å); the trace
  is what the model has really learned so far.
- Only the CA trace is compared against ground truth in the figures; side chains are not
  evaluated yet.

## Next steps

1. **Fix the bond shrinkage** - predict direction and length separately, or train the shift with
   a length-aware loss, and re-check the bond statistics.
2. **Scale up** - the full 6,361-protein train split, a wider model, and longer training; watch
   val FAPE rather than train FAPE.
3. **Fine-tune instead of training from scratch** - the pretrained RFD4 AE checkpoint was lost
   with `~/.cache`; download it again and store it on `/mnt/d` (see `AGENTS.md`), then compare
   against this from-scratch baseline.
4. **Latent analysis** - PCA/UMAP of the 16-d latent, sampling from the prior, and checking that
   the latent carries fold information.
5. **Full-atom evaluation** - lDDT, all-atom RMSD and side-chain accuracy, to compare against the
   earlier qVAE baseline.

## Reproducing

- Environment: micromamba env `protqvae` (Python 3.12) built from `requirements.txt`, plus
  `rfd4-proteina` installed from a clone of the RFD4-Proteina repository.
- Train + rebuild every figure: `runs/launch_small_retrain.sh`.
- Weights and logs: `/mnt/d/model_weights/protqvae/rfd4_cashift_scratch_fape_1k_small/`
  (symlinked at `runs/rfd4_cashift_scratch_fape_1k_small`); a record of the layout is in
  `runs/README.md`.
- All live figures are in `plots/` (gitignored); the ones shown here are copies in
  `docs/figures/`.
- The earlier qVAE work and its measurements are in `READMEOLD.md` (gitignored).
