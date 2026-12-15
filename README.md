# qVAEStrPred: a structure dictionary on top of ESM-2

Status (2026-12-15): dataset built; qVAE trained on the full set and stopped at about 4 A all-atom
RMSD on held-out proteins (target: under 1 A); a recycling fine-tune of the decoder did not improve
on it and was stopped; a second set of 10,000 proteins was built; **the generator (ESM-2 -> codes),
trained on the combined set, reaches about 10% code accuracy and 12 A structures on held-out
proteins**, far from the 4 A the true codes give. A structure-only qVAE with 256 entries and no ESM-2 in the decoder (global + self FAPE) reconstructs each residue better (0.47 A local, 87% chi-1) but the whole chain worse (5.8 A); stopped at step 54,300. Sections 1-9 are the plan; section 10 is what has been done and measured.

## 1. Goal

Learn a dictionary (codebook) of vectors such that **ESM-2 embeddings + one dictionary entry per
residue give accurate all-atom positions**. Then learn to predict the dictionary entries from the
ESM-2 embeddings alone, which makes the whole thing a one-shot sequence-to-structure predictor.

Three transformers, trained in two stages:

| Stage | Model | Input | Output |
|---|---|---|---|
| 1 | **Encoder** | atom14 local coordinates only, no ESM-2 (see 9.1) | logits over K codes per residue |
| 1 | **Decoder** | quantised vectors concatenated with ESM-2 embeddings | atom14 local coordinates |
| 2 | **Generator** (BERT-style, one shot) | ESM-2 embeddings | logits over K codes per residue |

At inference: sequence -> ESM-2 -> Generator -> codes -> Decoder (codes + ESM-2) -> atom14 -> global
coordinates. The encoder is only used in training.

Prior art that says stage 1 is trainable: Foldseek's 3Di alphabet is a VQ-VAE over per-residue
structural descriptors (20 states, built for search, not reconstruction).

## 2. Representation

- **atom14** per residue: 14 atom slots x 3 coordinates, plus a 14-slot mask of which atoms exist for
  that residue type and are resolved in the structure. Masked slots contribute nothing to any loss.
- **Frames as in AlphaFold2** (Gram-Schmidt from N, CA, C): origin at CA, `e1` along CA->C, `e2` the
  part of CA->N orthogonal to `e1`, `e3 = e1 x e2`.
- **Atoms of residue i are written in the frame of residue i-1**: `x_local = R_{i-1}^T (x - CA_{i-1})`.
  The whole input and output is therefore invariant to global rotation and translation, so plain
  transformers can be used with no equivariant machinery.
- **Getting global coordinates back:** N, CA, C of residue i in frame i-1 define frame i relative to
  frame i-1. Composing these along the chain gives every frame, then every atom.

Three things this representation forces us to handle:

1. **Monomers only for now; the first residue's frame is the global frame.** The first resolved
   residue is written in its own frame and everything else chains off it. If residues are missing in
   the middle of a chain, the next resolved residue is written in the frame of the last resolved one
   (the encoder is told the gap size), so the chain always stays connected. Multiple chains: later.
2. **Errors compound along the chain.** A small error in one residue's relative placement rotates
   everything after it. A loss on local coordinates alone will look good and still give poor global
   structures. The loss therefore needs a term on composed coordinates (section 4).
3. **Symmetric side-chain atoms** (ASP OD1/OD2, GLU OE1/OE2, PHE/TYR ring pairs) can be
   swapped without changing the structure. The loss takes the lower of the two namings, as AF2 does.

## 3. Quantisation: Gumbel-softmax, soft then hard

The encoder outputs logits over K codebook entries per residue. The vector passed to the decoder is

`z = softmax((logits + gumbel_noise) / tau) @ codebook`

- High `tau`: `z` is a soft mixture of dictionary entries, the problem is close to a plain
  autoencoder and is easy to train.
- `tau` is annealed down during training, so the model is slowly forced to commit to one entry.
- At the end: hard one-hot selection (straight-through), which is what the generator must produce.
- A small KL term to the uniform prior (soft phase only), plus a **usage term**: the KL of the
  batch-average code distribution to uniform. The per-residue KL alone let the dictionary collapse
  to 4 entries; the usage term rewards spreading use over the dictionary while each residue still
  commits to one entry.

This is the same curriculum the generator gets in stage 2, by design.

## 4. Stage 1: train the qVAE (do this first)

**Loss**
- Masked error on local atom14 coordinates (Huber or MSE), with the symmetric-atom swap.
- Error on composed coordinates over a sliding window of residues (FAPE-style), to control the
  compounding problem.
- KL to uniform over codes, small weight.

**Metrics**, all on held-out proteins, all with hard (one-hot) codes
- All-atom and backbone RMSD after superposition; local in-frame error; lDDT.
- chi-1 / chi-2 accuracy within 20 degrees (is the side chain actually right).
- Codebook usage and perplexity (how many entries are used).

**Controls that decide whether the result means anything**
- *Decoder with ESM-2 only, no codes.* Tells us how much the dictionary adds. If this is already
  good, the codes are not doing the work.
- *Continuous autoencoder, no quantisation.* The ceiling for a given bottleneck width.
- *Codes only, no ESM-2.* Tells us how much the dictionary carries on its own.

**Sweeps, in this order**
1. Dictionary size K (start 768; then 64, 256, 4096).
2. Codes per residue (1, then 2-4 from separate codebooks) if a single code cannot reach the target.
3. `tau` schedule and KL weight.

**Starting sizes:** encoder and decoder each ~6 layers, width 384, 8 heads, pre-norm, rotary position
encoding. Small enough to iterate on the laptop.

**Success criterion (proposed, see 9.3):** held-out all-atom RMSD under 1 A and backbone RMSD under
0.5 A with hard codes, on chains of up to 99 residues, with the dictionary clearly beating the
ESM-only control.

## 5. Stage 2: train the generator (after stage 1 passes)

- BERT-style encoder-only transformer, ESM-2 embeddings in, logits over K codes per residue out,
  all positions in one forward pass.
- Target: the frozen encoder's code distribution for the true structure. Start by matching the
  **soft** distribution at high temperature (an easy target), then lower the temperature until the
  target is the one-hot code. Same curriculum as stage 1.
- The decoder accepts soft mixtures, so generator output can be decoded at any temperature.
- Metrics: code accuracy and cross-entropy, then the stage 1 structure metrics on
  Generator -> Decoder output, against the true structure.

Known weakness, not addressed in the first version: one-shot prediction picks each residue's code
independently, so it cannot coordinate choices when several conformations are plausible.

## 6. Data

**Pilot set, already on disk:** `/Users/deepshah/workspace/esm2_embeddings/` (kept from 6FourierUNet).
- 6,574 PDB chains or crops of 40-99 residues, ids like `4MHV_1`.
- ESM-2 650M layer-33 per-residue embeddings (1280-d, float16), embedded on the full chain then
  cropped.
- Split: 6,374 train / 100 val / 100 test, with TM-align fold clusters in `fold_clusters.npz`.
- **It has C-alpha coordinates only.** Step 1 of the work is to re-fetch the all-atom coordinates
  for the same chains and crops from the PDB and build atom14 + masks aligned to the embeddings.

**Scale-up, later:** longer chains and more proteins (PDB clustered at 40% identity, or high-pLDDT
AFDB), embedded locally. Only after the pilot works.

## 7. Compute and speed

Checked on this machine (Apple M5, 16 GB, PyTorch 2.14, `ml` conda env), 2026-12-14:

| Feature | On Apple MPS |
|---|---|
| `flash_attn` package | Not available. It is CUDA-only. |
| `F.scaled_dot_product_attention` | Works. This is the fused attention path we use everywhere; on CUDA it dispatches to the FlashAttention kernel automatically. |
| Fused AdamW (`fused=True`) | Works. |
| float16 autocast | Works. |
| `torch.compile` | Runs on a toy layer; speed-up on the real model not measured. |

Plan: write the model against `scaled_dot_product_attention` and train on the laptop only. No Modal.

## 8. Work order

1. Build the all-atom pilot dataset (atom14, masks, frames, local coordinates).
   Verify: local -> global -> local round trip reproduces the input to ~1e-4 A.
2. Model code: encoder, Gumbel-softmax quantiser, decoder, losses.
   Verify: overfits 16 proteins to near-zero error with hard codes.
3. Train the three controls and the first qVAE on the pilot set. Verify: section 4 metrics on val.
4. Sweeps (K, codes per residue, `tau`). Pick the dictionary.
5. Freeze encoder + decoder, train the generator. Verify: section 5 metrics on val, then test once.
6. Scale up data and chain length.

## 9. Decisions (settled by the user, 2026-12-14)

1. **The encoder does not see ESM-2.** It sees structure only, so the dictionary categorises
   conformation and orientation. Residue identity reaches the decoder through ESM-2. (The atom14
   mask and coordinates still reveal the residue type to the encoder; that is inherent in atom14.)
2. **Dictionary size: start at K = 768**, one code per residue, then sweep. The 768 comes from the
   user's estimate: 20 residue types x 9 (frame) x 4 (torsion components) = 720, rounded up.
3. **Stage 1 pass mark:** the numbers in section 4.
4. **ESM-2 650M layer 33**, and the 6,574 short chains as the pilot set.
5. **No Modal at all.** Local, free runs only.
6. **Monomers only**; the first residue's frame is the global frame.

## 10. Progress and results

### Code

| File | Purpose |
|---|---|
| `build_atom14.py` | Download structures, build `data/atom14.npz` aligned to the ESM-2 embeddings |
| `data.py` | Load into padded tensors, compute local-frame coordinates; `load_all` adds a second set |
| `geom.py` | Frames, local/global conversion, chain composition, local loss, FAPE (all frames, global frame, self) |
| `model.py` | Encoder, Gumbel-softmax dictionary, decoder, decoder recycling |
| `train.py` | Training loop, schedules, hard-code evaluation (entry point) |
| `check_roundtrip.py` | Checks local -> global composition against stored global coordinates |
| `plot_curves.py` | Training and validation curves for a run -> `runs/<name>/curves.png` |
| `reconstruct.py` | Reconstruct one protein through the model; PDB files and a figure, existing atoms only |
| `train_gen.py` | Train the generator (ESM-2 -> codes) against a frozen stage 1 model; scores generator -> decoder structures |
| `build_pilot_esm.py` | Rebuild the pilot set's ESM-2 embeddings from `data/structures.tsv` -> `data/esm.npz` |
| `build_more.py` | Build a second protein set (new PDB sequence families) in the same formats: `data/more/` |

Python: `/Users/deepshah/miniconda3/envs/ml/bin/python`. Logs: `/Users/deepshah/workspace/tmp/2026-12-14_qvae_*.log`.
Checkpoints and per-evaluation logs: `runs/<name>/`.

### Dataset

**Reproducing the data.** `requirements.txt` pins the package versions used. `data/structures.tsv`
lists every structure in both sets, one row per protein (16,574 rows: 16,230 PDB chains and 344
AlphaFold database models, 16,148 distinct entries). Columns: `set` (`pilot` = `data/atom14.npz`,
`more` = `data/more/atom14.npz`), `id`, `source` (PDB or AFDB), `accession` (PDB entry or UniProt
accession), `pdb_entity`, `chain` (the chain actually used), `crop_start` (0-based start of the crop
in the full sequence), `length`, `split`, `sequence` (the cropped sequence, at most 99 residues), `full_sequence` (the
whole chain, which is what ESM-2 is run on).
PDB files are `https://files.rcsb.org/download/<entry>.cif.gz`; AlphaFold models are
`AF-<accession>-F1-model_v4.cif`, falling back to `v6` (which of the two was served is not recorded).
Not in this repository (each over GitHub's file limit): the pilot set's ESM-2 embeddings (rebuild
with `python -u build_pilot_esm.py` -> `data/esm.npz`, which `data.py` reads when the original
outside this folder is absent) and `data/more/esm.npz` (rebuild with `python build_more.py embed`).
Both are ESM-2 650M layer 33 of the full sequence, cropped to the rows in the table. The pilot
rebuild was checked against the originals on 200 proteins (per-residue cosine 1.0).

- All 6,574 proteins built; 6,562 match the old C-alpha coordinates to under 0.2 A.
- Usable after filters: 6,558 proteins (6,361 train / 99 val / 98 test), 617,842 resolved residues.
- Round trip (compose local coordinates, compare to global): worst atom 6e-4 A.
- 999 residues follow a gap of missing residues; they are written in the frame of the last resolved
  residue.
- Not checked: whether val/test are in different fold clusters from train.

### Overfit tests (hard codes, evaluated on the training proteins themselves)

Model: encoder and decoder 6 layers x width 384 each, 22.4M parameters, entry width 64, batch 32.
Soft phase: temperature 2.0 -> 0.3 over 3,600 steps, then hard codes.

| Run | Proteins | Learning rate | Steps | All-atom RMSD (A) | Median (A) | Chi-1 within 20 deg | Effective entries |
|---|---|---|---|---|---|---|---|
| `overfit16` (no usage term) | 16 | cosine | 1,500 | 5.7 at step 1,000 | 4.6 | 20% | 2.7 (4 used) |
| `overfit1024` | 1,024 | cosine to 0 | 6,000 | 3.04 | 2.24 | 41% | 90 |
| `overfit1024_K768_sat` | 1,024 | constant 3e-4 | 28,500 | best 1.64, final 2.48 | 1.27 | 51% | 272 |
| `overfit1024_K768_anneal` (continues the row above) | 1,024 | halved on plateau | +11,000 | best 1.03, last three 1.12 / 1.03 / 1.22 | 0.76 | 79% | 347 |

Pass mark was about 1.5 A; the annealed run passes. It was stopped two halvings early.

What the overfit tests showed:

- **16 proteins is not a test.** The decoder memorises them from ESM-2 and the dictionary collapses.
- **The soft phase is unstable and slow; most learning happens with hard codes.**
- **Constant learning rate cannot hold a good solution.** Evaluations swing by 1 A or more because a
  few changed codes are amplified along the chain. Halving the learning rate on plateau removes most
  of the swing, and each halving gave a step down in every metric.
- **It is slow.** About 40,000 steps (1,250 passes over 1,024 proteins) to reach 1 A.
- **Side chains come last.** Chi-1 stayed at guessing level until RMSD was under about 2.5 A.

### Full training (`full_K768`), stopped by the user at step 47,500 as converged

6,361 training proteins, batch 32, K = 768. Soft phase 3,600 steps, then hard codes. Learning rate
3e-4, halved on plateau at steps 32,000, 39,000 and 45,000. About 6.5 hours on the laptop.
Curves: `runs/full_K768/curves.png` (`python plot_curves.py full_K768`).

Hard codes, held-out proteins:

| Checkpoint | Set | All-atom RMSD (A) | Median (A) | Backbone RMSD (A) | Local error (A) | FAPE | C-alpha lDDT | Chi-1 within 20 deg | Effective entries |
|---|---|---|---|---|---|---|---|---|---|
| `best.pt` (step 33,000) | val (99) | 4.05 | 3.65 | 3.84 | 0.63 | 4.68 | 0.65 | 55% | 322 |
| `best.pt` (step 33,000) | test (98) | 3.89 | 3.47 | 3.67 | 0.62 | 4.55 | 0.66 | 57% | 312 |
| `ckpt.pt` (step 47,000) | val (99) | 4.04 | 3.57 | 3.83 | 0.60 | 4.60 | 0.65 | 65% | 381 |
| `ckpt.pt` (step 47,000) | test (98) | 3.86 | 3.32 | 3.64 | 0.59 | 4.42 | 0.67 | 66% | 377 |

**Stage 1 target (under 1 A all-atom, under 0.5 A backbone, held out) is not met: about 4 A.**
Use `ckpt.pt`: same RMSD as `best.pt`, better side chains. The test set was scored once, here.

What the run showed:

- **No overfitting until annealing, then overfitting in the global structure only.** At step 32,000
  training and validation proteins scored the same (4.96 vs 4.72 A, hard codes). At step 39,000,
  300 training proteins were at 3.33 A (median 2.2) against 4.16 A (median 3.8) on validation, while
  local error (0.59 vs 0.62 A) and chi-1 (62% vs 60%) stayed equal. Halving the learning rate from
  then on improved training proteins only.
- **The codes carry the structure; ESM-2 mostly helps side chains.** On validation, zeroing ESM-2 at
  the decoder moves RMSD 4.1 -> 5.6 A and side-chain local error 0.96 -> 1.56 A; shuffling the codes
  along the chain gives 16.9 A. This is a probe of the trained model, not the ESM-only control.
- **The dictionary itself was not learned.** Entries have cosine 0.995 to their random
  initialisation after 45,000 steps and move about 0.2% of their length per 1,000 steps, against
  1-2.5% for neighbouring layers. They start about 20x larger than other weights, so Adam's steps
  are tiny in relative terms. Encoder and decoder learned to use fixed random vectors as labels, so
  similar conformations do not have similar entries and soft mixtures blend unrelated vectors.
- **Data against model size.** 615,281 training residues for 22.4M parameters. A Chinchilla-style
  rule (about 20 tokens per parameter, fitted on language models) would ask for about 440M.

### More measurements on the full-run model (`runs/full_K768/ckpt.pt`)

- **Is the dictionary collapsed? No.** The 768 entries are as spread out as random vectors (no pair
  with cosine above 0.9; effective rank 61 of 64), because they still are their random starting
  vectors. Usage on 142,000 training residues: 662 entries used, 106 never used, 414 effective
  entries, top entry 2.4% of residues, 421 entries to cover 90%. The encoder gives its chosen entry
  59% probability on average.
- **The decoder reads the dictionary mostly along two directions.** After the decoder's input
  layer, 86% of the variance between entries lies in 2 directions and 92% in 4. Entries stay
  distinguishable (10 of 662 have a near-duplicate in the top 4 directions, none in the top 8).
  Untested reading: these are the two main backbone angles.
- **The error is drift along the chain.** Protein `9DEA_1` (validation, the median case, 80
  residues): 3.57 A all-atom when best-fitted, 7.97 A when only the first residue's frame is
  aligned. Per-residue error then grows from 1.7 A at residue 11 to 12.6 A at residue 71.
  `python reconstruct.py full_K768 9DEA_1 val first`; ChimeraX view file
  `runs/full_K768/recon/9DEA_1_first_view.cxc`.
- **Clashes.** The misplaced helices overlap neighbours. FAPE has no steric term and is capped at
  10 A, so it does not penalise overlap as such. Not yet counted.

### Recycling fine-tune (stopped; no gain over the base model)

Idea (user): the encoder and dictionary do their job; the decoder gets each residue slightly wrong
and the errors compound. Let the decoder look at its own result and correct it, and use a Huber
loss for the local regression.

Final design (`model.py`: `decode_step`, `decode_recycled`; `train.py`: `--recycle`, `--rec_start`,
`--huber`, `--local_w`, `--rec_lr_mult`):

- **One uniform step for every pass:** `new = previous + head`. The decoder reads the previous
  coordinates (local, and chained into global; all zeros before the first pass) through one added,
  zero-initialised layer (`rec_in`). The head therefore predicts the whole structure on pass 0 and
  a shift afterwards. The pass number is not given to the decoder (adaptive layer norm on the pass
  number exists in `Trunk`/`Block` but is switched off).
- **Passes:** the first `--rec_start` (500) steps use one pass; then 1 + min(5, round(Gamma(3)))
  per step; 6 at evaluation. Coordinates are detached between passes; only the last pass is trained.
- **Everything is trainable**, encoder and dictionary included.
- **Loss:** 4 x Huber (delta 1 A) on local coordinates + FAPE (+ the usage term).
- **Learning rates are read from `runs/<name>/lr.json` at every epoch** (198 steps) and can be
  edited while training runs: `lr` (base, 1e-4) and `rec_lr` (`rec_in`, 1e-3). The plateau rule
  halves both in the file.

Runs, all starting from `runs/full_K768/ckpt.pt` (held-out: 4.04 A all-atom, 0.60 A local, 65% chi-1;
2.59 A on a 300-protein training sample):

| Run | Design | Steps | Held-out all-atom RMSD, 6 passes / 1 pass (A) | Local error (A) |
|---|---|---|---|---|
| `full_K768_recycle_v1_nonresidual` | each pass re-predicts the coordinates | 4,000 | 4.16 / 4.13 | 0.585 |
| `full_K768_recycle_v3_diverged` | residual, per-pass gate and adaptive layer norm at 10x rate, loss on last pass | 1,500 | 23.4 / 55.0 | 2.30 |
| `full_K768_recycle_v4_gated` | same with loss on first and last pass | 1,000 | 4.217 / 4.216 (gates stayed at 0) | 0.594 |
| `full_K768_recycle` | final design above | 26,700 | best 4.18 / 4.18 (step 13,000); last 4.32 / 4.39 | 0.62 at the end |

Outcome of the final run: it learned to output a shift on later passes, but six passes never beat
the base model (best 4.18 A against 4.04 A), single evaluations swung between 4.2 and 8.2 A at
constant rate, chi-1 fell to 32-45%, and the fit to training proteins was lost (4.24 A on the
training sample at step 19,000 against the base's 2.59 A). Two learning-rate halvings (steps 19,000
and 25,000) brought local error back to 0.62 A but not the global structure. Open explanations, not
tested: the decoder is not told which pass it is on; the dataset is small.

### Second protein set (`data/more/`, built 2026-12-15)

`build_more.py`: PDB X-ray chains at 2.5 A or better, 40-400 residues, one chain per 30%
sequence-identity cluster (RCSB clustering), excluding every cluster that contains a PDB protein of
the pilot set (all 200 validation and test proteins included). 14,264 new clusters were available;
11,500 chains were downloaded without failures and 10,000 kept: 955,973 residues, 934,700 with
backbone. Each is a crop of at most 99 residues with ESM-2 650M layer-33 embeddings computed on the
full chain. Used as extra training data only.

`data/more/esm.npz` (2.4 GB) is over GitHub's file limit and is not in the repository; rebuild it
with `python build_more.py embed` (about 50 minutes on an M5). The pilot set's embeddings live outside
this folder, in `/Users/deepshah/workspace/esm2_embeddings/`.

Check with the frozen stage 1 model and true codes on 300 of them: local error 0.61 A, chi-1 65%
(pilot held-out: 0.60 A, 65%), all-atom RMSD 5.34 A (median 4.39; pilot held-out 4.04). Swapping in
another protein's embeddings gives 8.22 A, so the embeddings are matched to the right proteins.
Not checked: the 344 AlphaFold-model proteins of the pilot set against the clustering (none is in
validation or test); why the global RMSD is higher on the new proteins.

### Generator (ESM-2 -> codes), `train_gen.py`

Frozen stage 1 model `runs/full_K768/ckpt.pt`: its encoder labels each residue with a code
distribution, its decoder turns the generator's top code into a structure for scoring. The decoder
is never trained and is not in the loss. With true codes the decoder gives 4.04 A on held-out
proteins. Cross-entropy of a uniform guess over 768 codes is 6.64; of the overall code frequencies
about 5.9-6.0. Accuracy is against the encoder's top code.

| Run | Layers x width (params) | Training proteins | Target | Steps | Top-1 train / held-out | Held-out all-atom RMSD (A) |
|---|---|---|---|---|---|---|
| `gen_d12` | 12 x 512 (38.9M) | 6,361 | one-hot | 3,400 (stopped) | 94% / 5.9% | 13.3 |
| `gen_d6_soft` | 6 x 256 (5.3M) | 6,361 | encoder distribution, T = 1 | 8,000 (stopped) | 49% / 7.1% (best held-out 8.7% at step 1,000) | 12.4-12.9 |
| `gen_d6_t03_more` | 6 x 256 (5.3M) | 16,361 | encoder distribution, T = 0.3 | 20,000 (finished) | 33.1% / 9.1% (best held-out 10.0% at step 2,000) | 11.8 at the end; best 11.7 (step 16,000) |

- On the pilot set alone both model sizes memorised the training proteins and stayed at 7-9%
  held-out accuracy; held-out cross-entropy rose from step 1,000 on.
- With 2.6 times more training proteins, training and held-out accuracy stay level for the first
  3,000 steps and held-out accuracy peaks at 10.0% (top-5 31%); held-out cross-entropy is lowest at
  step 3,000 (4.29) and rises to 5.09 by the end while training accuracy climbs to 33%. So more data
  delayed memorisation (from step 1,000 to 3,000) and raised the held-out peak by about 1.3 points.
  Two things changed at once (data and target temperature), so their effects are not separated.
- In every run the held-out structure is 11.7-14 A, the level of the one-fixed-code ablation
  (12.0 A); local error stays at 1.30-1.41 A against 0.60 A with true codes.
- Not computed: the accuracy obtainable from the amino-acid type alone.

Command for the last run: see the header of `train_gen.py` (with `--width 256 --depth 6 --heads 8
--t_target 0.3`). Log: `/Users/deepshah/workspace/tmp/2026-12-15_qvae_gen_d6_t03_more.log`.

### Structure-only qVAE, 256 entries (`K256_noesm_gfape`), stopped by the user at step 54,300

Changes from `full_K768` (all the user's, 2026-12-15): K = 256; the decoder gets **no ESM-2** (codes
only, so the codes must carry residue identity); trained on the combined 16,361 proteins
(`--extra data/more`); the all-frames FAPE is replaced by **global FAPE** (mean atom distance in the
first-residue frame, uncapped, `geom.fape_global`) plus **self FAPE** (each residue's own atoms in
its own frame, `geom.fape_self`). Local loss, KL and usage terms unchanged. 21.5M parameters.

```
python -u train.py --name K256_noesm_gfape --K 256 --no_esm --extra data/more --fape_global \
  --fape_w 0.005 --saturate --anneal --patience 6 --soft_steps 3600 --steps 400000 --bs 32 --eval_every 1000
```

**The global FAPE weight had to be 0.005.** At weight 1 (`_v1_collapsed`) the dictionary collapsed
to 1 entry by step 2,000; at 0.1 (`_v2_w01_collapsed`) to 2-5 entries, with a blow-up to 28 A at
step 5,000. Measured gradient size per term at unit weight, fresh model, one batch: old all-frames
FAPE 9.5, local loss 51, self FAPE 142, **global FAPE 3,491** (the chain composition gives every
residue a lever arm on all later atoms, and nothing caps or averages it). Gradients are clipped to a
fixed total, so the global term was nearly the whole update. At 0.005 the dictionary formed normally.

Held-out proteins (99), hard codes:

| Step | Rate | All-atom RMSD (A) | Median (A) | Global FAPE (A) | Local error (A) | Self FAPE (A) | Chi-1 | Entries used / effective |
|---|---|---|---|---|---|---|---|---|
| 2,000 (soft) | 3e-4 | 14.95 | 13.76 | 28.8 | 1.03 | 0.83 | 38% | 98 / 42 |
| 6,000 | 3e-4 | 9.99 | 9.69 | 17.9 | 0.61 | 0.48 | 69% | 251 / 189 |
| 12,000 | 3e-4 | 8.31 | 8.32 | 14.6 | 0.51 | 0.35 | 86% | 256 / 220 |
| 20,000 | 3e-4 | 7.45 | 7.06 | 13.1 | 0.50 | 0.33 | 86% | 256 / 224 |
| 34,000 | 3e-4 | 6.31 | 5.94 | 11.2 | 0.47 | 0.30 | 88% | 256 / 228 |
| 40,000 | halved to 1.5e-4 | 6.69 | 6.48 | 12.0 | 0.48 | 0.31 | 87% | |
| 48,000 (best, `best.pt`) | 1.5e-4 | **5.83** | 5.47 | 10.8 | 0.47 | 0.30 | 87% | 256 / 228 |
| 54,000 (last checkpoint) | halved to 7.5e-5 | 5.85 | 5.32 | 10.9 | 0.47 | 0.30 | 87% | 256 / 227 |
| `full_K768`, final | | 4.04 | 3.57 | | 0.60 | | 65% | 629 / 381 of 768 |

- **Per residue it beats `full_K768`**, from codes alone: local error 0.47 A against 0.60 A, chi-1
  87% against 65%, every entry in use.
- **The whole chain is about 1.8 A worse** (5.8 A against 4.04 A) and was moving by tenths of an
  angstrom per halving when stopped.
- **No overfitting**: at step 54,000 training local error 0.45 A (held-out 0.47), training global
  FAPE 10.3 A (held-out 10.9). The limit is what the model can fit, not generalisation.
- **Raising the global weight later did not help** (`K256_noesm_gfape_w03`: from the step-20,000
  checkpoint with `--fape_w 0.03 --hard_only`, 8,000 steps): 6.78 A against 6.67 A for the original
  at the same point, with slightly worse per-residue numbers. No collapse.
- Not tested: whether the global shortfall comes from K = 256, from removing ESM-2, or from the
  loss change (three changes were made at once). The generator has not been retrained on these codes.

Logs: `/Users/deepshah/workspace/tmp/2026-12-15_qvae_K256_noesm_gfape*.log`.

### From a fresh clone

Everything needed to rerun is in the repository except three kinds of file, each over GitHub's
100 MB limit:

| Missing after a clone | Size | How to get it back |
|---|---|---|
| `data/esm.npz` (pilot ESM-2 embeddings) | 1.6 GB | `python -u build_pilot_esm.py` |
| `data/more/esm.npz` (second set's ESM-2 embeddings) | 2.3 GB | `python -u build_more.py embed` |
| `runs/gen_d12/best.pt`, `ckpt.pt` (the generator that memorised) | 148 MB each | not recoverable except by retraining; `log.jsonl` is kept |

```
pip install -r requirements.txt          # Python 3.12
python -u build_pilot_esm.py             # needed by anything that uses ESM-2: full_K768, train_gen.py
python -u build_more.py embed            # needed for --extra data/more with ESM-2, and for train_gen.py --extra
python -u train.py --name K256_noesm_gfape ...   # structure-only runs (--no_esm) need neither embedding file
```

- Both embedding scripts download the ESM-2 650M weights (2.5 GB) on first use and run on MPS or CPU.
- `data/atom14.npz`, `data/more/atom14.npz` and both per-protein caches are in the repository, so
  no structure has to be downloaded again. To rebuild them from scratch use `data/structures.tsv`;
  `build_atom14.py` as written reads its protein list from a file outside this repository
  (`esm2_embeddings/dataset.npz`), whose contents the table reproduces (ids, crops, sequences, splits).
- All checkpoints other than `gen_d12` are in `runs/`, with their per-evaluation `log.jsonl`.
- The log paths quoted in this README (`/Users/deepshah/workspace/tmp/...`) are on the original
  machine only; every number in the tables is also in the corresponding `runs/<name>/log.jsonl`.

### Bucket list (not started; nothing here runs without the user)

- Energy fine-tune with tmol, as in RFD4, to remove clashes. First check that tmol runs locally.
- Larger training set. The user suggested about 10,000 proteins; that is only 1.6x the current set
  (about 1M residues). A 20-tokens-per-parameter rule (Chinchilla, fitted on language models) would
  ask for about 440M residues for 22M parameters, so a much larger set or a much smaller model is
  the real lever.
- More than one code per residue; ESM-2 dropout at the decoder; nearest-neighbour VQ with EMA.
- The dictionary stays as it is (user). For the record, its entries are still their random
  initial vectors; a smaller initial scale or its own learning rate would let them be learned.
- The three controls from section 4 and other ablations, once there is a working model.
- The generator (section 5) waits on a stage 1 model that meets the target.
