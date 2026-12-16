# Segmentation protocol

The segmentation family trains adapted THUNDER-style MaskTransformer heads on
frozen dense patch tokens and scores official development validation data with
global sqrt-support-weighted foreground F1 (Dice), excluding background class
`0`. OCELOT is excluded because it is entirely TCGA. MoNuSAC is also excluded
because its released cohort is TCGA-derived.

## Development data

| Task | Classes | Train | Validation | Boundary |
|---|---:|---:|---:|---|
| PanNuke | background + 5 nucleus classes | 2,656 images | 2,523 images | Complete Fold1 trains; complete Fold2 validates; Fold3 is absent |
| SegPath epithelial | background / epithelium | 32,768 crops from 8,192 source images | 4,518 crops from 2,259 source images | Four train crops and two validation crops per selected source image; source sets are disjoint |
| SegPath lymphocytes | background / lymphocyte | 20,906 crops from 10,453 source images | 2,164 crops from 1,082 source images | Two crops per selected source image; source sets are disjoint |

SegPath records are deterministic seed-1337 subsets of THUNDER's official train
and validation splits. Selection is stratified by foreground presence and
dominant foreground class where applicable. Crops from one source image never
cross train/validation boundaries. THUNDER's separate test records are absent.

PanNuke is the explicit provenance exception. Its released folds combine TCGA
and local-hospital images without a reliable per-image origin field. Nanopath
therefore cannot make Fold2 demonstrably TCGA-free. Fold1/Fold2 were retained
only after the two SegPath tasks alone did not preserve the desired
Nanopath-family ordering against official THUNDER segmentation. This possible
pretraining overlap must be considered when interpreting the segmentation
component; Fold3 remains fully sealed.

Task definitions and official development splits follow
[THUNDER](https://mics-lab.github.io/thunder/). Primary data references are the
[PanNuke release](https://warwick.ac.uk/fac/cross_fac/tia/data/pannuke/) and
SegPath's [epithelial](https://zenodo.org/records/7412731) and
[lymphocyte](https://zenodo.org/records/7412529) releases. Original dataset
terms continue to govern the mirrored selected assets.

## Dense feature cache

The frozen encoder runs under fp16 autocast. The decoder input is the
final-layer patch tokens on the native `image_size / patch_size` grid, with CLS
and register tokens removed: `model(x)["patches"]` for nanopath models and the
published `encode_image()` adapter for frozen baselines. This matches THUNDER,
whose segmentation probe consumes the same final-layer spatial tokens.

Patch tokens are cached in `fp16` (kept on GPU whenever free VRAM leaves at
least 4 GiB of decoder headroom and streamed from CPU otherwise) and cast to
`fp32` per decoder batch, avoiding per-token `int8` quantization error from
outlier channels. Labels are kept at source resolution and invalid label values
are masked.

## Decoder and training

Every task uses a two-layer, eight-head pre-LayerNorm `MaskTransformer`:
parameter-free `LayerNorm` on the frozen encoder tokens before patch projection,
learned class tokens, transformer blocks, L2-normalized patch/class projections,
and cosine mask logits scaled by a learned temperature plus per-class bias
(replacing THUNDER's `LayerNorm(n_cls)`, which collapses binary logits into a
`±sign()` step function). The backbone remains frozen.

Every task uses the same fixed step budget (`2,500` target optimizer steps,
capped at `30` epochs to limit repetition on small datasets, so
`epochs = min(30, max(1, round(2500 / ceil(N_train / 64))))`), eliminating
per-dataset epoch tuning:

| Task | Epochs | Steps | AdamW learning rate | Weight decay | Classes |
|---|---:|---:|---:|---:|---:|
| PanNuke | 30 | 1,260 | 1e-3 | 1e-2 | 6 |
| SegPath epithelial | 5 | 2,560 | 1e-3 | 1e-2 | 2 |
| SegPath lymphocytes | 8 | 2,616 | 1e-3 | 1e-2 | 2 |

Batch size is 64, optimized with `AdamW` (decoupled weight decay `1e-2`; no
decay on scalar/1D params or `cls_emb`), a `10%` linear step warmup followed by
cosine decay to `0`, and gradient clipping at `1.0`. The objective is masked
cross-entropy plus batch-level foreground Soft-Dice (`c >= 1`) averaged over
classes present in the batch, preventing both all-background gradient death on
sparse foreground tasks and absent-class suppression on rare classes.
The fixed final epoch is scored once; validation never selects a checkpoint,
learning rate, or decay. Decoder initialization and training use seed 0. Only
decoder attention is forced through PyTorch's deterministic math SDPA kernel;
the frozen backbone retains its ordinary inference path.

THUNDER's published decoder uses `d_model=768` and `d_ff=3072`. Nanopath uses
`d_model=192` and `d_ff=768` with the same two-layer/eight-head structure. This
is the principal capacity deviation needed to keep the complete evaluation
under 25 minutes. Controlled wider/longer decoder trials did not improve the
ordering proxy and exceeded or eroded the runtime margin.

## Metric

Pixel counts `TP_c`, `FP_c`, and `FN_c` over valid pixels (`label != -1`) are
summed globally across all validation images for each foreground class
`c = 1 .. C - 1` (excluding background `c = 0`), then divided once per class
and combined with square-root support weights `w_c ∝ sqrt(TP_c + FN_c)`:

```text
F1_c      = 2 * sum(TP_c) / (2 * sum(TP_c) + sum(FP_c) + sum(FN_c))
Jaccard_c = sum(TP_c) / (sum(TP_c) + sum(FP_c) + sum(FN_c))
w_c       = sqrt(sum(TP_c + FN_c)) / sum_k sqrt(sum(TP_k + FN_k))
task F1   = sum_c w_c * F1_c
```

Excluding background removes the all-blank floor (predicting all zeros scores
exact `0.0`), global summation eliminates per-image `0/0` empty-tile
discontinuities and THUNDER's `16x` tile reweighting, and `sqrt`-support
weighting reduces to ordinary foreground F1 on binary tasks while preventing
ultra-rare classes (such as PanNuke dead nuclei at `0.06%` of pixels) from
dominating multiclass variance. Support-weighted foreground F1 is scored;
support-weighted Jaccard and unweighted per-class foreground F1 are retained as
diagnostics. `seg_mean_f1` is the unweighted mean of the three task F1 values.

The panel uses two exact THUNDER SegPath tasks and PanNuke as a mixed-source
diversity task. See [validation.md](validation.md) for historical protocol-v2
ordering fidelity and remaining limitations.
