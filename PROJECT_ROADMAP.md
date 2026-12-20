# Project roadmap: comparison matrix

Status: ✅ done (report linked) · 🔄 running or scripted, results pending · ⏳ planned, not started.
Each row changes **one axis** and keeps everything else equal to the reference setting: frozen DINOv2 ViT-S/14, patch k-NN with cosine distance, image score = mean of top 1% patch distances, MVTec AD, 1 normal reference, 672 px.

## 🚨 URGENT: MVTec AD 2 public leaderboard

Goal: get an official score on the hidden `test_private` / `test_private_mixed` splits and learn from stronger entries.

| Step | Status | Evidence |
|---|---|---|
| Pick the best frozen configuration on `test_public` (4 refs 448 px vs dual memory 16 refs at 448 and 896 px), threshold = mean + 3 std of validation normal pixel scores | ✅ | [EXP-019](experiments/2026-12-19_ad2-leaderboard-config-select/REPORT.md): `dual16_448` selected (AU-PRO 5% 45.4 vs 39.9 baseline) |
| Export float16 TIFF anomaly maps + binarized maps for baseline and best configuration | ⏳ | EXP-019 export (needs Drive in Colab or the DGX) |
| Validate the format with the official MVTec AD 2 utilities, then upload (2 uploads per 7 days) | ⏳ | benchmark.mvtec.com |
| Study the top leaderboard entries and their methods; list what transfers to a frozen few-shot pipeline | ⏳ | to be written in the EXP-019 report |

## 1. Backbone (what produces the patch embeddings)

| Variant | Status | Result | Report |
|---|---|---|---|
| DINOv2 ViT-S/14 (reference) | ✅ | 96.6% image AUROC, 92.7% PRO at 672 px, 1 shot | [EXP-001](experiments/2026-12-07_mvtec-1shot-reproduction/REPORT.md) |
| DINOv3 | ✅ | lower on MVTec AD 2: −4 AUROC, −12 AU-PRO 5% | [EXP-002](experiments/2026-12-09_mvtec-ad2-shots-lighting/REPORT.md) |
| OpenCLIP (WinCLIP / WinCLIP+) | ✅ | 0-shot 90.4% AUROC / 62.1% PRO; 16-shot 96.1% / 86.3% | [EXP-005](experiments/2026-12-12_mvtec-ad-dinov2-vs-winclip-shots/REPORT.md) |
| Feature autoencoder on DINOv2 (384→64→384) | ✅ | 98.14% AUROC / 92.21% PRO, no memory bank | [EXP-012](experiments/2026-12-14_autoencoder-embeddings-benchmark/REPORT.md) |
| Distilled CNN students (ResNet18, MobileNetV3-Small) | ✅ | 86.5% / 82.2% AUROC, 16–504 FPS on CPU | [EXP-013](experiments/2026-12-14_knowledge-distillation-edge/REPORT.md) |

## 2. What the model is given (references, defects, text)

| Variant | Status | Result | Report |
|---|---|---|---|
| 1 / 2 / 4 / 8 / 16 normal references | ✅ | MVTec AD 2: 16 refs not better than 4 (−0.5 ± 1.7) | [EXP-002](experiments/2026-12-09_mvtec-ad2-shots-lighting/REPORT.md) |
| 0 references, batched zero-shot | ✅ | 94.2% AUROC / 91.6% PRO | [EXP-005](experiments/2026-12-12_mvtec-ad-dinov2-vs-winclip-shots/REPORT.md) |
| Text prompts only (WinCLIP generic vs specific) | ✅ | generic better; specific −7.2 AUROC / −13.1 PRO | [EXP-004](experiments/2026-12-12_mvtec-ad-winclip-prompts/REPORT.md) |
| 16 normal + 1 or 4 defect references (dual memory) | ✅ | 98.17 → 99.14% AUROC, PRO 92.96 → 94.82% | [EXP-010](experiments/2026-12-13_dual-memory-normal-defect/REPORT.md) |
| References taken under the new lighting (1/2/4) | ✅ | [EXP-018](experiments/2026-12-19_ad2-lighting-threshold-refs/REPORT.md): +4 lit refs, AUROC 60.2 → 67.1, false alarms 18.5% → 7.0% | |

## 3. Scoring (how distances become a score)

| Variant | Status | Result | Report |
|---|---|---|---|
| Top 1% patch distance (reference) | ✅ | | [EXP-001](experiments/2026-12-07_mvtec-1shot-reproduction/REPORT.md) |
| Dual-memory score (formula below) | ✅ | α = 0.25 chosen post hoc (leakage caveat) | [EXP-010](experiments/2026-12-13_dual-memory-normal-defect/REPORT.md) |
| WinCLIP + AnomalyDINO score fusion (z-normalized on normal images) | ✅ | [EXP-015](experiments/2026-12-19_winclip-anomalydino-fusion/REPORT.md): +0.3 pp MVTec AD, +1.9 pp MVTec AD 2 image AUROC; no AU-PRO gain | |
| Memory-bank compression: e-means vs k-means vs random vs greedy coreset | ✅ | [EXP-017](experiments/2026-12-19_emeans-vs-kmeans/REPORT.md): e-means 1% bank 97.37 AUROC / 75.01 AU-PRO 5% (full 98.17 / 76.07) | |
| Fixed threshold: false-alarm and miss counts per lighting | ✅ | [EXP-018](experiments/2026-12-19_ad2-lighting-threshold-refs/REPORT.md): 19–24% false alarms under `shift_*` | |

Dual-memory score used in EXP-010:

$$
s = d_{\mathrm{normal}} - \alpha \, d_{\mathrm{defect}} + \alpha
$$

| Symbol | Meaning |
|---|---|
| $s$ | patch anomaly score |
| $d_{\mathrm{normal}}$ | cosine distance to the nearest normal reference patch |
| $d_{\mathrm{defect}}$ | cosine distance to the nearest defect reference patch |
| $\alpha$ | weight of the defect memory (0.25) |

A patch scores high when it is far from normal patches and close to known defect patches.

## 4. Localization post-processing

| Variant | Status | Result | Report |
|---|---|---|---|
| Gaussian-smoothed patch map (reference) | ✅ | | [EXP-001](experiments/2026-12-07_mvtec-1shot-reproduction/REPORT.md) |
| SAM refinement, global parameters | ✅ | +0.63 PRO 30%, +2.53 PRO 5% | [EXP-007](experiments/2026-12-12_mvtec-ad-sam-refinement/REPORT.md) |
| SAM, per-category tuned (2 setup → 8 held-out images) | ✅ | +8.6 pp held-out IoU, 10/15 categories improve | [EXP-009](experiments/2026-12-13_mvtec-ad-sam-fixed/REPORT.md) |
| Raw attention maps instead of anomaly maps | ✅ | DINOv2 66.7% vs OpenCLIP 46.4% PRO 30% | [EXP-006](experiments/2026-12-12_mvtec-ad-attention-localization/REPORT.md) |

## 5. Dataset and condition

| Variant | Status | Result | Report |
|---|---|---|---|
| MVTec AD (15 categories) | ✅ | reproduction matches the paper | [EXP-001](experiments/2026-12-07_mvtec-1shot-reproduction/REPORT.md) |
| MVTec AD 2, 6 lighting conditions (`test_public`) | ✅ | lighting costs 0–4 points | [EXP-002](experiments/2026-12-09_mvtec-ad2-shots-lighting/REPORT.md) |
| VisA (12 categories), 1–16 shots × 3 seeds + frozen extensions | ✅ | [EXP-016](experiments/2026-12-20_visa-reproduction-extensions/REPORT.md): exact match 85.6 / 88.3 / 91.2 / 92.5 / 93.8; dual memory 95.6, Feature-AE 94.1 | |
| MVTec AD 2 hidden test set (leaderboard) | 🔄 | see URGENT section | |

## 6. Defect understanding (beyond normal vs defective)

| Variant | Status | Result | Report |
|---|---|---|---|
| Defect-type clustering (k-means, GMM, hierarchical, HDBSCAN) | ✅ | k-means 0.68 NMI / 0.56 ARI | [EXP-011](experiments/2026-12-13_defect-clustering-classification-2d/REPORT.md) |
| e-means (Meta FAIR, Faiss ≥ 1.16) vs k-means, 5 seeds | ✅ | [EXP-017](experiments/2026-12-19_emeans-vs-kmeans/REPORT.md): sklearn k-means ARI 0.570 > e-means 0.535 > faiss k-means 0.459 | |
| Defect-type classification (4-shot cosine, logistic regression) | ✅ | 76.4% / 86.7% macro-F1 | [EXP-011](experiments/2026-12-13_defect-clustering-classification-2d/REPORT.md) |
| Classifier under unseen lighting | ⏳ | | |

## 7. Deployment

| Variant | Status | Result | Report |
|---|---|---|---|
| PyTorch vs ONNX Runtime vs TensorRT FP16 | ✅ | bit-exact; TensorRT DINOv2 224 px 272 FPS | [EXP-014](experiments/2026-12-14_onnx-tensorrt-runtime/REPORT.md) |
| Real edge device (Jetson or similar), offline | ⏳ | | |

## Known caveats to fix or state in the defense

- α (dual memory) and the top-k image score were chosen after looking at test results.
- MVTec AD 2 numbers so far are on `test_public` only; the leaderboard run fixes this.
- SAM held-out sets have 8 images per category.

## Appendix: how AnomalyDINO works: current pipeline and proposed SAM extensions

### Current AnomalyDINO pipeline

```mermaid
flowchart LR
    R[Normal reference images] --> RP[Resize and form patch grid]
    RP --> RE[Frozen DINOv2 extracts patch embeddings]
    RE --> RM{Optional foreground mask}
    RM -->|Keep foreground patches| MB[Memory bank of normal patch embeddings]

    T[Test image] --> TP[Same resize and patch grid]
    TP --> TE[Frozen DINOv2 extracts patch embeddings]
    TE --> TM{Optional foreground mask}
    TM -->|Keep foreground patches| NN[Cosine distance to nearest memory-bank patch]

    MB --> NN
    NN --> SCORE[Image score: mean of highest 1% patch distances]
    NN --> MAP[Patch-distance map: reshape, upsample, smooth]
    SCORE --> DEC[Image-level anomaly ranking or thresholded decision]
    MAP --> LOC[Predicted suspicious regions]

    LOC --> GT[Compare with ground-truth defect mask]
    SCORE --> LABEL[Compare with normal/defective image label]
    GT --> MET[Localization metrics: pixel AUROC, PRO]
    LABEL --> MET2[Detection metric: image AUROC]
```

1. **Choose normal references.** For one object category, select the chosen number of defect-free reference images. DINOv2 is already pretrained and stays frozen; AnomalyDINO does not fine-tune it for the defect task.

2. **Extract reference patch embeddings.** Resize each reference image using the selected resolution and preprocessing, split it into the DINOv2 patch grid, and extract an embedding for each patch.

3. **Optionally filter background patches.** AnomalyDINO can estimate a coarse foreground mask from DINOv2 patch features using PCA. Patches estimated to belong to the background are excluded from the reference bank. This is an approximate object mask, not a defect mask, and it does not physically erase pixels from the image.

4. **Build the memory bank.** Store the remaining normal patch embeddings together. **They are not clustered.** The bank is a collection of vectors. At inference, nearest-neighbor search finds the closest normal patch embedding for each test patch.

5. **Score a test image.** Apply the same preprocessing and feature extraction to the test image. Optionally filter its background patches too. Compute each retained patch’s cosine distance to its nearest reference patch. Higher distance means the patch is less like the normal references.

6. **Produce two outputs.** The image score is the mean distance of the highest-scoring 1% of patches. The localization output keeps the patch scores in their image positions, then upsamples and smooths them into an anomaly map.

7. **Evaluate predictions.** The ground-truth image label is used to calculate image-level AUROC, which measures how well image scores rank defective images above normal ones. The ground-truth pixel mask is compared quantitatively with the predicted anomaly map to calculate localization metrics such as pixel AUROC and PRO. The masks evaluate predictions; they do not train the detector.

### Proposed experiments using Segment Anything

These are ideas to test, not part of the current AnomalyDINO pipeline:

- **Use SAM to mask the object before patch matching.** Generate an object foreground mask with a documented SAM prompt policy, then exclude background patches from both reference and test images. Compare with AnomalyDINO’s current PCA-based masking and with no masking. Measure detection, localization, and inference time.
- **Use SAM to refine a detected defect region.** Use AnomalyDINO’s anomaly map to generate a point or box prompt for SAM. Compare SAM’s output with the ground-truth defect mask on held-out images, using IoU and localization metrics. Do not use the ground-truth mask to generate prompts.

Sources: [AnomalyDINO paper](https://openaccess.thecvf.com/content/WACV2025/papers/Damm_AnomalyDINO_Boosting_Patch-Based_Few-Shot_Anomaly_Detection_with_DINOv2_WACV_2025_paper.pdf), [official detection code](https://github.com/dammsi/AnomalyDINO/blob/main/src/detection.py).
