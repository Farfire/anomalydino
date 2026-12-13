# EXP-006: DINOv2 vs OpenCLIP self-attention and defect localization on MVTec AD

**Date** 2026-12-12. **Status** completed (visuals superseded by follow-up revision per Fabian's 2026-12-13 review). **Backend** HubIA DGX A100 (`prod10`, MIG `1g.10gb`, Slurm job `13611`).

> **Review note (Fabian, 2026-12-13):** Original figures kept for record, but flagged as unsatisfactory for four reasons: (1) the first column drew a green contour over the defect instead of showing the raw unannotated photo first; (2) anomaly maps (`inferno`) and self-attention maps (`viridis`) used different colormaps without a colorbar legend; (3) the showcase showed only 1-shot AnomalyDINO and 4-shot WinCLIP+ instead of 0/1/4/16-shot progression per defect; and (4) the OpenCLIP self-attention border dots looked suspicious and required algorithmic verification. Addressed in the follow-up visual study.

## 1. Objective

Measure how well raw last-block CLS-to-patch self-attention maps from frozen DINOv2 (ViT-S/14, 672 px) and OpenCLIP (ViT-B/16+, 240 px) align with ground-truth defect masks across all 1,725 MVTec AD test images, and visually compare both models' self-attention maps side by side against AnomalyDINO and WinCLIP+ anomaly heatmaps.

## 2. Hypotheses

- **H1** Raw self-attention maps highlight salient foreground structures rather than reliably isolating defects on all categories (so attention maps are not a substitute for anomaly maps). Verdict: confirmed overall (DINOv2 attention AU-PRO 30% = 66.7% vs AnomalyDINO 1-shot 92.7%; OpenCLIP attention AU-PRO 30% = 46.4%).
- **H2** DINOv2 self-attention aligns far better with local defects than OpenCLIP self-attention. Verdict: confirmed (+20.4 pp AU-PRO 30%, +28.9 pp AU-PRO 5%, 35.6% vs 1.9% peak-in-mask hit rate, and 6.79x vs 2.15x defect-to-background attention ratio).

## 3. Setup

- **Dataset** All 15 MVTec AD categories (1,725 test images: 467 normal, 1,258 defective). Ground-truth masks were used only for quantitative alignment and contour overlays.
- **DINOv2 attention** Frozen `dinov2_vits14` at 672 px (48 x 48 patch grid). Computed exact CLS-to-patch softmax attention weights in the last transformer block (`model.blocks[-1]`), averaged over all 6 attention heads, and bilinearly upsampled to original image resolution.
- **OpenCLIP attention** Frozen `ViT-B-16-plus-240` (`laion400m_e31`) at 240 px (15 x 15 patch grid). Computed exact CLS-to-patch attention weights in `visual.transformer.resblocks[-1]` with `need_weights=True, average_attn_weights=True`, bilinearly upsampled to original resolution.
- **Metrics** Streaming pixel AUROC, AU-PRO 30%, and AU-PRO 5% treating raw attention directly as an anomaly map, plus defective-image **peak-in-mask rate** (fraction of defective images whose single highest-attention pixel falls inside the GT defect mask) and **defect/background attention ratio** (mean attention inside GT mask divided by mean outside). Code: [jobs/mvtec_study.py](../../jobs/mvtec_study.py) (Part 3, commit `5db51eb`).

## 4. Runs and hardware

- Executed as Part 3 of Slurm job `13611` on HubIA DGX `prod10` (A100 `1g.10gb`, 4 CPUs, 14 GB RAM). Wall time for extracting attention across all 1,725 images for both backbones, computing streaming metrics, and saving 15 six-panel figures: **406.8 s** (6.8 min).
- All 15 per-category six-panel visual overlays were backed up to git-ignored `results/mvtec-study-13611/panels_attention/`, with 4 representative categories combined into `attention_showcase.jpg` in this folder.

## 5. Results

### 5.1 Macro summary across 15 categories (1,725 images)

| Map | Pixel AUROC (%) | AU-PRO 30% (%) | AU-PRO 5% (%) | Peak-in-mask rate (%) | Mean defect/bg ratio |
|---|---:|---:|---:|---:|---:|
| AnomalyDINO 1-shot map (672 px, reference) | **96.9** | **92.7** | **77.2** | n/a | n/a |
| DINOv2 ViT-S/14 raw CLS attention (672 px) | 83.9 | 66.7 | 33.6 | **35.6** | **6.79x** |
| OpenCLIP ViT-B/16+ raw CLS attention (240 px) | 77.1 | 46.4 | 4.7 | 1.9 | 2.15x |

### 5.2 Per-category alignment metrics

| Category | AnomalyDINO 1-shot PRO 30% | DINOv2 Attn PxAUROC | DINOv2 Attn PRO 30% | DINOv2 Peak in Mask | DINOv2 Defect/Bg | CLIP Attn PxAUROC | CLIP Attn PRO 30% | CLIP Peak in Mask | CLIP Defect/Bg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bottle | 96.3 | 77.6 | 56.7 | 38.1% | 3.44x | 62.4 | 28.2 | 0.0% | 0.87x |
| cable | 89.5 | 73.6 | 36.0 | 9.8% | 2.51x | 72.7 | 20.3 | 6.5% | 1.41x |
| capsule | 97.4 | 89.0 | 67.2 | 10.1% | 4.43x | 82.8 | 51.8 | 0.9% | 2.96x |
| carpet | 97.8 | 87.5 | 79.8 | 36.0% | 11.74x | 90.7 | 74.1 | 0.0% | 2.93x |
| grid | 97.3 | 97.9 | 91.7 | 70.2% | 15.56x | 90.2 | 70.5 | 1.8% | 3.00x |
| hazelnut | 97.4 | 88.2 | 59.9 | 30.0% | 5.17x | 75.9 | 36.8 | 0.0% | 2.00x |
| leather | 97.8 | 96.6 | 96.9 | 65.2% | 22.47x | 94.6 | 88.8 | 0.0% | 7.61x |
| metal_nut | 94.2 | 70.2 | 41.6 | 21.5% | 2.49x | 60.6 | 21.3 | 0.0% | 0.92x |
| pill | 97.2 | 77.3 | 76.5 | 41.1% | 4.71x | 67.0 | 42.5 | 0.0% | 1.64x |
| screw | 93.1 | 93.4 | 77.0 | 6.7% | 6.18x | 82.5 | 43.5 | 0.0% | 1.56x |
| tile | 87.8 | 80.9 | 66.2 | 61.9% | 5.08x | 80.5 | 58.5 | 9.5% | 1.96x |
| toothbrush | 94.6 | 85.6 | 70.6 | 20.0% | 5.14x | 80.3 | 37.5 | 0.0% | 1.47x |
| transistor | 65.4 | 66.9 | 32.0 | 17.5% | 2.31x | 59.4 | 18.7 | 7.5% | 0.91x |
| wood | 94.8 | 86.1 | 83.4 | 66.7% | 6.51x | 79.0 | 61.3 | 1.7% | 1.75x |
| zipper | 89.0 | 88.3 | 65.1 | 38.7% | 4.06x | 77.9 | 41.5 | 0.0% | 1.32x |

![Per-category comparison of raw self-attention vs AnomalyDINO anomaly maps](attention_vs_anomaly_bars.png)

Real measured data across all 1,725 MVTec AD images. Look at the right panel: DINOv2's highest-attention patch lands inside the defect mask on 62% to 70% of texture defects (`grid`, `leather`, `tile`, `wood`), whereas OpenCLIP's peak lands inside the defect on 0% of images in 9 of 15 categories.

![Four-category visual showcase comparing anomaly maps and self-attention maps](attention_showcase.jpg)

Real MVTec AD test images (top to bottom: `leather/cut`, `grid/broken`, `screw/scratch_head`, `transistor/cut_lead`). Green outlines mark ground-truth defects. Look at column 4 (`DINOv2 self-attention`): on uniform textures (`leather`, `grid`), raw DINOv2 attention locks directly onto the defect with zero references, whereas on objects (`screw`, `transistor`), it tracks normal foreground geometry (screw threads, transistor body). Look at column 6 (`OpenCLIP self-attention`): bright yellow sink patches sit along the image borders instead of on the defect.

### 5.3 Revised visuals: PRO explainer, 4 separate 0/1/4/16-shot comparisons, and OpenCLIP sink diagnosis (2026-12-13, job `13634`)

- **How AU-PRO 30% is computed (real data on `tile/glue_strip/011`, raw photo first):**
  ![Visual explanation of PRO threshold sweep and binary overlap](how_pro_is_computed.png)
- **OpenCLIP border-dot diagnosis (algorithm verified, no bug):** Inspecting all 12 transformer blocks of OpenCLIP `ViT-B-16-plus-240` (`batch_first=True`, [openclip_attention_diagnosis.json](openclip_attention_diagnosis.json)) shows that layers 0 to 3 distribute CLS attention normally across the grid (border mass 14% to 28%, close to the 24.9% geometric border area). Starting at layer 4, OpenCLIP concentrates **50% to 76%** of CLS attention onto fixed border patches (for example row 8 col 14 on both `leather` and `screw`, row 10 col 0 on `grid`, row 4 col 14 on `transistor`). This is the known ViT register/attention-sink artifact (Darcet et al., ICLR 2024, "Vision Transformers Need Registers"), not an indexing error. Attention Rollout across all 12 layers recovers the centered object (`screw`) alongside the border sinks, while raw un-windowed patch-to-text dot products invert on textures because CLIP aligns only pooled CLS tokens with text (the reason WinCLIP uses masked sliding-window CLS pooling).
  ![OpenCLIP attention layer diagnosis on leather](openclip_attn_diagnosis_leather_cut_011.png)
  ![OpenCLIP attention layer diagnosis on screw](openclip_attn_diagnosis_screw_scratch_head_015.png)
- **Four separate 0/1/4/16-shot comparison figures (raw unannotated photo first, unified `inferno` colormap):**
  - [Leather cut (011)](compare_leather_cut_011.png)
  - [Grid broken (007)](compare_grid_broken_007.png)
  - [Screw scratch_head (015)](compare_screw_scratch_head_015.png)
  - [Transistor cut_lead (003)](compare_transistor_cut_lead_003.png)

## 6. Observations

- **Why DINOv2 self-attention works on textures but not objects.** Self-supervised DINOv2 naturally attends to visually distinct foreground regions. On uniform textures (`leather` 96.9% PRO, 22.5x ratio; `grid` 91.7% PRO, 15.6x ratio; `wood` 83.4% PRO), the defect is the only visual discontinuity in the frame, so raw CLS attention acts like an accidental zero-shot defect detector. On structured objects (`screw` 6.7% peak hit, `cable` 9.8%, `transistor` 32.0% PRO), the entire object is salient, so attention lights up normal threads, wires, and edges rather than the small defect.
- **OpenCLIP attention sinks.** In OpenCLIP ViT-B/16+, the last-block CLS token concentrates extreme attention weights on a few border or background patches (a well-documented Vision Transformer register/attention-sink artifact). That drives its peak-in-mask rate to 1.9% overall (0.0% on 9 categories) and AU-PRO 5% to 4.7%, even though its window-level feature matching (`WinCLIP+`) still localizes reasonably well.
- **Patch-resolution difference is visible in the panels.** Comparing column 3 (AnomalyDINO 48 x 48 patch grid) and column 5 (WinCLIP+ 15 x 15 grid), WinCLIP+ produces much broader halos around small defects like `screw/scratch_head`, explaining its lower AU-PRO 30% and AU-PRO 5% in EXP-005.

## 7. Conclusion

Self-attention maps are **not** reliable anomaly maps: on objects they highlight normal foreground structure in DINOv2 and collapse onto border attention sinks in OpenCLIP. However, DINOv2's strong spatial sensitivity to local discontinuities (6.79x defect-to-background attention ratio vs 2.15x for OpenCLIP) helps explain why its patch embeddings localize defects so much more cleanly than CLIP's.

## 8. Next steps

- Inspect all 15 individual category panels in local `results/mvtec-study-13611/panels_attention/` when writing final slides or reports.
- See [EXP-007](../2026-12-12_mvtec-ad-sam-refinement/REPORT.md) for using Segment Anything (SAM) to sharpen the actual AnomalyDINO and WinCLIP+ anomaly maps.

## 9. Files

- [Machine-readable per-category attention metrics](metrics.json) and [OpenCLIP layer diagnosis JSON](openclip_attention_diagnosis.json)
- [Quantitative alignment chart](attention_vs_anomaly_bars.png), [PRO explainer](how_pro_is_computed.png), and [4-category initial showcase](attention_showcase.jpg)
- Separate 0/1/4/16-shot figures: [leather](compare_leather_cut_011.png), [grid](compare_grid_broken_007.png), [screw](compare_screw_scratch_head_015.png), [transistor](compare_transistor_cut_lead_003.png)
- OpenCLIP layer diagnosis figures: [leather](openclip_attn_diagnosis_leather_cut_011.png), [screw](openclip_attn_diagnosis_screw_scratch_head_015.png)
- All 15 individual 6-panel figures (git-ignored): `results/mvtec-study-13611/panels_attention/`
- [Runner script](../../jobs/mvtec_study.py) (Part 3) and [revised visuals script](../../jobs/mvtec_visuals_and_sam_tune.py) (Part A)
- [Chronological index](../../EXPERIMENTS.md)
