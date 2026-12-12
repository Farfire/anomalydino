# EXP-003: WinCLIP prompt comparison on MVTec AD 2

**Date** 2026-12-12. **Status** completed. **Backend** Google Colab, NVIDIA L4.

## 1. Objective

Test whether defect-specific wording improves zero-shot detection and localization on the same can and walnut photos as generic wording. The pilot also saves heatmaps for individual defect descriptions.

## 2. Hypotheses

- **H1** Specific wording increases whole-image AUROC. Verdict: unsupported on these examples.
- **H2** Specific wording increases AU-PRO up to 5% false-positive rate. Verdict: unsupported on these examples.

## 3. Setup

- **Dataset** MVTec AD 2 `test_public`, regular light only. Can has 12 normal and 15 defective photos. Walnuts has 10 normal and 15 defective photos. Dataset masks were read only for evaluation. The 52 original PNGs and 30 masks were checked against archive SHA-256 `f8434c85434554cee5ae1038adba7c92e2c18539d4f9b3e7a33adee5c181400a`.
- **Model** OpenCLIP `ViT-B-16-plus-240` with `laion400m_e31` weights, frozen, no normal reference images. Pilot commit `0213afb`, evaluator upstream `dd35b0f`. OpenCLIP `2.32.0`, PyTorch `2.14.1+cu130`.
- **Inputs** Resize the entire image to 240 × 240 with bicubic resampling. Use overlapping 2 × 2 and 3 × 3 masked patch windows alongside the full-image embedding, with harmonic averaging. The final score grid is 15 × 15.
- **Prompts** The paired variants use the same normal descriptions, templates, photos and windows. Specific descriptions cover ink, scratches and printing color errors on cans, and cracks, exposed kernels and foreign nuts on walnuts. Exact prompts and templates are in [pilot code](../../jobs/ad2_winclip.py) and [metrics.json](metrics.json).
- **Metrics** Whole-image AUROC uses the whole-image prompt score. Peak-map AUROC uses the highest score on the aggregated map. Pixel AUROC and AU-PRO 5% use bilinearly upsampled maps and the original masks. Inference timing includes GPU scoring and the copy of the results to CPU.

[WinCLIP paper](https://arxiv.org/abs/2303.14814) · [MVTec AD 2 dataset](https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2)

## 4. Runs and hardware

The completed run used Google Colab on an NVIDIA L4 with 23,034 MiB of GPU memory reported by `nvidia-smi`. Colab reported 53 GB of system RAM. The experiment set four OpenMP threads. Model setup, inference, and metric evaluation took 31.7 s in all, including 3.6 s to set up the already cached model. This timing excludes setup cells and transfer time. DGX job `13600` was the queued fallback. It was cancelled after the Colab result was downloaded and recorded zero runtime.

## 5. Results

AUROC and AU-PRO are shown as percentages. The two prompt variants are evaluated from the same feature pass, so inference time is shared.

| Category | Prompts | Photos | Whole-image AUROC | Peak-map AUROC | Pixel AUROC | AU-PRO 5% | Median inference ms/photo |
|---|---|---:|---:|---:|---:|---:|---:|
| can | generic | 27 | 68.9 | 67.2 | 57.2 | 10.0 | 79 |
| can | specific | 27 | 48.9 | 67.8 | 60.3 | 5.9 | 79 |
| walnuts | generic | 25 | 52.0 | 55.3 | 59.0 | 5.0 | 79 |
| walnuts | specific | 25 | 39.3 | 36.7 | 43.0 | 1.8 | 79 |

Specific minus generic changes in whole-image AUROC and AU-PRO 5%, respectively, were **-20.0 and -4.1 points** for can and **-12.7 and -3.2 points** for walnuts.

![Measured scores for generic and specific prompts](prompt-comparison.png)

For context, 4-reference DINOv2 at 896 px scored 48.3% image AUROC and 6.5% AU-PRO 5% on can, and 84.2% and 68.7% on walnuts, averaged over three reference seeds. That baseline uses normal reference images and a different score aggregation rule. [EXP-002 §6.6](../2026-12-09_mvtec-ad2-shots-lighting/REPORT.md#66-resolution-dinov2-4-references-normal-light-3-seeds)

## 6. Observations

In the six previously selected defective photos, the two heatmaps use the same color range within each image. The table shows whether the top-scoring pixel is inside the dataset mask and how much of the unannotated area scores higher than the strongest defect pixel. These examples illustrate localization behavior and do not estimate the overall improvement.

| Photo | Generic peak in mask | Specific peak in mask | Outside area above generic defect peak | Outside area above specific defect peak |
|---|---|---|---:|---:|
| can-000 | no | no | 85.3% | 26.0% |
| can-002 | no | no | 79.5% | 77.3% |
| can-008 | no | no | 3.6% | 30.6% |
| walnuts-000 | no | no | 74.9% | 87.5% |
| walnuts-003 | no | no | 16.5% | 44.6% |
| walnuts-013 | no | no | 10.6% | 44.1% |

## 7. Conclusion

Specific prompts lowered whole-image AUROC and AU-PRO 5% in both categories. Peak-map AUROC on can rose by 0.6 points, while pixel AUROC rose by 3.1 points. These changes did not translate into better can localization in the low-false-positive range. The two categories have small test sets and we picked the wording after inspecting examples. Treat the results as exploratory.

## 8. Next steps

Inspect peaks and annotations for images where wording changed the ranking. Freeze the prompt sets before testing other lighting conditions or categories. If tiny can defects remain weak, compare overlapping crops that preserve more native detail against this 240 px full-image setup.

## 9. Files

- [Machine-readable metrics and prompt sets](metrics.json)
- [Local raw outputs and individual heatmaps](../../results/ad2-winclip-colab/output/) (git-ignored)
- [Driver](../../jobs/ad2_winclip.py) and [streaming evaluator](../../jobs/ad2_eval_stream.py)
- [Chronological index](../../EXPERIMENTS.md)
