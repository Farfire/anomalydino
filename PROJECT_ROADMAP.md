# Questions and ways to answer them

## 1. What data do we have, and which datasets should we compare?

Audit MVTec AD before modeling. It has 10 object categories and 5 texture categories. Start with screws and inventory each category and split.

- Count normal training images, normal and defective test images, and images per defect type.
- Check which images have labels and pixel masks, and flag missing files or inconsistent annotations.
- Record original image dimensions, color channels, and lighting conditions. MVTec AD images range from 700×700 to 1024×1024; screw images are 1024×1024.
- Compare MVTec AD with MVTec AD 2 for lighting shifts and VisA for a different set of objects and scenes. Check access, image counts, defect types, masks, and whether each dataset fits the planned experiments.

Sources: [MVTec AD](https://www.mvtec.com/fileadmin/Redaktion/mvtec.com/company/research/datasets/mvtec_ad.pdf), [MVTec AD 2](https://www.mvtec.com/research-teaching/datasets/mvtec-ad-2), [VisA paper](https://arxiv.org/abs/2207.14315).

## 2. Can we reproduce AnomalyDINO’s published results and inspect its outputs?

Inspect the [official AnomalyDINO GitHub repository](https://github.com/dammsi/AnomalyDINO), then run its published code and evaluation protocol. Start with the one-shot screw pilot, then reproduce the full MVTec AD benchmark with DINOv2.

- Screw target at one shot: **93.2% image AUROC** and **93.4% PRO**.
- Full MVTec AD target at one shot and 672 resolution: **96.6% image AUROC** and **92.7% PRO**, averaged across categories.
- **AUROC** means *Area Under the Receiver Operating Characteristic curve*. It measures how well anomaly scores rank defective images above normal ones across thresholds; it is not the percentage of images classified correctly.
- Run the method on real test images. Save each image’s anomaly score, predicted anomaly map, ground-truth mask, and overlay so we can inspect normal and defective examples, not just a metric table.
- Record the code version, preprocessing, resolution, and mean and standard deviation across three runs. Treat the published values as reproduction targets, not pass/fail guarantees.

Sources: [AnomalyDINO paper](https://openaccess.thecvf.com/content/WACV2025/papers/Damm_AnomalyDINO_Boosting_Patch-Based_Few-Shot_Anomaly_Detection_with_DINOv2_WACV_2025_paper.pdf), [supplementary results](https://openaccess.thecvf.com/content/WACV2025/supplemental/Damm_AnomalyDINO_Boosting_Patch-Based_WACV_2025_supplemental.pdf), [official reproduction instructions](https://github.com/dammsi/AnomalyDINO/blob/main/README.md).

### Image resolution and preprocessing

MVTec AD images have different original sizes. The AnomalyDINO `resolution` parameter sets the smaller edge to 448 by default; the paper also evaluates 672. The image is resized and cropped to dimensions compatible with the model’s patch grid, so 672 does not mean every input is a 672×672 square.

For reproduction, use the official preprocessing and record it exactly. The default “agnostic” option can apply PCA-based masking and rotate reference images. Keep the original images unchanged and treat any alternate resizing or augmentation as a separate experiment.

**To do: test which image size and resizing works best.** 448 may be good enough; do not assume 672 wins.

- Compare a shorter side of 448 and 672 (and possibly other sizes) on the same images and reference counts.
- Measure image AUROC, PRO, and results on small defects (for example screw scratches), plus per-image latency and memory.
- For rectangular datasets (MVTec AD 2, VisA), check what the crop to a multiple of 14 pixels removes at the image borders.
- Keep the smallest size whose accuracy is close to the best one.

Source: [official repository](https://github.com/dammsi/AnomalyDINO), [paper’s input-resolution settings](https://openaccess.thecvf.com/content/WACV2025/papers/Damm_AnomalyDINO_Boosting_Patch-Based_Few-Shot_Anomaly_Detection_with_DINOv2_WACV_2025_paper.pdf).

## 3. Binary anomaly detection: how many references are needed, and can we use none?

Binary anomaly detection asks: **is this image normal or defective?** AnomalyDINO’s main method is few-shot: it compares image patches with patches from defect-free reference images. This produces an image-level anomaly score and a map of suspicious regions. It does not need labeled defective images for this task.

- Compare 1, 2, 4, 8, and 16 normal reference images. Measure detection and localization, missed defects, and false alarms.
- Test **zero-shot** as a separate setting. The paper’s batched zero-shot method uses other test images as an implicit reference and assumes most patches in the batch are normal. It reports **94.2% image AUROC** at the 672 setting, but needs a batch and does not handle one isolated query image without references.
- Test WinCLIP with prompts such as “a normal screw” and “a screw with a head scratch.” Compare text-only WinCLIP and WinCLIP+ with normal references.
- Compare DINOv2 with DINOv3 using the same images, reference counts, and documented preprocessing.
- Test lighting changes early. Use controlled lighting variants and MVTec AD 2 where suitable.

Sources: [AnomalyDINO paper](https://openaccess.thecvf.com/content/WACV2025/papers/Damm_AnomalyDINO_Boosting_Patch-Based_Few-Shot_Anomaly_Detection_with_DINOv2_WACV_2025_paper.pdf), [batched zero-shot results](https://openaccess.thecvf.com/content/WACV2025/supplemental/Damm_AnomalyDINO_Boosting_Patch-Based_WACV_2025_supplemental.pdf), [WinCLIP paper](https://openaccess.thecvf.com/content/CVPR2023/papers/Jeong_WinCLIP_Zero-Few-Shot_Anomaly_Classification_and_Segmentation_CVPR_2023_paper.pdf).

## 4. Inference benchmark: how long does each step take?

Measure inference on representative images from each object category, at 448 and 672 resolution and with the chosen reference counts.

- Time model loading, reference-bank construction, per-image detection, and anomaly-map generation separately.
- Report median and 95th-percentile latency, throughput, peak memory, image size, batch size, and hardware.
- Benchmark on the cluster’s **A100** and on the **MacBook**. Record the A100 model and the MacBook chip and memory.
- The paper reports about **60 ms per image at 448 on an A40**. Compare against that as a hardware-specific reference, not a guaranteed speed target.
- The official runner initializes the model on CUDA. Check what changes are needed for CPU or Apple MPS on the MacBook before timing it.

Sources: [AnomalyDINO timing discussion](https://openaccess.thecvf.com/content/WACV2025/papers/Damm_AnomalyDINO_Boosting_Patch-Based_Few-Shot_Anomaly_Detection_with_DINOv2_WACV_2025_paper.pdf), [official runner](https://github.com/dammsi/AnomalyDINO/blob/main/run_anomalydino.py), [A40 specs](https://www.nvidia.com/en-us/data-center/a40/), [A100 specs](https://www.nvidia.com/en-us/data-center/a100/).

## 5. Defect localization: where is the defect?

Compare AnomalyDINO’s anomaly map with the dataset’s ground-truth mask. Report PRO and pixel-level AUROC, and inspect image overlays.

Can **Segment Anything (SAM)** refine the predicted region into a more accurate mask? Prompt SAM from a high-scoring region and compare its output with the original anomaly map using IoU and PRO. Choose prompts on validation images and evaluate on held-out images.

## 6. Do DINO attention maps focus on defects?

Compare attention maps with defect masks, including examples where detection succeeds or fails. Attention maps show where the model attends; they are not anomaly maps and do not prove that a defect was detected.

## 7. Defect type classification: can we name the defect?

Classification asks: **which known defect type is this?** Train a lightweight classifier on DINO embeddings if labeled defect examples are available. Evaluate on held-out images with macro-F1 so rare defect types count.

## 8. Clustering: can we group similar defects without labels?

Compare E-means and K-means on defect crops or embeddings. Consider hierarchical clustering or DBSCAN if useful. After clustering, compare the groups with known defect labels using adjusted Rand index or normalized mutual information. Clustering groups examples; classification predicts a known defect type.

## 9. Offline deployment: can it run on a small device without cloud access?

First benchmark the official ViT-S model at 448 resolution on local hardware. Test with network access disabled after setup and weights are stored locally.

- Measure model size, parameter count, peak RAM/VRAM, reference-bank memory, and per-image latency.
- If the model does not meet the device’s speed or memory limits, distill it into a smaller student that learns to reproduce the teacher’s image scores and anomaly maps.
- Compare the student and original on AUROC, PRO, latency, and memory use on the A100 and MacBook.
- Record the target device and memory limit before claiming it fits.

## 10. How AnomalyDINO works: current pipeline and proposed SAM extensions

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
