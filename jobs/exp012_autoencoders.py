"""EXP-012: Autoencoder embeddings benchmark on MVTec AD (15 categories).

Compares three autoencoder paradigms against frozen DINOv2 (ViT-S/14, 448 px):
  1. Pretrained Masked Autoencoder (MAE ViT-B/16, timm vit_base_patch16_224.mae)
     - 1-shot, 4-shot, 16-shot patch k-NN at 224 px (native) and 448 px (interpolated pos-emb)
     - 14-category defect clustering & classification + 2D PCA/t-SNE maps
  2. Feature Bottleneck Autoencoder (Feature-AE: 384 -> 128 -> 64 -> 128 -> 384)
     - Trained per category on normal DINOv2 patch embeddings (16-shot and full train/good, 100 epochs)
     - Evaluated via (a) zero-memory-bank reconstruction error and (b) 64-D bottleneck k-NN
     - 14-category defect clustering & classification on 64-D bottleneck embeddings
  3. Convolutional Autoencoder (Conv-AE: 256x256 -> 16x16x64 -> 256x256)
     - Trained from scratch per category on normal RGB photos (16-shot and full train/good, 100 epochs)
     - Evaluated via (a) pixel reconstruction error (L1 + SSIM) and (b) 64-D spatial bottleneck k-NN
     - 14-category defect clustering & classification on 64-D bottleneck embeddings
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from statistics import mean

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ad2_eval_stream import summarize_curves
from exp010_dual_memory import fast_curves_from_maps, min_cos_dist_gpu, precompute_gt_info
from exp011_clustering_and_2d import MULTI_DEFECT_CATS, evaluate_classifiers, evaluate_clusterers
from mvtec_study import (
    DINOV2_MASKING_DEFAULT,
    MVTEC_CATEGORIES,
    augment_rotations,
    compute_dino_pca_mask,
    dino_features_and_attn,
    dino_transform,
    dists2map,
    list_mvtec_test,
    list_mvtec_train,
    load_mask_bool,
    mean_top1p,
    prepare_dino_tensor,
    save_json,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SHOWCASE_EXAMPLES = (
    ("screw", "scratch_neck/007.png"),
    ("tile", "crack/016.png"),
    ("leather", "cut/008.png"),
    ("hazelnut", "crack/014.png"),
)


def norm01(arr: np.ndarray) -> np.ndarray:
    lo, hi = float(arr.min()), float(arr.max())
    return (arr - lo) / max(hi - lo, 1e-8)


def ssim_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Differentiable 1 - SSIM loss over RGB tensors in [0, 1] (window 11x11 box approx)."""
    mu_x = F.avg_pool2d(x, 11, stride=1, padding=5)
    mu_y = F.avg_pool2d(y, 11, stride=1, padding=5)
    sig_x = F.avg_pool2d(x * x, 11, stride=1, padding=5) - mu_x * mu_x
    sig_y = F.avg_pool2d(y * y, 11, stride=1, padding=5) - mu_y * mu_y
    sig_xy = F.avg_pool2d(x * y, 11, stride=1, padding=5) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    num = (2 * mu_x * mu_y + c1) * (2 * sig_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x + sig_y + c2)
    return (1.0 - (num / den.clamp(min=1e-6)).clamp(-1.0, 1.0)).mean()


def ssim_map_np(img_a: np.ndarray, img_b: np.ndarray) -> np.ndarray:
    """Per-pixel (1 - SSIM) + L1 error map for two [H, W, 3] float32 images in [0, 1]."""
    l1 = np.abs(img_a - img_b).mean(axis=2)
    t_a = torch.from_numpy(img_a.transpose(2, 0, 1))[None]
    t_b = torch.from_numpy(img_b.transpose(2, 0, 1))[None]
    mu_x = F.avg_pool2d(t_a, 11, stride=1, padding=5)
    mu_y = F.avg_pool2d(t_b, 11, stride=1, padding=5)
    sig_x = F.avg_pool2d(t_a * t_a, 11, stride=1, padding=5) - mu_x * mu_x
    sig_y = F.avg_pool2d(t_b * t_b, 11, stride=1, padding=5) - mu_y * mu_y
    sig_xy = F.avg_pool2d(t_a * t_b, 11, stride=1, padding=5) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim = ((2 * mu_x * mu_y + c1) * (2 * sig_xy + c2)) / (
        (mu_x * mu_x + mu_y * mu_y + c1) * (sig_x + sig_y + c2) + 1e-6
    )
    err = 0.5 * l1 + 0.5 * (1.0 - ssim.clamp(-1.0, 1.0)).mean(dim=1)[0].numpy()
    return gaussian_filter(err.astype(np.float32), sigma=4.0)


def anomaly_guided_pool(feats: np.ndarray, scores: np.ndarray, top_frac: float = 0.02) -> np.ndarray:
    """Weighted average of top anomaly-scoring patch embeddings (zero ground-truth mask)."""
    n_top = max(4, int(round(len(scores) * top_frac)))
    idx = np.argsort(scores)[-n_top:]
    w = np.maximum(scores[idx] - float(np.median(scores)), 1e-6)
    w = w / w.sum()
    emb = (feats[idx] * w[:, None]).sum(axis=0)
    return (emb / max(float(np.linalg.norm(emb)), 1e-8)).astype(np.float32)


def eval_maps_and_scores(amaps, img_scores, y_true, gt_info) -> dict:
    m = summarize_curves(fast_curves_from_maps(amaps, gt_info), len(y_true))
    m["image_auroc"] = float(roc_auc_score(y_true, img_scores))
    return m


# ---------------------------------------------------------------------------
# Architecture 1: Pretrained Masked Autoencoder (MAE ViT-B/16)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def extract_mae_patches(model, pil: Image.Image, tfm, device: torch.device):
    x = tfm(pil).unsqueeze(0).to(device)
    tokens = model.forward_features(x)  # [1, prefix + N_patches, 768]
    patches = tokens[0, getattr(model, "num_prefix_tokens", 1):]
    patches = F.normalize(patches, dim=1)
    side = int(round(patches.shape[0] ** 0.5))
    return patches.cpu().numpy().astype(np.float32), (side, side)


@torch.inference_mode()
def run_pretrained_mae(dataset: Path, device: torch.device, showcase_maps: dict):
    print("=== EXP-012 Part 1: Pretrained Masked Autoencoder (MAE ViT-B/16, 224 px & 448 px) ===", flush=True)
    out = {"resolutions": {}, "clustering_448": {}, "embeddings_448_2d": {}}

    for res in (224, 448):
        model = timm.create_model(
            "vit_base_patch16_224.mae", pretrained=True, num_classes=0, dynamic_img_size=True
        ).eval().to(device)
        tfm = transforms.Compose([
            transforms.Resize((res, res), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        per_shot = {str(k): {"categories": {}, "macro": {}} for k in (1, 4, 16)}
        latencies = []

        for cat in MVTEC_CATEGORIES:
            train_photos = list_mvtec_train(dataset, cat)[:16]
            all_test = list_mvtec_test(dataset, cat)

            # Extract 16 normal train photos (x8 rotations) once
            train_feats = []
            for p in train_photos:
                rgb = np.asarray(Image.open(p).convert("RGB"))
                aug_f = []
                for aug in augment_rotations(rgb):
                    f, _ = extract_mae_patches(model, Image.fromarray(aug), tfm, device)
                    aug_f.append(f)
                train_feats.append(np.concatenate(aug_f, axis=0))

            # Extract test patches once
            test_items = []
            for photo, defect, mask_path in all_test:
                pil = Image.open(photo).convert("RGB")
                size_wh = pil.size
                t0 = time.monotonic()
                f, g = extract_mae_patches(model, pil, tfm, device)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                latencies.append((time.monotonic() - t0) * 1000.0)
                gt = load_mask_bool(mask_path, size_wh)
                test_items.append({
                    "rel": f"{defect}/{photo.name}", "defect": defect, "is_good": (defect == "good"),
                    "f": f, "qf": torch.tensor(f, device=device, dtype=torch.float32),
                    "grid": g, "size_wh": size_wh, "gt_info": precompute_gt_info(gt),
                })

            y_true = [0 if it["is_good"] else 1 for it in test_items]
            gt_info = [it["gt_info"] for it in test_items]

            for k in (1, 4, 16):
                bank = torch.tensor(np.concatenate(train_feats[:k], axis=0), device=device, dtype=torch.float32)
                amaps, img_scores = [], []
                def_embs, def_labels = [], []
                for it in test_items:
                    d = min_cos_dist_gpu(it["qf"], bank)
                    img_scores.append(mean_top1p(d))
                    amap = dists2map(d.reshape(it["grid"]), it["size_wh"], sigma=4.0)
                    amaps.append(amap)
                    if res == 448 and k == 16:
                        if (cat, it["rel"]) in SHOWCASE_EXAMPLES:
                            showcase_maps[(cat, it["rel"], "mae_448_16sh")] = amap.copy()
                        if not it["is_good"]:
                            def_embs.append(anomaly_guided_pool(it["f"], d, top_frac=0.02))
                            def_labels.append(it["defect"])
                per_shot[str(k)]["categories"][cat] = eval_maps_and_scores(amaps, img_scores, y_true, gt_info)
                del bank

                if res == 448 and k == 16 and cat in MULTI_DEFECT_CATS:
                    names = sorted(set(def_labels))
                    y_def = np.array([names.index(lbl) for lbl in def_labels], dtype=int)
                    X_def = np.stack(def_embs, axis=0)
                    out["clustering_448"][cat] = {
                        "clustering": evaluate_clusterers(X_def, y_def),
                        "classification": evaluate_classifiers(X_def, y_def),
                    }
                    if cat in ("tile", "screw"):
                        out["embeddings_448_2d"][cat] = {"X": X_def, "y": y_def, "names": names}

            del test_items, train_feats
            if device.type == "cuda":
                torch.cuda.empty_cache()

        for k in (1, 4, 16):
            ks = str(k)
            per_shot[ks]["macro"] = {
                mk: float(mean(per_shot[ks]["categories"][c][mk] for c in MVTEC_CATEGORIES))
                for mk in ("image_auroc", "seg_AUROC", "seg_AUPRO@0.3", "seg_AUPRO@0.05", "seg_F1")
            }
            m = per_shot[ks]["macro"]
            print(f"  [MAE ViT-B/16 {res}px {k:2d}-shot] AUROC={m['image_auroc']*100:5.2f}% | "
                  f"PRO30={m['seg_AUPRO@0.3']*100:5.2f}% | PRO5={m['seg_AUPRO@0.05']*100:5.2f}% | "
                  f"F1={m['seg_F1']*100:5.2f}%", flush=True)
        out["resolutions"][str(res)] = {"shots": per_shot, "median_feature_ms": float(np.median(latencies))}
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return out


# ---------------------------------------------------------------------------
# Architecture 2: Feature Bottleneck Autoencoder on DINOv2 Embeddings
# ---------------------------------------------------------------------------
class FeatureBottleneckAE(nn.Module):
    """MLP Bottleneck Autoencoder (384 -> 128 -> 64 -> 128 -> 384) for DINOv2 patch embeddings."""
    def __init__(self, in_dim: int = 384, bottleneck: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, bottleneck),
        )
        self.decoder = nn.Sequential(
            nn.LayerNorm(bottleneck),
            nn.GELU(),
            nn.Linear(bottleneck, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, in_dim),
        )

    def forward(self, x: torch.Tensor):
        z = self.encoder(x)
        x_hat = F.normalize(self.decoder(z), dim=-1)
        return x_hat, F.normalize(z, dim=-1)


def train_feature_ae(X_norm: np.ndarray, device: torch.device, epochs: int = 100, batch_size: int = 2048):
    torch.manual_seed(0)
    ae = FeatureBottleneckAE(in_dim=X_norm.shape[1], bottleneck=64).to(device)
    opt = torch.optim.AdamW(ae.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    data = F.normalize(torch.tensor(X_norm, device=device, dtype=torch.float32), dim=1)
    n = data.shape[0]
    t0 = time.monotonic()
    ae.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            xb = data[perm[i:i + batch_size]]
            xh, _ = ae(xb)
            loss = (1.0 - (xb * xh).sum(dim=-1)).mean() + 0.5 * F.mse_loss(xh, xb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    ae.eval()
    return ae, time.monotonic() - t0


def run_feature_ae(dataset: Path, device: torch.device, showcase_maps: dict):
    print("=== EXP-012 Part 2: Feature Bottleneck Autoencoder on DINOv2 448 px (16-shot & Full train/good) ===", flush=True)
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval().to(device)
    tfm = dino_transform(448)

    variants = ("dinov2_16shot_ref", "feat_ae_16shot_recon", "feat_ae_16shot_latent_knn",
                "feat_ae_full_recon", "feat_ae_full_latent_knn")
    out = {
        "variants": {v: {"categories": {}, "macro": {}, "train_seconds": [], "infer_ms": []} for v in variants},
        "clustering_full_64d": {},
        "clustering_dinov2_384d": {},
        "embeddings_2d": {"dinov2": {}, "feat_ae_64d": {}},
    }

    for cat in MVTEC_CATEGORIES:
        use_mask = DINOV2_MASKING_DEFAULT[cat]
        train_photos = list_mvtec_train(dataset, cat)
        all_test = list_mvtec_test(dataset, cat)

        # 16-shot DINOv2 normal patches (x8 rotations)
        parts_16 = []
        with torch.inference_mode():
            for p in train_photos[:16]:
                rgb = np.asarray(Image.open(p).convert("RGB"))
                for aug in augment_rotations(rgb):
                    t, g = prepare_dino_tensor(Image.fromarray(aug), tfm)
                    f, _ = dino_features_and_attn(dino, t, device, need_attn=False)
                    m = compute_dino_pca_mask(f, g, use_mask)
                    parts_16.append(f[m])
        X_16 = np.concatenate(parts_16, axis=0).astype(np.float32)

        # Full train/good DINOv2 normal patches (1x orientation for all normal train images, cap 200k patches)
        parts_full = []
        with torch.inference_mode():
            for p in train_photos:
                pil = Image.open(p).convert("RGB")
                t, g = prepare_dino_tensor(pil, tfm)
                f, _ = dino_features_and_attn(dino, t, device, need_attn=False)
                m = compute_dino_pca_mask(f, g, use_mask)
                parts_full.append(f[m])
        X_full = np.concatenate(parts_full, axis=0).astype(np.float32)
        if len(X_full) > 200_000:
            rng = np.random.default_rng(0)
            X_full = X_full[rng.choice(len(X_full), 200_000, replace=False)]

        # Extract test DINOv2 features once
        test_items = []
        with torch.inference_mode():
            for photo, defect, mask_path in all_test:
                pil = Image.open(photo).convert("RGB")
                size_wh = pil.size
                t, g = prepare_dino_tensor(pil, tfm)
                f, _ = dino_features_and_attn(dino, t, device, need_attn=False)
                m = compute_dino_pca_mask(f, g, use_mask)
                qf = F.normalize(torch.tensor(f[m], device=device, dtype=torch.float32), dim=1)
                gt = load_mask_bool(mask_path, size_wh)
                test_items.append({
                    "rel": f"{defect}/{photo.name}", "defect": defect, "is_good": (defect == "good"),
                    "f_fg": f[m], "qf": qf, "mask": m, "grid": g, "size_wh": size_wh,
                    "gt_info": precompute_gt_info(gt),
                })
        y_true = [0 if it["is_good"] else 1 for it in test_items]
        gt_info = [it["gt_info"] for it in test_items]

        # Baseline reference: frozen DINOv2 16-shot 448 px k-NN
        with torch.inference_mode():
            bank_dino = F.normalize(torch.tensor(X_16, device=device, dtype=torch.float32), dim=1)
            amaps, scores, d_embs, d_lbls = [], [], [], []
            for it in test_items:
                t0 = time.monotonic()
                d_fg = min_cos_dist_gpu(it["qf"], bank_dino)
                out["variants"]["dinov2_16shot_ref"]["infer_ms"].append((time.monotonic() - t0) * 1000.0)
                d = np.zeros(it["mask"].shape[0], dtype=np.float32)
                d[it["mask"]] = d_fg
                scores.append(mean_top1p(d))
                amap = dists2map(d.reshape(it["grid"]), it["size_wh"], sigma=4.0)
                amaps.append(amap)
                if (cat, it["rel"]) in SHOWCASE_EXAMPLES:
                    showcase_maps[(cat, it["rel"], "dinov2_448_16sh")] = amap.copy()
                if not it["is_good"]:
                    d_embs.append(anomaly_guided_pool(it["f_fg"], d_fg, top_frac=0.02))
                    d_lbls.append(it["defect"])
            out["variants"]["dinov2_16shot_ref"]["categories"][cat] = eval_maps_and_scores(amaps, scores, y_true, gt_info)
            if cat in MULTI_DEFECT_CATS:
                names = sorted(set(d_lbls))
                y_def = np.array([names.index(l) for l in d_lbls], dtype=int)
                X_def = np.stack(d_embs, axis=0)
                out["clustering_dinov2_384d"][cat] = {
                    "clustering": evaluate_clusterers(X_def, y_def),
                    "classification": evaluate_classifiers(X_def, y_def),
                }
                if cat in ("tile", "screw"):
                    out["embeddings_2d"]["dinov2"][cat] = {"X": X_def, "y": y_def, "names": names}
            del bank_dino

        # Train Feature-AE in both 16-shot and full train/good regimes
        for regime, X_tr, recon_key, knn_key in (
            ("16shot", X_16, "feat_ae_16shot_recon", "feat_ae_16shot_latent_knn"),
            ("full", X_full, "feat_ae_full_recon", "feat_ae_full_latent_knn"),
        ):
            ae, tr_s = train_feature_ae(X_tr, device, epochs=100)
            out["variants"][recon_key]["train_seconds"].append(tr_s)
            out["variants"][knn_key]["train_seconds"].append(tr_s)

            with torch.inference_mode():
                # Build 64-D bottleneck latent bank from X_16 (or subsample of X_tr up to 60k for fast k-NN)
                X_bank_src = X_16 if regime == "16shot" else X_tr[:min(len(X_tr), 60_000)]
                z_parts = []
                for s0 in range(0, len(X_bank_src), 8192):
                    xb = F.normalize(torch.tensor(X_bank_src[s0:s0 + 8192], device=device, dtype=torch.float32), dim=1)
                    _, zb = ae(xb)
                    z_parts.append(zb)
                z_bank = torch.cat(z_parts, dim=0)

                r_maps, r_scores = [], []
                k_maps, k_scores = [], []
                z_embs, z_lbls = [], []
                for it in test_items:
                    t0 = time.monotonic()
                    xh, zq = ae(it["qf"])
                    err_fg = (1.0 - (it["qf"] * xh).sum(dim=-1)).cpu().numpy().astype(np.float32)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    out["variants"][recon_key]["infer_ms"].append((time.monotonic() - t0) * 1000.0)

                    t1 = time.monotonic()
                    dk_fg = min_cos_dist_gpu(zq, z_bank)
                    out["variants"][knn_key]["infer_ms"].append((time.monotonic() - t1) * 1000.0)

                    dr = np.zeros(it["mask"].shape[0], dtype=np.float32); dr[it["mask"]] = err_fg
                    dk = np.zeros(it["mask"].shape[0], dtype=np.float32); dk[it["mask"]] = dk_fg
                    r_scores.append(mean_top1p(dr)); k_scores.append(mean_top1p(dk))
                    rmap = dists2map(dr.reshape(it["grid"]), it["size_wh"], sigma=4.0)
                    kmap = dists2map(dk.reshape(it["grid"]), it["size_wh"], sigma=4.0)
                    r_maps.append(rmap); k_maps.append(kmap)
                    if regime == "full" and (cat, it["rel"]) in SHOWCASE_EXAMPLES:
                        showcase_maps[(cat, it["rel"], "feat_ae_full_recon")] = rmap.copy()
                    if regime == "full" and not it["is_good"]:
                        z_embs.append(anomaly_guided_pool(zq.cpu().numpy(), err_fg, top_frac=0.02))
                        z_lbls.append(it["defect"])

                out["variants"][recon_key]["categories"][cat] = eval_maps_and_scores(r_maps, r_scores, y_true, gt_info)
                out["variants"][knn_key]["categories"][cat] = eval_maps_and_scores(k_maps, k_scores, y_true, gt_info)
                if regime == "full" and cat in MULTI_DEFECT_CATS:
                    names = sorted(set(z_lbls))
                    y_def = np.array([names.index(l) for l in z_lbls], dtype=int)
                    X_def = np.stack(z_embs, axis=0)
                    out["clustering_full_64d"][cat] = {
                        "clustering": evaluate_clusterers(X_def, y_def),
                        "classification": evaluate_classifiers(X_def, y_def),
                    }
                    if cat in ("tile", "screw"):
                        out["embeddings_2d"]["feat_ae_64d"][cat] = {"X": X_def, "y": y_def, "names": names}
                del z_bank, ae

        m_ref = out["variants"]["dinov2_16shot_ref"]["categories"][cat]
        m_r = out["variants"]["feat_ae_full_recon"]["categories"][cat]
        m_k = out["variants"]["feat_ae_full_latent_knn"]["categories"][cat]
        print(f"  [Feat-AE {cat:11s}] DINOv2={m_ref['image_auroc']*100:5.1f}/{m_ref['seg_AUPRO@0.3']*100:5.1f} | "
              f"Full Recon={m_r['image_auroc']*100:5.1f}/{m_r['seg_AUPRO@0.3']*100:5.1f} | "
              f"Full 64D-kNN={m_k['image_auroc']*100:5.1f}/{m_k['seg_AUPRO@0.3']*100:5.1f}", flush=True)
        del test_items, X_16, X_full
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for v in variants:
        out["variants"][v]["macro"] = {
            mk: float(mean(out["variants"][v]["categories"][c][mk] for c in MVTEC_CATEGORIES))
            for mk in ("image_auroc", "seg_AUROC", "seg_AUPRO@0.3", "seg_AUPRO@0.05", "seg_F1")
        }
        out["variants"][v]["mean_train_seconds"] = float(mean(out["variants"][v]["train_seconds"])) if out["variants"][v]["train_seconds"] else 0.0
        out["variants"][v]["median_infer_ms"] = float(np.median(out["variants"][v]["infer_ms"]))
        out["variants"][v].pop("train_seconds")
        out["variants"][v].pop("infer_ms")
        m = out["variants"][v]["macro"]
        print(f"  ==> {v:26s}: AUROC={m['image_auroc']*100:5.2f}% | PRO30={m['seg_AUPRO@0.3']*100:5.2f}% | "
              f"PRO5={m['seg_AUPRO@0.05']*100:5.2f}% | F1={m['seg_F1']*100:5.2f}% | "
              f"train={out['variants'][v]['mean_train_seconds']:.1f}s/cat | score={out['variants'][v]['median_infer_ms']:.2f}ms", flush=True)

    del dino
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# Architecture 3: Convolutional Autoencoder trained from scratch on RGB photos
# ---------------------------------------------------------------------------
class ConvAutoencoder(nn.Module):
    """4-stage Convolutional Autoencoder: 256x256x3 -> 16x16x64 spatial bottleneck -> 256x256x3."""
    def __init__(self, latent_ch: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, stride=2, padding=1), nn.BatchNorm2d(32), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, 4, stride=2, padding=1), nn.BatchNorm2d(64), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, stride=2, padding=1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, latent_ch, 4, stride=2, padding=1), nn.BatchNorm2d(latent_ch), nn.LeakyReLU(0.2, inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(latent_ch, 128, 4, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1), nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat, z


def load_rgb_256(paths) -> torch.Tensor:
    arrs = []
    for p in paths:
        im = Image.open(p).convert("RGB").resize((256, 256), Image.BILINEAR)
        arrs.append(np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0)
    return torch.from_numpy(np.stack(arrs, axis=0))


def train_conv_ae(imgs_cpu: torch.Tensor, device: torch.device, epochs: int = 100, batch_size: int = 32):
    torch.manual_seed(0)
    model = ConvAutoencoder(latent_ch=64).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    data = imgs_cpu.to(device)
    n = data.shape[0]
    t0 = time.monotonic()
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            xb = data[perm[i:i + batch_size]]
            # Light random 90-degree flips/rotations on GPU for 16-shot regularization
            if torch.rand(1).item() < 0.5:
                xb = torch.flip(xb, dims=[3])
            xh, _ = model(xb)
            loss = 0.5 * F.l1_loss(xh, xb) + 0.5 * ssim_loss(xh, xb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    return model, time.monotonic() - t0


def run_conv_ae(dataset: Path, device: torch.device, showcase_maps: dict, showcase_recons: dict):
    print("=== EXP-012 Part 3: Convolutional Autoencoder from Scratch (256x256, 16-shot & Full train/good) ===", flush=True)
    variants = ("conv_ae_16shot_recon", "conv_ae_16shot_latent_knn",
                "conv_ae_full_recon", "conv_ae_full_latent_knn")
    out = {
        "variants": {v: {"categories": {}, "macro": {}, "train_seconds": [], "infer_ms": []} for v in variants},
        "clustering_full_64d": {},
        "embeddings_2d": {},
    }

    for cat in MVTEC_CATEGORIES:
        train_photos = list_mvtec_train(dataset, cat)
        all_test = list_mvtec_test(dataset, cat)

        imgs_full = load_rgb_256(train_photos)
        imgs_16 = imgs_full[:16]

        # Preload test images at 256x256 + original size/gt_info
        test_items = []
        for photo, defect, mask_path in all_test:
            pil = Image.open(photo).convert("RGB")
            size_wh = pil.size
            x256 = np.asarray(pil.resize((256, 256), Image.BILINEAR), dtype=np.float32) / 255.0
            gt = load_mask_bool(mask_path, size_wh)
            test_items.append({
                "rel": f"{defect}/{photo.name}", "defect": defect, "is_good": (defect == "good"),
                "x256": x256, "xt": torch.from_numpy(x256.transpose(2, 0, 1))[None].to(device),
                "size_wh": size_wh, "gt_info": precompute_gt_info(gt),
            })
        y_true = [0 if it["is_good"] else 1 for it in test_items]
        gt_info = [it["gt_info"] for it in test_items]

        for regime, tr_imgs, recon_key, knn_key in (
            ("16shot", imgs_16, "conv_ae_16shot_recon", "conv_ae_16shot_latent_knn"),
            ("full", imgs_full, "conv_ae_full_recon", "conv_ae_full_latent_knn"),
        ):
            model, tr_s = train_conv_ae(tr_imgs, device, epochs=100, batch_size=min(32, len(tr_imgs)))
            out["variants"][recon_key]["train_seconds"].append(tr_s)
            out["variants"][knn_key]["train_seconds"].append(tr_s)

            with torch.inference_mode():
                # Build spatial bottleneck k-NN bank from training images (16x16=256 patches/image)
                z_parts = []
                for s0 in range(0, len(tr_imgs), 32):
                    _, zb = model(tr_imgs[s0:s0 + 32].to(device))  # [B, 64, 16, 16]
                    zb = F.normalize(zb.permute(0, 2, 3, 1).reshape(-1, 64), dim=1)
                    z_parts.append(zb)
                z_bank = torch.cat(z_parts, dim=0)

                r_maps, r_scores = [], []
                k_maps, k_scores = [], []
                z_embs, z_lbls = [], []
                for it in test_items:
                    t0 = time.monotonic()
                    xh, zq = model(it["xt"])
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    dt_ms = (time.monotonic() - t0) * 1000.0
                    out["variants"][recon_key]["infer_ms"].append(dt_ms)

                    xh_np = xh[0].cpu().numpy().transpose(1, 2, 0)
                    err256 = ssim_map_np(it["x256"], xh_np)
                    rmap = cv2.resize(err256, it["size_wh"], interpolation=cv2.INTER_LINEAR)
                    r_scores.append(mean_top1p(err256.reshape(-1)))
                    r_maps.append(rmap)

                    t1 = time.monotonic()
                    zf = F.normalize(zq[0].permute(1, 2, 0).reshape(-1, 64), dim=1)
                    dk = min_cos_dist_gpu(zf, z_bank)
                    out["variants"][knn_key]["infer_ms"].append(dt_ms + (time.monotonic() - t1) * 1000.0)
                    k_scores.append(mean_top1p(dk))
                    kmap = dists2map(dk.reshape(16, 16), it["size_wh"], sigma=4.0)
                    k_maps.append(kmap)

                    if regime == "full" and (cat, it["rel"]) in SHOWCASE_EXAMPLES:
                        showcase_maps[(cat, it["rel"], "conv_ae_full_recon")] = rmap.copy()
                        showcase_maps[(cat, it["rel"], "conv_ae_full_latent_knn")] = kmap.copy()
                        showcase_recons[(cat, it["rel"])] = (
                            (it["x256"] * 255).clip(0, 255).astype(np.uint8),
                            (xh_np * 255).clip(0, 255).astype(np.uint8),
                            err256,
                        )
                    if regime == "full" and not it["is_good"]:
                        z_embs.append(anomaly_guided_pool(zf.cpu().numpy(), dk, top_frac=0.04))
                        z_lbls.append(it["defect"])

                out["variants"][recon_key]["categories"][cat] = eval_maps_and_scores(r_maps, r_scores, y_true, gt_info)
                out["variants"][knn_key]["categories"][cat] = eval_maps_and_scores(k_maps, k_scores, y_true, gt_info)
                if regime == "full" and cat in MULTI_DEFECT_CATS:
                    names = sorted(set(z_lbls))
                    y_def = np.array([names.index(l) for l in z_lbls], dtype=int)
                    X_def = np.stack(z_embs, axis=0)
                    out["clustering_full_64d"][cat] = {
                        "clustering": evaluate_clusterers(X_def, y_def),
                        "classification": evaluate_classifiers(X_def, y_def),
                    }
                    if cat in ("tile", "screw"):
                        out["embeddings_2d"][cat] = {"X": X_def, "y": y_def, "names": names}
                del z_bank, model

        m16 = out["variants"]["conv_ae_16shot_recon"]["categories"][cat]
        mf_r = out["variants"]["conv_ae_full_recon"]["categories"][cat]
        mf_k = out["variants"]["conv_ae_full_latent_knn"]["categories"][cat]
        print(f"  [Conv-AE {cat:11s}] 16sh-Recon={m16['image_auroc']*100:5.1f}/{m16['seg_AUPRO@0.3']*100:5.1f} | "
              f"Full-Recon={mf_r['image_auroc']*100:5.1f}/{mf_r['seg_AUPRO@0.3']*100:5.1f} | "
              f"Full-Latent-kNN={mf_k['image_auroc']*100:5.1f}/{mf_k['seg_AUPRO@0.3']*100:5.1f}", flush=True)
        del test_items, imgs_full, imgs_16
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for v in variants:
        out["variants"][v]["macro"] = {
            mk: float(mean(out["variants"][v]["categories"][c][mk] for c in MVTEC_CATEGORIES))
            for mk in ("image_auroc", "seg_AUROC", "seg_AUPRO@0.3", "seg_AUPRO@0.05", "seg_F1")
        }
        out["variants"][v]["mean_train_seconds"] = float(mean(out["variants"][v]["train_seconds"]))
        out["variants"][v]["median_infer_ms"] = float(np.median(out["variants"][v]["infer_ms"]))
        out["variants"][v].pop("train_seconds")
        out["variants"][v].pop("infer_ms")
        m = out["variants"][v]["macro"]
        print(f"  ==> {v:26s}: AUROC={m['image_auroc']*100:5.2f}% | PRO30={m['seg_AUPRO@0.3']*100:5.2f}% | "
              f"PRO5={m['seg_AUPRO@0.05']*100:5.2f}% | F1={m['seg_F1']*100:5.2f}% | "
              f"train={out['variants'][v]['mean_train_seconds']:.1f}s/cat | infer={out['variants'][v]['median_infer_ms']:.2f}ms", flush=True)

    return out


# ---------------------------------------------------------------------------
# Macro Clustering Aggregator & Visual Panels (Raw Photo First + Unified inferno)
# ---------------------------------------------------------------------------
def aggregate_clustering_macro(per_cat: dict) -> dict:
    cats = sorted(per_cat.keys())
    return {
        "clustering": {
            alg: {
                mk: float(mean(per_cat[c]["clustering"][alg][mk] for c in cats))
                for mk in ("ari", "nmi", "purity", "runtime_ms")
            }
            for alg in ("kmeans", "gmm_em", "hierarchical", "hdbscan")
        },
        "classification": {
            clf: {
                mk: float(mean(per_cat[c]["classification"][clf][mk] for c in cats))
                for mk in ("accuracy", "macro_f1", "cross_entropy", "ms_per_image")
            }
            for clf in ("cosine_1shot", "cosine_4shot", "logreg_cv")
        },
    }


def render_localization_comparison(dataset: Path, showcase_maps: dict, out_path: Path):
    """4 categories x 6 columns (Raw Photo FIRST, unified inferno colormap + shared colorbar)."""
    n_rows = len(SHOWCASE_EXAMPLES)
    fig, axes = plt.subplots(n_rows, 6, figsize=(19.8, 3.35 * n_rows))
    col_titles = [
        "1. Raw photo\n(NO overlay)",
        "2. Ground-truth mask\n(white = defect)",
        "3. Frozen DINOv2\n(16-shot 448 px k-NN)",
        "4. Pretrained MAE\n(16-shot 448 px k-NN)",
        "5. Feature-AE on DINOv2\n(full train, recon error)",
        "6. Conv-AE from scratch\n(full train, recon error)",
    ]
    im_hm = None
    for r, (cat, rel) in enumerate(SHOWCASE_EXAMPLES):
        defect, fname = rel.split("/")
        photo = dataset / cat / "test" / defect / fname
        mask_p = dataset / cat / "ground_truth" / defect / f"{Path(fname).stem}_mask.png"
        rgb = np.asarray(Image.open(photo).convert("RGB"))
        gt = load_mask_bool(mask_p, (rgb.shape[1], rgb.shape[0]))

        axes[r, 0].imshow(rgb)
        axes[r, 0].set_ylabel(f"{cat}\n{defect}/{Path(fname).stem}", fontsize=9.5, fontweight="bold")
        axes[r, 1].imshow(gt, cmap="gray")

        for c_idx, key in enumerate(("dinov2_448_16sh", "mae_448_16sh", "feat_ae_full_recon", "conv_ae_full_recon"), start=2):
            amap = showcase_maps.get((cat, rel, key))
            if amap is not None:
                im_hm = axes[r, c_idx].imshow(norm01(amap), cmap="inferno", vmin=0.0, vmax=1.0)
            else:
                axes[r, c_idx].text(0.5, 0.5, "N/A", ha="center", va="center")
        for c in range(6):
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(col_titles[c], fontsize=9.5, fontweight="bold")

    fig.subplots_adjust(left=0.05, right=0.935, top=0.89, bottom=0.03, wspace=0.05, hspace=0.10)
    if im_hm is not None:
        cax = fig.add_axes([0.946, 0.12, 0.012, 0.72])
        cb = fig.colorbar(im_hm, cax=cax)
        cb.set_ticks([0.0, 0.5, 1.0])
        cb.set_label("Normalized anomaly score (inferno)", fontsize=9)
    fig.suptitle("EXP-012 Visual Localization Comparison: Frozen DINOv2 vs Pretrained MAE vs Feature-AE vs Conv-AE",
                 fontsize=12.5, fontweight="bold", y=0.965)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def render_conv_ae_reconstructions(showcase_recons: dict, out_path: Path):
    """Raw photo -> Conv-AE reconstruction -> pixel error heatmap (inferno) for 4 categories."""
    rows = [(cat, rel) for cat, rel in SHOWCASE_EXAMPLES if (cat, rel) in showcase_recons]
    fig, axes = plt.subplots(len(rows), 3, figsize=(10.8, 3.25 * len(rows)))
    im_hm = None
    for r, (cat, rel) in enumerate(rows):
        raw_img, recon_img, err256 = showcase_recons[(cat, rel)]
        axes[r, 0].imshow(raw_img)
        axes[r, 0].set_ylabel(f"{cat}\n{rel[:-4]}", fontsize=9.2, fontweight="bold")
        axes[r, 1].imshow(recon_img)
        im_hm = axes[r, 2].imshow(norm01(err256), cmap="inferno", vmin=0.0, vmax=1.0)
        for c in range(3):
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
        if r == 0:
            axes[r, 0].set_title("1. Raw photo (256 px, NO overlay)", fontsize=9.5, fontweight="bold")
            axes[r, 1].set_title("2. Conv-AE reconstruction (full train)", fontsize=9.5, fontweight="bold")
            axes[r, 2].set_title("3. Reconstruction error (L1 + SSIM)", fontsize=9.5, fontweight="bold")
    fig.subplots_adjust(left=0.10, right=0.89, top=0.89, bottom=0.03, wspace=0.06, hspace=0.10)
    if im_hm is not None:
        cax = fig.add_axes([0.91, 0.12, 0.018, 0.72])
        cb = fig.colorbar(im_hm, cax=cax)
        cb.set_ticks([0.0, 0.5, 1.0])
        cb.set_label("Normalized error", fontsize=9)
    fig.suptitle("EXP-012 What a From-Scratch Conv-AE Actually Reconstructs (Why It Blurs Textures)",
                 fontsize=11.5, fontweight="bold", y=0.965)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def render_2d_embedding_comparison(cat: str, models_2d: list[tuple[str, dict, dict]], out_path: Path):
    """4-panel t-SNE comparison of defect-type separability across DINOv2, MAE, Feature-AE 64-D, Conv-AE 64-D."""
    fig, axes = plt.subplots(1, 4, figsize=(18.5, 4.9))
    names = models_2d[0][1]["names"]
    palette = plt.cm.tab10(np.linspace(0, 1, max(10, len(names))))
    for ax, (title, emb_dict, stats) in zip(axes, models_2d):
        X, y = emb_dict["X"], emb_dict["y"]
        Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
        perp = max(5, min(20, (len(Xn) - 1) // 4))
        Z = TSNE(n_components=2, perplexity=perp, init="pca", learning_rate="auto", random_state=0).fit_transform(Xn)
        for ci, cname in enumerate(names):
            idx = (y == ci)
            ax.scatter(Z[idx, 0], Z[idx, 1], s=36, alpha=0.85, color=palette[ci], edgecolor="white", lw=0.4,
                       label=f"{cname} (n={idx.sum()})")
        ari = stats["clustering"]["kmeans"]["ari"]
        f1 = stats["classification"]["logreg_cv"]["macro_f1"] * 100
        ax.set_title(f"{title}\nK-Means ARI={ari:.2f} | LogReg F1={f1:.1f}%", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("t-SNE dim 1", fontsize=8.5); ax.set_ylabel("t-SNE dim 2", fontsize=8.5)
        ax.grid(True, ls=":", alpha=0.35)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(5, len(names)), frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle(f"EXP-012 2D Embedding Space Comparison (t-SNE, Zero GT Mask): {cat}",
                 fontsize=12.5, fontweight="bold", y=0.97)
    fig.tight_layout(rect=[0, 0.09, 1, 0.91])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    t0 = time.monotonic()

    showcase_maps, showcase_recons = {}, {}

    mae_res = run_pretrained_mae(args.dataset, device, showcase_maps)
    mae_2d = mae_res.pop("embeddings_448_2d")
    mae_res["clustering_macro_448"] = aggregate_clustering_macro(mae_res["clustering_448"])
    save_json(args.output / "exp012_partial_mae.json", mae_res)

    feat_res = run_feature_ae(args.dataset, device, showcase_maps)
    feat_2d = feat_res.pop("embeddings_2d")
    feat_res["clustering_macro_full_64d"] = aggregate_clustering_macro(feat_res["clustering_full_64d"])
    feat_res["clustering_macro_dinov2_384d"] = aggregate_clustering_macro(feat_res["clustering_dinov2_384d"])
    save_json(args.output / "exp012_partial_feat_ae.json", feat_res)

    conv_res = run_conv_ae(args.dataset, device, showcase_maps, showcase_recons)
    conv_2d = conv_res.pop("embeddings_2d")
    conv_res["clustering_macro_full_64d"] = aggregate_clustering_macro(conv_res["clustering_full_64d"])

    # Generate visual comparisons
    render_localization_comparison(args.dataset, showcase_maps, args.output / "ae_localization_comparison.png")
    render_conv_ae_reconstructions(showcase_recons, args.output / "ae_reconstructions_showcase.png")
    for cat in ("tile", "screw"):
        render_2d_embedding_comparison(
            cat,
            [
                ("Frozen DINOv2 (384-D)", feat_2d["dinov2"][cat], feat_res["clustering_dinov2_384d"][cat]),
                ("Pretrained MAE (768-D)", mae_2d[cat], mae_res["clustering_448"][cat]),
                ("Feature-AE Bottleneck (64-D)", feat_2d["feat_ae_64d"][cat], feat_res["clustering_full_64d"][cat]),
                ("Conv-AE Bottleneck (64-D)", conv_2d[cat], conv_res["clustering_full_64d"][cat]),
            ],
            args.output / f"ae_2d_embedding_comparison_{cat}.png",
        )

    final = {
        "mae": mae_res,
        "feature_ae": feat_res,
        "conv_ae": conv_res,
        "total_seconds": time.monotonic() - t0,
    }
    save_json(args.output / "exp012_autoencoders.json", final)
    print(f"EXP-012 FINISHED in {final['total_seconds']:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
