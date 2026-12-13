"""EXP-011: Defect-type clustering, classification, and 2D embedding maps (PCA + t-SNE) on MVTec AD.

1. Extracts two DINOv2 (672 px) defect-level representations per defective image across all 14
   multi-defect MVTec AD categories (toothbrush has only 1 defect class):
   - anomaly_guided: weighted pool of top-1% highest AnomalyDINO-scoring patches (zero GT mask needed!)
   - mask_pooled: mean of patch embeddings inside the GT mask (upper-bound reference)
2. Compares 4 unsupervised clustering algorithms (K-Means, HDBSCAN, GMM/EM, Hierarchical/Agglomerative)
   on Adjusted Rand Index (ARI), Normalized Mutual Information (NMI), Purity, and runtime (ms).
3. Evaluates defect-type classification (1-shot, 4-shot, and 5-fold stratified CV) using
   Cross-Entropy loss, Macro-F1, and Accuracy (cosine nearest-centroid + L2 LogisticRegression).
4. Builds intuitive 2D PCA vs t-SNE embedding maps:
   - Patch-level map on `screw`: normal part clusters (Background, Head, Shaft, Threads, Tip) vs
     all 5 defect types, with a held-out test screw's normal & defect patches overlaid as stars!
   - Image-level defect-type cluster maps (PCA vs t-SNE) on `screw`, `cable`, and `tile`.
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
import torch
from PIL import Image
from sklearn.cluster import AgglomerativeClustering, HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    f1_score,
    log_loss,
    normalized_mutual_info_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mvtec_study import (
    DINOV2_MASKING_DEFAULT,
    MVTEC_CATEGORIES,
    augment_rotations,
    compute_dino_pca_mask,
    dino_features_and_attn,
    dino_transform,
    list_mvtec_test,
    list_mvtec_train,
    load_mask_bool,
    prepare_dino_tensor,
    save_json,
)

MULTI_DEFECT_CATS = tuple(c for c in MVTEC_CATEGORIES if c != "toothbrush")


def cluster_purity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    total = len(y_true)
    correct = 0
    for cid in np.unique(y_pred):
        idx = (y_pred == cid)
        vals, counts = np.unique(y_true[idx], return_counts=True)
        correct += int(counts.max())
    return float(correct / max(total, 1))


def evaluate_clusterers(X: np.ndarray, y: np.ndarray):
    """Run K-Means, HDBSCAN, GMM (EM), and Hierarchical clustering; return ARI, NMI, Purity, ms."""
    k = len(np.unique(y))
    # L2-normalize embeddings; PCA to <= 32 dims for stable GMM & HDBSCAN on small N
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    n_pca = min(24, Xn.shape[0] - 1, Xn.shape[1])
    Xp = PCA(n_components=n_pca, random_state=0).fit_transform(Xn)

    methods = {}

    # 1. K-Means
    t0 = time.monotonic()
    pred_km = KMeans(n_clusters=k, n_init=20, random_state=0).fit_predict(Xn)
    dt_km = (time.monotonic() - t0) * 1000.0
    methods["kmeans"] = (pred_km, dt_km)

    # 2. HDBSCAN (density-based, auto-discovers number of clusters!)
    t0 = time.monotonic()
    pred_hdb = HDBSCAN(min_cluster_size=max(3, min(5, len(y) // (k * 3))), metric="cosine").fit_predict(Xn)
    dt_hdb = (time.monotonic() - t0) * 1000.0
    methods["hdbscan"] = (pred_hdb, dt_hdb)

    # 3. GMM / EM (Expectation-Maximization)
    t0 = time.monotonic()
    pred_gmm = GaussianMixture(n_components=k, covariance_type="diag", n_init=5, random_state=0).fit_predict(Xp)
    dt_gmm = (time.monotonic() - t0) * 1000.0
    methods["gmm_em"] = (pred_gmm, dt_gmm)

    # 4. Hierarchical (Agglomerative, cosine + average linkage)
    t0 = time.monotonic()
    pred_hc = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average").fit_predict(Xn)
    dt_hc = (time.monotonic() - t0) * 1000.0
    methods["hierarchical"] = (pred_hc, dt_hc)

    out = {}
    for name, (pred, ms) in methods.items():
        n_found = int(len(set(pred) - {-1}))
        noise_frac = float((pred == -1).mean())
        out[name] = {
            "ari": float(adjusted_rand_score(y, pred)),
            "nmi": float(normalized_mutual_info_score(y, pred)),
            "purity": cluster_purity(y, pred),
            "n_clusters_found": n_found,
            "noise_fraction": noise_frac,
            "runtime_ms": float(ms),
        }
    return out


def evaluate_classifiers(X: np.ndarray, y: np.ndarray):
    """Evaluate 1-shot, 4-shot, and 5-fold CV defect classification (Macro-F1, Accuracy, Cross-Entropy)."""
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    classes = np.unique(y)
    n_classes = len(classes)
    res = {}

    # 1-shot and 4-shot nearest-centroid cosine classifier (temperature-scaled softmax -> cross-entropy)
    for k_shot in (1, 4):
        accs, f1s, ces, lats = [], [], [], []
        for seed in (0, 1, 2):
            rng = np.random.default_rng(seed)
            tr_idx, te_idx = [], []
            for c in classes:
                c_idx = np.where(y == c)[0]
                perm = rng.permutation(c_idx)
                take = min(k_shot, max(1, len(c_idx) - 1))
                tr_idx.extend(perm[:take].tolist())
                te_idx.extend(perm[take:].tolist())
            X_tr, y_tr = Xn[tr_idx], y[tr_idx]
            X_te, y_te = Xn[te_idx], y[te_idx]

            t0 = time.monotonic()
            centroids = np.stack([X_tr[y_tr == c].mean(axis=0) for c in classes])
            centroids = centroids / np.maximum(np.linalg.norm(centroids, axis=1, keepdims=True), 1e-8)
            logits = (X_te @ centroids.T) / 0.10
            logits = logits - logits.max(axis=1, keepdims=True)
            probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
            preds = classes[probs.argmax(axis=1)]
            lats.append(((time.monotonic() - t0) * 1000.0) / max(len(X_te), 1))
            accs.append(float(accuracy_score(y_te, preds)))
            f1s.append(float(f1_score(y_te, preds, average="macro", zero_division=0)))
            ces.append(float(log_loss(y_te, probs, labels=classes)))
        res[f"cosine_{k_shot}shot"] = {
            "accuracy": float(np.mean(accs)), "macro_f1": float(np.mean(f1s)),
            "cross_entropy": float(np.mean(ces)), "ms_per_image": float(np.mean(lats)),
        }

    # 5-fold stratified CV with L2 Logistic Regression (produces calibrated probabilities -> Cross-Entropy!)
    min_count = int(min(np.bincount(y)))
    n_splits = min(5, max(2, min_count))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    oof_probs = np.zeros((len(y), n_classes), dtype=np.float64)
    oof_preds = np.zeros(len(y), dtype=int)
    t0 = time.monotonic()
    for tr, te in skf.split(Xn, y):
        clf = LogisticRegression(C=5.0, max_iter=500, random_state=0)
        clf.fit(Xn[tr], y[tr])
        oof_probs[te] = clf.predict_proba(Xn[te])
        oof_preds[te] = clf.predict(Xn[te])
    ms_per_img = ((time.monotonic() - t0) * 1000.0) / len(y)
    res["logreg_cv"] = {
        "n_folds": n_splits,
        "accuracy": float(accuracy_score(y, oof_preds)),
        "macro_f1": float(f1_score(y, oof_preds, average="macro", zero_division=0)),
        "cross_entropy": float(log_loss(y, oof_probs, labels=classes)),
        "ms_per_image": float(ms_per_img),
    }
    return res


def label_screw_normal_parts(rgb_pil: Image.Image, fg_mask_grid: np.ndarray):
    """Assign each patch on a normal screw to Background / Head / Shaft / Threads / Tip via PCA axis."""
    gh, gw = fg_mask_grid.shape
    labels = np.full((gh, gw), "Normal: Background", dtype=object)
    ys, xs = np.where(fg_mask_grid)
    if len(ys) < 10:
        return labels.reshape(-1)
    coords = np.stack([xs, ys], axis=1).astype(np.float32)
    centered = coords - coords.mean(axis=0)
    # Principal axis along the screw length
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    axis = vt[0]
    proj = centered @ axis
    # Orient so the wider end (screw head!) is at proj_norm = 0 and pointy tip is at proj_norm = 1
    p_lo, p_hi = np.percentile(proj, [5, 95])
    p_norm = np.clip((proj - p_lo) / max(p_hi - p_lo, 1e-6), 0.0, 1.0)
    perp = centered @ vt[1]
    width_low = float(np.std(perp[p_norm < 0.25])) if (p_norm < 0.25).any() else 0.0
    width_high = float(np.std(perp[p_norm > 0.75])) if (p_norm > 0.75).any() else 0.0
    if width_high > width_low:
        p_norm = 1.0 - p_norm

    for y_i, x_i, pn in zip(ys, xs, p_norm):
        if pn < 0.24:
            labels[y_i, x_i] = "Normal: Screw Head"
        elif pn < 0.50:
            labels[y_i, x_i] = "Normal: Shaft / Neck"
        elif pn < 0.84:
            labels[y_i, x_i] = "Normal: Threads"
        else:
            labels[y_i, x_i] = "Normal: Tip"
    return labels.reshape(-1)


def plot_2d_image_clusters(X: np.ndarray, y: np.ndarray, names: list[str], cat: str,
                           stats_str: str, out_path: Path):
    """Side-by-side PCA (Fabian's idea) and t-SNE 2D defect-type cluster map."""
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    pca = PCA(n_components=2, random_state=0)
    Z_pca = pca.fit_transform(Xn)
    var = pca.explained_variance_ratio_ * 100.0
    perp = max(5, min(20, (len(Xn) - 1) // 4))
    Z_tsne = TSNE(n_components=2, perplexity=perp, init="pca", learning_rate="auto", random_state=0).fit_transform(Xn)

    palette = plt.cm.tab10(np.linspace(0, 1, max(10, len(names))))
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4))
    for ax, Z, title, xl, yl in [
        (axes[0], Z_pca, f"PCA 2D ({var[0]+var[1]:.1f}% variance explained)", f"PC1 ({var[0]:.1f}%)", f"PC2 ({var[1]:.1f}%)"),
        (axes[1], Z_tsne, f"t-SNE 2D (perplexity={perp})", "t-SNE dim 1", "t-SNE dim 2"),
    ]:
        for ci, cname in enumerate(names):
            idx = (y == ci)
            ax.scatter(Z[idx, 0], Z[idx, 1], s=42, alpha=0.85, color=palette[ci], edgecolor="white", lw=0.5, label=f"{cname} (n={idx.sum()})")
        ax.set_title(title, fontweight="bold", fontsize=10.5)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.grid(True, ls=":", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(4, len(names)), frameon=False, fontsize=8.8, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle(f"EXP-011 Defect-Type Embeddings (DINOv2 anomaly-guided, zero GT mask): {cat}\n{stats_str}",
                 fontsize=11.5, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0.09, 1, 0.91])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


@torch.inference_mode()
def build_screw_patch_2d_map(dino, tfm, dataset: Path, device: torch.device, out_path: Path):
    """Fabian's signature 2D map: Normal screw parts (Background/Head/Shaft/Threads/Tip) vs 5 defect clusters
    + a held-out test screw's normal & defect patches overlaid as stars!"""
    print("  Building screw patch-level 2D PCA vs t-SNE map (normal parts vs 5 defect types)...", flush=True)
    cat = "screw"
    train_photos = list_mvtec_train(dataset, cat)[:8]
    test_samples = list_mvtec_test(dataset, cat)

    # Pick one held-out showcase test screw: scratch_head/015.png
    test_showcase = next(s for s in test_samples if s[1] == "scratch_head" and s[0].stem == "015")

    embs, labels = [], []
    rng = np.random.default_rng(0)

    # 1. Sample normal part patches from 8 normal training screws
    for p in train_photos:
        pil = Image.open(p).convert("RGB")
        t, g = prepare_dino_tensor(pil, tfm)
        f, _ = dino_features_and_attn(dino, t, device, need_attn=False)
        fg = compute_dino_pca_mask(f, g, True).reshape(g)
        part_lbls = label_screw_normal_parts(pil, fg)
        for part in ("Normal: Background", "Normal: Screw Head", "Normal: Shaft / Neck", "Normal: Threads", "Normal: Tip"):
            idx = np.where(part_lbls == part)[0]
            if len(idx) > 0:
                take = rng.choice(idx, size=min(18, len(idx)), replace=False)
                embs.append(f[take])
                labels.extend([part] * len(take))

    # 2. Sample defect patches from each of the 5 screw defect types (excluding test_showcase!)
    def_types = sorted({d for _, d, _ in test_samples if d != "good"})
    for d in def_types:
        d_samples = [s for s in test_samples if s[1] == d and s[0] != test_showcase[0]][:12]
        d_feats = []
        for p, _, mp in d_samples:
            pil = Image.open(p).convert("RGB")
            t, g = prepare_dino_tensor(pil, tfm)
            f, _ = dino_features_and_attn(dino, t, device, need_attn=False)
            gt = (np.asarray(Image.open(mp).convert("L")) > 0).astype(np.float32)
            gt_g = cv2.resize(gt, (g[1], g[0]), interpolation=cv2.INTER_AREA).reshape(-1)
            keep = gt_g > 0.15
            if not keep.any():
                keep[int(np.argmax(gt_g))] = True
            d_feats.append(f[keep])
        d_all = np.concatenate(d_feats, axis=0)
        take = rng.choice(len(d_all), size=min(80, len(d_all)), replace=False)
        embs.append(d_all[take])
        labels.extend([f"Defect: {d}"] * len(take))

    # 3. Extract held-out test screw (scratch_head/015.png): normal patches + defect patches!
    pil_ts = Image.open(test_showcase[0]).convert("RGB")
    t_ts, g_ts = prepare_dino_tensor(pil_ts, tfm)
    f_ts, _ = dino_features_and_attn(dino, t_ts, device, need_attn=False)
    fg_ts = compute_dino_pca_mask(f_ts, g_ts, True)
    gt_ts = (np.asarray(Image.open(test_showcase[2]).convert("L")) > 0).astype(np.float32)
    gt_ts_g = cv2.resize(gt_ts, (g_ts[1], g_ts[0]), interpolation=cv2.INTER_AREA).reshape(-1)
    ts_def_idx = np.where(gt_ts_g > 0.25)[0]
    if len(ts_def_idx) == 0:
        ts_def_idx = np.array([int(np.argmax(gt_ts_g))])
    ts_norm_idx = np.where(fg_ts & (gt_ts_g == 0))[0]
    ts_norm_pick = rng.choice(ts_norm_idx, size=min(12, len(ts_norm_idx)), replace=False)
    ts_def_pick = ts_def_idx[:min(6, len(ts_def_idx))]

    X_base = np.concatenate(embs, axis=0)
    X_all = np.concatenate([X_base, f_ts[ts_norm_pick], f_ts[ts_def_pick]], axis=0)
    X_all = X_all / np.maximum(np.linalg.norm(X_all, axis=1, keepdims=True), 1e-8)

    pca = PCA(n_components=2, random_state=0)
    Z_pca = pca.fit_transform(X_all)
    var = pca.explained_variance_ratio_ * 100.0
    Z_tsne = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=0).fit_transform(X_all)

    n_base = len(X_base)
    n_tn = len(ts_norm_pick)
    labels_arr = np.array(labels)

    normal_styles = {
        "Normal: Background": ("#b0b0b0", "o", 18, 0.45),
        "Normal: Screw Head": ("#1f77b4", "o", 24, 0.55),
        "Normal: Shaft / Neck": ("#17becf", "o", 24, 0.55),
        "Normal: Threads": ("#2ca02c", "o", 24, 0.55),
        "Normal: Tip": ("#7f9e38", "o", 24, 0.55),
    }
    defect_styles = {
        "Defect: manipulated_front": ("#d62728", "^", 36, 0.85),
        "Defect: scratch_head": ("#ff7f0e", "^", 36, 0.85),
        "Defect: scratch_neck": ("#9467bd", "^", 36, 0.85),
        "Defect: thread_side": ("#e377c2", "^", 36, 0.85),
        "Defect: thread_top": ("#8c564b", "^", 36, 0.85),
    }

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.8))
    for ax, Z, title, xl, yl in [
        (axes[0], Z_pca, f"PCA 2D ({var[0]+var[1]:.1f}% variance explained)", f"PC1 ({var[0]:.1f}%)", f"PC2 ({var[1]:.1f}%)"),
        (axes[1], Z_tsne, "t-SNE 2D (nonlinear neighborhood structure)", "t-SNE dim 1", "t-SNE dim 2"),
    ]:
        Zb = Z[:n_base]
        for grp, (col, mk, sz, alp) in list(normal_styles.items()) + list(defect_styles.items()):
            idx = (labels_arr == grp)
            ax.scatter(Zb[idx, 0], Zb[idx, 1], c=col, marker=mk, s=sz, alpha=alp, edgecolors="none", label=grp)
        # Overlay held-out test screw patches as bold stars!
        Z_tn = Z[n_base:n_base + n_tn]
        Z_td = Z[n_base + n_tn:]
        ax.scatter(Z_tn[:, 0], Z_tn[:, 1], c="#00e676", marker="*", s=180, edgecolor="black", lw=0.8, zorder=6,
                   label="Test screw (scratch_head/015): NORMAL patches")
        ax.scatter(Z_td[:, 0], Z_td[:, 1], c="#ff1744", marker="*", s=240, edgecolor="black", lw=1.0, zorder=7,
                   label="Test screw (scratch_head/015): DEFECT patches")
        ax.set_title(title, fontweight="bold", fontsize=11)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.grid(True, ls=":", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="lower center", ncol=4, frameon=False, fontsize=8.8, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("EXP-011 Screw Patch Embedding Map (DINOv2 672 px): Normal Part Clusters vs 5 Defect Clusters + Held-Out Test Screw",
                 fontsize=12, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0.13, 1, 0.94])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    t0 = time.monotonic()

    print("=== EXP-011: Defect Clustering, Classification & 2D PCA/t-SNE Maps ===", flush=True)
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval().to(device)
    tfm = dino_transform(672)

    # Signature patch-level 2D map on screw (normal part clusters vs defect clusters + test screw)
    build_screw_patch_2d_map(dino, tfm, args.dataset, device, args.output / "screw_patch_2d_pca_tsne.png")

    results = {"categories": {}, "macro": {}}

    for cat in MULTI_DEFECT_CATS:
        use_mask = DINOV2_MASKING_DEFAULT[cat]
        # Build lightweight 4-shot normal bank to locate anomaly patches WITHOUT GT masks!
        train_refs = list_mvtec_train(args.dataset, cat)[:4]
        bank_parts = []
        for rp in train_refs:
            rgb = np.asarray(Image.open(rp).convert("RGB"))
            for aug in augment_rotations(rgb):
                rt, rg = prepare_dino_tensor(Image.fromarray(aug), tfm)
                rf, _ = dino_features_and_attn(dino, rt, device, need_attn=False)
                rm = compute_dino_pca_mask(rf, rg, use_mask)
                bank_parts.append(rf[rm])
        bank = F.normalize(torch.tensor(np.concatenate(bank_parts, axis=0), device=device, dtype=torch.float32), dim=1)

        defective = [s for s in list_mvtec_test(args.dataset, cat) if s[1] != "good"]
        defect_names = sorted({d for _, d, _ in defective})
        name_to_id = {n: i for i, n in enumerate(defect_names)}

        X_anom, X_mask, y_list = [], [], []
        for photo, defect, mask_path in defective:
            pil = Image.open(photo).convert("RGB")
            t, g = prepare_dino_tensor(pil, tfm)
            f, _ = dino_features_and_attn(dino, t, device, need_attn=False)
            m = compute_dino_pca_mask(f, g, use_mask)
            qf = F.normalize(torch.tensor(f[m], device=device, dtype=torch.float32), dim=1)
            max_sim = torch.full((qf.shape[0],), -1e9, device=device)
            for s0 in range(0, bank.shape[0], 8192):
                max_sim = torch.maximum(max_sim, (qf @ bank[s0:s0 + 8192].T).max(dim=1).values)
            dists = np.zeros(m.shape[0], dtype=np.float32)
            dists[m] = (1.0 - max_sim).cpu().numpy()

            # 1. Anomaly-guided pooling (top 1% patches, weighted by anomaly score, ZERO GT mask!)
            k_top = max(4, int(len(dists) * 0.01))
            top_idx = np.argsort(dists)[-k_top:]
            w = np.maximum(dists[top_idx], 1e-6)
            X_anom.append((f[top_idx] * w[:, None]).sum(axis=0) / w.sum())

            # 2. Oracle mask-pooled embedding (upper bound)
            gt = (np.asarray(Image.open(mask_path).convert("L")) > 0).astype(np.float32)
            gt_g = cv2.resize(gt, (g[1], g[0]), interpolation=cv2.INTER_AREA).reshape(-1)
            keep = gt_g > 0.10
            if not keep.any():
                keep[int(np.argmax(gt_g))] = True
            X_mask.append(f[keep].mean(axis=0))
            y_list.append(name_to_id[defect])

        del bank
        if device.type == "cuda":
            torch.cuda.empty_cache()

        X_anom = np.stack(X_anom).astype(np.float32)
        X_mask = np.stack(X_mask).astype(np.float32)
        y = np.array(y_list, dtype=int)

        cat_res = {
            "n_images": len(y),
            "n_defect_types": len(defect_names),
            "defect_types": defect_names,
            "anomaly_guided": {
                "clustering": evaluate_clusterers(X_anom, y),
                "classification": evaluate_classifiers(X_anom, y),
            },
            "mask_pooled": {
                "clustering": evaluate_clusterers(X_mask, y),
                "classification": evaluate_classifiers(X_mask, y),
            },
        }
        results["categories"][cat] = cat_res

        ag_cl = cat_res["anomaly_guided"]["clustering"]
        ag_cf = cat_res["anomaly_guided"]["classification"]
        print(f"  [{cat:11s}] ({len(defect_names)} types, n={len(y):3d}) | "
              f"ARI: KM={ag_cl['kmeans']['ari']:.2f} HDB={ag_cl['hdbscan']['ari']:.2f} "
              f"GMM={ag_cl['gmm_em']['ari']:.2f} HC={ag_cl['hierarchical']['ari']:.2f} | "
              f"Clf F1: 1sh={ag_cf['cosine_1shot']['macro_f1']*100:4.1f}% "
              f"4sh={ag_cf['cosine_4shot']['macro_f1']*100:4.1f}% "
              f"CV={ag_cf['logreg_cv']['macro_f1']*100:4.1f}% (CE={ag_cf['logreg_cv']['cross_entropy']:.2f})", flush=True)

        if cat in ("screw", "cable", "tile"):
            stats_s = (
                f"K-Means ARI={ag_cl['kmeans']['ari']:.2f}, NMI={ag_cl['kmeans']['nmi']:.2f} | "
                f"4-shot F1={ag_cf['cosine_4shot']['macro_f1']*100:.1f}% | "
                f"5-fold LogReg F1={ag_cf['logreg_cv']['macro_f1']*100:.1f}%, Cross-Entropy={ag_cf['logreg_cv']['cross_entropy']:.2f}"
            )
            plot_2d_image_clusters(X_anom, y, defect_names, cat, stats_s,
                                   args.output / f"defect_2d_pca_tsne_{cat}.png")

    # Macro summaries across all 14 multi-defect categories
    for rep in ("anomaly_guided", "mask_pooled"):
        results["macro"][rep] = {
            "clustering": {
                alg: {
                    mk: float(mean(results["categories"][c][rep]["clustering"][alg][mk] for c in MULTI_DEFECT_CATS))
                    for mk in ("ari", "nmi", "purity", "runtime_ms", "noise_fraction")
                }
                for alg in ("kmeans", "hdbscan", "gmm_em", "hierarchical")
            },
            "classification": {
                clf: {
                    mk: float(mean(results["categories"][c][rep]["classification"][clf][mk] for c in MULTI_DEFECT_CATS))
                    for mk in ("accuracy", "macro_f1", "cross_entropy", "ms_per_image")
                }
                for clf in ("cosine_1shot", "cosine_4shot", "logreg_cv")
            },
        }
    results["total_seconds"] = time.monotonic() - t0
    save_json(args.output / "exp011_clustering_and_2d.json", results)
    print(f"EXP-011 FINISHED in {results['total_seconds']:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
