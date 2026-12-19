"""EXP-017: Meta's e-means (Faiss >= 1.16, faiss.contrib.e_means) vs k-means on MVTec AD, for the brief's two uses.
Part A, defect clustering (EXP-011 embeddings: anomaly-guided DINOv2 pooling, 672 px, 4 normal refs, no GT masks):
  K = number of defect types (14 multi-defect categories) and K = 2 intact vs defective (all 15 categories).
  sklearn k-means (k-means++, n_init=20), faiss Lloyd k-means, e-means; 5 seeds each; ARI / NMI / purity / time.
Part B, memory-bank compression (448 px, 16 normal refs x 8 rotations, seeds 0-2): keep 10% or 1% of the bank with
  random sampling, faiss k-means centroids, e-means centroids, greedy coreset (PatchCore k-center); full bank = reference.
Usage: python exp017_emeans.py <mvtec_root> <out> [--parts A B]
"""
import argparse
import time
from pathlib import Path

import faiss
import numpy as np
import torch
from faiss.contrib.e_means import NumpyEmeans
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from torch.nn import functional as F

from fewshot_common import (categories, build_normal_bank, dino_transform, dists2map, encode, evaluate,
                            list_split, load_ckpt, macro, mean_top1p, min_cos_dist_gpu, save_json, use_mask)

SEEDS5 = (0, 1, 2, 3, 4)


def purity(y, p):
    return float(sum(np.bincount(y[p == c]).max() for c in np.unique(p)) / len(y))


def l2n(x):
    return (x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)).astype(np.float32)


def run_kmeans_faiss(X, k, seed, niter=25):
    km = faiss.Kmeans(X.shape[1], k, niter=niter, seed=seed, spherical=True, verbose=False)
    km.train(X)
    return km.centroids, km.index.search(X, 1)[1].ravel()


def run_emeans(X, k, seed, nepochs=3):
    em = NumpyEmeans(X.shape[1], k, nepochs=nepochs, seed=seed, spherical=True)
    c, lab = em.train(X)
    return np.asarray(c, np.float32), np.asarray(lab).ravel()


def cluster_all(X, y, k):
    out = {}
    for name in ("sklearn_kmeans", "faiss_kmeans", "emeans"):
        runs = []
        for s in SEEDS5:
            t = time.perf_counter()
            try:
                if name == "sklearn_kmeans":
                    p = KMeans(k, n_init=20, random_state=s).fit_predict(X)
                elif name == "faiss_kmeans":
                    p = run_kmeans_faiss(X, k, s)[1]
                else:
                    p = run_emeans(X, k, s)[1]
            except Exception as e:  # record, do not crash the whole run
                runs.append({"error": repr(e)[:300]})
                continue
            runs.append({"ari": adjusted_rand_score(y, p), "nmi": normalized_mutual_info_score(y, p),
                         "purity": purity(y, p), "ms": (time.perf_counter() - t) * 1e3})
        ok = [r for r in runs if "error" not in r]
        out[name] = {m: {"mean": float(np.mean([r[m] for r in ok])), "std": float(np.std([r[m] for r in ok]))}
                     for m in ("ari", "nmi", "purity", "ms")} if ok else {}
        out[name]["n_ok"] = len(ok)
        if len(ok) < len(runs):
            out[name]["errors"] = [r["error"] for r in runs if "error" in r][:1]
    return out


def part_a(root, dev, res, ck):
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval().to(dev)
    tfm = dino_transform(672)
    A = res.setdefault("A", {})
    for cat in categories("mvtec"):
        if cat in A:
            continue
        sp, masked = list_split(root, "mvtec", cat), use_mask("mvtec", cat)
        bank = build_normal_bank(dino, tfm, sp["train"][:4], masked, dev, rotate=True)
        X, types = [], []
        for p, lab, _ in sp["test"]:
            it = encode(dino, tfm, p, masked, dev, keep_gt=False)
            d = np.zeros(it["mask"].shape[0], np.float32)
            d[it["mask"]] = min_cos_dist_gpu(it["qf"], bank)
            top = np.argsort(d)[-max(4, int(len(d) * 0.01)):]  # EXP-011 anomaly-guided pooling (top 1%)
            w = np.maximum(d[top], 1e-6)
            X.append((it["feat"][top] * w[:, None]).sum(0) / w.sum())
            types.append(lab)
        X, types = l2n(np.array(X)), np.array(types)
        r = {"n_images": int(len(X))}
        r["k2_intact_vs_defective"] = cluster_all(X, (types != "good").astype(int), 2)
        bad = types != "good"
        names = sorted(set(types[bad]))
        if len(names) > 1:
            yb = np.array([names.index(t) for t in types[bad]])
            r["k_types"] = {"k": len(names), **cluster_all(X[bad], yb, len(names))}
        A[cat] = r
        print(f"A {cat}: K=2 ARI " + " ".join(f"{m}={r['k2_intact_vs_defective'][m].get('ari', {}).get('mean', float('nan')):.2f}"
                                             for m in ("sklearn_kmeans", "faiss_kmeans", "emeans")), flush=True)
        save_json(ck, res)
        del bank
        torch.cuda.empty_cache()


def greedy_coreset(bank, n, dev, seed, proj_dim=128):
    """PatchCore greedy k-center selection on a random projection (Roth et al., CVPR 2022)."""
    g = torch.Generator(device=dev).manual_seed(seed)
    P = torch.randn(bank.shape[1], proj_dim, device=dev, generator=g) / proj_dim ** 0.5
    Z = bank @ P
    idx = [int(torch.randint(len(Z), (1,), device=dev, generator=g))]
    mind = torch.cdist(Z, Z[idx[-1]][None]).squeeze(1)
    for _ in range(n - 1):
        i = int(torch.argmax(mind))
        idx.append(i)
        mind = torch.minimum(mind, torch.cdist(Z, Z[i][None]).squeeze(1))
    return bank[idx]


def part_b(root, dev, res, ck, ratios=(0.1, 0.01), seeds=(0, 1, 2)):
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval().to(dev)
    tfm = dino_transform(448)
    B = res.setdefault("B", {})
    for cat in categories("mvtec"):
        if cat in B:
            continue
        sp, masked = list_split(root, "mvtec", cat), use_mask("mvtec", cat)
        items = [encode(dino, tfm, p, masked, dev, mp) for p, _, mp in sp["test"]]
        labels = [int(l != "good") for _, l, _ in sp["test"]]
        r = {}
        for seed in seeds:
            full = build_normal_bank(dino, tfm, sp["train"][seed * 16:(seed + 1) * 16], masked, dev, rotate=True)
            Xc = full.cpu().numpy()
            banks = {"full": (full, 0.0)}
            for ratio in ratios:
                n = max(16, int(len(Xc) * ratio))
                rng = np.random.default_rng(seed)
                t = time.perf_counter(); b = full[torch.tensor(rng.choice(len(Xc), n, replace=False), device=dev)]
                banks[f"random@{ratio}"] = (b, time.perf_counter() - t)
                t = time.perf_counter(); c, _ = run_kmeans_faiss(Xc, n, seed, niter=20)
                banks[f"kmeans@{ratio}"] = (F.normalize(torch.tensor(c, device=dev), dim=1), time.perf_counter() - t)
                t = time.perf_counter()
                try:
                    c, _ = run_emeans(Xc, n, seed)
                    banks[f"emeans@{ratio}"] = (F.normalize(torch.tensor(c, device=dev), dim=1), time.perf_counter() - t)
                except Exception as e:
                    r.setdefault("errors", []).append(f"emeans@{ratio}: {e!r}"[:300])
                t = time.perf_counter(); b = greedy_coreset(full, n, dev, seed); (torch.cuda.synchronize() if dev.type == "cuda" else None)
                banks[f"coreset@{ratio}"] = (b, time.perf_counter() - t)
            for name, (bank, build_s) in banks.items():
                amaps, scores, ts = [], [], []
                for it in items:
                    (torch.cuda.synchronize() if dev.type == "cuda" else None); t = time.perf_counter()
                    d = np.zeros(it["mask"].shape[0], np.float32)
                    d[it["mask"]] = min_cos_dist_gpu(it["qf"], bank)
                    ts.append(time.perf_counter() - t)
                    scores.append(mean_top1p(d))
                    amaps.append(dists2map(d.reshape(it["grid"]), it["size_wh"]))
                m = evaluate(amaps, scores, labels, [it["gt_info"] for it in items])
                m.update(build_s=build_s, bank_size=int(bank.shape[0]), bank_mb=bank.shape[0] * 384 * 4 / 2 ** 20,
                         nn_ms_median=float(np.median(ts) * 1e3))
                r.setdefault(name, {})[str(seed)] = m
            del banks, full
            torch.cuda.empty_cache()
        B[cat] = r
        print(f"B {cat}: " + " ".join(f"{k}={np.mean([v[s]['image_auroc'] for s in v]) * 100:.1f}"
                                     for k, v in r.items() if k != "errors"), flush=True)
        save_json(ck, res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--parts", nargs="+", default=["A", "B"])
    a = ap.parse_args()
    print("faiss", faiss.__version__, flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    ck = a.out / "exp017_emeans.json"
    res = load_ckpt(ck) or {"faiss": faiss.__version__}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if "A" in a.parts:
        part_a(a.root, dev, res, ck)
    if "B" in a.parts:
        part_b(a.root, dev, res, ck)
        names = sorted({k for c in res["B"].values() for k in c if k != "errors"})
        res["B_summary"] = {}
        for n in names:
            cats = [c for c in res["B"] if n in res["B"][c]]
            per = [macro({c: res["B"][c][n][s] for c in cats}, keys=("image_auroc", "seg_AUPRO@0.3", "seg_AUPRO@0.05",
                                                                     "build_s", "bank_mb", "nn_ms_median"))
                   for s in ("0", "1", "2")]
            res["B_summary"][n] = {m: {"mean": float(np.mean([p[m] for p in per])), "std": float(np.std([p[m] for p in per]))}
                                   for m in per[0]} | {"n_categories": len(cats)}
    save_json(ck, res)
    (a.out / "DONE").write_text("ok\n")


if __name__ == "__main__":
    main()
