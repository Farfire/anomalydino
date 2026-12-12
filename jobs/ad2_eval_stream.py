"""Memory-light segmentation evaluation for AnomalyDINO runs (AU-PRO at several FPR limits, pixel AUROC, pixel F1).

Why: AnomalyDINO's post_eval.compute_pro (from MVTec's reference script) stacks every full-resolution anomaly map of
an object, sorts all pixels at once and keeps ~10 full-size copies: ~55 GB on MVTec AD 2 (~110M pixels per object).
The curves only need, for each threshold, how many normal pixels and how much region overlap lie above it. So we
stream the images twice (1: global min/max, 2: add each image to fixed-size histograms over NBINS score bins) and
read the curves from cumulative sums. Memory = one image + a few histograms, whatever the test-set size.
Binning merges scores closer than (max-min)/NBINS, so results match the exact sort to ~1e-5.

Input: the per-image patch-distance .npy files AnomalyDINO saves with --eval_clf (full-res maps are rebuilt with the
same dists2map as upstream). Must run with cwd = the AnomalyDINO checkout (imports src.*).
Usage: python ad2_eval_stream.py <data_root> <anomaly_maps_dir (…/anomaly_maps/seed=K)> <object> <out.json>
"""
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import label

sys.path.insert(0, os.getcwd())  # the AnomalyDINO checkout

try:
    from src.post_eval import parse_dataset_files, trapezoid
    from src.utils import dists2map
except ModuleNotFoundError:
    parse_dataset_files = dists2map = None

    def trapezoid(x, y, x_max=None):
        """Piecewise-linear integral of y(x) up to x_max (matches upstream src.post_eval.trapezoid)."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if x_max is not None:
            mask = x <= x_max
            x_cut, y_cut = x[mask], y[mask]
            if len(x_cut) == 0 or x_cut[-1] < x_max:
                y_end = float(np.interp(x_max, x, y))
                x_cut = np.append(x_cut, x_max)
                y_cut = np.append(y_cut, y_end)
            x, y = x_cut, y_cut
        return float(getattr(np, "trapezoid", getattr(np, "trapz", None))(y, x))

NBINS = 1 << 20
LIMITS = (0.05, 0.3)


def maps(gt_files, pred_files, data_root, obj):
    for gt, pred in zip(gt_files, pred_files):
        d = np.load(pred + ".npy")
        rel = pred.split(f"/{obj}/test/")[1]  # "<subdir>/<name>"
        test_img = next(f"{data_root}/{obj}/test/{rel}{e}" for e in (".png", ".jpg", ".PNG", ".JPG", ".bmp", ".tif")
                        if os.path.exists(f"{data_root}/{obj}/test/{rel}{e}"))
        w, h = Image.open(test_img).size  # header only
        amap = dists2map(d, (h, w)).astype(np.float32, copy=False)
        g = np.asarray(Image.open(gt)) if gt is not None else np.zeros((h, w), np.uint8)
        if g.ndim == 3:
            g = g[..., 0]
        yield amap, g > 0


def curves(gt_files, pred_files, data_root, obj):
    return curves_from_maps(lambda: maps(gt_files, pred_files, data_root, obj))


def curves_from_maps(read_maps):
    lo, hi = np.inf, -np.inf
    for a, _ in read_maps():
        lo, hi = min(lo, float(a.min())), max(hi, float(a.max()))
    scale = (NBINS - 1) / max(hi - lo, 1e-12)
    fp, pos, pro = (np.zeros(NBINS, np.float64) for _ in range(3))
    n_ok = n_pos = n_regions = 0
    for a, g in read_maps():
        b = ((a - lo) * scale).astype(np.int64)
        fp += np.bincount(b[~g], minlength=NBINS)
        n_ok += int((~g).sum())
        if g.any():
            lab, n = label(g, np.ones((3, 3), int))
            sizes = np.bincount(lab.ravel())
            bl = b[g]
            pos += np.bincount(bl, minlength=NBINS)
            pro += np.bincount(bl, weights=1.0 / sizes[lab[g]], minlength=NBINS)
            n_pos += int(g.sum())
            n_regions += n
    # threshold sweeps from the highest bin down: cumulative counts above each threshold
    fpr = np.cumsum(fp[::-1]) / n_ok
    tpr = np.cumsum(pos[::-1]) / max(n_pos, 1)
    pros = np.cumsum(pro[::-1]) / max(n_regions, 1)
    tp, fpc = np.cumsum(pos[::-1]), np.cumsum(fp[::-1])
    return fpr, tpr, pros, tp, fpc, n_pos


def evaluate(data_root, maps_dir, obj):
    gt_files, pred_files = parse_dataset_files(obj, data_root, maps_dir, dataset="MVTecAD2")
    return summarize_curves(curves(gt_files, pred_files, data_root, obj), len(gt_files))


def summarize_curves(counts, n_images):
    fpr, tpr, pros, tp, fpc, n_pos = counts
    x = np.concatenate(([0.0], fpr, [1.0]))
    out = {f"seg_AUPRO@{l}": float(trapezoid(x, np.clip(np.concatenate(([0.0], pros, [1.0])), 0, 1), x_max=l) / l)
           for l in LIMITS}
    out["seg_AUPRO"] = out["seg_AUPRO@0.3"]  # same key/limit as upstream metrics_seed=K.json
    out["seg_AUROC"] = float(getattr(np, "trapezoid", getattr(np, "trapz", None))(np.concatenate(([0.0], tpr, [1.0])), x))
    prec = tp / np.maximum(tp + fpc, 1)
    rec = tp / max(n_pos, 1)
    out["seg_F1"] = float(np.max(2 * prec * rec / np.maximum(prec + rec, 1e-12)))
    out["n_images"] = n_images
    return out


if __name__ == "__main__":
    data_root, maps_dir, obj, out = sys.argv[1:5]
    r = evaluate(data_root, maps_dir, obj)
    json.dump(r, open(out, "w"), indent=1)
    print(obj, r)
