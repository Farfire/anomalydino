"""Rebuild every poster figure from saved project results (run embed.py once first).

    ANOMALYDINO_ROOT=<checkout with data/ and results/> FIRA_DIR=<FiraSans .otf folder> python poster/make_figures.py [name ...]

Heatmaps: saved maps of the paper reproduction (1 good photo per product, 672 px, seed 0).
SAM masks: read back from the validation sheets of the SAM experiment. Chart values: experiment reports.
"""
import json
import os
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("ANOMALYDINO_ROOT", REPO))
OUT = REPO / "poster/figures"
MVTEC = ROOT / "data/mvtec_ad"
MAPS = ROOT / "results/mvtec-1shot-12971/results_MVTec/dinov2_vits14_672/1-shot_preprocess=agnostic_res672_full/anomaly_maps/seed=0"
EXP = REPO / "experiments"
INFERNO = matplotlib.colormaps["inferno"]
INK, MUTED, BASE, OURS = "#17151F", "#5F5B6B", "#9A96A6", "#D9480F"
# Colours of defect types on dark backgrounds, always with a written label next to them
TYPES = ["#FFB000", "#4CC9F0", "#7AE582", "#FF6B6B", "#C77DFF", "#F4F1DE", "#8D99AE", "#FF85C0"]

# Eight faults for the "spot the defect" game, in reading order
GAME = ["cable/missing_wire/001", "zipper/split_teeth/004", "hazelnut/hole/007", "pill/crack/021",
        "metal_nut/bent/008", "leather/glue/002", "screw/thread_top/006", "capsule/crack/018"]
# One fault per product for the wall, ordered to alternate light and dark photos
WALL = ["bottle/broken_large/018", "cable/bent_wire/007", "hazelnut/crack/008", "metal_nut/scratch/011", "tile/glue_strip/004",
        "wood/scratch/007", "transistor/misplaced/008", "pill/combined/009", "carpet/thread/017", "zipper/fabric_border/008",
        "toothbrush/defective/022", "leather/fold/007", "screw/scratch_neck/018", "grid/broken/001", "capsule/squeeze/003"]


def photo(key):
    cat, defect, num = key.split("/")
    return np.asarray(Image.open(MVTEC / cat / "test" / defect / f"{num}.png").convert("RGB"))


def save(name, img):
    Image.fromarray(img).save(OUT / name, quality=92, subsampling=0)


def heat(key, size):
    cat, defect, num = key.split("/")
    grid = np.load(MAPS / cat / "test" / defect / f"{num}.npy").astype(np.float32)
    m = cv2.GaussianBlur(cv2.resize(grid, (size, size), interpolation=cv2.INTER_CUBIC), (0, 0), size / 170)
    lo, hi = np.percentile(m, [2, 99.8])
    return (INFERNO(np.clip((m - lo) / (hi - lo), 0, 1))[..., :3] * 255).astype(np.uint8)


def split():
    """One hazelnut: photo on the left half, heatmap on the right half."""
    key, s = "hazelnut/print/016", 2048
    a, b = cv2.resize(photo(key), (s, s), interpolation=cv2.INTER_LANCZOS4), heat(key, s)
    a[:, s // 2:] = b[:, s // 2:]
    pad = 300  # extend the plain background so the picture can fill the page width
    save("split_hazelnut.jpg", cv2.copyMakeBorder(a, pad, pad, pad, pad, cv2.BORDER_REFLECT))
    save("good_hazelnut.jpg", np.asarray(Image.open(sorted((MVTEC / "hazelnut/train/good").glob("*.png"))[0]).convert("RGB")))
    save("print_photo.jpg", photo(key))
    save("print_heat.jpg", heat(key, 1024))


def game():
    for i, key in enumerate(GAME, 1):
        save(f"game_{i:02d}_photo.jpg", cv2.resize(photo(key), (800, 800), interpolation=cv2.INTER_AREA))
        save(f"game_{i:02d}_heat.jpg", heat(key, 600))


def wall():
    save("colorbar.png", (INFERNO(np.tile(np.linspace(0, 1, 420), (36, 1)))[..., :3] * 255).astype(np.uint8))
    save("bottle_good.jpg", np.asarray(Image.open(sorted((MVTEC / "bottle/train/good").glob("*.png"))[0]).convert("RGB")))
    for i, key in enumerate(WALL, 1):
        save(f"wall_{i:02d}_photo.jpg", cv2.resize(photo(key), (800, 800), interpolation=cv2.INTER_AREA))
        save(f"wall_{i:02d}_heat.jpg", heat(key, 600))


def outline():
    """Zoom on a chipped pill: photo, heatmap, SAM outline (green) and true defect (white).

    SAM mask = green (hit) + red (false alarm) pixels of column 5 in the validation sheet.
    """
    key, row = "pill/crack/021", 4
    rgb = photo(key)
    s = rgb.shape[0]
    sheet = np.asarray(Image.open(EXP / "2026-12-13_mvtec-ad-sam-fixed/sam_fixed_pill.jpg").convert("RGB")).astype(int)
    r, g, b = np.moveaxis(sheet[239 + 380 * row:572 + 380 * row, 1809:2142], 2, 0)
    m = np.clip(np.maximum((g - np.maximum(r, b)) / 110, (r - np.maximum(g, b) - 40) / 110), 0, 1).astype(np.float32)
    m = cv2.GaussianBlur(cv2.resize(m, (s, s), interpolation=cv2.INTER_CUBIC), (0, 0), s / 700) > 0.5
    gt = np.asarray(Image.open(MVTEC / "pill/ground_truth/crack/021_mask.png").convert("L")) > 127
    ys, xs = np.nonzero(gt)
    c, h = (int(xs.mean()), int(ys.mean())), s // 6
    x0, y0 = min(max(c[0] - h, 0), s - 2 * h), min(max(c[1] - h, 0), s - 2 * h)
    k = 1000 / (2 * h)

    def zoom(im, inter=cv2.INTER_CUBIC):
        return cv2.resize(im[y0:y0 + 2 * h, x0:x0 + 2 * h], None, fx=k, fy=k, interpolation=inter)
    out = zoom(rgb)
    for mask, colour, width in [(gt, (255, 255, 255), 12), (m, (40, 220, 110), 8)]:
        cs, _ = cv2.findContours((zoom(mask.astype(np.float32)) > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, [q for q in cs if cv2.contourArea(q) > 500], -1, colour, width, cv2.LINE_AA)
    save("zoom_outline.jpg", out)
    save("zoom_photo.jpg", zoom(rgb))
    save("zoom_heat.jpg", zoom(heat(key, s)))


def crops(meta, size, frac):
    out = []
    for cat, defect, num, x, y, _ in meta:
        im = photo(f"{cat}/{defect}/{num}")
        h, w = im.shape[:2]
        r = int(frac * min(h, w))
        cx, cy = int(np.clip(float(x) * w, r, w - r)), int(np.clip(float(y) * h, r, h - r))
        out.append(cv2.resize(im[cy - r:cy + r, cx - r:cx + r], (size, size), interpolation=cv2.INTER_AREA))
    return out


def spread(p, d, group, steps=500):
    """Push overlapping photos apart, with a wider gap between products; positions otherwise stay as t-SNE placed them."""
    p = p.copy()
    d = np.where(group[:, None] == group[None], d, 2.1 * d)
    for _ in range(steps):
        diff = p[:, None] - p[None]
        q = np.linalg.norm(diff, axis=2) + 1e-9
        np.fill_diagonal(q, 1e9)
        p += (diff / q[..., None] * (np.clip(d - q, 0, None) / 4)[..., None]).sum(1)
    return p


def defect_map(name, sel, meta, X, w, h, s, perp, frac, ring, bg=(12, 10, 20)):
    from sklearn.manifold import TSNE
    z = TSNE(2, perplexity=perp, init="pca", random_state=0).fit_transform(X[sel])
    lo, hi = np.percentile(z, [0.5, 99.5], axis=0)
    p = spread((z - lo) / (hi - lo) * [w - 2 * s, h - 2 * s] + s, s * 1.06, meta[sel][:, 0])
    p = (p - p.min(0)) / (p.max(0) - p.min(0)) * [w - s - 4, h - s - 4] + s / 2 + 2
    img = np.full((h, w, 3), bg, np.uint8)
    disc = np.zeros((s, s), np.uint8)
    cv2.circle(disc, (s // 2, s // 2), s // 2 - 1, 255, -1, cv2.LINE_AA)
    a = disc[..., None] / 255
    for (cat, defect, *_), c, q in zip(meta[sel], crops(meta[sel], s, frac), p):
        x, y = (q - s / 2).astype(int)
        t = img[y:y + s, x:x + s]
        t[:] = c * a + t * (1 - a)
        if ring:
            cv2.circle(img, (x + s // 2, y + s // 2), s // 2 - ring // 2, tuple(int(ring_color(meta, cat, defect)[i:i + 2], 16) for i in (1, 3, 5)), ring, cv2.LINE_AA)
    save(name, img)
    return {k: p[[i for i, m in enumerate(meta[sel]) if key(m) == k]] / [w, h] for key in (lambda m: m[0], lambda m: f"{m[0]}/{m[1]}") for k in {key(m) for m in meta[sel]}}


def ring_color(meta, cat, defect):
    kinds = sorted(set(meta[meta[:, 0] == cat][:, 1]) - {"good"})
    return "#FFFFFF" if defect == "good" else TYPES[kinds.index(defect) % len(TYPES)]


def maps():
    z = np.load(REPO / "poster/embeddings.npz")
    X, meta = z["X"], z["meta"]
    bad = meta[:, 1] != "good"
    six = np.isin(meta[:, 0], ["hazelnut", "cable", "tile", "metal_nut", "carpet", "leather"])
    pos = {"six": defect_map("map_six.jpg", np.flatnonzero(bad & six), meta, X, 3500, 2620, 104, 30, .17, 9)}
    pos["hazelnut"] = defect_map("map_hazelnut.jpg", np.flatnonzero(bad & (meta[:, 0] == "hazelnut")), meta, X, 1500, 1100, 112, 15, .2, 10)
    centers = {m: {k: [round(float(v), 3) for v in np.median(p, 0)] for k, p in d.items()} for m, d in pos.items()}
    (OUT / "map_centers.json").write_text(json.dumps(centers, indent=1, sort_keys=True))


def style(w, h):
    fig, ax = plt.subplots(figsize=(w / 25.4, h / 25.4))
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, colors=INK)
    return fig, ax


def chart_products():
    """Image AUROC per product with one good photo (672 px, mean of 3 seeds, reproduction report table 5.3)."""
    auroc = {"zipper": 97.4, "transistor": 90.9, "screw": 93.2, "cable": 92.7, "grid": 99.1, "wood": 98.0, "pill": 93.7, "capsule": 90.2,
             "metal_nut": 99.9, "leather": 100, "hazelnut": 97.5, "carpet": 100, "bottle": 99.7, "toothbrush": 97.4, "tile": 100}
    fig, ax = style(530, 104)
    for y in (90, 95, 100):
        ax.axhline(y, color="#DDDAE3", lw=1.5, zorder=0)
        ax.text(-0.75, y, f"{y}%", ha="right", va="center", fontsize=17, color=MUTED)
    for i, (cat, v) in enumerate(sorted(auroc.items(), key=lambda t: t[1])):
        im = cv2.resize(np.asarray(Image.open(sorted((MVTEC / cat / "train/good").glob("*.png"))[0]).convert("RGB")), (300, 300), interpolation=cv2.INTER_AREA)
        ax.plot([i, i], [88, v], color=BASE, lw=3, zorder=1)
        ax.add_artist(matplotlib.offsetbox.AnnotationBbox(matplotlib.offsetbox.OffsetImage(im, zoom=72 / 300 * 24 / 25.4), (i, v), pad=0.05, bboxprops={"ec": "white", "lw": 3}))
        ax.text(i, 87.4, cat.replace("_", " "), ha="center", va="top", fontsize=16, color=INK)
        ax.text(i, 85.9, f"{v:.0f}%" if v == 100 else f"{v:.1f}%", ha="center", va="top", fontsize=22, fontweight="bold", color=INK)
    ax.set_xlim(-0.7, 14.6), ax.set_ylim(84, 101.6), ax.set_xticks([]), ax.set_yticks([])
    fig.savefig(OUT / "chart_products.pdf", bbox_inches="tight", pad_inches=0.02, dpi=250)


if __name__ == "__main__":
    import matplotlib.offsetbox  # noqa: F401
    for f in font_manager.findSystemFonts([os.environ.get("FIRA_DIR", "/usr/share/texmf/fonts/opentype")]):
        if "FiraSans-" in f:
            font_manager.fontManager.addfont(f)
    plt.rcParams.update({"font.family": ["Fira Sans", "DejaVu Sans"], "pdf.fonttype": 3})
    OUT.mkdir(exist_ok=True)
    for name in sys.argv[1:] or ["split", "game", "wall", "outline", "maps", "chart_products"]:
        globals()[name]()
