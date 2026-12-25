"""Candidate pictures for the poster: step-by-step examples, cluster graphs and score graphs.

Same environment variables as make_figures.py. Writes poster/gallery/.
"""
import matplotlib.pyplot as plt
import cv2
import numpy as np
from matplotlib import font_manager
from PIL import Image
from sklearn.manifold import TSNE

import make_figures as mf

OUT = mf.REPO / "poster/gallery"
INK, MUTED = mf.INK, mf.MUTED
COL = ["#E8590C", "#1C7ED6", "#2B8A3E", "#C2255C", "#7048E8", "#0B7285", "#8D6E00", "#5C4033"]
# photo, row in the saved SAM sheet, IoU printed on that sheet
STEPS = {"bottle": ("bottle/broken_small/016", 4, 93.7), "zipper": ("zipper/combined/003", 0, 55.5),
         "tile": ("tile/crack/016", 0, 62.7), "hazelnut": ("hazelnut/crack/014", 0, 86.0)}
SHEET = mf.EXP / "2026-12-13_mvtec-ad-sam-fixed"


def cell(cat, row, col):
    s = np.asarray(Image.open(SHEET / f"sam_fixed_{cat}.jpg").convert("RGB"))
    x = round(1809 - 431.5 * (5 - col))
    return s[239 + 380 * row:572 + 380 * row, x:x + 333]


def steps(name):
    key, row, _ = STEPS[name]
    cat, defect, num = key.split("/")
    rgb = mf.photo(key)
    n = 700
    im = cv2.resize(rgb, (n, n), interpolation=cv2.INTER_AREA)
    good = np.asarray(Image.open(sorted((mf.MVTEC / cat / "train/good").glob("*.png"))[0]).convert("RGB"))
    d = np.load(mf.MAPS / cat / "test" / defect / f"{num}.npy")
    lo, hi = np.percentile(d, [2, 99.8])
    grid = cv2.resize((mf.INFERNO(np.clip((d - lo) / (hi - lo), 0, 1))[..., :3] * 255).astype(np.uint8), (n, n), interpolation=cv2.INTER_NEAREST)
    r, g, b = np.moveaxis(cell(cat, row, 5).astype(int), 2, 0)   # green = hit, red = false alarm: together, SAM's mask
    m = np.clip(np.maximum((g - np.maximum(r, b)) / 110, (r - np.maximum(g, b) - 40) / 110), 0, 1).astype(np.float32)
    m = (cv2.GaussianBlur(cv2.resize(m, (n, n), interpolation=cv2.INTER_CUBIC), (0, 0), 1) > .5).astype(np.uint8)
    out = im.copy()
    out[m > 0] = (.45 * out[m > 0] + .55 * np.array([40, 220, 110])).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cs, -1, (20, 170, 80), 4, cv2.LINE_AA)
    tiles = [(cv2.resize(good, (n, n), interpolation=cv2.INTER_AREA), "One good photo", "the only reference"), (im, "New photo", "is it defective?"),
             (grid, "DINOv2 patches", "distance to the good photo"), (mf.heat(key, n), "Anomaly map", "patches smoothed"),
             (cell(cat, row, 4), "SAM regions", "Segment Anything"), (out, "Defect mask", "SAM guided by the map")]
    fig, ax = plt.subplots(1, 6, figsize=(18, 3.65))
    for a, (t, h, sub) in zip(ax, tiles):
        a.imshow(t), a.set_xticks([]), a.set_yticks([])
        for sp in a.spines.values():
            sp.set_color("#BBB")
        a.set_title(h, fontsize=18, fontweight="bold", color=INK, pad=6)
        a.set_xlabel(sub, fontsize=14, color=MUTED)
    fig.subplots_adjust(0.005, .1, .995, .89, wspace=.04)
    fig.savefig(OUT / f"steps_{name}.png", dpi=150), plt.close(fig)


def nice(k):
    return k.replace("_", " ").capitalize()


def dots(name, meta, X, with_good):
    sel = np.flatnonzero((meta[:, 0] == name) & (with_good | (meta[:, 1] != "good")) & (meta[:, 1] != "combined"))
    p, y = TSNE(2, perplexity=15, init="pca", random_state=0).fit_transform(X[sel]), meta[sel, 1]
    fig, ax = plt.subplots(figsize=(7.4, 5.8))
    kinds = sorted(set(y) - {"good"})
    for k, c in [("good", "#ADB5BD")] * with_good + list(zip(kinds, COL)):
        ax.scatter(*p[y == k].T, s=95, color=c, edgecolor="white", lw=.8, label="Good parts" if k == "good" else nice(k))
    ax.set_xticks([]), ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#DDD")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, 0), ncol=3, fontsize=14, frameon=False, handletextpad=.1, columnspacing=1)
    ax.set_title(f"{nice(name)}: {'good parts and defects' if with_good else 'defect types'}", fontsize=19, fontweight="bold", color=INK)
    fig.savefig(OUT / f"dots_{name}{'_good' * with_good}.png", dpi=150, bbox_inches="tight"), plt.close(fig)


def scores(meta):
    """Image score of each test photo of four products, good and defective."""
    fig, ax = plt.subplots(figsize=(10, 4.6))
    rng = np.random.default_rng(0)
    for i, c in enumerate(["bottle", "zipper", "hazelnut", "screw"]):
        for good, col, dy in [(True, "#868E96", .17), (False, "#E8590C", -.17)]:
            v = meta[(meta[:, 0] == c) & ((meta[:, 1] == "good") == good), 5].astype(float)
            ax.scatter(v, 3 - i + dy + rng.uniform(-.09, .09, len(v)), s=42, color=col, alpha=.75, lw=0, label=("Good parts" if good else "Defective parts") if i == 0 else None)
    ax.set_yticks(range(4), ["Screw", "Hazelnut", "Zipper", "Bottle"], fontsize=17), ax.tick_params(length=0, labelsize=15)
    ax.set_xlabel("Anomaly score of the photo", fontsize=16)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.14), ncol=2, fontsize=16, frameon=False)
    fig.savefig(OUT / "scores.png", dpi=150, bbox_inches="tight"), plt.close(fig)


if __name__ == "__main__":
    import os
    for f in font_manager.findSystemFonts([os.environ.get("FIRA_DIR", "/usr/share/texmf/fonts/opentype")]):
        if "FiraSans-" in f:
            font_manager.fontManager.addfont(f)
    plt.rcParams["font.family"] = ["Fira Sans", "DejaVu Sans"]
    OUT.mkdir(exist_ok=True)
    z = np.load(mf.REPO / "poster/embeddings.npz")
    for s in STEPS:
        steps(s)
    for c in ["tile", "hazelnut", "metal_nut", "cable"]:
        dots(c, z["meta"], z["X"], False)
    for c in ["hazelnut", "tile", "bottle"]:
        dots(c, z["meta"], z["X"], True)
    scores(z["meta"])
