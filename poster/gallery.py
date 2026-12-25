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
    for i, (t, *_) in enumerate(tiles, 1):
        mf.save(f"step_{name}_{i}.jpg", t)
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


def tile(path, x, y):
    """Cut one picture out of a saved comparison figure: grow from its centre to the white margin."""
    im = np.asarray(Image.open(path).convert("RGB"))
    edge = lambda line, c: (c - np.argmax(line[:c][::-1]), c + np.argmax(line[c:]))
    white = im.min(2) > 235
    x0, x1 = edge(white[y - 60:y + 60].mean(0) > .95, x)
    y0, y1 = edge(white[:, x - 60:x + 60].mean(1) > .95, y)
    return im[y0 + 4:y1 - 4, x0 + 4:x1 - 4]


def comparisons():
    """Leather cut seen by DINOv2 and WinCLIP; broken bottle seen by DINOv2 and two small networks."""
    leather = mf.EXP / "2026-12-12_mvtec-ad-attention-localization/compare_leather_cut_011.png"
    bottle = mf.EXP / "2026-12-14_knowledge-distillation-edge/distillation_maps_mvtec_ad.png"
    for name, path, x, y in [("leather_dinov2", leather, 1665, 400), ("leather_winclip", leather, 742, 955),
                             ("small_dinov2", bottle, 1197, 1690), ("small_resnet18", bottle, 2043, 1690), ("small_mobilenet", bottle, 2468, 1690)]:
        mf.save(f"cmp_{name}.jpg", tile(path, x, y))
    for name, key in [("leather_photo", "leather/cut/011"), ("cut", "hazelnut/cut/003"), ("hole", "hazelnut/hole/007"),
                      ("nut_1", "metal_nut/bent/008"), ("nut_2", "metal_nut/scratch/011")]:
        mf.save(f"cmp_{name}.jpg", cv2.resize(mf.photo(key), (700, 700), interpolation=cv2.INTER_AREA))
    for i, f in enumerate(sorted((mf.MVTEC / "metal_nut/train/good").glob("*.png"))[:2], 1):
        mf.save(f"cmp_nut_good_{i}.jpg", np.asarray(Image.open(f).convert("RGB")))


def tiny():
    """Two tiny MVTec AD 2 defects: whole photo with a box, and the untouched close-up of that box."""
    src = mf.ROOT / "results/ad2-defect-originals"
    for cat, num, h in [("can", "008", 110), ("walnuts", "003", 150)]:
        im = np.asarray(Image.open(src / cat / f"test_public/bad/{num}_regular.png").convert("RGB"))
        ys, xs = np.nonzero(np.asarray(Image.open(src / cat / f"test_public/ground_truth/bad/{num}_regular_mask.png").convert("L")))
        cx, cy = int(np.median(xs)), int(np.median(ys))
        v = int(h * 44 / 65)
        mf.save(f"tiny_{cat}_zoom.jpg", cv2.resize(im[cy - v:cy + v, cx - h:cx + h], (780, 528), interpolation=cv2.INTER_CUBIC))
        box = im.copy()
        cv2.rectangle(box, (cx - h, cy - v), (cx + h, cy + v), (255, 255, 255), 14)
        mf.save(f"tiny_{cat}_photo.jpg", cv2.resize(box, (1000, 1000 * im.shape[0] // im.shape[1]), interpolation=cv2.INTER_AREA))
        print(cat, num, f"{100 * len(xs) / im[..., 0].size:.3f}% of the photo")


def extras():
    """Open zipper close-up, photos with the patch grid, WinCLIP map from text only."""
    key, box = "zipper/split_teeth/004", (slice(0, 424), slice(300, 724))
    for name, im in [("photo", mf.photo(key)), ("map", mf.heat(key, 1024))]:
        mf.save(f"zip_{name}.jpg", cv2.resize(im[box].copy(), (700, 700), interpolation=cv2.INTER_CUBIC))
    for name in ["1", "2"]:
        im = np.asarray(Image.open(mf.OUT / f"step_bottle_{name}.jpg")).copy()
        for i in range(0, 701, 50):     # coarser than the real 48 x 48 patches, so that it reads from afar
            im[:, max(i - 1, 0):i + 1] = im[max(i - 1, 0):i + 1] = 255
        mf.save(f"grid_{name}.jpg", im)
    mf.save("cmp_leather_text.jpg", tile(mf.EXP / "2026-12-12_mvtec-ad-attention-localization/compare_leather_cut_011.png", 252, 955))


def shots():
    """Image AUROC against the number of good photos (comparison and MVTec AD 2 reports)."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(112 / 25.4, 40 / 25.4), gridspec_kw={"width_ratios": [4, 5], "wspace": .28})
    for y, c, n, ty in [([94.2, 96.6, 97.7, 98.4], "#D9480F", "DINOv2", 99.6), ([90.4, 94.2, 95.4, 96.1], "#1C7ED6", "WinCLIP+", 89.2)]:
        a.plot(range(4), y, "-o", color=c, lw=3, ms=8)
        a.text(3.15, ty, n, color=c, fontsize=13, fontweight="bold", ha="right", va="bottom")
    b.plot(range(6), [67.7, 70.0, 72.6, 71.3, 72.1, 70.9], "-o", color="#D9480F", lw=3, ms=8)
    a.set_xticks(range(4), ["0*", "1", "4", "16"]), b.set_xticks(range(6), ["1", "2", "4", "8", "16", "32"])
    a.set_ylim(88.5, 103), a.set_yticks([90, 95, 100]), b.set_ylim(60, 80), b.set_yticks([60, 70, 80])
    for x, t in [(a, "MVTec AD"), (b, "MVTec AD 2")]:
        x.set_title(t, fontsize=15, fontweight="bold", color=INK, pad=3), x.tick_params(labelsize=13, length=0, colors=INK), x.grid(axis="y", color="#CCC")
        for sp in x.spines.values():
            sp.set_visible(False)
    fig.savefig(mf.OUT / "shots.pdf", bbox_inches="tight", pad_inches=.01, transparent=True), plt.close(fig)


def poster_dots(meta, X, h=128, name="poster_dots"):
    """Hazelnut graph for the poster; colours match the photo frames in the LaTeX file."""
    sel = np.flatnonzero(meta[:, 0] == "hazelnut")
    p, y = TSNE(2, perplexity=15, init="pca", random_state=0).fit_transform(X[sel]), meta[sel, 1]
    fig, ax = plt.subplots(figsize=(265 / 25.4, h / 25.4))
    for k, c in [("good", "#868E96"), ("crack", COL[0]), ("cut", COL[1]), ("hole", COL[2]), ("print", COL[3])]:
        ax.scatter(*p[y == k].T, s=330, color=c, edgecolor="white", lw=1.5)
    ax.axis("off"), ax.margins(.03, .03 if h > 100 else .08)
    fig.savefig(mf.OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0), plt.close(fig)


if __name__ == "__main__":
    import os
    for f in font_manager.findSystemFonts([os.environ.get("FIRA_DIR", "/usr/share/texmf/fonts/opentype")]):
        if "FiraSans-" in f:
            font_manager.fontManager.addfont(f)
    plt.rcParams.update({"font.family": ["Fira Sans", "DejaVu Sans"], "pdf.fonttype": 3})
    OUT.mkdir(exist_ok=True)
    z = np.load(mf.REPO / "poster/embeddings.npz")
    for s in STEPS:
        steps(s)
    for c in ["tile", "hazelnut", "metal_nut", "cable"]:
        dots(c, z["meta"], z["X"], False)
    for c in ["hazelnut", "tile", "bottle"]:
        dots(c, z["meta"], z["X"], True)
    scores(z["meta"])
    comparisons()
    poster_dots(z["meta"], z["X"])
    poster_dots(z["meta"], z["X"], 98, "dots_wide")
    tiny()
    extras()
    shots()
