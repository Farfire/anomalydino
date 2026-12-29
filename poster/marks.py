"""Pictures for poster version 6: red outlines around the true defects, and the nearest-neighbor picture.

Same environment variables as make_figures.py. Outline = dataset mask, enlarged and smoothed. Writes poster/figures/m_*.jpg and nn.pdf.
"""
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import font_manager
from matplotlib.patches import ConnectionPatch, Rectangle
from PIL import Image

import make_figures as mf

RED = (255, 30, 30)


def read(p, mode="RGB"):
    return np.asarray(Image.open(p).convert(mode))


def mark(im, mask, width=.009, grow=.022):
    """Draw a thin red line around the mask, a little outside it."""
    im, n = im.copy(), min(im.shape[:2])
    m = cv2.resize(mask, im.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
    far = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 5) < grow * n
    far = cv2.GaussianBlur(far.astype(np.float32), (0, 0), grow * n * .6) > .4
    cs, _ = cv2.findContours(far.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(im, cs, -1, RED, max(2, round(width * n)), cv2.LINE_AA)
    return im


def ad1(name, key, box=None, n=700, width=.013, grow=.022):
    cat, defect, num = key.split("/")
    im, m = mf.photo(key), read(mf.MVTEC / cat / "ground_truth" / defect / f"{num}_mask.png", "L")
    if box:
        im, m = im[box], m[box]
    mf.save(f"m_{name}.jpg", mark(cv2.resize(im, (n, n), interpolation=cv2.INTER_AREA), m, width, grow))


def ad2():
    for cat in ["wallplugs", "fabric", "walnuts"]:
        m = read(mf.ROOT / f"results/ad2-lighting-samples/{cat}_gt_000_regular_mask.png", "L")
        for light in ["regular"] + ["overexposed", "underexposed", "shift_1"] * (cat == "walnuts"):   # same scene, only the light changes
            mf.save(f"m_{cat}_{light}.jpg", mark(read(mf.OUT / f"light_{cat}_{light}_photo.jpg"), m, .014, .03))
    src = mf.ROOT / "results/ad2-defect-originals"
    for cat, num, h in [("can", "008", 110), ("walnuts", "003", 150)]:      # same crops as gallery.tiny
        im = read(src / cat / f"test_public/bad/{num}_regular.png")
        m = read(src / cat / f"test_public/ground_truth/bad/{num}_regular_mask.png", "L")
        ys, xs = np.nonzero(m)
        cx, cy, v = int(np.median(xs)), int(np.median(ys)), int(h * 44 / 65)
        cut = np.s_[cy - v:cy + v, cx - h:cx + h]
        mf.save(f"m_tiny_{cat}_zoom.jpg", mark(cv2.resize(im[cut], (780, 528), interpolation=cv2.INTER_CUBIC), m[cut], .012, .03))
        size = (1000, 1000 * im.shape[0] // im.shape[1])
        mf.save(f"m_tiny_{cat}.jpg", mark(cv2.resize(im, size, interpolation=cv2.INTER_AREA), cv2.dilate(m, np.ones((9, 9), np.uint8)), .014, .05))


def patch_grid():
    """Reference bottle at 672 px with its real 48 x 48 grid of 14 px patches."""
    im = cv2.resize(read(mf.OUT / "bottle_good.jpg"), (1344, 1344), interpolation=cv2.INTER_AREA)
    for i in range(0, 1345, 28):
        for line in (np.s_[:, max(i - 1, 0):i + 1], np.s_[max(i - 1, 0):i + 1]):
            im[line] = (.35 * im[line] + .65 * np.array([200, 200, 210])).astype(np.uint8)
    mf.save("grid48.jpg", im)


def nearest(key="bottle/broken_small/016"):
    """One normal and one defective patch of the test image, each linked to its real nearest neighbor in the reference image."""
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", skip_validation=True, verbose=False).eval()
    test, ref = mf.photo(key), read(sorted((mf.MVTEC / key.split("/")[0] / "train/good").glob("*.png"))[0])

    def embed(im):
        x = (cv2.resize(im, (672, 672), interpolation=cv2.INTER_AREA) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        with torch.no_grad():
            return F.normalize(model.forward_features(torch.tensor(x).permute(2, 0, 1)[None].float())["x_norm_patchtokens"][0], dim=1)
    val, idx = (embed(test) @ embed(ref).T).max(1)
    bad = int(val.argmin())
    ok = 38 * 48 + 12                                    # an ordinary patch of the lower left glass
    fig, ax = plt.subplots(1, 2, figsize=(165 / 25.4, 72 / 25.4), facecolor="#0B0A14")
    fig.subplots_adjust(0, 0, 1, .87, wspace=.4)
    for a, im, t in zip(ax, [test, ref], ["Test image", "Reference (one-shot)"]):
        a.imshow(cv2.resize(im, (672, 672), interpolation=cv2.INTER_AREA)), a.axis("off")
        a.set_title(t, color="white", fontsize=20, fontweight="bold", pad=4)
    for i, c, up in [(bad, "#FF1E1E", 1), (ok, "#12B76A", -1)]:
        j = int(idx[i])
        p, q = [(k % 48 * 14 + 7, k // 48 * 14 + 7) for k in (i, j)]
        for a, (x, y) in zip(ax, [p, q]):
            a.add_patch(Rectangle((x - 21, y - 21), 42, 42, fill=False, ec=c, lw=3))
        fig.add_artist(ConnectionPatch(p, q, "data", "data", axesA=ax[0], axesB=ax[1], color=c, lw=2.5, shrinkA=9, shrinkB=9))
        mid = [(ax[k].transData.transform(z)) for k, z in enumerate((p, q))]
        x, y = fig.transFigure.inverted().transform((mid[0] + mid[1]) / 2)
        fig.text(.5, y, f"cos = {val[i]:.2f}", ha="center", va="center", color="white", fontsize=20, fontweight="bold", bbox={"fc": c, "ec": "none", "pad": 3})
        print("patch", i, "nearest", j, "cosine", round(float(val[i]), 3))
    fig.savefig(mf.OUT / "nn.pdf", facecolor=fig.get_facecolor(), dpi=250), plt.close(fig)


if __name__ == "__main__":
    for f in font_manager.findSystemFonts([os.environ.get("FIRA_DIR", "/usr/share/texmf/fonts/opentype")]):
        if "FiraSans-" in f:
            font_manager.fontManager.addfont(f)
    plt.rcParams.update({"font.family": ["Fira Sans", "DejaVu Sans"], "pdf.fonttype": 3})
    for i, key in enumerate(mf.WALL, 1):
        ad1(f"wall_{i:02d}", key, n=600, width=.018)
    for name, key in {"bottle": "bottle/broken_small/016", "tile": "tile/crack/016", "crack": "hazelnut/crack/014", "cable": "cable/missing_wire/001",
                      "nut_1": "metal_nut/bent/008", "nut_2": "metal_nut/scratch/011", "nut_3": "metal_nut/color/010", "leather": "leather/cut/011"}.items():
        ad1(name, key)
    for name, key in {"h_crack": "hazelnut/crack/005", "cut": "hazelnut/cut/003", "hole": "hazelnut/hole/007", "print": "hazelnut/print/016"}.items():
        ad1(name, key, width=.018, grow=.045)      # shown small
    ad1("wall_04", "metal_nut/scratch/005", n=600, width=.018)     # another scratch than the large example
    mf.save("cable_heat.jpg", mf.heat("cable/missing_wire/001", 600))
    ad1("zipper", "zipper/split_teeth/004", np.s_[0:424, 300:724])
    ad2()
    patch_grid()
    nearest()
