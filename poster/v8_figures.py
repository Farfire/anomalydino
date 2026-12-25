"""Pictures and charts of poster version 8. Same environment variables as make_figures.py.

Writes poster/figures/e_*.jpg (red ellipses around the true defects, from the dataset masks) and v8_*.pdf (charts).
Usage: python poster/v8_figures.py [marks|patches|charts ...]
"""
import json
import os
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

import make_figures as mf
from marks import RED, read

NIGHT, INK, DINO, CLIP, BOTH, DEF = "#0C0A14", "#17151F", "#D9480F", "#1C7ED6", "#7048E8", "#2B8A3E"


def ring(im, mask, scale=1.25, pad=.05, least=.10, width=.013, join=.03):
    """One smooth ellipse per defect: fitted to the mask, then enlarged. least = smallest half-axis (share of the image)."""
    im, n = im.copy(), min(im.shape[:2])
    m = (cv2.resize(mask, im.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
    k = max(3, int(join * n)) | 1
    cs, _ = cv2.findContours(cv2.dilate(m, np.ones((k, k), np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    layer = im.copy()
    for c in cs:
        pts = np.argwhere(cv2.drawContours(np.zeros_like(m), [c], -1, 1, -1) & m)[:, ::-1].astype(np.float32)
        (cx, cy), (w, h), a = cv2.minAreaRect(pts)
        ax = [max(least * n, s / 2 * scale + pad * n) for s in (w, h)]
        lo = max(ax) * .6                                     # rounder: never thinner than 60 % of its length
        ax = [max(v, lo) for v in ax]
        cv2.ellipse(layer, ((cx, cy), (2 * ax[0], 2 * ax[1]), a), RED, max(2, round(width * n)), cv2.LINE_AA)
    return layer


def marks():
    def ad1(name, key, **kw):
        cat, defect, num = key.split("/")
        m = read(mf.MVTEC / cat / "ground_truth" / defect / f"{num}_mask.png", "L")
        mf.save(f"e_{name}.jpg", ring(cv2.resize(mf.photo(key), (700, 700), interpolation=cv2.INTER_AREA), m, **kw))
    wall = list(mf.WALL)
    # Defects well inside the photo, so that the ellipse stays whole
    wall[3], wall[5], wall[6], wall[8] = "metal_nut/color/010", "wood/color/002", "transistor/damaged_case/007", "carpet/color/008"
    for i, key in enumerate(wall, 1):
        ad1(f"wall_{i:02d}", key, width=.02, least=.14)
    ad1("nut_1", "metal_nut/bent/008", width=.016), ad1("nut_3", "metal_nut/scratch/005", width=.016)
    # The same defects without any outline
    for name, key in {"crack": "hazelnut/crack/014", "tile": "tile/crack/016", "cable": "cable/missing_wire/001", "nut_2": "metal_nut/scratch/011",
                      "h_crack": "hazelnut/crack/005", "cut": "hazelnut/cut/003", "hole": "hazelnut/hole/007", "print": "hazelnut/print/016",
                      "leather": "leather/cut/011"}.items():
        mf.save(f"p_{name}.jpg", cv2.resize(mf.photo(key), (700, 700), interpolation=cv2.INTER_AREA))
    mf.save("p_zipper.jpg", cv2.resize(mf.photo("zipper/split_teeth/004")[0:424, 300:724].copy(), (700, 700), interpolation=cv2.INTER_CUBIC))
    for cat, lights in [("wallplugs", ["regular"]), ("walnuts", ["regular", "overexposed", "underexposed", "shift_1"])]:
        m = read(mf.ROOT / f"results/ad2-lighting-samples/{cat}_gt_000_regular_mask.png", "L")
        for light in lights:
            mf.save(f"e_{cat}_{light}.jpg", ring(read(mf.OUT / f"light_{cat}_{light}_photo.jpg"), m, width=.014, least=.11))
    src = mf.ROOT / "results/ad2-defect-originals"
    for cat, num in [("can", "008"), ("walnuts", "003")]:
        im = read(src / cat / f"test_public/bad/{num}_regular.png")
        m = read(src / cat / f"test_public/ground_truth/bad/{num}_regular_mask.png", "L")
        size = (1000, 1000 * im.shape[0] // im.shape[1])
        mf.save(f"e_tiny_{cat}.jpg", ring(cv2.resize(im, size, interpolation=cv2.INTER_AREA), cv2.dilate(m, np.ones((9, 9), np.uint8)), width=.018, least=.17 if cat == "can" else .13))
    im = read(src / "can/test_public/bad/008_regular.png")
    m = read(src / "can/test_public/ground_truth/bad/008_regular_mask.png", "L")
    ys, xs = np.nonzero(m)
    cx, cy, h, v = int(np.median(xs)), int(np.median(ys)), 110, 74
    cut = np.s_[cy - v:cy + v, cx - h:cx + h]
    mf.save("e_tiny_can_zoom.jpg", ring(cv2.resize(im[cut], (780, 528), interpolation=cv2.INTER_CUBIC), m[cut], width=.012, least=.1))
    # Distillation: the hazelnut of the top row, seen by the teacher and the two students
    import gallery
    sheet = mf.EXP / "2026-12-14_knowledge-distillation-edge/distillation_maps_mvtec_ad.png"
    for name, x in [("teacher", 1620), ("resnet18", 2043), ("mobilenet", 2468)]:
        mf.save(f"dist_{name}.jpg", gallery.tile(sheet, x, 1265))


def patches(key="bottle/broken_small/016"):
    """Two test patches and their real nearest neighbors in the reference image, as squares of the same colour."""
    import torch
    import torch.nn.functional as F
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", skip_validation=True, verbose=False).eval()
    test, ref = mf.photo(key), read(sorted((mf.MVTEC / key.split("/")[0] / "train/good").glob("*.png"))[0])

    def embed(im):
        x = (cv2.resize(im, (672, 672), interpolation=cv2.INTER_AREA) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        with torch.no_grad():
            return F.normalize(model.forward_features(torch.tensor(x).permute(2, 0, 1)[None].float())["x_norm_patchtokens"][0], dim=1)
    val, idx = (embed(test) @ embed(ref).T).max(1)
    a, b = (cv2.resize(im, (1008, 1008), interpolation=cv2.INTER_AREA) for im in (test, ref))
    for i, c in [(int(val.argmin()), RED), (38 * 48 + 12, (18, 183, 106))]:
        for im, k in ((a, i), (b, int(idx[i]))):
            x, y = k % 48 * 21 + 10, k // 48 * 21 + 10
            cv2.rectangle(im, (x - 36, y - 36), (x + 36, y + 36), c, 11)
        print("patch", i, "nearest", int(idx[i]), "cosine", round(float(val[i]), 3))
    mf.save("e_step2.jpg", a), mf.save("e_step3.jpg", b)


def axes(w, h, n=1, dark=False, **kw):
    fig, ax = plt.subplots(1, n, figsize=(w / 25.4, h / 25.4), squeeze=False, gridspec_kw=kw)
    for x in ax[0]:
        for s in x.spines.values():
            s.set_visible(False)
        x.tick_params(length=0, colors="white" if dark else INK, labelsize=20)
        x.grid(color="#4A4658" if dark else "#CFCCD6", lw=1.2), x.set_axisbelow(True)
    return fig, ax[0]


def done(fig, name):
    fig.savefig(mf.OUT / name, transparent=True), plt.close(fig)


def charts():
    # Performance against speed, same GPU slice (EXP-005, EXP-001): label, ms per image, image AUROC, AU-PRO 30 %
    P = [("448 px", 99.0, 96.5, 91.7, "#FCA50A"), ("672 px", 127.2, 96.6, 92.7, "#FCA50A"),
         ("0-shot", 363.1, 90.4, 62.1, "#74C0FC"), ("1-shot", 363.6, 94.2, 84.2, "#74C0FC")]
    fig, ax = axes(168, 92, 2, True, wspace=.2, left=.07, right=.99, bottom=.215, top=.9)
    for x, k, t, lim in ((ax[0], 2, "Image AUROC", (88, 98.4)), (ax[1], 3, "AU-PRO 30 %", (54, 102))):
        x.set_title(t, color="white", fontsize=21, fontweight="bold")
        span = lim[1] - lim[0]
        for r in P:
            x.scatter(1000 / r[1], r[k], s=330, color=r[4], zorder=3)
            side = r[4] == "#74C0FC"
            down = r[0] == "448 px"
            x.text(1000 / r[1] + (.75 if side else 0), r[k] + (0 if side else span * (-.06 if down else .06)), r[0], color="white", fontsize=18,
                   ha="left" if side else "center", va="center" if side else "top" if down else "bottom")
        x.text(9, P[0][k] - span * .17, "DINOv2\n(1-shot)", color="#FCA50A", fontsize=19, fontweight="bold", ha="center", va="top", linespacing=1.1, bbox={"fc": NIGHT, "ec": "none", "pad": 1})
        x.text(2.75, P[3][k] + span * .07, "WinCLIP", color="#74C0FC", fontsize=19, fontweight="bold", ha="left", va="bottom")
        x.set_xlim(1.5, 11.5), x.set_ylim(*lim), x.set_xticks([2, 4, 6, 8, 10])
        x.set_xlabel("Images per second", color="white", fontsize=19)
    done(fig, "v8_speed.pdf")

    # Shots (EXP-020, 448 px, 3 seeds, same test images for every line)
    S = json.loads((mf.EXP / "2026-12-25_winclip-defect-memory-fusion/summary.json").read_text())
    L = [("dino", "DINOv2", DINO), ("clip+_full", "WinCLIP+", CLIP), ("fuse_normal_w0.5", "DINOv2 + WinCLIP+", BOTH),
         ("fuse_def0.25_w0.5", "DINOv2 + WinCLIP+ + 4 defect images", DEF)]
    fig, ax = axes(364, 79, 2, wspace=.11, left=.036, right=.995, bottom=.15, top=.75)
    for x, kind, t, lim in ((ax[0], "mvtec", "MVTec AD, image AUROC (%)", (88, 100.5)), (ax[1], "ad2", "MVTec AD 2, image AUROC (%)", (53, 78))):
        ends = []
        for n, lab, c in L:
            y = [S[kind][k][n]["image_auroc"]["mean"] for k in "1 4 16".split()]
            xs = [1, 2, 3]
            if n == "clip+_full":
                y, xs = [S[kind]["1"]["text_full"]["image_auroc"]["mean"]] + y, [0, 1, 2, 3]
            x.plot(xs, y, "-o", color=c, lw=4, ms=12, label=lab)
            ends.append([y[-1], f"{y[-1]:.1f}", c])
        ends.sort()
        gap, last = (lim[1] - lim[0]) * .13, -1e9
        for y, t2, c in ends:                                  # labels pushed apart, points stay exact
            last = max(y - gap * (.45 if len(ends) else 0), last + gap)
            x.text(3.12, last, t2, color=c, fontsize=21, fontweight="bold", va="center")
        x.set_xticks(range(4), ["0-shot", "1-shot", "4-shot", "16-shot"]), x.set_xlim(-.15, 3.45), x.set_ylim(*lim)
        x.set_title(t, fontsize=22, fontweight="bold", color=INK, pad=4)
    h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, fontsize=20, frameon=False, bbox_to_anchor=(.5, 1.06), columnspacing=1.6, handletextpad=.5)
    done(fig, "v8_shots.pdf")

    # Distillation (EXP-013 scores, EXP-014 speeds; autoencoder score, trained on all normal images)
    D = [("DINOv2, 448 px", 98.11, 2.3, 129.7, DINO), ("DINOv2, 224 px", 96.11, 12.9, 271.9, "#F08C00"),
         ("ResNet18", 86.39, 15.9, 481.7, CLIP), ("MobileNetV3", 80.92, 130.9, 1082.6, DEF)]
    fig, (x,) = axes(176, 96, left=.115, right=.985, bottom=.205, top=.89)
    for n, y, c, g, col in D:
        x.plot([c, g], [y, y], color=col, lw=4, zorder=2)
        x.scatter(c, y, s=330, color=col, zorder=3), x.scatter(g, y, s=300, color=col, marker="s", zorder=3)
        up = n == "DINOv2, 448 px"
        x.text((c * g) ** .5, y + (.8 if up else -.9), n, color=col, fontsize=20, fontweight="bold", ha="center", va="bottom" if up else "top")
        for v, k in ((c, "right"), (g, "left")):
            x.text(v * (.8 if k == "right" else 1.25), y, f"{v:.0f}", fontsize=19, color=INK, ha=k, va="center")
    x.scatter([], [], s=260, color="#5F5B6B", label="4 CPU cores"), x.scatter([], [], s=240, color="#5F5B6B", marker="s", label="GPU (1/7 of an A100)")
    x.legend(loc="lower center", bbox_to_anchor=(.5, .97), ncol=2, fontsize=19, frameon=False, handletextpad=.2)
    x.set_xscale("log"), x.set_xlim(1.1, 3300), x.set_ylim(77, 102), x.set_yticks([80, 90, 100]), x.set_xticks([1.5, 10, 100, 1000], ["", "10", "100", "1000"]), x.minorticks_off()
    x.set_xlabel("Images per second", fontsize=20, color=INK), x.set_ylabel("Image AUROC (%)", fontsize=20, color=INK, labelpad=2)
    done(fig, "v8_distill.pdf")


if __name__ == "__main__":
    for f in font_manager.findSystemFonts([os.environ.get("FIRA_DIR", "/usr/share/texmf/fonts/opentype")]):
        if "FiraSans-" in f:
            font_manager.fontManager.addfont(f)
    plt.rcParams.update({"font.family": ["Fira Sans", "DejaVu Sans"], "pdf.fonttype": 3})
    for name in sys.argv[1:] or ["marks", "patches", "charts"]:
        globals()[name]()
