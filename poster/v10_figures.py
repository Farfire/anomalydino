"""Pictures and charts of poster versions 10 to 12. Same environment variables as v8_figures.py.

Usage: python poster/v10_figures.py [pipeline|datasets|tsne|charts ...]
"""
import json
import os
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import to_rgba

import make_figures as mf
from marks import RED, read
from v8_figures import CLIP, DEF, DINO, INK, axes, done, ring

GREEN, GREY = (18, 183, 106), "#ADB5BD"
KINDS = [("good", "#868E96"), ("crack", "#E8590C"), ("cut", "#1C7ED6"), ("hole", "#2B8A3E"), ("print", "#C2255C")]


def pipeline(key="bottle/broken_small/016"):
    """The bottle of the detection pipeline: enlarged grid, two patches with their nearest neighbors, top 1 % of patches."""
    import torch
    import torch.nn.functional as F
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", skip_validation=True, verbose=False).eval()
    test, ref = mf.photo(key), read(sorted((mf.MVTEC / key.split("/")[0] / "train/good").glob("*.png"))[0])

    def embed(im):
        x = (cv2.resize(im, (672, 672), interpolation=cv2.INTER_AREA) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        with torch.no_grad():
            return F.normalize(model.forward_features(torch.tensor(x).permute(2, 0, 1)[None].float())["x_norm_patchtokens"][0], dim=1)
    val, idx = (embed(test) @ embed(ref).T).max(1)
    a, b, g, t = (cv2.resize(im, (1008, 1008), interpolation=cv2.INTER_AREA) for im in (test, ref, ref, test))
    for i, c in [(int(val.argmin()), RED), (38 * 48 + 12, GREEN)]:
        for im, k in ((a, i), (b, int(idx[i]))):
            x, y = k % 48 * 21 + 10, k // 48 * 21 + 10
            cv2.rectangle(im, (x - 48, y - 48), (x + 48, y + 48), c, 14)
        print("patch", i, "cosine", round(float(val[i]), 3))
    for v in np.linspace(0, 1008, 13).astype(int):             # 12 x 12 cells drawn, 48 x 48 in reality
        cv2.line(g, (v, 0), (v, 1008), (232, 89, 12), 5), cv2.line(g, (0, v), (1008, v), (232, 89, 12), 5)
    top = np.argsort(val.numpy())[:23]                         # 1 % of 48 x 48 patches
    layer = t.copy()
    for k in top:
        x, y = k % 48 * 21, k // 48 * 21
        cv2.rectangle(layer, (x, y), (x + 21, y + 21), RED, -1)
    t = cv2.addWeighted(layer, .75, t, .25, 0)
    print("mean distance of the top 1 %", round(float(1 - val[top.copy()].mean()), 3))
    for n, im in (("grid", g), ("test", a), ("nn", b), ("top", t)):
        mf.save(f"v10_{n}.jpg", im)


def datasets():
    d = mf.ROOT / "results/ad2-lighting-samples"
    for cat in "can fabric fruit_jelly rice sheet_metal vial wallplugs walnuts".split():
        im, m = read(d / f"{cat}_bad_000_regular.jpg"), read(d / f"{cat}_gt_000_regular_mask.png", "L")
        m = (cv2.resize(m, im.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
        s, (ys, xs) = min(im.shape[:2]), np.nonzero(m)
        x0 = int(np.clip(np.median(xs) - s / 2, 0, im.shape[1] - s))
        y0 = int(np.clip(np.median(ys) - s / 2, 0, im.shape[0] - s))
        cut = np.s_[y0:y0 + s, x0:x0 + s]
        big = cv2.resize(im[cut], (600, 600), interpolation=cv2.INTER_AREA if s > 600 else cv2.INTER_CUBIC)
        print(cat, "mask share in the crop", round(float(m[cut].sum() / m.sum()), 2))
        mf.save(f"v10_ad2_{cat}.jpg", ring(big, m[cut] * 255, width=.02, least=.12))


def tsne():
    """Hazelnut t-SNE map with four ways to draw the groups. The SVM is fitted on the 2D map: a drawing aid, not our classifier."""
    from scipy.ndimage import gaussian_filter
    from sklearn.manifold import TSNE
    from sklearn.svm import SVC
    z = np.load(mf.REPO / "poster/embeddings.npz")
    meta, X = z["meta"], z["X"]
    sel = np.flatnonzero(meta[:, 0] == "hazelnut")
    p, y = TSNE(2, perplexity=15, init="pca", random_state=0).fit_transform(X[sel]), meta[sel, 1]
    p = (p - p.min(0)) / (p.max(0) - p.min(0)) * [1.5, .82]
    pad, names, cols = .11, [k for k, _ in KINDS], [c for _, c in KINDS]
    xx, yy = np.meshgrid(np.linspace(-pad, 1.5 + pad, 860), np.linspace(-pad, .82 + pad, 520))
    svm = SVC(C=10, gamma=7).fit(p, [names.index(k) for k in y])
    print("SVM on the 2D map, share of dots inside their own region", round(svm.score(p, [names.index(k) for k in y]), 3))
    reg = svm.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    near = np.min(np.hypot(xx[..., None] - p[:, 0], yy[..., None] - p[:, 1]), axis=2)
    dx = xx[0, 1] - xx[0, 0]

    def cloud(i, s):
        h = np.zeros_like(xx)
        for q in p[y == names[i]]:
            h[int((q[1] + pad) / (yy[1, 0] - yy[0, 0])), int((q[0] + pad) / dx)] += 1
        return gaussian_filter(h, s / dx)
    for style in "ABCD":
        fig, ax = plt.subplots(figsize=(168 / 25.4, 97 / 25.4))
        if style == "A":                                        # full SVM regions
            ax.contourf(xx, yy, reg, levels=np.arange(-.5, 5), colors=[to_rgba(c, .2) for c in cols])
            ax.contour(xx, yy, reg, levels=np.arange(.5, 4), colors="white", linewidths=4)
        elif style == "B":                                      # SVM regions, only close to the dots
            soft = gaussian_filter((near < .085).astype(float), 5) > .5
            for i, c in enumerate(cols):
                r = gaussian_filter(((reg == i) & soft).astype(float), 3)
                ax.contourf(xx, yy, r, levels=[.5, 2], colors=[to_rgba(c, .2)]), ax.contour(xx, yy, r, levels=[.5], colors=[c], linewidths=2.5)
        elif style == "C":                                      # SVM boundary lines only
            ax.contour(xx, yy, reg, levels=np.arange(.5, 4), colors=[INK], linewidths=2, linestyles="solid")
        else:                                                   # density clouds, no SVM
            for i, c in enumerate(cols):
                d = cloud(i, .05)
                d /= d.max()
                for lv, al in ((.08, .13), (.3, .16), (.6, .2)):
                    ax.contourf(xx, yy, d, levels=[lv, 2], colors=[to_rgba(c, al)])
        for k, c in KINDS:
            ax.scatter(*p[y == k].T, s=150, color=c, edgecolor="white", lw=1.3, zorder=3)
        ax.set_xlim(-pad, 1.5 + pad), ax.set_ylim(-pad, .82 + pad), ax.axis("off"), fig.subplots_adjust(0, 0, 1, 1)
        done(fig, f"v10_tsne_{style}.pdf")


def pct(ax, ticks, which="y"):
    getattr(ax, f"set_{which}ticks")(ticks, [f"{t} %" for t in ticks])


def charts():
    S = json.loads((mf.EXP / "2026-12-25_winclip-defect-memory-fusion/summary.json").read_text())
    T = json.loads((mf.EXP / "2026-12-25_inference-time/timing.json").read_text())["mean_of_medians_ms"]
    L = [("clip+_full", "WinCLIP+", CLIP), ("dino", "DINOv2", DINO), ("dino_def0.25", "DINOv2 + 4 defect images", DEF)]
    v = lambda kind, k, n, m="image_auroc": S[kind][k][n][m]["mean"]
    box = dict(left=.265, right=.985, bottom=.15, top=.88)

    def title(x, t):
        x.figure.text(.53, .985, t, fontsize=19, fontweight="bold", color=INK, ha="center", va="top"), x.tick_params(labelsize=17)
    for kind, t, lim, ticks in (("mvtec", "Detection, MVTec AD", (93, 100), [94, 96, 98, 100]), ("ad2", "Detection, MVTec AD 2", (61, 75), [62, 66, 70, 74])):
        fig, (x,) = axes(88, 82, **box)
        ends = []
        for n, _, c in L:
            ys = [v(kind, k, n) for k in ("1", "4", "16")]
            x.plot([0, 1, 2], ys, "-o", color=c, lw=4, ms=11), ends.append([ys[-1], c])
        gap, last = (lim[1] - lim[0]) * .1, -1e9
        for e, c in sorted(ends):
            last = max(e, last + gap)
            x.text(2.13, last, f"{e:.1f}", fontsize=18, fontweight="bold", color=c, va="center")
        x.set_xticks([0, 1, 2], ["1-shot", "4-shot", "16-shot"]), x.set_xlim(-.2, 2.62), x.set_ylim(*lim), pct(x, ticks), title(x, t), x.set_ylabel("Image AUROC", fontsize=17, color=INK, labelpad=1)
        done(fig, f"v10_auroc_{kind}.pdf")
    fig, (x,) = axes(82, 82, **{**box, "left": .31})
    for i, kind in enumerate(("mvtec", "ad2")):
        for j, (n, _, c) in enumerate(L):
            a = v(kind, "16", n, "seg_AUPRO@0.3")
            x.bar(i + (j - 1) * .28, a, .25, color=c), x.text(i + (j - 1) * .28, a + 1.5, f"{a:.0f}", ha="center", fontsize=17, fontweight="bold", color=INK)
    x.set_xticks([0, 1], ["MVTec AD", "MVTec AD 2"]), x.set_ylim(0, 108), pct(x, [0, 25, 50, 75, 100]), title(x, "Localization, 16-shot"), x.set_ylabel("AU-PRO", fontsize=17, color=INK, labelpad=1), x.tick_params(axis="x", labelsize=15)
    done(fig, "v10_aupro.pdf")
    fig, (x,) = axes(118, 82, **{**box, "bottom": .25, "left": .2, "right": .97})
    P = [(T["winclip_0"], v("mvtec", "1", "text_full"), CLIP, "WinCLIP 0-shot"), (T["winclip+_1"], v("mvtec", "1", "clip+_full"), CLIP, "WinCLIP+ 1-shot"),
         (T["winclip+_16"], v("mvtec", "16", "clip+_full"), CLIP, "WinCLIP+ 16-shot"), (T["dino_1"], v("mvtec", "1", "dino"), DINO, "1-shot"),
         (T["dino_16"], v("mvtec", "16", "dino"), DINO, "16-shot"), (T["dino_def_16"], v("mvtec", "16", "dino_def0.25"), DEF, "16-shot + 4 defects")]
    right = max(q[0] for q in P)
    for t, a, c, lab in P:
        x.scatter(t, a, s=230, color=c, zorder=3)
        clip = c == CLIP or lab == "1-shot"                    # label on the left of the dot
        x.text(t + (-.05 if clip else .05) * right, a + {"16-shot": -.6, "16-shot + 4 defects": .55}.get(lab, 0), lab, fontsize=16, color=INK, ha="right" if clip else "left", va="center", linespacing=1)
    x.text(P[3][0] - .05 * right, P[3][1] - .55, "DINOv2", fontsize=17, fontweight="bold", color=DINO, ha="right", va="top")
    x.set_xlim(-.05 * right, right * 1.12), x.set_xticks([0, 200, 400]), x.set_ylim(89, 100.6), pct(x, [90, 95, 100]), title(x, "Performance vs speed")
    x.set_xlabel("Time per image (ms)", fontsize=17, color=INK), x.set_ylabel("Image AUROC", fontsize=17, color=INK, labelpad=0)
    done(fig, "v10_speed.pdf")

    # Paper, one-shot, as published: one file per panel colour
    for theme, fg in (("dark", "white"), ("light", INK)):
        fig, (x,) = axes(140, 46, left=.36, right=1, bottom=0, top=1)
        for i, (n, a, c) in enumerate([("PatchCore", 83.4, GREY), ("WinCLIP+", 93.1, CLIP), ("AnomalyDINO", 96.6, DINO)]):
            x.barh(-i, a, .66, color=c), x.text(a - 2, -i, f"{a} %", ha="right", va="center", fontsize=21, fontweight="bold", color=INK if c == GREY else "white")
            x.text(-2, -i, n, ha="right", va="center", fontsize=21, color=fg)
        x.axis("off"), x.set_xlim(0, 100), x.set_ylim(-2.4, .4)
        done(fig, f"v10_paper_{theme}.pdf")

    # SAM (EXP-009): held-out photos, mean IoU with the true defect
    fig, (x,) = axes(92, 76, left=.02, right=.98, bottom=.13, top=.82)
    for i, (n, a, b) in enumerate([("Average", 39.3, 47.9), ("Tile\n(best)", 22.9, 66.8), ("Transistor\n(worst)", 21.8, 14.0)]):
        for d, w, c in ((-.2, a, GREY), (.2, b, DEF)):
            x.bar(i + d, w, .37, color=c), x.text(i + d, w + 1.5, f"{w:.0f}", ha="center", fontsize=19, fontweight="bold", color=INK)
    x.bar(0, 0, color=GREY, label="Anomaly map"), x.bar(0, 0, color=DEF, label="With SAM"), x.grid(False), x.set_yticks([])
    x.legend(loc="lower center", bbox_to_anchor=(.5, .99), ncol=2, fontsize=17, frameon=False, handlelength=1, columnspacing=1)
    x.set_xticks(range(3), ["Average", "Tile", "Transistor"], fontsize=17), x.set_ylim(0, 74)
    done(fig, "v10_sam.pdf")

    # Distillation (EXP-013 scores, EXP-014 speeds), as time per image like the speed chart
    fig, (x,) = axes(186, 66, left=.16, right=.985, bottom=.29, top=.8)
    for n, a, cpu, gpu, c in [("DINOv2", 98.11, 2.3, 129.7, DINO), ("ResNet18", 86.39, 15.9, 481.7, CLIP), ("MobileNetV3", 80.92, 130.9, 1082.6, DEF)]:
        x.plot([1000 / gpu, 1000 / cpu], [a, a], color=c, lw=4, zorder=2), x.scatter(1000 / cpu, a, s=260, color=c, zorder=3), x.scatter(1000 / gpu, a, s=230, color=c, marker="s", zorder=3)
        up = n != "MobileNetV3"
        x.text(1000 / (cpu * gpu) ** .5, a + (1.1 if up else -1.4), n, color=c, fontsize=19, fontweight="bold", ha="center", va="bottom" if up else "top")
        for w, k, s in ((1000 / gpu, "right", .8), (1000 / cpu, "left", 1.25)):
            x.text(w * s, a, f"{w:.0f}", fontsize=18, color=INK, ha=k, va="center")
    x.scatter([], [], s=210, color="#5F5B6B", marker="s", label="GPU"), x.scatter([], [], s=230, color="#5F5B6B", label="CPU, 4 cores")
    x.legend(loc="lower center", bbox_to_anchor=(.5, .96), ncol=2, fontsize=18, frameon=False, handletextpad=.2)
    x.set_xscale("log"), x.set_xlim(.5, 900), x.set_ylim(74, 104), pct(x, [80, 90, 100]), x.set_xticks([1, 10, 100], ["1", "10", "100"]), x.minorticks_off()
    x.tick_params(labelsize=18), x.set_xlabel("Time per image (ms)", fontsize=18, color=INK), x.set_ylabel("Image AUROC", fontsize=18, color=INK)
    done(fig, "v10_distill.pdf")


if __name__ == "__main__":
    for f in font_manager.findSystemFonts([os.environ.get("FIRA_DIR", "/usr/share/texmf/fonts/opentype")]):
        if "FiraSans-" in f:
            font_manager.fontManager.addfont(f)
    plt.rcParams.update({"font.family": ["Fira Sans", "DejaVu Sans"], "pdf.fonttype": 3})
    for name in sys.argv[1:] or ["pipeline", "datasets", "tsne", "charts"]:
        globals()[name]()
