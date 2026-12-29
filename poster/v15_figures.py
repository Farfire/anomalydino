"""Pictures and charts of poster version 15. Same environment variables as v8_figures.py.

Usage: python poster/v15_figures.py [method|maps|charts ...]
v15_maps.npz: seed-0 patch maps with 16 normal references, from EXP-002 and EXP-020's code.
"""
import json
import os
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from PIL import Image

import make_figures as mf
import v13_figures as v13
from v8_figures import CLIP, DEF, DINO, INK, axes, done
from v16_palette import METHOD_COLORS
from v10_figures import GREY, pct
from v13_figures import plain

FS, DOT = 18, "#5F5B6B"
WOOD = "wood/scratch/005"
SCREW = "screw/manipulated_front/001"


def method():
    v13.method("v15", lines=False)


def maps(attribution=False):
    """Render the wood comparison and robustness cases from saved patch distances."""
    src = json.loads((mf.REPO / "poster/v15_cases.json").read_text())

    def paint(m, lo, hi):
        return (mf.INFERNO(np.clip((m - lo) / (hi - lo), 0, 1))[..., :3] * 255).astype(np.uint8)

    def grid(values, size):
        return cv2.resize(values.astype(np.float32), size, interpolation=cv2.INTER_CUBIC)

    def mark_defect(image, mask, *, circle):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        color, thickness = ((255, 30, 30), 6) if attribution else ((72, 246, 255), 4)
        if circle:
            (x, y), radius = cv2.minEnclosingCircle(np.concatenate(contours))
            cv2.circle(image, (round(x), round(y)), round(radius) + 8, color, thickness, cv2.LINE_AA)
        else:
            cv2.drawContours(image, contours, -1, color, thickness, cv2.LINE_AA)
        return image

    with np.load(mf.REPO / "poster/v15_maps.npz") as z:
        for key in ("clip", "clipdef", "dino", "dinodef"):
            m = grid(z[f"{WOOD}|{key}"], (700, 700))
            lo, hi = np.percentile(m[m > 0], [15, 99.8])
            mf.save(f"v15_wood_map_{key}.jpg", paint(m, lo, hi))

        lighting = {}
        for key in src:
            photo = cv2.imread(str(mf.OUT / f"light_{key}_photo.jpg"))
            lighting[key] = grid(z[key], photo.shape[1::-1])
        screw = cv2.resize(mf.photo(SCREW), (700, 700), interpolation=cv2.INTER_AREA)
        screw_map = grid(z[f"{SCREW}|dino"], (700, 700))
        lo, hi = np.percentile(np.concatenate([m[m > 0] for m in [*lighting.values(), screw_map]]), [8, 99.6])
        for key, m in lighting.items():
            if attribution:
                photo = np.array(Image.open(mf.OUT / f"light_{key}_photo.jpg").convert("RGB"))
                category, light = key.split("_", 1)
                # The side light changes illumination only. The regular scene mask is registered to it.
                mask_light = "regular" if light == "shift_1" else light
                path = mf.ROOT / "results/ad2-lighting-samples" / f"{category}_gt_000_{mask_light}_mask.png"
                mask = np.array(Image.open(path).convert("L"))
                mask = cv2.resize(mask, photo.shape[1::-1], interpolation=cv2.INTER_NEAREST)
                mf.save(f"v16_{key}_photo.jpg", mark_defect(photo, mask, circle=category != "fabric"))
                mf.save(f"v16_{key}_map.jpg", paint(m, lo, hi))
                continue
            image = paint(m, lo, hi)
            if key in ("wallplugs_regular", "fabric_regular"):
                category = key.removesuffix("_regular")
                path = mf.ROOT / "results/ad2-lighting-samples" / f"{category}_gt_000_regular_mask.png"
                mask = np.array(Image.open(path).convert("L"))
                mask = cv2.resize(mask, image.shape[1::-1], interpolation=cv2.INTER_NEAREST)
                mark_defect(image, mask, circle=category == "wallplugs")
            mf.save(f"v15_{key}_map.jpg", image)

        center = (350, 350)
        rotate = cv2.getRotationMatrix2D(center, 35, .90)
        photo = cv2.warpAffine(screw, rotate, (700, 700), borderMode=cv2.BORDER_REFLECT)
        heatmap = cv2.warpAffine(screw_map, rotate, (700, 700))
        category, defect, index = SCREW.split("/")
        mask_path = mf.MVTEC / category / "ground_truth" / defect / f"{index}_mask.png"
        mask = np.array(Image.open(mask_path).convert("L"))
        mask = cv2.resize(mask, (700, 700), interpolation=cv2.INTER_NEAREST)
        mask = cv2.warpAffine(mask, rotate, (700, 700), flags=cv2.INTER_NEAREST)
        if attribution:
            mf.save("v16_screw_photo.jpg", mark_defect(photo, mask, circle=True)[227:478])
            mf.save("v16_screw_map.jpg", paint(heatmap, lo, hi)[227:478])
            return
        mf.save("v15_screw.jpg", photo[227:478])
        mf.save("v15_screw_map.jpg", mark_defect(paint(heatmap, lo, hi), mask, circle=True)[227:478])

    mf.save("v15_wood_test.jpg", cv2.resize(mf.photo(WOOD), (700, 700), interpolation=cv2.INTER_AREA))
    for kind, path in (("good_1", "train/good/000.png"), ("good_2", "train/good/001.png"),
                       ("crack", "test/crack/000.png"), ("glue_strip", "test/glue_strip/000.png")):
        image = np.array(Image.open(mf.MVTEC / "tile" / path).convert("RGB"))
        mf.save(f"v15_tile_{kind}.jpg", cv2.resize(image, (700, 700), interpolation=cv2.INTER_AREA))


def v16_maps():
    maps(attribution=True)


def new(w, h, left=33, bottom=12, top=13, right=2, fs=FS):
    return plain(w, h, fs, left=left / w, right=1 - right / w, bottom=bottom / h, top=1 - top / h)


def title(x, t, fs=FS):
    x.figure.text(.53, 1, t, fontsize=fs + 3, fontweight="bold", color=INK, ha="center", va="top")


def label(x, t="Image AUROC"):
    x.set_ylabel(t, fontsize=FS, color=INK, labelpad=6)


def charts(attribution=False):
    version = "v16" if attribution else "v15"
    clip, dino, defect = (METHOD_COLORS[k] for k in ("winclip", "dino", "dino_defects")) if attribution else (CLIP, DINO, DEF)
    baseline, sam = (dino, METHOD_COLORS["sam"]) if attribution else (GREY, DEF)
    resnet, mobilenet = (METHOD_COLORS["resnet"], METHOD_COLORS["mobilenet"]) if attribution else (CLIP, "#7048E8")
    S = json.loads((mf.EXP / "2026-12-25_winclip-defect-memory-fusion/summary.json").read_text())
    T = json.loads((mf.EXP / "2026-12-25_inference-time/timing.json").read_text())["mean_of_medians_ms"]
    L = [("clip+_full", clip), ("dino", dino), ("dino_def0.25", defect)]
    v = lambda kind, k, n, m="image_auroc": S[kind][k][n][m]["mean"]
    for kind, t, lim, ticks in (("mvtec", "Detection, MVTec AD", (93, 99.7), [94, 96, 98]), ("ad2", "Detection, MVTec AD 2", (61, 74.2), [62, 66, 70, 74])):
        fig, x = new(124, 88)
        ends = []
        for n, c in L:
            ys = [v(kind, k, n) for k in ("1", "4", "16")]
            x.plot([0, 1, 2], ys, "-o", color=c, lw=4.5, ms=13), ends.append((ys[-1], c))
        last = -1e9
        for e, c in sorted(ends):
            last = max(e, last + (lim[1] - lim[0]) * .115)
            x.text(2.12, last, f"{e:.1f}", fontsize=FS + 1, fontweight="bold", color=c, va="center")
        x.set_xticks([0, 1, 2], ["1-shot", "4-shot", "16-shot"]), x.set_xlim(-.15, 2.62), x.set_ylim(*lim), pct(x, ticks), title(x, t), label(x)
        done(fig, f"{version}_auroc_{kind}.pdf")
    fig, x = new(124, 88, left=4)
    for i, kind in enumerate(("mvtec", "ad2")):
        for j, (n, c) in enumerate(L):
            a = v(kind, "16", n, "seg_AUPRO@0.3")
            x.bar(i + (j - 1) * .28, a, .26, color=c), x.text(i + (j - 1) * .28, a + 1.5, f"{a:.0f}", ha="center", fontsize=FS + 1, fontweight="bold", color=INK)
    x.set_xticks([0, 1], ["MVTec AD", "MVTec AD 2"]), x.set_yticks([]), x.spines["left"].set_visible(False), x.set_ylim(0, 106), title(x, "Localization, 16-shot AU-PRO (%)")
    done(fig, f"{version}_aupro.pdf")

    fig, x = new(186, 100, bottom=21, top=3, right=5)
    P = [("winclip_0", "1", "text_full", clip, "WinCLIP 0-shot (text only)", -14, 0, "right"), ("winclip+_1", "1", "clip+_full", clip, "WinCLIP+ 1-shot", -14, 0, "right"),
         ("winclip+_16", "16", "clip+_full", clip, "WinCLIP+ 16-shot", -14, 0, "right"), ("dino_1", "1", "dino", dino, "DINOv2 1-shot", 0, -1, "center"),
         ("dino_16", "16", "dino", dino, "DINOv2 16-shot", 13, -.35, "left"), ("dino_def_16", "16", "dino_def0.25", defect, "DINOv2 16-shot + 4 defect images", 13, .4, "left")]
    for t, k, n, c, lab, dx, dy, ha in P:
        a = v("mvtec", k, n)
        x.scatter(T[t], a, s=300, color=c, zorder=3), x.text(T[t] + dx, a + dy, lab, fontsize=FS - 1, color=c, fontweight="bold", ha=ha, va="center")
    x.set_xlim(0, 410), x.set_xticks([0, 100, 200, 300, 400]), x.set_ylim(89, 100), pct(x, [90, 95, 100])
    x.set_xlabel("Total time per image on GPU (ms), MVTec AD", fontsize=FS, color=INK), label(x)
    done(fig, f"{version}_speed.pdf")

    w, h, fs = 76, 57, 14
    fig, x = plain(w, h, fs, left=.01, right=.99, bottom=9 / h, top=1 - 10 / h)
    for i, (a, b) in enumerate([(39.3, 47.9), (22.9, 66.8), (21.8, 14.0)]):
        for d, s, c in ((-.2, a, baseline), (.2, b, sam)):
            x.bar(i + d, s, .38, color=c), x.text(i + d, s + 1.5, f"{s:.0f} %", ha="center", fontsize=fs - 1, fontweight="bold", color=INK)
    x.bar(0, 0, color=baseline, label="Anomaly map"), x.bar(0, 0, color=sam, label="With SAM"), x.set_yticks([]), x.spines["left"].set_visible(False)
    x.legend(loc="lower center", bbox_to_anchor=(.5, .93), ncol=2, fontsize=fs, frameon=False, handlelength=1, columnspacing=1.2)
    x.set_xticks(range(3), ["Average", "Tile", "Transistor"]), x.set_ylim(0, 78), x.set_xlim(-.55, 2.55)
    done(fig, f"{version}_sam.pdf")

    fig, x = new(186, 84, bottom=21, top=11, left=33, right=3)
    for n, a, cpu, gpu, c in [("DINOv2 (teacher, 43 MB)", 98.11, 2.3, 129.7, dino), ("ResNet18 (student, 4.4 MB)", 86.39, 15.9, 481.7, resnet), ("MobileNetV3 (student, 0.8 MB)", 80.92, 130.9, 1082.6, mobilenet)]:
        x.plot([1000 / gpu, 1000 / cpu], [a, a], color=c, lw=4.5, zorder=2), x.scatter(1000 / cpu, a, s=320, color=c, zorder=3), x.scatter(1000 / gpu, a, s=290, color=c, marker="s", zorder=3)
        small = n.startswith("Mob")
        x.text(.75 if small else 1000 / (cpu * gpu) ** .5, a + (-1.2 if small else 1.7), n, color=c, fontsize=FS, fontweight="bold", ha="left" if small else "center", va="top" if small else "bottom")
        for t, k, s in ((1000 / gpu, "right", .78), (1000 / cpu, "left", 1.28)):
            x.text(t * s, a, f"{t:.0f}", fontsize=FS, color=INK, ha=k, va="center")
    x.scatter([], [], s=260, color=DOT, marker="s", label="GPU (1/7 of an A100)"), x.scatter([], [], s=290, color=DOT, label="CPU (4 cores)")
    x.legend(loc="lower center", bbox_to_anchor=(.47, .97), ncol=2, fontsize=FS, frameon=False, handletextpad=.2)
    x.set_xscale("log"), x.set_xlim(.5, 1000), x.set_ylim(74, 104), pct(x, [80, 90, 100]), x.set_xticks([1, 10, 100], ["1", "10", "100"]), x.minorticks_off()
    x.set_xlabel("Model time per image (ms), MVTec AD", fontsize=FS, color=INK), label(x)
    done(fig, f"{version}_distill.pdf")



def v16_charts():
    charts(attribution=True)
    fig, (x,) = axes(140, 46, left=.36, right=1, bottom=0, top=1)
    for i, (name, value, key) in enumerate((
        ("PatchCore", 83.4, "patchcore"), ("WinCLIP+", 93.1, "winclip"), ("AnomalyDINO", 96.6, "dino"),
    )):
        x.barh(-i, value, .66, color=METHOD_COLORS[key])
        x.text(value - 2, -i, f"{value} %", ha="right", va="center", fontsize=21, fontweight="bold", color="white")
        x.text(-2, -i, name, ha="right", va="center", fontsize=21, color="white")
    x.axis("off"), x.set_xlim(0, 100), x.set_ylim(-2.4, .4)
    done(fig, "v16_paper_dark.pdf")


if __name__ == "__main__":
    for f in font_manager.findSystemFonts([os.environ.get("FIRA_DIR", "/usr/share/texmf/fonts/opentype")]):
        if "FiraSans-" in f:
            font_manager.fontManager.addfont(f)
    plt.rcParams.update({"font.family": ["Fira Sans", "DejaVu Sans"], "pdf.fonttype": 3})
    for name in sys.argv[1:] or ["method", "maps", "charts"]:
        globals()[name]()
