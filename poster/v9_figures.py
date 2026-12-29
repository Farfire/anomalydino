"""Charts of poster version 9 (its pictures are those of version 8). Usage: python poster/v9_figures.py"""
import json
import os

import matplotlib.pyplot as plt
from matplotlib import font_manager

import make_figures as mf
from v8_figures import BOTH, CLIP, DEF, DINO, INK, axes, done


def charts():
    # Shots (EXP-020, 448 px, 3 seeds, same test images for every line)
    S = json.loads((mf.EXP / "2026-12-25_winclip-defect-memory-fusion/summary.json").read_text())
    L = [("dino", "DINOv2", DINO), ("clip+_full", "WinCLIP+", CLIP), ("fuse_normal_w0.5", "DINOv2 + WinCLIP+", BOTH),
         ("fuse_def0.25_w0.5", "Both + 4 defect images", DEF)]
    fig, ax = axes(364, 74, 2, wspace=.11, left=.036, right=.995, bottom=.15, top=.74)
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
        gap, last = (lim[1] - lim[0]) * .165, -1e9
        for y, t2, c in ends:                                  # labels pushed apart, points stay exact
            last = max(y - gap * (.45 if len(ends) else 0), last + gap)
            x.text(3.12, last, t2, color=c, fontsize=21, fontweight="bold", va="center")
        x.set_xticks(range(4), ["0-shot", "1-shot", "4-shot", "16-shot"]), x.set_xlim(-.15, 3.45), x.set_ylim(*lim)
        x.set_title(t, fontsize=22, fontweight="bold", color=INK, pad=4)
    h, lab = ax[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, fontsize=20, frameon=False, bbox_to_anchor=(.5, 1.06), columnspacing=1.2, handletextpad=.5)
    done(fig, "v9_shots.pdf")

    # Distillation (EXP-013 scores, EXP-014 speeds; autoencoder score, trained on all normal images)
    D = [("DINOv2, 448 px", 98.11, 2.3, 129.7, DINO), ("DINOv2, 224 px", 96.11, 12.9, 271.9, "#F08C00"),
         ("ResNet18", 86.39, 15.9, 481.7, CLIP), ("MobileNetV3", 80.92, 130.9, 1082.6, DEF)]
    fig, (x,) = axes(176, 82, left=.115, right=.985, bottom=.235, top=.85)
    for n, y, c, g, col in D:
        x.plot([c, g], [y, y], color=col, lw=4, zorder=2)
        x.scatter(c, y, s=330, color=col, zorder=3), x.scatter(g, y, s=300, color=col, marker="s", zorder=3)
        up = n == "DINOv2, 448 px"
        x.text(26 if n == "ResNet18" else (c * g) ** .5, y + (.9 if up else -1.2), n, color=col, fontsize=20, fontweight="bold", ha="center", va="bottom" if up else "top")
        for v, k in ((c, "right"), (g, "left")):
            x.text(v * (.8 if k == "right" else 1.25), y + (.2 if v == 129.7 else 0), f"{v:.0f}", fontsize=19, color=INK, ha=k, va="bottom" if v == 129.7 else "center")
    x.scatter([], [], s=260, color="#5F5B6B", label="4 CPU cores"), x.scatter([], [], s=240, color="#5F5B6B", marker="s", label="GPU (1/7 of an A100)")
    x.legend(loc="lower center", bbox_to_anchor=(.5, .96), ncol=2, fontsize=19, frameon=False, handletextpad=.2)
    x.set_xscale("log"), x.set_xlim(1.1, 3300), x.set_ylim(75.5, 103), x.set_yticks([80, 90, 100]), x.set_xticks([1.5, 10, 100, 1000], ["", "10", "100", "1000"]), x.minorticks_off()
    x.set_xlabel("Images per second", fontsize=20, color=INK), x.set_ylabel("Image AUROC (%)", fontsize=20, color=INK, labelpad=2)
    done(fig, "v9_distill.pdf")


if __name__ == "__main__":
    for f in font_manager.findSystemFonts([os.environ.get("FIRA_DIR", "/usr/share/texmf/fonts/opentype")]):
        if "FiraSans-" in f:
            font_manager.fontManager.addfont(f)
    plt.rcParams.update({"font.family": ["Fira Sans", "DejaVu Sans"], "pdf.fonttype": 3})
    charts()
