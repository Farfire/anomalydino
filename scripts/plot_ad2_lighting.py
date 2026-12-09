"""Figures for the MVTec AD 2 lighting conditions (EXP-002).
1. ad2_lighting_grid.jpg: the same normal test scene of every category under every lighting condition (real images,
   downscaled thumbnails pulled from the DGX into results/ad2-lighting-samples/).
2. ad2_lighting_setups.png: schematic side view of the light setup per category, drawn from Table VI and Section III-E
   of the MVTec AD 2 paper (arXiv 2503.21622). The paper names the lights but not the spotlight positions, so the
   spotlight positions are illustrative.
Also prints mean brightness and red/blue ratio per condition (thumbnails of the normal scenes).
Usage: python scripts/plot_ad2_lighting.py results/ad2-lighting-samples experiments/2026-12-09_mvtec-ad2-shots-lighting"""
import glob
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle, Ellipse

src, out = sys.argv[1:3]
CATS = ["can", "fabric", "fruit_jelly", "rice", "sheet_metal", "vial", "wallplugs", "walnuts"]
LIGHTS = ["regular", "overexposed", "underexposed", "shift_1", "shift_2", "shift_3", "shift_4"]

# 1. image grid
fig, ax = plt.subplots(len(CATS), len(LIGHTS), figsize=(17, 19))
stats = {}
for i, c in enumerate(CATS):
    for j, l in enumerate(LIGHTS):
        a = ax[i, j]
        a.set_xticks([]); a.set_yticks([])
        f = glob.glob(f"{src}/{c}_good_*_{l}.jpg")
        if f:
            im = plt.imread(f[0])
            a.imshow(im)
            px = im.reshape(-1, 3).astype(float)
            stats[(c, l)] = (px.mean(), px[:, 0].mean() / max(px[:, 2].mean(), 1))
        else:
            a.text(0.5, 0.5, "not in dataset", ha="center", va="center", color="grey", transform=a.transAxes)
            for s in a.spines.values():
                s.set_visible(False)
        if i == 0:
            a.set_title(l, fontsize=14)
        if j == 0:
            a.set_ylabel(c, fontsize=14)
fig.suptitle("MVTec AD 2 test_public: the same normal scene under each lighting condition (real images)", fontsize=16)
fig.tight_layout(rect=(0, 0, 1, 0.98))
fig.savefig(f"{out}/ad2_lighting_grid.jpg", dpi=70, pil_kwargs={"quality": 85})

print("category | " + " | ".join(LIGHTS))
for c in CATS:
    print(c, " | ".join(f"{stats[(c, l)][0]:.0f} ({stats[(c, l)][1]:.2f})" if (c, l) in stats else "-" for l in LIGHTS))

# 2. light setup schematic (side view). Lights per condition from Table VI of the paper.
SETUP = {  # main light kind, position; lights on for regular/over/under, shift_1, shift_2, shift_3
    "can": ("bar light B above", "top", ["B", "B+S1", "B+S2", "B+S1+S2"]),
    "fabric": ("flat light F above", "top", ["F", "F+S1", "F+S2", "F+S1+S2"]),
    "fruit_jelly": ("flat back light F below", "back", ["F+S1", "F+S1+S2", "-", "-"]),
    "rice": ("flat light F above", "top", ["F", "F+S1", "F+S2", "F+S1+S2"]),
    "sheet_metal": ("ring light R1, low angle (dark field)", "ring", ["R1", "R2", "R2", "R2"]),
    "vial": ("flat back light F behind", "back", ["F", "F+S1", "F+S2", "F+S3"]),
    "wallplugs": ("flat light F above", "top", ["F", "F+S1", "F+S2", "F+S1+S2"]),
    "walnuts": ("flat light F above", "top", ["F", "F+S1", "F+S2", "F+S1+S2"]),
}
fig, axs = plt.subplots(2, 4, figsize=(18, 9.5))
for a, c in zip(axs.ravel(), CATS):
    main, kind, cond = SETUP[c]
    a.set_xlim(0, 10); a.set_ylim(0, 10); a.set_aspect("equal"); a.axis("off")
    a.set_title(c, fontsize=14, fontweight="bold")
    a.add_patch(Rectangle((4.4, 8.4), 1.2, 1.0, color="0.2"))  # camera
    a.add_patch(Rectangle((4.7, 8.0), 0.6, 0.4, color="0.4"))
    a.text(6.0, 8.9, "camera", fontsize=10)
    a.add_patch(Rectangle((3.6, 3.0), 2.8, 0.6, color="#8c6d46"))  # object on support
    a.text(5.0, 2.4, "object", ha="center", fontsize=10)
    if kind == "top":
        a.add_patch(Rectangle((2.0, 6.6), 6.0, 0.35, color="#f2c200"))
        a.add_patch(FancyArrowPatch((5, 6.5), (5, 3.8), arrowstyle="-|>", mutation_scale=18, color="#f2c200"))
    elif kind == "back":
        a.add_patch(Rectangle((2.6, 1.3), 4.8, 0.35, color="#f2c200"))
        a.add_patch(FancyArrowPatch((5, 1.8), (5, 2.9), arrowstyle="-|>", mutation_scale=18, color="#f2c200"))
    else:  # ring light low angle: light grazes the surface
        for x0, x1 in [(1.0, 3.5), (9.0, 6.5)]:
            a.add_patch(Ellipse((x0, 4.3), 0.7, 0.4, color="#f2c200"))
            a.add_patch(FancyArrowPatch((x0, 4.2), (x1, 3.65), arrowstyle="-|>", mutation_scale=16, color="#f2c200"))
        a.add_patch(Ellipse((1.6, 7.0), 0.7, 0.4, color="#ff7f0e"))
        a.add_patch(FancyArrowPatch((1.8, 6.8), (3.9, 3.7), arrowstyle="-|>", mutation_scale=16, color="#ff7f0e", ls="--"))
        a.text(0.2, 7.4, "R2 (steeper)", fontsize=9, color="#ff7f0e")
    a.text(5.0, 7.2 if kind == "top" else 5.0, main, ha="center", fontsize=9.5)
    spots = sorted({s for x in cond for s in x.split("+") if s.startswith("S")})
    for k, s in enumerate(spots):  # illustrative positions: not given in the paper
        x, y = [(0.8, 5.6), (9.2, 5.6), (8.6, 7.6)][k]
        a.add_patch(Rectangle((x - 0.35, y - 0.25), 0.7, 0.5, color="#d62728"))
        a.add_patch(FancyArrowPatch((x, y - 0.3), (5 + (x - 5) * 0.25, 3.7), arrowstyle="-|>", mutation_scale=14,
                                    color="#d62728", ls=":"))
        a.text(x, y + 0.4, s, ha="center", color="#d62728", fontsize=10, fontweight="bold")
    a.text(5.0, 0.2, "regular/over/under: " + cond[0] + "\nshift_1: " + cond[1] + "   shift_2: " + cond[2]
           + "   shift_3: " + cond[3], ha="center", va="bottom", fontsize=8.5, family="monospace")
fig.suptitle("Light setups of MVTec AD 2 (schematic side view, from Table VI of the paper). Yellow = regular light, "
             "red = extra spotlights (positions illustrative, not given in the paper)", fontsize=13)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(f"{out}/ad2_lighting_setups.png", dpi=80)
