"""Pictures and charts of poster versions 13 and 14. Same environment variables as v8_figures.py.

Usage: python poster/v13_figures.py [method|charts ...]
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
from v8_figures import CLIP, DEF, DINO, INK, axes, done
from v10_figures import GREEN, GREY, pct

KEY, PHOTO, N = "hazelnut/crack/014", 1008, 48
DOT = "#5F5B6B"


def method(tag="v13", lines=True):
    """One hazelnut through the whole method: 672 px, one reference with 8 rotations, distances saved by the official code (EXP-001). lines: grid and top 1 % outline."""
    import torch
    import torch.nn.functional as F
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", skip_validation=True, verbose=False).eval()
    cat, defect, num = KEY.split("/")
    test, ref = mf.photo(KEY), read(sorted((mf.MVTEC / cat / "train/good").glob("*.png"))[0])
    dist = np.load(mf.MAPS / cat / "test" / defect / f"{num}.npy").astype(np.float32)
    print("saved distances", dist.shape, round(float(dist.max()), 3))

    def embed(im):
        x = (cv2.resize(im, (672, 672), interpolation=cv2.INTER_AREA) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        with torch.no_grad():
            return F.normalize(model.forward_features(torch.tensor(x).permute(2, 0, 1)[None].float())["x_norm_patchtokens"][0], dim=1)

    def turn(im, a):
        h, w = im.shape[:2]
        return cv2.warpAffine(im, cv2.getRotationMatrix2D((w / 2, h / 2), a, 1), (w, h), borderMode=cv2.BORDER_REFLECT)
    q, vals, idxs = embed(test), [], []
    for a in range(0, 360, 45):
        v, i = (q @ embed(turn(ref, a)).T).max(1)
        vals.append(v), idxs.append(i)
    vals, idxs = torch.stack(vals).numpy(), torch.stack(idxs).numpy()
    rot, mine = vals.argmax(0), 1 - vals.max(0)

    def in_photo(k):
        """Centre (0 to 1) in the reference photo of the nearest neighbor of test patch k, found in a rotated copy."""
        h, w = ref.shape[:2]
        j, m = idxs[rot[k], k], cv2.invertAffineTransform(cv2.getRotationMatrix2D((w / 2, h / 2), float(rot[k] * 45), 1))
        return m @ [(j % N + .5) / N * w, (j // N + .5) / N * h, 1] / [w, h]
    flat = dist.reshape(-1) if dist.shape == (N, N) else cv2.resize(dist, (N, N), interpolation=cv2.INTER_AREA).reshape(-1)
    fg = flat > 0
    print("correlation of my distances with the saved ones", round(float(np.corrcoef(mine[fg], flat[fg])[0, 1]), 3), "mean gap", round(float(np.abs(mine - flat)[fg].mean()), 3))
    top = np.argsort(-flat)[:int(N * N * .01)]
    k_bad = int(top[0])
    good = [k for k in np.flatnonzero(fg) if 14 < k // N < 34 and 12 < k % N < 26]
    k_good = int(min(good, key=lambda k: flat[k]))
    score = lambda d: float(np.sort(d.reshape(-1))[-max(1, int(d.size * .01)):].mean())
    normals = [score(np.load(f)) for f in sorted((mf.MAPS / cat / "test/good").glob("*.npy"))]
    out = {"image_score": score(dist), "normal_scores_mean": float(np.mean(normals)), "normal_scores_max": float(np.max(normals)),
           **{n: {"distance": float(flat[k]), "cosine": 1 - float(flat[k]), "my_distance": float(mine[k]), "rotation": int(rot[k] * 45)} for n, k in (("bad", k_bad), ("good", k_good))}}
    print(json.dumps(out, indent=1))
    (mf.REPO / "poster/v13_method.json").write_text(json.dumps(out, indent=1) + "\n")
    a, b = (cv2.resize(im, (PHOTO, PHOTO), interpolation=cv2.INTER_AREA) for im in (test, ref))
    clean = {"test": a.copy(), "ref": b.copy()}
    for im in (a, b) if lines else ():                            # 12 x 12 cells drawn, 48 x 48 in reality
        layer = im.copy()
        for v in np.linspace(0, PHOTO, 13).astype(int):
            cv2.line(layer, (v, 0), (v, PHOTO), (205, 205, 210), 4), cv2.line(layer, (0, v), (PHOTO, v), (205, 205, 210), 4)
        cv2.addWeighted(layer, .6, im, .4, 0, im)
    for name, k, c in (("bad", k_bad, RED), ("good", k_good, GREEN)):
        for side, im, at in (("test", a, ((k % N + .5) / N, (k // N + .5) / N)), ("ref", b, in_photo(k))):
            x, y = (int(v * PHOTO) for v in at)
            cv2.rectangle(im, (x - 42, y - 42), (x + 42, y + 42), c, 13)
            r = 63
            x, y = (int(np.clip(v, r, PHOTO - r)) for v in (x, y))
            z = cv2.resize(clean[side][y - r:y + r, x - r:x + r], (400, 400), interpolation=cv2.INTER_CUBIC)
            mf.save(f"{tag}_patch_{name}_{side}.jpg", cv2.copyMakeBorder(z, 22, 22, 22, 22, cv2.BORDER_CONSTANT, value=c))
    mf.save(f"{tag}_test.jpg", a), mf.save(f"{tag}_ref.jpg", b)
    lo, hi = 0, np.percentile(flat, 99.8)
    g = (mf.INFERNO(np.clip((flat.reshape(N, N) - lo) / (hi - lo), 0, 1))[..., :3] * 255).astype(np.uint8)
    g = cv2.resize(g, (N * 21, N * 21), interpolation=cv2.INTER_NEAREST)
    m = np.zeros(N * N, np.uint8)
    m[top] = 1
    m = cv2.resize(m.reshape(N, N), (N * 21, N * 21), interpolation=cv2.INTER_NEAREST)
    if lines:
        cv2.drawContours(g, cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, (90, 230, 255), 7)
    mf.save(f"{tag}_dist.jpg", g)


def plain(w, h, fs=18, **box):
    """Axes without background grid, with a light base line."""
    fig, (x,) = axes(w, h, **box)
    x.grid(False), x.spines["bottom"].set_visible(True), x.spines["left"].set_visible(True)
    for s in ("bottom", "left"):
        x.spines[s].set_color("#B9B5C3"), x.spines[s].set_linewidth(1.4)
    x.tick_params(labelsize=fs)
    return fig, x


def chart_set(tag, w3, h3, wp, hp, wd, hd, fs):
    """tag: version. w3, h3: score charts. wp, hp: speed chart. wd, hd: distillation chart. fs: font size (sizes in mm, printed 1:1)."""
    S = json.loads((mf.EXP / "2026-12-25_winclip-defect-memory-fusion/summary.json").read_text())
    T = json.loads((mf.EXP / "2026-12-25_inference-time/timing.json").read_text())["mean_of_medians_ms"]
    L = [("clip+_full", CLIP), ("dino", DINO), ("dino_def0.25", DEF)]
    v = lambda kind, k, n, m="image_auroc": S[kind][k][n][m]["mean"]
    mm = lambda a, b: a / b                                       # margins given in mm

    def new(w, h, left=33 if fs == 19 else 30, bottom=12, top=13, right=2):
        return plain(w, h, fs, left=mm(left, w), right=1 - mm(right, w), bottom=mm(bottom, h), top=1 - mm(top, h))

    def title(x, t):
        x.figure.text(.53, 1, t, fontsize=fs + 3, fontweight="bold", color=INK, ha="center", va="top")

    def label(x, t):
        x.set_ylabel(t, fontsize=fs, color=INK, labelpad=6)
    for kind, t, lim, ticks in (("mvtec", "Detection, MVTec AD", (93, 99.7), [94, 96, 98]), ("ad2", "Detection, MVTec AD 2", (61, 74.2), [62, 66, 70, 74])):
        fig, x = new(w3, h3)
        ends = []
        for n, c in L:
            ys = [v(kind, k, n) for k in ("1", "4", "16")]
            x.plot([0, 1, 2], ys, "-o", color=c, lw=4.5, ms=13), ends.append((ys[-1], c))
        gap, last = (lim[1] - lim[0]) * .125, -1e9
        for e, c in sorted(ends):
            last = max(e, last + gap)
            x.text(2.12, last, f"{e:.1f}", fontsize=fs + 1, fontweight="bold", color=c, va="center")
        x.set_xticks([0, 1, 2], ["1-shot", "4-shot", "16-shot"]), x.set_xlim(-.15, 2.62), x.set_ylim(*lim), pct(x, ticks), title(x, t), label(x, "Image AUROC")
        done(fig, f"{tag}_auroc_{kind}.pdf")
    fig, x = new(w3, h3, left=6)
    for i, kind in enumerate(("mvtec", "ad2")):
        for j, (n, c) in enumerate(L):
            a = v(kind, "16", n, "seg_AUPRO@0.3")
            x.bar(i + (j - 1) * .28, a, .26, color=c), x.text(i + (j - 1) * .28, a + 1.5, f"{a:.0f}", ha="center", fontsize=fs + 1, fontweight="bold", color=INK)
    x.set_xticks([0, 1], ["MVTec AD", "MVTec AD 2"]), x.set_yticks([]), x.spines["left"].set_visible(False), x.set_ylim(0, 106), title(x, "Localization, AU-PRO (%)")
    done(fig, f"{tag}_aupro.pdf")

    fig, x = new(wp, hp, bottom=21, top=13 if tag == "v14" else 3, right=5)
    P = [("winclip_0", "1", "text_full", CLIP, "0-shot"), ("winclip+_1", "1", "clip+_full", CLIP, "1-shot"), ("winclip+_16", "16", "clip+_full", CLIP, "16-shot"),
         ("dino_1", "1", "dino", DINO, "1-shot"), ("dino_16", "16", "dino", DINO, "16-shot"), ("dino_def_16", "16", "dino_def0.25", DEF, "16-shot + 4 defects" if tag == "v13" else "+ 4 defects")]
    for t, k, n, c, lab in P:
        a, clip = v("mvtec", k, n), c == CLIP
        if t == "dino_1":
            x.scatter(T[t], a, s=300, color=c, zorder=3), x.text(T[t], a - .75, lab, fontsize=fs - 1, color=c, fontweight="bold", ha="center", va="top")
            continue
        x.scatter(T[t], a, s=300, color=c, zorder=3)
        x.text(T[t] + (-1 if clip else 1) * 2300 / wp, a + {DINO: -.3, DEF: .35}.get(c, 0) * (k == "16"), lab, fontsize=fs - 1, color=c, fontweight="bold", ha="right" if clip else "left", va="center")
    x.set_xlim(0, 410), x.set_xticks([0, 100, 200, 300, 400]), x.set_ylim(89, 100), pct(x, [90, 95, 100])
    x.set_xlabel("Total time per image (ms)" if tag == "v13" else "Total time (ms)", fontsize=fs, color=INK), label(x, "Image AUROC")
    if tag == "v14":
        title(x, "Performance vs speed")
    done(fig, f"{tag}_speed.pdf")

    # SAM (EXP-009): held-out photos, mean IoU with the true defect
    (w, h), fs = ((104, 62), 16) if tag == "v13" else ((188, 66), 18)
    fig, x = plain(w, h, fs, left=.01, right=.99, bottom=mm(11, h), top=1 - mm(11, h))
    for i, (a, b) in enumerate([(39.3, 47.9), (22.9, 66.8), (21.8, 14.0)]):
        for d, s, c in ((-.2, a, GREY), (.2, b, DEF)):
            x.bar(i + d, s, .38, color=c), x.text(i + d, s + 1.5, f"{s:.0f} %", ha="center", fontsize=fs, fontweight="bold", color=INK)
    x.bar(0, 0, color=GREY, label="Anomaly map"), x.bar(0, 0, color=DEF, label="With SAM"), x.set_yticks([]), x.spines["left"].set_visible(False)
    x.legend(loc="lower center", bbox_to_anchor=(.5, .93), ncol=2, fontsize=fs, frameon=False, handlelength=1, columnspacing=1.2)
    x.set_xticks(range(3), ["Average", "Tile", "Transistor"]), x.set_ylim(0, 78), x.set_xlim(-.55, 2.55)
    done(fig, f"{tag}_sam.pdf")

    # Distillation (EXP-013 scores, EXP-014 speeds)
    fs = 19 if tag == "v13" else 17
    fig, x = new(wd, hd, bottom=21, top=11, left=29, right=3)
    for n, a, cpu, gpu, c in [("DINOv2", 98.11, 2.3, 129.7, DINO), ("ResNet18", 86.39, 15.9, 481.7, CLIP), ("MobileNetV3", 80.92, 130.9, 1082.6, "#7048E8")]:
        x.plot([1000 / gpu, 1000 / cpu], [a, a], color=c, lw=4.5, zorder=2), x.scatter(1000 / cpu, a, s=320, color=c, zorder=3), x.scatter(1000 / gpu, a, s=290, color=c, marker="s", zorder=3)
        x.text(1000 / (cpu * gpu) ** .5, a + (-1 if n == "MobileNetV3" else 1), n, color=c, fontsize=fs + 1, fontweight="bold", ha="center", va="top" if n == "MobileNetV3" else "bottom")
        for t, k, s in ((1000 / gpu, "right", .78), (1000 / cpu, "left", 1.28)):
            x.text(t * s, a, f"{t:.0f}", fontsize=fs, color=INK, ha=k, va="center")
    x.scatter([], [], s=260, color=DOT, marker="s", label="GPU"), x.scatter([], [], s=290, color=DOT, label="CPU, 4 cores")
    x.legend(loc="lower center", bbox_to_anchor=(.5, .97), ncol=2, fontsize=fs, frameon=False, handletextpad=.2)
    x.set_xscale("log"), x.set_xlim(.5, 1000), x.set_ylim(75, 103), pct(x, [80, 90, 100]), x.set_xticks([1, 10, 100], ["1", "10", "100"]), x.minorticks_off()
    x.set_xlabel("Model time per image (ms)", fontsize=fs, color=INK), label(x, "Image AUROC")
    done(fig, f"{tag}_distill.pdf")


def charts():
    chart_set("v13", 124, 84, 186, 80, 186, 80, 19)
    chart_set("v14", 89, 92, 89, 92, 180, 88, 17)


if __name__ == "__main__":
    for f in font_manager.findSystemFonts([os.environ.get("FIRA_DIR", "/usr/share/texmf/fonts/opentype")]):
        if "FiraSans-" in f:
            font_manager.fontManager.addfont(f)
    plt.rcParams.update({"font.family": ["Fira Sans", "DejaVu Sans"], "pdf.fonttype": 3})
    for name in sys.argv[1:] or ["method", "charts"]:
        globals()[name]()
