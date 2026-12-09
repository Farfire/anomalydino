"""Summarize the MVTec AD 2 work-queue results (results/ad2-night/done/*.json, one JSON per model x shots x seed x
object) into Markdown tables and two figures. Metrics: image AUROC, AU-PRO at FPR limit 0.30 (ours so far) and 0.05
(MVTec AD 2 benchmark limit), pixel AUROC. For each seed, average over categories; then mean ± std over seeds.
Usage: .venv/bin/python scripts/summarize_ad2_night.py results/ad2-night/done <out_dir>"""
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

src, out = sys.argv[1], Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
R = [json.load(open(f)) for f in glob.glob(f"{src}/*.json")]
for r in R:
    r["cat"], r["light"] = r["object"].split("__")
    r.setdefault("preprocess", "agnostic")
    r.setdefault("resolution", 512 if r["model"].startswith("dinov3") else 448)
DEFAULT_RES = lambda r: r["resolution"] == (512 if r["model"].startswith("dinov3") else 448)
NOROT = [r for r in R if r["preprocess"] != "agnostic"]  # rotation augmentation off (all-image setting + control)
HIRES = [r for r in R if r["preprocess"] == "agnostic" and not DEFAULT_RES(r)]  # resolution study
R = [r for r in R if r["preprocess"] == "agnostic" and DEFAULT_RES(r)]
LIGHTS = ["regular", "overexposed", "underexposed", "shift_1", "shift_2", "shift_3", "shift_4"]
MET = [("classification_AUROC", "Image AUROC"), ("seg_AUPRO@0.3", "AU-PRO 30%"), ("seg_AUPRO@0.05", "AU-PRO 5%"),
       ("seg_AUROC", "Pixel AUROC")]
SHOT = lambda s: "all" if s >= 1000 else str(s)


def sel(model, shots, light):
    return [r for r in R if r["model"] == model and r["shots"] == shots and r["light"] == light]


def per_seed(rows, key, cats=None):
    """{seed: mean over categories} for seeds that have every category of this lighting."""
    want = cats or {r["cat"] for r in R if r["light"] == rows[0]["light"]} if rows else set()
    by = defaultdict(dict)
    for r in rows:
        by[r["seed"]][r["cat"]] = 100 * r[key]
    return {s: np.mean(list(v.values())) for s, v in by.items() if set(v) >= want}


def ms(vals):
    v = list(vals)
    if not v:
        return "n/a"
    return f"{np.mean(v):.1f} ± {np.std(v):.1f} (n={len(v)})" if len(v) > 1 else f"{v[0]:.1f} (n=1)"


L = []
shots_v2 = sorted({r["shots"] for r in R if r["model"] == "dinov2_vits14"})
L += ["## Normal light, DINOv2-S/14 448 px: effect of the number of reference images",
      "Mean over the 8 categories per seed, then mean ± std over seeds (n = seeds).", "",
      "| References | " + " | ".join(m[1] for m in MET) + " | s/image |", "|---" * (len(MET) + 2) + "|"]
for s in shots_v2:
    rows = sel("dinov2_vits14", s, "regular")
    t = [r["sec_per_image"] for r in rows if r["kind"] == "run"]
    L.append(f"| {SHOT(s)} | " + " | ".join(ms(per_seed(rows, k).values()) for k, _ in MET)
             + f" | {np.mean(t):.2f} |" if t else f"| {SHOT(s)} | " + " | ".join(ms(per_seed(rows, k).values()) for k, _ in MET) + " | n/a |")

L += ["", "## 4 vs 16 reference images, paired by category and seed (image AUROC)", "",
      "| Lighting | 4 refs | 16 refs | 16 minus 4 (mean over category x seed pairs) | pairs where 16 > 4 |",
      "|---|---|---|---|---|"]
for lg in LIGHTS:
    a = {(r["cat"], r["seed"]): 100 * r["classification_AUROC"] for r in sel("dinov2_vits14", 4, lg)}
    b = {(r["cat"], r["seed"]): 100 * r["classification_AUROC"] for r in sel("dinov2_vits14", 16, lg)}
    k = sorted(set(a) & set(b))
    if not k:
        continue
    d = np.array([b[x] - a[x] for x in k])
    L.append(f"| {lg} | {ms(per_seed(sel('dinov2_vits14', 4, lg), 'classification_AUROC').values())} | "
             f"{ms(per_seed(sel('dinov2_vits14', 16, lg), 'classification_AUROC').values())} | "
             f"{d.mean():+.1f} ± {d.std(ddof=1) / np.sqrt(len(d)):.1f} (s.e.) | {(d > 0).sum()}/{len(d)} |")

L += ["", "## Per category, normal light, image AUROC (mean ± std over seeds)", "",
      "| Category | " + " | ".join(f"{SHOT(s)} refs" for s in shots_v2) + " |", "|---" * (len(shots_v2) + 1) + "|"]
for c in sorted({r["cat"] for r in R}):
    cells = []
    for s in shots_v2:
        v = [100 * r["classification_AUROC"] for r in sel("dinov2_vits14", s, "regular") if r["cat"] == c]
        cells.append(ms(v).replace(" (n=", " (").replace(")", ")") if v else "n/a")
    L.append(f"| {c} | " + " | ".join(cells) + " |")

L += ["", "## Lighting conditions, DINOv2 (mean ± std over seeds)", "",
      "| Lighting | " + " | ".join(f"{s} refs: AUROC / AU-PRO 5%" for s in (1, 4, 16)) + " |", "|---|---|---|---|"]
for lg in LIGHTS:
    if not sel("dinov2_vits14", 4, lg):
        continue
    cells = []
    for s in (1, 4, 16):
        rows = sel("dinov2_vits14", s, lg)
        cells.append(f"{ms(per_seed(rows, 'classification_AUROC').values())} / {ms(per_seed(rows, 'seg_AUPRO@0.05').values())}"
                     if rows else "n/a")
    L.append(f"| {lg} | " + " | ".join(cells) + " |")

# Fair lighting comparison: only categories that have all six main lighting conditions (fruit_jelly lacks shift_2/3,
# shift_4 exists only for vial), paired with regular light per category and seed.
SIX = LIGHTS[:6]
full = sorted(c for c in {r["cat"] for r in R} if all(any(r["cat"] == c and r["light"] == lg for r in R) for lg in SIX))
L += ["", f"## Lighting effect on the same {len(full)} categories ({', '.join(full)}): change vs normal light, image AUROC / AU-PRO 5% (points)",
      "Paired per category and seed, then averaged; mean ± std over seeds.", "",
      "| Backbone, refs | " + " | ".join(SIX[1:]) + " |", "|---" * 6 + "|"]
for mdl, s in [("dinov2_vits14", 1), ("dinov2_vits14", 4), ("dinov2_vits14", 16), ("dinov3_vits16", 4)]:
    cells = []
    for lg in SIX[1:]:
        dd = {}
        for key in ("classification_AUROC", "seg_AUPRO@0.05"):
            reg = {(r["cat"], r["seed"]): r[key] for r in sel(mdl, s, "regular") if r["cat"] in full}
            sh = {(r["cat"], r["seed"]): r[key] for r in sel(mdl, s, lg) if r["cat"] in full}
            by = defaultdict(list)
            for k in set(reg) & set(sh):
                by[k[1]].append(100 * (sh[k] - reg[k]))
            dd[key] = [np.mean(v) for v in by.values() if len(v) == len(full)]
        a, b = dd["classification_AUROC"], dd["seg_AUPRO@0.05"]
        cells.append(f"{np.mean(a):+.1f} ± {np.std(a):.1f} / {np.mean(b):+.1f}" if a else "n/a")
    L.append(f"| {mdl}, {s} | " + " | ".join(cells) + " |")

v3 = [s for s in (1, 4, 16) if sel("dinov3_vits16", s, "regular")]
if v3:
    L += ["", "## DINOv3-S/16 (512 px) vs DINOv2-S/14 (448 px), normal light (same 32 patches per short side)", "",
          "| References | Backbone | " + " | ".join(m[1] for m in MET) + " | s/image |", "|---" * (len(MET) + 3) + "|"]
    for s in v3:
        for mdl in ("dinov2_vits14", "dinov3_vits16"):
            rows = sel(mdl, s, "regular")
            t = [r["sec_per_image"] for r in rows if r["kind"] == "run"]
            L.append(f"| {s} | {mdl} | " + " | ".join(ms(per_seed(rows, k).values()) for k, _ in MET)
                     + (f" | {np.mean(t):.2f} |" if t else " | n/a |"))

if NOROT:
    L += ["", "## Rotation augmentation off (normal light, DINOv2): control and all training images", "",
          "| References | Rotation | " + " | ".join(m[1] for m in MET) + " |", "|---" * (len(MET) + 2) + "|"]
    for s in sorted({r["shots"] for r in NOROT}):
        for name, rows in (("on (x8)", sel("dinov2_vits14", s, "regular")),
                           ("off", [r for r in NOROT if r["shots"] == s and r["light"] == "regular"])):
            if rows:
                L.append(f"| {SHOT(s)} | {name} | " + " | ".join(ms(per_seed(rows, k).values()) for k, _ in MET) + " |")
    allr = sorted((r for r in NOROT if r["shots"] >= 1000), key=lambda r: r["cat"])
    if allr:
        L += ["", "All training images, rotation off, per category (image AUROC / AU-PRO 5%): "
              + ", ".join(f"{r['cat']} {100 * r['classification_AUROC']:.1f} / {100 * r['seg_AUPRO@0.05']:.1f}" for r in allr)]

if HIRES:
    ress = [448] + sorted({r["resolution"] for r in HIRES})
    rows_at = lambda res: sel("dinov2_vits14", 4, "regular") if res == 448 else \
        [r for r in HIRES if r["resolution"] == res and r["shots"] == 4 and r["light"] == "regular"]
    L += ["", "## Resolution (DINOv2, 4 refs, normal light, mean ± std over seeds)", "",
          "| Short side (px) | Patches per short side | " + " | ".join(m[1] for m in MET) + " | s/image |",
          "|---" * (len(MET) + 3) + "|"]
    for res in ress:
        rows = rows_at(res)
        t = [r["sec_per_image"] for r in rows if r["kind"] == "run"]
        L.append(f"| {res} | {res // 14} | " + " | ".join(ms(per_seed(rows, k).values()) for k, _ in MET)
                 + (f" | {np.median(t):.2f} |" if t else " | n/a |"))
    L += ["", "Per category, image AUROC / AU-PRO 5% (mean over seeds):", "",
          "| Category | " + " | ".join(f"{res} px" for res in ress) + " |", "|---" * (len(ress) + 1) + "|"]
    for c in sorted({r["cat"] for r in HIRES}):
        cells = []
        for res in ress:
            v = [r for r in rows_at(res) if r["cat"] == c]
            cells.append(f"{np.mean([100 * r['classification_AUROC'] for r in v]):.1f} / {np.mean([100 * r['seg_AUPRO@0.05'] for r in v]):.1f}" if v else "n/a")
        L.append(f"| {c} | " + " | ".join(cells) + " |")

(out / "tables.md").write_text("\n".join(L) + "\n")
print("\n".join(L))

# Figure 1: image AUROC vs number of references per category (normal light), DINOv2
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
cats = sorted({r["cat"] for r in R})
for c in cats:
    y = [np.mean([100 * r["classification_AUROC"] for r in sel("dinov2_vits14", s, "regular") if r["cat"] == c] or [np.nan])
         for s in shots_v2]
    ax[0].plot(range(len(shots_v2)), y, marker="o", label=c)
mean = [ms(per_seed(sel("dinov2_vits14", s, "regular"), "classification_AUROC").values()) for s in shots_v2]
ax[0].plot(range(len(shots_v2)), [float(m.split()[0]) if m != "n/a" else np.nan for m in mean], "k--", lw=3, label="mean")
ax[0].axhline(50, color="grey", lw=1, ls=":")
ax[0].set_xticks(range(len(shots_v2)), [SHOT(s) for s in shots_v2])
ax[0].set_xlabel("number of reference (normal) images")
ax[0].set_ylabel("image AUROC (%), mean over seeds")
ax[0].set_title("Normal light: more references help large defects, not tiny ones")
ax[0].set_ylim(20, 100)
ax[0].legend(fontsize=7, ncol=3, loc="lower right")
# Figure 1b: lighting
lg_avail = [lg for lg in LIGHTS[:6] if sel("dinov2_vits14", 4, lg)]
for i, s in enumerate((1, 4, 16)):
    sub = lambda lg: [r for r in sel("dinov2_vits14", s, lg) if r["cat"] in full]  # same categories in every lighting
    y = [np.mean(list(per_seed(sub(lg), "classification_AUROC", set(full)).values()) or [np.nan]) for lg in lg_avail]
    e = [np.std(list(per_seed(sub(lg), "classification_AUROC", set(full)).values()) or [0]) for lg in lg_avail]
    ax[1].bar(np.arange(len(lg_avail)) + (i - 1) * 0.27, y, 0.27, yerr=e, capsize=3, label=f"{s} references")
ax[1].axhline(50, color="grey", lw=1, ls=":")
ax[1].set_xticks(range(len(lg_avail)), lg_avail, rotation=20)
ax[1].set_ylim(40, 90)
ax[1].set_ylabel(f"image AUROC (%), mean over the {len(full)} categories\nthat have all six lightings")
ax[1].set_title("Lighting changes cost only a few points")
ax[1].legend(fontsize=8)
fig.suptitle("MVTec AD 2 test_public, AnomalyDINO DINOv2-S/14 448 px (real results; error bars = std over seeds)")
fig.tight_layout()
fig.savefig(out / "ad2_shots_lighting.png", dpi=110)
print("saved", out / "ad2_shots_lighting.png")
