"""Rebuild every poster image and chart from saved project results.

    ANOMALYDINO_ROOT=<checkout with data/ and results/> python poster/make_figures.py

Photos come from data/mvtec_ad, heatmaps from the saved EXP-001 maps (1 reference, 672 px, seed 0),
SAM masks from the EXP-009 validation sheets, chart values from the experiment JSON files.
"""
import json
import os
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("ANOMALYDINO_ROOT", REPO))
OUT = REPO / "poster" / "figures"
MVTEC = ROOT / "data" / "mvtec_ad"
MAPS = ROOT / "results/mvtec-1shot-12971/results_MVTec/dinov2_vits14_672/1-shot_preprocess=agnostic_res672_full/anomaly_maps/seed=0"
EXP = REPO / "experiments"
INFERNO = matplotlib.colormaps["inferno"]

# (category, defect, number, row in the EXP-009 sheet)
HERO = [("hazelnut", "hole", "000", 3), ("tile", "glue_strip", "007", 1), ("screw", "scratch_neck", "018", 4),
        ("pill", "crack", "021", 4), ("leather", "color", "018", 0), ("wood", "liquid", "001", 3)]


def photo(cat, defect, num):
    return np.asarray(Image.open(MVTEC / cat / "test" / defect / f"{num}.png").convert("RGB"))


def save(name, img):
    Image.fromarray(img).save(OUT / name, quality=93, subsampling=0)


def heat(grid, size):
    m = cv2.GaussianBlur(cv2.resize(grid.astype(np.float32), (size, size), interpolation=cv2.INTER_CUBIC), (0, 0), size / 170)
    lo, hi = np.percentile(m, [2, 99.8])
    return (INFERNO(np.clip((m - lo) / (hi - lo), 0, 1))[..., :3] * 255).astype(np.uint8)


def sam_mask(cat, row, size):
    """Predicted SAM mask = green (hit) + red (false alarm) pixels of column 5 in the sheet."""
    sheet = np.asarray(Image.open(EXP / f"2026-12-13_mvtec-ad-sam-fixed/sam_fixed_{cat}.jpg").convert("RGB")).astype(int)
    y, x = 237 + 380 * row, 1807
    r, g, b = np.moveaxis(sheet[y + 2:y + 335, x + 2:x + 335], 2, 0)
    m = np.clip(np.maximum((g - np.maximum(r, b)) / 110, (r - np.maximum(g, b) - 40) / 110), 0, 1).astype(np.float32)
    return cv2.GaussianBlur(cv2.resize(m, (size, size), interpolation=cv2.INTER_CUBIC), (0, 0), size / 700) > 0.5


def hero():
    sam = json.loads((EXP / "2026-12-13_mvtec-ad-sam-fixed/exp009_sam_fixed.json").read_text())["categories"]
    for cat, defect, num, row in HERO:
        rgb = photo(cat, defect, num)
        s = rgb.shape[0]
        save(f"hero_{cat}_photo.jpg", rgb)
        save(f"hero_{cat}_heat.jpg", heat(np.load(MAPS / cat / "test" / defect / f"{num}.npy"), s))
        ref = sorted((MVTEC / cat / "train/good").glob("*.png"))[0]
        save(f"hero_{cat}_reference.jpg", np.asarray(Image.open(ref).convert("RGB")))
        m = sam_mask(cat, row, s)
        gt = np.asarray(Image.open(MVTEC / cat / "ground_truth" / defect / f"{num}_mask.png").convert("L")) > 127
        iou = (m & gt).sum() / (m | gt).sum()
        logged = next(i["sam_iou"] for i in sam[cat]["heldout_images"] if i["file"] == f"{defect}/{num}.png")
        print(f"{cat}/{defect}/{num}: IoU recovered mask {iou:.3f}, logged {logged:.3f}")
        assert abs(iou - logged) < 0.06, "mask recovered from the sheet does not match EXP-009"
        out = np.where(m[..., None], rgb, (rgb * 0.45).astype(np.uint8)).astype(np.uint8)
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        save(f"hero_{cat}_sam.jpg", cv2.drawContours(out.copy(), cs, -1, (60, 240, 130), max(4, s // 160), cv2.LINE_AA))


def colorbar():
    save("colorbar.png", (INFERNO(np.tile(np.linspace(0, 1, 420), (36, 1)))[..., :3] * 255).astype(np.uint8))


def attention():
    import torch
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", source="github", verbose=False, skip_validation=True).eval()
    grab = {}
    model.blocks[-1].attn.register_forward_pre_hook(lambda mod, a: grab.update(x=a[0]))
    for cat, defect, num in [("leather", "cut", "011"), ("screw", "scratch_head", "015")]:
        rgb = photo(cat, defect, num)
        x = cv2.resize(rgb, (672, 672), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255
        x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        with torch.no_grad():
            model(torch.tensor(x, dtype=torch.float32).permute(2, 0, 1)[None])
            att, t = model.blocks[-1].attn, grab["x"]
            q, k, _ = att.qkv(t).reshape(1, t.shape[1], 3, 6, -1).permute(2, 0, 3, 1, 4)
            a = (q[:, :, :1] @ k.transpose(-2, -1) * k.shape[-1] ** -0.5).softmax(-1)[0, :, 0, 1:].mean(0)
        save(f"att_{cat}_photo.jpg", rgb)
        save(f"att_{cat}_attention.jpg", heat(a.reshape(48, 48).numpy(), rgb.shape[0]))
        save(f"att_{cat}_heat.jpg", heat(np.load(MAPS / cat / "test" / defect / f"{num}.npy"), rgb.shape[0]))


def concept_crops():
    """Cells cut from existing report figures, used by the concept mockups only."""
    att = EXP / "2026-12-12_mvtec-ad-attention-localization"
    for cat, tag in [("leather", "cut_011"), ("screw", "scratch_head_015")]:
        for out, src, box in [("winclip", f"compare_{cat}_{tag}.png", (509, 742, 953, 1184)),
                              ("openclip", f"openclip_attn_diagnosis_{cat}_{tag}.png", (1432, 136, 1868, 570))]:
            save(f"concept_{out}_{cat}.jpg", np.asarray(Image.open(att / src).convert("RGB").crop(box)))
    save("concept_screw_photo.jpg", photo("screw", "scratch_head", "020"))
    save("concept_transistor_photo.jpg", photo("transistor", "cut_lead", "003"))
    save("concept_transistor_heat.jpg", heat(np.load(MAPS / "transistor/test/cut_lead/003.npy"), 1024))
    Image.open(EXP / "2026-12-12_mvtec-ad-dinov2-vs-winclip-shots/shots_auroc_pro_curves.png").save(OUT / "concept_shots.png")
    for out, src in [("bug", "2026-12-13_mvtec-ad-sam-per-category-tuning/sam_tuned_screw.jpg"), ("fixed", "2026-12-13_mvtec-ad-sam-fixed/sam_fixed_screw.jpg")]:
        save(f"concept_screw_{out}.jpg", np.asarray(Image.open(EXP / src).convert("RGB").crop((1809, 999, 2142, 1332))))


# Change in image AUROC, in points, each against its own baseline (values from the linked reports)
STUDY = [("4 good photos in the new light (EXP-018)", 6.9), ("4 defect photos, AD 2 shift 3 (EXP-010)", 4.32),
         ("4 defect photos, VisA (EXP-016)", 2.13), ("WinCLIP fusion, AD 2, 4 photos (EXP-015)", 1.9),
         ("4 defect photos, MVTec AD (EXP-010)", 0.74), ("WinCLIP fusion, MVTec AD, 4 photos (EXP-015)", 0.3),
         ("672 px instead of 448 px (EXP-001)", 0.1), ("16 good photos instead of 4, AD 2 (EXP-002)", -0.5),
         ("Keep 1% of the memory (EXP-017)", -0.8), ("DINOv3 instead of DINOv2, AD 2 (EXP-002)", -4.0),
         ("Detailed text prompts, WinCLIP (EXP-004)", -7.2)]


def chart_study():
    fig, ax = style(330, 330)
    for i, (name, v) in enumerate(STUDY):
        ax.barh(-i, v, height=0.62, color=OURS if v > 0 else BASE)
        ax.text(v + (0.15 if v > 0 else -0.15), -i, f"{v:+.1f}".replace("-", "\u2212"), va="center", ha="left" if v > 0 else "right", fontsize=34, fontweight="bold", color=INK)
    ax.axvline(0, color=INK, lw=2)
    ax.set_yticks([-i for i in range(len(STUDY))], [n for n, _ in STUDY], fontsize=27)
    ax.set_xticks([]), ax.set_xlim(-9, 8.6)
    fig.savefig(OUT / "concept_study.pdf", bbox_inches="tight", pad_inches=0.02)


def lighting():
    for light in ["regular", "shift_2"]:
        im = Image.open(ROOT / f"results/ad2-lighting-samples/wallplugs_good_000_{light}.jpg").convert("RGB")
        cut = (im.height - im.width * 0.52) / 2
        save(f"light_{light}.jpg", np.asarray(im.crop((0, int(cut), im.width, int(im.height - cut)))))


INK, MUTED, GRID, BASE, OURS = "#17151F", "#5F5B6B", "#DDDAE3", "#9A96A6", "#D9480F"


def style(width_mm, height_mm):
    fig, ax = plt.subplots(figsize=(width_mm / 25.4, height_mm / 25.4))
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0, colors=INK)
    return fig, ax


def dual_numbers():
    d = json.loads((EXP / "2026-12-13_dual-memory-normal-defect/exp010_dual_memory_full.json").read_text())
    v = json.loads((EXP / "2026-12-20_visa-reproduction-extensions/exp016_visa_extensions.json").read_text())["categories"]

    def ad1(alpha, metric="image_auroc"):
        return 100 * np.mean([np.mean([c[alpha][metric] for c in s["categories"].values()]) for s in d["mvtec_ad"]["4"]["seeds"].values()])

    def visa(kind):
        return 100 * np.mean([r["image_auroc"] for c in v.values() for r in c[kind].values()])
    dual_key = next(k for k in next(iter(v.values())) if k.startswith("dual"))
    return d, {"MVTec AD": (ad1("0.0"), ad1("0.25")), "VisA": (visa("knn16"), visa(dual_key))}


def chart_dual():
    d, rows = dual_numbers()
    # MVTec AD 2 macro values: table "Part 2" of the EXP-010 report
    rows |= {"AD 2, regular": (71.65, 73.25), "AD 2, shift 1": (69.73, 73.44), "AD 2, shift 3": (65.77, 70.09)}
    print({k: tuple(round(float(x), 2) for x in v) for k, v in rows.items()})
    fig, ax = style(168, 74)
    for i, (name, (a, b)) in enumerate(rows.items()):
        y = -i
        ax.plot([a, b], [y, y], color=OURS, lw=5, solid_capstyle="round", zorder=2)
        ax.scatter([a], [y], s=190, color=BASE, edgecolor="white", lw=2, zorder=3)
        ax.scatter([b], [y], s=190, color=OURS, edgecolor="white", lw=2, zorder=4)
        ax.text(a - 1, y, f"{a + 1e-6:.1f}", ha="right", va="center", fontsize=20, color=MUTED)
        ax.text(b + 1, y, f"{b + 1e-6:.1f}", ha="left", va="center", fontsize=22, color=INK, fontweight="bold")
    ax.set_yticks([-i for i in range(len(rows))], list(rows), fontsize=20)
    ax.set_xlim(59, 105), ax.set_ylim(-4.5, 0.5)
    ax.set_xticks([60, 70, 80, 90, 100], ["60", "70", "80", "90", "100%"], fontsize=17, color=MUTED)
    ax.grid(axis="x", color=GRID, lw=1), ax.set_axisbelow(True)
    fig.savefig(OUT / "chart_dual.pdf", bbox_inches="tight", pad_inches=0.02)


def chart_sam():
    cats = json.loads((EXP / "2026-12-13_mvtec-ad-sam-fixed/exp009_sam_fixed.json").read_text())["categories"]
    rows = sorted(((100 * c["heldout_delta_iou"], n.replace("_", " ")) for n, c in cats.items()), reverse=True)
    raw, sam = (100 * np.mean([c[k] for c in cats.values()]) for k in ("heldout_raw_iou", "heldout_sam_iou"))
    print(f"SAM mean IoU {raw:.1f} -> {sam:.1f}, wins {sum(r[0] > 0 for r in rows)}/{len(rows)}")
    fig, ax = style(168, 124)
    for i, (v, name) in enumerate(rows):
        ax.barh(-i, v, height=0.68, color=OURS if v > 0 else BASE)
        ax.text(v + (0.8 if v > 0 else -0.8), -i, f"{v:+.1f}".replace("-", "\u2212"), va="center", ha="left" if v > 0 else "right", fontsize=17, color=INK)
    ax.axvline(0, color=INK, lw=1.2)
    ax.set_yticks([-i for i in range(len(rows))], [r[1] for r in rows], fontsize=18)
    ax.set_xticks([]), ax.set_xlim(-14, 51), ax.set_ylim(-14.6, 0.6)
    fig.savefig(OUT / "chart_sam.pdf", bbox_inches="tight", pad_inches=0.02)


def chart_lighting():
    c = json.loads((EXP / "2026-12-19_ad2-lighting-threshold-refs/exp018_ad2_lighting_refs.json").read_text())["categories"]
    names = ["regular", "overexposed", "underexposed", "shift_1", "shift_2", "shift_3"]
    vals = [100 * np.mean([r["false_alarm_rate"] for cat in c.values() for r in cat["A"]["4refs"].get(n, {}).values()]) for n in names]
    print("false alarms", dict(zip(names, np.round(vals, 1))))
    fig, ax = style(168, 36)
    ax.bar(range(6), vals, width=0.62, color=[BASE] * 3 + [OURS] * 3)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.7, f"{v:.1f}%", ha="center", fontsize=21, fontweight="bold", color=INK)
    ax.set_xticks(range(6), ["regular", "brighter", "darker", "shift 1", "shift 2", "shift 3"], fontsize=16)
    ax.set_yticks([]), ax.set_ylim(0, 30), ax.axhline(0, color=INK, lw=1.2)
    fig.savefig(OUT / "chart_lighting.pdf", bbox_inches="tight", pad_inches=0.02)


if __name__ == "__main__":
    for f in font_manager.findSystemFonts([os.environ.get("FIRA_DIR", "/usr/share/texmf/fonts/opentype")]):
        if "FiraSans-" in f:
            font_manager.fontManager.addfont(f)
    plt.rcParams.update({"font.family": ["Fira Sans", "DejaVu Sans"], "pdf.fonttype": 3})
    hero(), colorbar(), attention(), lighting(), chart_dual(), chart_sam(), chart_lighting(), concept_crops(), chart_study()
