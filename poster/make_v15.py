"""Write versions/v15.tex: version 13 with bigger photos, no lines drawn on them, clearer names and settings. Run from the repository root."""
import json
from statistics import mean

from make_v10 import X, W, LX, LW, TOP, BOT
from make_v13 import M, SQUARE, Poster, classes, finish, frame, pair, tsne, BAD, GOOD
from v16_palette import METHOD_COLORS

with open("experiments/2026-12-25_winclip-defect-memory-fusion/metrics.json") as source:
    BENCHMARK = json.load(source)
with open("poster/v15_cases.json") as source:
    CASES = json.load(source)


def percent(value):
    return rf"{100 * value:.1f}\,\%"


def left(p, attribution=False):
    def paper(y):
        p.lhead(y, "Published AnomalyDINO" if attribution else "The paper")
        score_gap = 14 if attribution else 4
        p.at(LX, y + 18, LW, 25, r"Damm et al., WACV 2025\par\vspace{3mm}\textbf{Goal:} find product defects from a few normal images.\par\vspace{3mm}\textbf{Model:} DINOv2 (Meta), used without any training." + rf"\par\vspace{{{score_gap}mm}}\textbf{{Published one-shot image AUROC:}}", "white")
        p.pdf(LX, y + 89 + score_gap, LW, "v16_paper_dark.pdf" if attribution else "v10_paper_dark.pdf")

    def tiles(title, note, items, size=44, pitch=58, cols=3):
        def draw(y):
            p.lhead(y, title), p.at(LX, y + 17, LW + 10, 22, note, "white")
            for i, (n, f) in enumerate(items):
                x, yy = LX + i % cols * (LW - size) / (cols - 1), y + 42 + i // cols * pitch
                p.img(x, yy, size, f), p.at(x - 5, yy + size + .5, size + 10, 21, n, "white", "center")
        return 42 + -(-len(items) // cols) * pitch - 2, draw
    ad1 = "Bottle Cable Hazelnut Metal~nut Tile Wood Transistor Pill Carpet Zipper Toothbrush Leather Screw Grid Capsule".split()
    ad2 = [("Can", "can"), ("Fabric", "fabric"), ("Fruit jelly", "fruit_jelly"), ("Rice", "rice"), ("Sheet metal", "sheet_metal"), ("Vial", "vial"), ("Wall plugs", "wallplugs"), ("Walnuts", "walnuts")]
    return p.flow([(139, paper), tiles("All 15 MVTec AD categories", r"\textbf{5,354 images.} Average per category:\\273 normal, 84 defective", [(n, f"e_wall_{i + 1:02d}.jpg") for i, n in enumerate(ad1)]),
                   tiles("All 8 MVTec AD 2 categories", r"\textbf{8,004 images.} Average per category:\\401 normal, 88 defective (public part)", [(n, f"v10_ad2_{f}.jpg") for n, f in ad2])], TOP, BOT)


def v15(attribution=False):
    p = Poster(True, False)
    frame(p)
    gl = left(p, attribution)
    chart_version = "v16" if attribution else "v15"

    def section_band(y, label, color):
        p.w(rf"\fill[{color}] ({X},{y:.2f}) rectangle ({X + W},{y + 11.5:.2f});")
        p.at(X + 7, y + 1.3, W - 14, 21, rf"\bfseries {label}", "white")

    def method(y):
        """Both photos on the left feed one DINOv2 box; detection at the top right, localization below."""
        if attribution:
            section_band(y - 16, "Paper method reproduced in our project", "blue!45!night")
        s = 61 if attribution else 66
        pitch = 76 if attribution else 81
        p.head(X, y, 120, "Defect detection")
        y0 = y + 18
        for i, (t, f) in enumerate([("Normal image", "v15_ref.jpg"), ("Test image", "v15_test.jpg")]):
            yy = y0 + i * pitch
            p.label(X, yy, s, t, 24), p.img(X, yy + 11, s, f), p.line((X + s + 2, yy + 11 + s / 2), (X + s + 13, yy + 11 + s / 2))
        p.box(X + s + 15, y0 + 11, 41, s + pitch), p.at(X + s + 15, y0 + pitch - 19, 41, 28, r"\bfseries DINOv2", "white", "center"), p.at(X + s + 15, y0 + pitch - 4, 41, 19, r"one\\embedding\\per patch of\\14 $\times$ 14 px", "white", "center"), p.line((X + s + 58, y0 + 44), (X + 133, y0 + 44))
        R = X + 135
        if attribution:
            p.at(R, y - 2.5, 86, 24, r"\bfseries Nearest neighbor", "ink", "center"), p.at(R, y + 6.5, 86, 18, "by cosine similarity", "muted", "center")
            p.at(R - 10, y + 13, 102, 15.5, "Best with 1 neighbor (1 to 20 tested)", "ours", "center")
        else:
            p.at(R, y - 1, 86, 24, r"\bfseries Nearest neighbor", "ink", "center"), p.at(R, y + 9, 86, 20, "by cosine similarity", "muted", "center")
        pair(p, R, y + 21, 30, "good"), pair(p, R, y + 55, 30, "bad")
        p.at(R - 4, y + 86, 38, 19, "test patch", "ink", "center"), p.at(R + 47, y + 86, 48, 19, "normal patch", "ink", "center")
        mx, ms = R + 101, 66
        p.line((R + 88, y + 53), (mx - 2, y + 53)), p.at(mx - 10, y + 8, ms + 20, 23, r"\bfseries Distance = 1 -- cosine", "ink", "center"), p.img(mx, y + 20, ms, "v15_dist.jpg")
        p.line((mx + ms + 2, y + 53), (mx + ms + 12, y + 53))
        sx, sw = mx + ms + 11, X + W - mx - ms - 6
        p.at(sx, y + 14, sw, 24, r"\bfseries Image score", "ink", "center"), p.at(sx, y + 24, sw, 60, rf"\bfseries{BAD} {M['image_score']:.2f}", "ink", "center")
        p.at(sx, y + 48, sw, 20, r"mean of the \textbf{top 1\,\%}\\distances", "ink", "center"), p.at(sx, y + 69, sw, 20, rf"Normal hazelnuts:\\\textbf{{{GOOD}{M['normal_scores_mean']:.2f}}} on average", "ink", "center")
        # localization
        y += 94 if attribution else 101
        p.head(R, y, 246, "Defect localization")
        s = 44
        refinement = "Our SAM refinement" if attribution else "Segment Anything (SAM)"
        for i, (t, f) in enumerate([("Anomaly map", "step_hazelnut_4.jpg"), (refinement, "step_hazelnut_5.jpg"), ("Defect outline", "step_hazelnut_6.jpg")]):
            x = R + i * 60
            color = "ours" if attribution and i > 0 else "ink"
            p.at(x + s / 2 - 46, y + 18, 92, 18, rf"\bfseries\mbox{{{t}}}", color, "center"), p.img(x, y + 28, s, f)
            if i:
                p.line((x - 14, y + 50), (x - 2, y + 50))
        p.pdf(X + W - 76, y - 3, 76, f"{chart_version}_sam.pdf"), p.at(X + W - 82, y + 55, 88, 17, r"\textbf{Mean IoU:} overlap with\\the true defect", "ink", "center")

    def two(y):
        """Tile reference photos and a separate wood comparison across four methods."""
        if attribution:
            section_band(y - 15.5, "Our extensions and experiments", "ours!68!night")
        a, s = 38, 40
        p.head(X, y, 170, "Memory of known defects")
        for i, (f, label) in enumerate((("good_1", ""), ("good_2", ""), ("crack", "Crack"), ("glue_strip", "Glue strip"))):
            xx = X + i * (a + 1) + (4 if i > 1 else 0)
            p.img(xx, y + 28, a, f"v15_tile_{f}.jpg")
            if label:
                p.label(xx, y + 67, a, label, 18)
        p.at(X, y + 17, 2 * a + 1, 22, r"\bfseries 16 normal tile images", "ink", "center"), p.at(X + 2 * a + 6, y + 17, 2 * a + 1, 22, r"\bfseries + 4 defect images", "ink", "center")
        p.at(X, y + 78, 160, 20, r"Patches close to a known defect score higher.", "ink")
        legend = y + 90
        if attribution:
            p.at(X, y + 87, 168, 20, r"\textbf{4 are enough:} 8 or 16 add nothing on MVTec AD.", "ink")
            legend = y + 99
        p.at(X, legend, 69, 18, "Relative map intensity", "muted")
        p.at(X + 69, legend, 16, 18, "Low", "muted")
        p.pdf(X + 84, legend + 3, 43, "colorbar.png")
        p.at(X + 131, legend, 18, 18, "High", "muted")
        x = X + 176
        p.head(x, y, 206, "WinCLIP+ vs DINOv2")
        variants = [("WinCLIP+", "", "clip+_full", "clip"), ("WinCLIP+", "+ 4 defects", "clip+_full_def0.25", "clipdef"),
                    ("DINOv2", "", "dino", "dino"), ("DINOv2", "+ 4 defects", "dino_def0.25", "dinodef")]
        p.at(x - 1, y + 17, s + 2, 19, r"\bfseries Test image", "ink", "center")
        p.at(x - 1, y + 24, s + 2, 18, "Wood scratch", "muted", "center")
        p.img(x, y + 32, s, "v15_wood_test.jpg")
        p.at(x - 1, y + 73, s + 2, 18, "Image AUROC", "ink", "center")
        p.at(x - 1, y + 80, s + 2, 18, r"AU-PRO (30\,\%)", "ink", "center")
        seeds = BENCHMARK["mvtec_wood"]["shots"]["16"].values()
        for i, (name, extra, metric_key, map_key) in enumerate(variants, 1):
            xx = x + i * (s + 1.5)
            p.at(xx - 1, y + 17, s + 2, 19, rf"\bfseries {name}", "ink", "center")
            p.at(xx - 1, y + 24, s + 2, 18, extra, "muted", "center")
            p.img(xx, y + 32, s, f"v15_wood_map_{map_key}.jpg")
            for dy, metric in ((73, "image_auroc"), (80, "seg_AUPRO@0.3")):
                score = mean(seed["metrics"][metric_key][metric] for seed in seeds)
                p.at(xx - 1, y + dy, s + 2, 18, rf"\bfseries {percent(score)}", "ink", "center")
        p.at(x, y + 89, 207, 17, r"\textbf{WinCLIP+ prompt examples}\\``a photo of a flawless wood.'' / ``a photo of a damaged wood.''", "ink")
        p.at(x, y + 103, 207, 17, "Wood scores with 16 normal images (3-run mean).", "muted")

    def classification(y):
        p.head(X, y, W, "Defect classification and clustering")
        p.pdf(X, y + 16, 128, "v10_tsne_D.pdf"), tsne(p, X + 70, y + 69), classes(p, X + 146, y + 18, W - 146, 34, 5)
        for x, w, h, t in ((X + 146, 108, "With labels (accuracy)", r"logistic regression \textbf{88\,\%}"), (X + 258, 124, "Without labels (purity)", r"k-means \textbf{76\,\%} \hspace{5mm} e-means \textbf{74\,\%}")):
            p.at(x, y + 57, w, 20, h, "muted", "center"), p.at(x, y + 66, w, 21, t, "ink", "center")

    def robustness(y):
        p.head(X, y, W, "Robustness to lighting, clutter and small defects")
        p.at(X, y + 14.5, W, 18, r"DINOv2, 16 normal images (one run). Image AUROC / AU-PRO (30\,\%) by category and lighting.", "muted")
        if attribution:
            p.at(X + W - 111, y + 14.5, 111, 16, "Red = defect. Bright = unusual.", "muted", "right")
        else:
            p.at(X + W - 82, y + 14.5, 82, 18, "Cyan = labeled defect", "muted", "right")
        a = (W - 12) / 5
        screw = BENCHMARK["mvtec_screw"]["shots"]["16"]["0"]["metrics"]["dino"]
        cases = [("Screw, missing tip", "v15_screw.jpg", "v15_screw_map.jpg", 0,
                  (screw["image_auroc"], screw["seg_AUPRO@0.3"]))]
        for title, key, offset in (("Walnuts, overexposed", "walnuts_overexposed", -14),
                                   ("Side-lit walnuts", "walnuts_shift_1", -14),
                                   ("Many wall plugs", "wallplugs_regular", 14),
                                   ("Busy fabric pattern", "fabric_regular", -3)):
            cases.append((title, f"light_{key}_photo.jpg", f"v15_{key}_map.jpg", offset, CASES[key]))
        for i, (title, photo, heatmap, offset, scores) in enumerate(cases):
            x = X + i * (a + 3)
            p.label(x, y + 22, a, title, 21)
            width = 63 if title == "Busy fabric pattern" else a
            if attribution:
                key = "screw" if i == 0 else heatmap.removeprefix("v15_").removesuffix("_map.jpg")
                photo, heatmap = f"v16_{key}_photo.jpg", f"v16_{key}_map.jpg"
            p.crop(x + (a - width) / 2, y + 30.5, width, 26.5, photo, offset)
            p.crop(x + (a - width) / 2, y + 58, width, 26.5, heatmap, offset)
            p.at(x, y + 85, a, 18, rf"\bfseries {percent(scores[0])} / {percent(scores[1])}", "ink", "center")

    def compare(y):
        p.head(X, y, W, "Comparison of methods")
        clip, dino, defects = (METHOD_COLORS[key][1:] for key in ("winclip", "dino", "dino_defects")) if attribution else ("1C7ED6", "D9480F", "2B8A3E")
        p.at(X, y + 17, W, 22, rf"{SQUARE(clip)}\ WinCLIP+ (text + normal images) \hspace{{6mm}} {SQUARE(dino)}\ DINOv2 (normal images) \hspace{{6mm}} {SQUARE(defects)}\ \textbf{{DINOv2 + 4 defect images}}")
        for i, f in enumerate(("auroc_mvtec", "auroc_ad2", "aupro")):
            p.pdf(X + i * 129, y + 30, 124, f"{chart_version}_{f}.pdf")

    def speed(y):
        p.head(X, y, 190, "Performance vs speed"), p.pdf(X, y + 17, 186, f"{chart_version}_speed.pdf")
        p.head(X + 196, y, 190, "Distillation for edge devices")
        p.at(X + 196, y + 17, 194, 17, r"A small network (student) learns to copy DINOv2, then runs alone.\\Fastest runtime: ONNX Runtime (CPU), TensorRT or PyTorch (GPU).", "ink")
        p.pdf(X + 196, y + 34, 186, f"{chart_version}_distill.pdf")
    top_inset = 8 if attribution else 0
    review_space = 5 if attribution else 0
    gr = p.flow([(176 + review_space, method), (101 + review_space, two), (82, classification), (91, robustness), (118, compare), (118, speed)], TOP + top_inset, BOT + top_inset)
    finish(p, "v16" if attribution else "v15", gl, gr)


if __name__ == "__main__":
    v15()
