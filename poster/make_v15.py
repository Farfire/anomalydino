"""Write versions/v15.tex: version 13 with bigger photos, no lines drawn on them, clearer names and settings. Run from the repository root."""
from make_v10 import X, W, LX, LW, TOP, BOT
from make_v13 import LIGHTS, M, SQUARE, Poster, classes, finish, frame, pair, tsne, BAD, GOOD


def left(p):
    def paper(y):
        p.lhead(y, "The paper")
        p.at(LX, y + 18, LW, 25, r"Damm et al., WACV 2025\par\vspace{3mm}\textbf{Goal:} find product defects from a few normal images.\par\vspace{3mm}\textbf{Model:} DINOv2 (Meta), used without any training.\par\vspace{4mm}\textbf{Published one-shot image AUROC:}", "white")
        p.pdf(LX, y + 93, LW, "v10_paper_dark.pdf")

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


def v15():
    p = Poster(True, False)
    frame(p)
    gl = left(p)

    def method(y):
        """Both photos on the left feed one DINOv2 box; detection at the top right, localization below."""
        s, R = 66, X + 134
        p.head(X, y, 120, "Defect detection")
        y0 = y + 18
        for i, (t, f) in enumerate([("Normal image", "v15_ref.jpg"), ("Test image", "v15_test.jpg")]):
            yy = y0 + i * 81
            p.label(X, yy, s, t, 24), p.img(X, yy + 11, s, f), p.line((X + s + 2, yy + 11 + s / 2), (X + s + 13, yy + 11 + s / 2))
        p.box(X + s + 15, y0 + 11, 41, 147), p.at(X + s + 15, y0 + 62, 41, 28, r"\bfseries DINOv2", "white", "center"), p.at(X + s + 15, y0 + 77, 41, 19, r"one\\embedding\\per patch of\\14 $\times$ 14 px", "white", "center"), p.line((X + 124, y0 + 44), (X + 133, y0 + 44))
        R = X + 135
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
        y += 101
        p.head(R, y, 246, "Defect localization")
        s = 44
        for i, (t, f) in enumerate([("Anomaly map", "step_hazelnut_4.jpg"), ("Segment Anything (SAM)", "step_hazelnut_5.jpg"), ("Defect outline", "step_hazelnut_6.jpg")]):
            x = R + i * 60
            p.at(x + s / 2 - 46, y + 18, 92, 18, rf"\bfseries\mbox{{{t}}}", "ink", "center"), p.img(x, y + 28, s, f)
            if i:
                p.line((x - 14, y + 50), (x - 2, y + 50))
        p.pdf(X + W - 76, y - 3, 76, "v15_sam.pdf"), p.at(X + W - 82, y + 55, 88, 17, r"\textbf{Mean IoU:} overlap with\\the true defect", "ink", "center")

    def two(y):
        """Memory of known defects on the left, WinCLIP+ against DINOv2 on the right: whole photos."""
        a, s = 38, 40
        p.head(X, y, 170, "Memory of known defects")
        for i, f in enumerate(["cmp_nut_good_1.jpg", "cmp_nut_good_2.jpg", "e_nut_1.jpg", "e_nut_3.jpg"]):
            p.crop(X + i * (a + 1) + (4 if i > 1 else 0), y + 28, a, a, f)
        p.at(X, y + 17, 2 * a + 1, 22, r"\bfseries 16 normal images", "ink", "center"), p.at(X + 2 * a + 6, y + 17, 2 * a + 1, 22, r"\bfseries + 4 defect images", "ink", "center")
        p.at(X, y + 28 + a + 2, 160, 20, r"Patches close to a known defect score higher.", "ink")
        x = X + 176
        p.head(x, y, 206, "WinCLIP+ vs DINOv2")
        T = [("Test image", "", "v15_nut.jpg", ""), ("WinCLIP+", "", "v15_map_clip.jpg", "87"), ("WinCLIP+", "+ 4 defects", "v15_map_clipdef.jpg", "87"), ("DINOv2", "", "v15_map_dino.jpg", "93"), ("DINOv2", "+ 4 defects", "v15_map_dinodef.jpg", "95")]
        for i, (t, t2, f, n) in enumerate(T):
            xx = x + i * (s + 1.5)
            p.at(xx - 1, y + 17, s + 2, 19, rf"\bfseries {t}", "ink", "center"), p.img(xx, y + 35 - 7 * 0, s, f)
            p.at(xx - 1, y + 25.5, s + 2, 18, t2, "ink", "center")
            p.at(xx - 1, y + 76, s + 2, 21, rf"\bfseries {n}\,\%" if n else r"\mdseries AU-PRO:", "ink", "center")
        p.at(x, y + 87, 208, 20, r"MVTec AD, 16 normal images. WinCLIP+ also uses text prompts.\\\textbf{DINOv2 localizes better and gains more from defect images.}", "ink")

    def classification(y):
        p.head(X, y, W, "Defect classification and clustering")
        p.pdf(X, y + 16, 128, "v10_tsne_D.pdf"), tsne(p, X + 70, y + 69), classes(p, X + 146, y + 18, W - 146, 34, 5)
        for x, w, h, t in ((X + 146, 108, "With labels (accuracy)", r"logistic regression \textbf{88\,\%}"), (X + 258, 124, "Without labels (purity)", r"k-means \textbf{76\,\%} \hspace{5mm} e-means \textbf{74\,\%}")):
            p.at(x, y + 57, w, 20, h, "muted", "center"), p.at(x, y + 66, w, 21, t, "ink", "center")

    def robustness(y):
        p.head(X, y, W, "Robustness to lighting and scene complexity")
        a = (W - 12) / 5
        for i, (t, f1, f2, d) in enumerate(LIGHTS):
            x, d = X + i * (a + 3), d + 2 * (t == "Busy pattern")
            p.label(x, y + 17, a, t), p.crop(x, y + 27.5, a, 31, f1, d), p.crop(x, y + 59.5, a, 31, f2, d)

    def compare(y):
        p.head(X, y, W, "Comparison of methods")
        p.at(X, y + 17, W, 22, rf"{SQUARE('1C7ED6')}\ WinCLIP+ (text + normal images) \hspace{{6mm}} {SQUARE('D9480F')}\ DINOv2 (normal images) \hspace{{6mm}} {SQUARE('2B8A3E')}\ \textbf{{DINOv2 + 4 defect images (our choice)}}")
        for i, f in enumerate(("auroc_mvtec", "auroc_ad2", "aupro")):
            p.pdf(X + i * 129, y + 30, 124, f"v15_{f}.pdf")

    def speed(y):
        p.head(X, y, 190, "Performance vs speed"), p.pdf(X, y + 17, 186, "v15_speed.pdf")
        p.head(X + 196, y, 190, "Distillation for edge devices")
        p.at(X + 196, y + 17, 194, 17, r"A small network (student) learns to copy DINOv2, then runs alone.\\Fastest runtime: ONNX Runtime (CPU), TensorRT or PyTorch (GPU).", "ink")
        p.pdf(X + 196, y + 34, 186, "v15_distill.pdf")
    gr = p.flow([(176, method), (101, two), (82, classification), (91, robustness), (118, compare), (118, speed)], TOP, BOT)
    finish(p, "v15", gl, gr)


if __name__ == "__main__":
    v15()
