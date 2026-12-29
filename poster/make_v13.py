"""Write versions/v13.tex (black panel + one white area) and v14.tex (three columns: black, white, white). Run from the repository root."""
import json
from make_v10 import Page, X, W, LX, LW, TOP, BOT

M = json.load(open("poster/v13_method.json"))
COUNT = json.load(open("poster/v13_counts.json"))             # images per category, see poster/README.md
GOOD, BAD = r"\color[HTML]{0B8F52}", r"\color[HTML]{E03131}"
SQUARE = lambda h: rf"\textcolor[HTML]{{{h}}}{{\rule[.02em]{{.75em}}{{.75em}}}}"


class Poster(Page):
    def pdf(self, x, y, w, f):
        self.w(rf"\node[anchor=north west,inner sep=0] at ({x:.2f},{y:.2f}) {{\includegraphics[width={w:.2f}mm]{{{f}}}}};")

    def line(self, *pts):
        self.w(r"\draw[-{Stealth[length=6mm,width=7mm]},line width=1.7mm,ours,rounded corners=3mm] " + " -- ".join(f"({x:.2f},{y:.2f})" for x, y in pts) + ";")

    def box(self, x, y, w, h):
        self.w(rf"\fill[night,rounded corners=3mm] ({x:.2f},{y:.2f}) rectangle ++({w:.2f},{h:.2f});")

    def label(self, x, y, w, text, size=23):
        self.at(x - 12, y, w + 24, size, rf"\bfseries {text}", "ink", "center")


def frame(p):
    p.w(r"\documentclass{article}" "\n" r"\usepackage{poster}" "\n" r"\begin{document}" "\n" r"\begin{poster}")
    p.w(r"\fill[night] (0,0) rectangle (594,70);\fill[night] (0,0) rectangle (176,841);")
    p.w(r"\titleat{22}{9}{400}{96}{white}{AnomalyDINO:}" "\n" r"\titleat{22}{45}{500}{51}{white}{Few-Shot Defect Detection, Localization and Classification}")
    p.at(350, 13, 150, 29, r"\names", "white", "right")
    p.w(r"\fill[white] (530,9) rectangle (572,51);\node[anchor=north west,inner sep=0] at (532,11) {\qrcode[height=38mm]{\repourl}};")
    p.at(516, 53, 70, 19, r"\bfseries\faGithub\ GitHub project", "white", "center")


def left(p):
    def paper(y):
        p.lhead(y, "The paper")
        p.at(LX, y + 18, LW, 25, r"Damm et al., WACV 2025\par\vspace{3mm}\textbf{Goal:} find product defects from a few normal images.\par\vspace{3mm}\textbf{Model:} DINOv2 (Meta), used without any training.\par\vspace{4mm}\textbf{Published one-shot image AUROC:}", "white")
        p.pdf(LX, y + 93, LW, "v10_paper_dark.pdf")

    def tiles(title, items, key, size=44, pitch=58, cols=3):
        rows = -(-len(items) // cols)

        def draw(y):
            c = COUNT[key]
            p.lhead(y, title)
            p.at(LX, y + 17, LW + 8, 24, rf"Average per category: \textbf{{{c['normal']} normal}} and \textbf{{{c['defective']} defective}} images (ratio {c['ratio']})", "white")
            for i, (n, f) in enumerate(items):
                x, yy = LX + i % cols * (LW - size) / (cols - 1), y + 42 + i // cols * pitch
                p.img(x, yy, size, f), p.at(x - 5, yy + size + .5, size + 10, 21, n, "white", "center")
        return 42 + rows * pitch - 2, draw
    ad1 = "Bottle Cable Hazelnut Metal~nut Tile Wood Transistor Pill Carpet Zipper Toothbrush Leather Screw Grid Capsule".split()
    ad2 = [("Can", "can"), ("Fabric", "fabric"), ("Fruit jelly", "fruit_jelly"), ("Rice", "rice"), ("Sheet metal", "sheet_metal"), ("Vial", "vial"), ("Wall plugs", "wallplugs"), ("Walnuts", "walnuts")]
    return p.flow([(139, paper), tiles("All 15 MVTec AD categories", [(n, f"e_wall_{i + 1:02d}.jpg") for i, n in enumerate(ad1)], "mvtec_ad"),
                   tiles("All 8 MVTec AD 2 categories", [(n, f"v10_ad2_{f}.jpg") for n, f in ad2], "mvtec_ad_2")], TOP, BOT)


def encoder(p, x, y, w, h):
    p.box(x, y, w, h)
    p.at(x + 2, y + h / 2 - 24, w - 4, 31, r"\bfseries DINOv2", "white", "center")
    p.at(x + 2, y + h / 2 - 9, w - 4, 20, r"one embedding\\per patch of\\14 $\times$ 14 px", "white", "center")


def pair(p, x, y, s, k, arrow=26):
    """Test patch, cosine similarity, nearest neighbor in the normal image."""
    c = GOOD if k == "good" else BAD
    p.img(x, y, s, f"v13_patch_{k}_test.jpg"), p.img(x + s + arrow, y, s, f"v13_patch_{k}_ref.jpg")
    p.at(x + s, y + s / 2 - 8, arrow, 34, rf"\bfseries{c} {M[k]['cosine']:.2f}", "ink", "center")


def score(p, x, y, w):
    p.at(x, y, w, 24, r"\bfseries Image score", "ink", "center"), p.at(x, y + 9, w, 66, rf"\bfseries{BAD} {M['image_score']:.2f}", "ink", "center")
    p.at(x, y + 35, w, 21, r"mean of the \textbf{top 1\,\%}\\distances (in blue)", "ink", "center")
    p.at(x, y + 57, w, 21, rf"Normal hazelnuts:\\\textbf{{{GOOD}{M['normal_scores_mean']:.2f}}} on average", "ink", "center")


def outline(p, x, y, s, step, size=23):
    """Anomaly map, SAM regions, defect outline."""
    for i, (t, f) in enumerate([("Anomaly map", "step_hazelnut_4.jpg"), ("Segment Anything (SAM)", "step_hazelnut_5.jpg"), ("Defect outline", "step_hazelnut_6.jpg")]):
        p.at(x + i * step + s / 2 - 46, y, 92, size, rf"\bfseries\mbox{{{t}}}", "ink", "center"), p.img(x + i * step, y + 10.5, s, f)
        if i:
            p.line((x + i * step - (step - s) + 3, y + 10.5 + s / 2), (x + i * step - 3, y + 10.5 + s / 2))


def classes(p, x, y, w, h, cols):
    """Five example photos with the colours of the t-SNE map."""
    cw, ch = (w - 3 * (cols - 1)) / cols, h
    for i, (t, col, f) in enumerate([("Normal", "cgood", "good_hazelnut.jpg"), ("Crack", "ccrack", "p_h_crack.jpg"), ("Cut", "ccut", "p_cut.jpg"), ("Hole", "chole", "p_hole.jpg"), ("Print", "cprint", "p_print.jpg")]):
        xx, yy = x + i % cols * (cw + 3), y + i // cols * (ch + 3)
        p.w(rf"\fill[{col}] ({xx:.2f},{yy:.2f}) rectangle ++({cw:.2f},{ch:.2f});"), p.crop(xx + 1, yy + 1, cw - 2, ch - 10.5, f), p.at(xx, yy + ch - 9.3, cw, 20, r"\bfseries " + t, "white", "center")


def tsne(p, x, y):
    p.at(x, y, 80, 20, r"\textbf{t-SNE map:}\\one dot = one image", "muted")


def results(p, x, y, cw):
    """Classification with labels, clustering without labels."""
    for i, (h, k, rows) in enumerate([("With labels", "accuracy", [(88, "logistic regression")]), ("Without labels", "purity", [(76, "k-means"), (74, "e-means")])]):
        xx = x + i * cw
        p.at(xx, y, cw * (1 + i), 23, rf"\bfseries {h}", "ink", "center"), p.at(xx, y + 9, cw * (1 + i), 20, k, "muted", "center")
        for j, (n, t) in enumerate(rows):
            p.at(xx + j * cw, y + 17, cw, 42, rf"\bfseries {n}\,\%", "ours", "center"), p.at(xx + j * cw, y + 33, cw, 21, t, "ink", "center")
    p.w(rf"\draw[rule,line width=.6mm] ({x + cw},{y + 1}) -- ({x + cw},{y + 41});")


def maps(p, x, y, w, h):
    s = (w - 6) / 3
    for i, (t, f) in enumerate([("Test image", "cmp_leather_photo.jpg"), ("WinCLIP+", "cmp_leather_winclip.jpg"), ("DINOv2", "cmp_leather_dinov2.jpg")]):
        p.label(x + i * (s + 3), y, s, t), p.crop(x + i * (s + 3), y + 10.5, s, h, f)


def memory(p, x, y, w, h, dy=2):
    s = (w - 7) / 4
    for i, f in enumerate(["cmp_nut_good_1.jpg", "cmp_nut_good_2.jpg", "e_nut_1.jpg", "e_nut_3.jpg"]):
        p.crop(x + i * (s + 1) + (4 if i > 1 else 0), y + 10.5, s, h, f, dy * (i > 1))
    p.at(x, y + h + 12.5, w, 21, "A patch close to a known defect gets a higher score.")
    p.at(x, y, 2 * s + 1, 23, r"\bfseries 16 normal images", "ink", "center"), p.at(x + 2 * s + 6, y, 2 * s + 1, 23, r"\bfseries + 4 defect images", "ink", "center")


LIGHTS = [("Regular light", "e_walnuts_regular.jpg", "light_walnuts_regular_map.jpg", -14), ("Overexposed", "e_walnuts_overexposed.jpg", "light_walnuts_overexposed_map.jpg", -14),
          ("Side light", "e_walnuts_shift_1.jpg", "light_walnuts_shift_1_map.jpg", -14), ("Many objects", "e_wallplugs_regular.jpg", "light_wallplugs_regular_map.jpg", 14), ("Busy pattern", "m_fabric_regular.jpg", "light_fabric_regular_map.jpg", -5)]
LEGEND = rf"{SQUARE('1C7ED6')}\ WinCLIP+ \hspace{{7mm}} {SQUARE('D9480F')}\ DINOv2 \hspace{{7mm}} {SQUARE('2B8A3E')}\ \textbf{{DINOv2 + 4 defect images"
IOU = r"\textbf{Mean IoU} = overlap between the outline and the true defect (100\,\% = perfect)"


def v13():
    p = Poster(True, False)
    frame(p)
    gl = left(p)

    def detection(y):
        p.head(X, y, W, "Defect detection")
        y += 17
        s = 46
        for i, (t, f) in enumerate([("Normal image", "v13_ref.jpg"), ("Test image", "v13_test.jpg")]):
            p.label(X, y + i * 58, s, t), p.img(X, y + 10 + i * 58, s, f)
        mid, ex, nx = y + 57, X + 64, X + 134
        encoder(p, ex, mid - 29, 52, 58)
        for d in (-1, 1):
            p.line((X + s + 2, mid + d * 24), (ex - 1.5, mid + d * 13)), p.line((ex + 54, mid + d * 13), (nx - 3, mid + d * 13))
        p.at(nx, y, 86, 23, r"\bfseries Nearest neighbor", "ink", "center"), p.at(nx, y + 9.5, 86, 20, "by cosine similarity", "muted", "center")
        pair(p, nx, y + 23, 30, "good"), pair(p, nx, y + 59, 30, "bad")
        p.at(nx - 4, y + 90, 38, 20, "test patch", "ink", "center"), p.at(nx + 47, y + 90, 48, 20, "normal patch", "ink", "center")
        mx, ms = nx + 102, 58
        p.line((nx + 88, mid), (mx - 2, mid)), p.at(mx - 10, mid - ms / 2 - 11, ms + 20, 23, r"\bfseries Distance = 1 -- cosine", "ink", "center"), p.img(mx, mid - ms / 2, ms, "v13_dist.jpg")
        p.line((mx + ms + 2, mid), (mx + ms + 15, mid)), score(p, mx + ms + 14, mid - 38, W - (mx - X) - ms - 10)

    def localization(y):
        p.head(X, y, W, "Defect localization")
        outline(p, X, y + 17, 54, 84), p.pdf(X + W - 116, y - 2, 112, "v13_sam.pdf"), p.at(X + W - 126, y + 66, 132, 19, IOU, "ink", "center")

    def two(y):
        p.head(X, y, 190, "WinCLIP+ vs DINOv2"), maps(p, X, y + 17, 186, 38), p.head(X + 200, y, 190, "Memory of known defects"), memory(p, X + 200, y + 17, 182, 38)

    def classification(y):
        p.head(X, y, W, "Defect classification and clustering")
        p.pdf(X, y + 16, 132, "v10_tsne_D.pdf"), tsne(p, X + 72, y + 70), classes(p, X + 146, y + 18, W - 146, 31, 5), results(p, X + 146, y + 53, (W - 146) / 3)

    def robustness(y):
        p.head(X, y, W, "Robustness to lighting and scene complexity")
        a = (W - 12) / 5
        for i, (t, f1, f2, d) in enumerate(LIGHTS):
            x = X + i * (a + 3)
            p.label(x, y + 17, a, t), p.crop(x, y + 27.5, a, 27, f1, d), p.crop(x, y + 55.5, a, 27, f2, d)

    def compare(y):
        p.head(X, y, W, "Comparison of methods"), p.at(X + 140, y + 5, W - 140, 20, LEGEND + " (our choice)}", "ink", "right")
        for i, f in enumerate(("auroc_mvtec", "auroc_ad2", "aupro")):
            p.pdf(X + i * 129, y + 19, 124, f"v13_{f}.pdf")

    def speed(y):
        p.head(X, y, 190, "Performance vs speed"), p.pdf(X, y + 17, 186, "v13_speed.pdf"), p.head(X + 196, y, 190, "Distillation for edge devices"), p.pdf(X + 196, y + 17, 186, "v13_distill.pdf")
    gr = p.flow([(131, detection), (82, localization), (72, two), (95, classification), (83, robustness), (103, compare), (97, speed)], TOP, BOT)
    finish(p, "v13", gl, gr)


def v14():
    p = Poster(True, False)
    frame(p)
    gl = left(p)
    A, wa, B, wb = 190, 186, 392, 180
    p.w(rf"\draw[rule,line width=.7mm] (384,{TOP}) -- (384,{BOT});")

    def detection(y):
        p.head(A, y, wa, "Defect detection")
        y += 17
        s, mid = 62, A + wa / 2
        for x, t, f in ((A + 14, "Normal image", "v13_ref.jpg"), (A + wa - 14 - s, "Test image", "v13_test.jpg")):
            p.label(x, y, s, t), p.img(x, y + 10.5, s, f), p.line((x + s / 2, y + 74.5), (x + s / 2, y + 86))
        p.box(A, y + 88, wa, 18), p.at(A, y + 92.5, wa, 22, r"\textbf{DINOv2:} one embedding per patch of 14 $\times$ 14 px", "white", "center")
        for x in (A + 45, A + wa - 45):
            p.line((x, y + 108), (x + (12 if x < mid else -12), y + 119))
        p.at(A, y + 121, wa, 24, r"\bfseries Nearest neighbor by cosine similarity", "ink", "center")
        pair(p, A, y + 133, 32, "good", 25), pair(p, A + wa - 89, y + 133, 32, "bad", 25)
        for x in (A, A + wa - 89):
            p.at(x - 4, y + 166, 40, 18, "test patch", "ink", "center"), p.at(x + 48.5, y + 166, 49, 18, "normal patch", "ink", "center")
        p.w(rf"\draw[line width=1.7mm,ours,rounded corners=3mm] ({A + wa - 44},{y + 175}) -- ({A + wa - 44},{y + 180}) -- ({A + 44},{y + 180});"), p.line((A + 44, y + 175), (A + 44, y + 189)), p.label(A + 9, y + 190, 70, r"Distance = 1 -- cosine"), p.img(A + 9, y + 200.5, 70, "v13_dist.jpg")
        p.line((A + 83, y + 235), (A + 98, y + 235)), score(p, A + 100, y + 199, wa - 100)

    def localization(y):
        p.head(A, y, wa, "Defect localization"), outline(p, A, y + 17, 50, 68, 20), p.pdf(A, y + 80, wa, "v14_sam.pdf"), p.at(A, y + 147, wa, 20, IOU, "ink", "center")

    def winclip(y):
        p.head(A, y, wa, "WinCLIP+ vs DINOv2"), maps(p, A, y + 17, wa, 44)

    def classification(y):
        p.head(A, y, wa, "Classification and clustering"), p.pdf(A + 23, y + 16, 140, "v10_tsne_D.pdf"), tsne(p, A + 104, y + 74), classes(p, A, y + 100, wa, 30, 5), results(p, A, y + 135, wa / 3)

    def robustness(y):
        p.head(B, y, wb, "Robustness: light and scene")
        a, h = (wb - 2) / 2, 37
        for i, (t, f1, f2, d) in enumerate(LIGHTS):
            yy = y + 17 + i * (h + 12.5)
            p.at(B, yy, wb, 23, rf"\bfseries {t}"), p.crop(B, yy + 10, a, h, f1, d), p.crop(B + a + 2, yy + 10, a, h, f2, d)

    def known(y):
        p.head(B, y, wb, "Memory of known defects"), memory(p, B, y + 17, wb, 43, 0)

    def compare(y):
        p.head(B, y, wb, "Comparison of methods"), p.at(B, y + 17, wb + 6, 20, LEGEND + "}")
        for i, f in enumerate(("auroc_mvtec", "auroc_ad2", "aupro", "speed")):
            p.pdf(B + i % 2 * 91, y + 31 + i // 2 * 97, 89, f"v14_{f}.pdf")

    def distill(y):
        p.head(B, y, wb, "Distillation for edge devices"), p.pdf(B, y + 17, wb, "v14_distill.pdf")
    ga = p.flow([(288, detection), (156, localization), (72, winclip), (178, classification)], TOP, BOT)
    gb = p.flow([(262, robustness), (80, known), (220, compare), (105, distill)], TOP, BOT)
    finish(p, "v14", gl, ga, gb)


def finish(p, name, *gaps):
    p.w("\\end{poster}\n\\end{document}")
    open(f"poster/versions/{name}.tex", "w").write("\n".join(p.o) + "\n")
    print(name, "gaps in mm", *gaps)


if __name__ == "__main__":
    v13(), v14()
