"""Write versions/v10.tex (dark panel), v11.tex (all white) and v12.tex (all white, fewer sections). Run from the repository root."""
import json
S = json.load(open("experiments/2026-12-25_winclip-defect-memory-fusion/summary.json"))
X, W, LX, LW, TOP, BOT = 190, 382, 22, 140, 84, 824            # right panel, left panel, first and last mm of the content


class Page:
    def __init__(self, dark, light):
        self.o, self.dark, self.light = [], dark, light
        self.fg = "white" if dark else "ink"

    def w(self, s):
        self.o.append(s)

    def at(self, x, y, w, size, text, color="ink", align="left"):
        self.w(rf"\at[{align}]{{{x:.2f}}}{{{y:.2f}}}{{{w:.2f}}}{{\fs{{{size}}}\color{{{color}}}{text}}}")

    def head(self, x, y, w, text, color="ink"):
        self.at(x, y, w, 38, rf"\bfseries {text}", color)

    def lhead(self, y, text):
        self.at(LX, y + 1, LW + 6, 31, rf"\bfseries {text}", self.fg)

    def img(self, x, y, w, f):
        self.w(rf"\img{{{x:.2f}}}{{{y:.2f}}}{{{w:.2f}}}{{{f}}}")

    def crop(self, x, y, w, h, f, dy=0):
        self.w(rf"\begin{{scope}}\clip ({x:.2f},{y:.2f}) rectangle ++({w:.2f},{h:.2f});\node[inner sep=0] at ({x + w / 2:.2f},{y + h / 2 + dy:.2f}) {{\includegraphics[width={w:.2f}mm]{{{f}}}}};\end{{scope}}")

    def arrow(self, x, y, w=19):
        self.w(rf"\draw[-{{Stealth[length=7mm,width=8mm]}},line width=2mm,ours] ({x:.2f},{y:.2f}) -- ++({w},0);")

    def flow(self, sections, top, bot):
        """Stack (height, draw) blocks with the same white space between all of them."""
        gap = (bot - top - sum(h for h, _ in sections)) / (len(sections) - 1)
        y = top
        for h, draw in sections:
            draw(y)
            y += h + gap
        return round(gap, 1)


def build(name, dark, light, tsne="B"):
    p = Page(dark, light)
    p.w(r"\documentclass{article}" "\n" r"\usepackage{poster}" "\n" r"\begin{document}" "\n" r"\begin{poster}")
    if dark:
        p.w(r"\fill[night] (0,0) rectangle (594,70);\fill[night] (0,0) rectangle (176,841);")
    else:
        p.w(r"\draw[rule,line width=.7mm] (22,71) -- (572,71);\draw[rule,line width=.7mm] (176,84) -- (176,824);")
    p.w(rf"\titleat{{22}}{{9}}{{400}}{{96}}{{{p.fg}}}{{AnomalyDINO:}}" "\n" rf"\titleat{{22}}{{45}}{{500}}{{51}}{{{p.fg}}}{{Few-Shot Defect Detection, Localization and Classification}}")
    p.at(350, 13, 150, 29, r"\names", p.fg, "right")
    p.w(r"\fill[white] (530,9) rectangle (572,51);\node[anchor=north west,inner sep=0] at (532,11) {\qrcode[height=38mm]{\repourl}};")
    p.at(516, 53, 70, 19, r"\bfseries\faGithub\ GitHub project", p.fg, "center")

    # ------------------------------------------------ left: what exists already
    def paper(y):
        p.lhead(y, "The paper")
        p.at(LX, y + 18, LW, 25, r"Damm et al., WACV 2025\par\vspace{3mm}\textbf{Goal:} find product defects from a few normal images.\par\vspace{3mm}\textbf{Model:} DINOv2 (Meta), used without any training.\par\vspace{4mm}\textbf{Published one-shot image AUROC:}", p.fg)
        p.w(rf"\node[anchor=north west,inner sep=0] at ({LX},{y + 93}) {{\includegraphics[width={LW}mm]{{v10_paper_{'dark' if dark else 'light'}.pdf}}}};")

    def tiles(title, items, cols, size, pitch):
        def draw(y):
            p.lhead(y, title)
            dx = (LW - cols * size) / (cols - 1)
            for i, (n, f) in enumerate(items):
                x, yy = LX + i % cols * (size + dx), y + 19 + i // cols * pitch
                p.img(x, yy, size, f), p.at(x - 5, yy + size + .8, size + 10, 20, n, p.fg, "center")
        return 19 + -(-len(items) // cols) * pitch - (pitch - size - 9), draw
    ad1 = "Bottle Cable Hazelnut Metal~nut Tile Wood Transistor Pill Carpet Zipper Toothbrush Leather Screw Grid Capsule".split()
    ad2 = [("Can", "can"), ("Fabric", "fabric"), ("Fruit jelly", "fruit_jelly"), ("Rice", "rice"), ("Sheet metal", "sheet_metal"), ("Vial", "vial"), ("Wall plugs", "wallplugs"), ("Walnuts", "walnuts")]

    def winclip(y):
        p.lhead(y, "WinCLIP")
        p.crop(LX, y + 19, 66, 50, "p_leather.jpg"), p.crop(LX + 74, y + 19, 66, 50, "cmp_leather_text.jpg")
        p.at(LX, y + 72, LW, 23, r"\textbf{0-shot:} compares the image with texts such as “damaged leather”.\par\vspace{2mm}\textbf{Few-shot (WinCLIP+):} also compares it with normal images.", p.fg)
    gl = p.flow([(139, paper), tiles("All 15 MVTec AD categories", [(n, f"e_wall_{i + 1:02d}.jpg") for i, n in enumerate(ad1)], 3, 42, 56),
                 tiles("All 8 MVTec AD 2 categories", [(n, f"v10_ad2_{f}.jpg") for n, f in ad2], 4, 31, 45), (116, winclip)], TOP, BOT)

    # ------------------------------------------------ right: what we did
    c, g = 68, (W - 4 * 68) / 3

    def row(y, cells, arrows):
        for i, (label, f, text) in enumerate(cells):
            x = X + i * (c + g)
            p.at(x - 16, y, c + 32, 24, rf"\bfseries {label}", "ink", "center"), p.img(x, y + 11, c, f)
            if text:
                p.at(x - 17, y + 12.5 + c, c + 34, 22, text, "ink", "center")
            if i < arrows:
                p.arrow(x + c + (g - 19) / 2, y + 11 + c / 2)

    def detection(y):
        p.head(X, y, W, "Defect detection")
        row(y + 18, [("Memory bank", "v10_grid.jpg", "Normal patches"), ("Test image", "v10_test.jpg", "Same patches, same model"),
                     ("Nearest neighbor", "v10_nn.jpg", r"Similarity \textbf{\color[HTML]{0B8F52}0.97} and \textbf{\color[HTML]{E03131}0.40}"),
                     ("Anomalous patches", "v10_top.jpg", r"Score: mean of \textbf{top 1\,\%}")], 3)

    def localization(y):
        p.head(X, y, W, "Defect localization")
        row(y + 18, [("Anomaly map", "step_bottle_4.jpg", "Distance per patch"), ("Segment Anything (SAM)", "step_bottle_5.jpg", "Prompt on each hot spot"),
                     ("Defect outline", "step_bottle_6.jpg", "Large regions rejected")], 2)
        x = X + W - 92
        p.at(x, y + 18, 92, 24, r"\bfseries Overlap (mean IoU)", "ink", "center")
        p.w(rf"\node[anchor=north west,inner sep=0] at ({x},{y + 28}) {{\includegraphics[width=92mm]{{v10_sam.pdf}}}};")

    def classification(y):
        p.head(X, y, W, "Defect classification and clustering")
        p.w(rf"\node[anchor=north west,inner sep=0] at ({X},{y + 18}) {{\includegraphics[width=150mm]{{v10_tsne_{tsne}.pdf}}}};")
        p.at(X + 84, y + 84, 70, 21, r"\bfseries t-SNE map:\\one dot = one image", "muted")
        for i, (t, col, f) in enumerate([("Normal", "cgood", "good_hazelnut.jpg"), ("Crack", "ccrack", "p_h_crack.jpg"), ("Cut", "ccut", "p_cut.jpg"), ("Hole", "chole", "p_hole.jpg"), ("Print", "cprint", "p_print.jpg")]):
            x, yy = X + 160 + i % 2 * 45, y + 19 + i // 2 * 29.5
            p.w(rf"\fill[{col}] ({x},{yy}) rectangle ++(41,27);"), p.crop(x + 1, yy + 1, 39, 16.5, f)
            p.at(x, yy + 17.7, 41, 20, r"\bfseries " + t, "white", "center")
        x, cw = X + 262, 58
        for i, (h, k, rows) in enumerate([("With labels", "Accuracy", [(r"88\,\%", "logistic regression")]), ("Without labels", "Purity", [(r"76\,\%", "k-means"), (r"74\,\%", "e-means")])]):
            xx = x + i * (cw + 4)
            p.at(xx, y + 19, cw, 24, rf"\bfseries {h}", "ink", "center"), p.at(xx - 3, y + 29, cw + 6, 21, k, "muted", "center")
            for j, (n, t) in enumerate(rows):
                p.at(xx, y + 42 + j * 28, cw, 42, rf"\bfseries {n}", "ours", "center"), p.at(xx, y + 58 + j * 28, cw, 21, t, "ink", "center")
        p.w(rf"\draw[rule,line width=.6mm] ({x},{y + 40}) -- ({X + W},{y + 40});\draw[rule,line width=.6mm] ({x + cw + 2},{y + 20}) -- ({x + cw + 2},{y + 103});")

    a = (W - 6) / 4

    def robustness(y):
        p.head(X, y, W, "Robustness to lighting and scene complexity: MVTec AD 2")
        y += 18
        if not light:
            h, b = 34, (W - 12 - 3) / 6
            for i, (t, f1, f2, d) in enumerate([("Many objects: false positives", "e_wallplugs_regular.jpg", "light_wallplugs_regular_map.jpg", 8), ("Busy pattern: found", "m_fabric_regular.jpg", "light_fabric_regular_map.jpg", 2), ("Tiny defect: 0.03\\,\\% of the image", "e_tiny_walnuts.jpg", "m_tiny_walnuts_zoom.jpg", 0)]):
                x = X + i * (2 * b + 7)
                p.at(x, y, 2 * b + 3, 23, rf"\bfseries {t}"), p.crop(x, y + 10.5, b, h, f1, d), p.crop(x + b + 1, y + 10.5, b, h, f2, d)
            y += 50
        h = 32 if not light else 46
        for i, (l, t) in enumerate([("regular", "Regular light"), ("overexposed", "Overexposed"), ("underexposed", "Underexposed"), ("shift_1", "Side light: false positives")]):
            x = X + i * (a + 2)
            p.at(x, y, a + 6, 23, rf"\bfseries {t}"), p.crop(x, y + 10.5, a, h, f"e_walnuts_{l}.jpg", -14), p.crop(x, y + 11.5 + h, a, h, f"light_walnuts_{l}_map.jpg", -14)

    def memory(y, x=X, w=182):
        s = (w - 3 - 5) / 4
        p.head(x, y, w, "Memory of known defects")
        for i, f in enumerate(["cmp_nut_good_1.jpg", "cmp_nut_good_2.jpg", "e_nut_1.jpg", "e_nut_3.jpg"]):
            p.crop(x + i * (s + 1) + (5 if i > 1 else 0), y + 18, s, 38, f, 2 * (i > 1))
        p.at(x, y + 57.5, 2 * s + 1, 22, r"\bfseries 16 normal images", "ink", "center"), p.at(x + 2 * s + 7, y + 57.5, 2 * s + 1, 22, r"\bfseries 4 defect images", "ink", "center")
        p.at(x, y + 68, w, 22, "A patch close to a known defect gets a higher score.")

    def distill(y):
        p.head(X + 196, y, 190, "Distillation for edge devices")
        p.w(rf"\node[anchor=north west,inner sep=0] at ({X + 196},{y + 17}) {{\includegraphics[width=186mm]{{v10_distill.pdf}}}};")

    def compare(y):
        p.head(X, y, W, "Comparison of methods")
        k = " \\hspace{9mm} ".join(rf"\textcolor[HTML]{{{h}}}{{\rule[.02em]{{.75em}}{{.75em}}}}\ {t}" for h, t in (("1C7ED6", "WinCLIP+"), ("D9480F", "DINOv2"), ("2B8A3E", r"\textbf{DINOv2 + 4 defect images}")))
        p.at(X, y + 18, W, 24, k)
        x = X
        for f, wid in (("auroc_mvtec", 88), ("auroc_ad2", 88), ("aupro", 82), ("speed", 118)):
            p.w(rf"\node[anchor=north west,inner sep=0] at ({x},{y + 29}) {{\includegraphics[width={wid}mm]{{v10_{f}.pdf}}}};")
            x += wid + 2
        if not light:
            p.at(X + 142, y + 4, W - 142, 24, r"\textbf{Method we keep:} DINOv2, 16 normal + 4 defect images", "ink", "right")
    if light:
        def pair(y):
            x = X + 200
            memory(y), p.head(x, y, 182, "Method we keep")
            p.at(x, y + 18, 182, 27, r"Few-shot DINOv2 with \textbf{16 normal} and \textbf{4 defect images} per category.")
            for i, (kind, t) in enumerate((("mvtec", "MVTec AD"), ("ad2", "MVTec AD 2"))):
                m = S[kind]["16"]["dino_def0.25"]
                p.at(x + i * 94, y + 43, 88, 25, rf"\bfseries {t}", "muted")
                for j, (k, lab) in enumerate((("image_auroc", "Image AUROC"), ("seg_AUPRO@0.3", "AU-PRO"))):
                    p.at(x + i * 94 + j * 46, y + 52, 46, 40, rf"\bfseries {m[k]['mean']:.0f}\,\%", "ours"), p.at(x + i * 94 + j * 46, y + 68, 46, 19, lab)
        R = [(110, detection), (110, localization), (107, classification), (121, robustness), (78, pair), (112, compare)]
    else:
        R = [(110, detection), (110, localization), (107, classification), (143, robustness), (82, lambda y: (memory(y), distill(y))), (112, compare)]
    gr = p.flow(R, TOP, BOT)
    p.w("\\end{poster}\n\\end{document}")
    open(f"poster/versions/{name}.tex", "w").write("\n".join(p.o) + "\n")
    print(name, "gaps: left", gl, "right", gr)


if __name__ == "__main__":
    build("v10", True, False)
    build("v11", False, False)
    build("v12", False, True)
