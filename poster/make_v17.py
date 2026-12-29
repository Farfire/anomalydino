"""Recolor the existing vector artwork without recalculating plots."""
from math import cos, sin, tau
from pathlib import Path

from pypdf import PdfWriter
from pypdf.generic import FloatObject

from v16_palette import METHOD_COLORS

POSTER = Path(__file__).resolve().parent
METHODS = {
    "winclip": "A01732",
    "dino": "1458A8",
    "dino_defects": "158049",
    "resnet": "876400",
    "mobilenet": "302B37",
}
CLUSTERS = {
    "good": ("868E96", "50535D", "white", "circle"),
    "crack": ("E8590C", "985127", "white", "triangle"),
    "cut": ("1C7ED6", "663798", "white", "square"),
    "hole": ("2B8A3E", "00747A", "white", "diamond"),
    "print": ("C2255C", "E4AF35", "ink", "pentagon"),
}
SHAPES = {
    "triangle": [(0, 1.15), (-1, -.65), (1, -.65)],
    "square": [(-.82, -.82), (.82, -.82), (.82, .82), (-.82, .82)],
    "diamond": [(0, 1.13), (-.92, 0), (0, -1.13), (.92, 0)],
    "pentagon": [(0, 1.05), (-1, .32), (-.62, -.85), (.62, -.85), (1, .32)],
}
METHOD_SHAPES = ["circle", "square", "triangle"]


def rgb(hex_color):
    return tuple(int(hex_color[i:i + 2], 16) for i in (0, 2, 4))


def label_bars(operations):
    shapes = dict(zip(
        (rgb(METHODS[key]) for key in ("winclip", "dino", "dino_defects")),
        METHOD_SHAPES, strict=True,
    ))
    circle = [(cos(i * tau / 16), sin(i * tau / 16)) for i in range(16)]
    labeled = 0
    for i in range(len(operations) - 7, -1, -1):
        color, operator = operations[i]
        if operator != b"rg" or [op for _, op in operations[i + 1:i + 7]] != [b"m", b"l", b"l", b"l", b"h", b"f"]:
            continue
        shade = tuple(round(float(c) * 255) for c in color)
        if shade not in shapes:
            continue
        left, _ = operations[i + 1][0]
        right, top = operations[i + 3][0]
        center = (left + right) / 2
        points = SHAPES.get(shapes[shade], circle)
        path = [([FloatObject(center + x * 6.5), FloatObject(top - 13 + y * 6.5)],
                 b"m" if j == 0 else b"l") for j, (x, y) in enumerate(points)]
        operations[i + 7:i + 7] = [([], b"q"), ([FloatObject(1)], b"g"), *path,
                                  ([], b"h"), ([], b"f"), ([], b"Q")]
        labeled += 1
    assert labeled == 6, f"Expected six localization bars, found {labeled}"


def recolor(source, target, colors, markers=(), *, bar_markers=True):
    writer = PdfWriter(clone_from=POSTER / "figures" / source)
    page = writer.pages[0]
    contents = page.get_contents()
    lookup = {rgb(old): rgb(new) for old, new in colors.items()}
    for arguments, operator in contents.operations:
        if operator in (b"rg", b"RG"):
            original = tuple(round(float(component) * 255) for component in arguments)
            if original in lookup:
                arguments[:] = [FloatObject(component / 255) for component in lookup[original]]
    if source == "v16_aupro.pdf" and bar_markers:
        label_bars(contents.operations)
    page.replace_contents(contents)

    for index, shape in enumerate(markers):
        if shape == "circle":
            continue
        marker = page["/Resources"]["/XObject"][f"/M{index}"]
        original = marker.get_data().split()
        assert original[:5] == [b"1", b"j", b"0", b"J", b"0"] and original[6] == b"m"
        radius = abs(float(original[5]))
        points = [f"{x * radius:.6f} {y * radius:.6f} {'m' if i == 0 else 'l'}"
                  for i, (x, y) in enumerate(SHAPES[shape])]
        marker.set_data(("1 j\n0 J\n" + "\n".join(points) + "\nh\nB\n").encode())
    writer.write(POSTER / "figures" / target)


def tex_marker(shape, color):
    if shape == "circle":
        path = "(0,0) circle[radius=1]"
    else:
        path = " -- ".join(f"({x},{y})" for x, y in SHAPES[shape]) + " -- cycle"
    return rf"\tikz[baseline=-.31ex,x=.31em,y=.31em]{{\fill[{color}] {path};}}"


def main():
    source = (POSTER / "versions/v16.tex").read_text()
    chart_colors = {METHOD_COLORS[key][1:]: value for key, value in METHODS.items()}
    for name in ("paper_dark", "auroc_mvtec", "auroc_ad2", "aupro", "speed", "distill", "sam"):
        old, new = f"v16_{name}.pdf", f"v17_{name}.pdf"
        recolor(old, new, chart_colors, METHOD_SHAPES if name.startswith("auroc_") else ())
        source = source.replace(old, new)

    recolor("v10_tsne_D.pdf", "v17_tsne.pdf",
            {old: new for old, new, _, _ in CLUSTERS.values()},
            [shape for _, _, _, shape in CLUSTERS.values()])
    source = source.replace("v10_tsne_D.pdf", "v17_tsne.pdf")
    definitions = []
    for (key, (_, new, ink, shape)), label in zip(
        CLUSTERS.items(), ("Normal", "Crack", "Cut", "Hole", "Print"), strict=True
    ):
        definitions.append(rf"\definecolor{{c{key}}}{{HTML}}{{{new}}}")
        marker = tex_marker(shape, ink)
        original = rf"\fs{{20}}\color{{white}}\bfseries {label}}}"
        replacement = rf"\fs{{20}}\color{{{ink}}}\bfseries \makebox[0pt][r]{{{marker}\hspace{{.42em}}}}{label}}}"
        assert source.count(original) == 1
        source = source.replace(original, replacement)
    for key, shape in zip(("winclip", "dino", "dino_defects"), METHOD_SHAPES, strict=True):
        color = METHODS[key]
        definitions.append(rf"\definecolor{{method{key}}}{{HTML}}{{{color}}}")
        original = rf"\textcolor[HTML]{{{METHOD_COLORS[key][1:]}}}{{\rule[.02em]{{.75em}}{{.75em}}}}"
        replacement = rf"\makebox[.75em]{{{tex_marker(shape, 'method' + key)}}}"
        assert source.count(original) == 1
        source = source.replace(original, replacement)
    source = source.replace(r"\begin{document}", "\n".join(definitions) + "\n" + r"\begin{document}")
    (POSTER / "versions/v17.tex").write_text(source)


if __name__ == "__main__":
    main()
