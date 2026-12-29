"""Build the approved Raspberry palette with circle markers."""
from pathlib import Path
from tempfile import TemporaryDirectory

from pypdf import PdfWriter
from pypdf.generic import FloatObject

from compare_palettes import OPTIONS, ORIGINAL_METHODS, build
from make_v17 import CLUSTERS, METHOD_SHAPES, POSTER, recolor, tex_marker
from v16_palette import METHOD_COLORS


def distillation_circles(source, target):
    writer = PdfWriter(clone_from=source)
    page = writer.pages[0]
    contents = page.get_contents()
    ops = contents.operations
    squares = [i for i in range(len(ops) - 5)
               if [op for _, op in ops[i:i + 6]] == [b"m", b"l", b"l", b"l", b"h", b"B"]]
    assert len(squares) == 4
    for i in reversed(squares):
        left, bottom = map(float, ops[i][0])
        right, top = map(float, ops[i + 2][0])
        assert abs(right - left - (top - bottom)) < 0.001
        x, y = (left + right) / 2, (bottom + top) / 2
        radius = (right - left) / 2
        k = radius * 0.55228475
        curves = [
            (x + radius, y + k, x + k, y + radius, x, y + radius),
            (x - k, y + radius, x - radius, y + k, x - radius, y),
            (x - radius, y - k, x - k, y - radius, x, y - radius),
            (x + k, y - radius, x + radius, y - k, x + radius, y),
        ]
        ops[i:i + 6] = [
            ([], b"q"), ([FloatObject(1)], b"g"), ([FloatObject(2)], b"w"),
            ([FloatObject(x + radius), FloatObject(y)], b"m"),
            *(([FloatObject(v) for v in curve], b"c") for curve in curves),
            ([], b"h"), ([], b"B"), ([], b"Q"),
        ]
    page.replace_contents(contents)
    writer.write(target)


def main():
    figures = POSTER / "figures"
    with TemporaryDirectory() as tmp:
        proofs = Path(tmp)
        build(proofs)
        source = (proofs / "option1.tex").read_text()
        colors = {METHOD_COLORS[key][1:]: value for key, value in ORIGINAL_METHODS.items()}
        for chart in ("auroc_mvtec", "auroc_ad2", "aupro"):
            recolor(f"v16_{chart}.pdf", f"v18_{chart}.pdf", colors, bar_markers=False)
        for chart in ("paper_dark", "speed"):
            (figures / f"v18_{chart}.pdf").write_bytes((proofs / f"original_{chart}.pdf").read_bytes())
        distillation_circles(proofs / "option1_distill.pdf", figures / "v18_distill.pdf")
        (figures / "v18_sam.pdf").write_bytes((proofs / "option1_sam.pdf").read_bytes())
        cluster_colors = {entry[0]: color for entry, color in zip(CLUSTERS.values(), OPTIONS[1][1], strict=True)}
        recolor("v10_tsne_D.pdf", "v18_tsne.pdf", cluster_colors)

    for chart in ("paper_dark", "auroc_mvtec", "auroc_ad2", "aupro", "speed"):
        source = source.replace(f"original_{chart}.pdf", f"v18_{chart}.pdf")
    for chart in ("distill", "sam", "tsne"):
        source = source.replace(f"option1_{chart}.pdf", f"v18_{chart}.pdf")
    for shape in ("triangle", "square", "diamond", "pentagon"):
        for ink in ("white", "ink"):
            source = source.replace(tex_marker(shape, ink), tex_marker("circle", ink))
    for key, shape in zip(ORIGINAL_METHODS, METHOD_SHAPES, strict=True):
        color = "method" + key
        source = source.replace(tex_marker(shape, color), tex_marker("circle", color))
    (POSTER / "versions/v18.tex").write_text(source)


if __name__ == "__main__":
    main()
