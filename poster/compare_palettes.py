"""Write five color proofs from v17. Compile each with pdfLaTeX from poster/."""
import argparse
from pathlib import Path

from make_v17 import CLUSTERS, METHODS, POSTER, recolor

ORIGINAL_METHODS = {"winclip": "1C7ED6", "dino": "D9480F", "dino_defects": "2B8A3E"}
# Cluster colors are Normal, Crack, Cut, Hole and Print. The last three
# colors in each option are ResNet18, MobileNetV3 and the SAM refinement.
OPTIONS = {
    1: ("Raspberry", ("626771", "BE3A76", "6946A8", "00767E", "CBA046"),
        ("7B42B4", "B63872", "159BA0")),
    2: ("Coral", ("626771", "ED807E", "623AA0", "127B88", "C4A358"),
        ("A93F78", "207584", "8A5DCC")),
    3: ("Rose", ("626771", "D8659D", "5144A3", "58A3A6", "C29D48"),
        ("8A42A0", "A56A16", "2CA897")),
    4: ("Peach", ("626771", "ED916B", "8845A9", "006A72", "C9AF53"),
        ("6944B1", "C03A72", "3DB1BF")),
    5: ("Plum", ("626771", "913176", "A598E4", "137982", "D0A84D"),
        ("AC3971", "6F4DB7", "30A795")),
}


def luminance(color):
    channels = [int(color[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    linear = [c / 12.92 if c <= .04045 else ((c + .055) / 1.055) ** 2.4 for c in channels]
    return sum(c * weight for c, weight in zip(linear, (.2126, .7152, .0722)))


def build(out):
    out.mkdir(parents=True, exist_ok=True)
    source = (POSTER / "versions/v17.tex").read_text()
    chart_colors = {METHODS[key]: color for key, color in ORIGINAL_METHODS.items()}
    for key, color in ORIGINAL_METHODS.items():
        source = source.replace(f"{{method{key}}}{{HTML}}{{{METHODS[key]}}}", f"{{method{key}}}{{HTML}}{{{color}}}")

    for chart in ("paper_dark", "auroc_mvtec", "auroc_ad2", "aupro", "speed"):
        new = f"original_{chart}.pdf"
        recolor(f"v17_{chart}.pdf", out / new, chart_colors)
        source = source.replace(f"v17_{chart}.pdf", new)

    for number, (_, clusters, (resnet, mobilenet, sam)) in OPTIONS.items():
        proof = source
        recolor("v17_distill.pdf", out / f"option{number}_distill.pdf",
                {METHODS["dino"]: ORIGINAL_METHODS["dino"],
                 METHODS["resnet"]: resnet, METHODS["mobilenet"]: mobilenet})
        recolor("v17_sam.pdf", out / f"option{number}_sam.pdf",
                {METHODS["dino"]: ORIGINAL_METHODS["dino"], "B28B67": sam})
        cluster_colors = {}
        for (key, (_, old, ink, _)), color, label in zip(
            CLUSTERS.items(), clusters, ("Normal", "Crack", "Cut", "Hole", "Print"), strict=True
        ):
            cluster_colors[old] = color
            new_ink = "white" if 1.05 / (luminance(color) + .05) >= 4.5 else "ink"
            assert new_ink == "white" or (luminance(color) + .05) / (luminance("17151F") + .05) >= 4.5
            proof = proof.replace(f"{{c{key}}}{{HTML}}{{{old}}}", f"{{c{key}}}{{HTML}}{{{color}}}")
            if ink != new_ink:
                lines = proof.splitlines(keepends=True)
                matches = [i for i, line in enumerate(lines) if line.rstrip().endswith(label + "}")
                           and r"\makebox[0pt]" in line]
                assert len(matches) == 1
                i = matches[0]
                lines[i] = lines[i].replace(r"\color{" + ink + "}", r"\color{" + new_ink + "}")
                lines[i] = lines[i].replace(r"\fill[" + ink + "]", r"\fill[" + new_ink + "]")
                proof = "".join(lines)
        recolor("v17_tsne.pdf", out / f"option{number}_tsne.pdf", cluster_colors)
        for chart in ("distill", "sam", "tsne"):
            proof = proof.replace(f"v17_{chart}.pdf", f"option{number}_{chart}.pdf")
        (out / f"option{number}.tex").write_text(proof)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    build(parser.parse_args().output.resolve())
