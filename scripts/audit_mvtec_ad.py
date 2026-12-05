"""Read-only audit of an extracted MVTec AD folder.

Usage: python scripts/audit_mvtec_ad.py data/mvtec_ad [report.md]
Checks counts against the CVPR 2019 paper (Table 1), image/mask pairing,
sizes, channels, mask values, and exact-duplicate files across splits.
"""
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

# Paper Table 1: train, test good, test defective, defect types, side length
PAPER = {
    "carpet": (280, 28, 89, 5, 1024), "grid": (264, 21, 57, 5, 1024),
    "leather": (245, 32, 92, 5, 1024), "tile": (230, 33, 84, 5, 840),
    "wood": (247, 19, 60, 5, 1024), "bottle": (209, 20, 63, 3, 900),
    "cable": (224, 58, 92, 8, 1024), "capsule": (219, 23, 109, 5, 1000),
    "hazelnut": (391, 40, 70, 4, 1024), "metal_nut": (220, 22, 93, 4, 700),
    "pill": (267, 26, 141, 7, 800), "screw": (320, 41, 119, 5, 1024),
    "toothbrush": (60, 12, 30, 1, 1024), "transistor": (213, 60, 40, 4, 1024),
    "zipper": (240, 32, 119, 7, 1024),
}


def audit(root: Path):
    rows, issues, hashes = [], [], defaultdict(list)
    for cat in sorted(PAPER):
        d = root / cat
        if not d.is_dir():
            issues.append(f"{cat}: category folder missing")
            continue
        train = sorted((d / "train" / "good").glob("*.png"))
        test_dirs = sorted(p for p in (d / "test").iterdir() if p.is_dir())
        defects = {p.name: sorted(p.glob("*.png")) for p in test_dirs if p.name != "good"}
        good = sorted((d / "test" / "good").glob("*.png"))
        gt_dirs = {p.name for p in (d / "ground_truth").iterdir() if p.is_dir()}
        if "good" in gt_dirs:
            issues.append(f"{cat}: ground_truth/good exists")
        if gt_dirs != set(defects):
            issues.append(f"{cat}: ground_truth folders {sorted(gt_dirs ^ set(defects))} do not match test folders")

        sizes, modes, n_masks, mask_vals = Counter(), Counter(), 0, set()
        for split, files in [("train", train), ("test/good", good)] + [(f"test/{k}", v) for k, v in defects.items()]:
            for f in files:
                with Image.open(f) as im:
                    sizes[im.size] += 1
                    modes[im.mode] += 1
                    size = im.size
                hashes[hashlib.md5(f.read_bytes()).hexdigest()].append(f"{cat}/{split}/{f.name}")
                if split.startswith("test/") and split != "test/good":
                    m = d / "ground_truth" / split[5:] / f"{f.stem}_mask.png"
                    if not m.exists():
                        issues.append(f"{cat}: no mask for {split}/{f.name}")
                        continue
                    with Image.open(m) as mi:
                        arr = np.asarray(mi)
                        if mi.size != size:
                            issues.append(f"{cat}: mask size {mi.size} != image {size} for {m.name}")
                    mask_vals |= set(np.unique(arr).tolist())
                    if arr.max() == 0:
                        issues.append(f"{cat}: empty mask {split}/{m.name}")
                    n_masks += 1
        # masks without an image
        for k in gt_dirs & set(defects):
            stems = {f.stem for f in defects[k]}
            for m in (d / "ground_truth" / k).glob("*.png"):
                if m.stem.removesuffix("_mask") not in stems:
                    issues.append(f"{cat}: orphan mask {k}/{m.name}")

        n_def = sum(len(v) for v in defects.values())
        got = (len(train), len(good), n_def, len(defects))
        if got != PAPER[cat][:4]:
            issues.append(f"{cat}: counts {got} differ from paper {PAPER[cat][:4]}")
        if list(sizes) != [(PAPER[cat][4],) * 2]:
            issues.append(f"{cat}: sizes {dict(sizes)} differ from paper side {PAPER[cat][4]}")
        if not mask_vals <= {0, 255}:
            issues.append(f"{cat}: non-binary mask values {sorted(mask_vals)[:10]}")
        rows.append(dict(cat=cat, train=len(train), good=len(good), defective=n_def, masks=n_masks,
                         defects=", ".join(f"{k} {len(v)}" for k, v in defects.items()),
                         size="/".join(f"{w}x{h}" for w, h in sizes), mode="/".join(modes)))

    for files in hashes.values():
        if len(files) > 1:
            issues.append(f"identical files: {', '.join(files)}")
    return rows, issues


def to_markdown(rows, issues):
    out = ["| Category | Train (normal) | Test good | Test defective | Masks | Size | Mode | Defect types (images) |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['cat']} | {r['train']} | {r['good']} | {r['defective']} | {r['masks']} | {r['size']} | {r['mode']} | {r['defects']} |")
    t = lambda k: sum(r[k] for r in rows)
    out.append(f"| **Total** | **{t('train')}** | **{t('good')}** | **{t('defective')}** | **{t('masks')}** | | | |")
    out += ["", f"Issues found: {len(issues)}"] + [f"- {i}" for i in issues]
    return "\n".join(out)


if __name__ == "__main__":
    rows, issues = audit(Path(sys.argv[1]))
    md = to_markdown(rows, issues)
    print(md)
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(md + "\n")
