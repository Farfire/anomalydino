"""Build MVTec-style symlink trees from MVTec AD 2 for the official AnomalyDINO runner (custom dataset mode).
Usage: python ad2_prepare.py <ad2_root> <out_root>
- <out_root>/lighting/<cat>__<light>/ : train/good (all regular train images), test/good + test/bad of one lighting
  condition from test_public, ground_truth/bad (masks) -> metrics per lighting condition.
- <out_root>/private/<cat>__<split>/ : train/good, test/good = every image of test_private or test_private_mixed
  (no labels; only used to export anomaly maps for MVTec's evaluation server)."""
import os, re, sys
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
cats = sorted(p.name for p in src.iterdir() if (p / "train" / "good").is_dir())
light = lambda f: re.sub(r"^\d+_", "", Path(f).stem)  # 000_shift_1.png -> shift_1


def link(target, name):
    name.parent.mkdir(parents=True, exist_ok=True)
    if not name.exists():
        os.symlink(target, name)


for c in cats:
    tp = src / c / "test_public"
    for l in sorted({light(f) for f in os.listdir(tp / "good")}):
        o = out / "lighting" / f"{c}__{l}"
        link(src / c / "train" / "good", o / "train" / "good")
        for kind in ("good", "bad"):
            for f in sorted(os.listdir(tp / kind)):
                if light(f) == l:
                    link(tp / kind / f, o / "test" / kind / f)
                    if kind == "bad":
                        link(tp / "ground_truth" / "bad" / f.replace(".png", "_mask.png"), o / "ground_truth" / "bad" / f.replace(".png", "_mask.png"))
    for split in ("test_private", "test_private_mixed"):
        o = out / "private" / f"{c}__{split}"
        link(src / c / "train" / "good", o / "train" / "good")
        for f in sorted(os.listdir(src / c / split)):
            link(src / c / split / f, o / "test" / "good" / f)
print("categories:", cats)
print("lighting objects:", len(os.listdir(out / "lighting")), "private objects:", len(os.listdir(out / "private")))
