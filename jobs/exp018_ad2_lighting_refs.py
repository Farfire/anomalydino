"""EXP-018: MVTec AD 2 lighting follow-ups from the brief (DINOv2 k-NN, 448 px, 3 seeds, test_public).
Part A, fixed-threshold errors: image threshold = mean + 3 std of the image scores of ALL normal `validation` images
  (regular light, never used as references or test). Per lighting: false-alarm rate on good test images and
  miss rate on defective ones, for 4 and 16 regular-light references.
Part B, references under the new lighting: 4 regular references + n in {0,1,2,4} normal test_public images of
  lighting L; their scene IDs are removed from the lighting-L evaluation (good and bad). Image AUROC, AU-PRO 5%,
  and the Part A threshold errors.
Usage: python exp018_ad2_lighting_refs.py <mvtec_ad_2 root> <out>
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch

from fewshot_common import (categories, AD2_LIGHTINGS, _imgs, build_normal_bank, dino_transform, dists2map, encode,
                            evaluate, list_split, load_ckpt, mean_top1p, patch_dists, save_json, scene_id)


def errors(scores, labels, thr):
    s, y = np.asarray(scores), np.asarray(labels)
    return {"threshold": float(thr), "false_alarms": int(((s > thr) & (y == 0)).sum()), "n_good": int((y == 0).sum()),
            "misses": int(((s <= thr) & (y == 1)).sum()), "n_bad": int((y == 1).sum()),
            "false_alarm_rate": float(((s > thr) & (y == 0)).sum() / max((y == 0).sum(), 1)),
            "miss_rate": float(((s <= thr) & (y == 1)).sum() / max((y == 1).sum(), 1))}


def score_set(its, bank):
    out = []
    for it in its:
        d = patch_dists(it, bank)
        out.append((mean_top1p(d), d))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a.out.mkdir(parents=True, exist_ok=True)
    ck = a.out / "exp018_ad2_lighting_refs.json"
    res = load_ckpt(ck) or {"resolution": 448, "threshold_rule": "mean+3std of validation/good image scores",
                            "categories": {}}
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval().to(dev)
    tfm = dino_transform(448)
    for ci, cat in enumerate(categories("ad2")):
        if cat in res["categories"]:
            continue
        t0 = time.monotonic()
        train = list_split(a.root, "ad2", cat)["train"]
        val = [encode(dino, tfm, p, False, dev, keep_gt=False) for p in _imgs(a.root / cat / "validation" / "good")]
        light = {}
        for lt in AD2_LIGHTINGS:
            test = list_split(a.root, "ad2", cat, lt)["test"]
            if any(l == "bad" for _, l, _ in test):
                light[lt] = [(encode(dino, tfm, p, False, dev, mp), int(l == "bad")) for p, l, mp in test]
        r = {"A": {}, "B": {}}
        for seed in a.seeds:
            for k in (4, 16):  # Part A
                bank = build_normal_bank(dino, tfm, train[seed * k:(seed + 1) * k], False, dev, rotate=True)
                vs = [s for s, _ in score_set(val, bank)]
                thr = float(np.mean(vs) + 3 * np.std(vs))
                for lt, its in light.items():
                    sc = [s for s, _ in score_set([i for i, _ in its], bank)]
                    r["A"].setdefault(f"{k}refs", {}).setdefault(lt, {})[str(seed)] = errors(sc, [y for _, y in its], thr)
                del bank
            for lt, its in light.items():  # Part B
                if lt == "regular":
                    continue
                goods = [i for i, y in its if y == 0]
                order = np.random.default_rng(seed).permutation(len(goods))
                for n in (0, 1, 2, 4):
                    if n > len(goods) - 2:  # keep >= 2 normal test images to score
                        continue
                    lit = [Path(goods[j]["path"]) for j in order[:n]]
                    excl = {scene_id(p) for p in lit}
                    bank = build_normal_bank(dino, tfm, train[seed * 4:(seed + 1) * 4] + lit, False, dev, rotate=True)
                    vs = [s for s, _ in score_set(val, bank)]
                    thr = float(np.mean(vs) + 3 * np.std(vs))
                    ev = [(i, y) for i, y in its if not (y == 0 and scene_id(i["path"]) in excl)]  # drop only the lit goods' scenes
                    sc = score_set([i for i, _ in ev], bank)
                    labels = [y for _, y in ev]
                    m = evaluate([dists2map(d.reshape(i["grid"]), i["size_wh"]) for (_, d), (i, _) in zip(sc, ev)],
                                 [s for s, _ in sc], labels, [i["gt_info"] for i, _ in ev])
                    m.update(errors([s for s, _ in sc], labels, thr))
                    r["B"].setdefault(lt, {}).setdefault(f"+{n}lit", {})[str(seed)] = m
                    del bank
                    torch.cuda.empty_cache()
        res["categories"][cat] = r
        print(f"[{ci + 1}] {cat} done ({time.monotonic() - t0:.0f}s)", flush=True)
        save_json(ck, res)
        (a.out / "progress.txt").write_text(f"{ci + 1}/{len(categories('ad2'))}\n")
        del light, val
        torch.cuda.empty_cache()
    save_json(ck, res)
    (a.out / "DONE").write_text("ok\n")


if __name__ == "__main__":
    main()
