"""EXP-015: WinCLIP (0-shot text, CPE prompts) + AnomalyDINO (DINOv2 k-NN, 1/4 normal shots) score fusion.

Both scores are z-normalized per category with held-out normal images (never references, never test).
Variants evaluated on the same held-out test split (2 setup defects per category removed):
  dino, winclip, fused_w0.5 (no tuning), fused_tuned (w picked on calib normals + 2 setup defects only).
Fusion is applied to the image score and to the pixel map.
Usage: python exp015_fusion.py <root> <out> --kind mvtec|ad2|visa
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from fewshot_common import (build_normal_bank, categories, dino_transform, dists2map, encode, evaluate, list_split,
                            load_ckpt, macro, mean_top1p, patch_dists, pick_stratified_defects, save_json, use_mask)
from mvtec_study import (build_winclip_prompt_sets, encode_winclip_prototypes, extract_winclip_multiscale,
                         score_winclip_text, winclip_window_geometry)

W_GRID = np.round(np.arange(0.0, 1.01, 0.1), 2)


class WinCLIPText:
    def __init__(self, device):
        import open_clip
        from torchvision.transforms.functional import InterpolationMode, resize
        self.resize, self.bicubic = resize, InterpolationMode.BICUBIC
        name = "ViT-B-16-plus-240"
        self.model, _, self.tf = open_clip.create_model_and_transforms(name, pretrained="laion400m_e31", device=device)
        self.model.eval()
        self.tok = open_clip.get_tokenizer(name)
        self.grid = tuple(self.model.visual.grid_size)
        self.hw = self.model.visual.image_size
        self.geo = winclip_window_geometry(self.grid, device)
        self.device = device

    @torch.inference_mode()
    def score(self, cat: str, path: Path):
        if getattr(self, "_cat", None) != cat:
            self.norm_p, self.anom_p = encode_winclip_prototypes(
                self.model, self.tok, {"cpe": build_winclip_prompt_sets(cat)["cpe_paper"]}, self.device)["cpe"]
            self._cat = cat
        with Image.open(path) as im:
            x = self.tf(self.resize(im.convert("RGB"), list(self.hw), self.bicubic)).unsqueeze(0).to(self.device)
        g, _, w2, w3 = extract_winclip_multiscale(self.model, x, self.geo)
        s, amap = score_winclip_text(g, w2, w3, self.norm_p, self.anom_p, self.geo, self.grid)
        return s, amap.cpu().numpy().astype(np.float32)


def full_map(small, size_wh, blur):
    return dists2map(small, size_wh, sigma=4.0) if blur else cv2.resize(small, size_wh, interpolation=cv2.INTER_LINEAR)


def zstats(scores, maps):
    pix = np.concatenate([m[::4, ::4].ravel() for m in maps])
    return (np.mean(scores), np.std(scores) + 1e-8), (pix.mean(), pix.std() + 1e-8)


def pick_w(calib, setup):
    """calib/setup: lists of (z_dino_score, z_clip_score, z_dino_map, z_clip_map, gt_bool). Max image AUROC + pixel AUROC."""
    best, best_w = -1, 0.5
    for w in sorted(W_GRID, key=lambda v: abs(v - 0.5)):  # ties -> closest to 0.5
        s = [w * a + (1 - w) * b for a, b, *_ in calib + setup]
        y = [0] * len(calib) + [1] * len(setup)
        pix = np.concatenate([(w * dm + (1 - w) * cm)[::4, ::4].ravel() for _, _, dm, cm, _ in calib + setup])
        gt = np.concatenate([g[::4, ::4].ravel() for *_, g in calib + setup])
        obj = roc_auc_score(y, s) + (roc_auc_score(gt, pix) if gt.any() else 0)
        if obj > best + 1e-9:
            best, best_w = obj, float(w)
    return best_w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--kind", required=True, choices=["mvtec", "ad2", "visa"])
    ap.add_argument("--shots", nargs="+", type=int, default=[1, 4])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--resolution", type=int, default=448)
    ap.add_argument("--n-setup", type=int, default=2)
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a.out.mkdir(parents=True, exist_ok=True)
    ck = a.out / f"exp015_{a.kind}.json"
    res = load_ckpt(ck) or {"kind": a.kind, "resolution": a.resolution, "shots": a.shots, "seeds": a.seeds,
                            "n_setup_defects": a.n_setup, "categories": {}}
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval().to(dev)
    tfm = dino_transform(a.resolution)
    clip = WinCLIPText(dev)
    cats = categories(a.kind)
    for ci, cat in enumerate(cats):
        if cat in res["categories"]:
            continue
        t0 = time.monotonic()
        sp = list_split(a.root, a.kind, cat)
        masked = use_mask(a.kind, cat)
        test = {str(p): (lab, mp) for p, lab, mp in sp["test"]}
        items = {p: encode(dino, tfm, Path(p), masked, dev, mp) for p, (lab, mp) in test.items()}
        calib = [encode(dino, tfm, p, masked, dev, None) for p in sp["calib"]]
        clip_out = {p: clip.score(cat, Path(p)) for p in list(test) + [c["path"] for c in calib]}
        out_cat = {}
        for k in a.shots:
            for seed in a.seeds:
                refs = sp["train"][seed * k:(seed + 1) * k] or sp["train"][:k]
                bank = build_normal_bank(dino, tfm, refs, masked, dev, rotate=True)
                bad = [s for s in sp["test"] if s[1] != "good"]
                setup, held = pick_stratified_defects(bad, a.n_setup, seed)
                setup_p = {str(s[0]) for s in setup}

                def both(it, gt=None):
                    d = patch_dists(it, bank)
                    cs, cm = clip_out[it["path"]]
                    return (mean_top1p(d), cs, full_map(d.reshape(it["grid"]), it["size_wh"], True),
                            full_map(cm, it["size_wh"], False))

                cal = [both(c) for c in calib]
                (dmu, dsd), (dpm, dps) = zstats([c[0] for c in cal], [c[2] for c in cal])
                (cmu, csd), (cpm, cps) = zstats([c[1] for c in cal], [c[3] for c in cal])

                def z(t, gt):
                    return ((t[0] - dmu) / dsd, (t[1] - cmu) / csd, (t[2] - dpm) / dps, (t[3] - cpm) / cps, gt)

                cal_z = [z(c, np.zeros(c[2].shape, bool)) for c in cal]
                setup_z = [z(both(items[p]), items[p]["gt_info"]["gt"]) for p in setup_p]
                w_tuned = pick_w(cal_z, setup_z)
                ev = [p for p in test if p not in setup_p]
                ev_z = [z(both(items[p]), None) for p in ev]
                labels = [0 if test[p][0] == "good" else 1 for p in ev]
                gts = [items[p]["gt_info"] for p in ev]
                variants = {"dino": 1.0, "winclip": 0.0, "fused_w0.5": 0.5, "fused_tuned": w_tuned}
                for name, w in variants.items():
                    m = evaluate([w * e[2] + (1 - w) * e[3] for e in ev_z], [w * e[0] + (1 - w) * e[1] for e in ev_z],
                                 labels, gts)
                    m["w"] = w
                    out_cat.setdefault(f"{k}shot", {}).setdefault(name, {})[str(seed)] = m
                del bank
                torch.cuda.empty_cache()
        res["categories"][cat] = out_cat
        k0 = f"{a.shots[0]}shot"
        print(f"[{ci + 1}/{len(cats)}] {cat}: " + " | ".join(
            f"{v} {np.mean([out_cat[k0][v][s]['image_auroc'] for s in out_cat[k0][v]]) * 100:.1f}"
            for v in out_cat[k0]) + f" ({time.monotonic() - t0:.0f}s)", flush=True)
        save_json(ck, res)
        (a.out / "progress.txt").write_text(f"{ci + 1}/{len(cats)}\n")
    summary = {}
    for k in a.shots:
        for v in ("dino", "winclip", "fused_w0.5", "fused_tuned"):
            per_seed = [macro({c: res["categories"][c][f"{k}shot"][v][str(s)] for c in res["categories"]})
                        for s in a.seeds]
            summary[f"{k}shot/{v}"] = {m: {"mean": float(np.mean([p[m] for p in per_seed])),
                                           "std": float(np.std([p[m] for p in per_seed]))} for m in per_seed[0]}
    res["summary"] = summary
    save_json(ck, res)
    (a.out / "DONE").write_text("ok\n")
    for key, v in summary.items():
        print(f"{key:22s} AUROC {v['image_auroc']['mean'] * 100:5.1f}±{v['image_auroc']['std'] * 100:.1f}  "
              f"PRO30 {v['seg_AUPRO@0.3']['mean'] * 100:5.1f}  PRO5 {v['seg_AUPRO@0.05']['mean'] * 100:5.1f}")


if __name__ == "__main__":
    main()
