"""EXP-020: WinCLIP+ with a defect memory, prompt sets, and fusion with dual-memory AnomalyDINO.

Same split for every variant: 4 setup defects per category and seed are removed from the test images (as EXP-010).
WinCLIP+ gets the memory DINOv2 got in EXP-010: windows that overlap the setup defect masks (8 rotations), scored with
s = d_normal - alpha * d_defect. Fusion averages z-scores (statistics from 8 held-out normal training images).
Fusion weights use only those normal images and the setup defects, each scored leave-one-out (never against itself).
Usage: python exp020_clip_dual_fusion.py <root> <out> --kind mvtec|ad2   (AD_CATEGORIES=a,b runs a subset)
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

from exp015_fusion import W_GRID, WinCLIPText, full_map
from fewshot_common import (build_normal_bank, categories, dino_transform, encode, evaluate,
                            extract_defect_patches_from_image, list_split, mean_top1p,
                            min_cos_dist_gpu, pick_stratified_defects, save_json, use_mask)
from mvtec_study import (WINCLIP_ABNORMAL_STATES_4, WINCLIP_TEMPLATES_22, augment_rotations, build_winclip_prompt_sets,
                         category_display_name, encode_winclip_prototypes, extract_winclip_multiscale,
                         rotate_image_rgb, score_winclip_text)

ANGLES = (0, 45, 90, 135, 180, 225, 270, 315)
ALPHAS = (0.25, 0.5)  # 0.25 is the main setting, fixed in advance from EXP-010
N_DEF = 4


def prompt_sets(cat, names=()):
    """Four single sentences, the paper's full set (22 templates x 7 + 4 states), and full set + known defect names."""
    o = category_display_name(cat)
    paper = build_winclip_prompt_sets(cat)["cpe_paper"]
    states = WINCLIP_ABNORMAL_STATES_4 + tuple("{} with " + n.replace("_", " ") for n in names)
    return {"prompts4": ([f"a photo of a flawless {o}.", f"a photo of a {o} without defect."],
                         [f"a photo of a damaged {o}.", f"a photo of a {o} with defect."]),
            "full": paper,
            "full_names": (paper[0], [t.format(s.format(o)) for s in states for t in WINCLIP_TEMPLATES_22])}


class Clip(WinCLIPText):
    def feats(self, rgb: Image.Image):
        x = self.tf(self.resize(rgb, list(self.hw), self.bicubic)).unsqueeze(0).to(self.device)
        return extract_winclip_multiscale(self.model, x, self.geo)  # global, patches, 2x2 windows, 3x3 windows

    def protos(self, cat, names=()):
        return encode_winclip_prototypes(self.model, self.tok, prompt_sets(cat, names), self.device)

    @torch.inference_mode()
    def text(self, f, proto):
        s, m = score_winclip_text(f[0], f[2], f[3], *proto, self.geo, self.grid)
        return s, m.cpu().numpy().astype(np.float32)

    @torch.inference_mode()
    def dist(self, f, bank):
        """Mean over the three scales of the distance to the closest bank entry, on the patch grid (as WinCLIP+)."""
        d = [0.5 * (1 - (q @ b.T).max(1).values).clamp(0, 1) for q, b in zip(f[1:], bank)]
        for i, (_, cov) in enumerate(self.geo):
            d[i + 1] = (cov.T @ d[i + 1]) / cov.sum(0)
        return (sum(d) / 3).reshape(self.grid).cpu().numpy()

    @torch.inference_mode()
    def defect_windows(self, photo, mask):
        rgb = np.asarray(Image.open(photo).convert("RGB"))
        gt = (np.asarray(Image.open(mask).convert("L")) > 0).astype(np.float32)
        parts = [[], [], []]
        for a, img in zip(ANGLES, augment_rotations(rgb, ANGLES)):
            g = rotate_image_rgb(gt, a) if a else gt
            if a:  # no reflected mask copies outside the photo
                g = g * (rotate_image_rgb_const(np.ones_like(gt), a) > 0.5)
            cov = torch.tensor(cv2.resize(g, self.grid[::-1], interpolation=cv2.INTER_AREA).reshape(-1),
                               device=self.device)
            f = self.feats(Image.fromarray(img))
            overlap = [cov] + [(c @ cov) / c.sum(1) for _, c in self.geo]
            for i, ov in enumerate(overlap):
                keep = ov > 0.05
                if not keep.any():
                    keep[ov.argmax()] = True  # tiny defect: best-overlapping window
                parts[i].append(f[i + 1][keep])
        return [torch.cat(p) for p in parts]


def rotate_image_rgb_const(x, angle):
    h, w = x.shape[:2]
    return cv2.warpAffine(x, cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0), (w, h), flags=cv2.INTER_NEAREST)


def auroc_sep(good, bad):
    return float(roc_auc_score([0] * len(good) + [1] * len(bad), list(good) + list(bad)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--kind", required=True, choices=["mvtec", "ad2"])
    ap.add_argument("--shots", nargs="+", type=int, default=[1, 4, 16])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--pixel-shots", nargs="+", type=int, default=[16])
    a = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a.out.mkdir(parents=True, exist_ok=True)
    dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").eval().to(dev)
    tfm, clip = dino_transform(448), Clip(dev)
    cats = categories(a.kind)
    for ci, cat in enumerate(cats):
        ck = a.out / f"{a.kind}_{cat}.json"
        if ck.is_file():
            continue
        t0 = time.monotonic()
        masked, sp = use_mask(a.kind, cat), list_split(a.root, a.kind, cat)
        test = {str(p): (lab, mp) for p, lab, mp in sp["test"]}
        items = {p: encode(dino, tfm, Path(p), masked, dev, mp) for p, (_, mp) in test.items()}
        items |= {str(p): encode(dino, tfm, p, masked, dev, None) for p in sp["calib"]}
        calib = [str(p) for p in sp["calib"]]
        assert not set(calib) & set(test)
        cf = {p: clip.feats(Image.open(p).convert("RGB")) for p in items}
        base_protos = clip.protos(cat)
        train_cf = {}
        out = {}
        for seed in a.seeds:
            bad = [s for s in sp["test"] if s[1] != "good"]
            setup, _ = pick_stratified_defects(bad, N_DEF, seed)
            sid = [str(s[0]) for s in setup]
            ev = [p for p in test if p not in sid]
            y = [int(test[p][0] != "good") for p in ev]
            names = sorted({s[1] for s in setup} - {"bad"}) if a.kind == "mvtec" else []
            protos = base_protos | {"full_names": clip.protos(cat, names)["full_names"]}
            txt = {n: {p: clip.text(f, pr) for p, f in cf.items()} for n, pr in protos.items()}
            # Defect memories, one part per setup photo so that leave-one-out is possible
            dparts = [F.normalize(torch.tensor(extract_defect_patches_from_image(dino, tfm, p, mp, dev), device=dev), dim=1)
                      for p, _, mp in setup]
            cparts = [clip.defect_windows(p, mp) for p, _, mp in setup]

            def others(i):
                return [j for j in range(len(setup)) if j != i]

            def defect_dists(p):
                js = others(sid.index(p)) if p in sid else range(len(setup))
                it = items[p]
                dd = np.ones(it["mask"].shape[0], np.float32)
                dd[it["mask"]] = min_cos_dist_gpu(it["qf"], torch.cat([dparts[j] for j in js]))
                return dd, clip.dist(cf[p], [torch.cat([cparts[j][s] for j in js]) for s in range(3)])

            need = ev + sid + calib
            dfd = {p: defect_dists(p) for p in need}
            for k in a.shots:
                refs = sp["train"][seed * k:(seed + 1) * k]
                if len(refs) < k:
                    refs = sp["train"][:k]
                bank = build_normal_bank(dino, tfm, refs, masked, dev, rotate=True)
                for r in refs:
                    if r not in train_cf:
                        train_cf[r] = clip.feats(Image.open(r).convert("RGB"))
                cbank = [torch.cat([train_cf[r][s] for r in refs]) for s in (1, 2, 3)]
                nd = {}
                for p in need:
                    it = items[p]
                    dn = np.zeros(it["mask"].shape[0], np.float32)
                    dn[it["mask"]] = min_cos_dist_gpu(it["qf"], bank)
                    nd[p] = (dn, clip.dist(cf[p], cbank))

                def dino_map(p, al):
                    dn, m = nd[p][0], items[p]["mask"]
                    s = np.where(m, np.maximum(0, dn - al * dfd[p][0] + al), 0) if al else dn
                    return mean_top1p(s), s.reshape(items[p]["grid"]).astype(np.float32)

                def clip_map(p, al, tset):  # tset None: images only
                    v = nd[p][1] - al * dfd[p][1] + 0.5 * al
                    if tset is None:
                        return float(v.max()), v
                    ts, tm = txt[tset][p]
                    return 0.5 * ts + 0.5 * float(v.max()), 0.5 * tm + 0.5 * v

                S = {"dino": lambda p: dino_map(p, 0)}
                S |= {f"text_{n}": (lambda p, n=n: txt[n][p]) for n in txt}
                S |= {f"dino_def{al}": (lambda p, al=al: dino_map(p, al)) for al in ALPHAS}
                S |= {f"clipimg{'_def%s' % al if al else ''}": (lambda p, al=al: clip_map(p, al, None)) for al in (0,) + ALPHAS}
                S |= {f"clip+_{n}{'_def%s' % al if al else ''}": (lambda p, al=al, n=n: clip_map(p, al, n))
                      for al in (0,) + ALPHAS for n in txt}
                comp = {n: {p: f(p) for p in need} for n, f in S.items()}
                res = {n: {"image_auroc": float(roc_auc_score(y, [c[p][0] for p in ev]))} for n, c in comp.items()}

                def zparam(n):
                    s = np.array([comp[n][p][0] for p in calib])
                    return s.mean(), s.std() + 1e-8

                def zs(n, p):
                    mu, sd = zparam(n)
                    return (comp[n][p][0] - mu) / sd

                fus = {}
                for tag, d, c in [("normal", "dino", "clip+_full")] + [
                        (f"def{al}", f"dino_def{al}", f"clip+_full_def{al}") for al in ALPHAS]:
                    zd, zc = ([zs(n, p) for p in calib] for n in (d, c))
                    bd, bc = ([zs(n, p) for p in sid] for n in (d, c))
                    aucs = {w: auroc_sep([w * u + (1 - w) * v for u, v in zip(zd, zc)],
                                         [w * u + (1 - w) * v for u, v in zip(bd, bc)]) for w in map(float, W_GRID)}
                    tuned = max(aucs, key=lambda w: (round(aucs[w], 9), -abs(w - 0.5)))
                    rd, rc = (max(auroc_sep(g, b) - 0.5, 0.01) for g, b in ((zd, bd), (zc, bc)))
                    for wn, w in (("w0.5", 0.5), ("tuned", tuned), ("reliab", rd / (rd + rc))):
                        fus[f"fuse_{tag}_{wn}"] = (d, c, w)
                        res[f"fuse_{tag}_{wn}"] = {"w": w, "image_auroc": float(roc_auc_score(
                            y, [w * zs(d, p) + (1 - w) * zs(c, p) for p in ev]))}

                if k in a.pixel_shots:
                    gts = [items[p]["gt_info"] for p in ev]

                    def fm(n, p):
                        return full_map(comp[n][p][1], items[p]["size_wh"], n.startswith("dino"))

                    def pix(name, maps):
                        m = evaluate(maps, [0.0] * len(ev), y, gts)
                        m.pop("image_auroc")
                        res[name].update(m)

                    singles = ("dino", "dino_def0.25", "clip+_full", "clip+_full_def0.25")
                    for n in singles:
                        pix(n, [fm(n, p) for p in ev])
                    stats = {}
                    for n in singles:
                        v = np.concatenate([fm(n, p)[::4, ::4].ravel() for p in calib])
                        stats[n] = (float(v.mean()), float(v.std()) + 1e-8)
                    for n in ("fuse_normal_w0.5", "fuse_def0.25_w0.5", "fuse_def0.25_reliab"):
                        d, c, w = fus[n]
                        pix(n, [(w * (fm(d, p) - stats[d][0]) / stats[d][1]
                                 + (1 - w) * (fm(c, p) - stats[c][0]) / stats[c][1]).astype(np.float32) for p in ev])
                out.setdefault(str(k), {})[str(seed)] = {
                    "metrics": res, "setup": [str(Path(p).relative_to(a.root)) for p in sid],
                    "scores": {n: {str(Path(p).relative_to(a.root)): round(float(v[0]), 6) for p, v in c.items()}
                               for n, c in comp.items()}}
                del bank
            torch.cuda.empty_cache()
        save_json(ck, {"category": cat, "kind": a.kind, "seconds": time.monotonic() - t0, "shots": out})
        k = str(max(a.shots))
        show = ("dino", "dino_def0.25", "text_full", "clip+_full", "clip+_full_def0.25", "fuse_normal_w0.5", "fuse_def0.25_w0.5")
        print(f"[{ci + 1}/{len(cats)}] {cat} {k}-shot: " + " | ".join(
            f"{n} {100 * np.mean([out[k][s]['metrics'][n]['image_auroc'] for s in out[k]]):.1f}" for n in show)
            + f" ({time.monotonic() - t0:.0f}s)", flush=True)
        del items, cf, train_cf


if __name__ == "__main__":
    main()
